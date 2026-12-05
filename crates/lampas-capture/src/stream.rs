use crate::chunk::{ChunkId, MAX_CHUNK_BYTES};
use crate::error::Error;
use crate::policy::{self, Category};

pub const CHUNK_HEADER_LEN: usize = 24;
pub const FLAG_COMPRESSED: u8 = 1 << 0;
pub const FLAG_FRAGMENT: u8 = 1 << 1;
pub const CATEGORY_SHIFT: u32 = 2;
pub const CATEGORY_MASK: u8 = 0b11 << CATEGORY_SHIFT;
pub const KNOWN_FLAGS: u8 = FLAG_COMPRESSED | FLAG_FRAGMENT | CATEGORY_MASK;
pub const MAX_FRAGMENT_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_RECORD_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const PARALLEL_THRESHOLD_BYTES: usize = 4 << 20;
const MIN_UNITS_PER_WORKER: usize = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mark {
    offset: usize,
    chunks: u32,
    stats: StreamStats,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct StreamStats {
    pub chunks: u32,
    pub raw_bytes: u64,
    pub stored_bytes: u64,
    pub compressed_chunks: u64,
    pub command_chunks: u64,
    pub geometry_chunks: u64,
    pub texture_chunks: u64,
    pub metadata_chunks: u64,
}

impl StreamStats {
    pub fn account(&mut self, category: Category, raw: u64, stored: u64, compressed: bool) {
        self.chunks = self.chunks.saturating_add(1);
        self.raw_bytes = self.raw_bytes.saturating_add(raw);
        self.stored_bytes = self.stored_bytes.saturating_add(stored);
        if compressed {
            self.compressed_chunks = self.compressed_chunks.saturating_add(1);
        }
        let counter = match category {
            Category::Command => &mut self.command_chunks,
            Category::Geometry => &mut self.geometry_chunks,
            Category::Texture => &mut self.texture_chunks,
            Category::Metadata => &mut self.metadata_chunks,
        };
        *counter = counter.saturating_add(1);
    }

    pub fn merge(&mut self, other: &Self) {
        self.chunks = self.chunks.saturating_add(other.chunks);
        self.raw_bytes = self.raw_bytes.saturating_add(other.raw_bytes);
        self.stored_bytes = self.stored_bytes.saturating_add(other.stored_bytes);
        self.compressed_chunks = self
            .compressed_chunks
            .saturating_add(other.compressed_chunks);
        self.command_chunks = self.command_chunks.saturating_add(other.command_chunks);
        self.geometry_chunks = self.geometry_chunks.saturating_add(other.geometry_chunks);
        self.texture_chunks = self.texture_chunks.saturating_add(other.texture_chunks);
        self.metadata_chunks = self.metadata_chunks.saturating_add(other.metadata_chunks);
    }
}

pub struct Record {
    pub id: ChunkId,
    pub category: Category,
    pub payload: Vec<u8>,
}

impl Record {
    pub fn new(id: ChunkId, category: Category, payload: Vec<u8>) -> Self {
        Self {
            id,
            category,
            payload,
        }
    }
}

#[derive(Default)]
pub struct ChunkStream {
    buffer: Vec<u8>,
    chunks: u32,
    stats: StreamStats,
}

impl ChunkStream {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn concat<'a>(parts: impl Iterator<Item = &'a ChunkStream>) -> Result<Self, Error> {
        let mut total = 0usize;
        let mut chunks = 0u32;
        let mut stats = StreamStats::default();
        let parts: Vec<&ChunkStream> = parts.collect();
        for part in &parts {
            total = total
                .checked_add(part.buffer.len())
                .ok_or(Error::TooManyChunks(part.chunks))?;
            chunks = chunks
                .checked_add(part.chunks)
                .ok_or(Error::TooManyChunks(chunks))?;
            stats.merge(&part.stats);
        }
        let mut buffer = Vec::with_capacity(total);
        for part in parts {
            buffer.extend_from_slice(&part.buffer);
        }
        Ok(Self {
            buffer,
            chunks,
            stats,
        })
    }

    pub fn stats(&self) -> &StreamStats {
        &self.stats
    }

    pub fn append(&mut self, mut other: ChunkStream) -> Result<(), Error> {
        let chunks = self
            .chunks
            .checked_add(other.chunks)
            .ok_or(Error::TooManyChunks(self.chunks))?;
        self.buffer.reserve(other.buffer.len());
        self.buffer.append(&mut other.buffer);
        self.chunks = chunks;
        self.stats.merge(&other.stats);
        Ok(())
    }

    pub fn len(&self) -> usize {
        self.buffer.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    pub fn chunk_count(&self) -> u32 {
        self.chunks
    }

    pub fn bytes(&self) -> &[u8] {
        &self.buffer
    }

    pub fn mark(&self) -> Mark {
        Mark {
            offset: self.buffer.len(),
            chunks: self.chunks,
            stats: self.stats,
        }
    }

    pub fn truncate(&mut self, mark: Mark) {
        self.buffer.truncate(mark.offset);
        self.chunks = mark.chunks;
        self.stats = mark.stats;
    }

    pub fn push(&mut self, id: ChunkId, category: Category, payload: &[u8]) -> Result<(), Error> {
        if payload.len() as u64 > MAX_RECORD_BYTES {
            return Err(Error::RecordTooLarge {
                id,
                size: payload.len() as u64,
                limit: MAX_RECORD_BYTES,
            });
        }
        if payload.len() <= MAX_FRAGMENT_BYTES {
            return self.push_part(id, category, payload, None);
        }
        let parts = u16::try_from(payload.len().div_ceil(MAX_FRAGMENT_BYTES)).map_err(|_| {
            Error::RecordTooLarge {
                id,
                size: payload.len() as u64,
                limit: MAX_RECORD_BYTES,
            }
        })?;
        for (index, slice) in payload.chunks(MAX_FRAGMENT_BYTES).enumerate() {
            self.push_part(
                id,
                category,
                slice,
                Some(Fragment {
                    part: index as u16,
                    last: index + 1 == usize::from(parts),
                }),
            )?;
        }
        Ok(())
    }

    pub fn push_batch(&mut self, batch: &[Vec<Record>]) -> Result<(), Error> {
        let workers = worker_count(batch);
        if workers <= 1 {
            for unit in batch {
                for record in unit {
                    self.push(record.id, record.category, &record.payload)?;
                }
            }
            return Ok(());
        }
        let ranges = plan_ranges(batch, workers);
        let mut partials = Vec::with_capacity(ranges.len());
        std::thread::scope(|scope| -> Result<(), Error> {
            let mut handles = Vec::with_capacity(ranges.len());
            for (start, end) in &ranges {
                let units = &batch[*start..*end];
                handles.push(scope.spawn(move || -> Result<Self, Error> {
                    let mut local = Self::new();
                    for unit in units {
                        for record in unit {
                            local.push(record.id, record.category, &record.payload)?;
                        }
                    }
                    Ok(local)
                }));
            }
            for handle in handles {
                let part = handle.join().map_err(|_| {
                    Error::Io(std::io::Error::other("chunk compression worker panicked"))
                })??;
                partials.push(part);
            }
            Ok(())
        })?;
        let total: usize = partials.iter().map(Self::len).sum();
        self.buffer.reserve(total);
        for part in partials {
            self.buffer.extend_from_slice(&part.buffer);
            self.chunks = self
                .chunks
                .checked_add(part.chunks)
                .ok_or(Error::TooManyChunks(self.chunks))?;
            self.stats.merge(&part.stats);
        }
        Ok(())
    }

    fn push_part(
        &mut self,
        id: ChunkId,
        category: Category,
        payload: &[u8],
        fragment: Option<Fragment>,
    ) -> Result<(), Error> {
        if payload.len() as u64 > MAX_RECORD_BYTES {
            return Err(Error::RecordTooLarge {
                id,
                size: payload.len() as u64,
                limit: MAX_RECORD_BYTES,
            });
        }
        let (part, last) = match fragment {
            Some(fragment) => (fragment.part, fragment.last),
            None => (0, false),
        };
        let raw_len = u32::try_from(payload.len()).map_err(|_| Error::ChunkTooLarge {
            id,
            size: payload.len() as u64,
        })?;
        let compressed = policy::compress(category, payload)?;
        let (compressed_flag, stored) = match &compressed {
            Some(data) => (FLAG_COMPRESSED, data.as_slice()),
            None => (0, payload),
        };
        if stored.len() as u64 > MAX_CHUNK_BYTES {
            return Err(Error::ChunkTooLarge {
                id,
                size: stored.len() as u64,
            });
        }
        let stored_len = u32::try_from(stored.len()).map_err(|_| Error::ChunkTooLarge {
            id,
            size: stored.len() as u64,
        })?;
        let flags = compressed_flag
            | if fragment.is_some() { FLAG_FRAGMENT } else { 0 }
            | (category.code() << CATEGORY_SHIFT);
        let part = part.to_le_bytes();
        self.buffer.extend_from_slice(&id.raw().to_le_bytes());
        self.buffer.push(flags);
        self.buffer
            .extend_from_slice(&[part[0], part[1], u8::from(last)]);
        self.buffer.extend_from_slice(&stored_len.to_le_bytes());
        self.buffer.extend_from_slice(&raw_len.to_le_bytes());
        self.buffer
            .extend_from_slice(&xxhash_rust::xxh3::xxh3_64(payload).to_le_bytes());
        self.buffer.extend_from_slice(stored);
        self.chunks = self
            .chunks
            .checked_add(1)
            .ok_or(Error::TooManyChunks(self.chunks))?;
        self.stats.account(
            category,
            u64::from(raw_len),
            u64::from(stored_len),
            compressed.is_some(),
        );
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Fragment {
    part: u16,
    last: bool,
}

fn plan_ranges(batch: &[Vec<Record>], workers: usize) -> Vec<(usize, usize)> {
    let sizes: Vec<usize> = batch
        .iter()
        .map(|unit| unit.iter().map(|record| record.payload.len()).sum())
        .collect();
    let total: usize = sizes.iter().sum();
    let target = total.div_ceil(workers).max(1);
    let mut ranges = Vec::with_capacity(workers);
    let mut start = 0usize;
    let mut weight = 0usize;
    for (index, size) in sizes.iter().enumerate() {
        if weight >= target && ranges.len() + 1 < workers {
            ranges.push((start, index));
            start = index;
            weight = 0;
        }
        weight = weight.saturating_add(*size);
    }
    ranges.push((start, batch.len()));
    ranges
}

fn worker_count(batch: &[Vec<Record>]) -> usize {
    let units = batch.len();
    let total: usize = batch
        .iter()
        .map(|unit| {
            unit.iter()
                .map(|record| record.payload.len())
                .sum::<usize>()
        })
        .sum();
    if total < PARALLEL_THRESHOLD_BYTES {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .min(units / MIN_UNITS_PER_WORKER)
        .max(1)
}

const PARALLEL_RECORD_BYTES: usize = 256 * 1024;
const PARALLEL_UNIT_MINIMUM: usize = 8;

#[derive(Default)]
pub struct PendingStream {
    records: Vec<Record>,
}

impl PendingStream {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, id: ChunkId, category: Category, payload: Vec<u8>) {
        self.records.push(Record::new(id, category, payload));
    }

    pub fn record_count(&self) -> usize {
        self.records.len()
    }

    pub fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    pub fn seal(self) -> Result<ChunkStream, Error> {
        if self.records.is_empty() {
            return Ok(ChunkStream::new());
        }
        let units = plan_units(self.records);
        let mut stream = ChunkStream::new();
        stream.push_batch(&units)?;
        Ok(stream)
    }
}

fn plan_units(records: Vec<Record>) -> Vec<Vec<Record>> {
    let total: usize = records.iter().map(|record| record.payload.len()).sum();
    if total < PARALLEL_RECORD_BYTES || records.len() < PARALLEL_UNIT_MINIMUM {
        return vec![records];
    }
    let workers = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .max(1);
    let target = total.div_ceil(workers).max(1);
    let mut units = Vec::with_capacity(workers);
    let mut current = Vec::new();
    let mut weight = 0usize;
    for record in records {
        weight = weight.saturating_add(record.payload.len());
        current.push(record);
        if weight >= target && units.len() + 1 < workers {
            units.push(std::mem::take(&mut current));
            weight = 0;
        }
    }
    if !current.is_empty() {
        units.push(current);
    }
    units
}
