use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use xxhash_rust::xxh3::Xxh3;

use crate::chunk::{ChunkId, MAX_CHUNK_BYTES};
use crate::error::Error;
use crate::policy::{self, Category};
use crate::stream::{
    CATEGORY_SHIFT, CHUNK_HEADER_LEN, FLAG_COMPRESSED, FLAG_FRAGMENT, MAX_FRAGMENT_BYTES,
    MAX_RECORD_BYTES, Record, StreamStats,
};

const SPOOL_THRESHOLD_BYTES: usize = 4 << 20;
const COPY_BLOCK_BYTES: usize = 1 << 20;
const PARALLEL_THRESHOLD_BYTES: usize = 4 << 20;
const MIN_UNITS_PER_WORKER: usize = 2;

#[derive(Clone, Debug)]
pub struct SpoolTarget {
    base: Arc<PathBuf>,
}

impl SpoolTarget {
    pub fn beside(destination: &Path) -> Self {
        let mut base = destination.as_os_str().to_owned();
        base.push(".spool");
        Self {
            base: Arc::new(PathBuf::from(base)),
        }
    }

    pub fn temporary() -> Self {
        Self {
            base: Arc::new(std::env::temp_dir().join(format!("lampas-{}", std::process::id()))),
        }
    }

    fn reserve(&self) -> PathBuf {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let mut path = self.base.as_os_str().to_owned();
        path.push(format!(".{sequence}.part"));
        PathBuf::from(path)
    }
}

enum Part {
    Bytes(Vec<u8>),
    File { path: PathBuf, len: u64 },
}

impl Part {
    fn len(&self) -> u64 {
        match self {
            Self::Bytes(bytes) => bytes.len() as u64,
            Self::File { len, .. } => *len,
        }
    }

    fn write_to<W: Write>(&self, sink: &mut W, hasher: &mut Xxh3) -> Result<(), Error> {
        match self {
            Self::Bytes(bytes) => {
                sink.write_all(bytes)?;
                hasher.update(bytes);
            }
            Self::File { path, len } => {
                let mut file = File::open(path)?;
                let mut buffer = vec![0u8; COPY_BLOCK_BYTES];
                let mut remaining = *len;
                while remaining > 0 {
                    let want = remaining.min(COPY_BLOCK_BYTES as u64) as usize;
                    file.read_exact(&mut buffer[..want])?;
                    sink.write_all(&buffer[..want])?;
                    hasher.update(&buffer[..want]);
                    remaining -= want as u64;
                }
            }
        }
        Ok(())
    }
}

pub struct ChunkSpool {
    target: SpoolTarget,
    parts: Vec<Part>,
    open: Vec<u8>,
    chunks: u32,
    stats: StreamStats,
}

impl ChunkSpool {
    pub fn new(target: &SpoolTarget) -> Self {
        Self {
            target: target.clone(),
            parts: Vec::new(),
            open: Vec::new(),
            chunks: 0,
            stats: StreamStats::default(),
        }
    }

    pub fn fork(&self) -> Self {
        Self::new(&self.target)
    }

    pub fn target(&self) -> &SpoolTarget {
        &self.target
    }

    pub fn stats(&self) -> &StreamStats {
        &self.stats
    }

    pub fn chunk_count(&self) -> u32 {
        self.chunks
    }

    pub fn is_empty(&self) -> bool {
        self.chunks == 0
    }

    pub fn len(&self) -> u64 {
        let sealed: u64 = self.parts.iter().map(Part::len).sum();
        sealed + self.open.len() as u64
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
                let target = self.target.clone();
                handles.push(scope.spawn(move || -> Result<Self, Error> {
                    let mut local = Self::new(&target);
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
        for part in partials {
            self.merge(part)?;
        }
        Ok(())
    }

    pub fn merge(&mut self, mut other: Self) -> Result<(), Error> {
        if other.chunks == 0 {
            return Ok(());
        }
        let chunks = self
            .chunks
            .checked_add(other.chunks)
            .ok_or(Error::TooManyChunks(self.chunks))?;
        if self.chunks == 0 {
            self.parts = std::mem::take(&mut other.parts);
            self.open = std::mem::take(&mut other.open);
        } else {
            self.seal_open();
            self.parts.append(&mut other.parts);
            if !other.open.is_empty() {
                self.open.extend_from_slice(&other.open);
                self.spill_open()?;
            }
        }
        self.chunks = chunks;
        self.stats.merge(&other.stats);
        Ok(())
    }

    pub fn write_to<W: Write>(&self, sink: &mut W, hasher: &mut Xxh3) -> Result<(), Error> {
        for part in &self.parts {
            part.write_to(sink, hasher)?;
        }
        if !self.open.is_empty() {
            sink.write_all(&self.open)?;
            hasher.update(&self.open);
        }
        Ok(())
    }

    fn seal_open(&mut self) {
        if !self.open.is_empty() {
            self.parts.push(Part::Bytes(std::mem::take(&mut self.open)));
        }
    }

    fn spill_open(&mut self) -> Result<(), Error> {
        if self.open.len() < SPOOL_THRESHOLD_BYTES {
            return Ok(());
        }
        let path = self.target.reserve();
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        file.write_all(&self.open)?;
        self.parts.push(Part::File {
            path,
            len: self.open.len() as u64,
        });
        self.open.clear();
        Ok(())
    }

    fn append(&mut self, bytes: &[u8]) -> Result<(), Error> {
        if self.open.is_empty() && bytes.len() >= SPOOL_THRESHOLD_BYTES {
            let path = self.target.reserve();
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            file.write_all(bytes)?;
            self.parts.push(Part::File {
                path,
                len: bytes.len() as u64,
            });
            return Ok(());
        }
        self.open.extend_from_slice(bytes);
        self.spill_open()
    }

    fn push_part(
        &mut self,
        id: ChunkId,
        category: Category,
        payload: &[u8],
        fragment: Option<Fragment>,
    ) -> Result<(), Error> {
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
        let mut header = [0u8; CHUNK_HEADER_LEN];
        header[..4].copy_from_slice(&id.raw().to_le_bytes());
        header[4] = flags;
        header[5] = part[0];
        header[6] = part[1];
        header[7] = u8::from(last);
        header[8..12].copy_from_slice(&stored_len.to_le_bytes());
        header[12..16].copy_from_slice(&raw_len.to_le_bytes());
        header[16..24].copy_from_slice(&xxhash_rust::xxh3::xxh3_64(payload).to_le_bytes());
        self.append(&header)?;
        self.append(stored)?;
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

impl Drop for ChunkSpool {
    fn drop(&mut self) {
        for part in &self.parts {
            if let Part::File { path, .. } = part {
                let _ = std::fs::remove_file(path);
            }
        }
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
