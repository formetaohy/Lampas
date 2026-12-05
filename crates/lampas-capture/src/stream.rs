use crate::chunk::{ChunkId, MAX_CHUNK_BYTES};
use crate::error::Error;

pub const CHUNK_HEADER_LEN: usize = 24;
pub const FLAG_COMPRESSED: u8 = 1;
pub const FLAG_FRAGMENT: u8 = 2;
pub const MAX_FRAGMENT_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_RECORD_BYTES: u64 = 4 * 1024 * 1024 * 1024;
const COMPRESS_THRESHOLD: usize = 512;
const COMPRESS_LEVEL: i32 = 3;
const PARALLEL_THRESHOLD_BYTES: usize = 1 << 20;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mark {
    offset: usize,
    chunks: u32,
}

#[derive(Default)]
pub struct ChunkStream {
    buffer: Vec<u8>,
    chunks: u32,
}

impl ChunkStream {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn adopt(bytes: Vec<u8>) -> Self {
        let chunks = count_records(&bytes);
        Self {
            buffer: bytes,
            chunks,
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> Result<(), Error> {
        self.buffer.extend_from_slice(bytes);
        self.chunks = self
            .chunks
            .checked_add(count_records(bytes))
            .ok_or(Error::TooManyChunks(self.chunks))?;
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
        }
    }

    pub fn truncate(&mut self, mark: Mark) {
        self.buffer.truncate(mark.offset);
        self.chunks = mark.chunks;
    }

    pub fn push(&mut self, id: ChunkId, payload: &[u8]) -> Result<(), Error> {
        if payload.len() as u64 > MAX_RECORD_BYTES {
            return Err(Error::RecordTooLarge {
                id,
                size: payload.len() as u64,
                limit: MAX_RECORD_BYTES,
            });
        }
        if payload.len() <= MAX_FRAGMENT_BYTES {
            return self.push_part(id, payload, None);
        }
        let parts = payload.len().div_ceil(MAX_FRAGMENT_BYTES);
        let parts = u16::try_from(parts).map_err(|_| Error::RecordTooLarge {
            id,
            size: payload.len() as u64,
            limit: MAX_RECORD_BYTES,
        })?;
        for (index, slice) in payload.chunks(MAX_FRAGMENT_BYTES).enumerate() {
            self.push_part(
                id,
                slice,
                Some(Fragment {
                    part: index as u16,
                    last: index + 1 == usize::from(parts),
                }),
            )?;
        }
        Ok(())
    }

    pub fn push_batch(&mut self, batch: Vec<Vec<(ChunkId, Vec<u8>)>>) -> Result<(), Error> {
        let units = batch.into_iter().flatten().collect::<Vec<_>>();
        let total: usize = units.iter().map(|(_, payload)| payload.len()).sum();
        let workers = worker_count(units.len(), total);
        if workers <= 1 {
            for (id, payload) in units {
                self.push(id, &payload)?;
            }
            return Ok(());
        }
        let units = std::sync::Arc::new(units);
        let span = units.len().div_ceil(workers);
        let mut handles = Vec::with_capacity(workers);
        for worker in 0..workers {
            let units = std::sync::Arc::clone(&units);
            let start = worker * span;
            let end = (start + span).min(units.len());
            if start >= end {
                continue;
            }
            handles.push(std::thread::spawn(move || -> Result<ChunkStream, Error> {
                let mut local = ChunkStream::new();
                for index in start..end {
                    let (id, payload) = &units[index];
                    local.push(*id, payload)?;
                }
                Ok(local)
            }));
        }
        for handle in handles {
            let part = handle.join().map_err(|_| {
                Error::Io(std::io::Error::other("chunk compression worker panicked"))
            })??;
            self.buffer.extend_from_slice(&part.buffer);
            self.chunks = self
                .chunks
                .checked_add(part.chunks)
                .ok_or(Error::TooManyChunks(self.chunks))?;
        }
        Ok(())
    }

    fn push_part(
        &mut self,
        id: ChunkId,
        payload: &[u8],
        fragment: Option<Fragment>,
    ) -> Result<(), Error> {
        let raw_len = u32::try_from(payload.len()).map_err(|_| Error::ChunkTooLarge {
            id,
            size: payload.len() as u64,
        })?;
        let compressed = if payload.len() >= COMPRESS_THRESHOLD {
            let compressed = zstd::bulk::compress(payload, COMPRESS_LEVEL)?;
            (compressed.len() < payload.len()).then_some(compressed)
        } else {
            None
        };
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
        let flags = compressed_flag | if fragment.is_some() { FLAG_FRAGMENT } else { 0 };
        let (part, last) = match fragment {
            Some(fragment) => (fragment.part, fragment.last),
            None => (0, false),
        };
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
        Ok(())
    }
}

#[derive(Clone, Copy)]
struct Fragment {
    part: u16,
    last: bool,
}

fn count_records(bytes: &[u8]) -> u32 {
    let mut count = 0u32;
    let mut cursor = 0usize;
    while cursor + CHUNK_HEADER_LEN <= bytes.len() {
        let header = &bytes[cursor..cursor + CHUNK_HEADER_LEN];
        let stored_len = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        cursor += CHUNK_HEADER_LEN + stored_len as usize;
        count = count.saturating_add(1);
    }
    count
}

fn worker_count(units: usize, total_bytes: usize) -> usize {
    if total_bytes < PARALLEL_THRESHOLD_BYTES {
        return 1;
    }
    std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .min(units)
        .max(1)
}
