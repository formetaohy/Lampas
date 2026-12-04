use crate::chunk::ChunkId;
use crate::error::Error;

pub const CHUNK_HEADER_LEN: usize = 24;
pub const FLAG_COMPRESSED: u8 = 1;
pub const FLAG_FRAGMENT: u8 = 2;
pub const MAX_FRAGMENT_BYTES: usize = 256 * 1024 * 1024;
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
        if payload.len() <= MAX_FRAGMENT_BYTES {
            return self.push_part(id, payload, None);
        }
        let parts = payload.len().div_ceil(MAX_FRAGMENT_BYTES);
        if parts > u16::MAX as usize {
            return Err(Error::ChunkTooLarge {
                id,
                size: payload.len() as u64,
            });
        }
        for (index, slice) in payload.chunks(MAX_FRAGMENT_BYTES).enumerate() {
            self.push_part(
                id,
                slice,
                Some(Fragment {
                    part: index as u16,
                    last: index + 1 == parts,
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
        if payload.len() as u64 > crate::chunk::MAX_CHUNK_BYTES {
            return Err(Error::ChunkTooLarge {
                id,
                size: payload.len() as u64,
            });
        }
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
        if stored.len() as u64 > crate::chunk::MAX_CHUNK_BYTES {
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
