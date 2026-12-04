use crate::chunk::ChunkId;
use crate::error::Error;

pub const CHUNK_HEADER_LEN: usize = 24;
pub const FLAG_COMPRESSED: u8 = 1;
const COMPRESS_THRESHOLD: usize = 512;
const COMPRESS_LEVEL: i32 = 3;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Mark {
    offset: usize,
    chunks: u32,
}

#[derive(Default, Clone)]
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
        let (flags, stored) = match &compressed {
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
        self.buffer.extend_from_slice(&id.raw().to_le_bytes());
        self.buffer.push(flags);
        self.buffer.extend_from_slice(&[0, 0, 0]);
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
