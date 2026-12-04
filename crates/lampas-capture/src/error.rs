use std::io;
use std::path::PathBuf;

use crate::chunk::ChunkId;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("io failure: {0}")]
    Io(#[from] io::Error),
    #[error("not a Lampas capture: magic {0:?}")]
    Magic([u8; 8]),
    #[error("capture format version {found} is not supported; this build reads {expected}")]
    Version { found: u32, expected: u32 },
    #[error("unknown graphics api code {0}")]
    Api(u8),
    #[error("chunk {id} checksum mismatch")]
    Checksum { id: ChunkId },
    #[error("chunk {id} carries invalid flags")]
    ChunkFlags { id: ChunkId },
    #[error("chunk {id} is too large: {size} bytes")]
    ChunkTooLarge { id: ChunkId, size: u64 },
    #[error("too many chunks: {0}")]
    TooManyChunks(u32),
    #[error("chunk {id} payload exceeds the stored length")]
    PayloadOverflow { id: ChunkId },
    #[error("capture ends without an end marker")]
    MissingEnd,
    #[error("content cannot be read before the capture has been scanned and verified")]
    UnverifiedAccess,
    #[error("capture file hash mismatch")]
    HashMismatch,
    #[error("capture declares {declared} chunks but contains {actual}")]
    ChunkCount { declared: u64, actual: u64 },
    #[error("data after the end marker")]
    TrailingData,
    #[error("capture destination already exists: {0}")]
    DestinationExists(PathBuf),
    #[error("binary encoding failure: {0}")]
    Binary(#[from] lampas_core::binary::Error),
}
