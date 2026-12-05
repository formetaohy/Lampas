use lampas_capture::ChunkId;
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("binary encoding failure: {0}")]
    Binary(#[from] lampas_core::binary::Error),
    #[error("unknown record chunk {0}")]
    UnknownChunk(ChunkId),
    #[error("unknown {kind} discriminant {value}")]
    UnknownTag { kind: &'static str, value: u32 },
    #[error("unknown pixel format code {code}")]
    UnknownPixelFormat { code: u32 },
    #[error("{kind} {value} exceeds the {limit} limit the capture format allows")]
    OutOfRange {
        kind: &'static str,
        value: u64,
        limit: u64,
    },
    #[error("{kind} is zero and cannot describe a resource")]
    MissingDimension { kind: &'static str },
    #[error("unsupported {kind} for type {type_id}")]
    UnsupportedLayout { kind: &'static str, type_id: u32 },
}

pub type Result<T> = std::result::Result<T, Error>;
