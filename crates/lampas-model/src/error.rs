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
    UnknownPixelFormat { code: u16 },
}

pub type Result<T> = std::result::Result<T, Error>;
