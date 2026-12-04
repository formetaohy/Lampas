use std::path::Path;

use lampas_core::GraphicsApi;

use crate::error::Error;
use crate::reader::CaptureReader;

#[derive(Clone, Copy, Debug)]
pub struct CaptureStats {
    pub api: GraphicsApi,
    pub chunks: u64,
    pub raw_bytes: u64,
    pub stored_bytes: u64,
    pub compressed_chunks: u64,
}

pub fn validate(path: &Path) -> Result<CaptureStats, Error> {
    let mut reader = CaptureReader::open(path)?;
    while reader.next_chunk()?.is_some() {}
    Ok(reader.stats())
}
