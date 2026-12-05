use std::path::Path;

use lampas_core::GraphicsApi;

use crate::error::Error;
use crate::policy::Category;
use crate::reader::CaptureReader;
use crate::stream::StreamStats;

#[derive(Clone, Copy, Debug)]
pub struct CaptureStats {
    pub api: GraphicsApi,
    pub chunks: u64,
    pub stream: StreamStats,
}

impl CaptureStats {
    pub fn category(&self, category: Category) -> u64 {
        match category {
            Category::Command => self.stream.command_chunks,
            Category::Geometry => self.stream.geometry_chunks,
            Category::Texture => self.stream.texture_chunks,
            Category::Metadata => self.stream.metadata_chunks,
        }
    }

    pub fn ratio(&self) -> f64 {
        if self.stream.raw_bytes == 0 {
            1.0
        } else {
            self.stream.stored_bytes as f64 / self.stream.raw_bytes as f64
        }
    }
}

pub fn validate(path: &Path) -> Result<CaptureStats, Error> {
    let mut reader = CaptureReader::open(path)?;
    while reader.next_chunk()?.is_some() {}
    Ok(reader.stats())
}
