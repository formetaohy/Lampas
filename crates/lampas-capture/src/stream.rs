use crate::chunk::ChunkId;
use crate::policy::Category;

pub const CHUNK_HEADER_LEN: usize = 24;
pub const FLAG_COMPRESSED: u8 = 1 << 0;
pub const FLAG_FRAGMENT: u8 = 1 << 1;
pub const CATEGORY_SHIFT: u32 = 2;
pub const CATEGORY_MASK: u8 = 0b11 << CATEGORY_SHIFT;
pub const KNOWN_FLAGS: u8 = FLAG_COMPRESSED | FLAG_FRAGMENT | CATEGORY_MASK;
pub const MAX_FRAGMENT_BYTES: usize = 256 * 1024 * 1024;
pub const MAX_RECORD_BYTES: u64 = 4 * 1024 * 1024 * 1024;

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
