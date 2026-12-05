pub mod chunk;
pub mod error;
pub mod policy;
pub mod reader;
pub mod section;
pub mod stream;
pub mod validate;
pub mod writer;

pub use chunk::{ChunkId, END_PAYLOAD_LEN, MAX_CHUNK_BYTES, chunk_id, ids};
pub use error::Error;
pub use policy::{Category, Policy};
pub use reader::{CaptureReader, Chunk, ContentLocation, Verification};
pub use section::{SectionDirectory, SectionEntry, SectionKind};
pub use stream::{
    CHUNK_HEADER_LEN, ChunkStream, FLAG_COMPRESSED, FLAG_FRAGMENT, MAX_RECORD_BYTES, Mark,
    PendingStream, Record, StreamStats,
};
pub use validate::CaptureStats;
pub use writer::{MAGIC, Section, Written, write};
