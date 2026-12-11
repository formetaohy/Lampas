pub mod chunk;
pub mod cursor;
pub mod error;
pub mod policy;
pub mod raw;
pub mod reader;
pub mod section;
pub mod spool;
pub mod stream;
pub mod tail;
pub mod validate;
pub mod writer;

pub use chunk::{ChunkId, END_PAYLOAD_LEN, MAX_CHUNK_BYTES, chunk_id, ids};
pub use cursor::RecordCursor;
pub use error::Error;
pub use policy::{Category, Policy};
pub use raw::{RawChunk, RawFile};
pub use reader::{CaptureReader, Chunk, ContentLocation, ContentSink, Verification};
pub use section::{SectionDirectory, SectionEntry, SectionKind};
pub use spool::{ChunkSpool, Encoded, RecordStream, SpoolTarget};
pub use stream::{
    CHUNK_HEADER_LEN, FLAG_COMPRESSED, FLAG_FRAGMENT, MAX_RECORD_BYTES, Record, StreamStats,
};
pub use tail::{TailCursor, TailStatus};
pub use validate::CaptureStats;
pub use writer::{FORMAT_VERSION, MAGIC, Section, Written, write};
