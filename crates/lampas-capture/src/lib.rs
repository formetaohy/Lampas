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
pub use reader::{CaptureReader, Chunk, ContentLocation};
pub use section::{SectionDirectory, SectionEntry, SectionKind};
pub use stream::{
    CHUNK_HEADER_LEN, ChunkStream, FLAG_COMPRESSED, FLAG_FRAGMENT, MAX_RECORD_BYTES, Mark,
    StreamStats,
};
pub use validate::{CaptureStats, validate};
pub use writer::{MAGIC, Section, Written, write};

pub fn decode_payload(record: &[u8]) -> Result<Vec<u8>, Error> {
    let id = ChunkId::from_raw(u32::from_le_bytes(
        record
            .get(..4)
            .and_then(|head| head.try_into().ok())
            .ok_or(Error::MissingEnd)?,
    ));
    let flags = *record.get(4).ok_or(Error::MissingEnd)?;
    let stored_len = u32::from_le_bytes(
        record
            .get(8..12)
            .and_then(|value| value.try_into().ok())
            .ok_or(Error::MissingEnd)?,
    ) as usize;
    let raw_len = u32::from_le_bytes(
        record
            .get(12..16)
            .and_then(|value| value.try_into().ok())
            .ok_or(Error::MissingEnd)?,
    ) as usize;
    let stored = record
        .get(CHUNK_HEADER_LEN..CHUNK_HEADER_LEN + stored_len)
        .ok_or(Error::MissingEnd)?;
    let data = if flags & FLAG_COMPRESSED != 0 {
        let decompressed = zstd::bulk::decompress(stored, raw_len)?;
        if decompressed.len() != raw_len {
            return Err(Error::PayloadOverflow { id });
        }
        decompressed
    } else {
        stored.to_vec()
    };
    if data.len() != raw_len {
        return Err(Error::PayloadOverflow { id });
    }
    Ok(data)
}

pub fn record_len(record: &[u8]) -> Option<usize> {
    let stored_len = u32::from_le_bytes(record.get(8..12)?.try_into().ok()?) as usize;
    Some(CHUNK_HEADER_LEN + stored_len)
}
