use std::io;

use thiserror::Error;

use crate::chunk::ChunkId;
use crate::section::SectionKind;

#[derive(Debug, Error)]
pub enum Error {
    #[error("io: {0}")]
    Io(#[from] io::Error),
    #[error("not a Lampas capture: magic {0:?}")]
    Magic([u8; 8]),
    #[error(
        "capture format version {found} was written by another Lampas build; this build reads version {expected}"
    )]
    Version { expected: u8, found: u8 },
    #[error("capture declares section {0} more than once")]
    DuplicateSection(&'static str),
    #[error("capture sections overlap or the directory is misplaced")]
    SectionOverlap,
    #[error("capture section {0} does not start where the previous section ended")]
    SectionGap(&'static str),
    #[error("capture declares no section")]
    EmptyDirectory,
    #[error("capture declares {0} sections, which exceeds the format limit")]
    SectionCount(usize),
    #[error("capture section entry carries non zero padding")]
    SectionPadding,
    #[error("unknown capture section code {0}")]
    UnknownSection(u8),
    #[error("unknown graphics api code {0}")]
    Api(u8),
    #[error("chunk {id} checksum mismatch")]
    Checksum { id: ChunkId },
    #[error("chunk {id} carries invalid flags")]
    ChunkFlags { id: ChunkId },
    #[error("chunk {id} is too large: {size} bytes")]
    ChunkTooLarge { id: ChunkId, size: u64 },
    #[error("chunk {id} declares {size} payload bytes, which exceeds the {limit} byte chunk limit")]
    ChunkRawTooLarge { id: ChunkId, size: u64, limit: u64 },
    #[error("record {id} spans {size} bytes, which exceeds the {limit} byte record limit")]
    RecordTooLarge { id: ChunkId, size: u64, limit: u64 },
    #[error("capture exceeds the {limit} byte limit while adding {id}")]
    CaptureTooLarge { id: ChunkId, limit: u64 },
    #[error("too many chunks: {0}")]
    TooManyChunks(u32),
    #[error("chunk {id} payload exceeds the stored length")]
    PayloadOverflow { id: ChunkId },
    #[error("chunk {id} payload could not be decompressed")]
    Decompress { id: ChunkId },
    #[error(
        "chunk {id} declares {length} payload bytes at offset {offset} but the capture is only {file} bytes"
    )]
    PayloadBeyondFile {
        id: ChunkId,
        offset: u64,
        length: u64,
        file: u64,
    },
    #[error("read of {length} bytes at offset {offset} runs past the {file} byte file")]
    RangeBeyondFile { offset: u64, length: u64, file: u64 },
    #[error("capture offset {offset} runs past the end {end} of section {section}")]
    OffsetBeyondSection {
        section: &'static str,
        offset: u64,
        end: u64,
    },
    #[error("capture ends without an end marker")]
    MissingEnd,
    #[error("capture ends inside record {id}")]
    TruncatedFragment { id: ChunkId },
    #[error("chunk {id} is fragment part {part}, which overflows the fragment counter")]
    FragmentOverflow { id: ChunkId, part: u16 },
    #[error("content record at offset {offset} is not paired with a content header")]
    ContentPairing { offset: u64 },
    #[error("capture section {0} was not read to its declared end")]
    SectionUndersized(&'static str),
    #[error("capture section {section} ends at {end} bytes, beyond the {file} byte file")]
    SectionBeyondFile {
        section: &'static str,
        end: u64,
        file: u64,
    },
    #[error("chunk {id} at offset {offset} runs past the end of section {section}")]
    ChunkCrossesSection {
        id: ChunkId,
        section: &'static str,
        offset: u64,
    },
    #[error("the end marker sits at offset {offset} but the section directory ends at {expected}")]
    EndNotAtDirectoryEnd { offset: u64, expected: u64 },
    #[error("sections cannot be skipped while the capture is fully verified")]
    SkippedSectionVerification,
    #[error("content cannot be read after the capture was scanned by another pass")]
    ContentAfterScan,
    #[error("capture section {section} declares {declared} chunks but carries {actual}")]
    SectionChunks {
        section: &'static str,
        declared: u64,
        actual: u64,
    },
    #[error("content cannot be read before the capture has been scanned and verified")]
    UnverifiedAccess,
    #[error("content payload for resource {resource} is invalid: {reason}")]
    ContentInvalid { resource: u32, reason: String },
    #[error("capture file hash mismatch")]
    HashMismatch,
    #[error("dedup index is invalid: {0}")]
    DedupIndex(&'static str),
    #[error("dedup block at offset {offset} carries key {key:?} that its index does not expect")]
    DedupKey { offset: u64, key: [u8; 16] },
    #[error("dedup index entry {key:?} points at offset {offset}, which is not a dedup block")]
    DedupOffset { key: [u8; 16], offset: u64 },
    #[error("capture declares {declared} chunks but contains {actual}")]
    ChunkCount { declared: u64, actual: u64 },
    #[error("data after the end marker")]
    TrailingData,
    #[error("capture destination already exists: {0}")]
    DestinationExists(std::path::PathBuf),
    #[error("binary encoding failure: {0}")]
    Binary(#[from] lampas_core::binary::Error),
}

impl Error {
    pub fn duplicate_section(kind: SectionKind) -> Self {
        Self::DuplicateSection(kind.name())
    }
}
