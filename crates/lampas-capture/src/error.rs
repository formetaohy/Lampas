use std::io;

use thiserror::Error;

use crate::chunk::ChunkId;
use crate::section::SectionKind;

#[derive(Debug, Error)]
pub enum Error {
    #[error("io failure: {0}")]
    Io(#[from] io::Error),
    #[error("not a Lampas capture: magic {0:?}")]
    Magic([u8; 8]),
    #[error("capture format version {found} is not supported; this build reads {expected}")]
    Version { found: u32, expected: u32 },
    #[error("capture section {section} is version {found}; this build reads {expected}")]
    SectionVersion {
        section: &'static str,
        found: u32,
        expected: u32,
    },
    #[error("capture declares section {0} more than once")]
    DuplicateSection(&'static str),
    #[error("capture sections overlap or the directory is misplaced")]
    SectionOverlap,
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
    #[error("record {id} spans {size} bytes, which exceeds the {limit} byte record limit")]
    RecordTooLarge { id: ChunkId, size: u64, limit: u64 },
    #[error("capture exceeds the {limit} byte limit while adding {id}")]
    CaptureTooLarge { id: ChunkId, limit: u64 },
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
    DestinationExists(std::path::PathBuf),
    #[error("capture stores format version {0}, which this build cannot migrate from")]
    MigrationSource(u32),
    #[error("capture already uses format version {0}")]
    AlreadyCurrent(u32),
    #[error("capture uses format version {0}, which this build cannot read; run lampas migrate")]
    NeedsMigration(u32),
    #[error("binary encoding failure: {0}")]
    Binary(#[from] lampas_core::binary::Error),
}

impl Error {
    pub fn duplicate_section(kind: SectionKind) -> Self {
        Self::DuplicateSection(kind.name())
    }

    pub fn section_version(kind: SectionKind, found: u32, expected: u32) -> Self {
        Self::SectionVersion {
            section: kind.name(),
            found,
            expected,
        }
    }
}
