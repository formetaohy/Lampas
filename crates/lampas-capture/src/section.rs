use lampas_core::binary::{Reader, Writer};

use crate::error::Error;

pub const SECTION_ENTRY_LEN: usize = 32;
pub const SECTION_VERSION: u32 = 1;
const RESERVED_LEN: usize = 3;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum SectionKind {
    Objects,
    Contents,
    Recordings,
    Frames,
}

impl SectionKind {
    pub const ALL: [SectionKind; 4] = [
        SectionKind::Objects,
        SectionKind::Contents,
        SectionKind::Recordings,
        SectionKind::Frames,
    ];

    pub const fn code(self) -> u8 {
        match self {
            Self::Objects => 0,
            Self::Contents => 1,
            Self::Recordings => 2,
            Self::Frames => 3,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Objects),
            1 => Some(Self::Contents),
            2 => Some(Self::Recordings),
            3 => Some(Self::Frames),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Objects => "objects",
            Self::Contents => "contents",
            Self::Recordings => "recordings",
            Self::Frames => "frames",
        }
    }

    pub const fn version(self) -> u32 {
        match self {
            Self::Contents => 2,
            Self::Objects | Self::Recordings | Self::Frames => SECTION_VERSION,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SectionEntry {
    pub kind: SectionKind,
    pub version: u32,
    pub offset: u64,
    pub length: u64,
    pub chunks: u64,
}

impl SectionEntry {
    pub fn end(&self) -> u64 {
        self.offset.saturating_add(self.length)
    }

    pub fn contains(&self, offset: u64) -> bool {
        offset >= self.offset && offset < self.end()
    }

    fn encode(&self, writer: &mut Writer) {
        writer.u8(self.kind.code());
        writer.u32(self.version);
        writer.u64(self.offset);
        writer.u64(self.length);
        writer.u64(self.chunks);
        writer.bytes(&[0u8; RESERVED_LEN]);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self, Error> {
        let code = reader.u8()?;
        let kind = SectionKind::from_code(code).ok_or(Error::UnknownSection(code))?;
        let version = reader.u32()?;
        let offset = reader.u64()?;
        let length = reader.u64()?;
        let chunks = reader.u64()?;
        for _ in 0..RESERVED_LEN {
            if reader.u8()? != 0 {
                return Err(Error::SectionPadding);
            }
        }
        if version != kind.version() {
            return Err(Error::section_version(kind, version, kind.version()));
        }
        Ok(Self {
            kind,
            version,
            offset,
            length,
            chunks,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SectionDirectory {
    entries: Vec<SectionEntry>,
}

impl SectionDirectory {
    pub fn new(mut entries: Vec<SectionEntry>) -> Result<Self, Error> {
        entries.sort_by_key(|entry| entry.offset);
        for (index, entry) in entries.iter().enumerate() {
            if entries[index + 1..]
                .iter()
                .any(|other| other.kind == entry.kind)
            {
                return Err(Error::duplicate_section(entry.kind));
            }
        }
        for pair in entries.windows(2) {
            if pair[0].end() > pair[1].offset {
                return Err(Error::SectionOverlap);
            }
        }
        Ok(Self { entries })
    }

    pub fn entries(&self) -> &[SectionEntry] {
        &self.entries
    }

    pub fn find(&self, kind: SectionKind) -> Option<SectionEntry> {
        self.entries
            .iter()
            .copied()
            .find(|entry| entry.kind == kind)
    }

    pub fn section_of(&self, offset: u64) -> Option<SectionEntry> {
        self.entries
            .iter()
            .copied()
            .find(|entry| entry.contains(offset))
    }

    pub fn end(&self) -> u64 {
        self.entries
            .iter()
            .map(SectionEntry::end)
            .max()
            .unwrap_or(0)
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<(), Error> {
        writer.count(self.entries.len())?;
        for entry in &self.entries {
            entry.encode(writer);
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self, Error> {
        let count = reader.count()?;
        if count > SectionKind::ALL.len() {
            return Err(Error::SectionCount(count));
        }
        let mut entries = Vec::with_capacity(count);
        for _ in 0..count {
            entries.push(SectionEntry::decode(reader)?);
        }
        Self::new(entries)
    }

    pub fn encoded_len(count: usize) -> usize {
        4 + count * SECTION_ENTRY_LEN
    }
}
