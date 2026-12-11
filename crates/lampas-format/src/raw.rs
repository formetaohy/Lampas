use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use lampas_core::GraphicsApi;
use xxhash_rust::xxh3::Xxh3;

use crate::error::Error;
use crate::policy::Category;
use crate::reader::{
    RawHeader, decode_payload, parse_raw_header, read_directory_checked, read_file_header,
    validate_chunk_sizes, validate_chunk_span,
};
use crate::section::{SectionDirectory, SectionEntry};
use crate::stream::{CHUNK_HEADER_LEN, FLAG_COMPRESSED, FLAG_FRAGMENT, MAX_RECORD_BYTES};

pub struct RawChunk {
    pub id: crate::ChunkId,
    pub category: Category,
    pub flags: u8,
    pub part: u16,
    pub last: bool,
    pub fragmented: bool,
    pub offset: u64,
    pub stored_len: u32,
    pub raw_len: u32,
    pub checksum: u64,
    pub compressed: bool,
}

impl RawChunk {
    pub fn end(&self) -> u64 {
        self.offset
            .saturating_add(CHUNK_HEADER_LEN as u64)
            .saturating_add(u64::from(self.stored_len))
    }

    pub fn header(&self) -> RawHeader {
        RawHeader {
            id: self.id,
            flags: self.flags,
            category: self.category,
            part: self.part,
            last: self.last,
            stored_len: self.stored_len,
            raw_len: self.raw_len,
            checksum: self.checksum,
        }
    }
}

pub struct RawFile {
    pub file: BufReader<File>,
    pub api: GraphicsApi,
    pub directory: SectionDirectory,
    pub file_len: u64,
}

impl RawFile {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let (header, api) = read_file_header(&mut reader, None)?;
        let mut hasher = Xxh3::new();
        let (directory, _, file_len) =
            read_directory_checked(&mut reader, &mut hasher, false, &header)?;
        Ok(Self {
            file: reader,
            api,
            directory,
            file_len,
        })
    }

    pub fn scan(&mut self, section: SectionEntry) -> Result<Vec<RawChunk>, Error> {
        if section.end() > self.file_len {
            return Err(Error::SectionBeyondFile {
                section: section.kind.name(),
                end: section.end(),
                file: self.file_len,
            });
        }
        let declared = section.chunks;
        let capacity = (section.length / CHUNK_HEADER_LEN as u64).max(1);
        if declared > capacity {
            return Err(Error::SectionChunks {
                section: section.kind.name(),
                declared,
                actual: 0,
            });
        }
        let reserve = usize::try_from(declared).map_err(|_| Error::SectionChunks {
            section: section.kind.name(),
            declared,
            actual: 0,
        })?;
        self.file
            .seek(SeekFrom::Start(section.offset))
            .map_err(Error::Io)?;
        let mut chunks = Vec::with_capacity(reserve);
        let mut position = section.offset;
        while position < section.end() {
            let mut raw = [0u8; CHUNK_HEADER_LEN];
            read_exact(&mut self.file, &mut raw)?;
            let header = parse_raw_header(&raw)?;
            validate_chunk_sizes(&header)?;
            let payload_offset = position.saturating_add(CHUNK_HEADER_LEN as u64);
            validate_chunk_span(&header, payload_offset, self.file_len)?;
            let end = payload_offset.saturating_add(u64::from(header.stored_len));
            if end > section.end() {
                return Err(Error::ChunkCrossesSection {
                    id: header.id,
                    section: section.kind.name(),
                    offset: position,
                });
            }
            chunks.push(RawChunk {
                id: header.id,
                category: header.category,
                flags: header.flags,
                part: header.part,
                last: header.last,
                fragmented: header.flags & FLAG_FRAGMENT != 0,
                offset: position,
                stored_len: header.stored_len,
                raw_len: header.raw_len,
                checksum: header.checksum,
                compressed: header.flags & FLAG_COMPRESSED != 0,
            });
            position = end;
            self.file
                .seek(SeekFrom::Start(position))
                .map_err(Error::Io)?;
        }
        if position != section.end() {
            return Err(Error::SectionUndersized(section.kind.name()));
        }
        let actual = chunks.len() as u64;
        if actual != declared {
            return Err(Error::SectionChunks {
                section: section.kind.name(),
                declared,
                actual,
            });
        }
        Ok(chunks)
    }

    pub fn read_range(&mut self, offset: u64, len: u64) -> Result<Vec<u8>, Error> {
        let end = offset.checked_add(len).ok_or(Error::RangeBeyondFile {
            offset,
            length: len,
            file: self.file_len,
        })?;
        if end > self.file_len {
            return Err(Error::RangeBeyondFile {
                offset,
                length: len,
                file: self.file_len,
            });
        }
        let len = usize::try_from(len).map_err(|_| Error::RangeBeyondFile {
            offset,
            length: len,
            file: self.file_len,
        })?;
        self.file.seek(SeekFrom::Start(offset)).map_err(Error::Io)?;
        let mut bytes = vec![0u8; len];
        read_exact(&mut self.file, &mut bytes)?;
        Ok(bytes)
    }

    pub fn chunk_payload(&mut self, chunk: &RawChunk) -> Result<Vec<u8>, Error> {
        let stored = self.read_range(
            chunk.offset.saturating_add(CHUNK_HEADER_LEN as u64),
            u64::from(chunk.stored_len),
        )?;
        decode_payload(&chunk.header(), stored)
    }

    pub fn assembled_payload(
        &mut self,
        chunks: &[RawChunk],
        start: usize,
    ) -> Result<(Vec<u8>, usize), Error> {
        let first = chunks.get(start).ok_or(Error::MissingEnd)?;
        if first.part != 0 {
            return Err(Error::ChunkFlags { id: first.id });
        }
        let mut payload = self.chunk_payload(first)?;
        let mut consumed = 1usize;
        if first.fragmented && !first.last {
            loop {
                let chunk = chunks
                    .get(start + consumed)
                    .ok_or(Error::TruncatedFragment { id: first.id })?;
                let expected = u16::try_from(consumed).map_err(|_| Error::FragmentOverflow {
                    id: first.id,
                    part: u16::MAX,
                })?;
                if chunk.id != first.id || !chunk.fragmented || chunk.part != expected {
                    return Err(Error::ChunkFlags { id: chunk.id });
                }
                let part_payload = self.chunk_payload(chunk)?;
                let total = (payload.len() as u64).saturating_add(part_payload.len() as u64);
                if total > MAX_RECORD_BYTES {
                    return Err(Error::RecordTooLarge {
                        id: first.id,
                        size: total,
                        limit: MAX_RECORD_BYTES,
                    });
                }
                payload.extend_from_slice(&part_payload);
                consumed += 1;
                if chunk.last {
                    break;
                }
            }
        }
        Ok((payload, consumed))
    }
}

fn read_exact(reader: &mut BufReader<File>, buffer: &mut [u8]) -> Result<(), Error> {
    reader.read_exact(buffer).map_err(|error| {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::MissingEnd
        } else {
            Error::Io(error)
        }
    })
}
