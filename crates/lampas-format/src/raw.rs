use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use lampas_core::GraphicsApi;
use lampas_core::binary::Reader as PayloadReader;

use crate::error::Error;
use crate::policy::Category;
use crate::reader::parse_raw_header;
use crate::section::{SectionDirectory, SectionEntry};
use crate::stream::{CHUNK_HEADER_LEN, FLAG_COMPRESSED, FLAG_FRAGMENT};
use crate::writer::{HEADER_LEN, MAGIC};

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
        let mut header = [0u8; HEADER_LEN];
        reader.read_exact(&mut header).map_err(Error::Io)?;
        if header[..8] != MAGIC {
            return Err(Error::Magic(header[..8].try_into().expect("magic")));
        }
        if header[9] != crate::writer::FORMAT_VERSION {
            return Err(Error::Version {
                expected: crate::writer::FORMAT_VERSION,
                found: header[9],
            });
        }
        let api = GraphicsApi::from_code(header[8]).ok_or(Error::Api(header[8]))?;
        let mut raw = [0u8; CHUNK_HEADER_LEN];
        reader.read_exact(&mut raw).map_err(Error::Io)?;
        let length = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
        let mut payload = vec![0u8; length as usize];
        reader.read_exact(&mut payload).map_err(Error::Io)?;
        let mut body = PayloadReader::new(&payload);
        let directory = SectionDirectory::decode(&mut body)?;
        body.finish()?;
        let file_len = reader.get_ref().metadata()?.len();
        Ok(Self {
            file: reader,
            api,
            directory,
            file_len,
        })
    }

    pub fn scan(&mut self, section: SectionEntry) -> Result<Vec<RawChunk>, Error> {
        self.file
            .seek(SeekFrom::Start(section.offset))
            .map_err(Error::Io)?;
        let mut chunks = Vec::new();
        let mut position = section.offset;
        while position < section.end() {
            let mut raw = [0u8; CHUNK_HEADER_LEN];
            read_exact(&mut self.file, &mut raw)?;
            let header = parse_raw_header(&raw)?;
            let stored = u64::from(header.stored_len);
            self.file
                .seek(SeekFrom::Current(stored as i64))
                .map_err(Error::Io)?;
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
            position = position
                .saturating_add(CHUNK_HEADER_LEN as u64)
                .saturating_add(stored);
        }
        if position != section.end() {
            return Err(Error::SectionUndersized(section.kind.name()));
        }
        Ok(chunks)
    }

    pub fn read_range(&mut self, offset: u64, len: u64) -> Result<Vec<u8>, Error> {
        self.file.seek(SeekFrom::Start(offset)).map_err(Error::Io)?;
        let mut bytes = vec![0u8; len as usize];
        read_exact(&mut self.file, &mut bytes)?;
        Ok(bytes)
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
