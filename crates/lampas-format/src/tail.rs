use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use xxhash_rust::xxh3::Xxh3;

use crate::chunk::{END_PAYLOAD_LEN, ids};
use crate::error::Error;
use crate::reader::{
    RawHeader, parse_raw_header, read_directory_checked, read_file_header, validate_chunk_sizes,
};
use crate::section::SectionDirectory;
use crate::stream::CHUNK_HEADER_LEN;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TailStatus {
    Pending,
    Complete,
}

pub struct TailCursor {
    file: BufReader<File>,
    directory: SectionDirectory,
    cursor: u64,
    file_len: u64,
    section_index: usize,
    section_count: u64,
    complete: bool,
}

impl TailCursor {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let (header, _api) = read_file_header(&mut reader, None)?;
        let mut hasher = Xxh3::new();
        let (directory, cursor, file_len) =
            read_directory_checked(&mut reader, &mut hasher, false, &header)?;
        Ok(Self {
            file: reader,
            directory,
            cursor,
            file_len,
            section_index: 0,
            section_count: 0,
            complete: false,
        })
    }

    pub fn cursor(&self) -> u64 {
        self.cursor
    }

    pub fn poll(&mut self) -> Result<TailStatus, Error> {
        if self.complete {
            return Ok(TailStatus::Complete);
        }
        self.file_len = self.file.get_ref().metadata()?.len();
        loop {
            if self.section_index < self.directory.entries().len() {
                let section = self.directory.entries()[self.section_index];
                if self.cursor == section.end() {
                    if self.section_count != section.chunks {
                        return Err(Error::SectionChunks {
                            section: section.kind.name(),
                            declared: section.chunks,
                            actual: self.section_count,
                        });
                    }
                    self.section_index += 1;
                    self.section_count = 0;
                    continue;
                }
                if self.cursor < section.offset || self.cursor > section.end() {
                    return Err(Error::SectionGap(section.kind.name()));
                }
                if self.file_len < self.cursor {
                    return Err(Error::RangeBeyondFile {
                        offset: self.cursor,
                        length: CHUNK_HEADER_LEN as u64,
                        file: self.file_len,
                    });
                }
                if self.file_len - self.cursor < CHUNK_HEADER_LEN as u64 {
                    return Ok(TailStatus::Pending);
                }
                let header = self.read_header_at(self.cursor)?;
                validate_chunk_sizes(&header)?;
                if header.id == ids::END {
                    return Err(Error::EndNotAtDirectoryEnd {
                        offset: self.cursor,
                        expected: self.directory.end(),
                    });
                }
                let chunk_end = self
                    .cursor
                    .saturating_add(CHUNK_HEADER_LEN as u64)
                    .saturating_add(u64::from(header.stored_len));
                if chunk_end > section.end() {
                    return Err(Error::ChunkCrossesSection {
                        id: header.id,
                        section: section.kind.name(),
                        offset: self.cursor,
                    });
                }
                if chunk_end > self.file_len {
                    return Ok(TailStatus::Pending);
                }
                self.cursor = chunk_end;
                self.section_count += 1;
                continue;
            }
            let directory_end = self.directory.end();
            if self.cursor != directory_end {
                return Err(Error::EndNotAtDirectoryEnd {
                    offset: self.cursor,
                    expected: directory_end,
                });
            }
            if self.file_len < self.cursor {
                return Err(Error::RangeBeyondFile {
                    offset: self.cursor,
                    length: CHUNK_HEADER_LEN as u64,
                    file: self.file_len,
                });
            }
            if self.file_len - self.cursor < CHUNK_HEADER_LEN as u64 {
                return Ok(TailStatus::Pending);
            }
            let header = self.read_header_at(self.cursor)?;
            if header.id != ids::END {
                return Err(Error::MissingEnd);
            }
            if header.flags != 0
                || header.stored_len != END_PAYLOAD_LEN
                || header.raw_len != END_PAYLOAD_LEN
            {
                return Err(Error::PayloadOverflow { id: header.id });
            }
            let end = self
                .cursor
                .saturating_add(CHUNK_HEADER_LEN as u64)
                .saturating_add(u64::from(END_PAYLOAD_LEN));
            if end > self.file_len {
                return Ok(TailStatus::Pending);
            }
            self.file
                .seek(SeekFrom::Start(
                    self.cursor.saturating_add(CHUNK_HEADER_LEN as u64),
                ))
                .map_err(Error::Io)?;
            let mut payload = [0u8; END_PAYLOAD_LEN as usize];
            read_exact(&mut self.file, &mut payload)?;
            if xxhash_rust::xxh3::xxh3_64(&payload) != header.checksum {
                return Err(Error::Checksum { id: ids::END });
            }
            let declared = u64::from_le_bytes(
                payload[0..8]
                    .try_into()
                    .expect("lampas end payload carries a declared chunk count"),
            );
            let total: u64 = self
                .directory
                .entries()
                .iter()
                .map(|entry| entry.chunks)
                .sum();
            let actual = total.saturating_add(1);
            if declared != actual {
                return Err(Error::ChunkCount { declared, actual });
            }
            if self.file_len > end {
                return Err(Error::TrailingData);
            }
            self.cursor = end;
            self.complete = true;
            return Ok(TailStatus::Complete);
        }
    }

    fn read_header_at(&mut self, offset: u64) -> Result<RawHeader, Error> {
        self.file.seek(SeekFrom::Start(offset)).map_err(Error::Io)?;
        let mut raw = [0u8; CHUNK_HEADER_LEN];
        read_exact(&mut self.file, &mut raw)?;
        parse_raw_header(&raw)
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
