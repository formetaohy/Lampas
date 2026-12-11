use std::fs::File;
use std::io::{BufReader, Seek, SeekFrom};
use std::path::Path;

use crate::chunk::ids;
use crate::error::Error;
use crate::reader::{decode_payload, parse_raw_header, validate_chunk_sizes, validate_chunk_span};
use crate::stream::{CHUNK_HEADER_LEN, FLAG_FRAGMENT, MAX_RECORD_BYTES};

const BUFFER_BYTES: usize = 1 << 20;

pub struct RecordCursor {
    file: BufReader<File>,
    position: u64,
    limit: u64,
    file_len: u64,
    pending: Option<(crate::chunk::ChunkId, u16, Vec<u8>)>,
}

impl RecordCursor {
    pub fn open(path: &Path, offset: u64, limit: u64) -> Result<Self, Error> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let mut reader = BufReader::with_capacity(BUFFER_BYTES, file);
        reader.seek(SeekFrom::Start(offset))?;
        Ok(Self {
            file: reader,
            position: offset,
            limit: limit.min(file_len),
            file_len,
            pending: None,
        })
    }

    pub fn exhausted(&self) -> bool {
        self.position >= self.limit
    }

    pub fn position(&self) -> u64 {
        self.position
    }

    pub fn next_record(&mut self) -> Result<Option<crate::reader::Chunk>, Error> {
        let mut start = None;
        loop {
            if self.position >= self.limit {
                if self.pending.is_some() {
                    return Err(Error::MissingEnd);
                }
                return Ok(None);
            }
            let mut raw_header = [0u8; CHUNK_HEADER_LEN];
            std::io::Read::read_exact(&mut self.file, &mut raw_header).map_err(|error| {
                if error.kind() == std::io::ErrorKind::UnexpectedEof {
                    Error::MissingEnd
                } else {
                    Error::Io(error)
                }
            })?;
            self.position += CHUNK_HEADER_LEN as u64;
            let header = parse_raw_header(&raw_header)?;
            if header.id == ids::END {
                return Err(Error::MissingEnd);
            }
            let record_start = self.position - CHUNK_HEADER_LEN as u64;
            if start.is_none() {
                start = Some(record_start);
            }
            validate_chunk_sizes(&header)?;
            validate_chunk_span(&header, self.position, self.file_len)?;
            if self.position.saturating_add(u64::from(header.stored_len)) > self.limit {
                return Err(Error::MissingEnd);
            }
            let mut stored = vec![0u8; header.stored_len as usize];
            std::io::Read::read_exact(&mut self.file, &mut stored).map_err(Error::Io)?;
            self.position += u64::from(header.stored_len);
            let data = decode_payload(&header, stored)?;
            if header.flags & FLAG_FRAGMENT == 0 {
                if self.pending.take().is_some() {
                    return Err(Error::ChunkFlags { id: header.id });
                }
                return Ok(Some(crate::reader::Chunk {
                    id: header.id,
                    data,
                    offset: start.expect("lampas cursor start is recorded before assembly"),
                }));
            }
            let mut fragment = match self.pending.take() {
                Some((id, next, data)) => {
                    if id != header.id || next != header.part {
                        return Err(Error::ChunkFlags { id: header.id });
                    }
                    (id, next, data)
                }
                None => {
                    if header.part != 0 {
                        return Err(Error::ChunkFlags { id: header.id });
                    }
                    (header.id, 0u16, Vec::new())
                }
            };
            let total = (fragment.2.len() as u64).saturating_add(data.len() as u64);
            if total > MAX_RECORD_BYTES {
                return Err(Error::RecordTooLarge {
                    id: header.id,
                    size: total,
                    limit: MAX_RECORD_BYTES,
                });
            }
            fragment.2.extend_from_slice(&data);
            fragment.1 = header
                .part
                .checked_add(1)
                .ok_or(Error::ChunkFlags { id: header.id })?;
            if !header.last {
                self.pending = Some(fragment);
                continue;
            }
            return Ok(Some(crate::reader::Chunk {
                id: fragment.0,
                data: fragment.2,
                offset: start.expect("lampas cursor start is recorded before assembly"),
            }));
        }
    }
}
