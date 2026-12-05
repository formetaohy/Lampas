use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use lampas_core::GraphicsApi;
use lampas_core::binary::Reader as PayloadReader;
use xxhash_rust::xxh3::Xxh3;

use crate::chunk::{ChunkId, END_PAYLOAD_LEN, MAX_CHUNK_BYTES, ids};
use crate::error::Error;
use crate::policy::{self, Category};
use crate::section::{SectionDirectory, SectionKind};
use crate::stream::{
    CATEGORY_MASK, CATEGORY_SHIFT, CHUNK_HEADER_LEN, FLAG_COMPRESSED, FLAG_FRAGMENT,
    MAX_RECORD_BYTES, POLICY_VERSION_SHIFT, StreamStats,
};
use crate::validate::CaptureStats;
use crate::writer::{HEADER_LEN, MAGIC};

pub struct Chunk {
    pub id: ChunkId,
    pub data: Vec<u8>,
    pub offset: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct ContentLocation {
    pub resource: u32,
    pub stage: u8,
    pub offset: u64,
}

struct RawHeader {
    id: ChunkId,
    flags: u8,
    category: Category,
    part: u16,
    last: bool,
    stored_len: u32,
    raw_len: u32,
    checksum: u64,
}

struct Fragment {
    id: ChunkId,
    next: u16,
    data: Vec<u8>,
}

pub struct CaptureReader {
    file: BufReader<File>,
    api: GraphicsApi,
    directory: SectionDirectory,
    hasher: Option<Xxh3>,
    position: u64,
    limit: u64,
    pending: Option<Fragment>,
    chunk_count: u64,
    chunks: u64,
    stats: StreamStats,
    finished: bool,
    whole: bool,
    locations: Vec<ContentLocation>,
}

impl CaptureReader {
    pub fn open(path: &Path) -> Result<Self, Error> {
        Self::open_with(path, true)
    }

    pub fn open_content(path: &Path) -> Result<Self, Error> {
        Self::open_with(path, false)
    }

    fn open_with(path: &Path, verifying: bool) -> Result<Self, Error> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut header = [0u8; HEADER_LEN];
        read_exact(&mut reader, &mut header)?;
        if header[..8] != MAGIC {
            return Err(Error::Magic(header[..8].try_into().expect("magic")));
        }
        let version = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        if version != lampas_core::FORMAT_VERSION {
            return Err(Error::Version {
                found: version,
                expected: lampas_core::FORMAT_VERSION,
            });
        }
        let api = GraphicsApi::from_code(header[12]).ok_or(Error::Api(header[12]))?;
        let mut hasher = Xxh3::new();
        if verifying {
            hasher.update(&header);
        }
        let (directory, cursor) = read_directory(&mut reader, &mut hasher, verifying, &header)?;
        let end = directory.end();
        Ok(Self {
            file: reader,
            api,
            directory,
            hasher: verifying.then_some(hasher),
            position: cursor,
            limit: end,
            pending: None,
            chunk_count: 0,
            chunks: 0,
            stats: StreamStats::default(),
            finished: false,
            whole: false,
            locations: Vec::new(),
        })
    }

    pub fn api(&self) -> GraphicsApi {
        self.api
    }

    pub fn directory(&self) -> &SectionDirectory {
        &self.directory
    }

    pub fn locations(&self) -> &[ContentLocation] {
        &self.locations
    }

    pub fn section_of(&self, offset: u64) -> Option<SectionKind> {
        self.directory.section_of(offset).map(|entry| entry.kind)
    }

    pub fn stats(&self) -> CaptureStats {
        CaptureStats {
            api: self.api,
            chunks: self.chunks,
            stream: self.stats,
        }
    }

    pub fn next_chunk(&mut self) -> Result<Option<Chunk>, Error> {
        self.whole = true;
        self.read_next(false)
    }

    pub fn next_chunk_metadata(&mut self) -> Result<Option<Chunk>, Error> {
        self.read_next(true)
    }

    pub fn collect_content(&mut self) -> Result<&[ContentLocation], Error> {
        if self.finished {
            return Ok(&self.locations);
        }
        self.hasher = None;
        if let Some(section) = self.directory.find(SectionKind::Contents) {
            self.seek_to(section.offset)?;
            self.limit = section.end();
            let mut pending_resource = None;
            let mut pending_stage = 0u8;
            while self.position < self.limit {
                let header = self.read_header()?.ok_or(Error::MissingEnd)?;
                self.account(&header);
                let offset = self.position - CHUNK_HEADER_LEN as u64;
                if header.id == ids::CONTENT_HEADER {
                    let data = self.read_payload(&header)?;
                    let mut payload = PayloadReader::new(&data);
                    pending_resource = Some(payload.u32()?);
                    pending_stage = payload.u8()?;
                    payload.finish()?;
                    continue;
                }
                if header.id == ids::CONTENT
                    && (header.flags & FLAG_FRAGMENT == 0 || header.part == 0)
                {
                    if let Some(resource) = pending_resource.take() {
                        self.locations.push(ContentLocation {
                            resource,
                            stage: pending_stage,
                            offset,
                        });
                    }
                    self.skip_payload(&header)?;
                    continue;
                }
                self.skip_payload(&header)?;
            }
        }
        self.seek_to(self.directory.end())?;
        self.limit = u64::MAX;
        let header = self.read_header()?.ok_or(Error::MissingEnd)?;
        if header.id != ids::END {
            return Err(Error::MissingEnd);
        }
        self.read_end(&header)?;
        Ok(&self.locations)
    }
    pub fn read_record_at(&mut self, offset: u64) -> Result<Chunk, Error> {
        if !self.finished {
            return Err(Error::UnverifiedAccess);
        }
        let start = offset;
        self.seek_to(offset)?;
        loop {
            let header = self.read_header()?.ok_or(Error::MissingEnd)?;
            if header.id == ids::END {
                return Err(Error::MissingEnd);
            }
            self.account(&header);
            let data = self.read_payload(&header)?;
            let complete = header.flags & FLAG_FRAGMENT == 0 || header.last;
            let mut assembled = self.assemble(&header, data)?;
            if complete {
                assembled.offset = start;
                return Ok(assembled);
            }
        }
    }

    fn read_next(&mut self, metadata: bool) -> Result<Option<Chunk>, Error> {
        loop {
            if self.finished {
                return Ok(None);
            }
            if self.position >= self.limit {
                self.seek_to(self.directory.end())?;
                self.limit = u64::MAX;
            }
            let Some(header) = self.read_header()? else {
                return Err(Error::MissingEnd);
            };
            if header.id == ids::END {
                return self.read_end(&header);
            }
            self.account(&header);
            if metadata && (header.id == ids::CONTENT || header.id == ids::CONTENT_HEADER) {
                self.skip_payload(&header)?;
                continue;
            }
            let offset = self.position - CHUNK_HEADER_LEN as u64;
            let data = self.read_payload(&header)?;
            let complete = header.flags & FLAG_FRAGMENT == 0 || header.last;
            let assembled = self.assemble(&header, data)?;
            if complete {
                let mut assembled = assembled;
                assembled.offset = offset;
                return Ok(Some(assembled));
            }
        }
    }

    fn read_end(&mut self, header: &RawHeader) -> Result<Option<Chunk>, Error> {
        let mut payload = [0u8; END_PAYLOAD_LEN as usize];
        read_exact(&mut self.file, &mut payload)?;
        self.position += END_PAYLOAD_LEN as u64;
        if xxhash_rust::xxh3::xxh3_64(&payload) != header.checksum {
            return Err(Error::Checksum { id: ids::END });
        }
        let mut trailing = [0u8; 1];
        if self.file.read(&mut trailing)? != 0 {
            return Err(Error::TrailingData);
        }
        let mut reader = PayloadReader::new(&payload);
        let declared = reader.u64()?;
        let mut digest = [0u8; 16];
        for byte in &mut digest {
            *byte = reader.u8()?;
        }
        reader.finish()?;
        let actual = if self.whole {
            self.chunk_count + 1
        } else {
            declared
        };
        if declared != actual {
            return Err(Error::ChunkCount { declared, actual });
        }
        if self.whole
            && let Some(hasher) = self.hasher.as_ref()
            && hasher.digest128().to_le_bytes() != digest
        {
            return Err(Error::HashMismatch);
        }
        self.finished = true;
        Ok(None)
    }

    fn assemble(&mut self, header: &RawHeader, data: Vec<u8>) -> Result<Chunk, Error> {
        if header.flags & FLAG_FRAGMENT == 0 {
            if let Some(pending) = self.pending.take() {
                return Err(Error::ChunkFlags { id: pending.id });
            }
            return Ok(Chunk {
                id: header.id,
                data,
                offset: 0,
            });
        }
        let mut fragment = match self.pending.take() {
            Some(pending) => {
                if pending.id != header.id || pending.next != header.part {
                    return Err(Error::ChunkFlags { id: header.id });
                }
                pending
            }
            None => {
                if header.part != 0 {
                    return Err(Error::ChunkFlags { id: header.id });
                }
                Fragment {
                    id: header.id,
                    next: 0,
                    data: Vec::new(),
                }
            }
        };
        let total = (fragment.data.len() as u64).saturating_add(data.len() as u64);
        if total > MAX_RECORD_BYTES {
            return Err(Error::RecordTooLarge {
                id: header.id,
                size: total,
                limit: MAX_RECORD_BYTES,
            });
        }
        fragment.data.extend_from_slice(&data);
        fragment.next = header
            .part
            .checked_add(1)
            .ok_or(Error::ChunkFlags { id: header.id })?;
        if !header.last {
            self.pending = Some(fragment);
            return Ok(Chunk {
                id: header.id,
                data: Vec::new(),
                offset: 0,
            });
        }
        Ok(Chunk {
            id: fragment.id,
            data: fragment.data,
            offset: 0,
        })
    }

    fn read_header(&mut self) -> Result<Option<RawHeader>, Error> {
        let mut raw_header = [0u8; CHUNK_HEADER_LEN];
        match read_exact(&mut self.file, &mut raw_header) {
            Ok(()) => {}
            Err(Error::MissingEnd) => return Ok(None),
            Err(error) => return Err(error),
        }
        self.position += CHUNK_HEADER_LEN as u64;
        let id = ChunkId::from_raw(u32::from_le_bytes([
            raw_header[0],
            raw_header[1],
            raw_header[2],
            raw_header[3],
        ]));
        let flags = raw_header[4];
        let payload_flags = flags & (FLAG_COMPRESSED | FLAG_FRAGMENT);
        let category = Category::from_code((flags & CATEGORY_MASK) >> CATEGORY_SHIFT)
            .ok_or(Error::ChunkFlags { id })?;
        let version = flags >> POLICY_VERSION_SHIFT;
        if version != policy::VERSION {
            return Err(Error::PolicyVersion {
                id,
                found: version,
                expected: policy::VERSION,
            });
        }
        let part = u16::from_le_bytes([raw_header[5], raw_header[6]]);
        let last = raw_header[7];
        if payload_flags & FLAG_FRAGMENT == 0 && (part != 0 || last != 0) {
            return Err(Error::ChunkFlags { id });
        }
        if last > 1 {
            return Err(Error::ChunkFlags { id });
        }
        let stored_len =
            u32::from_le_bytes([raw_header[8], raw_header[9], raw_header[10], raw_header[11]]);
        let raw_len = u32::from_le_bytes([
            raw_header[12],
            raw_header[13],
            raw_header[14],
            raw_header[15],
        ]);
        let checksum = u64::from_le_bytes([
            raw_header[16],
            raw_header[17],
            raw_header[18],
            raw_header[19],
            raw_header[20],
            raw_header[21],
            raw_header[22],
            raw_header[23],
        ]);
        if id == ids::END {
            if payload_flags != 0 || stored_len != END_PAYLOAD_LEN || raw_len != END_PAYLOAD_LEN {
                return Err(Error::PayloadOverflow { id });
            }
        } else if u64::from(stored_len) > MAX_CHUNK_BYTES || u64::from(raw_len) > MAX_CHUNK_BYTES {
            return Err(Error::ChunkTooLarge {
                id,
                size: u64::from(stored_len.max(raw_len)),
            });
        }
        if let Some(hasher) = self.hasher.as_mut()
            && id != ids::END
        {
            hasher.update(&raw_header);
        }
        Ok(Some(RawHeader {
            id,
            flags: payload_flags,
            category,
            part,
            last: last == 1,
            stored_len,
            raw_len,
            checksum,
        }))
    }

    fn account(&mut self, header: &RawHeader) {
        self.chunk_count += 1;
        self.stats.account(
            header.category,
            u64::from(header.raw_len),
            u64::from(header.stored_len),
            header.flags & FLAG_COMPRESSED != 0,
        );
        if header.id != ids::END {
            self.chunks += 1;
        }
    }

    fn read_payload(&mut self, header: &RawHeader) -> Result<Vec<u8>, Error> {
        let mut stored = vec![0u8; header.stored_len as usize];
        read_exact(&mut self.file, &mut stored)?;
        self.position += u64::from(header.stored_len);
        if let Some(hasher) = self.hasher.as_mut() {
            hasher.update(&stored);
        }
        let data = if header.flags & FLAG_COMPRESSED != 0 {
            zstd::bulk::decompress(&stored, header.raw_len as usize)?
        } else {
            stored
        };
        if data.len() != header.raw_len as usize {
            return Err(Error::PayloadOverflow { id: header.id });
        }
        if xxhash_rust::xxh3::xxh3_64(&data) != header.checksum {
            return Err(Error::Checksum { id: header.id });
        }
        Ok(data)
    }

    fn skip_payload(&mut self, header: &RawHeader) -> Result<(), Error> {
        let length = u64::from(header.stored_len);
        self.position += length;
        if let Some(hasher) = self.hasher.as_mut() {
            let mut remaining = length;
            let mut scratch = [0u8; 64 * 1024];
            while remaining > 0 {
                let chunk = remaining.min(scratch.len() as u64) as usize;
                read_exact(&mut self.file, &mut scratch[..chunk])?;
                hasher.update(&scratch[..chunk]);
                remaining -= chunk as u64;
            }
        } else {
            self.file.seek(SeekFrom::Current(length as i64))?;
        }
        Ok(())
    }

    fn seek_to(&mut self, offset: u64) -> Result<(), Error> {
        self.file.seek(SeekFrom::Start(offset))?;
        self.position = offset;
        self.pending = None;
        Ok(())
    }
}

fn read_directory(
    reader: &mut BufReader<File>,
    hasher: &mut Xxh3,
    verifying: bool,
    header: &[u8; HEADER_LEN],
) -> Result<(SectionDirectory, u64), Error> {
    let offset = u64::from_le_bytes(header[16..24].try_into().expect("offset"));
    let length = u32::from_le_bytes(header[24..28].try_into().expect("length"));
    if offset != HEADER_LEN as u64 {
        return Err(Error::SectionOverlap);
    }
    if length as usize > SectionDirectory::encoded_len(SectionKind::ALL.len()) {
        return Err(Error::SectionCount(length as usize));
    }
    let mut raw = [0u8; CHUNK_HEADER_LEN];
    read_exact(reader, &mut raw)?;
    let id = ChunkId::from_raw(u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]));
    if id != ids::SECTION_DIRECTORY {
        return Err(Error::ChunkFlags { id });
    }
    let flags = raw[4];
    if flags & (FLAG_COMPRESSED | FLAG_FRAGMENT) != 0 {
        return Err(Error::ChunkFlags { id });
    }
    if flags >> POLICY_VERSION_SHIFT != policy::VERSION {
        return Err(Error::PolicyVersion {
            id,
            found: flags >> POLICY_VERSION_SHIFT,
            expected: policy::VERSION,
        });
    }
    let stored_len = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]);
    let raw_len = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
    if stored_len != length || raw_len != length {
        return Err(Error::PayloadOverflow { id });
    }
    let mut payload = vec![0u8; length as usize];
    read_exact(reader, &mut payload)?;
    let checksum = u64::from_le_bytes(raw[16..24].try_into().expect("checksum"));
    if xxhash_rust::xxh3::xxh3_64(&payload) != checksum {
        return Err(Error::Checksum { id });
    }
    if verifying {
        hasher.update(&raw);
        hasher.update(&payload);
    }
    let mut body = PayloadReader::new(&payload);
    let directory = SectionDirectory::decode(&mut body)?;
    Ok((
        directory,
        offset + (CHUNK_HEADER_LEN + length as usize) as u64,
    ))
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
