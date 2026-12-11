use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::Path;

use lampas_core::GraphicsApi;
use lampas_core::binary::Reader as PayloadReader;
use xxhash_rust::xxh3::Xxh3;

use crate::chunk::{ChunkId, END_PAYLOAD_LEN, MAX_CHUNK_BYTES, ids};
use crate::error::Error;
use crate::policy::Category;
use crate::section::{SectionDirectory, SectionKind};
use crate::stream::{
    CATEGORY_MASK, CATEGORY_SHIFT, CHUNK_HEADER_LEN, FLAG_COMPRESSED, FLAG_FRAGMENT, KNOWN_FLAGS,
    MAX_FRAGMENT_BYTES, MAX_RECORD_BYTES, StreamStats,
};
use crate::validate::CaptureStats;
use crate::writer::{HEADER_LEN, MAGIC};

const MAX_CHUNK_RAW_BYTES: u64 = MAX_FRAGMENT_BYTES as u64;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verification {
    Complete,
    Structural,
    Content,
}

pub struct Chunk {
    pub id: ChunkId,
    pub data: Vec<u8>,
    pub offset: u64,
}

pub trait ContentSink {
    fn begin(&mut self);

    fn fragment(&mut self, payload: &[u8]);

    fn end(&mut self, resource: u32, frame: u32, stage: u8) -> Result<(), String>;
}

#[derive(Clone, Copy, Debug)]
pub struct ContentLocation {
    pub resource: u32,
    pub stage: u8,
    pub frame: u32,
    pub offset: u64,
}

pub struct RawHeader {
    pub id: ChunkId,
    pub flags: u8,
    pub category: Category,
    pub part: u16,
    pub last: bool,
    pub stored_len: u32,
    pub raw_len: u32,
    pub checksum: u64,
}

pub fn parse_raw_header(raw_header: &[u8; CHUNK_HEADER_LEN]) -> Result<RawHeader, Error> {
    let id = ChunkId::from_raw(u32::from_le_bytes([
        raw_header[0],
        raw_header[1],
        raw_header[2],
        raw_header[3],
    ]));
    let flags = raw_header[4];
    let payload_flags = flags & (FLAG_COMPRESSED | FLAG_FRAGMENT);
    if flags & !KNOWN_FLAGS != 0 {
        return Err(Error::ChunkFlags { id });
    }
    let category = Category::from_code((flags & CATEGORY_MASK) >> CATEGORY_SHIFT)
        .ok_or(Error::ChunkFlags { id })?;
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
    Ok(RawHeader {
        id,
        flags: payload_flags,
        category,
        part,
        last: last == 1,
        stored_len,
        raw_len,
        checksum,
    })
}

pub(crate) fn validate_chunk_sizes(header: &RawHeader) -> Result<(), Error> {
    if u64::from(header.raw_len) > MAX_CHUNK_RAW_BYTES {
        return Err(Error::ChunkRawTooLarge {
            id: header.id,
            size: u64::from(header.raw_len),
            limit: MAX_CHUNK_RAW_BYTES,
        });
    }
    if u64::from(header.stored_len) > MAX_CHUNK_BYTES {
        return Err(Error::ChunkTooLarge {
            id: header.id,
            size: u64::from(header.stored_len),
        });
    }
    Ok(())
}

pub(crate) fn validate_chunk_span(
    header: &RawHeader,
    payload_offset: u64,
    file_len: u64,
) -> Result<(), Error> {
    if payload_offset.saturating_add(u64::from(header.stored_len)) > file_len {
        return Err(Error::PayloadBeyondFile {
            id: header.id,
            offset: payload_offset,
            length: u64::from(header.stored_len),
            file: file_len,
        });
    }
    Ok(())
}

pub fn decode_payload(header: &RawHeader, stored: Vec<u8>) -> Result<Vec<u8>, Error> {
    validate_chunk_sizes(header)?;
    if stored.len() as u64 != u64::from(header.stored_len) {
        return Err(Error::PayloadOverflow { id: header.id });
    }
    let data = if header.flags & FLAG_COMPRESSED != 0 {
        zstd::bulk::decompress(&stored, header.raw_len as usize)
            .map_err(|_| Error::Decompress { id: header.id })?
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

struct Fragment {
    id: ChunkId,
    next: u16,
    data: Vec<u8>,
}

enum Assembled {
    Partial,
    Complete(Chunk),
}

pub struct CaptureReader {
    file: BufReader<File>,
    api: GraphicsApi,
    directory: SectionDirectory,
    verification: Verification,
    hasher: Option<Xxh3>,
    position: u64,
    limit: u64,
    file_len: u64,
    pending: Option<Fragment>,
    chunk_count: u64,
    chunks: u64,
    skipped: BTreeSet<SectionKind>,
    content_pending: Option<(u32, u32, u8)>,
    content_next_part: Option<u16>,
    section_counts: BTreeMap<SectionKind, u64>,
    stats: StreamStats,
    finished: bool,
    content_collected: bool,
    locations: Vec<ContentLocation>,
    content_sink: Option<Box<dyn ContentSink>>,
    skip_commands: bool,
    dedup: DedupFacts,
}

const DEDUP_CACHE_LIMIT_BYTES: u64 = 256 << 20;

#[derive(Default)]
struct DedupFacts {
    blocks: BTreeSet<u64>,
    index_offset: Option<u64>,
    index_stored_len: u32,
    entries: std::collections::HashMap<[u8; 16], u64>,
    cache: std::collections::HashMap<[u8; 16], std::sync::Arc<Vec<u8>>>,
    cache_bytes: u64,
}

impl CaptureReader {
    pub fn open(path: &Path, verification: Verification) -> Result<Self, Error> {
        Self::open_with_sink(path, verification, None)
    }

    pub fn open_with_sink(
        path: &Path,
        verification: Verification,
        content_sink: Option<Box<dyn ContentSink>>,
    ) -> Result<Self, Error> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut hasher = Xxh3::new();
        let hashing = verification == Verification::Complete;
        let (header, api) = read_file_header(&mut reader, hashing.then_some(&mut hasher))?;
        let (directory, cursor, file_len) =
            read_directory_checked(&mut reader, &mut hasher, hashing, &header)?;
        let end = directory.end();
        Ok(Self {
            file: reader,
            api,
            directory,
            verification,
            hasher: hashing.then_some(hasher),
            position: cursor,
            limit: end,
            file_len,
            pending: None,
            chunk_count: 0,
            chunks: 1,
            skipped: BTreeSet::new(),
            content_pending: None,
            content_next_part: None,
            section_counts: BTreeMap::new(),
            stats: StreamStats::default(),
            finished: false,
            content_collected: false,
            locations: Vec::new(),
            content_sink,
            skip_commands: false,
            dedup: DedupFacts::default(),
        })
    }

    pub fn skip_command_payloads(&mut self) {
        self.skip_commands = true;
    }

    pub fn skip_section(&mut self, kind: SectionKind) -> Result<(), Error> {
        if self.verification == Verification::Complete {
            return Err(Error::SkippedSectionVerification);
        }
        self.skipped.insert(kind);
        Ok(())
    }

    pub fn api(&self) -> GraphicsApi {
        self.api
    }

    pub fn directory(&self) -> &SectionDirectory {
        &self.directory
    }

    pub fn stats(&self) -> CaptureStats {
        CaptureStats {
            api: self.api,
            chunks: self.chunks,
            stream: self.stats,
        }
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    pub fn next_metadata_chunk(&mut self) -> Result<Option<Chunk>, Error> {
        self.read_next()
    }

    pub fn collect_content(&mut self) -> Result<&[ContentLocation], Error> {
        if self.content_collected {
            return Ok(&self.locations);
        }
        if self.verification != Verification::Content {
            return Err(Error::UnverifiedAccess);
        }
        if self.finished {
            return Err(Error::ContentAfterScan);
        }
        if let Some(section) = self.directory.find(SectionKind::Contents) {
            self.seek_to(section.offset)?;
            self.limit = section.end();
            let mut pending: Option<(u32, u32, u8)> = None;
            while self.position < self.limit {
                let header = self.read_header()?.ok_or(Error::MissingEnd)?;
                let offset = self.position - CHUNK_HEADER_LEN as u64;
                if header.id == ids::DEDUP_BLOCK {
                    self.dedup.blocks.insert(offset);
                    self.skip_payload(&header)?;
                    continue;
                }
                if header.id == ids::DEDUP_INDEX {
                    self.dedup.index_offset = Some(offset);
                    self.dedup.index_stored_len = header.stored_len;
                    let data = self.read_payload(&header)?;
                    self.parse_dedup_index(&data)?;
                    continue;
                }
                if header.id == ids::CONTENT_HEADER {
                    if pending.is_some() {
                        return Err(Error::ContentPairing { offset });
                    }
                    let data = self.read_payload(&header)?;
                    let mut payload = PayloadReader::new(&data);
                    let resource = payload.u32()?;
                    let frame = payload.u32()?;
                    let stage = payload.u8()?;
                    payload.finish()?;
                    pending = Some((resource, frame, stage));
                    continue;
                }
                if header.id == ids::CONTENT
                    && (header.flags & FLAG_FRAGMENT == 0 || header.part == 0)
                {
                    let (resource, frame, stage) =
                        pending.take().ok_or(Error::ContentPairing { offset })?;
                    self.locations.push(ContentLocation {
                        resource,
                        stage,
                        frame,
                        offset,
                    });
                    self.skip_payload(&header)?;
                    continue;
                }
                self.skip_payload(&header)?;
            }
            if self.position != self.limit {
                return Err(Error::SectionUndersized(SectionKind::Contents.name()));
            }
            if pending.is_some() {
                return Err(Error::ContentPairing { offset: self.limit });
            }
            self.validate_dedup_index(
                self.limit.saturating_sub(
                    u64::from(self.dedup.index_stored_len) + CHUNK_HEADER_LEN as u64,
                ),
            )?;
        }
        self.seek_to(self.directory.end())?;
        self.limit = u64::MAX;
        let header = self.read_header()?.ok_or(Error::MissingEnd)?;
        if header.id != ids::END {
            return Err(Error::MissingEnd);
        }
        self.read_end(&header)?;
        self.content_collected = true;
        Ok(&self.locations)
    }

    fn validate_dedup_index(&self, last_chunk_offset: u64) -> Result<(), Error> {
        if self.dedup.index_offset.is_none() {
            if self.dedup.blocks.is_empty() {
                return Ok(());
            }
            return Err(Error::DedupIndex(
                "the capture carries dedup blocks without an index",
            ));
        }
        if self.dedup.index_offset != Some(last_chunk_offset) {
            return Err(Error::DedupIndex(
                "the dedup index is not the final chunk of the contents section",
            ));
        }
        for (key, offset) in &self.dedup.entries {
            if !self.dedup.blocks.contains(offset) {
                return Err(Error::DedupOffset {
                    key: *key,
                    offset: *offset,
                });
            }
        }
        Ok(())
    }

    pub fn read_record_at(&mut self, offset: u64) -> Result<Chunk, Error> {
        if !self.finished {
            return Err(Error::UnverifiedAccess);
        }
        self.seek_to(offset)?;
        let mut start = None;
        loop {
            let header = self.read_header()?.ok_or(Error::MissingEnd)?;
            if header.id == ids::END {
                return Err(Error::MissingEnd);
            }
            self.account(&header);
            if start.is_none() {
                start = Some(self.position - CHUNK_HEADER_LEN as u64);
            }
            let data = self.read_payload(&header)?;
            match self.assemble(&header, data)? {
                Assembled::Partial => continue,
                Assembled::Complete(mut chunk) => {
                    chunk.offset = start.expect("lampas record start is recorded before assembly");
                    return Ok(chunk);
                }
            }
        }
    }

    fn read_next(&mut self) -> Result<Option<Chunk>, Error> {
        let mut start = None;
        loop {
            if self.finished {
                return Ok(None);
            }
            if let Some(section) = self.directory.section_of(self.position)
                && self.skipped.contains(&section.kind)
            {
                self.seek_to(section.end())?;
                start = None;
                continue;
            }
            if self.position >= self.limit {
                self.seek_to(self.directory.end())?;
                self.limit = u64::MAX;
                start = None;
            }
            let Some(header) = self.read_header()? else {
                return Err(Error::MissingEnd);
            };
            if header.id == ids::END {
                let offset = self.position - CHUNK_HEADER_LEN as u64;
                if offset != self.directory.end() {
                    return Err(Error::EndNotAtDirectoryEnd {
                        offset,
                        expected: self.directory.end(),
                    });
                }
                return self.read_end(&header);
            }
            self.account(&header);
            let offset = self.position - CHUNK_HEADER_LEN as u64;
            if header.id == ids::DEDUP_BLOCK {
                self.dedup.blocks.insert(offset);
            } else if header.id == ids::DEDUP_INDEX {
                self.dedup.index_offset = Some(offset);
                self.dedup.index_stored_len = header.stored_len;
            }
            if header.id == ids::CONTENT
                || header.id == ids::CONTENT_HEADER
                || header.id == ids::CONTENT_SUMMARY
                || header.id == ids::DEDUP_BLOCK
                || header.id == ids::DEDUP_INDEX
            {
                if header.id == ids::DEDUP_INDEX && self.verification != Verification::Complete {
                    let data = self.read_payload(&header)?;
                    self.parse_dedup_index(&data)?;
                    start = None;
                    continue;
                }
                let summary = if self.verification == Verification::Complete {
                    self.verify_content_chunk(&header, offset)?
                } else if header.id == ids::CONTENT_SUMMARY {
                    Some(self.read_payload(&header)?)
                } else {
                    self.skip_payload(&header)?;
                    None
                };
                let Some(data) = summary else {
                    start = None;
                    continue;
                };
                if header.flags & FLAG_FRAGMENT != 0 {
                    return Err(Error::ChunkFlags { id: header.id });
                }
                return Ok(Some(Chunk {
                    id: header.id,
                    data,
                    offset,
                }));
            }
            if self.skip_commands && header.id == ids::COMMAND {
                self.skip_payload(&header)?;
                continue;
            }
            if start.is_none() {
                start = Some(offset);
            }
            let data = self.read_payload(&header)?;
            match self.assemble(&header, data)? {
                Assembled::Partial => continue,
                Assembled::Complete(mut chunk) => {
                    chunk.offset = start.expect("lampas record start is recorded before assembly");
                    return Ok(Some(chunk));
                }
            }
        }
    }

    fn verify_content_chunk(
        &mut self,
        header: &RawHeader,
        offset: u64,
    ) -> Result<Option<Vec<u8>>, Error> {
        match header.id {
            ids::CONTENT_HEADER => {
                if self.content_pending.is_some() || self.content_next_part.is_some() {
                    return Err(Error::ContentPairing { offset });
                }
                let data = self.read_payload(header)?;
                let mut payload = PayloadReader::new(&data);
                let resource = payload.u32()?;
                let frame = payload.u32()?;
                let stage = payload.u8()?;
                payload.finish()?;
                self.content_pending = Some((resource, frame, stage));
                if let Some(sink) = self.content_sink.as_mut() {
                    sink.begin();
                }
                Ok(None)
            }
            ids::CONTENT => {
                let Some((resource, frame, stage)) = self.content_pending else {
                    return Err(Error::ContentPairing { offset });
                };
                let expected = self.content_next_part.unwrap_or(0);
                if header.part != expected {
                    return Err(Error::TruncatedFragment { id: header.id });
                }
                let data = self.read_payload(header)?;
                if let Some(sink) = self.content_sink.as_mut() {
                    sink.fragment(&data);
                }
                if header.last || header.flags & FLAG_FRAGMENT == 0 {
                    if let Some(sink) = self.content_sink.as_mut() {
                        sink.end(resource, frame, stage)
                            .map_err(|reason| Error::ContentInvalid { resource, reason })?;
                    }
                    self.content_pending = None;
                    self.content_next_part = None;
                } else {
                    self.content_next_part =
                        Some(header.part.checked_add(1).ok_or(Error::FragmentOverflow {
                            id: header.id,
                            part: header.part,
                        })?);
                }
                Ok(None)
            }
            ids::CONTENT_SUMMARY => {
                if self.content_pending.is_none() {
                    return Err(Error::ContentPairing { offset });
                }
                self.read_payload(header).map(Some)
            }
            ids::DEDUP_BLOCK => {
                self.skip_payload(header)?;
                Ok(None)
            }
            ids::DEDUP_INDEX => {
                let data = self.read_payload(header)?;
                self.parse_dedup_index(&data)?;
                Ok(None)
            }
            _ => {
                self.read_payload(header)?;
                Ok(None)
            }
        }
    }

    fn parse_dedup_index(&mut self, data: &[u8]) -> Result<(), Error> {
        let mut reader = PayloadReader::new(data);
        let count = reader
            .u32()
            .map_err(|_| Error::DedupIndex("the dedup index is truncated"))?
            as usize;
        for _ in 0..count {
            let mut key = [0u8; 16];
            for byte in &mut key {
                *byte = reader
                    .u8()
                    .map_err(|_| Error::DedupIndex("the dedup index is truncated"))?;
            }
            let offset = reader
                .u64()
                .map_err(|_| Error::DedupIndex("the dedup index is truncated"))?;
            if self.dedup.entries.insert(key, offset).is_some() {
                return Err(Error::DedupIndex("the dedup index repeats a key"));
            }
        }
        if reader.finish().is_err() {
            return Err(Error::DedupIndex("the dedup index carries trailing bytes"));
        }
        Ok(())
    }

    pub fn read_block(&mut self, key: &[u8; 16]) -> Result<std::sync::Arc<Vec<u8>>, Error> {
        if !self.finished {
            return Err(Error::UnverifiedAccess);
        }
        if let Some(cached) = self.dedup.cache.get(key) {
            return Ok(std::sync::Arc::clone(cached));
        }
        let Some(&offset) = self.dedup.entries.get(key) else {
            return Err(Error::DedupOffset {
                key: *key,
                offset: 0,
            });
        };
        if !self.dedup.blocks.contains(&offset) {
            return Err(Error::DedupOffset { key: *key, offset });
        }
        self.seek_to(offset)?;
        let header = self.read_header()?.ok_or(Error::MissingEnd)?;
        if header.id != ids::DEDUP_BLOCK {
            return Err(Error::DedupOffset { key: *key, offset });
        }
        let stored = self.read_payload(&header)?;
        if stored.len() < 16 {
            return Err(Error::DedupIndex(
                "a dedup block payload is shorter than its key",
            ));
        }
        let (stored_key, data) = stored.split_at(16);
        if stored_key != key {
            return Err(Error::DedupKey {
                offset,
                key: key.to_owned(),
            });
        }
        if xxhash_rust::xxh3::xxh3_128(data).to_le_bytes() != *key {
            return Err(Error::DedupKey {
                offset,
                key: key.to_owned(),
            });
        }
        let data: Vec<u8> = data.to_vec();
        let shared = std::sync::Arc::new(data);
        if self.dedup.cache_bytes + shared.len() as u64 <= DEDUP_CACHE_LIMIT_BYTES {
            self.dedup.cache_bytes += shared.len() as u64;
            self.dedup
                .cache
                .insert(*key, std::sync::Arc::clone(&shared));
        }
        Ok(shared)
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
        if let Some(pending) = self.pending.take() {
            return Err(Error::TruncatedFragment { id: pending.id });
        }
        if self.content_pending.is_some() || self.content_next_part.is_some() {
            return Err(Error::ContentPairing {
                offset: self.position,
            });
        }
        let mut reader = PayloadReader::new(&payload);
        let declared = reader.u64()?;
        let mut digest = [0u8; 16];
        for byte in &mut digest {
            *byte = reader.u8()?;
        }
        reader.finish()?;
        if self.verification != Verification::Content {
            let skipped: u64 = self
                .directory
                .entries()
                .iter()
                .filter(|entry| self.skipped.contains(&entry.kind))
                .map(|entry| entry.chunks)
                .sum();
            let actual = self.chunk_count + 1;
            if declared.saturating_sub(skipped) != actual {
                return Err(Error::ChunkCount { declared, actual });
            }
            for entry in self.directory.entries() {
                if self.skipped.contains(&entry.kind) {
                    continue;
                }
                let actual = self.section_counts.get(&entry.kind).copied().unwrap_or(0);
                if actual != entry.chunks {
                    return Err(Error::SectionChunks {
                        section: entry.kind.name(),
                        declared: entry.chunks,
                        actual,
                    });
                }
            }
        }
        if let Some(hasher) = self.hasher.as_ref()
            && hasher.digest128().to_le_bytes() != digest
        {
            return Err(Error::HashMismatch);
        }
        if let Some(section) = self.directory.find(SectionKind::Contents) {
            self.validate_dedup_index(
                section.end().saturating_sub(
                    u64::from(self.dedup.index_stored_len) + CHUNK_HEADER_LEN as u64,
                ),
            )?;
        }
        self.chunks = self.chunks.saturating_add(1);
        self.finished = true;
        Ok(None)
    }

    fn assemble(&mut self, header: &RawHeader, data: Vec<u8>) -> Result<Assembled, Error> {
        if header.flags & FLAG_FRAGMENT == 0 {
            if let Some(pending) = self.pending.take() {
                return Err(Error::ChunkFlags { id: pending.id });
            }
            return Ok(Assembled::Complete(Chunk {
                id: header.id,
                data,
                offset: 0,
            }));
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
            return Ok(Assembled::Partial);
        }
        Ok(Assembled::Complete(Chunk {
            id: fragment.id,
            data: fragment.data,
            offset: 0,
        }))
    }

    fn read_header(&mut self) -> Result<Option<RawHeader>, Error> {
        let mut raw_header = [0u8; CHUNK_HEADER_LEN];
        match read_exact(&mut self.file, &mut raw_header) {
            Ok(()) => {}
            Err(Error::MissingEnd) => return Ok(None),
            Err(error) => return Err(error),
        }
        self.position += CHUNK_HEADER_LEN as u64;
        let header = parse_raw_header(&raw_header)?;
        let id = header.id;
        if let Some(hasher) = self.hasher.as_mut()
            && id != ids::END
        {
            hasher.update(&raw_header);
        }
        if id == ids::END {
            if header.flags != 0
                || header.stored_len != END_PAYLOAD_LEN
                || header.raw_len != END_PAYLOAD_LEN
            {
                return Err(Error::PayloadOverflow { id });
            }
        } else {
            validate_chunk_sizes(&header)?;
        }
        validate_chunk_span(&header, self.position, self.file_len)?;
        Ok(Some(header))
    }

    fn account(&mut self, header: &RawHeader) {
        if self.verification == Verification::Content {
            return;
        }
        let start = self.position - CHUNK_HEADER_LEN as u64;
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
        if let Some(section) = self.directory.section_of(start) {
            *self.section_counts.entry(section.kind).or_default() += 1;
        }
    }

    fn read_payload(&mut self, header: &RawHeader) -> Result<Vec<u8>, Error> {
        let start = self.position - CHUNK_HEADER_LEN as u64;
        let mut stored = vec![0u8; header.stored_len as usize];
        read_exact(&mut self.file, &mut stored)?;
        self.position += u64::from(header.stored_len);
        if let Some(hasher) = self.hasher.as_mut() {
            hasher.update(&stored);
        }
        let data = decode_payload(header, stored)?;
        self.check_section(start, header.id)?;
        Ok(data)
    }

    fn skip_payload(&mut self, header: &RawHeader) -> Result<(), Error> {
        let start = self.position - CHUNK_HEADER_LEN as u64;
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
        self.check_section(start, header.id)?;
        Ok(())
    }

    fn check_section(&self, start: u64, id: ChunkId) -> Result<(), Error> {
        if let Some(section) = self.directory.section_of(start)
            && self.position > section.end()
        {
            return Err(Error::ChunkCrossesSection {
                id,
                section: section.kind.name(),
                offset: start,
            });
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

pub(crate) fn read_file_header(
    reader: &mut BufReader<File>,
    hasher: Option<&mut Xxh3>,
) -> Result<([u8; HEADER_LEN], GraphicsApi), Error> {
    let mut header = [0u8; HEADER_LEN];
    read_exact(reader, &mut header)?;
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
    if let Some(hasher) = hasher {
        hasher.update(&header);
    }
    Ok((header, api))
}

pub(crate) fn read_directory_checked(
    reader: &mut BufReader<File>,
    hasher: &mut Xxh3,
    hashing: bool,
    header: &[u8; HEADER_LEN],
) -> Result<(SectionDirectory, u64, u64), Error> {
    let (directory, cursor) = read_directory(reader, hasher, hashing, header)?;
    directory.require_layout(cursor)?;
    let end = directory.end();
    let file_len = reader.get_ref().metadata()?.len();
    if let Some(section) = directory.entries().last()
        && end > file_len
    {
        return Err(Error::SectionBeyondFile {
            section: section.kind.name(),
            end,
            file: file_len,
        });
    }
    Ok((directory, cursor, file_len))
}

fn read_directory(
    reader: &mut BufReader<File>,
    hasher: &mut Xxh3,
    hashing: bool,
    header: &[u8; HEADER_LEN],
) -> Result<(SectionDirectory, u64), Error> {
    let offset = u64::from_le_bytes(header[12..20].try_into().expect("offset"));
    let length = u32::from_le_bytes(header[20..24].try_into().expect("length"));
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
    if flags & KNOWN_FLAGS != (Category::Metadata.code() << CATEGORY_SHIFT) {
        return Err(Error::ChunkFlags { id });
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
    if hashing {
        hasher.update(&raw);
        hasher.update(&payload);
    }
    let mut body = PayloadReader::new(&payload);
    let directory = SectionDirectory::decode(&mut body)?;
    body.finish()?;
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
