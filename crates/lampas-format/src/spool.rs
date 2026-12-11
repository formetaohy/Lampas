use std::fs::{File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use lampas_core::binary::PayloadSink;
use xxhash_rust::xxh3::Xxh3;

use crate::chunk::{ChunkId, MAX_CHUNK_BYTES};
use crate::error::Error;
use crate::policy::{self, Category};
use crate::stream::{
    CATEGORY_SHIFT, CHUNK_HEADER_LEN, FLAG_COMPRESSED, FLAG_FRAGMENT, MAX_FRAGMENT_BYTES,
    MAX_RECORD_BYTES, Record, StreamStats,
};

const SPOOL_THRESHOLD_BYTES: usize = 4 << 20;
const COPY_BLOCK_BYTES: usize = 1 << 20;
const PARALLEL_THRESHOLD_BYTES: usize = 4 << 20;
const STREAM_BUFFER_BYTES: usize = 4 << 20;
const STREAM_BATCH_BYTES: usize = 64 << 20;
const STREAM_FRAGMENT_BYTES: usize = MAX_FRAGMENT_BYTES;

#[derive(Clone, Debug)]
pub struct SpoolTarget {
    base: Arc<PathBuf>,
}

impl SpoolTarget {
    pub fn beside(destination: &Path) -> Self {
        let mut base = destination.as_os_str().to_owned();
        base.push(".spool");
        Self {
            base: Arc::new(PathBuf::from(base)),
        }
    }

    pub fn temporary() -> Self {
        Self {
            base: Arc::new(std::env::temp_dir().join(format!("lampas-{}", std::process::id()))),
        }
    }

    fn reserve(&self) -> PathBuf {
        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let mut path = self.base.as_os_str().to_owned();
        path.push(format!(".{sequence}.part"));
        PathBuf::from(path)
    }
}

enum Part {
    Bytes(Vec<u8>),
    File { path: PathBuf, len: u64 },
}

impl Part {
    fn len(&self) -> u64 {
        match self {
            Self::Bytes(bytes) => bytes.len() as u64,
            Self::File { len, .. } => *len,
        }
    }

    fn write_to<W: Write>(&self, sink: &mut W, hasher: &mut Xxh3) -> Result<(), Error> {
        match self {
            Self::Bytes(bytes) => {
                sink.write_all(bytes)?;
                hasher.update(bytes);
            }
            Self::File { path, len } => {
                let mut file = File::open(path)?;
                let mut buffer = vec![0u8; COPY_BLOCK_BYTES];
                let mut remaining = *len;
                while remaining > 0 {
                    let want = remaining.min(COPY_BLOCK_BYTES as u64) as usize;
                    file.read_exact(&mut buffer[..want])?;
                    sink.write_all(&buffer[..want])?;
                    hasher.update(&buffer[..want]);
                    remaining -= want as u64;
                }
            }
        }
        Ok(())
    }
}

struct Piece<'a> {
    id: ChunkId,
    category: Category,
    part: u16,
    last: bool,
    fragmented: bool,
    payload: &'a [u8],
}

pub struct Encoded {
    bytes: Vec<u8>,
    category: Category,
    raw: u64,
    stored: u64,
    compressed: bool,
}

pub struct ChunkSpool {
    target: SpoolTarget,
    parts: Vec<Part>,
    open: Vec<u8>,
    chunks: u32,
    stats: StreamStats,
}

impl ChunkSpool {
    pub fn new(target: &SpoolTarget) -> Self {
        Self {
            target: target.clone(),
            parts: Vec::new(),
            open: Vec::new(),
            chunks: 0,
            stats: StreamStats::default(),
        }
    }

    pub fn fork(&self) -> Self {
        Self::new(&self.target)
    }

    pub fn target(&self) -> &SpoolTarget {
        &self.target
    }

    pub fn stats(&self) -> &StreamStats {
        &self.stats
    }

    pub fn chunk_count(&self) -> u32 {
        self.chunks
    }

    pub fn is_empty(&self) -> bool {
        self.chunks == 0
    }

    pub fn len(&self) -> u64 {
        let sealed: u64 = self.parts.iter().map(Part::len).sum();
        sealed + self.open.len() as u64
    }

    pub fn encode(id: ChunkId, category: Category, payload: &[u8]) -> Result<Vec<Encoded>, Error> {
        if payload.len() as u64 > MAX_RECORD_BYTES {
            return Err(Error::RecordTooLarge {
                id,
                size: payload.len() as u64,
                limit: MAX_RECORD_BYTES,
            });
        }
        if payload.len() <= STREAM_FRAGMENT_BYTES {
            let pieces = [Piece {
                id,
                category,
                part: 0,
                last: false,
                fragmented: false,
                payload,
            }];
            return encode_pieces(&pieces);
        }
        let mut encoded = Vec::new();
        let mut start = 0usize;
        let mut part = 0u16;
        while start < payload.len() {
            let end = (start + STREAM_FRAGMENT_BYTES).min(payload.len());
            let last = end == payload.len();
            let pieces = [Piece {
                id,
                category,
                part,
                last,
                fragmented: true,
                payload: &payload[start..end],
            }];
            encoded.extend(encode_pieces(&pieces)?);
            start = end;
            part = part.checked_add(1).ok_or(Error::RecordTooLarge {
                id,
                size: payload.len() as u64,
                limit: MAX_RECORD_BYTES,
            })?;
        }
        Ok(encoded)
    }

    pub fn push(&mut self, id: ChunkId, category: Category, payload: &[u8]) -> Result<(), Error> {
        for encoded in Self::encode(id, category, payload)? {
            self.append_encoded(encoded)?;
        }
        Ok(())
    }

    pub fn append_encoded(&mut self, encoded: Encoded) -> Result<(), Error> {
        self.append(&encoded.bytes)?;
        self.chunks = self
            .chunks
            .checked_add(1)
            .ok_or(Error::TooManyChunks(self.chunks))?;
        self.stats.account(
            encoded.category,
            encoded.raw,
            encoded.stored,
            encoded.compressed,
        );
        Ok(())
    }

    pub fn append_verbatim(
        &mut self,
        chunk: &crate::raw::RawChunk,
        bytes: &[u8],
    ) -> Result<(), Error> {
        if bytes.len() as u64 != CHUNK_HEADER_LEN as u64 + u64::from(chunk.stored_len) {
            return Err(Error::ChunkTooLarge {
                id: chunk.id,
                size: bytes.len() as u64,
            });
        }
        self.append(bytes)?;
        self.chunks = self
            .chunks
            .checked_add(1)
            .ok_or(Error::TooManyChunks(self.chunks))?;
        self.stats.account(
            chunk.category,
            u64::from(chunk.raw_len),
            u64::from(chunk.stored_len),
            chunk.compressed,
        );
        Ok(())
    }

    pub fn stream(&mut self, id: ChunkId, category: Category) -> RecordStream<'_> {
        RecordStream {
            spool: self,
            id,
            category,
            buffer: Vec::new(),
            output: Vec::new(),
            fragment: None,
            part: 0,
            written: 0,
        }
    }

    pub fn push_batch(&mut self, batch: &[Vec<Record>]) -> Result<(), Error> {
        let mut pieces = Vec::new();
        let mut bytes = 0usize;
        for unit in batch {
            for record in unit {
                let payload = record.payload.as_slice();
                if payload.len() as u64 > MAX_RECORD_BYTES {
                    return Err(Error::RecordTooLarge {
                        id: record.id,
                        size: payload.len() as u64,
                        limit: MAX_RECORD_BYTES,
                    });
                }
                if payload.len() <= STREAM_FRAGMENT_BYTES {
                    pieces.push(Piece {
                        id: record.id,
                        category: record.category,
                        part: 0,
                        last: false,
                        fragmented: false,
                        payload,
                    });
                    bytes = bytes.saturating_add(payload.len());
                    if bytes >= STREAM_BATCH_BYTES {
                        self.push_pieces(&pieces)?;
                        pieces.clear();
                        bytes = 0;
                    }
                    continue;
                }
                let mut start = 0usize;
                let mut part = 0u16;
                while start < payload.len() {
                    let end = (start + STREAM_FRAGMENT_BYTES).min(payload.len());
                    pieces.push(Piece {
                        id: record.id,
                        category: record.category,
                        part,
                        last: end == payload.len(),
                        fragmented: true,
                        payload: &payload[start..end],
                    });
                    bytes = bytes.saturating_add(end - start);
                    part = part.checked_add(1).ok_or(Error::RecordTooLarge {
                        id: record.id,
                        size: payload.len() as u64,
                        limit: MAX_RECORD_BYTES,
                    })?;
                    start = end;
                }
                if bytes >= STREAM_BATCH_BYTES {
                    self.push_pieces(&pieces)?;
                    pieces.clear();
                    bytes = 0;
                }
            }
        }
        if !pieces.is_empty() {
            self.push_pieces(&pieces)?;
        }
        Ok(())
    }

    pub fn merge(&mut self, mut other: Self) -> Result<(), Error> {
        if other.chunks == 0 {
            return Ok(());
        }
        let chunks = self
            .chunks
            .checked_add(other.chunks)
            .ok_or(Error::TooManyChunks(self.chunks))?;
        if self.chunks == 0 {
            self.parts = std::mem::take(&mut other.parts);
            self.open = std::mem::take(&mut other.open);
        } else {
            self.seal_open();
            self.parts.append(&mut other.parts);
            if !other.open.is_empty() {
                self.open.extend_from_slice(&other.open);
                self.spill_open()?;
            }
        }
        self.chunks = chunks;
        self.stats.merge(&other.stats);
        Ok(())
    }

    pub fn write_to<W: Write>(&self, sink: &mut W, hasher: &mut Xxh3) -> Result<(), Error> {
        for part in &self.parts {
            part.write_to(sink, hasher)?;
        }
        if !self.open.is_empty() {
            sink.write_all(&self.open)?;
            hasher.update(&self.open);
        }
        Ok(())
    }

    pub fn scan(&self) -> Result<Vec<ScannedChunk>, Error> {
        let mut reader = ScanReader::new(&self.parts, &self.open);
        let mut chunks = Vec::new();
        let total = self.len();
        let mut position = 0u64;
        while position < total {
            let mut raw = [0u8; CHUNK_HEADER_LEN];
            reader.read_exact(&mut raw)?;
            let header = crate::reader::parse_raw_header(&raw)?;
            crate::reader::validate_chunk_sizes(&header)?;
            crate::reader::validate_chunk_span(
                &header,
                position.saturating_add(CHUNK_HEADER_LEN as u64),
                total,
            )?;
            let key = if header.id == crate::chunk::ids::DEDUP_BLOCK {
                let mut stored = vec![0u8; header.stored_len as usize];
                reader.read_exact(&mut stored)?;
                let payload = crate::reader::decode_payload(&header, stored)?;
                let key: [u8; 16] = payload
                    .get(..16)
                    .ok_or(Error::DedupIndex(
                        "a dedup block payload is shorter than its key",
                    ))?
                    .try_into()
                    .expect("lampas dedup key length is fixed");
                if xxhash_rust::xxh3::xxh3_128(&payload[16..]).to_le_bytes() != key {
                    return Err(Error::DedupIndex(
                        "a dedup block payload does not match its key",
                    ));
                }
                Some(key)
            } else {
                reader.skip(u64::from(header.stored_len))?;
                None
            };
            chunks.push(ScannedChunk {
                offset: position,
                id: header.id,
                stored_len: header.stored_len,
                key,
            });
            position = position
                .saturating_add(CHUNK_HEADER_LEN as u64)
                .saturating_add(u64::from(header.stored_len));
        }
        if position != total {
            return Err(Error::DedupIndex(
                "the spool scan did not end on a chunk boundary",
            ));
        }
        Ok(chunks)
    }

    fn push_pieces(&mut self, pieces: &[Piece<'_>]) -> Result<(), Error> {
        for encoded in encode_pieces(pieces)? {
            self.append_encoded(encoded)?;
        }
        Ok(())
    }

    fn push_chunk(
        &mut self,
        id: ChunkId,
        category: Category,
        part: u16,
        last: bool,
        fragmented: bool,
        raw_len: u32,
        checksum: u64,
        stored: &[u8],
        compressed: bool,
    ) -> Result<(), Error> {
        if stored.len() as u64 > MAX_CHUNK_BYTES {
            return Err(Error::ChunkTooLarge {
                id,
                size: stored.len() as u64,
            });
        }
        let stored_len = u32::try_from(stored.len()).map_err(|_| Error::ChunkTooLarge {
            id,
            size: stored.len() as u64,
        })?;
        let bytes = chunk_record(
            id, category, part, last, fragmented, raw_len, checksum, stored_len, stored, compressed,
        );
        self.append(&bytes)?;
        self.chunks = self
            .chunks
            .checked_add(1)
            .ok_or(Error::TooManyChunks(self.chunks))?;
        self.stats.account(
            category,
            u64::from(raw_len),
            u64::from(stored_len),
            compressed,
        );
        Ok(())
    }

    fn seal_open(&mut self) {
        if !self.open.is_empty() {
            self.parts.push(Part::Bytes(std::mem::take(&mut self.open)));
        }
    }

    fn spill_open(&mut self) -> Result<(), Error> {
        if self.open.len() < SPOOL_THRESHOLD_BYTES {
            return Ok(());
        }
        let path = self.target.reserve();
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)?;
        self.parts.push(Part::File {
            path,
            len: self.open.len() as u64,
        });
        file.write_all(&self.open)?;
        self.open.clear();
        Ok(())
    }

    fn append(&mut self, bytes: &[u8]) -> Result<(), Error> {
        if self.open.is_empty() && bytes.len() >= SPOOL_THRESHOLD_BYTES {
            let path = self.target.reserve();
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&path)?;
            self.parts.push(Part::File {
                path,
                len: bytes.len() as u64,
            });
            file.write_all(bytes)?;
            return Ok(());
        }
        self.open.extend_from_slice(bytes);
        self.spill_open()
    }
}

pub struct RecordStream<'a> {
    spool: &'a mut ChunkSpool,
    id: ChunkId,
    category: Category,
    buffer: Vec<u8>,
    output: Vec<u8>,
    fragment: Option<Fragment>,
    part: u16,
    written: u64,
}

struct Fragment {
    encoder: zstd::stream::write::Encoder<'static, Vec<u8>>,
    hasher: Xxh3,
    raw: u64,
}

struct StoredFragment {
    stored: Vec<u8>,
    raw: u64,
    checksum: u64,
}

impl Fragment {
    fn new(category: Category, output: Vec<u8>) -> std::io::Result<Self> {
        let policy = category.policy();
        let mut encoder = zstd::stream::write::Encoder::new(output, policy.level)?;
        encoder.include_checksum(false)?;
        if policy.long_distance {
            encoder.long_distance_matching(true)?;
            encoder.window_log(policy::window_log_for(STREAM_FRAGMENT_BYTES))?;
        }
        Ok(Self {
            encoder,
            hasher: Xxh3::new(),
            raw: 0,
        })
    }

    fn feed(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        self.encoder.write_all(bytes)?;
        self.hasher.update(bytes);
        self.raw = self.raw.saturating_add(bytes.len() as u64);
        Ok(())
    }

    fn finish(self) -> std::io::Result<StoredFragment> {
        Ok(StoredFragment {
            stored: self.encoder.finish()?,
            raw: self.raw,
            checksum: self.hasher.digest(),
        })
    }
}

impl PayloadSink for RecordStream<'_> {
    fn bytes(&mut self, value: &[u8]) {
        self.write(value);
    }
}

impl RecordStream<'_> {
    pub fn write(&mut self, mut value: &[u8]) {
        self.written = self.written.saturating_add(value.len() as u64);
        assert!(
            self.written <= MAX_RECORD_BYTES,
            "lampas capture record {} exceeds the {} byte record limit",
            self.id,
            MAX_RECORD_BYTES
        );
        while !value.is_empty() {
            if self.fragment.is_none() {
                let room = STREAM_BUFFER_BYTES.saturating_sub(self.buffer.len());
                if value.len() < room {
                    self.buffer.extend_from_slice(value);
                    return;
                }
                let (head, tail) = value.split_at(room);
                self.buffer.extend_from_slice(head);
                value = tail;
                self.open_fragment();
            }
            let fragment = self
                .fragment
                .as_mut()
                .expect("lampas capture stream holds its fragment");
            let room = STREAM_FRAGMENT_BYTES.saturating_sub(fragment.raw as usize);
            let take = value.len().min(room);
            fragment
                .feed(&value[..take])
                .expect("lampas capture stream compression must succeed");
            value = &value[take..];
            if fragment.raw as usize >= STREAM_FRAGMENT_BYTES {
                self.seal_fragment(false);
            }
        }
    }

    pub fn finish(mut self) {
        if self.fragment.is_none() && self.part > 0 && !self.buffer.is_empty() {
            self.open_fragment();
        }
        if self.fragment.is_some() {
            self.seal_fragment(true);
            return;
        }
        if self.part > 0 {
            self.spool
                .push_chunk(
                    self.id,
                    self.category,
                    self.part,
                    true,
                    true,
                    0,
                    xxhash_rust::xxh3::xxh3_64(&[]),
                    &[],
                    false,
                )
                .expect("lampas capture stream append must succeed");
            return;
        }
        let pieces = [Piece {
            id: self.id,
            category: self.category,
            part: 0,
            last: false,
            fragmented: false,
            payload: &self.buffer,
        }];
        self.spool
            .push_pieces(&pieces)
            .expect("lampas capture stream append must succeed");
    }

    fn open_fragment(&mut self) {
        let output = std::mem::take(&mut self.output);
        let mut fragment = Fragment::new(self.category, output)
            .expect("lampas capture stream compression must start");
        fragment
            .feed(&self.buffer)
            .expect("lampas capture stream compression must succeed");
        self.buffer = Vec::new();
        self.fragment = Some(fragment);
    }

    fn seal_fragment(&mut self, last: bool) {
        let Some(fragment) = self.fragment.take() else {
            return;
        };
        let stored = fragment
            .finish()
            .expect("lampas capture stream compression must finish");
        let raw_len = u32::try_from(stored.raw)
            .expect("lampas capture stream fragment fits the capture format");
        self.spool
            .push_chunk(
                self.id,
                self.category,
                self.part,
                last,
                true,
                raw_len,
                stored.checksum,
                &stored.stored,
                true,
            )
            .expect("lampas capture stream append must succeed");
        let mut output = stored.stored;
        output.clear();
        self.output = output;
        self.part = self.part.saturating_add(1);
    }
}

impl Drop for ChunkSpool {
    fn drop(&mut self) {
        for part in &self.parts {
            if let Part::File { path, .. } = part {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

pub struct ScannedChunk {
    pub offset: u64,
    pub id: ChunkId,
    pub stored_len: u32,
    pub key: Option<[u8; 16]>,
}

struct ScanReader<'a> {
    parts: &'a [Part],
    open: &'a [u8],
    cursor: u64,
    part: usize,
    bases: Vec<u64>,
    file: Option<(usize, File, u64)>,
}

impl<'a> ScanReader<'a> {
    fn new(parts: &'a [Part], open: &'a [u8]) -> Self {
        let mut bases = Vec::with_capacity(parts.len() + 1);
        let mut base = 0u64;
        for part in parts {
            bases.push(base);
            base = base.saturating_add(part.len());
        }
        bases.push(base);
        Self {
            parts,
            open,
            cursor: 0,
            part: 0,
            bases,
            file: None,
        }
    }

    fn skip(&mut self, length: u64) -> Result<(), Error> {
        self.cursor = self.cursor.saturating_add(length);
        Ok(())
    }

    fn read_exact(&mut self, mut target: &mut [u8]) -> Result<(), Error> {
        while !target.is_empty() {
            while self.part < self.parts.len()
                && self.cursor >= self.bases[self.part].saturating_add(self.parts[self.part].len())
            {
                self.part += 1;
            }
            let base_index = self.part;
            if base_index < self.parts.len() {
                let within = self.cursor - self.bases[base_index];
                let available = self.parts[base_index].len() - within;
                match &self.parts[base_index] {
                    Part::Bytes(bytes) => {
                        let take = available.min(target.len() as u64) as usize;
                        let start = within as usize;
                        target[..take].copy_from_slice(&bytes[start..start + take]);
                        self.cursor += take as u64;
                        target = &mut target[take..];
                    }
                    Part::File { path, .. } => {
                        let index = base_index;
                        let reopen = !matches!(
                            &self.file,
                            Some((open_index, _, _)) if *open_index == index
                        );
                        if reopen {
                            let mut file = File::open(path)?;
                            file.seek(SeekFrom::Start(within))?;
                            self.file = Some((index, file, within));
                        }
                        let Some((_, file, position)) = self.file.as_mut() else {
                            return Err(Error::Io(std::io::Error::other(
                                "lampas spool scan lost its file",
                            )));
                        };
                        if *position != within {
                            file.seek(SeekFrom::Start(within))?;
                            *position = within;
                        }
                        let take = available.min(target.len() as u64) as usize;
                        file.read_exact(&mut target[..take])?;
                        *position += take as u64;
                        self.cursor += take as u64;
                        target = &mut target[take..];
                    }
                }
                continue;
            }
            let within = self.cursor - self.bases[self.parts.len()];
            let available = self.open.len() as u64 - within.min(self.open.len() as u64);
            if available == 0 {
                return Err(Error::Io(std::io::Error::other(
                    "lampas spool scan read past its end",
                )));
            }
            let start = within as usize;
            let take = available.min(target.len() as u64) as usize;
            target[..take].copy_from_slice(&self.open[start..start + take]);
            self.cursor += take as u64;
            target = &mut target[take..];
        }
        Ok(())
    }
}

fn encode_pieces(pieces: &[Piece<'_>]) -> Result<Vec<Encoded>, Error> {
    let sizes: Vec<usize> = pieces.iter().map(|piece| piece.payload.len()).collect();
    let total: usize = sizes.iter().sum();
    let workers = if total < PARALLEL_THRESHOLD_BYTES {
        1
    } else {
        std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1)
            .min(pieces.len())
            .max(1)
    };
    if workers <= 1 {
        return pieces.iter().map(encode_piece).collect();
    }
    let ranges = plan_ranges(&sizes, workers);
    let mut encoded = Vec::with_capacity(pieces.len());
    std::thread::scope(|scope| -> Result<(), Error> {
        let mut handles = Vec::with_capacity(ranges.len());
        for (start, end) in &ranges {
            let slice = &pieces[*start..*end];
            handles.push(scope.spawn(move || {
                slice
                    .iter()
                    .map(encode_piece)
                    .collect::<Result<Vec<_>, Error>>()
            }));
        }
        for handle in handles {
            let part = handle.join().map_err(|_| {
                Error::Io(std::io::Error::other("chunk compression worker panicked"))
            })??;
            encoded.extend(part);
        }
        Ok(())
    })?;
    Ok(encoded)
}

fn encode_piece(piece: &Piece<'_>) -> Result<Encoded, Error> {
    let raw_len = u32::try_from(piece.payload.len()).map_err(|_| Error::ChunkTooLarge {
        id: piece.id,
        size: piece.payload.len() as u64,
    })?;
    let compressed = policy::compress(piece.category, piece.payload)?;
    let (compressed_flag, stored) = match &compressed {
        Some(data) => (FLAG_COMPRESSED, data.as_slice()),
        None => (0, piece.payload),
    };
    if stored.len() as u64 > MAX_CHUNK_BYTES {
        return Err(Error::ChunkTooLarge {
            id: piece.id,
            size: stored.len() as u64,
        });
    }
    let stored_len = u32::try_from(stored.len()).map_err(|_| Error::ChunkTooLarge {
        id: piece.id,
        size: stored.len() as u64,
    })?;
    let bytes = chunk_record(
        piece.id,
        piece.category,
        piece.part,
        piece.last,
        piece.fragmented,
        raw_len,
        xxhash_rust::xxh3::xxh3_64(piece.payload),
        stored_len,
        stored,
        compressed_flag != 0,
    );
    Ok(Encoded {
        bytes,
        category: piece.category,
        raw: u64::from(raw_len),
        stored: u64::from(stored_len),
        compressed: compressed.is_some(),
    })
}

fn chunk_record(
    id: ChunkId,
    category: Category,
    part: u16,
    last: bool,
    fragmented: bool,
    raw_len: u32,
    checksum: u64,
    stored_len: u32,
    stored: &[u8],
    compressed: bool,
) -> Vec<u8> {
    let flags = if compressed { FLAG_COMPRESSED } else { 0 }
        | if fragmented { FLAG_FRAGMENT } else { 0 }
        | (category.code() << CATEGORY_SHIFT);
    let mut bytes = Vec::with_capacity(CHUNK_HEADER_LEN + stored.len());
    bytes.extend_from_slice(&id.raw().to_le_bytes());
    bytes.push(flags);
    bytes.extend_from_slice(&part.to_le_bytes());
    bytes.push(u8::from(last));
    bytes.extend_from_slice(&stored_len.to_le_bytes());
    bytes.extend_from_slice(&raw_len.to_le_bytes());
    bytes.extend_from_slice(&checksum.to_le_bytes());
    bytes.extend_from_slice(stored);
    bytes
}

fn plan_ranges(sizes: &[usize], workers: usize) -> Vec<(usize, usize)> {
    let total: usize = sizes.iter().sum();
    let target = total.div_ceil(workers).max(1);
    let mut ranges = Vec::with_capacity(workers);
    let mut start = 0usize;
    let mut weight = 0usize;
    for (index, size) in sizes.iter().enumerate() {
        if weight >= target && ranges.len() + 1 < workers {
            ranges.push((start, index));
            start = index;
            weight = 0;
        }
        weight = weight.saturating_add(*size);
    }
    ranges.push((start, sizes.len()));
    ranges
}
