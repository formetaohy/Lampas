use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use lampas_core::GraphicsApi;
use lampas_core::binary::Writer as PayloadWriter;
use xxhash_rust::xxh3::Xxh3;

use crate::chunk::{END_PAYLOAD_LEN, ids};
use crate::error::Error;
use crate::policy::Category;
use crate::section::{SectionDirectory, SectionEntry, SectionKind};
use crate::spool::ChunkSpool;
use crate::stream::{CATEGORY_SHIFT, CHUNK_HEADER_LEN, StreamStats};

pub const MAGIC: [u8; 8] = *b"LAMPACAP";
pub const FORMAT_VERSION: u8 = 32;
pub const HEADER_LEN: usize = 28;

pub struct Section<'a> {
    pub kind: SectionKind,
    pub spool: &'a ChunkSpool,
}

pub struct Written {
    pub path: PathBuf,
    pub stats: StreamStats,
}

pub fn write(
    destination: &Path,
    api: GraphicsApi,
    sections: &[Section<'_>],
) -> Result<Written, Error> {
    if destination.exists() {
        return Err(Error::DestinationExists(destination.to_owned()));
    }
    let temporary = temporary_path(destination);
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)?;
    let mut guard = TemporaryFile {
        file: BufWriter::new(file),
        path: temporary,
        committed: false,
    };
    let stats = encode(&mut guard.file, api, sections)?;
    guard.file.flush()?;
    guard.file.get_ref().sync_all()?;
    publish(&guard.path, destination)?;
    guard.committed = true;
    Ok(Written {
        path: destination.to_owned(),
        stats,
    })
}

fn publish(temporary: &Path, destination: &Path) -> Result<(), Error> {
    match std::fs::hard_link(temporary, destination) {
        Ok(()) => {
            std::fs::remove_file(temporary)?;
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            Err(Error::DestinationExists(destination.to_owned()))
        }
        Err(_) => copy_publish(temporary, destination),
    }
}

fn copy_publish(temporary: &Path, destination: &Path) -> Result<(), Error> {
    let mut source = File::open(temporary)?;
    let target = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)
    {
        Ok(target) => target,
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            return Err(Error::DestinationExists(destination.to_owned()));
        }
        Err(error) => return Err(Error::Io(error)),
    };
    let mut guard = PublishedFile {
        file: target,
        path: destination.to_owned(),
        committed: false,
    };
    std::io::copy(&mut source, &mut guard.file)?;
    guard.file.flush()?;
    guard.file.sync_all()?;
    guard.committed = true;
    std::fs::remove_file(temporary)?;
    Ok(())
}

struct PublishedFile {
    file: File,
    path: PathBuf,
    committed: bool,
}

impl Drop for PublishedFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

pub const DEDUP_ENTRY_LEN: usize = 24;

fn dedup_index_len(entries: usize) -> u64 {
    (CHUNK_HEADER_LEN + 4 + entries * DEDUP_ENTRY_LEN) as u64
}

fn dedup_index_payload(entries: &[([u8; 16], u64)]) -> Vec<u8> {
    let mut writer = PayloadWriter::new();
    writer.u32(u32::try_from(entries.len()).expect("lampas dedup index fits the capture format"));
    for (key, offset) in entries {
        writer.bytes(key);
        writer.u64(*offset);
    }
    writer.finish()
}

fn encode<W: Write>(
    file: &mut W,
    api: GraphicsApi,
    sections: &[Section<'_>],
) -> Result<StreamStats, Error> {
    if sections.is_empty() {
        return Err(Error::EmptyDirectory);
    }
    let mut dedup_entries: Vec<Vec<([u8; 16], u64)>> = Vec::with_capacity(sections.len());
    for section in sections {
        if section.kind != SectionKind::Contents {
            dedup_entries.push(Vec::new());
            continue;
        }
        let mut entries: Vec<([u8; 16], u64)> = Vec::new();
        let mut seen = std::collections::HashSet::new();
        for chunk in section.spool.scan()? {
            let Some(key) = chunk.key else {
                continue;
            };
            if seen.insert(key) {
                entries.push((key, chunk.offset));
            }
        }
        entries.sort_by_key(|(key, _)| *key);
        dedup_entries.push(entries);
    }
    let directory_len = SectionDirectory::encoded_len(sections.len());
    let mut cursor = HEADER_LEN as u64 + (CHUNK_HEADER_LEN + directory_len) as u64;
    let mut entries = Vec::with_capacity(sections.len());
    for (section, dedup) in sections.iter().zip(&dedup_entries) {
        let length = section.spool.len()
            + if dedup.is_empty() {
                0
            } else {
                dedup_index_len(dedup.len())
            };
        let chunks = u64::from(section.spool.chunk_count()) + u64::from(!dedup.is_empty());
        entries.push(SectionEntry {
            kind: section.kind,
            offset: cursor,
            length,
            chunks,
        });
        cursor = cursor.saturating_add(length);
    }
    let directory = SectionDirectory::new(entries)?;
    directory.require_layout(HEADER_LEN as u64 + (CHUNK_HEADER_LEN + directory_len) as u64)?;

    let mut hasher = Xxh3::new();
    let mut header = Vec::with_capacity(HEADER_LEN);
    header.extend_from_slice(&MAGIC);
    header.push(api.code());
    header.push(FORMAT_VERSION);
    header.extend_from_slice(&[0, 0]);
    header.extend_from_slice(&(HEADER_LEN as u64).to_le_bytes());
    header.extend_from_slice(&(directory_len as u32).to_le_bytes());
    header.extend_from_slice(&0u32.to_le_bytes());
    write_hashed(file, &mut hasher, &header)?;

    let mut payload = PayloadWriter::new();
    directory.encode(&mut payload)?;
    let payload = payload.finish();
    debug_assert_eq!(payload.len(), directory_len);
    write_hashed(
        file,
        &mut hasher,
        &chunk_record(ids::SECTION_DIRECTORY, &payload),
    )?;

    let mut chunks = 1u64;
    let mut stats = StreamStats {
        chunks: 1,
        raw_bytes: directory_len as u64,
        stored_bytes: (CHUNK_HEADER_LEN + directory_len) as u64,
        ..StreamStats::default()
    };
    for (section, dedup) in sections.iter().zip(&dedup_entries) {
        section.spool.write_to(file, &mut hasher)?;
        chunks = chunks.saturating_add(u64::from(section.spool.chunk_count()));
        stats.merge(section.spool.stats());
        if dedup.is_empty() {
            continue;
        }
        let section_entry = directory
            .entries()
            .iter()
            .find(|entry| entry.kind == section.kind)
            .expect("lampas directory carries every written section");
        let located: Vec<([u8; 16], u64)> = dedup
            .iter()
            .map(|(key, spool_offset)| (*key, section_entry.offset + spool_offset))
            .collect();
        let payload = dedup_index_payload(&located);
        let record = chunk_record(ids::DEDUP_INDEX, &payload);
        write_hashed(file, &mut hasher, &record)?;
        chunks = chunks.saturating_add(1);
        stats.account(
            Category::Metadata,
            payload.len() as u64,
            payload.len() as u64,
            false,
        );
    }

    let mut end = PayloadWriter::new();
    end.u64(chunks);
    end.bytes(&hasher.digest128().to_le_bytes());
    let end = end.finish();
    debug_assert_eq!(end.len(), END_PAYLOAD_LEN as usize);
    file.write_all(&chunk_record(ids::END, &end))?;
    Ok(stats)
}

fn write_hashed<W: Write>(file: &mut W, hasher: &mut Xxh3, bytes: &[u8]) -> Result<(), Error> {
    file.write_all(bytes)?;
    hasher.update(bytes);
    Ok(())
}

fn chunk_record(id: crate::chunk::ChunkId, payload: &[u8]) -> Vec<u8> {
    let stored_len = u32::try_from(payload.len()).expect("chunk payload fits a chunk");
    let mut record = Vec::with_capacity(CHUNK_HEADER_LEN + payload.len());
    record.extend_from_slice(&id.raw().to_le_bytes());
    record.push(Category::Metadata.code() << CATEGORY_SHIFT);
    record.extend_from_slice(&[0, 0, 0]);
    record.extend_from_slice(&stored_len.to_le_bytes());
    record.extend_from_slice(&stored_len.to_le_bytes());
    record.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(payload).to_le_bytes());
    record.extend_from_slice(payload);
    record
}

fn temporary_path(destination: &Path) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    let mut temporary = OsString::from(destination.as_os_str());
    temporary.push(format!(".{}.{sequence}.part", std::process::id()));
    PathBuf::from(temporary)
}

struct TemporaryFile {
    file: BufWriter<File>,
    path: PathBuf,
    committed: bool,
}

impl Drop for TemporaryFile {
    fn drop(&mut self) {
        if !self.committed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}
