use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use lampas_core::GraphicsApi;
use lampas_format::chunk::ids;
use lampas_format::policy::Category;
use lampas_format::raw::{RawChunk, RawFile};
use lampas_format::section::SectionKind;
use lampas_format::stream::FLAG_FRAGMENT;
use lampas_format::{ChunkSpool, Error, Section, SpoolTarget};

fn unique_path(name: &str) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "lampas-format-test-{name}-{}-{sequence}.lcap",
        std::process::id()
    ))
}

fn fragment(part: u16, last: bool, payload: &[u8]) -> (RawChunk, Vec<u8>) {
    let flags = FLAG_FRAGMENT | (Category::Metadata.code() << 2);
    let mut bytes = Vec::with_capacity(24 + payload.len());
    bytes.extend_from_slice(&ids::CONTENT.raw().to_le_bytes());
    bytes.push(flags);
    bytes.extend_from_slice(&part.to_le_bytes());
    bytes.push(u8::from(last));
    bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    bytes.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(payload).to_le_bytes());
    bytes.extend_from_slice(payload);
    let chunk = RawChunk {
        id: ids::CONTENT,
        category: Category::Metadata,
        flags,
        part,
        last,
        fragmented: true,
        offset: 0,
        stored_len: payload.len() as u32,
        raw_len: payload.len() as u32,
        checksum: xxhash_rust::xxh3::xxh3_64(payload),
        compressed: false,
    };
    (chunk, bytes)
}

fn write_fragments(name: &str, order: &[(u16, bool, &[u8])]) -> PathBuf {
    let path = unique_path(name);
    let target = SpoolTarget::beside(&path);
    let mut contents = ChunkSpool::new(&target);
    for &(part, last, payload) in order {
        let (chunk, bytes) = fragment(part, last, payload);
        contents.append_verbatim(&chunk, &bytes).unwrap();
    }
    lampas_format::write(
        &path,
        GraphicsApi::Vulkan,
        &[Section {
            kind: SectionKind::Contents,
            spool: &contents,
        }],
    )
    .unwrap();
    path
}

fn scan_contents(path: &std::path::Path) -> (RawFile, Vec<RawChunk>) {
    let mut file = RawFile::open(path).unwrap();
    let section = file.directory.find(SectionKind::Contents).unwrap();
    let chunks = file.scan(section).unwrap();
    (file, chunks)
}

#[test]
fn assembled_payload_joins_fragments_in_part_order() {
    let path = write_fragments(
        "assembly-ordered",
        &[(0, false, b"alpha-"), (1, true, b"beta")],
    );
    let (mut file, chunks) = scan_contents(&path);
    let (payload, consumed) = file.assembled_payload(&chunks, 0).unwrap();
    assert_eq!(payload, b"alpha-beta");
    assert_eq!(consumed, 2);
    let _ = std::fs::remove_file(&path);
}

#[test]
fn assembled_payload_rejects_first_part_that_is_not_zero() {
    let path = write_fragments(
        "assembly-first-part",
        &[(1, false, b"alpha-"), (2, true, b"beta")],
    );
    let (mut file, chunks) = scan_contents(&path);
    assert!(matches!(
        file.assembled_payload(&chunks, 0),
        Err(Error::ChunkFlags { .. })
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn assembled_payload_rejects_skipped_part_number() {
    let path = write_fragments(
        "assembly-skipped-part",
        &[(0, false, b"alpha-"), (5, true, b"beta")],
    );
    let (mut file, chunks) = scan_contents(&path);
    assert!(matches!(
        file.assembled_payload(&chunks, 0),
        Err(Error::ChunkFlags { .. })
    ));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn assembled_payload_rejects_truncated_fragment_sequence() {
    let path = write_fragments("assembly-truncated", &[(0, false, b"alpha-")]);
    let (mut file, chunks) = scan_contents(&path);
    assert!(matches!(
        file.assembled_payload(&chunks, 0),
        Err(Error::TruncatedFragment { .. })
    ));
    let _ = std::fs::remove_file(&path);
}
