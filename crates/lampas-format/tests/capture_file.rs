use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use lampas_core::GraphicsApi;
use lampas_format::chunk::ids;
use lampas_format::policy::Category;
use lampas_format::reader::Verification;
use lampas_format::section::SectionKind;
use lampas_format::spool::{ChunkSpool, SpoolTarget};
use lampas_format::{CaptureReader, Error, RawFile, RecordCursor, Section, write};

fn unique_path(name: &str) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "lampas-format-test-{name}-{}-{sequence}.lcap",
        std::process::id()
    ))
}

fn dedup_payload(data: &[u8]) -> Vec<u8> {
    let mut payload = xxhash_rust::xxh3::xxh3_128(data).to_le_bytes().to_vec();
    payload.extend_from_slice(data);
    payload
}

struct Fixture {
    path: PathBuf,
    objects: ChunkSpool,
    contents: ChunkSpool,
}

fn build_fixture(name: &str) -> Fixture {
    let path = unique_path(name);
    let target = SpoolTarget::beside(&path);
    let mut objects = ChunkSpool::new(&target);
    objects
        .push(ids::WARNING, Category::Metadata, b"first-warning")
        .unwrap();
    objects
        .push(ids::WARNING, Category::Metadata, b"second-warning")
        .unwrap();
    let mut contents = ChunkSpool::new(&target);
    contents
        .push(
            ids::DEDUP_BLOCK,
            Category::Texture,
            &dedup_payload(b"shared-block"),
        )
        .unwrap();
    Fixture {
        path,
        objects,
        contents,
    }
}

fn write_fixture(fixture: &Fixture) -> u64 {
    let written = write(
        &fixture.path,
        GraphicsApi::Vulkan,
        &[
            Section {
                kind: SectionKind::Objects,
                spool: &fixture.objects,
            },
            Section {
                kind: SectionKind::Contents,
                spool: &fixture.contents,
            },
        ],
    )
    .unwrap();
    written.stats.chunks as u64
}

#[test]
fn write_then_read_complete_round_trip_preserves_every_chunk() {
    let fixture = build_fixture("roundtrip");
    let written = write_fixture(&fixture);
    assert_eq!(written, 5);

    let mut reader = CaptureReader::open(&fixture.path, Verification::Complete).unwrap();
    assert_eq!(reader.api(), GraphicsApi::Vulkan);
    let mut payloads = Vec::new();
    while let Some(chunk) = reader.next_metadata_chunk().unwrap() {
        assert_eq!(chunk.id, ids::WARNING);
        payloads.push(chunk.data);
    }
    assert_eq!(
        payloads,
        [b"first-warning".to_vec(), b"second-warning".to_vec()]
    );

    let stats = reader.stats();
    assert_eq!(stats.api, GraphicsApi::Vulkan);
    assert_eq!(stats.chunks, 6);
    assert_eq!(stats.category(Category::Metadata), 3);
    assert_eq!(stats.category(Category::Texture), 1);

    std::fs::remove_file(&fixture.path).unwrap();
}

#[test]
fn write_rejects_existing_destination_and_empty_section_list() {
    let fixture = build_fixture("exists");
    write_fixture(&fixture);
    let again = write(
        &fixture.path,
        GraphicsApi::Vulkan,
        &[Section {
            kind: SectionKind::Objects,
            spool: &fixture.objects,
        }],
    );
    assert!(matches!(again, Err(Error::DestinationExists(_))));

    let empty_path = unique_path("empty");
    let empty = write(&empty_path, GraphicsApi::Vulkan, &[]);
    assert!(matches!(empty, Err(Error::EmptyDirectory)));

    std::fs::remove_file(&fixture.path).unwrap();
}

#[test]
fn reader_rejects_bad_magic_version_and_truncation() {
    let fixture = build_fixture("corrupt-header");
    write_fixture(&fixture);
    let pristine = std::fs::read(&fixture.path).unwrap();

    let bad_magic = unique_path("bad-magic");
    let mut bytes = pristine.clone();
    bytes[0] = b'X';
    std::fs::write(&bad_magic, &bytes).unwrap();
    assert!(matches!(
        CaptureReader::open(&bad_magic, Verification::Structural),
        Err(Error::Magic(_))
    ));

    let bad_version = unique_path("bad-version");
    let mut bytes = pristine.clone();
    bytes[9] = 1;
    std::fs::write(&bad_version, &bytes).unwrap();
    assert!(matches!(
        CaptureReader::open(&bad_version, Verification::Structural),
        Err(Error::Version { found: 1, .. })
    ));

    let truncated = unique_path("truncated");
    std::fs::write(&truncated, &pristine[..pristine.len() / 2]).unwrap();
    assert!(CaptureReader::open(&truncated, Verification::Complete).is_err());

    for path in [&bad_magic, &bad_version, &truncated, &fixture.path] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
fn reader_rejects_payload_corruption_and_trailing_data() {
    let fixture = build_fixture("corrupt-payload");
    write_fixture(&fixture);
    let pristine = std::fs::read(&fixture.path).unwrap();

    let corrupted = unique_path("flipped");
    let mut bytes = pristine.clone();
    let needle = b"first-warning";
    let position = bytes
        .windows(needle.len())
        .position(|window| window == needle)
        .expect("fixture payload is stored verbatim");
    bytes[position] ^= 0xFF;
    std::fs::write(&corrupted, &bytes).unwrap();
    assert!(matches!(
        collect_warnings_result(&corrupted),
        Err(Error::Checksum { .. })
    ));

    let trailing = unique_path("trailing");
    let mut bytes = pristine;
    bytes.push(0);
    std::fs::write(&trailing, &bytes).unwrap();
    assert!(matches!(
        collect_warnings_result(&trailing),
        Err(Error::TrailingData)
    ));

    let _ = std::fs::remove_file(&corrupted);
    let _ = std::fs::remove_file(&trailing);
    let _ = std::fs::remove_file(&fixture.path);
}

fn collect_warnings_result(path: &std::path::Path) -> Result<(), Error> {
    let mut reader = CaptureReader::open(path, Verification::Complete)?;
    while reader.next_metadata_chunk()?.is_some() {}
    Ok(())
}

#[test]
fn reader_skip_section_is_rejected_under_complete_verification() {
    let fixture = build_fixture("skip");
    write_fixture(&fixture);
    let mut reader = CaptureReader::open(&fixture.path, Verification::Complete).unwrap();
    assert!(matches!(
        reader.skip_section(SectionKind::Contents),
        Err(Error::SkippedSectionVerification)
    ));
    let _ = std::fs::remove_file(&fixture.path);
}

#[test]
fn record_cursor_replays_one_section_in_order() {
    let fixture = build_fixture("cursor");
    write_fixture(&fixture);

    let reader = CaptureReader::open(&fixture.path, Verification::Structural).unwrap();
    let section = reader.directory().find(SectionKind::Objects).unwrap();
    let mut cursor = RecordCursor::open(&fixture.path, section.offset, section.end()).unwrap();
    assert!(!cursor.exhausted());
    let first = cursor.next_record().unwrap().unwrap();
    assert_eq!(first.data, b"first-warning");
    let second = cursor.next_record().unwrap().unwrap();
    assert_eq!(second.data, b"second-warning");
    assert!(cursor.exhausted());
    assert!(cursor.next_record().unwrap().is_none());

    let _ = std::fs::remove_file(&fixture.path);
}

fn mutate_chunk_lengths(
    pristine: &[u8],
    offset: u64,
    stored_len: Option<u32>,
    raw_len: Option<u32>,
    name: &str,
) -> PathBuf {
    let path = unique_path(name);
    let mut bytes = pristine.to_vec();
    let at = offset as usize;
    if let Some(stored) = stored_len {
        bytes[at + 8..at + 12].copy_from_slice(&stored.to_le_bytes());
    }
    if let Some(raw) = raw_len {
        bytes[at + 12..at + 16].copy_from_slice(&raw.to_le_bytes());
    }
    std::fs::write(&path, &bytes).unwrap();
    path
}

#[test]
fn raw_file_open_rejects_section_directory_length_claim_beyond_format_limit() {
    let path = unique_path("raw-sd-claim");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(b"LAMPACAP");
    bytes.push(0);
    bytes.push(34);
    bytes.extend_from_slice(&[0, 0]);
    bytes.extend_from_slice(&28u64.to_le_bytes());
    bytes.extend_from_slice(&(1u32 << 28).to_le_bytes());
    bytes.extend_from_slice(&0u32.to_le_bytes());
    bytes.extend_from_slice(&999u32.to_le_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&0u16.to_le_bytes());
    bytes.push(0);
    bytes.extend_from_slice(&(1u32 << 28).to_le_bytes());
    bytes.extend_from_slice(&(1u32 << 28).to_le_bytes());
    bytes.extend_from_slice(&0u64.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    assert!(matches!(RawFile::open(&path), Err(Error::SectionCount(_))));
    let _ = std::fs::remove_file(&path);
}

#[test]
fn raw_file_scan_rejects_chunk_lengths_beyond_limits() {
    let fixture = build_fixture("raw-scan-claims");
    write_fixture(&fixture);
    let pristine = std::fs::read(&fixture.path).unwrap();
    let reader = CaptureReader::open(&fixture.path, Verification::Structural).unwrap();
    let section = reader.directory().find(SectionKind::Contents).unwrap();

    let huge_stored = mutate_chunk_lengths(
        &pristine,
        section.offset,
        Some(u32::MAX),
        None,
        "raw-huge-stored",
    );
    let mut file = RawFile::open(&huge_stored).unwrap();
    let entry = file.directory.find(SectionKind::Contents).unwrap();
    assert!(matches!(file.scan(entry), Err(Error::ChunkTooLarge { .. })));

    let huge_raw = mutate_chunk_lengths(
        &pristine,
        section.offset,
        None,
        Some((256 * 1024 * 1024) + 1),
        "raw-huge-raw",
    );
    let mut file = RawFile::open(&huge_raw).unwrap();
    let entry = file.directory.find(SectionKind::Contents).unwrap();
    assert!(matches!(
        file.scan(entry),
        Err(Error::ChunkRawTooLarge { .. })
    ));

    let beyond_section = mutate_chunk_lengths(
        &pristine,
        section.offset,
        Some(1 << 20),
        None,
        "raw-cross-section",
    );
    let mut file = RawFile::open(&beyond_section).unwrap();
    let entry = file.directory.find(SectionKind::Contents).unwrap();
    assert!(matches!(
        file.scan(entry),
        Err(Error::PayloadBeyondFile { .. })
    ));

    for path in [&huge_stored, &huge_raw, &beyond_section, &fixture.path] {
        let _ = std::fs::remove_file(path);
    }
}

fn mutate_directory_chunks(pristine: &[u8], declared: u64, name: &str) -> PathBuf {
    let path = unique_path(name);
    let mut bytes = pristine.to_vec();
    let directory_offset =
        u64::from_le_bytes(bytes[12..20].try_into().expect("header offset")) as usize;
    let directory_len =
        u32::from_le_bytes(bytes[20..24].try_into().expect("header length")) as usize;
    let payload_start = directory_offset + 24;
    let chunks_at = payload_start + 4 + 4 + 8 + 8;
    bytes[chunks_at..chunks_at + 8].copy_from_slice(&declared.to_le_bytes());
    let checksum = xxhash_rust::xxh3::xxh3_64(&bytes[payload_start..payload_start + directory_len]);
    bytes[directory_offset + 16..directory_offset + 24].copy_from_slice(&checksum.to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();
    path
}

#[test]
fn raw_file_scan_rejects_declared_chunk_count_mismatch() {
    let fixture = build_fixture("raw-declared-chunks");
    write_fixture(&fixture);
    let pristine = std::fs::read(&fixture.path).unwrap();

    let mismatch = mutate_directory_chunks(&pristine, 3, "raw-declared-three");
    let mut file = RawFile::open(&mismatch).unwrap();
    let entry = file.directory.find(SectionKind::Objects).unwrap();
    assert!(matches!(
        file.scan(entry),
        Err(Error::SectionChunks {
            section: "objects",
            declared: 3,
            actual: 2
        })
    ));

    let huge = mutate_directory_chunks(&pristine, u64::MAX, "raw-declared-huge");
    let mut file = RawFile::open(&huge).unwrap();
    let entry = file.directory.find(SectionKind::Objects).unwrap();
    assert!(matches!(
        file.scan(entry),
        Err(Error::SectionChunks {
            section: "objects",
            declared: u64::MAX,
            ..
        })
    ));

    let _ = std::fs::remove_file(&mismatch);
    let _ = std::fs::remove_file(&huge);
    let _ = std::fs::remove_file(&fixture.path);
}

#[test]
fn record_cursor_rejects_chunk_stored_length_beyond_limit() {
    let fixture = build_fixture("cursor-claim");
    write_fixture(&fixture);
    let pristine = std::fs::read(&fixture.path).unwrap();
    let reader = CaptureReader::open(&fixture.path, Verification::Structural).unwrap();
    let section = reader.directory().find(SectionKind::Objects).unwrap();
    let mutated = mutate_chunk_lengths(
        &pristine,
        section.offset,
        Some(u32::MAX),
        None,
        "cursor-huge",
    );
    let mut cursor = RecordCursor::open(&mutated, section.offset, section.end()).unwrap();
    assert!(matches!(
        cursor.next_record(),
        Err(Error::ChunkTooLarge { .. })
    ));
    let _ = std::fs::remove_file(&mutated);
    let _ = std::fs::remove_file(&fixture.path);
}

#[test]
fn raw_file_read_range_rejects_reads_past_the_file() {
    let fixture = build_fixture("raw-range");
    write_fixture(&fixture);
    let mut file = RawFile::open(&fixture.path).unwrap();
    assert!(matches!(
        file.read_range(file.file_len - 4, 1024),
        Err(Error::RangeBeyondFile { .. })
    ));
    assert!(matches!(
        file.read_range(u64::MAX - 1, 1024),
        Err(Error::RangeBeyondFile { .. })
    ));
    let _ = std::fs::remove_file(&fixture.path);
}

#[test]
fn spool_dedup_index_registers_blocks_at_append_time() {
    let fixture = build_fixture("scan");
    let index = fixture.contents.dedup_index();
    assert_eq!(index.len(), 1);
    let expected = xxhash_rust::xxh3::xxh3_128(b"shared-block").to_le_bytes();
    assert_eq!(index[0], (expected, 0));
}

#[test]
fn spool_dedup_index_keeps_first_offset_and_rebases_on_merge() {
    let path = unique_path("dedup-merge");
    let target = SpoolTarget::beside(&path);
    let mut left = ChunkSpool::new(&target);
    left.push(
        ids::DEDUP_BLOCK,
        Category::Texture,
        &dedup_payload(b"alpha"),
    )
    .unwrap();
    left.push(
        ids::DEDUP_BLOCK,
        Category::Texture,
        &dedup_payload(b"alpha"),
    )
    .unwrap();
    let left_len = left.len();
    let mut right = ChunkSpool::new(&target);
    right
        .push(ids::DEDUP_BLOCK, Category::Texture, &dedup_payload(b"beta"))
        .unwrap();
    right
        .push(
            ids::DEDUP_BLOCK,
            Category::Texture,
            &dedup_payload(b"alpha"),
        )
        .unwrap();
    let right_len = right.len();
    left.merge(right).unwrap();
    let index = left.dedup_index();
    let alpha = xxhash_rust::xxh3::xxh3_128(b"alpha").to_le_bytes();
    let beta = xxhash_rust::xxh3::xxh3_128(b"beta").to_le_bytes();
    assert_eq!(index.len(), 2);
    assert!(index.contains(&(alpha, 0)));
    assert!(index.contains(&(beta, left_len)));
    assert_eq!(left.len(), left_len + right_len);
}

#[test]
fn spool_push_batch_preserves_order_and_stats() {
    let path = unique_path("batch");
    let target = SpoolTarget::beside(&path);
    let mut spool = ChunkSpool::new(&target);
    let records = vec![
        vec![lampas_format::Record::new(
            ids::WARNING,
            Category::Metadata,
            b"alpha".to_vec(),
        )],
        vec![lampas_format::Record::new(
            ids::CAPTURE_INFO,
            Category::Metadata,
            b"beta".to_vec(),
        )],
    ];
    spool.push_batch(&records).unwrap();
    assert_eq!(spool.chunk_count(), 2);
    assert_eq!(spool.stats().metadata_chunks, 2);
    assert!(!spool.is_empty());
}
