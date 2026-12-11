use std::io::Write;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use lampas_core::GraphicsApi;
use lampas_format::chunk::ids;
use lampas_format::policy::Category;
use lampas_format::reader::Verification;
use lampas_format::section::SectionKind;
use lampas_format::spool::{ChunkSpool, SpoolTarget};
use lampas_format::{CaptureReader, Error, Section, TailCursor, TailStatus};

fn unique_path(name: &str) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "lampas-format-tail-{name}-{}-{sequence}.lcap",
        std::process::id()
    ))
}

fn write_pristine(name: &str) -> PathBuf {
    let path = unique_path(name);
    let target = SpoolTarget::beside(&path);
    let mut objects = ChunkSpool::new(&target);
    objects
        .push(ids::WARNING, Category::Metadata, b"first-warning")
        .unwrap();
    objects
        .push(ids::WARNING, Category::Metadata, b"second-warning")
        .unwrap();
    lampas_format::write(
        &path,
        GraphicsApi::Vulkan,
        &[Section {
            kind: SectionKind::Objects,
            spool: &objects,
        }],
    )
    .unwrap();
    path
}

fn append(path: &std::path::Path, bytes: &[u8]) {
    let mut file = std::fs::OpenOptions::new().append(true).open(path).unwrap();
    file.write_all(bytes).unwrap();
    file.flush().unwrap();
}

#[test]
fn tail_cursor_moves_from_pending_to_complete_over_appended_end() {
    let pristine_path = write_pristine("append-complete");
    let pristine = std::fs::read(&pristine_path).unwrap();
    let reader = CaptureReader::open(&pristine_path, Verification::Structural).unwrap();
    let directory_end = reader.directory().end();
    drop(reader);

    let partial_path = unique_path("append-partial");
    std::fs::write(&partial_path, &pristine[..directory_end as usize]).unwrap();

    let mut tail = TailCursor::open(&partial_path).unwrap();
    let mut positions = vec![tail.cursor()];
    assert_eq!(tail.poll().unwrap(), TailStatus::Pending);
    positions.push(tail.cursor());
    assert_eq!(tail.cursor(), directory_end);

    append(
        &partial_path,
        &pristine[directory_end as usize..directory_end as usize + 10],
    );
    assert_eq!(tail.poll().unwrap(), TailStatus::Pending);
    positions.push(tail.cursor());
    assert_eq!(tail.cursor(), directory_end);

    append(
        &partial_path,
        &pristine[directory_end as usize + 10..directory_end as usize + 24],
    );
    assert_eq!(tail.poll().unwrap(), TailStatus::Pending);
    positions.push(tail.cursor());
    assert_eq!(tail.cursor(), directory_end);

    append(&partial_path, &pristine[directory_end as usize + 24..]);
    assert_eq!(tail.poll().unwrap(), TailStatus::Complete);
    positions.push(tail.cursor());
    assert_eq!(tail.cursor(), pristine.len() as u64);
    assert_eq!(tail.poll().unwrap(), TailStatus::Complete);

    for pair in positions.windows(2) {
        assert!(pair[0] <= pair[1]);
    }

    let _ = std::fs::remove_file(&partial_path);
    let _ = std::fs::remove_file(&pristine_path);
}

#[test]
fn tail_cursor_rejects_corrupt_chunk_header() {
    let pristine_path = write_pristine("corrupt-header");
    let reader = CaptureReader::open(&pristine_path, Verification::Structural).unwrap();
    let section = reader.directory().find(SectionKind::Objects).unwrap();
    drop(reader);

    let corrupt_path = unique_path("corrupt-header-bytes");
    let mut bytes = std::fs::read(&pristine_path).unwrap();
    bytes[section.offset as usize + 4] = 0xFF;
    std::fs::write(&corrupt_path, &bytes).unwrap();

    let mut tail = TailCursor::open(&corrupt_path).unwrap();
    assert!(matches!(tail.poll(), Err(Error::ChunkFlags { .. })));

    let _ = std::fs::remove_file(&corrupt_path);
    let _ = std::fs::remove_file(&pristine_path);
}
