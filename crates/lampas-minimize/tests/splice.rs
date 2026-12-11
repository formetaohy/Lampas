use std::collections::BTreeSet;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use lampas_format::{ChunkSpool, SpoolTarget};
use lampas_minimize::splice::{BlockWriter, ordinal_remap, splice_block};
use lampas_model::CommandBlockEncoder;

fn unique_path(name: &str) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "lampas-minimize-splice-{name}-{}-{sequence}.lcap",
        std::process::id()
    ))
}

fn block(recording: u32, bodies: &[&[u8]]) -> Vec<u8> {
    let mut encoder = CommandBlockEncoder::new(recording);
    for body in bodies {
        encoder.emit(|writer| writer.bytes(body));
    }
    encoder.finish()
}

#[test]
fn ordinal_remap_shifts_by_deleted_actions_below() {
    let total = BTreeSet::from([1, 3, 5]);
    let kept = BTreeSet::from([1, 5]);
    assert_eq!(ordinal_remap(&total, &kept, 1), Some(1));
    assert_eq!(ordinal_remap(&total, &kept, 5), Some(4));
    assert_eq!(ordinal_remap(&total, &kept, 0), Some(0));
}

#[test]
fn ordinal_remap_rejects_deleted_known_action() {
    let total = BTreeSet::from([1, 3, 5]);
    let kept = BTreeSet::from([1, 5]);
    assert_eq!(ordinal_remap(&total, &kept, 3), None);
}

#[test]
fn ordinal_remap_counts_only_deleted_known_actions() {
    let total = BTreeSet::from([1, 3, 5]);
    let kept = BTreeSet::from([1, 5]);
    assert_eq!(ordinal_remap(&total, &kept, 2), Some(2));
    assert_eq!(ordinal_remap(&total, &kept, 4), Some(3));
    assert_eq!(ordinal_remap(&total, &kept, 7), Some(6));
}

#[test]
fn ordinal_remap_with_nothing_deleted_is_identity() {
    let total = BTreeSet::from([2, 4]);
    assert_eq!(ordinal_remap(&total, &total, 4), Some(4));
    assert_eq!(
        ordinal_remap(&BTreeSet::new(), &BTreeSet::new(), 9),
        Some(9)
    );
}

#[test]
fn splice_block_skips_deleted_ordinals() {
    let path = unique_path("splice-skip");
    let target = SpoolTarget::beside(&path);
    let mut spool = ChunkSpool::new(&target);
    let payload = block(7, &[b"alpha", b"bravo", b"charlie"]);
    let mut writer = BlockWriter::new(7);
    let scanned = splice_block(
        &payload,
        &mut spool,
        7,
        0,
        &BTreeSet::from([1]),
        &mut writer,
    )
    .unwrap();
    assert_eq!(scanned, 3);
    assert_eq!(writer.commands, 2);
    writer.seal(&mut spool).unwrap();
    assert_eq!(spool.chunk_count(), 1);
}

#[test]
fn splice_block_respects_base_ordinal() {
    let path = unique_path("splice-base");
    let target = SpoolTarget::beside(&path);
    let mut spool = ChunkSpool::new(&target);
    let payload = block(3, &[b"one", b"two"]);
    let mut writer = BlockWriter::new(3);
    let scanned = splice_block(
        &payload,
        &mut spool,
        3,
        10,
        &BTreeSet::from([10]),
        &mut writer,
    )
    .unwrap();
    assert_eq!(scanned, 2);
    assert_eq!(writer.commands, 1);
}

#[test]
fn splice_block_rejects_mismatched_recording() {
    let path = unique_path("splice-recording");
    let target = SpoolTarget::beside(&path);
    let mut spool = ChunkSpool::new(&target);
    let payload = block(9, &[b"one"]);
    let mut writer = BlockWriter::new(7);
    let result = splice_block(&payload, &mut spool, 7, 0, &BTreeSet::new(), &mut writer);
    assert!(result.is_err());
    assert_eq!(writer.commands, 0);
}

#[test]
fn splice_block_rejects_truncated_payload() {
    let path = unique_path("splice-truncated");
    let target = SpoolTarget::beside(&path);
    let mut spool = ChunkSpool::new(&target);
    let mut payload = block(7, &[b"alpha", b"bravo"]);
    payload.truncate(10);
    let mut writer = BlockWriter::new(7);
    let result = splice_block(&payload, &mut spool, 7, 0, &BTreeSet::new(), &mut writer);
    assert!(result.is_err());
}

#[test]
fn block_writer_seal_without_commands_is_noop() {
    let path = unique_path("seal-empty");
    let target = SpoolTarget::beside(&path);
    let mut spool = ChunkSpool::new(&target);
    let mut writer = BlockWriter::new(1);
    writer.seal(&mut spool).unwrap();
    assert_eq!(writer.commands, 0);
    assert_eq!(spool.chunk_count(), 0);
    assert!(spool.is_empty());
}

#[test]
fn block_writer_emit_then_seal_pushes_one_chunk() {
    let path = unique_path("seal-one");
    let target = SpoolTarget::beside(&path);
    let mut spool = ChunkSpool::new(&target);
    let mut writer = BlockWriter::new(1);
    writer.emit(&mut spool, b"body").unwrap();
    assert_eq!(writer.commands, 1);
    writer.seal(&mut spool).unwrap();
    assert_eq!(spool.chunk_count(), 1);
    writer.seal(&mut spool).unwrap();
    assert_eq!(spool.chunk_count(), 1);
}
