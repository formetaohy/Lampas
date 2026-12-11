use lampas_core::binary::{Reader, Writer};
use lampas_format::Error;
use lampas_format::section::{SectionDirectory, SectionEntry, SectionKind};

fn entry(kind: SectionKind, offset: u64, length: u64, chunks: u64) -> SectionEntry {
    SectionEntry {
        kind,
        offset,
        length,
        chunks,
    }
}

#[test]
fn section_kind_code_round_trip_covers_every_variant() {
    for kind in SectionKind::ALL {
        assert_eq!(SectionKind::from_code(kind.code()), Some(kind));
    }
    assert_eq!(SectionKind::from_code(4), None);
    assert_eq!(SectionKind::from_code(u8::MAX), None);
}

#[test]
fn section_kind_names_are_the_declared_words() {
    assert_eq!(SectionKind::Objects.name(), "objects");
    assert_eq!(SectionKind::Contents.name(), "contents");
    assert_eq!(SectionKind::Recordings.name(), "recordings");
    assert_eq!(SectionKind::Frames.name(), "frames");
}

#[test]
fn section_entry_end_saturates_and_contains_is_half_open() {
    let section = entry(SectionKind::Objects, 100, 50, 3);
    assert_eq!(section.end(), 150);
    assert!(section.contains(100));
    assert!(section.contains(149));
    assert!(!section.contains(150));
    assert!(!section.contains(99));
    let huge = entry(SectionKind::Objects, u64::MAX - 1, 10, 0);
    assert_eq!(huge.end(), u64::MAX);
}

#[test]
fn directory_sorts_entries_by_offset_and_finds_by_kind() {
    let directory = SectionDirectory::new(vec![
        entry(SectionKind::Frames, 200, 30, 1),
        entry(SectionKind::Objects, 100, 100, 2),
    ])
    .unwrap();
    assert_eq!(directory.entries()[0].kind, SectionKind::Objects);
    assert_eq!(directory.find(SectionKind::Frames).unwrap().offset, 200);
    assert_eq!(directory.find(SectionKind::Contents), None);
    assert_eq!(directory.end(), 230);
    assert_eq!(
        directory.section_of(150).unwrap().kind,
        SectionKind::Objects
    );
    assert_eq!(directory.section_of(200).unwrap().kind, SectionKind::Frames);
    assert_eq!(directory.section_of(99), None);
}

#[test]
fn directory_rejects_duplicate_kind_and_overlap() {
    let duplicate = SectionDirectory::new(vec![
        entry(SectionKind::Objects, 0, 10, 1),
        entry(SectionKind::Objects, 10, 10, 1),
    ]);
    assert!(matches!(duplicate, Err(Error::DuplicateSection("objects"))));

    let overlapping = SectionDirectory::new(vec![
        entry(SectionKind::Objects, 0, 20, 1),
        entry(SectionKind::Contents, 10, 20, 1),
    ]);
    assert!(matches!(overlapping, Err(Error::SectionOverlap)));
}

#[test]
fn directory_require_layout_rejects_gap_and_misplaced_start() {
    let directory = SectionDirectory::new(vec![
        entry(SectionKind::Objects, 100, 50, 1),
        entry(SectionKind::Contents, 200, 50, 1),
    ])
    .unwrap();
    assert!(matches!(
        directory.require_layout(100),
        Err(Error::SectionGap("contents"))
    ));
    assert!(matches!(
        directory.require_layout(90),
        Err(Error::SectionGap("objects"))
    ));
    let empty = SectionDirectory::new(vec![]).unwrap();
    assert!(matches!(
        empty.require_layout(0),
        Err(Error::EmptyDirectory)
    ));
}

#[test]
fn directory_encode_decode_round_trip_preserves_entries() {
    let directory = SectionDirectory::new(vec![
        entry(SectionKind::Objects, 80, 120, 7),
        entry(SectionKind::Contents, 200, 40, 1),
        entry(SectionKind::Frames, 240, 0, 0),
    ])
    .unwrap();
    let mut writer = Writer::new();
    directory.encode(&mut writer).unwrap();
    let payload = writer.finish();
    assert_eq!(payload.len(), SectionDirectory::encoded_len(3));

    let mut reader = Reader::new(&payload);
    let decoded = SectionDirectory::decode(&mut reader).unwrap();
    reader.finish().unwrap();
    assert_eq!(decoded.entries(), directory.entries());
}

#[test]
fn directory_decode_rejects_non_zero_padding() {
    let mut writer = Writer::new();
    writer.count(1).unwrap();
    writer.u8(SectionKind::Objects.code());
    writer.bytes(&[1, 0, 0]);
    writer.u64(0);
    writer.u64(0);
    writer.u64(0);
    let payload = writer.finish();
    let mut reader = Reader::new(&payload);
    assert!(matches!(
        SectionDirectory::decode(&mut reader),
        Err(Error::SectionPadding)
    ));
}

#[test]
fn directory_decode_rejects_unknown_kind_and_excess_count() {
    let mut writer = Writer::new();
    writer.count(1).unwrap();
    writer.u8(9);
    writer.bytes(&[0, 0, 0]);
    writer.u64(0);
    writer.u64(0);
    writer.u64(0);
    let payload = writer.finish();
    let mut reader = Reader::new(&payload);
    assert!(matches!(
        SectionDirectory::decode(&mut reader),
        Err(Error::UnknownSection(9))
    ));

    let mut writer = Writer::new();
    writer.count(5).unwrap();
    let payload = writer.finish();
    let mut reader = Reader::new(&payload);
    assert!(matches!(
        SectionDirectory::decode(&mut reader),
        Err(Error::SectionCount(5))
    ));
}

#[test]
fn encoded_len_matches_the_wire_layout() {
    assert_eq!(SectionDirectory::encoded_len(0), 4);
    assert_eq!(SectionDirectory::encoded_len(1), 4 + 28);
    assert_eq!(SectionDirectory::encoded_len(4), 4 + 4 * 28);
}
