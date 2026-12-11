use lampas_format::chunk::ids;
use lampas_format::{ChunkId, chunk_id};

#[test]
fn chunk_id_bytes_round_trip_through_raw() {
    let id = chunk_id(b"CINF");
    assert_eq!(id.bytes(), *b"CINF");
    assert_eq!(ChunkId::from_raw(id.raw()), id);
    assert_eq!(id.raw(), u32::from_le_bytes(*b"CINF"));
}

#[test]
fn chunk_id_display_prints_ascii_name() {
    assert_eq!(ids::CAPTURE_INFO.to_string(), "CINF");
    assert_eq!(ids::SECTION_DIRECTORY.to_string(), "SDIR");
    assert_eq!(ids::END.to_string(), "END\\x20");
}

#[test]
fn chunk_id_display_escapes_non_graphic_bytes() {
    let id = ChunkId::from_raw(u32::from_le_bytes([0x01, b'A', 0x7F, b'B']));
    assert_eq!(id.to_string(), "\\x01A\\x7fB");
}

#[test]
fn known_ids_are_pairwise_distinct() {
    for (index, id) in ids::KNOWN.iter().enumerate() {
        for other in &ids::KNOWN[index + 1..] {
            assert_ne!(id, other);
        }
    }
    assert_eq!(ids::KNOWN.len(), 45);
}

#[test]
fn known_ids_cover_every_exported_constant() {
    assert!(ids::KNOWN.contains(&ids::DEDUP_BLOCK));
    assert!(ids::KNOWN.contains(&ids::DEDUP_INDEX));
    assert!(ids::KNOWN.contains(&ids::SECTION_DIRECTORY));
    assert!(ids::KNOWN.contains(&ids::END));
}
