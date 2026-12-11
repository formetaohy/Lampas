use lampas_format::chunk::ids;
use lampas_format::error::Error;
use lampas_format::policy::Category;
use lampas_format::reader::{RawHeader, decode_payload, parse_raw_header};
use lampas_format::stream::{FLAG_COMPRESSED, FLAG_FRAGMENT};

fn raw_header(
    id: lampas_format::ChunkId,
    flags: u8,
    part: u16,
    last: u8,
    stored_len: u32,
    raw_len: u32,
    checksum: u64,
) -> [u8; 24] {
    let mut header = [0_u8; 24];
    header[0..4].copy_from_slice(&id.raw().to_le_bytes());
    header[4] = flags;
    header[5..7].copy_from_slice(&part.to_le_bytes());
    header[7] = last;
    header[8..12].copy_from_slice(&stored_len.to_le_bytes());
    header[12..16].copy_from_slice(&raw_len.to_le_bytes());
    header[16..24].copy_from_slice(&checksum.to_le_bytes());
    header
}

#[test]
fn parse_raw_header_decodes_every_field() {
    let flags = FLAG_COMPRESSED | FLAG_FRAGMENT | (Category::Geometry.code() << 2);
    let parsed = parse_raw_header(&raw_header(ids::CONTENT, flags, 3, 1, 40, 99, 7)).unwrap();
    assert_eq!(parsed.id, ids::CONTENT);
    assert_eq!(parsed.flags, FLAG_COMPRESSED | FLAG_FRAGMENT);
    assert_eq!(parsed.category, Category::Geometry);
    assert_eq!(parsed.part, 3);
    assert!(parsed.last);
    assert_eq!(parsed.stored_len, 40);
    assert_eq!(parsed.raw_len, 99);
    assert_eq!(parsed.checksum, 7);
}

#[test]
fn parse_raw_header_rejects_unknown_flag_bits() {
    let header = raw_header(ids::WARNING, 0x80, 0, 0, 0, 0, 0);
    assert!(matches!(
        parse_raw_header(&header),
        Err(Error::ChunkFlags { .. })
    ));
}

#[test]
fn parse_raw_header_rejects_part_on_unfragmented_chunk() {
    let header = raw_header(ids::WARNING, 0, 1, 0, 0, 0, 0);
    assert!(matches!(
        parse_raw_header(&header),
        Err(Error::ChunkFlags { .. })
    ));
    let header = raw_header(ids::WARNING, 0, 0, 1, 0, 0, 0);
    assert!(matches!(
        parse_raw_header(&header),
        Err(Error::ChunkFlags { .. })
    ));
}

#[test]
fn parse_raw_header_rejects_last_marker_above_one() {
    let header = raw_header(ids::CONTENT, FLAG_FRAGMENT, 0, 2, 0, 0, 0);
    assert!(matches!(
        parse_raw_header(&header),
        Err(Error::ChunkFlags { .. })
    ));
}

#[test]
fn decode_payload_returns_stored_bytes_when_checksum_matches() {
    let payload = b"lampas".to_vec();
    let header = RawHeader {
        id: ids::WARNING,
        flags: 0,
        category: Category::Metadata,
        part: 0,
        last: false,
        stored_len: payload.len() as u32,
        raw_len: payload.len() as u32,
        checksum: xxhash_rust::xxh3::xxh3_64(&payload),
    };
    assert_eq!(decode_payload(&header, payload.clone()).unwrap(), payload);
}

#[test]
fn decode_payload_rejects_checksum_mismatch() {
    let header = RawHeader {
        id: ids::WARNING,
        flags: 0,
        category: Category::Metadata,
        part: 0,
        last: false,
        stored_len: 3,
        raw_len: 3,
        checksum: 0,
    };
    assert!(matches!(
        decode_payload(&header, vec![1, 2, 3]),
        Err(Error::Checksum { id }) if id == ids::WARNING
    ));
}

#[test]
fn decode_payload_rejects_length_disagreement() {
    let payload = vec![9_u8; 4];
    let header = RawHeader {
        id: ids::WARNING,
        flags: 0,
        category: Category::Metadata,
        part: 0,
        last: false,
        stored_len: 4,
        raw_len: 8,
        checksum: xxhash_rust::xxh3::xxh3_64(&payload),
    };
    assert!(matches!(
        decode_payload(&header, payload),
        Err(Error::PayloadOverflow { .. })
    ));
}

#[test]
fn decode_payload_rejects_raw_length_beyond_chunk_limit_before_decompress() {
    let header = RawHeader {
        id: ids::CONTENT,
        flags: FLAG_COMPRESSED,
        category: Category::Texture,
        part: 0,
        last: false,
        stored_len: 3,
        raw_len: (256 * 1024 * 1024) + 1,
        checksum: 0,
    };
    assert!(matches!(
        decode_payload(&header, vec![1, 2, 3]),
        Err(Error::ChunkRawTooLarge { .. })
    ));
}

#[test]
fn decode_payload_rejects_stored_buffer_shorter_than_declared_stored_length() {
    let header = RawHeader {
        id: ids::WARNING,
        flags: 0,
        category: Category::Metadata,
        part: 0,
        last: false,
        stored_len: 4,
        raw_len: 4,
        checksum: 0,
    };
    assert!(matches!(
        decode_payload(&header, vec![1, 2, 3]),
        Err(Error::PayloadOverflow { .. })
    ));
}

#[test]
fn decode_payload_decompresses_zstd_payload() {
    let payload = vec![3_u8; 4096];
    let stored = zstd::bulk::compress(&payload, 3).unwrap();
    let header = RawHeader {
        id: ids::CONTENT,
        flags: FLAG_COMPRESSED,
        category: Category::Texture,
        part: 0,
        last: false,
        stored_len: stored.len() as u32,
        raw_len: payload.len() as u32,
        checksum: xxhash_rust::xxh3::xxh3_64(&payload),
    };
    assert_eq!(decode_payload(&header, stored).unwrap(), payload);
}
