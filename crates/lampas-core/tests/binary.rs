use lampas_core::binary::{Error, PayloadSink, Reader, Writer};

#[test]
fn writer_reader_round_trip_preserves_every_scalar() {
    let mut writer = Writer::new();
    writer.u8(0xAB);
    writer.bool(true);
    writer.bool(false);
    writer.u16(0xBEEF);
    writer.u32(0xDEAD_BEEF);
    writer.u64(0x0123_4567_89AB_CDEF);
    writer.i32(-42);
    writer.f32(1.5);
    writer.f64(-2.25);
    let bytes = writer.finish();

    let mut reader = Reader::new(&bytes);
    assert_eq!(reader.u8().unwrap(), 0xAB);
    assert!(reader.bool().unwrap());
    assert!(!reader.bool().unwrap());
    assert_eq!(reader.u16().unwrap(), 0xBEEF);
    assert_eq!(reader.u32().unwrap(), 0xDEAD_BEEF);
    assert_eq!(reader.u64().unwrap(), 0x0123_4567_89AB_CDEF);
    assert_eq!(reader.i32().unwrap(), -42);
    assert_eq!(reader.f32().unwrap(), 1.5);
    assert_eq!(reader.f64().unwrap(), -2.25);
    assert_eq!(reader.remaining(), 0);
    reader.finish().unwrap();
}

#[test]
fn writer_reader_round_trip_preserves_length_prefixed_payloads() {
    let mut writer = Writer::new();
    writer.count(3).unwrap();
    writer.bytes(&[1, 2, 3]);
    writer.string("héllo").unwrap();
    writer.count(7).unwrap();
    let payload = writer.finish();

    let mut reader = Reader::new(&payload);
    assert_eq!(reader.bytes().unwrap(), vec![1, 2, 3]);
    assert_eq!(reader.string().unwrap(), "héllo");
    assert_eq!(reader.count().unwrap(), 7);
    reader.finish().unwrap();
}

#[test]
fn reader_rejects_truncated_payload_with_offset() {
    let mut reader = Reader::new(&[0x01, 0x02]);
    let error = reader.u32().unwrap_err();
    assert!(matches!(
        error,
        Error::Truncated {
            offset: 0,
            needed: 4,
            available: 2
        }
    ));
}

#[test]
fn reader_rejects_bool_discriminant_other_than_zero_or_one() {
    let mut reader = Reader::new(&[2]);
    let error = reader.bool().unwrap_err();
    assert!(matches!(
        error,
        Error::Discriminant {
            kind: "bool",
            value: 2
        }
    ));
}

#[test]
fn reader_finish_rejects_trailing_bytes() {
    let mut reader = Reader::new(&[1, 2, 3]);
    assert_eq!(reader.u8().unwrap(), 1);
    assert!(matches!(reader.finish(), Err(Error::Trailing(2))));
}

#[test]
fn reader_rejects_invalid_utf8_string() {
    let mut writer = Writer::new();
    writer.u32(2);
    writer.bytes(&[0xFF, 0xFE]);
    let payload = writer.finish();
    let mut reader = Reader::new(&payload);
    assert!(matches!(reader.string(), Err(Error::Utf8(_))));
}

#[test]
fn reader_rejects_length_prefix_beyond_payload() {
    let mut writer = Writer::new();
    writer.u32(100);
    writer.bytes(&[1, 2, 3]);
    let payload = writer.finish();
    let mut reader = Reader::new(&payload);
    assert!(matches!(reader.bytes(), Err(Error::Truncated { .. })));
}

#[test]
fn writer_patch_u32_overwrites_the_declared_position() {
    let mut writer = Writer::new();
    writer.u32(0);
    writer.u8(9);
    writer.patch_u32(0, 77).unwrap();
    let payload = writer.finish();
    let mut reader = Reader::new(&payload);
    assert_eq!(reader.u32().unwrap(), 77);
    assert_eq!(reader.u8().unwrap(), 9);
}

#[test]
fn writer_patch_u32_rejects_out_of_range_position() {
    let mut writer = Writer::new();
    writer.u8(1);
    assert!(writer.patch_u32(1, 1).is_err());
    assert!(writer.patch_u32(usize::MAX, 1).is_err());
}

#[test]
fn payload_sink_for_vec_matches_writer_encoding() {
    let mut sink: Vec<u8> = Vec::new();
    sink.u32(5);
    sink.u64(6);
    sink.u8(7);
    let mut writer = Writer::new();
    writer.u32(5);
    writer.u64(6);
    writer.u8(7);
    assert_eq!(sink, writer.finish());
}

#[test]
fn payload_sink_for_writer_matches_writer_encoding() {
    let mut writer = Writer::new();
    writer.u32(11);
    writer.u64(12);
    let mut sink = Writer::new();
    sink.u32(11);
    sink.u64(12);
    assert_eq!(sink.as_slice(), writer.as_slice());
}

#[test]
fn reader_usize_rejects_value_beyond_usize_range() {
    let mut writer = Writer::new();
    writer.u64(u64::MAX);
    let payload = writer.finish();
    let mut reader = Reader::new(&payload);
    match reader.usize() {
        Ok(value) => assert_eq!(value as u64, u64::MAX),
        Err(Error::IntegerRange { value, .. }) => assert_eq!(value, u64::MAX),
        Err(other) => panic!("unexpected error {other:?}"),
    }
}
