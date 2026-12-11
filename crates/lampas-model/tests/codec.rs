use lampas_core::binary::{Reader, Writer};
use lampas_image::ClearValue;
use lampas_model::Error;
use lampas_model::codec::{
    get_bytes, get_clear, get_ints, get_option_u32, get_option_u64, get_strings, get_uints,
    get_vec, put_bytes, put_clear, put_ints, put_option_u32, put_option_u64, put_strings,
    put_uints, put_vec,
};

#[test]
fn clear_float_round_trip_preserves_components() {
    let value = ClearValue::Float([0.25, -1.5, 3.75, 1.0]);
    let mut writer = Writer::new();
    put_clear(&mut writer, value);
    let bytes = writer.finish();
    assert_eq!(bytes[0], 0);
    let mut reader = Reader::new(&bytes);
    assert_eq!(get_clear(&mut reader).unwrap(), value);
    reader.finish().unwrap();
}

#[test]
fn clear_uint_round_trip_preserves_components() {
    let value = ClearValue::Uint([0, 7, 65_535, u32::MAX]);
    let mut writer = Writer::new();
    put_clear(&mut writer, value);
    let bytes = writer.finish();
    assert_eq!(bytes[0], 1);
    let mut reader = Reader::new(&bytes);
    assert_eq!(get_clear(&mut reader).unwrap(), value);
    reader.finish().unwrap();
}

#[test]
fn clear_sint_round_trip_preserves_components() {
    let value = ClearValue::Sint([-2_147_483_648, -1, 0, 2_147_483_647]);
    let mut writer = Writer::new();
    put_clear(&mut writer, value);
    let bytes = writer.finish();
    assert_eq!(bytes[0], 2);
    let mut reader = Reader::new(&bytes);
    assert_eq!(get_clear(&mut reader).unwrap(), value);
    reader.finish().unwrap();
}

#[test]
fn clear_depth_stencil_round_trip_preserves_components() {
    let value = ClearValue::DepthStencil {
        depth: 0.625,
        stencil: 171,
    };
    let mut writer = Writer::new();
    put_clear(&mut writer, value);
    let bytes = writer.finish();
    assert_eq!(bytes[0], 3);
    let mut reader = Reader::new(&bytes);
    assert_eq!(get_clear(&mut reader).unwrap(), value);
    reader.finish().unwrap();
}

#[test]
fn clear_reader_rejects_unknown_tag() {
    let mut reader = Reader::new(&[9_u8]);
    let error = get_clear(&mut reader).unwrap_err();
    assert!(matches!(
        error,
        Error::UnknownTag {
            kind: "clear value",
            value: 9
        }
    ));
}

#[test]
fn clear_reader_rejects_truncated_float() {
    let mut reader = Reader::new(&[0_u8, 0, 0]);
    assert!(get_clear(&mut reader).is_err());
}

#[test]
fn option_u32_round_trip_covers_none_and_some() {
    let mut writer = Writer::new();
    put_option_u32(&mut writer, None);
    put_option_u32(&mut writer, Some(42));
    put_option_u32(&mut writer, Some(0));
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert_eq!(get_option_u32(&mut reader).unwrap(), None);
    assert_eq!(get_option_u32(&mut reader).unwrap(), Some(42));
    assert_eq!(get_option_u32(&mut reader).unwrap(), Some(0));
    reader.finish().unwrap();
}

#[test]
fn option_u64_round_trip_covers_extremes() {
    let mut writer = Writer::new();
    put_option_u64(&mut writer, Some(u64::MAX));
    put_option_u64(&mut writer, None);
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert_eq!(get_option_u64(&mut reader).unwrap(), Some(u64::MAX));
    assert_eq!(get_option_u64(&mut reader).unwrap(), None);
    reader.finish().unwrap();
}

#[test]
fn bytes_round_trip_preserves_payload_and_empty() {
    let mut writer = Writer::new();
    put_bytes(&mut writer, &[9, 8, 7, 6]).unwrap();
    put_bytes(&mut writer, &[]).unwrap();
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert_eq!(get_bytes(&mut reader).unwrap(), vec![9, 8, 7, 6]);
    assert_eq!(get_bytes(&mut reader).unwrap(), Vec::<u8>::new());
    reader.finish().unwrap();
}

#[test]
fn bytes_reader_rejects_length_beyond_payload() {
    let mut writer = Writer::new();
    writer.u32(100);
    writer.bytes(&[1, 2, 3]);
    let payload = writer.finish();
    let mut reader = Reader::new(&payload);
    assert!(get_bytes(&mut reader).is_err());
}

#[test]
fn strings_round_trip_preserves_entries() {
    let items = vec!["alpha".to_owned(), String::new(), "héllo wörld".to_owned()];
    let mut writer = Writer::new();
    put_strings(&mut writer, &items).unwrap();
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert_eq!(get_strings(&mut reader).unwrap(), items);
    reader.finish().unwrap();
}

#[test]
fn vec_round_trip_preserves_order_and_values() {
    let items = vec![3_u32, 1, 4, 1, 5, 9];
    let mut writer = Writer::new();
    put_vec(&mut writer, &items, |writer, item| {
        writer.u32(*item);
        Ok(())
    })
    .unwrap();
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    let decoded = get_vec(&mut reader, |reader| Ok(reader.u32()?)).unwrap();
    assert_eq!(decoded, items);
    reader.finish().unwrap();
}

#[test]
fn vec_round_trip_of_empty_sequence() {
    let mut writer = Writer::new();
    put_vec(&mut writer, &Vec::<u32>::new(), |writer, _item| {
        writer.u32(0);
        Ok(())
    })
    .unwrap();
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    let decoded: Vec<u32> = get_vec(&mut reader, |reader| Ok(reader.u32()?)).unwrap();
    assert!(decoded.is_empty());
    reader.finish().unwrap();
}

#[test]
fn ints_round_trip_preserves_signed_values() {
    let mut writer = Writer::new();
    put_ints(&mut writer, &[-5_i32, 0, 123_456]);
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert_eq!(get_ints::<3>(&mut reader).unwrap(), [-5, 0, 123_456]);
    reader.finish().unwrap();
}

#[test]
fn uints_round_trip_preserves_values() {
    let mut writer = Writer::new();
    put_uints(&mut writer, &[0_u32, 77, u32::MAX]);
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert_eq!(get_uints::<3>(&mut reader).unwrap(), [0, 77, u32::MAX]);
    reader.finish().unwrap();
}

#[test]
fn ints_reader_rejects_truncated_payload() {
    let mut reader = Reader::new(&[1_u8, 0]);
    assert!(get_ints::<2>(&mut reader).is_err());
}
