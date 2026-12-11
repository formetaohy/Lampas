use std::io::Cursor;

use lampas_image::{Error, encode_exr, encode_png};

#[test]
fn png_output_carries_signature_and_parses_back() {
    let pixels = [255_u8, 0, 0, 255, 0, 255, 0, 128];
    let encoded = encode_png(2, 1, &pixels).unwrap();
    assert!(!encoded.is_empty());
    assert_eq!(
        &encoded[0..8],
        &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    );

    let decoder = png::Decoder::new(Cursor::new(&encoded));
    let mut reader = decoder.read_info().unwrap();
    let info = reader.info();
    assert_eq!(info.width, 2);
    assert_eq!(info.height, 1);
    assert_eq!(info.color_type, png::ColorType::Rgba);
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    let mut decoded = vec![0_u8; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut decoded).unwrap();
    assert_eq!(frame.buffer_size(), 8);
    assert_eq!(&decoded[..frame.buffer_size()], &pixels);
}

#[test]
fn png_output_preserves_every_pixel_of_larger_image() {
    let pixels: Vec<u8> = (0_u32..16 * 4).map(|index| (index * 7) as u8).collect();
    let encoded = encode_png(4, 4, &pixels).unwrap();
    let decoder = png::Decoder::new(Cursor::new(&encoded));
    let mut reader = decoder.read_info().unwrap();
    assert_eq!(reader.info().width, 4);
    assert_eq!(reader.info().height, 4);
    let mut decoded = vec![0_u8; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut decoded).unwrap();
    assert_eq!(&decoded[..frame.buffer_size()], pixels.as_slice());
}

#[test]
fn png_encoder_accepts_buffer_with_extra_trailing_bytes() {
    let pixels = [1_u8, 2, 3, 4, 99, 99, 99];
    let encoded = encode_png(1, 1, &pixels).unwrap();
    let decoder = png::Decoder::new(Cursor::new(&encoded));
    let mut reader = decoder.read_info().unwrap();
    let mut decoded = vec![0_u8; reader.output_buffer_size().unwrap()];
    let frame = reader.next_frame(&mut decoded).unwrap();
    assert_eq!(&decoded[..frame.buffer_size()], &[1, 2, 3, 4]);
}

#[test]
fn png_encoder_rejects_truncated_pixel_buffer() {
    let error = encode_png(2, 2, &[0_u8; 15]).unwrap_err();
    assert!(matches!(
        error,
        Error::Truncated {
            needed: 16,
            available: 15,
            ..
        }
    ));
}

#[test]
fn png_encoder_rejects_empty_extent() {
    assert!(matches!(
        encode_png(0, 2, &[0_u8; 8]),
        Err(Error::EmptyExtent(0, 2))
    ));
    assert!(matches!(
        encode_png(2, 0, &[0_u8; 8]),
        Err(Error::EmptyExtent(2, 0))
    ));
}

#[test]
fn exr_output_carries_magic_and_grows_with_image() {
    let pixels = [1.0_f32, 0.0, 0.5, 1.0, 0.25, 0.75, 0.0, 1.0];
    let encoded = encode_exr(2, 1, &pixels).unwrap();
    assert!(!encoded.is_empty());
    assert_eq!(&encoded[0..4], &[0x76, 0x2F, 0x31, 0x01]);
    assert_eq!(&encoded[4..8], &[2, 2, 0, 0]);

    let larger: Vec<f32> = (0_u32..4 * 4 * 4)
        .map(|index| (index * 37 % 251) as f32 / 255.0)
        .collect();
    let encoded_large = encode_exr(4, 4, &larger).unwrap();
    assert!(encoded_large.len() > encoded.len());
}

#[test]
fn exr_output_parses_back_through_reader() {
    use exr::prelude::{ReadChannels, ReadLayers};
    let pixels = [1.0_f32, 0.0, 0.5, 1.0, 0.25, 0.75, 0.0, 1.0];
    let encoded = encode_exr(2, 1, &pixels).unwrap();
    let image: exr::prelude::Image<
        exr::prelude::Layer<exr::prelude::AnyChannels<exr::prelude::FlatSamples>>,
    > = exr::prelude::read()
        .no_deep_data()
        .largest_resolution_level()
        .all_channels()
        .first_valid_layer()
        .all_attributes()
        .from_buffered(Cursor::new(encoded.as_slice()))
        .unwrap();
    assert_eq!(image.layer_data.size.0, 2);
    assert_eq!(image.layer_data.size.1, 1);
}

#[test]
fn exr_encoder_rejects_truncated_pixel_buffer() {
    let error = encode_exr(2, 2, &[0.0_f32; 15]).unwrap_err();
    assert!(matches!(
        error,
        Error::Truncated {
            needed: 64,
            available: 60,
            ..
        }
    ));
}

#[test]
fn exr_encoder_rejects_empty_extent() {
    assert!(matches!(
        encode_exr(0, 1, &[0.0_f32; 4]),
        Err(Error::EmptyExtent(0, 1))
    ));
}
