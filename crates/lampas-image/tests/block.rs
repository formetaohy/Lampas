use lampas_image::{ImageView, PixelFormat, decode_pvrtc1};

fn bc1_block(color0: u16, color1: u16, indices: u32) -> Vec<u8> {
    let mut block = Vec::with_capacity(8);
    block.extend_from_slice(&color0.to_le_bytes());
    block.extend_from_slice(&color1.to_le_bytes());
    block.extend_from_slice(&indices.to_le_bytes());
    block
}

const RED565: u16 = 0xF800;
const GREEN565: u16 = 0x07E0;

fn view<'a>(
    format: PixelFormat,
    data: &'a [u8],
    extent: [u32; 3],
    row_pitch: u32,
) -> ImageView<'a> {
    ImageView::new(
        format,
        lampas_image::ImageAspect::Color,
        extent,
        row_pitch,
        data,
    )
    .unwrap()
}

#[test]
fn bc1_rgba_first_color_fills_block_when_all_indices_are_zero() {
    let data = bc1_block(RED565, GREEN565, 0);
    let image = view(PixelFormat::BC1RgbaUnormBlock, &data, [4, 4, 1], 8)
        .to_rgba8()
        .unwrap();
    assert_eq!(image.width, 4);
    assert_eq!(image.height, 4);
    assert_eq!(image.pixels.len(), 64);
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel, &[255, 0, 0, 255]);
    }
}

#[test]
fn bc1_rgba_second_color_fills_block_when_all_indices_are_one() {
    let data = bc1_block(RED565, GREEN565, 0x5555_5555);
    let image = view(PixelFormat::BC1RgbaUnormBlock, &data, [4, 4, 1], 8)
        .to_rgba8()
        .unwrap();
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel, &[0, 255, 0, 255]);
    }
}

#[test]
fn bc1_rgba_third_index_is_transparent_in_three_color_mode() {
    let data = bc1_block(0x0000, 0xFFFF, 0xFFFF_FFFF);
    let image = view(PixelFormat::BC1RgbaUnormBlock, &data, [4, 4, 1], 8)
        .to_rgba8()
        .unwrap();
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel, &[0, 0, 0, 0]);
    }
}

#[test]
fn bc1_rgb_forces_opaque_alpha_in_three_color_mode() {
    let data = bc1_block(0x0000, 0xFFFF, 0xFFFF_FFFF);
    let image = view(PixelFormat::BC1RgbUnormBlock, &data, [4, 4, 1], 8)
        .to_rgba8()
        .unwrap();
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel, &[0, 0, 0, 255]);
    }
}

#[test]
fn bc1_equal_endpoints_make_every_index_the_same_color() {
    let data = bc1_block(RED565, RED565, 0xAAAA_AAAA);
    let image = view(PixelFormat::BC1RgbaUnormBlock, &data, [4, 4, 1], 8)
        .to_rgba8()
        .unwrap();
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel, &[255, 0, 0, 255]);
    }
}

#[test]
fn bc1_float_decode_normalizes_endpoints() {
    let data = bc1_block(RED565, GREEN565, 0);
    let image = view(PixelFormat::BC1RgbaUnormBlock, &data, [4, 4, 1], 8)
        .to_rgba32f()
        .unwrap();
    assert_eq!(image.pixels.len(), 64);
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel, &[1.0, 0.0, 0.0, 1.0]);
    }
}

#[test]
fn bc1_two_blocks_decode_side_by_side() {
    let mut data = bc1_block(RED565, GREEN565, 0);
    data.extend_from_slice(&bc1_block(RED565, GREEN565, 0x5555_5555));
    let view = view(PixelFormat::BC1RgbaUnormBlock, &data, [8, 4, 1], 16);
    assert_eq!(view.texel_rgba8([0, 0]).unwrap(), [255, 0, 0, 255]);
    assert_eq!(view.texel_rgba8([3, 3]).unwrap(), [255, 0, 0, 255]);
    assert_eq!(view.texel_rgba8([4, 0]).unwrap(), [0, 255, 0, 255]);
    assert_eq!(view.texel_rgba8([7, 3]).unwrap(), [0, 255, 0, 255]);
}

#[test]
fn bc1_odd_extent_clips_the_edge_block() {
    let mut data = bc1_block(RED565, GREEN565, 0);
    data.extend_from_slice(&bc1_block(RED565, GREEN565, 0x5555_5555));
    let view = view(PixelFormat::BC1RgbaUnormBlock, &data, [5, 3, 1], 16);
    let image = view.to_rgba8().unwrap();
    assert_eq!(image.width, 5);
    assert_eq!(image.height, 3);
    assert_eq!(image.pixels.len(), 60);
    assert_eq!(view.texel_rgba8([4, 2]).unwrap(), [0, 255, 0, 255]);
    assert_eq!(view.texel_rgba8([0, 2]).unwrap(), [255, 0, 0, 255]);
}

#[test]
fn bc4_zero_block_decodes_to_zero_channel() {
    let mut data = vec![0_u8; 8];
    let image = view(PixelFormat::BC4UnormBlock, &data, [4, 4, 1], 8)
        .to_rgba32f()
        .unwrap();
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel, &[0.0, 0.0, 0.0, 1.0]);
    }
    data[0] = 255;
    let image = view(PixelFormat::BC4UnormBlock, &data, [4, 4, 1], 8)
        .to_rgba32f()
        .unwrap();
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel, &[1.0, 1.0, 1.0, 1.0]);
    }
}

#[test]
fn bc5_block_decodes_red_and_green_channels() {
    let mut data = vec![0_u8; 16];
    data[0] = 255;
    let image = view(PixelFormat::BC5UnormBlock, &data, [4, 4, 1], 16)
        .to_rgba32f()
        .unwrap();
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel, &[1.0, 0.0, 0.0, 1.0]);
    }
}

#[test]
fn astc_zero_block_decodes_to_finite_pixels() {
    let data = vec![0_u8; 16];
    let image = view(PixelFormat::ASTC4X4UnormBlock, &data, [4, 4, 1], 16)
        .to_rgba32f()
        .unwrap();
    assert_eq!(image.pixels.len(), 64);
    assert!(image.pixels.iter().all(|value| value.is_finite()));
}

#[test]
fn etc2_zero_block_decodes_to_full_image() {
    let data = vec![0_u8; 8];
    let image = view(PixelFormat::ETC2R8G8B8UnormBlock, &data, [4, 4, 1], 8)
        .to_rgba32f()
        .unwrap();
    assert_eq!(image.width, 4);
    assert_eq!(image.height, 4);
    assert_eq!(image.pixels.len(), 64);
    assert!(image.pixels.iter().all(|value| value.is_finite()));
}

#[test]
fn compressed_view_rejects_truncated_block_data() {
    let data = vec![0_u8; 4];
    assert!(
        ImageView::new(
            PixelFormat::BC1RgbaUnormBlock,
            lampas_image::ImageAspect::Color,
            [4, 4, 1],
            8,
            &data,
        )
        .is_err()
    );
}

#[test]
fn pvrtc_zero_surface_decodes_to_full_image() {
    let data = vec![0_u8; 32];
    let pixels = decode_pvrtc1(&data, 4, 4, false, false).unwrap();
    assert_eq!(pixels.len(), 64);
    assert!(pixels.iter().all(|value| value.is_finite()));
}

#[test]
fn pvrtc_rejects_non_power_of_two_dimensions() {
    let data = vec![0_u8; 256];
    assert!(decode_pvrtc1(&data, 6, 4, false, false).is_err());
    assert!(decode_pvrtc1(&data, 4, 3, false, false).is_err());
    assert!(decode_pvrtc1(&data, 0, 4, false, false).is_err());
}

#[test]
fn pvrtc_rejects_truncated_surface() {
    let data = vec![0_u8; 8];
    assert!(decode_pvrtc1(&data, 4, 4, false, false).is_err());
}
