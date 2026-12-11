use lampas_image::{Error, ImageAspect, ImageView, PixelFormat};

fn rgba8_view() -> ImageView<'static> {
    let data: &'static [u8] = Box::leak(
        vec![
            255_u8, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 64, 10, 20, 30, 40,
        ]
        .into_boxed_slice(),
    );
    ImageView::new(
        PixelFormat::R8G8B8A8Unorm,
        ImageAspect::Color,
        [2, 2, 1],
        8,
        data,
    )
    .unwrap()
}

#[test]
fn view_reports_format_aspect_extent_and_pitch() {
    let view = rgba8_view();
    assert_eq!(view.format(), PixelFormat::R8G8B8A8Unorm);
    assert_eq!(view.aspect(), ImageAspect::Color);
    assert_eq!(view.extent(), [2, 2, 1]);
    assert_eq!(view.row_pitch(), 8);
    assert_eq!(view.row_bytes(), 8);
    assert_eq!(view.planes(), 1);
    assert_eq!(view.plane_bytes(), 16);
    assert_eq!(
        view.data(),
        &[
            255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 64, 10, 20, 30, 40
        ]
    );
}

#[test]
fn view_decodes_rgba8_pixels_exactly() {
    let image = rgba8_view().to_rgba8().unwrap();
    assert_eq!(image.width, 2);
    assert_eq!(image.height, 2);
    assert_eq!(
        image.pixels,
        vec![
            255, 0, 0, 255, 0, 255, 0, 128, 0, 0, 255, 64, 10, 20, 30, 40
        ]
    );
}

#[test]
fn view_decodes_rgba32f_pixels_normalized() {
    let image = rgba8_view().to_rgba32f().unwrap();
    assert_eq!(image.width, 2);
    assert_eq!(image.height, 2);
    assert_eq!(&image.pixels[0..4], &[1.0, 0.0, 0.0, 1.0]);
    assert_eq!(&image.pixels[4..8], &[0.0, 1.0, 0.0, 128.0 / 255.0]);
    assert_eq!(
        &image.pixels[12..16],
        &[10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 40.0 / 255.0]
    );
}

#[test]
fn texel_lookup_indexes_pixels_by_row() {
    let view = rgba8_view();
    assert_eq!(view.texel_rgba8([0, 0]).unwrap(), [255, 0, 0, 255]);
    assert_eq!(view.texel_rgba8([1, 0]).unwrap(), [0, 255, 0, 128]);
    assert_eq!(view.texel_rgba8([0, 1]).unwrap(), [0, 0, 255, 64]);
    assert_eq!(view.texel_rgba8([1, 1]).unwrap(), [10, 20, 30, 40]);
    assert_eq!(
        view.texel_rgba32f([1, 1]).unwrap(),
        [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 40.0 / 255.0]
    );
}

#[test]
fn texel_lookup_rejects_out_of_bounds_coordinates() {
    let view = rgba8_view();
    let error = view.texel_rgba8([2, 0]).unwrap_err();
    assert!(matches!(
        error,
        Error::OutsideWindow {
            x: 2,
            y: 0,
            width: 2,
            height: 2
        }
    ));
    assert!(view.texel_rgba32f([0, 2]).is_err());
}

#[test]
fn tight_bytes_strips_row_padding() {
    let data = [1_u8, 2, 3, 4, 99, 99, 5, 6, 7, 8, 99, 99];
    let view = ImageView::new(
        PixelFormat::R8G8B8A8Unorm,
        ImageAspect::Color,
        [1, 2, 1],
        6,
        &data,
    )
    .unwrap();
    assert_eq!(view.tight_bytes(), vec![1, 2, 3, 4, 5, 6, 7, 8]);
    assert_eq!(view.texel_rgba8([0, 1]).unwrap(), [5, 6, 7, 8]);
}

#[test]
fn plane_slices_stacked_depth_planes() {
    let data: Vec<u8> = (0_u32..32).map(|value| value as u8).collect();
    let view = ImageView::new(
        PixelFormat::R8G8B8A8Unorm,
        ImageAspect::Color,
        [2, 2, 2],
        8,
        &data,
    )
    .unwrap();
    assert_eq!(view.planes(), 2);
    let second = view.plane(1).unwrap();
    assert_eq!(second.extent(), [2, 2, 1]);
    assert_eq!(second.data()[0], 16);
    assert_eq!(second.texel_rgba8([0, 0]).unwrap(), [16, 17, 18, 19]);
    let first = view.plane(0).unwrap();
    assert_eq!(first.data()[0], 0);
}

#[test]
fn plane_rejects_index_past_depth() {
    let view = rgba8_view();
    let error = view.plane(1).unwrap_err();
    assert!(matches!(error, Error::OutOfDepth { index: 1, depth: 1 }));
}

#[test]
fn view_rejects_missing_aspect() {
    let data = [0_u8; 4];
    let error = ImageView::new(
        PixelFormat::R8Unorm,
        ImageAspect::Depth,
        [1, 1, 1],
        1,
        &data,
    )
    .unwrap_err();
    assert!(matches!(
        error,
        Error::MissingAspect {
            format: "VK_FORMAT_R8_UNORM",
            aspect: "depth"
        }
    ));
}

#[test]
fn view_rejects_empty_extent_and_short_pitch_and_short_data() {
    let data = [0_u8; 64];
    assert!(matches!(
        ImageView::new(
            PixelFormat::R8G8B8A8Unorm,
            ImageAspect::Color,
            [2, 0, 1],
            8,
            &data
        ),
        Err(Error::EmptyExtent(2, 0))
    ));
    assert!(matches!(
        ImageView::new(
            PixelFormat::R8G8B8A8Unorm,
            ImageAspect::Color,
            [2, 2, 1],
            7,
            &data
        ),
        Err(Error::RowPitch { .. })
    ));
    assert!(matches!(
        ImageView::new(
            PixelFormat::R8G8B8A8Unorm,
            ImageAspect::Color,
            [2, 2, 1],
            8,
            &data[..15]
        ),
        Err(Error::Truncated { .. })
    ));
}

#[test]
fn bgra_format_decodes_channels_in_stored_order() {
    let data = [30_u8, 20, 10, 40];
    let view = ImageView::new(
        PixelFormat::B8G8R8A8Unorm,
        ImageAspect::Color,
        [1, 1, 1],
        4,
        &data,
    )
    .unwrap();
    assert_eq!(view.texel_rgba8([0, 0]).unwrap(), [10, 20, 30, 40]);
    assert_eq!(
        view.texel_rgba32f([0, 0]).unwrap(),
        [10.0 / 255.0, 20.0 / 255.0, 30.0 / 255.0, 40.0 / 255.0]
    );
}

#[test]
fn single_channel_format_writes_red_only_with_opaque_alpha() {
    let data = [200_u8];
    let view = ImageView::new(
        PixelFormat::R8Unorm,
        ImageAspect::Color,
        [1, 1, 1],
        1,
        &data,
    )
    .unwrap();
    assert_eq!(view.texel_rgba8([0, 0]).unwrap(), [200, 0, 0, 255]);
}

#[test]
fn rg_format_replicates_blue_from_alpha_slot_default() {
    let data = [0_u8, 128];
    let view = ImageView::new(
        PixelFormat::R8G8Unorm,
        ImageAspect::Color,
        [1, 1, 1],
        2,
        &data,
    )
    .unwrap();
    assert_eq!(view.texel_rgba8([0, 0]).unwrap(), [0, 128, 0, 255]);
}

#[test]
fn depth_format_decodes_into_all_color_slots() {
    let data = [0x00_u8, 0x80];
    let view = ImageView::new(
        PixelFormat::D16Unorm,
        ImageAspect::Depth,
        [1, 1, 1],
        2,
        &data,
    )
    .unwrap();
    let pixel = view.texel_rgba32f([0, 0]).unwrap();
    assert_eq!(pixel[0], pixel[1]);
    assert_eq!(pixel[1], pixel[2]);
    assert_eq!(pixel[3], 1.0);
    let expected = 0x8000_u16 as f32 / 65535.0;
    assert!((pixel[0] - expected).abs() < 0.001);
}

#[test]
fn rgba_image_converts_to_float_pixels() {
    let image = lampas_image::RgbaImage {
        width: 1,
        height: 1,
        pixels: vec![0, 51, 255, 128],
    };
    let floats = image.to_rgba32f();
    assert_eq!(floats.width, 1);
    assert_eq!(floats.height, 1);
    assert_eq!(floats.pixels, vec![0.0, 0.2, 1.0, 128.0 / 255.0]);
}

#[test]
fn srgb_endpoints_decode_without_rescaling() {
    let data = [0_u8, 255, 128, 255];
    let view = ImageView::new(
        PixelFormat::R8G8B8A8Srgb,
        ImageAspect::Color,
        [1, 1, 1],
        4,
        &data,
    )
    .unwrap();
    let pixel = view.texel_rgba32f([0, 0]).unwrap();
    assert_eq!(pixel[0], 0.0);
    assert_eq!(pixel[1], 1.0);
    assert_eq!(pixel[3], 1.0);
    assert!(pixel[2] > 0.2 && pixel[2] < 0.3);
}
