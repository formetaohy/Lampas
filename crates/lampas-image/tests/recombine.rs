use lampas_image::{Error, ImageAspect, ImageView, PixelFormat, Ycbcr, recombine};

fn luma_view<'a>(data: &'a [u8]) -> ImageView<'a> {
    ImageView::new(
        PixelFormat::G8B8R82Plane420Unorm,
        ImageAspect::Plane0,
        [2, 2, 1],
        2,
        data,
    )
    .unwrap()
}

fn chroma_view<'a>(data: &'a [u8]) -> ImageView<'a> {
    ImageView::new(
        PixelFormat::G8B8R82Plane420Unorm,
        ImageAspect::Plane1,
        [2, 2, 1],
        2,
        data,
    )
    .unwrap()
}

#[test]
fn ycbcr_default_conversion_is_709_narrow_range() {
    let conversion = Ycbcr::default();
    assert_eq!(conversion.model, lampas_image::recombine::MODEL_709);
    assert_eq!(conversion.range, lampas_image::recombine::RANGE_NARROW);
}

#[test]
fn recombine_rgb_identity_passes_channels_through() {
    let luma = [64_u8, 128, 192, 255];
    let chroma = [32_u8, 224];
    let blue = [0_u8, 0];
    let image = recombine(
        &luma_view(&luma),
        &chroma_view(&chroma),
        &chroma_view(&blue),
        Ycbcr {
            model: lampas_image::recombine::MODEL_YCBCR_IDENTITY,
            range: lampas_image::recombine::RANGE_FULL,
        },
    )
    .unwrap();
    assert_eq!(image.width, 2);
    assert_eq!(image.height, 2);
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel[3], 1.0);
    }
    assert_eq!(image.pixels[0], 224.0 / 255.0);
    assert_eq!(image.pixels[1], 64.0 / 255.0);
    assert_eq!(image.pixels[2], 32.0 / 255.0);
    assert_eq!(image.pixels[4], 224.0 / 255.0);
    assert_eq!(image.pixels[5], 128.0 / 255.0);
    assert_eq!(image.pixels[6], 32.0 / 255.0);
}

#[test]
fn recombine_rgb_identity_model_takes_same_path() {
    let luma = [200_u8, 100, 50, 0];
    let chroma = [10_u8, 240];
    let ignored = [0_u8, 0];
    let image = recombine(
        &luma_view(&luma),
        &chroma_view(&chroma),
        &chroma_view(&ignored),
        Ycbcr {
            model: lampas_image::recombine::MODEL_RGB_IDENTITY,
            range: lampas_image::recombine::RANGE_FULL,
        },
    )
    .unwrap();
    assert_eq!(image.pixels[1], 200.0 / 255.0);
    assert_eq!(image.pixels[2], 10.0 / 255.0);
    assert_eq!(image.pixels[3], 1.0);
}

#[test]
fn recombine_709_narrow_grey_point_decodes_to_black() {
    let luma = [16_u8; 4];
    let chroma = [128_u8, 128];
    let image = recombine(
        &luma_view(&luma),
        &chroma_view(&chroma),
        &chroma_view(&chroma),
        Ycbcr::default(),
    )
    .unwrap();
    for pixel in image.pixels.as_chunks::<4>().0 {
        assert_eq!(pixel, &[0.0, 0.0, 0.0, 1.0]);
    }
}

#[test]
fn recombine_601_full_range_white_luma_decodes_to_white() {
    let luma = [255_u8; 4];
    let chroma = [128_u8, 128];
    let image = recombine(
        &luma_view(&luma),
        &chroma_view(&chroma),
        &chroma_view(&chroma),
        Ycbcr {
            model: lampas_image::recombine::MODEL_601,
            range: lampas_image::recombine::RANGE_FULL,
        },
    )
    .unwrap();
    for pixel in image.pixels.as_chunks::<4>().0 {
        for channel in &pixel[0..3] {
            assert!((channel - 1.0).abs() < 0.01, "channel was {channel}");
        }
        assert_eq!(pixel[3], 1.0);
    }
}

#[test]
fn recombine_rejects_unknown_model() {
    let luma = [16_u8; 4];
    let chroma = [128_u8, 128];
    let error = recombine(
        &luma_view(&luma),
        &chroma_view(&chroma),
        &chroma_view(&chroma),
        Ycbcr {
            model: 999,
            range: lampas_image::recombine::RANGE_NARROW,
        },
    )
    .unwrap_err();
    assert!(matches!(error, Error::UnsupportedYcbcr { value: 999 }));
}

#[test]
fn recombine_rejects_unknown_range() {
    let luma = [16_u8; 4];
    let chroma = [128_u8, 128];
    let error = recombine(
        &luma_view(&luma),
        &chroma_view(&chroma),
        &chroma_view(&chroma),
        Ycbcr {
            model: lampas_image::recombine::MODEL_709,
            range: 7,
        },
    )
    .unwrap_err();
    assert!(matches!(error, Error::UnsupportedYcbcr { value: 7 }));
}

#[test]
fn recombine_rejects_non_planar_luma() {
    let data = [0_u8; 16];
    let luma = ImageView::new(
        PixelFormat::R8G8B8A8Unorm,
        ImageAspect::Color,
        [2, 2, 1],
        8,
        &data,
    )
    .unwrap();
    let chroma = [128_u8, 128];
    let error = recombine(
        &luma,
        &chroma_view(&chroma),
        &chroma_view(&chroma),
        Ycbcr::default(),
    )
    .unwrap_err();
    assert!(matches!(error, Error::MissingAspect { .. }));
}
