use lampas_image::{AspectLayout, ImageAspect, PixelFormat};

fn layout_of(format: PixelFormat, aspect: ImageAspect) -> AspectLayout {
    AspectLayout::of(format, aspect).unwrap()
}

#[test]
fn uncompressed_window_tracks_the_requested_texel() {
    let layout = layout_of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color);
    let window = layout
        .texel_window(ImageAspect::Color, [8, 8, 1], 3, 5)
        .unwrap();
    assert_eq!(window.aspect, ImageAspect::Color);
    assert_eq!(window.pixel, [3, 5]);
    assert_eq!(window.element, [3, 5]);
    assert_eq!(window.element_bytes, 4);
    assert_eq!(window.offset, [3, 5, 0]);
    assert_eq!(window.extent, [1, 1, 1]);
    assert_eq!(window.local, [0, 0]);
    assert_eq!(window.bytes(), 4);
    assert!(!window.is_plane());
    assert!(!window.is_block());
    assert_eq!(window.request_point(), [3, 5]);
}

#[test]
fn uncompressed_window_layer_offset_uses_pitch_and_element_size() {
    let layout = layout_of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color);
    let window = layout
        .texel_window(ImageAspect::Color, [8, 8, 1], 3, 5)
        .unwrap();
    assert_eq!(window.layer_offset(32), Some(5 * 32 + 3 * 4));
    assert_eq!(window.layer_offset(0), Some(12));
}

#[test]
fn uncompressed_window_rejects_texel_past_element_extent() {
    let layout = layout_of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color);
    assert!(
        layout
            .texel_window(ImageAspect::Color, [8, 8, 1], 8, 0)
            .is_none()
    );
    assert!(
        layout
            .texel_window(ImageAspect::Color, [8, 8, 1], 0, 8)
            .is_none()
    );
    assert!(
        layout
            .texel_window(ImageAspect::Color, [8, 8, 1], 7, 7)
            .is_some()
    );
}

#[test]
fn bc1_window_covers_the_whole_block() {
    let layout = layout_of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color);
    let window = layout
        .texel_window(ImageAspect::Color, [16, 16, 1], 5, 6)
        .unwrap();
    assert_eq!(window.pixel, [5, 6]);
    assert_eq!(window.element, [1, 1]);
    assert_eq!(window.element_bytes, 8);
    assert_eq!(window.offset, [4, 4, 0]);
    assert_eq!(window.extent, [4, 4, 1]);
    assert_eq!(window.local, [1, 2]);
    assert_eq!(window.bytes(), 8);
    assert!(window.is_block());
    assert!(!window.is_plane());
    assert_eq!(window.request_point(), [5, 6]);
}

#[test]
fn bc1_window_at_block_origin_is_not_block_local() {
    let layout = layout_of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color);
    let window = layout
        .texel_window(ImageAspect::Color, [16, 16, 1], 4, 4)
        .unwrap();
    assert_eq!(window.element, [1, 1]);
    assert_eq!(window.local, [0, 0]);
    assert_eq!(window.extent, [4, 4, 1]);
    assert!(window.is_block());
}

#[test]
fn bc1_window_clips_extent_at_image_edge() {
    let layout = layout_of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color);
    let window = layout
        .texel_window(ImageAspect::Color, [8, 6, 1], 7, 5)
        .unwrap();
    assert_eq!(window.element, [1, 1]);
    assert_eq!(window.offset, [4, 4, 0]);
    assert_eq!(window.extent, [4, 2, 1]);
    assert_eq!(window.local, [3, 1]);
}

#[test]
fn bc1_window_past_image_edge_is_none() {
    let layout = layout_of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color);
    assert!(
        layout
            .texel_window(ImageAspect::Color, [8, 8, 1], 8, 0)
            .is_none()
    );
    assert!(
        layout
            .texel_window(ImageAspect::Color, [8, 8, 1], 0, 8)
            .is_none()
    );
}

#[test]
fn bc1_window_layer_offset_addresses_the_block() {
    let layout = layout_of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color);
    let window = layout
        .texel_window(ImageAspect::Color, [16, 16, 1], 5, 6)
        .unwrap();
    assert_eq!(window.layer_offset(32), Some(40));
}

#[test]
fn plane_window_uses_element_coordinates_as_request_point() {
    let layout = layout_of(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Plane1);
    let window = layout
        .texel_window(ImageAspect::Plane1, [8, 8, 1], 5, 6)
        .unwrap();
    assert_eq!(window.pixel, [5, 6]);
    assert_eq!(window.element, [2, 3]);
    assert_eq!(window.offset, [2, 3, 0]);
    assert_eq!(window.extent, [1, 1, 1]);
    assert_eq!(window.local, [0, 0]);
    assert!(window.is_plane());
    assert!(!window.is_block());
    assert_eq!(window.request_point(), [2, 3]);
    assert_eq!(window.element_bytes, 2);
    assert_eq!(window.bytes(), 2);
}

#[test]
fn luma_plane_window_is_not_subsampled() {
    let layout = layout_of(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Plane0);
    let window = layout
        .texel_window(ImageAspect::Plane0, [8, 8, 1], 5, 6)
        .unwrap();
    assert_eq!(window.element, [5, 6]);
    assert_eq!(window.request_point(), [5, 6]);
    assert!(window.is_plane());
}

#[test]
fn plane_window_rejects_texel_past_element_extent() {
    let layout = layout_of(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Plane1);
    assert!(
        layout
            .texel_window(ImageAspect::Plane1, [8, 8, 1], 8, 0)
            .is_none()
    );
    assert!(
        layout
            .texel_window(ImageAspect::Plane1, [8, 8, 1], 0, 8)
            .is_none()
    );
}

#[test]
fn window_covers_checks_request_point_against_rect() {
    let layout = layout_of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color);
    let window = layout
        .texel_window(ImageAspect::Color, [8, 8, 1], 3, 5)
        .unwrap();
    assert!(window.covers([0, 0, 0], [8, 8, 1]));
    assert!(window.covers([3, 5, 0], [1, 1, 1]));
    assert!(!window.covers([4, 0, 0], [8, 8, 1]));
    assert!(!window.covers([0, 6, 0], [8, 8, 1]));
    assert!(!window.covers([-2, 3, 0], [4, 8, 1]));
    assert!(window.covers([-2, 3, 0], [6, 8, 1]));
}

#[test]
fn window_covers_rejects_empty_extent() {
    let layout = layout_of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color);
    let window = layout
        .texel_window(ImageAspect::Color, [8, 8, 1], 3, 5)
        .unwrap();
    assert!(!window.covers([0, 0, 0], [0, 8, 1]));
    assert!(!window.covers([0, 0, 0], [8, 0, 1]));
}

#[test]
fn plane_window_covers_uses_element_point() {
    let layout = layout_of(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Plane1);
    let window = layout
        .texel_window(ImageAspect::Plane1, [8, 8, 1], 5, 6)
        .unwrap();
    assert!(window.covers([0, 0, 0], [4, 4, 1]));
    assert!(!window.covers([0, 0, 0], [2, 4, 1]));
    assert!(!window.covers([3, 0, 0], [4, 4, 1]));
}

#[test]
fn depth_window_tracks_depth_texel() {
    let layout = layout_of(PixelFormat::D32Sfloat, ImageAspect::Depth);
    let window = layout
        .texel_window(ImageAspect::Depth, [4, 4, 1], 2, 1)
        .unwrap();
    assert_eq!(window.element_bytes, 4);
    assert_eq!(window.layer_offset(16), Some(24));
    assert!(!window.is_plane());
    assert!(!window.is_block());
}
