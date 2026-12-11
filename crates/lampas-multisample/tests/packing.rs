use lampas_image::{ImageAspect, PixelFormat};
use lampas_multisample::SamplePacking;

#[test]
fn packing_of_color_formats_uses_texel_bytes() {
    let cases = [
        (PixelFormat::R8Unorm, 1),
        (PixelFormat::R8G8Unorm, 2),
        (PixelFormat::R16Unorm, 2),
        (PixelFormat::R8G8B8Unorm, 3),
        (PixelFormat::R8G8B8A8Unorm, 4),
        (PixelFormat::R32Uint, 4),
        (PixelFormat::E5B9G9R9UfloatPack32, 4),
        (PixelFormat::R16G16B16Unorm, 6),
        (PixelFormat::R16G16B16A16Unorm, 8),
        (PixelFormat::R32G32Uint, 8),
        (PixelFormat::R32G32B32Uint, 12),
        (PixelFormat::R32G32B32A32Uint, 16),
        (PixelFormat::R64G64B64Uint, 24),
        (PixelFormat::R64G64B64A64Uint, 32),
    ];
    for (format, texel_bytes) in cases {
        assert_eq!(
            SamplePacking::of(format, ImageAspect::Color),
            Some(SamplePacking::Color { texel_bytes }),
            "{format}"
        );
    }
}

#[test]
fn packing_of_depth_formats_uses_first_depth_channel() {
    assert_eq!(
        SamplePacking::of(PixelFormat::D16Unorm, ImageAspect::Depth),
        Some(SamplePacking::Depth16)
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::D16UnormS8Uint, ImageAspect::Depth),
        Some(SamplePacking::Depth16)
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::X8D24UnormPack32, ImageAspect::Depth),
        Some(SamplePacking::Depth24)
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::D24UnormS8Uint, ImageAspect::Depth),
        Some(SamplePacking::Depth24)
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::D32Sfloat, ImageAspect::Depth),
        Some(SamplePacking::Depth32Float)
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::D32SfloatS8Uint, ImageAspect::Depth),
        Some(SamplePacking::Depth32Float)
    );
}

#[test]
fn packing_of_stencil_formats_is_stencil8() {
    for format in [
        PixelFormat::S8Uint,
        PixelFormat::D16UnormS8Uint,
        PixelFormat::D24UnormS8Uint,
        PixelFormat::D32SfloatS8Uint,
    ] {
        assert_eq!(
            SamplePacking::of(format, ImageAspect::Stencil),
            Some(SamplePacking::Stencil8),
            "{format}"
        );
    }
}

#[test]
fn packing_of_rejects_compressed_and_multiplanar_formats() {
    assert_eq!(
        SamplePacking::of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color),
        None
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::BC7UnormBlock, ImageAspect::Color),
        None
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::ASTC4X4UnormBlock, ImageAspect::Color),
        None
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Color),
        None
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::G8B8R83Plane420Unorm, ImageAspect::Plane1),
        None
    );
}

#[test]
fn packing_of_rejects_absent_aspect() {
    assert_eq!(
        SamplePacking::of(PixelFormat::R8Unorm, ImageAspect::Depth),
        None
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::R8Unorm, ImageAspect::Stencil),
        None
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::D16Unorm, ImageAspect::Stencil),
        None
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::D16Unorm, ImageAspect::Color),
        None
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::S8Uint, ImageAspect::Depth),
        None
    );
    assert_eq!(
        SamplePacking::of(PixelFormat::S8Uint, ImageAspect::Color),
        None
    );
}

#[test]
fn packing_of_rejects_plane_aspect_on_plain_format() {
    for aspect in [
        ImageAspect::Plane0,
        ImageAspect::Plane1,
        ImageAspect::Plane2,
    ] {
        assert_eq!(SamplePacking::of(PixelFormat::R8Unorm, aspect), None);
        assert_eq!(
            SamplePacking::of(PixelFormat::R32G32B32A32Uint, aspect),
            None
        );
        assert_eq!(SamplePacking::of(PixelFormat::D32Sfloat, aspect), None);
    }
}

#[test]
fn packing_texel_bytes_matches_variant() {
    assert_eq!(SamplePacking::Color { texel_bytes: 7 }.texel_bytes(), 7);
    assert_eq!(SamplePacking::Depth16.texel_bytes(), 2);
    assert_eq!(SamplePacking::Depth24.texel_bytes(), 4);
    assert_eq!(SamplePacking::Depth32Float.texel_bytes(), 4);
    assert_eq!(SamplePacking::Stencil8.texel_bytes(), 1);
}

#[test]
fn packing_texels_per_invocation_packs_small_texels() {
    assert_eq!(
        SamplePacking::Color { texel_bytes: 1 }.texels_per_invocation(),
        4
    );
    assert_eq!(
        SamplePacking::Color { texel_bytes: 2 }.texels_per_invocation(),
        2
    );
    assert_eq!(
        SamplePacking::Color { texel_bytes: 3 }.texels_per_invocation(),
        1
    );
    assert_eq!(
        SamplePacking::Color { texel_bytes: 4 }.texels_per_invocation(),
        1
    );
    assert_eq!(
        SamplePacking::Color { texel_bytes: 6 }.texels_per_invocation(),
        1
    );
    assert_eq!(
        SamplePacking::Color { texel_bytes: 16 }.texels_per_invocation(),
        1
    );
    assert_eq!(SamplePacking::Depth16.texels_per_invocation(), 2);
    assert_eq!(SamplePacking::Depth24.texels_per_invocation(), 1);
    assert_eq!(SamplePacking::Depth32Float.texels_per_invocation(), 1);
    assert_eq!(SamplePacking::Stencil8.texels_per_invocation(), 4);
}

#[test]
fn packing_plane_bytes_multiplies_extent_and_texel_bytes() {
    assert_eq!(
        SamplePacking::Color { texel_bytes: 4 }.plane_bytes(3, 5),
        60
    );
    assert_eq!(SamplePacking::Depth16.plane_bytes(7, 3), 42);
    assert_eq!(SamplePacking::Depth24.plane_bytes(0, 9), 0);
    assert_eq!(SamplePacking::Stencil8.plane_bytes(9, 9), 81);
}

#[test]
fn packing_plane_bytes_saturates_on_overflow() {
    assert_eq!(
        SamplePacking::Color { texel_bytes: 16 }.plane_bytes(u32::MAX, u32::MAX),
        u64::MAX
    );
    assert_eq!(
        SamplePacking::Depth24.plane_bytes(u32::MAX, 2),
        8 * u32::MAX as u64
    );
}

#[test]
fn packing_invocations_rounds_up_per_invocation() {
    let byte = SamplePacking::Color { texel_bytes: 1 };
    assert_eq!(byte.invocations(4, 4), 4);
    assert_eq!(byte.invocations(5, 1), 2);
    assert_eq!(byte.invocations(0, 7), 0);
    assert_eq!(SamplePacking::Depth16.invocations(5, 3), 8);
    assert_eq!(SamplePacking::Depth24.invocations(5, 3), 15);
    assert_eq!(SamplePacking::Stencil8.invocations(10, 1), 3);
    assert_eq!(SamplePacking::Stencil8.invocations(8, 1), 2);
}

#[test]
fn packing_padded_plane_bytes_rounds_up_to_four() {
    assert_eq!(
        SamplePacking::Color { texel_bytes: 4 }.padded_plane_bytes(3, 3),
        36
    );
    assert_eq!(
        SamplePacking::Color { texel_bytes: 1 }.padded_plane_bytes(3, 3),
        12
    );
    assert_eq!(SamplePacking::Depth16.padded_plane_bytes(2, 2), 8);
    assert_eq!(SamplePacking::Stencil8.padded_plane_bytes(3, 1), 4);
    assert_eq!(SamplePacking::Depth32Float.padded_plane_bytes(0, 0), 0);
}
