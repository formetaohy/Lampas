use ash::vk;
use lampas_image::{ImageAspect, PixelFormat};
use lampas_multisample::{
    DEPTH_KIND16, DEPTH_KIND24, DEPTH_KIND32F, NO_STENCIL_BIT, SamplePacking, WORKGROUP_SIZE,
    color_view_format, depth_kind, dispatch_groups, sample_view_format,
};

#[test]
fn depth_kind_constants_are_zero_one_two() {
    assert_eq!(DEPTH_KIND16, 0);
    assert_eq!(DEPTH_KIND24, 1);
    assert_eq!(DEPTH_KIND32F, 2);
}

#[test]
fn depth_kind_maps_each_depth_packing() {
    assert_eq!(depth_kind(SamplePacking::Depth16), DEPTH_KIND16);
    assert_eq!(depth_kind(SamplePacking::Depth24), DEPTH_KIND24);
    assert_eq!(depth_kind(SamplePacking::Depth32Float), DEPTH_KIND32F);
}

#[test]
#[should_panic(expected = "lampas stencil packing has no depth shader kind")]
fn depth_kind_panics_on_stencil_packing() {
    depth_kind(SamplePacking::Stencil8);
}

#[test]
#[should_panic(expected = "lampas color packing has no depth shader kind")]
fn depth_kind_panics_on_color_packing() {
    depth_kind(SamplePacking::Color { texel_bytes: 4 });
}

#[test]
fn no_stencil_bit_is_u32_max() {
    assert_eq!(NO_STENCIL_BIT, u32::MAX);
}

#[test]
fn workgroup_size_is_256() {
    assert_eq!(WORKGROUP_SIZE, 256);
}

#[test]
fn color_view_format_maps_supported_texel_sizes() {
    assert_eq!(
        color_view_format(1),
        Some(vk::Format::R8_UINT.as_raw() as u32)
    );
    assert_eq!(
        color_view_format(2),
        Some(vk::Format::R16_UINT.as_raw() as u32)
    );
    assert_eq!(
        color_view_format(4),
        Some(vk::Format::R32_UINT.as_raw() as u32)
    );
    assert_eq!(
        color_view_format(8),
        Some(vk::Format::R32G32_UINT.as_raw() as u32)
    );
    assert_eq!(
        color_view_format(16),
        Some(vk::Format::R32G32B32A32_UINT.as_raw() as u32)
    );
}

#[test]
fn color_view_format_rejects_other_texel_sizes() {
    for texel_bytes in [0_u32, 3, 5, 6, 7, 9, 12, 24, 32, u32::MAX] {
        assert_eq!(color_view_format(texel_bytes), None, "{texel_bytes}");
    }
}

#[test]
fn sample_view_format_maps_color_through_texel_bytes() {
    assert_eq!(
        sample_view_format(PixelFormat::R8Unorm, ImageAspect::Color, 999),
        Some(vk::Format::R8_UINT.as_raw() as u32)
    );
    assert_eq!(
        sample_view_format(PixelFormat::R16G16Unorm, ImageAspect::Color, 999),
        Some(vk::Format::R32_UINT.as_raw() as u32)
    );
    assert_eq!(
        sample_view_format(PixelFormat::R32G32B32A32Sfloat, ImageAspect::Color, 999),
        Some(vk::Format::R32G32B32A32_UINT.as_raw() as u32)
    );
}

#[test]
fn sample_view_format_rejects_color_without_view_format() {
    assert_eq!(
        sample_view_format(PixelFormat::R8G8B8Unorm, ImageAspect::Color, 999),
        None
    );
    assert_eq!(
        sample_view_format(PixelFormat::R32G32B32Uint, ImageAspect::Color, 999),
        None
    );
    assert_eq!(
        sample_view_format(PixelFormat::R64G64B64A64Uint, ImageAspect::Color, 999),
        None
    );
}

#[test]
fn sample_view_format_keeps_native_for_depth_and_stencil() {
    assert_eq!(
        sample_view_format(PixelFormat::D16Unorm, ImageAspect::Depth, 124),
        Some(124)
    );
    assert_eq!(
        sample_view_format(PixelFormat::D24UnormS8Uint, ImageAspect::Depth, 129),
        Some(129)
    );
    assert_eq!(
        sample_view_format(PixelFormat::D32Sfloat, ImageAspect::Depth, 126),
        Some(126)
    );
    assert_eq!(
        sample_view_format(PixelFormat::S8Uint, ImageAspect::Stencil, 127),
        Some(127)
    );
    assert_eq!(
        sample_view_format(PixelFormat::D32SfloatS8Uint, ImageAspect::Stencil, 130),
        Some(130)
    );
}

#[test]
fn sample_view_format_is_none_without_packing() {
    assert_eq!(
        sample_view_format(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color, 131),
        None
    );
    assert_eq!(
        sample_view_format(PixelFormat::R8Unorm, ImageAspect::Depth, 9),
        None
    );
    assert_eq!(
        sample_view_format(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Plane0, 0),
        None
    );
}

#[test]
fn dispatch_groups_covers_ceil_with_minimum_one() {
    assert_eq!(dispatch_groups(0), 1);
    assert_eq!(dispatch_groups(1), 1);
    assert_eq!(dispatch_groups(255), 1);
    assert_eq!(dispatch_groups(256), 1);
    assert_eq!(dispatch_groups(257), 2);
    assert_eq!(dispatch_groups(511), 2);
    assert_eq!(dispatch_groups(512), 2);
    assert_eq!(dispatch_groups(513), 3);
    assert_eq!(dispatch_groups(65_536), 256);
    assert_eq!(dispatch_groups(u32::MAX), 16_777_216);
}

#[test]
fn dispatch_groups_is_the_minimal_cover() {
    for invocations in [0_u32, 1, 17, 255, 256, 257, 1000, 65_535, 1_000_000] {
        let groups = dispatch_groups(invocations);
        assert!(u64::from(groups) * u64::from(WORKGROUP_SIZE) >= u64::from(invocations));
        if invocations > WORKGROUP_SIZE {
            assert!(u64::from(groups - 1) * u64::from(WORKGROUP_SIZE) < u64::from(invocations));
        }
    }
}
