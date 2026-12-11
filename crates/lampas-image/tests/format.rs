use lampas_image::{
    BlockCodec, Channel, GridCodec, ImageAspect, NumericClass, NumericKind, PixelFormat, Role,
    SurfaceCodec, VolumeCodec,
};

#[test]
fn vulkan_code_round_trip_covers_representative_formats() {
    let cases = [
        (1_u32, PixelFormat::R4G4UnormPack8, "R4G4_UNORM_PACK8"),
        (9, PixelFormat::R8Unorm, "R8_UNORM"),
        (37, PixelFormat::R8G8B8A8Unorm, "R8G8B8A8_UNORM"),
        (43, PixelFormat::R8G8B8A8Srgb, "R8G8B8A8_SRGB"),
        (44, PixelFormat::B8G8R8A8Unorm, "B8G8R8A8_UNORM"),
        (70, PixelFormat::R16Unorm, "R16_UNORM"),
        (76, PixelFormat::R16Sfloat, "R16_SFLOAT"),
        (98, PixelFormat::R32Uint, "R32_UINT"),
        (100, PixelFormat::R32Sfloat, "R32_SFLOAT"),
        (109, PixelFormat::R32G32B32A32Sfloat, "R32G32B32A32_SFLOAT"),
        (
            122,
            PixelFormat::B10G11R11UfloatPack32,
            "B10G11R11_UFLOAT_PACK32",
        ),
        (124, PixelFormat::D16Unorm, "D16_UNORM"),
        (126, PixelFormat::D32Sfloat, "D32_SFLOAT"),
        (127, PixelFormat::S8Uint, "S8_UINT"),
        (128, PixelFormat::D16UnormS8Uint, "D16_UNORM_S8_UINT"),
        (129, PixelFormat::D24UnormS8Uint, "D24_UNORM_S8_UINT"),
        (130, PixelFormat::D32SfloatS8Uint, "D32_SFLOAT_S8_UINT"),
        (131, PixelFormat::BC1RgbUnormBlock, "BC1_RGB_UNORM_BLOCK"),
        (133, PixelFormat::BC1RgbaUnormBlock, "BC1_RGBA_UNORM_BLOCK"),
        (145, PixelFormat::BC7UnormBlock, "BC7_UNORM_BLOCK"),
        (157, PixelFormat::ASTC4X4UnormBlock, "ASTC_4x4_UNORM_BLOCK"),
        (171, PixelFormat::ASTC8X8UnormBlock, "ASTC_8x8_UNORM_BLOCK"),
        (
            1000054000,
            PixelFormat::PVRTC12BppUnormBlockImg,
            "PVRTC1_2BPP_UNORM_BLOCK_IMG",
        ),
        (
            1000156002,
            PixelFormat::G8B8R83Plane420Unorm,
            "G8_B8_R8_3PLANE_420_UNORM",
        ),
        (
            1000156009,
            PixelFormat::R10X6G10X6B10X6A10X6Unorm4Pack16,
            "R10X6G10X6B10X6A10X6_UNORM_4PACK16",
        ),
        (
            1000288000,
            PixelFormat::ASTC4X4X4UnormBlockExt,
            "ASTC_4x4x4_UNORM_BLOCK_EXT",
        ),
        (
            1000470000,
            PixelFormat::A1B5G5R5UnormPack16Khr,
            "A1B5G5R5_UNORM_PACK16_KHR",
        ),
        (1000470001, PixelFormat::A8UnormKhr, "A8_UNORM_KHR"),
    ];
    for (code, format, bare) in cases {
        assert_eq!(PixelFormat::from_vulkan_code(code), Some(format));
        assert_eq!(format.vulkan_code(), code);
        assert_eq!(format.bare_name(), bare);
        assert_eq!(format.name(), format!("VK_FORMAT_{bare}"));
        assert_eq!(format.to_string(), format!("VK_FORMAT_{bare}"));
        assert_eq!(format!("{format:?}"), bare);
        assert_eq!(
            PixelFormat::from_vulkan_code(format.vulkan_code()),
            Some(format)
        );
    }
}

#[test]
fn vulkan_code_rejects_unassigned_codes() {
    assert_eq!(PixelFormat::from_vulkan_code(0), None);
    assert_eq!(PixelFormat::from_vulkan_code(185), None);
    assert_eq!(PixelFormat::from_vulkan_code(999), None);
    assert_eq!(PixelFormat::from_vulkan_code(1000288030), None);
    assert_eq!(PixelFormat::from_vulkan_code(u32::MAX), None);
}

#[test]
fn srgb_flag_tracks_format_family() {
    assert!(PixelFormat::R8G8B8A8Srgb.is_srgb());
    assert!(PixelFormat::R8Srgb.is_srgb());
    assert!(PixelFormat::BC1RgbSrgbBlock.is_srgb());
    assert!(PixelFormat::BC7SrgbBlock.is_srgb());
    assert!(!PixelFormat::R8G8B8A8Unorm.is_srgb());
    assert!(!PixelFormat::BC1RgbUnormBlock.is_srgb());
    assert!(!PixelFormat::D16Unorm.is_srgb());
    assert!(!PixelFormat::G8B8R83Plane420Unorm.is_srgb());
}

#[test]
fn compressed_flag_tracks_block_kind() {
    assert!(PixelFormat::BC1RgbUnormBlock.is_compressed());
    assert!(PixelFormat::ASTC4X4UnormBlock.is_compressed());
    assert!(PixelFormat::PVRTC12BppUnormBlockImg.is_compressed());
    assert!(PixelFormat::G8B8G8R8422Unorm.is_compressed());
    assert!(!PixelFormat::R8G8B8A8Unorm.is_compressed());
    assert!(!PixelFormat::G8B8R83Plane420Unorm.is_compressed());
    assert!(!PixelFormat::D24UnormS8Uint.is_compressed());
}

#[test]
fn depth_flag_tracks_depth_aspect_presence() {
    assert!(PixelFormat::D16Unorm.is_depth());
    assert!(PixelFormat::D32Sfloat.is_depth());
    assert!(PixelFormat::D16UnormS8Uint.is_depth());
    assert!(!PixelFormat::S8Uint.is_depth());
    assert!(!PixelFormat::R8Unorm.is_depth());
}

#[test]
fn combined_depth_stencil_flag_requires_both_aspects() {
    assert!(PixelFormat::D16UnormS8Uint.combines_depth_stencil());
    assert!(PixelFormat::D24UnormS8Uint.combines_depth_stencil());
    assert!(PixelFormat::D32SfloatS8Uint.combines_depth_stencil());
    assert!(!PixelFormat::D16Unorm.combines_depth_stencil());
    assert!(!PixelFormat::S8Uint.combines_depth_stencil());
    assert!(!PixelFormat::R8Unorm.combines_depth_stencil());
}

#[test]
fn plane_count_covers_planar_formats_only() {
    assert_eq!(PixelFormat::G8B8R83Plane420Unorm.plane_count(), Some(3));
    assert_eq!(PixelFormat::G8B8R82Plane420Unorm.plane_count(), Some(2));
    assert_eq!(PixelFormat::G8B8R82Plane444Unorm.plane_count(), Some(2));
    assert_eq!(PixelFormat::R8Unorm.plane_count(), None);
    assert!(PixelFormat::G8B8R83Plane420Unorm.is_multiplanar());
    assert!(!PixelFormat::BC1RgbUnormBlock.is_multiplanar());
}

#[test]
fn aspect_bytes_reflects_each_aspect_element() {
    assert_eq!(
        PixelFormat::R8G8B8A8Unorm.aspect_bytes(ImageAspect::Color),
        Some(4)
    );
    assert_eq!(
        PixelFormat::R8G8B8A8Unorm.aspect_bytes(ImageAspect::Depth),
        None
    );
    assert_eq!(
        PixelFormat::D32Sfloat.aspect_bytes(ImageAspect::Depth),
        Some(4)
    );
    assert_eq!(
        PixelFormat::D32Sfloat.aspect_bytes(ImageAspect::Stencil),
        None
    );
    assert_eq!(
        PixelFormat::D32SfloatS8Uint.aspect_bytes(ImageAspect::Stencil),
        Some(1)
    );
    assert_eq!(
        PixelFormat::BC1RgbUnormBlock.aspect_bytes(ImageAspect::Color),
        Some(8)
    );
    assert_eq!(
        PixelFormat::G8B8R83Plane420Unorm.aspect_bytes(ImageAspect::Plane0),
        Some(1)
    );
    assert_eq!(
        PixelFormat::G8B8R83Plane420Unorm.aspect_bytes(ImageAspect::Plane2),
        Some(1)
    );
    assert_eq!(
        PixelFormat::G8B8R82Plane420Unorm.aspect_bytes(ImageAspect::Plane2),
        None
    );
}

#[test]
fn codec_mapping_covers_grid_volume_and_surface() {
    assert_eq!(
        PixelFormat::BC1RgbUnormBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Bc1Rgb))
    );
    assert_eq!(
        PixelFormat::BC1RgbaUnormBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Bc1))
    );
    assert_eq!(
        PixelFormat::BC2UnormBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Bc2))
    );
    assert_eq!(
        PixelFormat::BC3UnormBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Bc3))
    );
    assert_eq!(
        PixelFormat::BC4SnormBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Bc4Snorm))
    );
    assert_eq!(
        PixelFormat::BC5UnormBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Bc5))
    );
    assert_eq!(
        PixelFormat::BC6HUfloatBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Bc6hUfloat))
    );
    assert_eq!(
        PixelFormat::BC6HSfloatBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Bc6hSfloat))
    );
    assert_eq!(
        PixelFormat::BC7UnormBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Bc7))
    );
    assert_eq!(
        PixelFormat::ASTC4X4UnormBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Astc))
    );
    assert_eq!(
        PixelFormat::ASTC4X4SfloatBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::AstcSfloat))
    );
    assert_eq!(
        PixelFormat::ETC2R8G8B8UnormBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::Etc2Rgb))
    );
    assert_eq!(
        PixelFormat::EACR11UnormBlock.codec(),
        Some(BlockCodec::Grid(GridCodec::EacR11))
    );
    assert_eq!(
        PixelFormat::ASTC4X4X4UnormBlockExt.codec(),
        Some(BlockCodec::Volume(VolumeCodec::Astc))
    );
    assert_eq!(
        PixelFormat::ASTC4X4X4SfloatBlockExt.codec(),
        Some(BlockCodec::Volume(VolumeCodec::AstcSfloat))
    );
    assert_eq!(
        PixelFormat::PVRTC12BppUnormBlockImg.codec(),
        Some(BlockCodec::Surface(SurfaceCodec::Pvrtc12Bpp))
    );
    assert_eq!(
        PixelFormat::PVRTC14BppSrgbBlockImg.codec(),
        Some(BlockCodec::Surface(SurfaceCodec::Pvrtc14Bpp))
    );
    assert_eq!(PixelFormat::PVRTC22BppUnormBlockImg.codec(), None);
    assert_eq!(PixelFormat::R8Unorm.codec(), None);
}

#[test]
fn numeric_class_follows_first_channel_kind() {
    assert_eq!(
        PixelFormat::R8Unorm.numeric_class(),
        Some(NumericClass::Float)
    );
    assert_eq!(
        PixelFormat::R8Uint.numeric_class(),
        Some(NumericClass::Uint)
    );
    assert_eq!(
        PixelFormat::R8Sint.numeric_class(),
        Some(NumericClass::Sint)
    );
    assert_eq!(
        PixelFormat::R32G32B32A32Sfloat.numeric_class(),
        Some(NumericClass::Float)
    );
    assert_eq!(
        PixelFormat::BC1RgbUnormBlock.numeric_class(),
        Some(NumericClass::Float)
    );
    assert_eq!(PixelFormat::D16Unorm.numeric_class(), None);
    assert_eq!(PixelFormat::S8Uint.numeric_class(), None);
    assert_eq!(PixelFormat::G8B8R83Plane420Unorm.numeric_class(), None);
}

#[test]
fn numeric_kind_class_covers_every_kind() {
    assert_eq!(NumericKind::Unorm.class(), NumericClass::Float);
    assert_eq!(NumericKind::Snorm.class(), NumericClass::Float);
    assert_eq!(NumericKind::Uscaled.class(), NumericClass::Float);
    assert_eq!(NumericKind::Sscaled.class(), NumericClass::Float);
    assert_eq!(NumericKind::Uint.class(), NumericClass::Uint);
    assert_eq!(NumericKind::Sint.class(), NumericClass::Sint);
    assert_eq!(NumericKind::Float.class(), NumericClass::Float);
    assert_eq!(NumericKind::Ufloat.class(), NumericClass::Float);
}

#[test]
fn role_slots_and_flags_cover_every_role() {
    assert_eq!(Role::Red.write_slots(), &[0]);
    assert_eq!(Role::Green.write_slots(), &[1]);
    assert_eq!(Role::Blue.write_slots(), &[2]);
    assert_eq!(Role::Alpha.write_slots(), &[3]);
    assert!(Role::X.write_slots().is_empty());
    assert_eq!(Role::Depth.write_slots(), &[0, 1, 2]);
    assert_eq!(Role::Stencil.write_slots(), &[0, 1, 2]);
    assert!(Role::Red.is_color());
    assert!(Role::Green.is_color());
    assert!(Role::Blue.is_color());
    assert!(!Role::Alpha.is_color());
    assert!(!Role::Depth.is_color());
    assert!(Role::X.is_padding());
    assert!(!Role::Red.is_padding());
    assert!(!Role::Depth.is_padding());
}

fn channel(kind: NumericKind, bits: u8, offset: u16) -> Channel {
    Channel {
        role: Role::Red,
        kind,
        bits,
        offset,
    }
}

#[test]
fn channel_value_decodes_unorm_field() {
    let field = channel(NumericKind::Unorm, 8, 0);
    assert_eq!(field.value(&[255]), 1.0);
    assert_eq!(field.value(&[0]), 0.0);
    assert_eq!(field.value(&[128]), 128.0 / 255.0);
}

#[test]
fn channel_value_decodes_unorm_sub_byte_field() {
    let field = channel(NumericKind::Unorm, 4, 4);
    assert_eq!(field.value(&[0xAB]), 10.0 / 15.0);
    let low = channel(NumericKind::Unorm, 4, 0);
    assert_eq!(low.value(&[0xAB]), 11.0 / 15.0);
}

#[test]
fn channel_value_decodes_snorm_with_clamp() {
    let field = channel(NumericKind::Snorm, 8, 0);
    assert_eq!(field.value(&[0x7F]), 1.0);
    assert_eq!(field.value(&[0x80]), -1.0);
    assert_eq!(field.value(&[0]), 0.0);
}

#[test]
fn channel_value_decodes_integer_kinds_without_normalization() {
    assert_eq!(channel(NumericKind::Uint, 8, 0).value(&[200]), 200.0);
    assert_eq!(channel(NumericKind::Uscaled, 8, 0).value(&[200]), 200.0);
    assert_eq!(channel(NumericKind::Sint, 8, 0).value(&[0xFF]), -1.0);
    assert_eq!(channel(NumericKind::Sscaled, 8, 0).value(&[0x80]), -128.0);
}

#[test]
fn channel_value_decodes_float_fields() {
    let half = channel(NumericKind::Float, 16, 0);
    assert_eq!(half.value(&[0x00, 0x3C]), 1.0);
    assert_eq!(half.value(&[0x00, 0x00]), 0.0);
    assert_eq!(half.value(&[0x00, 0xC0]), -2.0);
    let word = channel(NumericKind::Float, 32, 0);
    assert_eq!(word.value(&1.5_f32.to_le_bytes()), 1.5);
    assert_eq!(word.value(&(-0.25_f32).to_le_bytes()), -0.25);
}

#[test]
fn channel_value_reads_second_component_by_offset() {
    let green = channel(NumericKind::Unorm, 8, 8);
    assert_eq!(green.value(&[10, 200]), 200.0 / 255.0);
}

#[test]
fn dxgi_code_round_trip_covers_typed_formats() {
    assert_eq!(
        PixelFormat::from_dxgi_code(28),
        Some(PixelFormat::R8G8B8A8Unorm)
    );
    assert_eq!(PixelFormat::R8G8B8A8Unorm.dxgi_code(), Some(28));
    assert_eq!(
        PixelFormat::from_dxgi_code(29),
        Some(PixelFormat::R8G8B8A8Srgb)
    );
    assert_eq!(PixelFormat::R8G8B8A8Srgb.dxgi_code(), Some(29));
    assert_eq!(PixelFormat::from_dxgi_code(61), Some(PixelFormat::R8Unorm));
    assert_eq!(PixelFormat::R8Unorm.dxgi_code(), Some(61));
    assert_eq!(
        PixelFormat::from_dxgi_code(71),
        Some(PixelFormat::BC1RgbaUnormBlock)
    );
    assert_eq!(PixelFormat::BC1RgbaUnormBlock.dxgi_code(), Some(71));
    assert_eq!(PixelFormat::BC1RgbUnormBlock.dxgi_code(), None);
    assert_eq!(
        PixelFormat::from_dxgi_code(87),
        Some(PixelFormat::B8G8R8A8Unorm)
    );
    assert_eq!(PixelFormat::B8G8R8A8Unorm.dxgi_code(), Some(87));
}

#[test]
fn dxgi_code_rejects_unknown_codes() {
    assert_eq!(PixelFormat::from_dxgi_code(0), None);
    assert_eq!(PixelFormat::from_dxgi_code(9999), None);
    assert_eq!(PixelFormat::from_dxgi_code(u32::MAX), None);
    assert_eq!(PixelFormat::R4G4UnormPack8.dxgi_code(), None);
}
