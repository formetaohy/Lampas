use lampas_image::{
    AspectLayout, BlockSize, Error, ImageAspect, PixelFormat, PlaneLayout, SubresourceGeometry,
    mip_extent, mip_extent_dimension,
};

#[test]
fn aspect_codes_cover_every_variant() {
    let expected = [
        (ImageAspect::Color, 0_u8, "color"),
        (ImageAspect::Depth, 1, "depth"),
        (ImageAspect::Stencil, 2, "stencil"),
        (ImageAspect::Plane0, 3, "plane 0"),
        (ImageAspect::Plane1, 4, "plane 1"),
        (ImageAspect::Plane2, 5, "plane 2"),
    ];
    assert_eq!(ImageAspect::ALL.len(), 6);
    for (index, (aspect, code, name)) in expected.iter().enumerate() {
        assert_eq!(*aspect, ImageAspect::ALL[index]);
        assert_eq!(aspect.code(), *code);
        assert_eq!(ImageAspect::from_code(*code), Some(*aspect));
        assert_eq!(aspect.name(), *name);
    }
}

#[test]
fn aspect_from_code_rejects_out_of_range_codes() {
    assert_eq!(ImageAspect::from_code(6), None);
    assert_eq!(ImageAspect::from_code(255), None);
}

#[test]
fn aspect_plane_index_covers_plane_variants_only() {
    assert_eq!(ImageAspect::Plane0.plane(), Some(0));
    assert_eq!(ImageAspect::Plane1.plane(), Some(1));
    assert_eq!(ImageAspect::Plane2.plane(), Some(2));
    assert_eq!(ImageAspect::Color.plane(), None);
    assert_eq!(ImageAspect::Depth.plane(), None);
    assert_eq!(ImageAspect::Stencil.plane(), None);
}

#[test]
fn mip_dimension_halves_with_floor_and_minimum_one() {
    assert_eq!(mip_extent_dimension(8, 0), 8);
    assert_eq!(mip_extent_dimension(8, 1), 4);
    assert_eq!(mip_extent_dimension(8, 2), 2);
    assert_eq!(mip_extent_dimension(8, 3), 1);
    assert_eq!(mip_extent_dimension(8, 4), 1);
    assert_eq!(mip_extent_dimension(5, 1), 2);
    assert_eq!(mip_extent_dimension(5, 2), 1);
    assert_eq!(mip_extent_dimension(1, 9), 1);
    assert_eq!(mip_extent_dimension(0, 0), 1);
    assert_eq!(mip_extent_dimension(1024, 32), 1);
    assert_eq!(mip_extent_dimension(1024, 100), 1);
}

#[test]
fn mip_extent_matches_repeated_halving() {
    let mut extent = [13_u32, 7, 3];
    for mip in 0..8_u32 {
        assert_eq!(mip_extent([13, 7, 3], mip), extent);
        extent = [
            (extent[0] / 2).max(1),
            (extent[1] / 2).max(1),
            (extent[2] / 2).max(1),
        ];
    }
}

#[test]
fn mip_extent_of_zero_level_is_the_input_extent() {
    assert_eq!(mip_extent([640, 480, 6], 0), [640, 480, 6]);
    assert_eq!(mip_extent([640, 480, 6], 1), [320, 240, 3]);
    assert_eq!(mip_extent([640, 480, 6], 2), [160, 120, 1]);
}

#[test]
fn color_layout_reports_element_size_and_unit_grid() {
    let layout = AspectLayout::of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color).unwrap();
    assert_eq!(layout.element_bytes, 4);
    assert_eq!(layout.subsample_width, 1);
    assert_eq!(layout.subsample_height, 1);
    assert_eq!(layout.element_depth, 1);
    assert_eq!(layout.grid_minimum, 0);
    assert_eq!(layout.plane(), None);
    assert_eq!(
        PixelFormat::R8G8B8A8Unorm.aspect_layout(ImageAspect::Color),
        Some(layout)
    );
}

#[test]
fn compressed_layout_reports_block_grid() {
    let layout = AspectLayout::of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color).unwrap();
    assert_eq!(layout.element_bytes, 8);
    assert_eq!(layout.subsample_width, 4);
    assert_eq!(layout.subsample_height, 4);
    assert_eq!(layout.element_depth, 1);
    assert_eq!(layout.grid_minimum, 0);
}

#[test]
fn surface_layout_enforces_two_block_grid_minimum() {
    let layout =
        AspectLayout::of(PixelFormat::PVRTC12BppUnormBlockImg, ImageAspect::Color).unwrap();
    assert_eq!(layout.element_bytes, 8);
    assert_eq!(layout.subsample_width, 8);
    assert_eq!(layout.subsample_height, 4);
    assert_eq!(layout.grid_minimum, 2);
    assert_eq!(layout.extent([4, 4, 1]), [2, 2, 1]);
    assert_eq!(layout.extent([64, 64, 1]), [8, 16, 1]);
}

#[test]
fn volume_layout_reports_block_depth() {
    let layout = AspectLayout::of(PixelFormat::ASTC4X4X4UnormBlockExt, ImageAspect::Color).unwrap();
    assert_eq!(layout.element_bytes, 16);
    assert_eq!(layout.element_depth, 4);
    assert_eq!(layout.extent([8, 8, 8]), [2, 2, 2]);
}

#[test]
fn depth_and_stencil_layouts_use_their_own_element_sizes() {
    let depth = AspectLayout::of(PixelFormat::D32SfloatS8Uint, ImageAspect::Depth).unwrap();
    assert_eq!(depth.element_bytes, 4);
    let stencil = AspectLayout::of(PixelFormat::D32SfloatS8Uint, ImageAspect::Stencil).unwrap();
    assert_eq!(stencil.element_bytes, 1);
    assert_eq!(
        AspectLayout::of(PixelFormat::D32SfloatS8Uint, ImageAspect::Color),
        None
    );
    assert_eq!(
        AspectLayout::of(PixelFormat::R8Unorm, ImageAspect::Depth),
        None
    );
    assert_eq!(
        AspectLayout::of(PixelFormat::S8Uint, ImageAspect::Depth),
        None
    );
    assert_eq!(
        AspectLayout::of(PixelFormat::D16Unorm, ImageAspect::Stencil),
        None
    );
}

#[test]
fn planar_layout_reports_plane_geometry() {
    let luma = AspectLayout::of(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Plane0).unwrap();
    assert_eq!(luma.subsample_width, 1);
    assert_eq!(luma.subsample_height, 1);
    assert_eq!(luma.element_bytes, 1);
    assert_eq!(luma.element_depth, 1);
    let plane = luma.plane().unwrap();
    assert_eq!(plane.channels, 1);
    assert_eq!(plane.subsample_width, 1);

    let chroma = AspectLayout::of(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Plane1).unwrap();
    assert_eq!(chroma.element_bytes, 2);
    assert_eq!(chroma.subsample_width, 2);
    assert_eq!(chroma.subsample_height, 2);
    let chroma_plane = chroma.plane().unwrap();
    assert_eq!(chroma_plane.channels, 2);
    assert_eq!(chroma_plane.subsample_width, 2);
    assert_eq!(chroma_plane.element_bytes, 2);

    assert_eq!(
        AspectLayout::of(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Plane2),
        None
    );
    assert_eq!(
        AspectLayout::of(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Color),
        None
    );
}

#[test]
fn layout_extent_rounds_up_to_whole_elements() {
    let rgba = AspectLayout::of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color).unwrap();
    assert_eq!(rgba.extent([5, 3, 2]), [5, 3, 2]);
    let bc1 = AspectLayout::of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color).unwrap();
    assert_eq!(bc1.extent([5, 5, 1]), [2, 2, 1]);
    assert_eq!(bc1.extent([4, 4, 1]), [1, 1, 1]);
    assert_eq!(bc1.extent([1, 1, 1]), [1, 1, 1]);
}

#[test]
fn layout_row_bytes_and_rows_follow_element_extent() {
    let rgba = AspectLayout::of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color).unwrap();
    assert_eq!(rgba.row_bytes([3, 2, 1]), 12);
    assert_eq!(rgba.element_rows([3, 2, 1]), 2);
    let bc1 = AspectLayout::of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color).unwrap();
    assert_eq!(bc1.row_bytes([8, 4, 1]), 16);
    assert_eq!(bc1.element_rows([8, 4, 1]), 1);
    assert_eq!(bc1.row_bytes([5, 4, 1]), 16);
}

#[test]
fn geometry_of_uncompressed_extent_uses_pixel_copy_extent() {
    let rgba = AspectLayout::of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color).unwrap();
    let geometry = rgba.geometry([4, 2, 3], 0);
    assert_eq!(geometry.copy_extent, [4, 2, 3]);
    assert_eq!(geometry.row_bytes, 16);
    assert_eq!(geometry.rows, 2);
    assert_eq!(geometry.slices, 3);
    assert_eq!(geometry.bytes(), 96);
}

#[test]
fn geometry_of_compressed_extent_reports_block_rows() {
    let bc1 = AspectLayout::of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color).unwrap();
    let geometry = bc1.geometry([8, 8, 1], 0);
    assert_eq!(geometry.copy_extent, [8, 8, 1]);
    assert_eq!(geometry.row_bytes, 16);
    assert_eq!(geometry.rows, 2);
    assert_eq!(geometry.slices, 1);
    assert_eq!(geometry.bytes(), 32);
}

#[test]
fn geometry_shrinks_with_mip_level() {
    let rgba = AspectLayout::of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color).unwrap();
    let geometry = rgba.geometry([8, 8, 1], 2);
    assert_eq!(geometry.copy_extent, [2, 2, 1]);
    assert_eq!(geometry.row_bytes, 8);
    assert_eq!(geometry.rows, 2);
    assert_eq!(geometry.bytes(), 16);
}

#[test]
fn geometry_of_plane_uses_element_copy_extent() {
    let chroma = AspectLayout::of(PixelFormat::G8B8R82Plane420Unorm, ImageAspect::Plane1).unwrap();
    let geometry = chroma.geometry([4, 4, 1], 0);
    assert_eq!(geometry.copy_extent, [2, 2, 1]);
    assert_eq!(geometry.row_bytes, 4);
    assert_eq!(geometry.rows, 2);
    assert_eq!(geometry.bytes(), 8);
}

#[test]
fn size_of_extent_sums_mip_levels_and_layers() {
    let rgba = AspectLayout::of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color).unwrap();
    assert_eq!(rgba.size_of_extent([4, 4, 1], 3, 2), 168);
    assert_eq!(rgba.size_of_extent([4, 4, 1], 1, 1), 64);
    assert_eq!(rgba.size_of_extent([4, 4, 1], 0, 5), 0);
    let bc1 = AspectLayout::of(PixelFormat::BC1RgbUnormBlock, ImageAspect::Color).unwrap();
    assert_eq!(bc1.size_of_extent([8, 8, 1], 2, 1), 40);
}

#[test]
fn surface_bytes_accounts_for_pitch_only_between_rows() {
    let r8 = AspectLayout::of(PixelFormat::R8Unorm, ImageAspect::Color).unwrap();
    assert_eq!(r8.surface_bytes([4, 2, 3], 6), 34);
    assert_eq!(r8.surface_bytes([4, 2, 1], 6), 10);
    assert_eq!(r8.surface_bytes([4, 2, 1], 4), 8);
    assert_eq!(r8.surface_bytes([4, 1, 1], 9), 4);
}

#[test]
fn validate_surface_accepts_exact_fit() {
    let rgba = AspectLayout::of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color).unwrap();
    let data = vec![0_u8; 16];
    assert!(
        rgba.validate_surface(PixelFormat::R8G8B8A8Unorm, [2, 2, 1], 8, &data)
            .is_ok()
    );
}

#[test]
fn validate_surface_rejects_empty_extent() {
    let rgba = AspectLayout::of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color).unwrap();
    let error = rgba
        .validate_surface(PixelFormat::R8G8B8A8Unorm, [0, 2, 1], 8, &[0_u8; 16])
        .unwrap_err();
    assert!(matches!(error, Error::EmptyExtent(0, 2)));
}

#[test]
fn validate_surface_rejects_short_row_pitch() {
    let rgba = AspectLayout::of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color).unwrap();
    let error = rgba
        .validate_surface(PixelFormat::R8G8B8A8Unorm, [2, 2, 1], 7, &[0_u8; 64])
        .unwrap_err();
    assert!(matches!(
        error,
        Error::RowPitch {
            pitch: 7,
            minimum: 8,
            ..
        }
    ));
}

#[test]
fn validate_surface_rejects_truncated_data() {
    let rgba = AspectLayout::of(PixelFormat::R8G8B8A8Unorm, ImageAspect::Color).unwrap();
    let error = rgba
        .validate_surface(PixelFormat::R8G8B8A8Unorm, [2, 2, 1], 8, &[0_u8; 15])
        .unwrap_err();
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
fn plane_layout_extent_divides_by_subsample() {
    let plane = PlaneLayout {
        element_bytes: 2,
        channel_bytes: 2,
        channels: 2,
        subsample_width: 2,
        subsample_height: 2,
        channel_bits: 8,
        channel_shift: 0,
    };
    assert_eq!(plane.extent([5, 7, 3]), [3, 4, 3]);
    let full = PlaneLayout {
        subsample_width: 1,
        subsample_height: 1,
        ..plane
    };
    assert_eq!(full.extent([5, 7, 3]), [5, 7, 3]);
}

#[test]
fn plane_channel_extracts_shifted_field() {
    let plane = PlaneLayout {
        element_bytes: 2,
        channel_bytes: 2,
        channels: 1,
        subsample_width: 1,
        subsample_height: 1,
        channel_bits: 8,
        channel_shift: 8,
    };
    let value = plane.channel(&[0x00, 0xFF], 0);
    assert_eq!(value, 1.0);
    let single = PlaneLayout {
        element_bytes: 1,
        channel_bytes: 1,
        channel_shift: 0,
        ..plane
    };
    assert_eq!(single.channel(&[128_u8], 0), 128.0 / 255.0);
}

#[test]
fn plane_channel_out_of_bounds_reads_zero() {
    let plane = PlaneLayout {
        element_bytes: 2,
        channel_bytes: 2,
        channels: 1,
        subsample_width: 1,
        subsample_height: 1,
        channel_bits: 8,
        channel_shift: 0,
    };
    assert_eq!(plane.channel(&[9_u8], 0), 0.0);
    assert_eq!(plane.channel(&[], 0), 0.0);
}

#[test]
fn block_size_of_uncompressed_format_is_the_pixel() {
    assert_eq!(
        PixelFormat::R8Unorm.block(),
        BlockSize {
            width: 1,
            height: 1,
            depth: 1,
            bytes: 1
        }
    );
    assert_eq!(PixelFormat::R8G8B8A8Unorm.block().bytes, 4);
    assert_eq!(PixelFormat::D16Unorm.block().bytes, 2);
}

#[test]
fn block_size_of_compressed_format_is_the_block_grid() {
    assert_eq!(
        PixelFormat::BC1RgbUnormBlock.block(),
        BlockSize {
            width: 4,
            height: 4,
            depth: 1,
            bytes: 8
        }
    );
    assert_eq!(PixelFormat::BC3UnormBlock.block().bytes, 16);
    assert_eq!(PixelFormat::ASTC5X4UnormBlock.block().width, 5);
    assert_eq!(PixelFormat::ASTC5X4UnormBlock.block().height, 4);
    assert_eq!(
        PixelFormat::ASTC4X4X4UnormBlockExt.block(),
        BlockSize {
            width: 4,
            height: 4,
            depth: 4,
            bytes: 16
        }
    );
    assert_eq!(PixelFormat::PVRTC12BppUnormBlockImg.block().width, 8);
    assert_eq!(PixelFormat::PVRTC12BppUnormBlockImg.block().height, 4);
}

#[test]
fn geometry_bytes_multiplies_rows_and_slices() {
    let geometry = SubresourceGeometry {
        copy_extent: [4, 2, 3],
        row_bytes: 16,
        rows: 2,
        slices: 3,
    };
    assert_eq!(geometry.bytes(), 96);
    let empty = SubresourceGeometry {
        row_bytes: 0,
        ..geometry
    };
    assert_eq!(empty.bytes(), 0);
}

#[test]
fn from_vulkan_raw_matches_from_vulkan_code() {
    for code in [1_u32, 37, 44, 100, 131, 157, 1000054000] {
        assert_eq!(
            PixelFormat::from_vulkan_raw(code),
            PixelFormat::from_vulkan_code(code)
        );
    }
    assert_eq!(PixelFormat::from_vulkan_raw(0), None);
}
