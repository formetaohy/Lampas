use lampas_core::binary::{Reader, Writer};
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::vulkan::layout::{
    ASPECT_COLOR, ASPECT_DEPTH, ASPECT_DEPTH_STENCIL, ASPECT_PLANE_0, REMAINING_ARRAY_LAYERS,
    REMAINING_MIP_LEVELS, aspect_flag, aspect_mask, merge_depth_stencil, single_aspect_layout,
};
use lampas_model::vulkan::{LayoutRange, LayoutTransition, SubresourceLayouts, SubresourceRange};

fn color_range() -> SubresourceRange {
    SubresourceRange {
        aspect: ASPECT_COLOR,
        base_mip_level: 0,
        level_count: REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: REMAINING_ARRAY_LAYERS,
    }
}

#[test]
fn aspect_flag_assigns_each_aspect_its_vulkan_bit() {
    assert_eq!(aspect_flag(ImageAspect::Color), 1);
    assert_eq!(aspect_flag(ImageAspect::Depth), 2);
    assert_eq!(aspect_flag(ImageAspect::Stencil), 4);
    assert_eq!(aspect_flag(ImageAspect::Plane0), 16);
    assert_eq!(aspect_flag(ImageAspect::Plane1), 32);
    assert_eq!(aspect_flag(ImageAspect::Plane2), 64);
}

#[test]
fn aspect_mask_reflects_format_aspects() {
    assert_eq!(aspect_mask(PixelFormat::R8G8B8A8Unorm), ASPECT_COLOR);
    assert_eq!(aspect_mask(PixelFormat::D16Unorm), ASPECT_DEPTH);
    assert_eq!(aspect_mask(PixelFormat::S8Uint), 4);
    assert_eq!(
        aspect_mask(PixelFormat::D16UnormS8Uint),
        ASPECT_DEPTH_STENCIL
    );
    assert_eq!(
        aspect_mask(PixelFormat::G8B8R82Plane420Unorm),
        ASPECT_PLANE_0 | ASPECT_PLANE_0 << 1
    );
    assert_eq!(
        aspect_mask(PixelFormat::G8B8R83Plane420Unorm),
        ASPECT_PLANE_0 | 32 | 64
    );
}

#[test]
fn single_aspect_layout_maps_only_specific_depth_stencil_layouts() {
    assert_eq!(single_aspect_layout(1_000_241_000), Some(ASPECT_DEPTH));
    assert_eq!(single_aspect_layout(1_000_241_001), Some(ASPECT_DEPTH));
    assert_eq!(single_aspect_layout(1_000_241_002), Some(4));
    assert_eq!(single_aspect_layout(1_000_241_003), Some(4));
    assert_eq!(single_aspect_layout(0), None);
    assert_eq!(single_aspect_layout(5), None);
}

#[test]
fn layout_range_round_trip_preserves_fields() {
    let value = LayoutRange {
        range: SubresourceRange {
            aspect: 3,
            base_mip_level: 1,
            level_count: 2,
            base_array_layer: 4,
            layer_count: 5,
        },
        layout: 5,
    };
    let mut writer = Writer::new();
    value.encode(&mut writer);
    let bytes = writer.finish();
    let mut reader = Reader::new(&bytes);
    assert_eq!(LayoutRange::decode(&mut reader).unwrap(), value);
    reader.finish().unwrap();
}

#[test]
fn new_layout_table_reports_uniform_ranges() {
    let layouts = SubresourceLayouts::new(2, 3, ASPECT_COLOR, 5, false).unwrap();
    assert_eq!(layouts.aspects(), ASPECT_COLOR);
    let ranges = layouts.ranges();
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0].layout, 5);
    assert_eq!(ranges[0].range.level_count, 2);
    assert_eq!(ranges[0].range.layer_count, 3);
}

#[test]
fn transitions_report_departure_from_initial_layout() {
    let layouts = SubresourceLayouts::new(1, 1, ASPECT_COLOR, 0, false).unwrap();
    let transitions = layouts.transitions(&color_range(), 5).unwrap();
    assert_eq!(transitions.len(), 1);
    assert_eq!(transitions[0].from, 0);
    assert_eq!(transitions[0].range.aspect, ASPECT_COLOR);
    assert_eq!(transitions[0].range.level_count, 1);
}

#[test]
fn transitions_are_empty_when_layout_unchanged() {
    let layouts = SubresourceLayouts::new(1, 1, ASPECT_COLOR, 5, false).unwrap();
    assert!(layouts.transitions(&color_range(), 5).unwrap().is_empty());
}

#[test]
fn set_then_transitions_only_cover_changed_subresources() {
    let mut layouts = SubresourceLayouts::new(2, 1, ASPECT_COLOR, 0, false).unwrap();
    let first_mip = SubresourceRange {
        level_count: 1,
        ..color_range()
    };
    layouts.set(&first_mip, 5);
    let transitions = layouts.transitions(&color_range(), 5).unwrap();
    assert_eq!(transitions.len(), 1);
    assert_eq!(transitions[0].range.base_mip_level, 1);
    assert_eq!(transitions[0].from, 0);
}

#[test]
fn runs_split_where_layout_differs() {
    let mut layouts = SubresourceLayouts::new(2, 2, ASPECT_COLOR, 1, false).unwrap();
    layouts.set(
        &SubresourceRange {
            base_mip_level: 0,
            level_count: 1,
            base_array_layer: 0,
            layer_count: 1,
            ..color_range()
        },
        9,
    );
    let runs = layouts.runs(
        ASPECT_COLOR,
        0,
        REMAINING_MIP_LEVELS,
        0,
        REMAINING_ARRAY_LAYERS,
    );
    assert!(runs.iter().any(|run| run.layout == 9));
    assert!(runs.iter().any(|run| run.layout == 1));
    let covered: u32 = runs
        .iter()
        .map(|run| run.range.level_count * run.range.layer_count)
        .sum();
    assert_eq!(covered, 4);
}

#[test]
fn runs_with_empty_aspect_mask_are_empty() {
    let layouts = SubresourceLayouts::new(1, 1, ASPECT_COLOR, 0, false).unwrap();
    assert!(
        layouts
            .runs(0, 0, REMAINING_MIP_LEVELS, 0, REMAINING_ARRAY_LAYERS)
            .is_empty()
    );
}

#[test]
fn joint_depth_stencil_rejects_single_aspect_target_layout() {
    let layouts = SubresourceLayouts::new(1, 1, ASPECT_DEPTH_STENCIL, 0, true).unwrap();
    let scope = SubresourceRange {
        aspect: ASPECT_DEPTH_STENCIL,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    assert!(layouts.transitions(&scope, 1_000_241_000).is_err());
}

#[test]
fn joint_depth_stencil_merges_joint_transitions() {
    let layouts = SubresourceLayouts::new(1, 1, ASPECT_DEPTH_STENCIL, 0, true).unwrap();
    let scope = SubresourceRange {
        aspect: ASPECT_DEPTH_STENCIL,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };
    let transitions = layouts.transitions(&scope, 3).unwrap();
    assert_eq!(transitions.len(), 1);
    assert_eq!(transitions[0].range.aspect, ASPECT_DEPTH_STENCIL);
}

#[test]
fn merge_depth_stencil_combines_matching_depth_and_stencil() {
    let range = |aspect| SubresourceRange {
        aspect,
        base_mip_level: 0,
        level_count: 2,
        base_array_layer: 1,
        layer_count: 3,
    };
    let merged = merge_depth_stencil(vec![
        LayoutTransition {
            range: range(ASPECT_DEPTH),
            from: 0,
        },
        LayoutTransition {
            range: range(4),
            from: 0,
        },
    ]);
    assert_eq!(merged.len(), 1);
    assert_eq!(merged[0].range.aspect, ASPECT_DEPTH_STENCIL);
    assert_eq!(merged[0].from, 0);
}

#[test]
fn merge_depth_stencil_keeps_unmatched_transitions() {
    let range = |aspect, from_base| SubresourceRange {
        aspect,
        base_mip_level: from_base,
        level_count: 2,
        base_array_layer: 1,
        layer_count: 3,
    };
    let merged = merge_depth_stencil(vec![
        LayoutTransition {
            range: range(ASPECT_DEPTH, 0),
            from: 0,
        },
        LayoutTransition {
            range: range(4, 1),
            from: 0,
        },
        LayoutTransition {
            range: range(ASPECT_COLOR, 0),
            from: 7,
        },
    ]);
    assert_eq!(merged.len(), 3);
}

#[test]
fn zero_sized_table_clamps_to_single_subresource() {
    let layouts = SubresourceLayouts::new(0, 0, ASPECT_COLOR, 2, false).unwrap();
    let ranges = layouts.ranges();
    assert_eq!(ranges.len(), 1);
    assert_eq!(ranges[0].layout, 2);
    assert_eq!(ranges[0].range.level_count, 1);
    assert_eq!(ranges[0].range.layer_count, 1);
}

#[test]
fn oversized_table_is_rejected_instead_of_allocating() {
    assert!(SubresourceLayouts::new(u32::MAX, u32::MAX, ASPECT_COLOR, 0, false).is_err());
    assert!(SubresourceLayouts::new(1 << 16, 1 << 16, ASPECT_COLOR, 0, false).is_err());
    assert!(SubresourceLayouts::new(1 << 20, 1, ASPECT_COLOR, 0, false).is_ok());
}
