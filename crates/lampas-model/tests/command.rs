use lampas_core::ObjectId;
use lampas_model::vulkan::command::tag;
use lampas_model::vulkan::{
    BufferSlice, BuildRange, BuildRanges, Command, Indirect2Dispatch, IndirectBuild, SbtRegion,
    SubresourceLayers, SubresourceRange,
};

fn sample_range() -> SubresourceRange {
    SubresourceRange {
        aspect: 1,
        base_mip_level: 1,
        level_count: 2,
        base_array_layer: 2,
        layer_count: 3,
    }
}

#[test]
fn range_normalized_clamps_counts_to_available_extent() {
    let normalized = sample_range().normalized(4, 6);
    assert_eq!(normalized.base_mip_level, 1);
    assert_eq!(normalized.level_count, 2);
    assert_eq!(normalized.base_array_layer, 2);
    assert_eq!(normalized.layer_count, 3);
    assert_eq!(normalized.aspect, 1);
}

#[test]
fn range_normalized_clamps_bases_past_the_end() {
    let mut range = sample_range();
    range.base_mip_level = 99;
    range.base_array_layer = 99;
    range.level_count = 99;
    range.layer_count = 99;
    let normalized = range.normalized(4, 6);
    assert_eq!(normalized.base_mip_level, 3);
    assert_eq!(normalized.level_count, 1);
    assert_eq!(normalized.base_array_layer, 5);
    assert_eq!(normalized.layer_count, 1);
}

#[test]
fn range_normalized_treats_zero_extent_as_one() {
    let normalized = sample_range().normalized(0, 0);
    assert_eq!(normalized.base_mip_level, 0);
    assert_eq!(normalized.level_count, 1);
    assert_eq!(normalized.base_array_layer, 0);
    assert_eq!(normalized.layer_count, 1);
}

#[test]
fn range_normalized_raises_zero_counts_to_one() {
    let mut range = sample_range();
    range.level_count = 0;
    range.layer_count = 0;
    let normalized = range.normalized(8, 8);
    assert_eq!(normalized.level_count, 1);
    assert_eq!(normalized.layer_count, 1);
}

#[test]
fn range_of_layers_builds_single_level_window() {
    let range = SubresourceRange::of_layers(SubresourceLayers {
        aspect: 3,
        mip_level: 2,
        base_array_layer: 5,
        layer_count: 4,
    });
    assert_eq!(range.aspect, 3);
    assert_eq!(range.base_mip_level, 2);
    assert_eq!(range.level_count, 1);
    assert_eq!(range.base_array_layer, 5);
    assert_eq!(range.layer_count, 4);
}

#[test]
fn range_of_layers_raises_zero_layer_count_to_one() {
    let range = SubresourceRange::of_layers(SubresourceLayers {
        aspect: 1,
        mip_level: 0,
        base_array_layer: 0,
        layer_count: 0,
    });
    assert_eq!(range.layer_count, 1);
}

#[test]
fn range_covers_points_inside_window() {
    let range = sample_range();
    assert!(range.covers(1, 1, 2));
    assert!(range.covers(1, 2, 4));
    assert!(!range.covers(1, 0, 2));
    assert!(!range.covers(1, 3, 2));
    assert!(!range.covers(1, 1, 5));
    assert!(!range.covers(2, 1, 2));
    assert!(range.covers(0, 1, 2));
}

#[test]
fn range_covers_combined_aspect_mask() {
    let mut range = sample_range();
    range.aspect = 7;
    assert!(range.covers(4, 1, 2));
    assert!(range.covers(2, 2, 3));
    assert!(!range.covers(8, 1, 2));
}

#[test]
fn range_intersects_only_when_windows_overlap() {
    let base = sample_range();
    let overlapping = SubresourceRange {
        base_mip_level: 2,
        ..base
    };
    assert!(base.intersects(overlapping));

    let disjoint_mip = SubresourceRange {
        base_mip_level: 3,
        ..base
    };
    assert!(!base.intersects(disjoint_mip));

    let disjoint_layer = SubresourceRange {
        base_array_layer: 5,
        ..base
    };
    assert!(!base.intersects(disjoint_layer));

    let disjoint_aspect = SubresourceRange { aspect: 2, ..base };
    assert!(!base.intersects(disjoint_aspect));
}

#[test]
fn range_intersects_is_symmetric() {
    let base = sample_range();
    let other = SubresourceRange {
        base_mip_level: 2,
        base_array_layer: 4,
        ..base
    };
    assert_eq!(base.intersects(other), other.intersects(base));
}

#[test]
fn direct_build_ranges_report_counts_and_entries() {
    let ranges = BuildRanges::Direct(vec![
        BuildRange {
            primitive_count: 10,
            primitive_offset: 1,
            first_vertex: 2,
            transform_offset: 3,
        },
        BuildRange {
            primitive_count: 20,
            primitive_offset: 0,
            first_vertex: 0,
            transform_offset: 0,
        },
    ]);
    assert_eq!(ranges.counts(), vec![10, 20]);
    assert_eq!(ranges.direct().unwrap().len(), 2);
    assert!(ranges.indirect().is_none());
    assert_eq!(ranges.range(0).unwrap().primitive_count, 10);
    assert_eq!(ranges.range(1).unwrap().transform_offset, 0);
    assert!(ranges.range(2).is_none());
}

#[test]
fn indirect_build_ranges_report_maximum_counts() {
    let indirect = IndirectBuild {
        address: BufferSlice {
            buffer: ObjectId::from_raw(4),
            offset: 64,
        },
        stride: 16,
        geometry_count: 3,
    };
    let ranges = BuildRanges::Indirect {
        indirect,
        max_primitive_counts: vec![5, 6, 7],
    };
    assert_eq!(ranges.counts(), vec![5, 6, 7]);
    assert!(ranges.direct().is_none());
    let (found, counts) = ranges.indirect().unwrap();
    assert_eq!(found.stride, 16);
    assert_eq!(found.geometry_count, 3);
    assert_eq!(found.address.offset, 64);
    assert_eq!(counts, &[5, 6, 7]);
    assert!(ranges.range(0).is_none());
}

#[test]
fn empty_direct_build_ranges_have_no_entries() {
    let ranges = BuildRanges::Direct(Vec::new());
    assert!(ranges.counts().is_empty());
    assert!(ranges.direct().unwrap().is_empty());
    assert!(ranges.range(0).is_none());
}

fn region(buffer: u32) -> SbtRegion {
    SbtRegion {
        buffer: ObjectId::from_raw(buffer),
        offset: u64::from(buffer) * 8,
        stride: 32,
        size: 128,
    }
}

#[test]
fn indirect2_regions_returns_four_regions_in_order() {
    let dispatch = Indirect2Dispatch {
        raygen: region(1),
        miss: region(2),
        hit: region(3),
        callable: region(4),
        width: 640,
        height: 480,
        depth: 1,
    };
    let regions = dispatch.regions();
    assert_eq!(regions[0].buffer, ObjectId::from_raw(1));
    assert_eq!(regions[1].buffer, ObjectId::from_raw(2));
    assert_eq!(regions[2].buffer, ObjectId::from_raw(3));
    assert_eq!(regions[3].buffer, ObjectId::from_raw(4));
    assert_eq!(regions[3].offset, 32);
}

#[test]
fn sbt_region_default_has_no_buffer() {
    let region = SbtRegion::default();
    assert_eq!(region.buffer, ObjectId::NONE);
    assert!(region.buffer.is_none());
    assert_eq!(region.offset, 0);
}

#[test]
fn action_commands_are_classified_as_actions() {
    assert!(
        Command::Draw {
            vertex_count: 3,
            instance_count: 1,
            first_vertex: 0,
            first_instance: 0
        }
        .is_action()
    );
    assert!(Command::Dispatch { x: 1, y: 1, z: 1 }.is_action());
    assert!(
        Command::DrawMeshTasks {
            group_count_x: 1,
            group_count_y: 1,
            group_count_z: 1
        }
        .is_action()
    );
    assert!(
        Command::FillBuffer {
            buffer: ObjectId::NONE,
            offset: 0,
            size: 4,
            data: 0
        }
        .is_action()
    );
    assert!(
        Command::ClearColorImage {
            image: ObjectId::NONE,
            layout: 0,
            value: lampas_image::ClearValue::ZERO,
            ranges: Vec::new()
        }
        .is_action()
    );
    assert!(
        Command::CopyMemory {
            regions: Vec::new()
        }
        .is_action()
    );
}

#[test]
fn state_commands_are_not_actions() {
    assert!(!Command::EndRenderPass.is_action());
    assert!(!Command::EndRendering.is_action());
    assert!(!Command::MarkerEnd.is_action());
    assert!(
        !Command::BindPipeline {
            bind_point: 0,
            pipeline: ObjectId::NONE
        }
        .is_action()
    );
    assert!(!Command::SetDeviceMask { mask: 1 }.is_action());
    assert!(
        !Command::NextSubpass {
            subpass_contents: 0
        }
        .is_action()
    );
    assert!(!Command::ConditionalRenderingEnd.is_action());
}

#[test]
fn trace_rays_commands_expose_sbt_regions() {
    let command = Command::TraceRays {
        raygen: region(1),
        miss: region(2),
        hit: region(3),
        callable: region(4),
        width: 8,
        height: 8,
        depth: 1,
    };
    let regions = command.sbt_regions().unwrap();
    assert_eq!(regions[0].buffer.raw(), 1);
    assert_eq!(regions[3].buffer.raw(), 4);
    assert!(
        Command::Dispatch { x: 1, y: 1, z: 1 }
            .sbt_regions()
            .is_none()
    );
    assert!(Command::MarkerEnd.sbt_regions().is_none());
}

#[test]
fn command_display_formats_core_variants() {
    assert_eq!(
        Command::Draw {
            vertex_count: 3,
            instance_count: 2,
            first_vertex: 5,
            first_instance: 1
        }
        .to_string(),
        "Draw(3 vertices, 2 instances, first 5, base 1)"
    );
    assert_eq!(
        Command::Dispatch { x: 8, y: 4, z: 2 }.to_string(),
        "Dispatch(8, 4, 2)"
    );
    assert_eq!(Command::EndRenderPass.to_string(), "EndRenderPass");
    assert_eq!(Command::MarkerEnd.to_string(), "MarkerEnd");
    assert_eq!(Command::EndRendering.to_string(), "EndRendering");
    assert_eq!(
        Command::InsertLabel {
            name: "checkpoint".to_owned()
        }
        .to_string(),
        "InsertLabel(checkpoint)"
    );
    assert_eq!(
        Command::SetDeviceMask { mask: 3 }.to_string(),
        "SetDeviceMask(0x3)"
    );
}

#[test]
fn command_tags_are_sequential_from_zero() {
    assert_eq!(tag::BEGIN_RENDER_PASS, 0);
    assert_eq!(tag::END_RENDER_PASS, 1);
    assert_eq!(tag::DRAW, 11);
    assert_eq!(tag::WRITE_MEMORY_MARKER, 69);
}
