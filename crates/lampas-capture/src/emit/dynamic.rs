use ash::vk;
use lampas_model::vulkan::DynamicKind;
use lampas_model::vulkan::command::tag;

use crate::emit::emit_command;
use crate::state::tables;

fn dynamic(writer: &mut lampas_core::binary::Writer, kind: DynamicKind) {
    writer.u8(tag::SET_DYNAMIC);
    writer.u8(kind.tag() as u8);
}

fn emit_scalar(
    entry: &crate::state::RecordingEntry,
    kind: DynamicKind,
    write: impl FnOnce(&mut lampas_core::binary::Writer),
) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |_state, writer| {
        dynamic(writer, kind);
        write(writer);
    });
}

pub fn set_cull_mode(entry: &crate::state::RecordingEntry, mode: vk::CullModeFlags) {
    emit_scalar(entry, DynamicKind::CullMode, |writer| {
        writer.u32(mode.as_raw());
    });
}

pub fn set_front_face(entry: &crate::state::RecordingEntry, face: vk::FrontFace) {
    emit_scalar(entry, DynamicKind::FrontFace, |writer| {
        writer.u32(face.as_raw() as u32);
    });
}

pub fn set_primitive_topology(
    entry: &crate::state::RecordingEntry,
    topology: vk::PrimitiveTopology,
) {
    emit_scalar(entry, DynamicKind::PrimitiveTopology, |writer| {
        writer.u32(topology.as_raw() as u32);
    });
}

pub fn set_primitive_restart_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::PrimitiveRestartEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_depth_test_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::DepthTestEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_depth_write_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::DepthWriteEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_depth_compare_op(entry: &crate::state::RecordingEntry, operation: vk::CompareOp) {
    emit_scalar(entry, DynamicKind::DepthCompareOp, |writer| {
        writer.u32(operation.as_raw() as u32);
    });
}

pub fn set_depth_bounds_test_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::DepthBoundsTestEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_depth_bias(entry: &crate::state::RecordingEntry, constant: f32, clamp: f32, slope: f32) {
    emit_scalar(entry, DynamicKind::DepthBias, |writer| {
        writer.f32(constant);
        writer.f32(clamp);
        writer.f32(slope);
    });
}

pub fn set_depth_bias_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::DepthBiasEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_stencil_test_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::StencilTestEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_stencil_op(
    entry: &crate::state::RecordingEntry,
    face: vk::StencilFaceFlags,
    fail_op: vk::StencilOp,
    pass_op: vk::StencilOp,
    depth_fail_op: vk::StencilOp,
    compare_op: vk::CompareOp,
) {
    emit_scalar(entry, DynamicKind::StencilOp, |writer| {
        writer.u32(face.as_raw());
        writer.u32(fail_op.as_raw() as u32);
        writer.u32(pass_op.as_raw() as u32);
        writer.u32(depth_fail_op.as_raw() as u32);
        writer.u32(compare_op.as_raw() as u32);
    });
}

pub fn set_stencil_compare_mask(
    entry: &crate::state::RecordingEntry,
    face: vk::StencilFaceFlags,
    mask: u32,
) {
    emit_scalar(entry, DynamicKind::StencilCompareMask, |writer| {
        writer.u32(face.as_raw());
        writer.u32(mask);
    });
}

pub fn set_stencil_write_mask(
    entry: &crate::state::RecordingEntry,
    face: vk::StencilFaceFlags,
    mask: u32,
) {
    emit_scalar(entry, DynamicKind::StencilWriteMask, |writer| {
        writer.u32(face.as_raw());
        writer.u32(mask);
    });
}

pub fn set_stencil_reference(
    entry: &crate::state::RecordingEntry,
    face: vk::StencilFaceFlags,
    reference: u32,
) {
    emit_scalar(entry, DynamicKind::StencilReference, |writer| {
        writer.u32(face.as_raw());
        writer.u32(reference);
    });
}

pub fn set_rasterizer_discard_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::RasterizerDiscardEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_blend_constants(entry: &crate::state::RecordingEntry, constants: &[f32; 4]) {
    emit_scalar(entry, DynamicKind::BlendConstants, |writer| {
        for value in constants {
            writer.f32(*value);
        }
    });
}

pub fn set_logic_op(entry: &crate::state::RecordingEntry, operation: vk::LogicOp) {
    emit_scalar(entry, DynamicKind::LogicOp, |writer| {
        writer.u32(operation.as_raw() as u32);
    });
}

pub fn set_line_width(entry: &crate::state::RecordingEntry, width: f32) {
    emit_scalar(entry, DynamicKind::LineWidth, |writer| {
        writer.f32(width);
    });
}

pub fn set_color_write_enable(
    entry: &crate::state::RecordingEntry,
    count: u32,
    enables: *const vk::Bool32,
) {
    if !tables().capturing() || enables.is_null() || count == 0 {
        return;
    }
    let enables = unsafe { std::slice::from_raw_parts(enables, count as usize) };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::ColorWriteEnable);
        writer
            .count(enables.len())
            .expect("lampas attachment count fits the capture format");
        for enable in enables {
            writer.u32(u32::from(*enable != 0));
        }
    });
}

pub fn set_depth_bounds(entry: &crate::state::RecordingEntry, min: f32, max: f32) {
    emit_scalar(entry, DynamicKind::DepthBounds, |writer| {
        writer.f32(min);
        writer.f32(max);
    });
}

pub fn set_depth_bias2(entry: &crate::state::RecordingEntry, info: &vk::DepthBiasInfoEXT<'_>) {
    if !tables().capturing() {
        return;
    }
    let representation = unsafe {
        crate::ffi::chain_find::<vk::DepthBiasRepresentationInfoEXT>(
            info.p_next,
            vk::StructureType::DEPTH_BIAS_REPRESENTATION_INFO_EXT.as_raw(),
        )
    };
    let (representation, exact) = match representation {
        Some(pointer) => {
            let data = unsafe { &*pointer };
            (
                data.depth_bias_representation.as_raw() as u32,
                data.depth_bias_exact != 0,
            )
        }
        None => (0, false),
    };
    let constant = info.depth_bias_constant_factor;
    let clamp = info.depth_bias_clamp;
    let slope = info.depth_bias_slope_factor;
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::DepthBias2);
        writer.f32(constant);
        writer.f32(clamp);
        writer.f32(slope);
        writer.u32(representation);
        writer.bool(exact);
    });
}

pub fn set_alpha_to_coverage_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::AlphaToCoverageEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_color_blend_enable(
    entry: &crate::state::RecordingEntry,
    first: u32,
    count: u32,
    enables: *const vk::Bool32,
) {
    if !tables().capturing() || enables.is_null() || count == 0 {
        return;
    }
    let enables = unsafe { std::slice::from_raw_parts(enables, count as usize) };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::ColorBlendEnable);
        writer.u32(first);
        writer
            .count(enables.len())
            .expect("lampas attachment count fits the capture format");
        for enable in enables {
            writer.u32(u32::from(*enable != 0));
        }
    });
}

pub fn set_color_blend_equation(
    entry: &crate::state::RecordingEntry,
    first: u32,
    count: u32,
    equations: *const vk::ColorBlendEquationEXT,
) {
    if !tables().capturing() || equations.is_null() || count == 0 {
        return;
    }
    let equations = unsafe { std::slice::from_raw_parts(equations, count as usize) };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::ColorBlendEquation);
        writer.u32(first);
        writer
            .count(equations.len())
            .expect("lampas attachment count fits the capture format");
        for equation in equations {
            writer.u32(equation.src_color_blend_factor.as_raw() as u32);
            writer.u32(equation.dst_color_blend_factor.as_raw() as u32);
            writer.u32(equation.color_blend_op.as_raw() as u32);
            writer.u32(equation.src_alpha_blend_factor.as_raw() as u32);
            writer.u32(equation.dst_alpha_blend_factor.as_raw() as u32);
            writer.u32(equation.alpha_blend_op.as_raw() as u32);
        }
    });
}

pub fn set_logic_op_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::LogicOpEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_patch_control_points(entry: &crate::state::RecordingEntry, points: u32) {
    emit_scalar(entry, DynamicKind::PatchControlPoints, |writer| {
        writer.u32(points);
    });
}

pub fn set_tessellation_domain_origin(
    entry: &crate::state::RecordingEntry,
    origin: vk::TessellationDomainOrigin,
) {
    emit_scalar(entry, DynamicKind::TessellationDomainOrigin, |writer| {
        writer.u32(origin.as_raw() as u32);
    });
}

pub fn set_depth_clip_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::DepthClipEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_depth_clip_negative_one_to_one(
    entry: &crate::state::RecordingEntry,
    enable: vk::Bool32,
) {
    emit_scalar(entry, DynamicKind::DepthClipNegativeOneToOne, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_line_stipple(entry: &crate::state::RecordingEntry, factor: u32, pattern: u16) {
    emit_scalar(entry, DynamicKind::LineStipple, |writer| {
        writer.u32(factor);
        writer.u16(pattern);
    });
}

pub fn set_sample_locations(
    entry: &crate::state::RecordingEntry,
    info: &vk::SampleLocationsInfoEXT<'_>,
) {
    if !tables().capturing() {
        return;
    }
    let locations: &[vk::SampleLocationEXT] =
        if info.p_sample_locations.is_null() || info.sample_locations_count == 0 {
            &[]
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    info.p_sample_locations,
                    info.sample_locations_count as usize,
                )
            }
        };
    let samples = info.sample_locations_per_pixel.as_raw();
    let grid = [
        info.sample_location_grid_size.width,
        info.sample_location_grid_size.height,
    ];
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::SampleLocations);
        writer.u32(samples);
        writer.u32(grid[0]);
        writer.u32(grid[1]);
        writer
            .count(locations.len())
            .expect("lampas location count fits the capture format");
        for location in locations {
            writer.f32(location.x);
            writer.f32(location.y);
        }
    });
}

pub fn set_rendering_attachment_locations(
    entry: &crate::state::RecordingEntry,
    info: &vk::RenderingAttachmentLocationInfoKHR<'_>,
) {
    if !tables().capturing() {
        return;
    }
    let locations: &[u32] = if info.p_color_attachment_locations.is_null() {
        &[]
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_color_attachment_locations,
                info.color_attachment_count as usize,
            )
        }
    };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::RenderingAttachmentLocations);
        writer
            .count(locations.len())
            .expect("lampas location count fits the capture format");
        for location in locations {
            writer.u32(*location);
        }
    });
}

pub fn set_polygon_mode(entry: &crate::state::RecordingEntry, mode: vk::PolygonMode) {
    emit_scalar(entry, DynamicKind::PolygonMode, |writer| {
        writer.u32(mode.as_raw() as u32);
    });
}

pub fn set_rasterization_samples(
    entry: &crate::state::RecordingEntry,
    samples: vk::SampleCountFlags,
) {
    emit_scalar(entry, DynamicKind::RasterizationSamples, |writer| {
        writer.u32(samples.as_raw());
    });
}

pub fn set_sample_mask(
    entry: &crate::state::RecordingEntry,
    samples: vk::SampleCountFlags,
    masks: *const vk::SampleMask,
) {
    if !tables().capturing() {
        return;
    }
    let count = samples.as_raw().div_ceil(32) as usize;
    let masks: &[vk::SampleMask] = if masks.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(masks, count) }
    };
    let samples = samples.as_raw();
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::SampleMask);
        writer.u32(samples);
        writer
            .count(masks.len())
            .expect("lampas mask count fits the capture format");
        for mask in masks {
            writer.u32(*mask);
        }
    });
}

pub fn set_color_write_mask(
    entry: &crate::state::RecordingEntry,
    first: u32,
    count: u32,
    masks: *const vk::ColorComponentFlags,
) {
    if !tables().capturing() {
        return;
    }
    let masks: &[vk::ColorComponentFlags] = if masks.is_null() || count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(masks, count as usize) }
    };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::ColorWriteMask);
        writer.u32(first);
        writer
            .count(masks.len())
            .expect("lampas attachment count fits the capture format");
        for mask in masks {
            writer.u32(mask.as_raw());
        }
    });
}

pub fn set_alpha_to_one_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::AlphaToOneEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_vertex_input(
    entry: &crate::state::RecordingEntry,
    binding_count: u32,
    bindings: *const vk::VertexInputBindingDescription2EXT<'_>,
    attribute_count: u32,
    attributes: *const vk::VertexInputAttributeDescription2EXT<'_>,
) {
    if !tables().capturing() {
        return;
    }
    let bindings: &[vk::VertexInputBindingDescription2EXT<'_>] =
        if bindings.is_null() || binding_count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(bindings, binding_count as usize) }
        };
    let attributes: &[vk::VertexInputAttributeDescription2EXT<'_>] =
        if attributes.is_null() || attribute_count == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(attributes, attribute_count as usize) }
        };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::VertexInput);
        writer
            .count(bindings.len())
            .expect("lampas binding count fits the capture format");
        for binding in bindings {
            writer.u32(binding.binding);
            writer.u32(binding.stride);
            writer.u32(binding.input_rate.as_raw() as u32);
            writer.u32(binding.divisor);
        }
        writer
            .count(attributes.len())
            .expect("lampas attribute count fits the capture format");
        for attribute in attributes {
            writer.u32(attribute.location);
            writer.u32(attribute.binding);
            writer.u32(attribute.format.as_raw() as u32);
            writer.u32(attribute.offset);
        }
    });
}

pub fn set_provoking_vertex_mode(
    entry: &crate::state::RecordingEntry,
    mode: vk::ProvokingVertexModeEXT,
) {
    emit_scalar(entry, DynamicKind::ProvokingVertexMode, |writer| {
        writer.u32(mode.as_raw() as u32);
    });
}

pub fn set_line_rasterization_mode(
    entry: &crate::state::RecordingEntry,
    mode: vk::LineRasterizationModeKHR,
) {
    emit_scalar(entry, DynamicKind::LineRasterizationMode, |writer| {
        writer.u32(mode.as_raw() as u32);
    });
}

pub fn set_line_stipple_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::LineStippleEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_rendering_input_attachment_indices(
    entry: &crate::state::RecordingEntry,
    info: &vk::RenderingInputAttachmentIndexInfoKHR<'_>,
) {
    if !tables().capturing() {
        return;
    }
    let color: &[u32] = if info.p_color_attachment_input_indices.is_null() {
        &[]
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_color_attachment_input_indices,
                info.color_attachment_count as usize,
            )
        }
    };
    let depth = unsafe { info.p_depth_input_attachment_index.as_ref() }.copied();
    let stencil = unsafe { info.p_stencil_input_attachment_index.as_ref() }.copied();
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::RenderingInputAttachmentIndices);
        writer
            .count(color.len())
            .expect("lampas index count fits the capture format");
        for index in color {
            writer.u32(*index);
        }
        lampas_model::codec::put_option_u32(writer, depth);
        lampas_model::codec::put_option_u32(writer, stencil);
    });
}

pub fn set_depth_clamp_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::DepthClampEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_rasterization_stream(entry: &crate::state::RecordingEntry, stream: u32) {
    emit_scalar(entry, DynamicKind::RasterizationStream, |writer| {
        writer.u32(stream);
    });
}

pub fn set_conservative_rasterization_mode(
    entry: &crate::state::RecordingEntry,
    mode: vk::ConservativeRasterizationModeEXT,
) {
    emit_scalar(
        entry,
        DynamicKind::ConservativeRasterizationMode,
        |writer| {
            writer.u32(mode.as_raw() as u32);
        },
    );
}

pub fn set_extra_primitive_overestimation_size(entry: &crate::state::RecordingEntry, size: f32) {
    emit_scalar(
        entry,
        DynamicKind::ExtraPrimitiveOverestimationSize,
        |writer| {
            writer.f32(size);
        },
    );
}

pub fn set_sample_locations_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::SampleLocationsEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_color_blend_advanced(
    entry: &crate::state::RecordingEntry,
    first: u32,
    count: u32,
    states: *const vk::ColorBlendAdvancedEXT,
) {
    if !tables().capturing() {
        return;
    }
    let states: &[vk::ColorBlendAdvancedEXT] = if states.is_null() || count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(states, count as usize) }
    };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::ColorBlendAdvanced);
        writer.u32(first);
        writer
            .count(states.len())
            .expect("lampas attachment count fits the capture format");
        for state in states {
            writer.bool(state.src_premultiplied != 0);
            writer.bool(state.dst_premultiplied != 0);
            writer.u32(state.advanced_blend_op.as_raw() as u32);
            writer.u32(state.blend_overlap.as_raw() as u32);
            writer.bool(state.clamp_results != 0);
        }
    });
}

pub fn set_fragment_shading_rate(
    entry: &crate::state::RecordingEntry,
    extent: [u32; 2],
    combiner_ops: [u32; 2],
) {
    emit_scalar(entry, DynamicKind::FragmentShadingRate, |writer| {
        writer.u32(extent[0]);
        writer.u32(extent[1]);
        writer.u32(combiner_ops[0]);
        writer.u32(combiner_ops[1]);
    });
}

pub fn set_discard_rectangle(
    entry: &crate::state::RecordingEntry,
    first: u32,
    count: u32,
    rectangles: *const vk::Rect2D,
) {
    if !tables().capturing() || rectangles.is_null() || count == 0 {
        return;
    }
    let rectangles = unsafe { std::slice::from_raw_parts(rectangles, count as usize) };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::DiscardRectangle);
        writer.u32(first);
        writer
            .count(rectangles.len())
            .expect("lampas rectangle count fits the capture format");
        for rectangle in rectangles {
            writer.i32(rectangle.offset.x);
            writer.i32(rectangle.offset.y);
            writer.u32(rectangle.extent.width);
            writer.u32(rectangle.extent.height);
        }
    });
}

pub fn set_discard_rectangle_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::DiscardRectangleEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_discard_rectangle_mode(
    entry: &crate::state::RecordingEntry,
    mode: vk::DiscardRectangleModeEXT,
) {
    emit_scalar(entry, DynamicKind::DiscardRectangleMode, |writer| {
        writer.u32(mode.as_raw() as u32);
    });
}

pub fn set_exclusive_scissor(
    entry: &crate::state::RecordingEntry,
    first: u32,
    count: u32,
    rectangles: *const vk::Rect2D,
) {
    if !tables().capturing() || rectangles.is_null() || count == 0 {
        return;
    }
    let rectangles = unsafe { std::slice::from_raw_parts(rectangles, count as usize) };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::ExclusiveScissor);
        writer.u32(first);
        writer
            .count(rectangles.len())
            .expect("lampas rectangle count fits the capture format");
        for rectangle in rectangles {
            writer.i32(rectangle.offset.x);
            writer.i32(rectangle.offset.y);
            writer.u32(rectangle.extent.width);
            writer.u32(rectangle.extent.height);
        }
    });
}

pub fn set_exclusive_scissor_enable(
    entry: &crate::state::RecordingEntry,
    first: u32,
    count: u32,
    enables: *const vk::Bool32,
) {
    if !tables().capturing() || enables.is_null() || count == 0 {
        return;
    }
    let enables = unsafe { std::slice::from_raw_parts(enables, count as usize) };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::ExclusiveScissorEnable);
        writer.u32(first);
        writer
            .count(enables.len())
            .expect("lampas scissor count fits the capture format");
        for enable in enables {
            writer.u32(u32::from(*enable != 0));
        }
    });
}

pub fn set_viewport_w_scaling(
    entry: &crate::state::RecordingEntry,
    first: u32,
    count: u32,
    scalings: *const vk::ViewportWScalingNV,
) {
    if !tables().capturing() || scalings.is_null() || count == 0 {
        return;
    }
    let scalings = unsafe { std::slice::from_raw_parts(scalings, count as usize) };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::ViewportWScaling);
        writer.u32(first);
        writer
            .count(scalings.len())
            .expect("lampas scaling count fits the capture format");
        for scaling in scalings {
            writer.f32(scaling.xcoeff);
            writer.f32(scaling.ycoeff);
        }
    });
}

pub fn set_viewport_w_scaling_enable(entry: &crate::state::RecordingEntry, enable: vk::Bool32) {
    emit_scalar(entry, DynamicKind::ViewportWScalingEnable, |writer| {
        writer.bool(enable != 0);
    });
}

pub fn set_coarse_sample_order(
    entry: &crate::state::RecordingEntry,
    order_type: vk::CoarseSampleOrderTypeNV,
    count: u32,
    customs: *const vk::CoarseSampleOrderCustomNV<'_>,
) {
    if !tables().capturing() {
        return;
    }
    let customs: &[vk::CoarseSampleOrderCustomNV<'_>] = if customs.is_null() || count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(customs, count as usize) }
    };
    let order_type = order_type.as_raw() as u32;
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::CoarseSampleOrder);
        writer.u32(order_type);
        writer
            .count(customs.len())
            .expect("lampas sample order count fits the capture format");
        for custom in customs {
            writer.u32(custom.shading_rate.as_raw() as u32);
            writer.u32(custom.sample_count);
            let locations: &[vk::CoarseSampleLocationNV] =
                if custom.p_sample_locations.is_null() || custom.sample_location_count == 0 {
                    &[]
                } else {
                    unsafe {
                        std::slice::from_raw_parts(
                            custom.p_sample_locations,
                            custom.sample_location_count as usize,
                        )
                    }
                };
            writer
                .count(locations.len())
                .expect("lampas location count fits the capture format");
            for location in locations {
                writer.u32(location.pixel_x);
                writer.u32(location.pixel_y);
                writer.u32(location.sample);
            }
        }
    });
}

pub fn set_coverage_modulation_table(
    entry: &crate::state::RecordingEntry,
    count: u32,
    table: *const f32,
) {
    if !tables().capturing() {
        return;
    }
    let table: &[f32] = if table.is_null() || count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(table, count as usize) }
    };
    emit_command(entry, |_state, writer| {
        dynamic(writer, DynamicKind::CoverageModulationTable);
        writer
            .count(table.len())
            .expect("lampas table count fits the capture format");
        for value in table {
            writer.f32(*value);
        }
    });
}

pub fn set_coverage_modulation_mode(
    entry: &crate::state::RecordingEntry,
    mode: vk::CoverageModulationModeNV,
) {
    emit_scalar(entry, DynamicKind::CoverageModulationMode, |writer| {
        writer.u32(mode.as_raw() as u32);
    });
}

pub fn set_coverage_modulation_table_enable(
    entry: &crate::state::RecordingEntry,
    enable: vk::Bool32,
) {
    emit_scalar(
        entry,
        DynamicKind::CoverageModulationTableEnable,
        |writer| {
            writer.bool(enable != 0);
        },
    );
}

pub fn set_coverage_reduction_mode(
    entry: &crate::state::RecordingEntry,
    mode: vk::CoverageReductionModeNV,
) {
    emit_scalar(entry, DynamicKind::CoverageReductionMode, |writer| {
        writer.u32(mode.as_raw() as u32);
    });
}
