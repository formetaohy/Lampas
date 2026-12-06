use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use lampas_frame::{Capture, EventKind, Frame, FrameOp, ObjectEntry};
use lampas_model::vulkan::names;
use lampas_model::vulkan::{DynamicState, MemoryBinding, Object, StencilOpState};
use lampas_shader::Reflection;

use crate::table::{Table, format_bytes, format_duration};

fn identified(name: &str, fallback: &str) -> String {
    if name.is_empty() {
        fallback.to_owned()
    } else {
        name.to_owned()
    }
}

fn timestamp(seconds: u64) -> String {
    match time::OffsetDateTime::from_unix_timestamp(seconds as i64) {
        Ok(value) => format!(
            "{:04}-{:02}-{:02} {:02}:{:02}:{:02} UTC",
            value.year(),
            value.month() as u8,
            value.day(),
            value.hour(),
            value.minute(),
            value.second()
        ),
        Err(_) => seconds.to_string(),
    }
}

pub fn api_version(value: u32) -> String {
    format!(
        "{}.{}.{}",
        value >> 22,
        (value >> 12) & 0x3ff,
        value & 0xfff
    )
}

pub fn summary(capture: &Capture, path: &Path, frame: &Frame) -> String {
    let stats = frame.stats();
    let mut rows: Vec<(String, String)> = Vec::new();
    rows.push(("capture".to_owned(), path.display().to_string()));
    rows.push((
        "size".to_owned(),
        format!(
            "{} in {} chunks",
            format_bytes(capture.file_bytes),
            capture.chunks
        ),
    ));
    rows.push(("api".to_owned(), capture.api.name().to_owned()));
    if let Some(info) = &capture.info {
        rows.push(("tool".to_owned(), format!("lampas {}", info.tool_version)));
        rows.push(("created".to_owned(), timestamp(info.started_unix_seconds)));
        rows.push((
            "application".to_owned(),
            format!(
                "{} {}",
                identified(&info.app_name, "<unnamed>"),
                info.app_version
            ),
        ));
        if !info.engine_name.is_empty() {
            rows.push((
                "engine".to_owned(),
                format!("{} {}", info.engine_name, info.engine_version),
            ));
        }
        rows.push((
            "executable".to_owned(),
            if info.executable.is_empty() {
                "<unknown>".to_owned()
            } else {
                info.executable.clone()
            },
        ));
        rows.push(("process".to_owned(), info.process_id.to_string()));
    }
    if let Some(instance) = &capture.instance {
        rows.push((
            "requested api".to_owned(),
            api_version(instance.api_version),
        ));
        rows.push((
            "extensions".to_owned(),
            format!(
                "{} instance, {} device",
                instance.enabled_extensions.len(),
                capture
                    .devices
                    .first()
                    .map(|device| device.enabled_extensions.len())
                    .unwrap_or(0)
            ),
        ));
    }
    for device in &capture.physical_devices {
        rows.push((
            "device".to_owned(),
            format!(
                "{} ({}, {}, driver {})",
                identified(&device.name, "<unnamed>"),
                names::physical_device_type(device.device_type).unwrap_or("unknown"),
                api_version(device.api_version),
                device.driver_version
            ),
        ));
        if !device.memory_heaps.is_empty() {
            let memory: u64 = device.memory_heaps.iter().map(|heap| heap.size).sum();
            rows.push((
                "memory".to_owned(),
                format!(
                    "{} in {} heaps, {} types",
                    format_bytes(memory),
                    device.memory_heaps.len(),
                    device.memory_types.len()
                ),
            ));
        }
    }
    if let Some(device) = capture.devices.first() {
        let families = device
            .queue_families
            .iter()
            .map(|family| {
                format!(
                    "family {} ({} queues, {})",
                    family.index,
                    family.queue_count,
                    names::queue_flag(family.flags)
                )
            })
            .collect::<Vec<_>>()
            .join("; ");
        rows.push(("queue families".to_owned(), families));
        rows.push((
            "device features".to_owned(),
            format!(
                "{} in {} structures, {} enabled",
                device
                    .enabled_features
                    .iter()
                    .map(|block| block.values.len())
                    .sum::<usize>(),
                device.enabled_features.len(),
                device
                    .enabled_features
                    .iter()
                    .map(|block| block.enabled().count())
                    .sum::<usize>()
            ),
        ));
    }
    let queues = capture
        .queues
        .values()
        .map(|queue| {
            format!(
                "queue {} (family {}, index {})",
                queue.id, queue.family, queue.index
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    rows.push((
        "queues".to_owned(),
        if queues.is_empty() {
            "<none>".to_owned()
        } else {
            queues
        },
    ));
    rows.push((
        "frame".to_owned(),
        capture
            .frame_index()
            .map(|index| format!("#{index}"))
            .unwrap_or_else(|| "<none>".to_owned()),
    ));
    rows.push((
        "events".to_owned(),
        format!(
            "{} (markers {}, passes {}, draws {}, dispatches {}, copies {}, clears {}, barriers {}, queries {})",
            stats.events,
            stats.markers,
            stats.passes,
            stats.draws,
            stats.dispatches,
            stats.copies,
            stats.clears,
            stats.barriers,
            stats.queries
        ),
    ));
    let mut counts = std::collections::BTreeMap::new();
    for entry in capture.objects.iter() {
        *counts.entry(entry.object.kind().name()).or_insert(0usize) += 1;
    }
    let resources = counts
        .iter()
        .map(|(kind, count)| format!("{count} {kind}"))
        .collect::<Vec<_>>()
        .join(", ");
    rows.push(("resources".to_owned(), resources));
    let shader_bytes: usize = capture
        .objects
        .iter()
        .filter_map(|entry| match &entry.object {
            Object::Shader(shader) => Some(shader.code.len() * 4),
            _ => None,
        })
        .sum();
    rows.push((
        "shaders".to_owned(),
        format!(
            "{} modules, {} bytes",
            capture.objects.count_of(lampas_core::ObjectKind::Shader),
            shader_bytes
        ),
    ));
    rows.push((
        "content".to_owned(),
        format!(
            "{} resources ({} start, {} end), {}",
            capture.content_count(),
            capture.content_stage_count(lampas_model::vulkan::ContentStage::Start),
            capture.content_stage_count(lampas_model::vulkan::ContentStage::End),
            format_bytes(capture.content_bytes())
        ),
    ));
    let lossy = capture.lossy_content();
    if !lossy.is_empty() {
        rows.push(("fidelity".to_owned(), lossy_summary(&lossy)));
    }
    if let Some(overhead) = capture.overhead {
        rows.push((
            "overhead".to_owned(),
            format!(
                "session {}, content capture {} over {} snapshots ({} read back), command recording {} over {} commands",
                format_duration(overhead.session_nanos),
                format_duration(overhead.content_nanos),
                overhead.content_snapshots,
                format_bytes(overhead.readback_bytes),
                format_duration(overhead.record_nanos),
                overhead.record_commands
            ),
        ));
    }
    rows.push((
        "submissions".to_owned(),
        format!(
            "{} submits, {} presents",
            capture.submissions().count(),
            capture.presents().count()
        ),
    ));
    rows.push(("warnings".to_owned(), capture.warnings.len().to_string()));
    let width = rows.iter().map(|(label, _)| label.len()).max().unwrap_or(0);
    let mut output = String::new();
    for (label, value) in rows {
        output.push_str(&format!("{label:<width$}  {value}\n"));
    }
    for warning in &capture.warnings {
        output.push_str(&format!("warning: {warning}\n"));
    }
    output
}

pub fn lossy_summary(lossy: &[lampas_frame::LossyContent]) -> String {
    let entries: Vec<String> = lossy
        .iter()
        .map(|entry| {
            format!(
                "#{} {} {}",
                entry.resource.raw(),
                entry.stage,
                entry.samples.describe(entry.source_samples)
            )
        })
        .collect();
    format!(
        "{} snapshots hold fewer samples than the source image: {}",
        lossy.len(),
        entries.join(", ")
    )
}

pub fn dynamic_label(state: DynamicState) -> String {
    match state {
        DynamicState::CullMode(value) => format!("cull mode {}", names::cull_mode(value)),
        DynamicState::FrontFace(value) => format!(
            "front face {}",
            names::front_face(value).unwrap_or("unknown")
        ),
        DynamicState::PrimitiveTopology(value) => format!(
            "topology {}",
            names::primitive_topology(value).unwrap_or("unknown")
        ),
        DynamicState::PrimitiveRestartEnable(value) => format!("primitive restart {value}"),
        DynamicState::DepthTestEnable(value) => format!("depth test {value}"),
        DynamicState::DepthWriteEnable(value) => format!("depth write {value}"),
        DynamicState::DepthCompareOp(value) => format!(
            "depth compare {}",
            names::compare_op(value).unwrap_or("unknown")
        ),
        DynamicState::DepthBoundsTestEnable(value) => format!("depth bounds test {value}"),
        DynamicState::DepthBias {
            constant,
            clamp,
            slope,
        } => format!("depth bias constant {constant} clamp {clamp} slope {slope}"),
        DynamicState::DepthBiasEnable(value) => format!("depth bias enable {value}"),
        DynamicState::StencilTestEnable(value) => format!("stencil test {value}"),
        DynamicState::StencilOp {
            faces,
            fail_op,
            pass_op,
            depth_fail_op,
            compare_op,
        } => format!(
            "stencil op faces {faces}: fail {} pass {} depth fail {} compare {}",
            names::stencil_op(fail_op).unwrap_or("unknown"),
            names::stencil_op(pass_op).unwrap_or("unknown"),
            names::stencil_op(depth_fail_op).unwrap_or("unknown"),
            names::compare_op(compare_op).unwrap_or("unknown")
        ),
        DynamicState::StencilCompareMask { faces, mask } => {
            format!("stencil compare mask faces {faces} {mask:#x}")
        }
        DynamicState::StencilWriteMask { faces, mask } => {
            format!("stencil write mask faces {faces} {mask:#x}")
        }
        DynamicState::StencilReference { faces, reference } => {
            format!("stencil reference faces {faces} {reference}")
        }
        DynamicState::RasterizerDiscardEnable(value) => format!("rasterizer discard {value}"),
        DynamicState::BlendConstants(values) => format!(
            "blend constants {} {} {} {}",
            values[0], values[1], values[2], values[3]
        ),
        DynamicState::LogicOp(value) => {
            format!("logic op {}", names::logic_op(value).unwrap_or("unknown"))
        }
        DynamicState::LineWidth(value) => format!("line width {value}"),
        DynamicState::ColorWriteEnable { enables } => {
            let written = enables.iter().filter(|enable| **enable != 0).count();
            format!(
                "color write enable {written} of {} attachments",
                enables.len()
            )
        }
        DynamicState::DepthBounds { min, max } => format!("depth bounds {min}..{max}"),
        DynamicState::DepthBias2 {
            constant,
            clamp,
            slope,
            representation,
            exact,
        } => format!(
            "depth bias 2 constant {constant} clamp {clamp} slope {slope} representation {} exact {exact}",
            names::depth_bias_representation(representation).unwrap_or("unknown")
        ),
        DynamicState::AlphaToCoverageEnable(value) => format!("alpha to coverage {value}"),
        DynamicState::ColorBlendEnable { first, masks } => format!(
            "color blend enable from {first}: {}",
            masks
                .iter()
                .map(|mask| if *mask != 0 { "on" } else { "off" })
                .collect::<Vec<_>>()
                .join(" ")
        ),
        DynamicState::ColorBlendEquation { first, equations } => format!(
            "color blend equation from {first}: {} attachments",
            equations.len()
        ),
        DynamicState::LogicOpEnable(value) => format!("logic op enable {value}"),
        DynamicState::PatchControlPoints(value) => format!("patch control points {value}"),
        DynamicState::TessellationDomainOrigin(value) => {
            format!("tessellation domain origin {value}")
        }
        DynamicState::DepthClipEnable(value) => format!("depth clip {value}"),
        DynamicState::DepthClipNegativeOneToOne(value) => {
            format!("depth clip negative one to one {value}")
        }
        DynamicState::LineStipple { factor, pattern } => {
            format!("line stipple factor {factor} pattern {pattern:#06x}")
        }
        DynamicState::SampleLocations {
            samples,
            grid,
            locations,
        } => format!(
            "sample locations {} of {samples} on a {}x{} grid",
            locations.len(),
            grid[0],
            grid[1]
        ),
        DynamicState::RenderingAttachmentLocations(value) => {
            format!("rendering attachment locations {value:?}")
        }
        DynamicState::PolygonMode(value) => format!("polygon mode {value}"),
        DynamicState::RasterizationSamples(value) => format!("rasterization samples {value}"),
        DynamicState::SampleMask { samples, masks } => {
            format!("sample mask for {samples} samples {masks:?}")
        }
        DynamicState::ColorWriteMask { first, masks } => {
            format!("color write mask from {first}: {masks:?}")
        }
        DynamicState::AlphaToOneEnable(value) => format!("alpha to one {value}"),
        DynamicState::VertexInput {
            bindings,
            attributes,
        } => format!(
            "vertex input {} bindings and {} attributes",
            bindings.len(),
            attributes.len()
        ),
        DynamicState::ProvokingVertexMode(value) => format!("provoking vertex mode {value}"),
        DynamicState::LineRasterizationMode(value) => format!("line rasterization mode {value}"),
        DynamicState::LineStippleEnable(value) => format!("line stipple enable {value}"),
        DynamicState::RenderingInputAttachmentIndices {
            color,
            depth,
            stencil,
        } => format!(
            "rendering input attachment indices color {color:?} depth {depth:?} stencil {stencil:?}"
        ),
        DynamicState::DepthClampEnable(value) => format!("depth clamp enable {value}"),
        DynamicState::RasterizationStream(value) => format!("rasterization stream {value}"),
        DynamicState::ConservativeRasterizationMode(value) => {
            format!("conservative rasterization mode {value}")
        }
        DynamicState::ExtraPrimitiveOverestimationSize(value) => {
            format!("extra primitive overestimation size {value}")
        }
        DynamicState::SampleLocationsEnable(value) => format!("sample locations enable {value}"),
        DynamicState::ColorBlendAdvanced { first, states } => format!(
            "color blend advanced from {first}: {} attachments",
            states.len()
        ),
    }
}

fn stencil_line(label: &str, state: &StencilOpState) -> String {
    format!(
        "  {label:<10} fail {} pass {} depth fail {} compare {} mask {:#x}/{:#x} reference {}",
        names::stencil_op(state.fail_op).unwrap_or("unknown"),
        names::stencil_op(state.pass_op).unwrap_or("unknown"),
        names::stencil_op(state.depth_fail_op).unwrap_or("unknown"),
        names::compare_op(state.compare_op).unwrap_or("unknown"),
        state.compare_mask,
        state.write_mask,
        state.reference
    )
}

fn attachment_line(capture: &Capture, attachment: &lampas_frame::EventAttachment) -> String {
    let clear = attachment.clear.summary();
    let resolve = attachment
        .resolve
        .map(|resolve| {
            let mode = attachment
                .resolve_mode
                .map(|mode| names::resolve_mode(mode).unwrap_or("unknown"))
                .unwrap_or("implicit");
            format!(" resolve {} with {mode}", capture.object_label(resolve))
        })
        .unwrap_or_default();
    let format = attachment
        .format
        .map(|format| format!(" {format}"))
        .unwrap_or_default();
    format!(
        "  [{}] {} -> {}{resolve}{format}  {}  layout {}  load {}  store {}  clear {}",
        attachment.index,
        capture.object_label(attachment.view),
        capture.object_label(attachment.image),
        attachment.usage.name(),
        names::image_layout(attachment.layout).unwrap_or("unknown"),
        names::attachment_load_op(attachment.load_op).unwrap_or("unknown"),
        names::attachment_store_op(attachment.store_op).unwrap_or("unknown"),
        clear
    )
}

pub fn draw(capture: &Capture, frame: &Frame, event_id: u32) -> Option<String> {
    let event = frame
        .events
        .iter()
        .find(|event| event.id.raw() == event_id)?;
    let state = event.state.as_ref()?;
    let mut output = String::new();
    let queue = capture
        .queues
        .get(&event.queue)
        .map(|queue| format!("q{}", queue.id))
        .unwrap_or_else(|| format!("q{}", event.queue));
    output.push_str(&format!(
        "event {}  {}  {queue}  submission {}\n",
        event.id.raw(),
        event.kind.name(),
        event.submission
    ));
    output.push_str(&format!("  label      {}\n", event.label));
    output.push_str(&format!(
        "  pipeline   {}\n",
        event
            .pipeline
            .map(|pipeline| capture.object_label(pipeline))
            .unwrap_or_else(|| "<none>".to_owned())
    ));
    output.push_str(&format!(
        "  render     {}x{} at {}, {}\n",
        event.render_area[2], event.render_area[3], event.render_area[0], event.render_area[1]
    ));
    if let Some(depth) = event.depth_target {
        output.push_str(&format!("  depth      {}\n", capture.object_label(depth)));
    }
    if !event.targets.is_empty() {
        output.push_str(&format!(
            "  targets    {}\n",
            event
                .targets
                .iter()
                .map(|target| capture.object_label(*target))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    output.push('\n');
    let pipeline = match event.kind {
        lampas_frame::EventKind::Dispatch => state.compute_pipeline,
        _ => state.pipeline,
    };
    match pipeline
        .and_then(|pipeline| capture.objects.get(pipeline))
        .map(|entry| &entry.object)
    {
        Some(Object::GraphicsPipeline(pipeline)) => {
            output.push_str("pipeline state\n");
            output.push_str(&format!(
                "  stages     {}\n",
                pipeline
                    .stages
                    .iter()
                    .map(|stage| format!(
                        "{}:{} ({})",
                        names::shader_stage(stage.stage),
                        stage.entry_point,
                        capture.object_label(stage.module)
                    ))
                    .collect::<Vec<_>>()
                    .join("  ")
            ));
            output.push_str(&format!(
                "  input      {}  restart {}  patch control points {}\n",
                names::primitive_topology(pipeline.topology).unwrap_or("unknown"),
                pipeline.primitive_restart,
                pipeline.patch_control_points
            ));
            output.push_str(&format!(
                "  raster     {}  cull {}  front {}  line width {}  depth bias {} {} {} ({})\n",
                names::polygon_mode(pipeline.polygon_mode).unwrap_or("unknown"),
                names::cull_mode(pipeline.cull_mode),
                names::front_face(pipeline.front_face).unwrap_or("unknown"),
                pipeline.line_width,
                pipeline.depth_bias[0],
                pipeline.depth_bias[1],
                pipeline.depth_bias[2],
                pipeline.depth_bias_enable
            ));
            output.push_str(&format!(
                "  multisample {} samples  sample shading {}  alpha to coverage {}  alpha to one {}\n",
                pipeline.samples,
                pipeline.sample_shading,
                pipeline.alpha_to_coverage,
                pipeline.alpha_to_one
            ));
            output.push_str(&format!(
                "  depth      test {}  write {}  compare {}  bounds test {}\n",
                pipeline.depth_test,
                pipeline.depth_write,
                names::compare_op(pipeline.depth_compare).unwrap_or("unknown"),
                pipeline.depth_bounds_test
            ));
            output.push_str(&format!("  stencil    test {}\n", pipeline.stencil_test));
            output.push_str(&stencil_line("front", &pipeline.stencil_front));
            output.push('\n');
            output.push_str(&stencil_line("back", &pipeline.stencil_back));
            output.push('\n');
            output.push_str(&format!(
                "  color      {} attachments  blended {:#x}  logic op {} ({})\n",
                pipeline.color_attachments.len(),
                pipeline.blend_attachment_mask(),
                names::logic_op(pipeline.logic_op).unwrap_or("unknown"),
                pipeline.logic_op_enable
            ));
            output.push_str(&format!(
                "  dynamic    {}\n",
                if pipeline.dynamic_states.is_empty() {
                    "<none>".to_owned()
                } else {
                    pipeline
                        .dynamic_states
                        .iter()
                        .map(|state| names::dynamic_state(*state).unwrap_or("unknown"))
                        .collect::<Vec<_>>()
                        .join(" ")
                }
            ));
        }
        Some(Object::ComputePipeline(pipeline)) => {
            output.push_str(&format!(
                "compute pipeline  {}:{} ({})\n",
                names::shader_stage(pipeline.stage.stage),
                pipeline.stage.entry_point,
                capture.object_label(pipeline.stage.module)
            ));
        }
        Some(Object::RayTracingPipeline(pipeline)) => {
            output.push_str("ray tracing pipeline\n");
            for (index, group) in pipeline.groups.iter().enumerate() {
                output.push_str(&format!(
                    "  group {index}  {}  shaders {} {} {} {}\n",
                    names::ray_tracing_shader_group_type(group.kind).unwrap_or("unknown"),
                    group.general,
                    group.closest_hit,
                    group.any_hit,
                    group.intersection
                ));
            }
            output.push_str(&format!(
                "  stages     {}\n",
                pipeline
                    .stages
                    .iter()
                    .map(|stage| format!(
                        "{}:{} ({})",
                        names::shader_stage(stage.stage),
                        stage.entry_point,
                        capture.object_label(stage.module)
                    ))
                    .collect::<Vec<_>>()
                    .join("  ")
            ));
            output.push_str(&format!("  recursion  {}\n", pipeline.max_recursion_depth));
        }
        _ => output.push_str("pipeline   <none>\n"),
    }
    output.push('\n');
    if !state.dynamic.is_empty() {
        output.push_str("dynamic overrides\n");
        for dynamic in state.sorted_dynamic() {
            output.push_str(&format!("  {}\n", dynamic_label(dynamic)));
        }
        output.push('\n');
    }
    output.push_str("input assembly\n");
    let pipeline_bindings = match state
        .pipeline
        .and_then(|pipeline| capture.objects.get(pipeline))
        .map(|entry| &entry.object)
    {
        Some(Object::GraphicsPipeline(pipeline)) => pipeline.vertex_bindings.as_slice(),
        _ => &[],
    };
    for binding in &state.vertex_buffers {
        let stride = binding.stride.or_else(|| {
            pipeline_bindings
                .iter()
                .find(|candidate| candidate.binding == binding.binding)
                .map(|candidate| u64::from(candidate.stride))
        });
        output.push_str(&format!(
            "  vertex {}   {} +{}  stride {}  size {}\n",
            binding.binding,
            capture.object_label(binding.buffer),
            binding.offset,
            stride
                .map(|value| value.to_string())
                .unwrap_or_else(|| "<unknown>".to_owned()),
            binding
                .size
                .map(|value| value.to_string())
                .unwrap_or_else(|| "<rest>".to_owned())
        ));
    }
    if let Some(index) = &state.index_buffer {
        output.push_str(&format!(
            "  index      {} +{}  {}\n",
            capture.object_label(index.buffer),
            index.offset,
            names::index_type(index.index_type).unwrap_or("unknown")
        ));
    }
    for (index, viewport) in state.viewports.iter().enumerate() {
        output.push_str(&format!(
            "  viewport {index}  {} {} {} {}  depth {}..{}\n",
            viewport.x,
            viewport.y,
            viewport.width,
            viewport.height,
            viewport.min_depth,
            viewport.max_depth
        ));
    }
    for (index, scissor) in state.scissors.iter().enumerate() {
        output.push_str(&format!(
            "  scissor {index}   {} {} {} {}\n",
            scissor.offset[0], scissor.offset[1], scissor.extent[0], scissor.extent[1]
        ));
    }
    for range in &state.push_constants {
        output.push_str(&format!(
            "  push constants   stages {} offset {}  {}\n",
            names::shader_stage(range.stages),
            range.offset,
            range
                .data
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        ));
    }
    output.push('\n');
    output.push_str("descriptors\n");
    let bindings = event.descriptors(capture);
    if bindings.is_empty() {
        output.push_str("  <none bound>\n");
    }
    for binding in bindings {
        output.push_str(&format!(
            "  set {} binding {} [{}]  {}\n",
            binding.slot, binding.binding, binding.array_index, binding.label
        ));
    }
    if !event.attachments.is_empty() {
        output.push('\n');
        output.push_str("pass attachments\n");
        for attachment in &event.attachments {
            output.push_str(&attachment_line(capture, attachment));
            output.push('\n');
        }
    }
    Some(output)
}

pub fn event(capture: &Capture, frame: &Frame, event_id: u32) -> Option<String> {
    let event = frame
        .events
        .iter()
        .find(|event| event.id.raw() == event_id)?;
    if event.state.is_some() {
        return draw(capture, frame, event_id);
    }
    let queue = capture
        .queues
        .get(&event.queue)
        .map(|queue| format!("q{}", queue.id))
        .unwrap_or_else(|| format!("q{}", event.queue));
    let mut output = format!(
        "event {}  {}  {queue}  submission {}\n",
        event.id.raw(),
        event.kind.name(),
        event.submission
    );
    output.push_str(&format!("  label      {}\n", event.label));
    if let Some(pipeline) = event.pipeline {
        output.push_str(&format!(
            "  pipeline   {}\n",
            capture.object_label(pipeline)
        ));
    }
    if !event.targets.is_empty() {
        output.push_str(&format!(
            "  targets    {}\n",
            event
                .targets
                .iter()
                .map(|target| capture.object_label(*target))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    if !event.attachments.is_empty() {
        output.push_str("  attachments\n");
        for attachment in &event.attachments {
            output.push_str(&attachment_line(capture, attachment));
            output.push('\n');
        }
    }
    Some(output)
}

pub fn events(capture: &Capture, frame: &Frame, only_draws: bool, limit: Option<usize>) -> String {
    let mut output = String::new();
    let mut shown = 0usize;
    let total = frame
        .events
        .iter()
        .filter(|event| !only_draws || matches!(event.kind, EventKind::Draw | EventKind::Dispatch))
        .count();
    for (position, event) in frame.events.iter().enumerate() {
        if only_draws && !matches!(event.kind, EventKind::Draw | EventKind::Dispatch) {
            continue;
        }
        if let Some(limit) = limit
            && shown >= limit
        {
            output.push_str(&format!(
                "... {} more events\n",
                total.saturating_sub(shown)
            ));
            break;
        }
        let indent = "  ".repeat(event.depth as usize);
        let pipeline = match event.state.as_ref().and_then(|state| match event.kind {
            EventKind::Dispatch => state.compute_pipeline,
            _ => state.pipeline,
        }) {
            Some(pipeline) => format!("  [pipeline {}]", capture.object_label(pipeline)),
            None => String::new(),
        };
        let queue = match capture.queues.get(&event.queue) {
            Some(queue) => format!("q{}", queue.id),
            None => format!("q{}", event.queue),
        };
        let dependency = match event.kind {
            EventKind::Queue => frame
                .queue_of(position)
                .map(|tree| {
                    tree.dependencies
                        .iter()
                        .map(|dependency| {
                            format!(
                                "  [waits q{} semaphore {} value {}]",
                                dependency.producer,
                                capture.object_label(dependency.semaphore),
                                dependency.value
                            )
                        })
                        .collect::<String>()
                })
                .unwrap_or_default(),
            _ => String::new(),
        };
        output.push_str(&format!(
            "{:>5}  {:9}  {:>3}  {:12}  {indent}{}{pipeline}{dependency}\n",
            event.id.raw(),
            queue,
            event.submission,
            event.kind.name(),
            event.label
        ));
        shown += 1;
    }
    if frame.events.is_empty() {
        output.push_str("no events recorded\n");
    }
    output
}

pub fn resources(
    capture: &Capture,
    kind: Option<&str>,
    filter: Option<&BTreeSet<lampas_core::ObjectId>>,
) -> String {
    let mut table = Table::new(&["id", "kind", "name", "content", "layout", "details"]);
    for entry in capture.objects.iter() {
        if let Some(filter) = kind
            && !kind_matches(entry, filter)
        {
            continue;
        }
        if let Some(allowed) = filter
            && !allowed.contains(&entry.id)
        {
            continue;
        }
        let content = capture
            .preferred_content_size(entry.id)
            .map(|bytes| match capture.preferred_content_summary(entry.id) {
                Some(summary) if summary.lossy() => format!(
                    "{} ({} of {} samples)",
                    format_bytes(bytes),
                    summary.samples.stored_samples(),
                    summary.source_samples
                ),
                _ => format_bytes(bytes),
            })
            .unwrap_or_default();
        let layout = layout_summary(capture, entry.id);
        let label = identified(&entry.name, "");
        let label = match (entry.destroyed, label.is_empty()) {
            (true, true) => "(destroyed)".to_owned(),
            (true, false) => format!("{label} (destroyed)"),
            (false, _) => label,
        };
        table.row([
            entry.id.to_string(),
            entry.object.kind().name().to_owned(),
            label,
            content,
            layout,
            detail(capture, entry),
        ]);
    }
    if table.is_empty() {
        return "no resources matched\n".to_owned();
    }
    table.render()
}

pub fn usage(capture: &Capture, frame: &Frame, resource: lampas_core::ObjectId) -> String {
    let mut table = Table::new(&["event", "kind", "access", "label"]);
    for event in &frame.events {
        for edge in &event.edges {
            if edge.resource != resource {
                continue;
            }
            let transition = match (edge.previous_layout, edge.layout) {
                (Some(previous), Some(layout)) => format!(
                    " {} -> {}",
                    names::image_layout(previous).unwrap_or("unknown"),
                    names::image_layout(layout).unwrap_or("unknown")
                ),
                _ => String::new(),
            };
            table.row([
                event.id.to_string(),
                event.kind.name().to_owned(),
                format!("{}{transition}", edge.access.name()),
                event.label.clone(),
            ]);
        }
    }
    let mut output = format!(
        "resource {}  {}\n",
        resource,
        capture.object_label(resource)
    );
    if table.is_empty() {
        output.push_str("no event touches this resource\n");
        return output;
    }
    output.push_str(&table.render());
    output
}

pub fn layout_summary(capture: &Capture, id: lampas_core::ObjectId) -> String {
    let ranges = capture.image_layouts(id);
    let Some(first) = ranges.first() else {
        return String::new();
    };
    let mut layouts: Vec<&str> = ranges
        .iter()
        .filter_map(|range| names::image_layout(range.layout))
        .collect();
    layouts.sort_unstable();
    layouts.dedup();
    match layouts.as_slice() {
        [] => String::new(),
        [layout] if ranges.len() == 1 => (*layout).to_owned(),
        [layout] => format!("{layout} ({} ranges)", ranges.len()),
        _ => {
            let base = names::image_layout(first.layout).unwrap_or("unknown");
            format!("{base} ({} ranges)", ranges.len())
        }
    }
}
pub fn kind_matches(entry: &ObjectEntry, filter: &str) -> bool {
    let filter = filter.to_lowercase();
    let kind = entry.object.kind().name().to_lowercase();
    if kind.contains(&filter) {
        return true;
    }
    match filter.as_str() {
        "image" => matches!(entry.object, Object::Image(_) | Object::ImageView(_)),
        "buffer" => matches!(entry.object, Object::Buffer(_)),
        "shader" => matches!(entry.object, Object::Shader(_)),
        "pipeline" => matches!(
            entry.object,
            Object::GraphicsPipeline(_)
                | Object::ComputePipeline(_)
                | Object::RayTracingPipeline(_)
        ),
        "acceleration" => matches!(entry.object, Object::AccelerationStructure(_)),
        "descriptor" => matches!(
            entry.object,
            Object::DescriptorSet(_) | Object::DescriptorSetLayout(_)
        ),
        "pass" => matches!(entry.object, Object::RenderPass(_)),
        "framebuffer" => matches!(entry.object, Object::Framebuffer(_)),
        "sampler" => matches!(entry.object, Object::Sampler(_)),
        "swapchain" => matches!(entry.object, Object::Swapchain(_)),
        "memory" => matches!(entry.object, Object::Memory(_)),
        "semaphore" => matches!(entry.object, Object::Semaphore(_)),
        _ => false,
    }
}

fn memory_label(capture: &Capture, binding: &MemoryBinding) -> String {
    match binding.memory {
        Some(memory) => match capture.objects.get(memory) {
            Some(entry) => match &entry.object {
                Object::Memory(value) => format!(
                    "{} type {} +{}",
                    format_bytes(value.allocation_size),
                    value.memory_type_index,
                    binding.offset
                ),
                _ => format!("#{} +{}", entry.id, binding.offset),
            },
            None => format!("#{} +{}", memory, binding.offset),
        },
        None => "<unbound>".to_owned(),
    }
}

pub fn detail(capture: &Capture, entry: &ObjectEntry) -> String {
    match &entry.object {
        Object::Buffer(buffer) => format!(
            "{}  usage {}  memory {}",
            format_bytes(buffer.size),
            names::buffer_usage(buffer.usage),
            memory_label(capture, &buffer.memory)
        ),
        Object::BufferView(view) => format!(
            "{}  {}  offset {}  size {}",
            capture.object_label(view.buffer),
            names::format(view.format).unwrap_or("unknown"),
            view.offset,
            format_bytes(view.size)
        ),
        Object::Image(image) => {
            let mut text = format!(
                "{}x{}x{}  {}  {} mips  {} layers  {} samples  {}  {}  memory {}",
                image.extent[0],
                image.extent[1],
                image.extent[2],
                names::format(image.format).unwrap_or("unknown"),
                image.mip_levels,
                image.array_layers,
                image.samples,
                names::image_usage(image.usage),
                names::image_tiling(image.tiling).unwrap_or("unknown"),
                memory_label(capture, &image.memory)
            );
            if let Some(memory) = capture.linear_image(entry.id)
                && let Some(first) = memory.subresources.first()
            {
                text.push_str(&format!(
                    "  linear row pitch {} image pitch {} offset {} size {}",
                    first.row_pitch,
                    first.array_pitch,
                    first.offset,
                    format_bytes(first.size)
                ));
            }
            text
        }
        Object::ImageView(view) => format!(
            "{}  {}  {} base mip {} levels {} layers {}",
            capture.object_label(view.image),
            names::format(view.format).unwrap_or("unknown"),
            names::image_view_type(view.view_type).unwrap_or("unknown"),
            view.base_mip_level,
            view.level_count,
            view.layer_count
        ),
        Object::Sampler(sampler) => format!(
            "{} / {}  address {}/{}/{}  anisotropy {} ({})  compare {} ({})  lod bias {} range {}..{}  border {}  unnormalized {}",
            names::filter(sampler.mag_filter).unwrap_or("unknown"),
            names::filter(sampler.min_filter).unwrap_or("unknown"),
            names::sampler_address_mode(sampler.address_u).unwrap_or("unknown"),
            names::sampler_address_mode(sampler.address_v).unwrap_or("unknown"),
            names::sampler_address_mode(sampler.address_w).unwrap_or("unknown"),
            sampler.anisotropy,
            sampler.anisotropy_enable,
            names::compare_op(sampler.compare).unwrap_or("unknown"),
            sampler.compare_enable,
            sampler.mip_lod_bias,
            sampler.min_lod,
            sampler.max_lod,
            sampler.border_color,
            sampler.unnormalized
        ),
        Object::Shader(shader) => {
            format!(
                "{} SPIR-V words ({} bytes)",
                shader.code.len(),
                shader.code.len() * 4
            )
        }
        Object::GraphicsPipeline(pipeline) => format!(
            "{}  topology {}  cull {}  depth {}/{}/{}",
            stage_summary(pipeline),
            names::primitive_topology(pipeline.topology).unwrap_or("unknown"),
            names::cull_mode(pipeline.cull_mode),
            pipeline.depth_test,
            pipeline.depth_write,
            names::compare_op(pipeline.depth_compare).unwrap_or("unknown")
        ),
        Object::ComputePipeline(pipeline) => format!(
            "{} ({})",
            names::shader_stage(pipeline.stage.stage),
            pipeline.stage.entry_point
        ),
        Object::RayTracingPipeline(pipeline) => format!(
            "{}  {} groups  recursion depth {}",
            names::shader_stage(
                pipeline
                    .stages
                    .iter()
                    .fold(0, |mask, stage| mask | stage.stage)
            ),
            pipeline.groups.len(),
            pipeline.max_recursion_depth
        ),
        Object::AccelerationStructure(structure) => format!(
            "{}  flags 0x{:x}  {}  address 0x{:x}",
            names::acceleration_structure_type(structure.kind).unwrap_or("unknown"),
            structure.flags,
            format_bytes(structure.size),
            structure.device_address
        ),
        Object::RenderPass(pass) => format!(
            "{} attachments, {} subpasses",
            pass.attachments.len(),
            pass.subpasses.len()
        ),
        Object::Framebuffer(framebuffer) => format!(
            "{}x{}  {}",
            framebuffer.extent[0],
            framebuffer.extent[1],
            framebuffer
                .attachments
                .iter()
                .map(|attachment| capture.object_label(*attachment))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Object::DescriptorSetLayout(layout) => format!("{} bindings", layout.bindings.len()),
        Object::PipelineLayout(layout) => {
            let push_constant_bytes: u64 = layout
                .push_constants
                .iter()
                .map(|range| u64::from(range.size))
                .sum();
            format!(
                "{} set layouts, {push_constant_bytes} push constant bytes in {} ranges",
                layout.set_layouts.len(),
                layout.push_constants.len()
            )
        }
        Object::DescriptorSet(set) => format!(
            "layout {}  {} written bindings",
            capture.object_label(set.layout),
            entry.bindings.len()
        ),
        Object::Memory(memory) => format!(
            "{}  type {}",
            format_bytes(memory.allocation_size),
            memory.memory_type_index
        ),
        Object::Semaphore(semaphore) => {
            if semaphore.timeline {
                format!("timeline, initial {}", semaphore.initial_value)
            } else {
                "binary".to_owned()
            }
        }
        Object::Swapchain(swapchain) => format!(
            "{}x{}  {}  {} images  {}",
            swapchain.extent[0],
            swapchain.extent[1],
            names::format(swapchain.format).unwrap_or("unknown"),
            swapchain.image_count,
            names::present_mode(swapchain.present_mode).unwrap_or("unknown")
        ),
        Object::CommandBuffer(command_buffer) => {
            format!("level {}", command_buffer.level)
        }
        Object::CommandPool(command_pool) => format!(
            "queue family {}  flags {:#x}",
            command_pool.queue_family, command_pool.flags
        ),
        Object::QueryPool(query_pool) => format!(
            "{}  {} queries  statistics {:#x}",
            query_pool.kind.name(),
            query_pool.count,
            query_pool.statistics
        ),
        Object::Event(event) => format!("flags {:#x}", event.flags),
        Object::SamplerYcbcrConversion(conversion) => format!(
            "{}  {}  {}  {} chroma offsets",
            names::format(conversion.format).unwrap_or("unknown"),
            names::sampler_ycbcr_model(conversion.model),
            names::sampler_ycbcr_range(conversion.range),
            names::chroma_location(conversion.x_chroma_offset)
        ),
    }
}

fn stage_summary(pipeline: &lampas_model::vulkan::GraphicsPipeline) -> String {
    let stages = pipeline
        .stages
        .iter()
        .map(|stage| format!("{}:{}", names::shader_stage(stage.stage), stage.entry_point))
        .collect::<Vec<_>>()
        .join(" ");
    match (stages.is_empty(), pipeline.links_libraries()) {
        (false, false) => stages,
        (true, false) => "none".to_owned(),
        (false, true) => format!("{stages} + libraries"),
        (true, true) => "libraries".to_owned(),
    }
}

pub fn shader_usage(capture: &Capture, id: lampas_core::ObjectId) -> Vec<String> {
    let mut used = Vec::new();
    for pipeline in capture.objects.iter() {
        match &pipeline.object {
            Object::GraphicsPipeline(graphics) => {
                for stage in &graphics.stages {
                    if stage.module == id {
                        used.push(format!(
                            "{}:{} ({})",
                            names::shader_stage(stage.stage),
                            stage.entry_point,
                            pipeline.id
                        ));
                    }
                }
            }
            Object::ComputePipeline(compute) if compute.stage.module == id => {
                used.push(format!(
                    "{}:{} ({})",
                    names::shader_stage(compute.stage.stage),
                    compute.stage.entry_point,
                    pipeline.id
                ));
            }
            Object::RayTracingPipeline(ray) => {
                for stage in &ray.stages {
                    if stage.module == id {
                        used.push(format!(
                            "{}:{} ({})",
                            names::shader_stage(stage.stage),
                            stage.entry_point,
                            pipeline.id
                        ));
                    }
                }
            }
            _ => {}
        }
    }
    used
}

pub fn shaders(capture: &Capture) -> String {
    let mut table = Table::new(&[
        "id",
        "name",
        "words",
        "entry points",
        "bindings",
        "push constants",
        "used as",
    ]);
    for entry in capture.objects.iter() {
        let Object::Shader(shader) = &entry.object else {
            continue;
        };
        let used = shader_usage(capture, entry.id);
        let (entry_points, bindings, push_constants) = match Reflection::parse(&shader.code) {
            Ok(reflection) => (
                reflection
                    .entry_points
                    .iter()
                    .map(|point| match point.workgroup_size {
                        [x, y, z] if x != 0 || y != 0 || z != 0 => {
                            format!("{}:{}[{}x{}x{}]", point.stage.name(), point.name, x, y, z)
                        }
                        _ => format!("{}:{}", point.stage.name(), point.name),
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
                reflection
                    .bindings
                    .iter()
                    .map(|binding| {
                        format!(
                            "{}:{} {}",
                            binding.group,
                            binding.binding,
                            binding.kind.name()
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" "),
                reflection.push_constant_bytes.to_string(),
            ),
            Err(error) => (format!("unreadable: {error}"), String::new(), String::new()),
        };
        table.row([
            entry.id.to_string(),
            identified(
                &entry.name,
                if entry.destroyed { "(destroyed)" } else { "" },
            ),
            shader.code.len().to_string(),
            entry_points,
            bindings,
            push_constants,
            if used.is_empty() {
                "unused".to_owned()
            } else {
                used.join(", ")
            },
        ]);
    }
    if table.is_empty() {
        return "no shader modules were captured\n".to_owned();
    }
    table.render()
}

pub fn pipelines(capture: &Capture) -> String {
    let mut table = Table::new(&["id", "kind", "stages", "details"]);
    for entry in capture.objects.iter() {
        match &entry.object {
            Object::GraphicsPipeline(pipeline) => {
                let mut details = format!(
                    "topology {}  cull {}  depth {}/{}/{}  blend {}  samples {}",
                    names::primitive_topology(pipeline.topology).unwrap_or("unknown"),
                    names::cull_mode(pipeline.cull_mode),
                    pipeline.depth_test,
                    pipeline.depth_write,
                    names::compare_op(pipeline.depth_compare).unwrap_or("unknown"),
                    pipeline.blend_attachment_mask().count_ones(),
                    pipeline.samples
                );
                if !pipeline.libraries.is_empty() {
                    let libraries = pipeline
                        .libraries
                        .iter()
                        .map(|library| format!("#{library}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    details.push_str(&format!("  libraries {libraries}"));
                }
                if pipeline.library_flags != 0 {
                    details.push_str(&format!("  interfaces 0x{:x}", pipeline.library_flags));
                }
                table.row([
                    entry.id.to_string(),
                    "graphics".to_owned(),
                    stage_summary(pipeline),
                    details,
                ])
            }
            Object::ComputePipeline(pipeline) => table.row([
                entry.id.to_string(),
                "compute".to_owned(),
                format!(
                    "{}:{}",
                    names::shader_stage(pipeline.stage.stage),
                    pipeline.stage.entry_point
                ),
                format!("layout {}", pipeline.layout),
            ]),
            Object::RayTracingPipeline(pipeline) => {
                let stages = pipeline
                    .stages
                    .iter()
                    .map(|stage| {
                        format!("{}:{}", names::shader_stage(stage.stage), stage.entry_point)
                    })
                    .collect::<Vec<_>>()
                    .join(" ");
                let mut details = format!(
                    "layout {}  recursion depth {}  flags 0x{:x}",
                    pipeline.layout, pipeline.max_recursion_depth, pipeline.flags
                );
                if !pipeline.libraries.is_empty() {
                    let libraries = pipeline
                        .libraries
                        .iter()
                        .map(|library| format!("#{library}"))
                        .collect::<Vec<_>>()
                        .join(" ");
                    details.push_str(&format!("  libraries {libraries}"));
                }
                table.row([
                    entry.id.to_string(),
                    "ray tracing".to_owned(),
                    if stages.is_empty() {
                        "libraries".to_owned()
                    } else {
                        stages
                    },
                    details,
                ])
            }
            _ => {}
        }
    }
    if table.is_empty() {
        return "no pipelines were captured\n".to_owned();
    }
    table.render()
}

pub fn submissions(capture: &Capture) -> String {
    let mut table = Table::new(&[
        "sequence",
        "kind",
        "queue",
        "family",
        "command buffers",
        "waits",
        "signals",
    ]);
    for operation in &capture.frame_ops {
        match operation {
            FrameOp::Submit(submission) => table.row([
                submission.sequence.to_string(),
                "submit".to_owned(),
                submission.queue.to_string(),
                queue_family(capture, submission.queue),
                submission
                    .command_buffers
                    .iter()
                    .map(|recording| capture.recording_label(*recording))
                    .collect::<Vec<_>>()
                    .join(", "),
                signals_summary(&submission.waits),
                signals_summary(&submission.signals),
            ]),
            FrameOp::Present(present) => table.row([
                present.sequence.to_string(),
                "present".to_owned(),
                present.queue.to_string(),
                queue_family(capture, present.queue),
                present
                    .swapchains
                    .iter()
                    .map(|entry| {
                        format!(
                            "{} image {}",
                            capture.object_label(entry.swapchain),
                            entry.image_index
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(", "),
                signals_summary(&present.waits),
                format!("frame {}", present.frame_index),
            ]),
            FrameOp::HostEvent(event) => table.row([
                event.sequence.to_string(),
                if event.set {
                    "set event"
                } else {
                    "reset event"
                }
                .to_owned(),
                "host".to_owned(),
                String::new(),
                capture.object_label(event.event),
                String::new(),
                String::new(),
            ]),
            FrameOp::Acquire(_) => {}
        }
    }
    if table.is_empty() {
        return "no submissions were captured\n".to_owned();
    }
    table.render()
}

fn queue_family(capture: &Capture, queue: u32) -> String {
    capture
        .queues
        .get(&queue)
        .map(|info| info.family.to_string())
        .unwrap_or_else(|| "-".to_owned())
}

fn signals_summary(signals: &[lampas_model::vulkan::SemaphoreSignal]) -> String {
    if signals.is_empty() {
        return String::new();
    }
    signals
        .iter()
        .map(|signal| {
            if signal.value == 0 {
                format!("semaphore {}", signal.semaphore)
            } else {
                format!("semaphore {} = {}", signal.semaphore, signal.value)
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

pub fn dump_shaders(
    capture: &Capture,
    directory: &Path,
    force: bool,
) -> Result<usize, crate::Error> {
    std::fs::create_dir_all(directory)?;
    let mut written = 0;
    for entry in capture.objects.iter() {
        let Object::Shader(shader) = &entry.object else {
            continue;
        };
        let mut bytes = Vec::with_capacity(shader.code.len() * 4);
        for word in &shader.code {
            bytes.extend_from_slice(&word.to_le_bytes());
        }
        let path = directory.join(format!("shader-{}.spv", entry.id));
        crate::content::write_file(&path, &bytes, force)?;
        written += 1;
    }
    Ok(written)
}

pub fn issues(frame: &Frame) {
    for warning in &frame.warnings {
        eprintln!("lampas: frame: {warning}");
    }
}

pub struct Validation {
    pub api: &'static str,
    pub chunks: u64,
    pub raw_bytes: u64,
    pub stored_bytes: u64,
    pub compressed_chunks: u64,
    pub ratio: f64,
    pub resources: usize,
    pub content_bytes: u64,
    pub content_resources: usize,
    pub events: Option<usize>,
    pub submissions: usize,
    pub presents: usize,
    pub warnings: usize,
    pub frame_warnings: usize,
    pub categories: Vec<(&'static str, u64)>,
}

impl Validation {
    pub fn of(capture: &Capture, frame: Option<&Frame>) -> Self {
        let stats = capture.stats;
        Self {
            api: stats.api.name(),
            chunks: stats.chunks,
            raw_bytes: stats.stream.raw_bytes,
            stored_bytes: stats.stream.stored_bytes,
            compressed_chunks: stats.stream.compressed_chunks,
            ratio: stats.ratio(),
            resources: capture.objects.len(),
            content_bytes: capture.content_bytes(),
            content_resources: capture.content_count(),
            events: frame.map(|frame| frame.events.len()),
            submissions: capture.submissions().count(),
            presents: capture.presents().count(),
            warnings: capture.warnings.len(),
            frame_warnings: frame.map(|frame| frame.warnings.len()).unwrap_or(0),
            categories: lampas_capture::Category::ALL
                .into_iter()
                .map(|category| (category.name(), stats.category(category)))
                .collect(),
        }
    }

    fn event_text(&self) -> String {
        self.events
            .map(|events| events.to_string())
            .unwrap_or_else(|| "not built (the frame stopped at its command budget)".to_owned())
    }
}

pub fn validate(validation: &Validation, path: &Path) -> String {
    let mut output = String::new();
    output.push_str(&format!("capture {} is valid\n", path.display()));
    output.push_str(&format!(
        "  api             {}\n  chunks          {}\n  payload         {} (ratio {:.1}%)\n  compressed      {} chunks\n  resources       {}\n  content         {} in {} resources\n  events          {}\n  submissions     {} submits, {} presents\n  warnings        {}\n  frame warnings  {}\n",
        validation.api,
        validation.chunks,
        format_bytes(validation.stored_bytes),
        validation.ratio * 100.0,
        validation.compressed_chunks,
        validation.resources,
        format_bytes(validation.content_bytes),
        validation.content_resources,
        validation.event_text(),
        validation.submissions,
        validation.presents,
        validation.warnings,
        validation.frame_warnings
    ));
    let mut table = Table::new(&["category", "chunks"]);
    for (category, chunks) in &validation.categories {
        table.row([(*category).to_owned(), chunks.to_string()]);
    }
    output.push_str(&table.render());
    output
}

#[derive(Clone, Debug)]
pub struct ResourceKey {
    pub id: u32,
    pub kind: &'static str,
    pub name: String,
    pub ordinal: u32,
}

impl ResourceKey {
    pub fn label(&self) -> String {
        if self.name.is_empty() {
            format!("{} #{}", self.kind, self.ordinal)
        } else {
            format!("{} {} (#{})", self.kind, self.name, self.id)
        }
    }
}

pub struct Difference {
    pub submissions: (usize, usize),
    pub events: (usize, usize),
    pub draws: (usize, usize),
    pub dispatches: (usize, usize),
    pub resources: (usize, usize),
    pub shader_bytes: (u64, u64),
    pub content_bytes: (u64, u64),
    pub warnings: (usize, usize),
    pub resources_only_left: Vec<ResourceKey>,
    pub resources_only_right: Vec<ResourceKey>,
}

fn resource_keys(capture: &Capture) -> BTreeMap<(&'static str, String), ResourceKey> {
    let mut ordinals: BTreeMap<&'static str, u32> = BTreeMap::new();
    let mut keys = BTreeMap::new();
    for entry in capture.objects.iter() {
        let kind = entry.object.kind().name();
        let ordinal = ordinals.entry(kind).or_insert(0);
        *ordinal = ordinal.saturating_add(1);
        let identity = if entry.name.is_empty() {
            format!("{kind} #{ordinal}")
        } else {
            format!("{kind} {}", entry.name)
        };
        keys.insert(
            (kind, identity),
            ResourceKey {
                id: entry.id.raw(),
                kind,
                name: entry.name.clone(),
                ordinal: *ordinal,
            },
        );
    }
    keys
}

pub fn difference(
    left: &Capture,
    left_frame: &Frame,
    right: &Capture,
    right_frame: &Frame,
) -> Difference {
    let left_stats = left_frame.stats();
    let right_stats = right_frame.stats();
    let shader_bytes = |capture: &Capture| -> u64 {
        capture
            .objects
            .iter()
            .filter_map(|entry| match &entry.object {
                Object::Shader(shader) => Some((shader.code.len() * 4) as u64),
                _ => None,
            })
            .sum()
    };
    let left_keys = resource_keys(left);
    let right_keys = resource_keys(right);
    Difference {
        submissions: (left.submissions().count(), right.submissions().count()),
        events: (left_stats.events, right_stats.events),
        draws: (left_stats.draws, right_stats.draws),
        dispatches: (left_stats.dispatches, right_stats.dispatches),
        resources: (left.objects.len(), right.objects.len()),
        shader_bytes: (shader_bytes(left), shader_bytes(right)),
        content_bytes: (left.content_bytes(), right.content_bytes()),
        warnings: (left.warnings.len(), right.warnings.len()),
        resources_only_left: only_left(&left_keys, &right_keys),
        resources_only_right: only_left(&right_keys, &left_keys),
    }
}

fn only_left(
    left: &BTreeMap<(&'static str, String), ResourceKey>,
    right: &BTreeMap<(&'static str, String), ResourceKey>,
) -> Vec<ResourceKey> {
    left.iter()
        .filter(|(identity, _)| !right.contains_key(*identity))
        .map(|(_, key)| key.clone())
        .collect()
}

pub fn diff(
    left: &Capture,
    left_path: &Path,
    right: &Capture,
    right_path: &Path,
    difference: &Difference,
) -> String {
    let mut table = Table::new(&["field", "left", "right", "same"]);
    let mut row = |field: &str, left: String, right: String, same: bool| {
        table.row([field.to_owned(), left, right, same.to_string()]);
    };
    row(
        "api",
        left.api.name().to_owned(),
        right.api.name().to_owned(),
        left.api == right.api,
    );
    row(
        "submissions",
        difference.submissions.0.to_string(),
        difference.submissions.1.to_string(),
        difference.submissions.0 == difference.submissions.1,
    );
    row(
        "events",
        difference.events.0.to_string(),
        difference.events.1.to_string(),
        difference.events.0 == difference.events.1,
    );
    row(
        "draws",
        difference.draws.0.to_string(),
        difference.draws.1.to_string(),
        difference.draws.0 == difference.draws.1,
    );
    row(
        "dispatches",
        difference.dispatches.0.to_string(),
        difference.dispatches.1.to_string(),
        difference.dispatches.0 == difference.dispatches.1,
    );
    row(
        "resources",
        difference.resources.0.to_string(),
        difference.resources.1.to_string(),
        difference.resources.0 == difference.resources.1,
    );
    row(
        "shader bytes",
        format_bytes(difference.shader_bytes.0),
        format_bytes(difference.shader_bytes.1),
        difference.shader_bytes.0 == difference.shader_bytes.1,
    );
    row(
        "content bytes",
        format_bytes(difference.content_bytes.0),
        format_bytes(difference.content_bytes.1),
        difference.content_bytes.0 == difference.content_bytes.1,
    );
    row(
        "warnings",
        difference.warnings.0.to_string(),
        difference.warnings.1.to_string(),
        difference.warnings.0 == difference.warnings.1,
    );
    let mut output = format!(
        "left  {}\nright {}\n",
        left_path.display(),
        right_path.display()
    );
    output.push_str(&table.render());
    if !difference.resources_only_left.is_empty() {
        output.push_str("only in left\n");
        for key in &difference.resources_only_left {
            output.push_str(&format!("  {}\n", key.label()));
        }
    }
    if !difference.resources_only_right.is_empty() {
        output.push_str("only in right\n");
        for key in &difference.resources_only_right {
            output.push_str(&format!("  {}\n", key.label()));
        }
    }
    output
}

pub fn timing(capture: &Capture, frame: &Frame) -> String {
    let Some(timing) = lampas_frame::Timing::measure(capture, frame) else {
        return "no query results were captured in this frame\n".to_owned();
    };
    let device = timing
        .device
        .map(|device| device.to_string())
        .unwrap_or_else(|| "<unknown>".to_owned());
    let period = timing
        .period
        .map(|period| format!("{period} ns"))
        .unwrap_or_else(|| "<unknown>".to_owned());
    let valid_bits = timing
        .valid_bits
        .map(|bits| bits.to_string())
        .unwrap_or_else(|| "<unknown>".to_owned());
    let mut output = format!("device {device}  period {period}  valid bits {valid_bits}\n");
    if let Some(offset) = timing.wall_clock_offset_nanoseconds {
        let deviation = timing
            .max_deviation
            .map(|value| format!("{value} ns"))
            .unwrap_or_else(|| "<unknown>".to_owned());
        output.push_str(&format!(
            "clock           device timeline minus cpu timeline {offset} ns, calibrated within {deviation}\n"
        ));
    }
    if timing.spans.is_empty() {
        output.push_str("no timestamp pair formed a measurable span\n");
    } else {
        let total = timing.total_nanoseconds();
        output.push_str("spans start at the earliest timestamp sample of the capture\n");
        let mut table = Table::new(&["event", "pool", "queries", "nanoseconds", "share"]);
        for span in &timing.spans {
            let share = if total > 0.0 {
                span.nanoseconds / total * 100.0
            } else {
                0.0
            };
            table.row([
                format!("{} {}", span.event, span.label),
                span.pool.to_string(),
                format!("{}..{}", span.begin, span.end),
                format!("{:.3}", span.nanoseconds),
                format!("{share:.1}%"),
            ]);
        }
        output.push_str(&table.render());
        output.push_str(&format!("total {total:.3} ns\n"));
    }
    if !timing.points.is_empty() {
        output.push_str("timestamp points\n");
        for point in &timing.points {
            let elapsed = point
                .nanoseconds
                .map(|value| format!("{value:.3} ns after the capture's earliest timestamp sample"))
                .unwrap_or_else(|| "<unavailable>".to_owned());
            output.push_str(&format!(
                "  event {} pool {} query {}: {elapsed}\n",
                point.event, point.pool, point.query
            ));
        }
    }
    if !timing.counters.is_empty() {
        output.push_str("counters\n");
        for counter in &timing.counters {
            let values = counter
                .statistics
                .iter()
                .map(|(name, value)| format!("{name} {value}"))
                .collect::<Vec<_>>()
                .join(", ");
            output.push_str(&format!(
                "  {} {} pool {} query {}: {values}\n",
                counter.event, counter.label, counter.pool, counter.query
            ));
        }
    }
    if !timing.unpaired.is_empty() {
        output.push_str("unpaired timestamps\n");
        for entry in &timing.unpaired {
            output.push_str(&format!(
                "  event {} pool {} query {}\n",
                entry.event, entry.pool, entry.query
            ));
        }
    }
    if !timing.unavailable.is_empty() {
        output.push_str("queries without captured results\n");
        for entry in &timing.unavailable {
            output.push_str(&format!(
                "  event {} pool {} query {}\n",
                entry.event, entry.pool, entry.query
            ));
        }
    }
    output
}

pub fn replay(report: &lampas_replay::Report, output: Option<&Path>) -> String {
    let mut text = String::new();
    text.push_str(&format!("device          {}\n", report.device));
    text.push_str(&format!(
        "image           #{} {}x{} {}\n",
        report.image,
        report.width,
        report.height,
        report.format.name()
    ));
    text.push_str(&format!(
        "replayed        {} submissions, {} command buffers\n",
        report.submissions, report.command_buffers
    ));
    if let Some(comparison) = &report.comparison {
        if comparison.identical {
            text.push_str("comparison      identical\n");
        } else {
            text.push_str(&format!(
                "comparison      {} of {} bytes differ, max delta {}\n",
                comparison.differing_bytes, comparison.total_bytes, comparison.max_difference
            ));
        }
    }
    if let Some(boundary) = report.boundary {
        text.push_str(&format!(
            "boundary        replayed up to event {boundary}\n"
        ));
    }
    let queries = report.queries;
    if queries.verified + queries.mismatched + queries.unavailable > 0 {
        text.push_str(&format!(
            "queries         {} verified, {} unavailable, {} mismatched\n",
            queries.verified, queries.unavailable, queries.mismatched
        ));
    }
    if let Some(path) = output {
        text.push_str(&format!("output          {}\n", path.display()));
    }
    if !report.warnings.is_empty() {
        text.push_str(&format!("warnings        {}\n", report.warnings.len()));
        for warning in &report.warnings {
            text.push_str(&format!("  {warning}\n"));
        }
    }
    text
}
