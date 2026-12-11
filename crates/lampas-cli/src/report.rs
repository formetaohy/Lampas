use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use lampas_frame::{Capture, EventKind, Frame, FrameOp, ObjectEntry};
use lampas_model::vulkan::names;
use lampas_model::vulkan::{DynamicState, MemoryBinding, Object, StencilOpState};
use lampas_shader::Reflection;

use crate::format::{access, bytes, decimal, duration, flag, layout, list, quote, short, span};

fn identified(name: &str, fallback: &str) -> String {
    if name.is_empty() {
        fallback.to_owned()
    } else {
        name.to_owned()
    }
}

fn hex_text(value: &[u8]) -> String {
    value.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn timestamp(seconds: u64) -> String {
    match time::OffsetDateTime::from_unix_timestamp(seconds as i64) {
        Ok(value) => format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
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

fn label(capture: &Capture, id: lampas_core::ObjectId) -> String {
    if id.is_none() {
        return "-".to_owned();
    }
    match capture.objects.name_of(id) {
        Some(name) => quote(name),
        None => format!("#{}", id.raw()),
    }
}

fn state_name(state: DynamicState) -> (&'static str, String) {
    match state {
        DynamicState::CullMode(value) => ("cull", names::cull_mode(value)),
        DynamicState::FrontFace(value) => {
            ("front", names::front_face(value).unwrap_or("?").to_owned())
        }
        DynamicState::PrimitiveTopology(value) => (
            "topology",
            names::primitive_topology(value).unwrap_or("?").to_owned(),
        ),
        DynamicState::PrimitiveRestartEnable(value) => ("restart", flag(value).to_string()),
        DynamicState::DepthTestEnable(value) => ("depthTest", flag(value).to_string()),
        DynamicState::DepthWriteEnable(value) => ("depthWrite", flag(value).to_string()),
        DynamicState::DepthCompareOp(value) => (
            "depthCmp",
            names::compare_op(value).unwrap_or("?").to_owned(),
        ),
        DynamicState::DepthBoundsTestEnable(value) => ("depthBoundsTest", flag(value).to_string()),
        DynamicState::DepthBias {
            constant,
            clamp,
            slope,
        } => (
            "depthBias",
            format!(
                "{},{},{}",
                short(f64::from(constant)),
                short(f64::from(clamp)),
                short(f64::from(slope))
            ),
        ),
        DynamicState::DepthBiasEnable(value) => ("depthBiasOn", flag(value).to_string()),
        DynamicState::StencilTestEnable(value) => ("stencilTest", flag(value).to_string()),
        DynamicState::StencilOp {
            faces,
            fail_op,
            pass_op,
            depth_fail_op,
            compare_op,
        } => (
            "stencilOp",
            format!(
                "{}:{}/{}/{}/{}",
                faces,
                names::stencil_op(fail_op).unwrap_or("?"),
                names::stencil_op(pass_op).unwrap_or("?"),
                names::stencil_op(depth_fail_op).unwrap_or("?"),
                names::compare_op(compare_op).unwrap_or("?")
            ),
        ),
        DynamicState::StencilCompareMask { faces, mask } => {
            ("stencilReadMask", format!("{faces}:{mask:#x}"))
        }
        DynamicState::StencilWriteMask { faces, mask } => {
            ("stencilWriteMask", format!("{faces}:{mask:#x}"))
        }
        DynamicState::StencilReference { faces, reference } => {
            ("stencilRef", format!("{faces}:{reference}"))
        }
        DynamicState::RasterizerDiscardEnable(value) => ("discard", flag(value).to_string()),
        DynamicState::BlendConstants(values) => (
            "blendConst",
            values
                .iter()
                .map(|value| short(f64::from(*value)))
                .collect::<Vec<_>>()
                .join(","),
        ),
        DynamicState::LogicOp(value) => ("logic", names::logic_op(value).unwrap_or("?").to_owned()),
        DynamicState::LineWidth(value) => ("lineWidth", short(f64::from(value))),
        DynamicState::ColorWriteEnable { enables } => (
            "colorWrite",
            enables
                .iter()
                .map(|value| if *value == 0 { '0' } else { '1' })
                .collect(),
        ),
        DynamicState::DepthBounds { min, max } => (
            "depthBounds",
            format!("{},{}", short(f64::from(min)), short(f64::from(max))),
        ),
        DynamicState::DepthBias2 {
            constant,
            clamp,
            slope,
            representation,
            exact,
        } => (
            "depthBias2",
            format!(
                "{},{},{},{},{}",
                short(f64::from(constant)),
                short(f64::from(clamp)),
                short(f64::from(slope)),
                names::depth_bias_representation(representation).unwrap_or("?"),
                flag(exact)
            ),
        ),
        DynamicState::AlphaToCoverageEnable(value) => ("a2c", flag(value).to_string()),
        DynamicState::ColorBlendEnable { first, masks } => (
            "blendEnable",
            format!(
                "{first}:{}",
                masks
                    .iter()
                    .map(|value| if *value == 0 { '0' } else { '1' })
                    .collect::<String>()
            ),
        ),
        DynamicState::ColorBlendEquation { first, equations } => {
            ("blendEq", format!("{first}:{}", equations.len()))
        }
        DynamicState::LogicOpEnable(value) => ("logicOn", flag(value).to_string()),
        DynamicState::PatchControlPoints(value) => ("patch", value.to_string()),
        DynamicState::TessellationDomainOrigin(value) => ("tessOrigin", value.to_string()),
        DynamicState::DepthClipEnable(value) => ("depthClip", flag(value).to_string()),
        DynamicState::DepthClipNegativeOneToOne(value) => ("depthClip01", flag(value).to_string()),
        DynamicState::LineStipple { factor, pattern } => {
            ("lineStipple", format!("{factor},{pattern:#06x}"))
        }
        DynamicState::SampleLocations {
            samples,
            grid,
            locations,
        } => (
            "sampleLocations",
            format!("{}/{samples}@{}x{}", locations.len(), grid[0], grid[1]),
        ),
        DynamicState::RenderingAttachmentLocations(value) => {
            ("attachmentLocations", format!("{value:?}"))
        }
        DynamicState::PolygonMode(value) => ("polygon", value.to_string()),
        DynamicState::RasterizationSamples(value) => ("rasterSamples", value.to_string()),
        DynamicState::SampleMask { samples, masks } => {
            ("sampleMask", format!("{masks:?}/{samples}"))
        }
        DynamicState::ColorWriteMask { first, masks } => {
            ("colorWriteMask", format!("{first}:{masks:?}"))
        }
        DynamicState::AlphaToOneEnable(value) => ("a2o", flag(value).to_string()),
        DynamicState::VertexInput {
            bindings,
            attributes,
        } => (
            "vertexInput",
            format!("{}/{}", bindings.len(), attributes.len()),
        ),
        DynamicState::ProvokingVertexMode(value) => ("provokingVertex", value.to_string()),
        DynamicState::LineRasterizationMode(value) => ("lineRaster", value.to_string()),
        DynamicState::LineStippleEnable(value) => ("lineStippleOn", flag(value).to_string()),
        DynamicState::RenderingInputAttachmentIndices {
            color,
            depth,
            stencil,
        } => (
            "inputAttachmentIndices",
            format!("{color:?}/{depth:?}/{stencil:?}"),
        ),
        DynamicState::DepthClampEnable(value) => ("depthClamp", flag(value).to_string()),
        DynamicState::RasterizationStream(value) => ("rasterStream", value.to_string()),
        DynamicState::ConservativeRasterizationMode(value) => {
            ("conservativeRaster", value.to_string())
        }
        DynamicState::ExtraPrimitiveOverestimationSize(value) => {
            ("overestimation", short(f64::from(value)))
        }
        DynamicState::SampleLocationsEnable(value) => {
            ("sampleLocationsOn", flag(value).to_string())
        }
        DynamicState::ColorBlendAdvanced { first, states } => {
            ("blendAdvanced", format!("{first}:{}", states.len()))
        }
        DynamicState::FragmentShadingRate {
            extent,
            combiner_ops,
        } => (
            "shadingRate",
            format!("{}x{}/{}", extent[0], extent[1], combiner_ops[0]),
        ),
        DynamicState::DiscardRectangle { first, rectangles } => (
            "discardRect",
            format!("{first}:{} {}", rectangles.len(), rect_summary(&rectangles)),
        ),
        DynamicState::DiscardRectangleEnable(value) => ("discardRectOn", flag(value).to_string()),
        DynamicState::DiscardRectangleMode(value) => ("discardRectMode", value.to_string()),
        DynamicState::ExclusiveScissor { first, rectangles } => (
            "exclusiveScissor",
            format!("{first}:{} {}", rectangles.len(), rect_summary(&rectangles)),
        ),
        DynamicState::ExclusiveScissorEnable { first, enables } => (
            "exclusiveScissorOn",
            format!(
                "{first}:{}",
                enables
                    .iter()
                    .map(|enable| flag(*enable != 0).to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        ),
        DynamicState::ViewportWScaling { first, scalings } => (
            "viewportWScaling",
            format!(
                "{first}:{}",
                scalings
                    .iter()
                    .map(|scaling| format!(
                        "{},{}",
                        short(f64::from(scaling.xcoeff)),
                        short(f64::from(scaling.ycoeff))
                    ))
                    .collect::<Vec<_>>()
                    .join(";")
            ),
        ),
        DynamicState::ViewportWScalingEnable(value) => {
            ("viewportWScalingOn", flag(value).to_string())
        }
        DynamicState::CoarseSampleOrder {
            order_type,
            customs,
        } => (
            "coarseSampleOrder",
            format!(
                "{order_type}:{}",
                customs
                    .iter()
                    .map(|custom| format!(
                        "{}@{}x{}",
                        custom.shading_rate,
                        custom.sample_count,
                        custom.locations.len()
                    ))
                    .collect::<Vec<_>>()
                    .join(";")
            ),
        ),
        DynamicState::CoverageModulationTable(table) => (
            "coverageModulationTable",
            format!(
                "{}:{}",
                table.len(),
                table
                    .iter()
                    .map(|value| short(f64::from(*value)))
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        ),
        DynamicState::CoverageModulationMode(value) => ("coverageModulation", value.to_string()),
        DynamicState::CoverageModulationTableEnable(value) => {
            ("coverageModulationTableOn", flag(value).to_string())
        }
        DynamicState::CoverageReductionMode(value) => ("coverageReduction", value.to_string()),
    }
}

fn rect_summary(rectangles: &[lampas_model::vulkan::Rect]) -> String {
    rectangles
        .iter()
        .map(|rectangle| {
            format!(
                "{},{} {}x{}",
                rectangle.offset[0], rectangle.offset[1], rectangle.extent[0], rectangle.extent[1]
            )
        })
        .collect::<Vec<_>>()
        .join(";")
}

pub fn dynamic_label(state: DynamicState) -> String {
    let (name, value) = state_name(state);
    format!("{name}={value}")
}

pub fn summary(capture: &Capture, path: &Path, frame: &Frame) -> String {
    let stats = frame.stats();
    let mut out = String::new();
    let mut fact = |key: &str, value: String| {
        out.push_str(key);
        out.push(' ');
        out.push_str(&value);
        out.push('\n');
    };
    fact("file", path.display().to_string());
    fact(
        "size",
        format!("{} chunks={}", bytes(capture.file_bytes), capture.chunks),
    );
    fact("api", capture.api.name().to_owned());
    if let Some(info) = &capture.info {
        fact("tool", format!("lampas {}", info.tool_version));
        fact("created", timestamp(info.started_unix_seconds));
        fact(
            "app",
            format!(
                "{} {}",
                quote(&identified(&info.app_name, "-")),
                info.app_version
            ),
        );
        if !info.engine_name.is_empty() {
            fact(
                "engine",
                format!("{} {}", quote(&info.engine_name), info.engine_version),
            );
        }
        if !info.executable.is_empty() {
            fact("exe", quote(&info.executable));
        }
        fact("pid", info.process_id.to_string());
    }
    if let Some(instance) = &capture.instance {
        fact("apiRequested", api_version(instance.api_version));
        fact(
            "extensions",
            format!(
                "instance={} device={}",
                instance.enabled_extensions.len(),
                capture
                    .devices
                    .first()
                    .map(|device| device.enabled_extensions.len())
                    .unwrap_or(0)
            ),
        );
    }
    for device in &capture.physical_devices {
        let mut gpu = format!(
            "{} {} {} driver={}",
            quote(&identified(&device.name, "-")),
            names::physical_device_type(device.device_type).unwrap_or("?"),
            api_version(device.api_version),
            device.driver_version
        );
        if device.device_uuid != [0; 16] {
            gpu.push_str(&format!(" uuid={}", hex_text(&device.device_uuid)));
        }
        fact("gpu", gpu);
        if !device.memory_heaps.is_empty() {
            let memory: u64 = device.memory_heaps.iter().map(|heap| heap.size).sum();
            fact(
                "vram",
                format!(
                    "{} heaps={} types={}",
                    bytes(memory),
                    device.memory_heaps.len(),
                    device.memory_types.len()
                ),
            );
        }
        for family in &device.queue_families {
            fact(
                "queueFamily",
                format!(
                    "{} queues={} {} bits={}",
                    family.index,
                    family.queue_count,
                    names::queue_flag(family.flags),
                    family.timestamp_valid_bits
                ),
            );
        }
    }
    let logical = capture.devices.len() > 1;
    for (device_index, device) in capture.devices.iter().enumerate() {
        let prefix = if logical {
            format!("d{device_index} ")
        } else {
            String::new()
        };
        for family in &device.queue_families {
            fact(
                "family",
                format!(
                    "{prefix}{} queues={} {}",
                    family.index,
                    family.queue_count(),
                    names::queue_flag(family.flags)
                ),
            );
        }
        fact(
            "features",
            format!(
                "{prefix}blocks={} values={} enabled={}",
                device.enabled_features.len(),
                device
                    .enabled_features
                    .iter()
                    .map(|block| block.values.len())
                    .sum::<usize>(),
                device
                    .enabled_features
                    .iter()
                    .map(|block| block.enabled().count())
                    .sum::<usize>()
            ),
        );
    }
    for queue in capture.queues.values() {
        fact(
            "queue",
            format!(
                "{} device={} family={} index={}",
                queue.id, queue.device, queue.family, queue.index
            ),
        );
    }
    let mut indices = capture.frames.clone();
    indices.dedup();
    fact(
        if indices.len() == 1 {
            "frame"
        } else {
            "frames"
        },
        match indices.as_slice() {
            [] => "-".to_owned(),
            [single] => single.to_string(),
            [first, ..] => format!(
                "{}..{}",
                first,
                indices.last().expect("more than one frame index")
            ),
        },
    );
    fact(
        "events",
        format!(
            "{} draw={} dispatch={} copy={} clear={} pass={} barrier={} query={} marker={}",
            stats.events,
            stats.draws,
            stats.dispatches,
            stats.copies,
            stats.clears,
            stats.passes,
            stats.barriers,
            stats.queries,
            stats.markers
        ),
    );
    let mut counts: BTreeMap<&'static str, usize> = BTreeMap::new();
    for entry in capture.objects.iter() {
        *counts.entry(entry.object.kind().name()).or_insert(0) += 1;
    }
    fact(
        "objects",
        format!(
            "{} {}",
            capture.objects.len(),
            counts
                .iter()
                .map(|(kind, count)| format!("{}={count}", kind.replace(' ', "_")))
                .collect::<Vec<_>>()
                .join(" ")
        ),
    );
    let shader_bytes: usize = capture
        .objects
        .iter()
        .filter_map(|entry| match &entry.object {
            Object::Shader(shader) => Some(shader.code.len() * 4),
            _ => None,
        })
        .sum();
    fact(
        "shaders",
        format!(
            "{} {}",
            capture.objects.count_of(lampas_core::ObjectKind::Shader),
            bytes(shader_bytes as u64)
        ),
    );
    fact(
        "content",
        format!(
            "{} start={} end={} size={}",
            capture.content_count(),
            capture.content_stage_count(lampas_model::vulkan::ContentStage::Start),
            capture.content_stage_count(lampas_model::vulkan::ContentStage::End),
            bytes(capture.content_bytes())
        ),
    );
    let lossy = capture.lossy_content(frame.frame);
    if !lossy.is_empty() {
        fact("fidelity", lossy_summary(&lossy));
    }
    if !capture.acceleration_builds.is_empty() {
        let builds: usize = capture.acceleration_builds.values().map(Vec::len).sum();
        fact(
            "acceleration",
            format!(
                "structures={} builds={builds}",
                capture.acceleration_builds.len()
            ),
        );
    }
    if !capture.descriptor_buffer_sets.is_empty() {
        let layouts: BTreeSet<u32> = capture
            .descriptor_buffer_sets
            .keys()
            .map(|(_, _, layout, _)| layout.raw())
            .collect();
        let buffers: BTreeSet<u32> = capture
            .descriptor_buffer_sets
            .keys()
            .map(|(buffer, _, _, _)| buffer.raw())
            .collect();
        fact(
            "descriptorBuffers",
            format!(
                "buffers={} layouts={} sets={}",
                buffers.len(),
                layouts.len(),
                capture.descriptor_buffer_sets.len()
            ),
        );
    }
    if let Some(overhead) = capture.overhead {
        fact(
            "overhead",
            format!(
                "session={} content={} snapshots={} read={} commands={} record={}",
                duration(overhead.session_nanos),
                duration(overhead.content_nanos),
                overhead.content_snapshots,
                bytes(overhead.readback_bytes),
                overhead.record_commands,
                duration(overhead.record_nanos)
            ),
        );
        fact(
            "overheadSegments",
            format!(
                "drain={} gate={} join={} finalize={}",
                duration(overhead.drain_nanos),
                duration(overhead.gate_nanos),
                duration(overhead.join_nanos),
                duration(overhead.finalize_nanos)
            ),
        );
        fact(
            "overheadCopies",
            format!(
                "copied={} of={} stitched={}",
                bytes(overhead.copied_bytes),
                bytes(overhead.copy_full_bytes),
                bytes(overhead.stitch_bytes)
            ),
        );
    }
    let submissions = capture
        .frame_ops_for(frame.frame)
        .filter(|operation| matches!(operation, FrameOp::Submit(_)))
        .count();
    let presents = capture
        .frame_ops_for(frame.frame)
        .filter(|operation| matches!(operation, FrameOp::Present(_)))
        .count();
    fact("submits", format!("{submissions} presents={presents}"));
    fact("warnings", capture.warnings.len().to_string());
    for warning in &capture.warnings {
        fact("w", quote(warning));
    }
    out
}

pub fn lossy_summary(lossy: &[lampas_frame::LossyContent]) -> String {
    lossy
        .iter()
        .map(|entry| {
            format!(
                "{} {} {}",
                entry.resource.raw(),
                entry.stage,
                entry.samples.describe(entry.source_samples)
            )
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn pixel_name(format: lampas_image::PixelFormat) -> String {
    format.name().trim_start_matches("VK_FORMAT_").to_owned()
}

fn clear_text(clear: lampas_image::ClearValue) -> String {
    use lampas_image::ClearValue;
    match clear {
        ClearValue::Float(value) => format!(
            "{},{},{},{}",
            short(f64::from(value[0])),
            short(f64::from(value[1])),
            short(f64::from(value[2])),
            short(f64::from(value[3]))
        ),
        ClearValue::Uint(value) => {
            format!("{},{},{},{}", value[0], value[1], value[2], value[3])
        }
        ClearValue::Sint(value) => {
            format!("{},{},{},{}", value[0], value[1], value[2], value[3])
        }
        ClearValue::DepthStencil { depth, stencil } => {
            format!("d={},s={stencil}", short(f64::from(depth)))
        }
    }
}

fn stencil_line(face: &str, state: &StencilOpState) -> String {
    format!(
        "{face}=fail:{},pass:{},zfail:{},cmp:{},read:{:#x},write:{:#x},ref:{}",
        names::stencil_op(state.fail_op).unwrap_or("?"),
        names::stencil_op(state.pass_op).unwrap_or("?"),
        names::stencil_op(state.depth_fail_op).unwrap_or("?"),
        names::compare_op(state.compare_op).unwrap_or("?"),
        state.compare_mask,
        state.write_mask,
        state.reference
    )
}

fn attachment_line(capture: &Capture, attachment: &lampas_frame::EventAttachment) -> String {
    let usage = attachment.usage.name();
    let rate = attachment
        .usage
        .contains(lampas_frame::AttachmentUsage::SHADING_RATE)
        || attachment
            .usage
            .contains(lampas_frame::AttachmentUsage::DENSITY_MAP);
    let mut text = if rate {
        format!(
            "attach {} {} view={} image={} layout={}",
            attachment.index,
            if usage.is_empty() { "-" } else { &usage },
            label(capture, attachment.view),
            label(capture, attachment.image),
            names::image_layout(attachment.layout).unwrap_or("?")
        )
    } else {
        format!(
            "attach {} {} view={} image={} layout={} load={} store={} clear={}",
            attachment.index,
            if usage.is_empty() { "-" } else { &usage },
            label(capture, attachment.view),
            label(capture, attachment.image),
            names::image_layout(attachment.layout).unwrap_or("?"),
            names::attachment_load_op(attachment.load_op).unwrap_or("?"),
            names::attachment_store_op(attachment.store_op).unwrap_or("?"),
            clear_text(attachment.clear)
        )
    };
    if let Some(resolve) = attachment.resolve {
        text.push_str(&format!(
            " resolve={} mode={}",
            label(capture, resolve),
            attachment
                .resolve_mode
                .map(|mode| names::resolve_mode(mode).unwrap_or("?"))
                .unwrap_or("implicit")
        ));
    }
    if let Some(format) = attachment.format {
        text.push_str(&format!(" format={}", pixel_name(format)));
    }
    text
}

fn queue_text(capture: &Capture, queue: u32) -> String {
    if queue == lampas_frame::HOST_QUEUE {
        return "host".to_owned();
    }
    match capture.queues.get(&queue) {
        Some(info) => format!("q{}", info.id),
        None => format!("q{queue}"),
    }
}

fn state_source(source: lampas_frame::StateSource) -> &'static str {
    match source {
        lampas_frame::StateSource::Absent => "absent",
        lampas_frame::StateSource::Static => "static",
        lampas_frame::StateSource::Dynamic => "dynamic",
    }
}

pub fn event(capture: &Capture, frame: &Frame, event_id: u32) -> Option<String> {
    let position = frame
        .events
        .iter()
        .position(|event| event.id.raw() == event_id)?;
    let event = &frame.events[position];
    let mut out = String::new();
    let kind = event.kind.name();
    let queue = queue_text(capture, event.queue);
    let mut line = format!(
        "event {} {kind} {queue} submit={} cmdEnd={}",
        event.id.raw(),
        event.submission,
        event.command_end
    );
    if let Some(pipeline) = event.pipeline {
        line.push_str(&format!(" p={}", label(capture, pipeline)));
    }
    if event.in_secondary {
        line.push_str(" secondary=1");
    }
    line.push(' ');
    line.push_str(&quote(&event.label));
    out.push_str(&line);
    out.push('\n');
    if event.kind == EventKind::Queue
        && let Some(tree) = frame.queue_of(position)
    {
        for dependency in &tree.dependencies {
            out.push_str(&format!(
                "dep q{} sem={} value={} stage={:#x}\n",
                dependency.producer,
                label(capture, dependency.semaphore),
                dependency.value,
                dependency.wait_stage
            ));
        }
    }
    let render = event.render_area;
    if render[2] != 0 || render[3] != 0 {
        out.push_str(&format!(
            "render x={} y={} w={} h={}\n",
            render[0], render[1], render[2], render[3]
        ));
    }
    if event.view_mask != 0 || event.layer_count > 1 {
        out.push_str(&format!(
            "multiview mask={:#x} layers={}\n",
            event.view_mask,
            event.layer_count.max(1)
        ));
    }
    if event.attachments.is_empty() && !event.targets.is_empty() {
        out.push_str(&format!(
            "targets {}\n",
            event
                .targets
                .iter()
                .map(|id| label(capture, *id))
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    if event.attachments.is_empty()
        && let Some(depth) = event.depth_target
    {
        out.push_str(&format!("depth {}\n", label(capture, depth)));
    }
    for attachment in &event.attachments {
        out.push_str(&attachment_line(capture, attachment));
        out.push('\n');
    }
    let Some(state) = event.state.as_ref() else {
        return Some(out);
    };
    let pipeline = event.pipeline;
    match pipeline
        .and_then(|pipeline| capture.objects.get(pipeline))
        .map(|entry| &entry.object)
    {
        Some(Object::GraphicsPipeline(pipeline)) => {
            let stages = pipeline
                .stages
                .iter()
                .map(|stage| {
                    format!(
                        "{}:{}@{}",
                        names::shader_stage(stage.stage),
                        stage.entry_point,
                        stage.module.raw()
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            let stages = if stages.is_empty() {
                "-".to_owned()
            } else {
                stages
            };
            out.push_str(&format!(
                "pipeline {} graphics stages={stages} topology={} restart={} patch={} layout={}\n",
                label(
                    capture,
                    state.pipeline.unwrap_or(lampas_core::ObjectId::NONE)
                ),
                names::primitive_topology(pipeline.topology).unwrap_or("?"),
                flag(pipeline.primitive_restart),
                pipeline.patch_control_points,
                label(capture, pipeline.layout)
            ));
            out.push_str(&format!(
                "raster polygon={} cull={} front={} line={} bias={},{},{} biasOn={} discard={} clip={}\n",
                names::polygon_mode(pipeline.polygon_mode).unwrap_or("?"),
                names::cull_mode(pipeline.cull_mode),
                names::front_face(pipeline.front_face).unwrap_or("?"),
                short(f64::from(pipeline.line_width)),
                short(f64::from(pipeline.depth_bias[0])),
                short(f64::from(pipeline.depth_bias[1])),
                short(f64::from(pipeline.depth_bias[2])),
                flag(pipeline.depth_bias_enable),
                flag(pipeline.rasterizer_discard),
                flag(pipeline.depth_clamp)
            ));
            out.push_str(&format!(
                "msaa samples={} shading={} a2c={} a2o={}\n",
                pipeline.samples,
                flag(pipeline.sample_shading),
                flag(pipeline.alpha_to_coverage),
                flag(pipeline.alpha_to_one)
            ));
            out.push_str(&format!(
                "depth test={} write={} cmp={} bounds={}\n",
                flag(pipeline.depth_test),
                flag(pipeline.depth_write),
                names::compare_op(pipeline.depth_compare).unwrap_or("?"),
                flag(pipeline.depth_bounds_test)
            ));
            out.push_str(&format!(
                "stencil test={} {} {}\n",
                flag(pipeline.stencil_test),
                stencil_line("front", &pipeline.stencil_front),
                stencil_line("back", &pipeline.stencil_back)
            ));
            out.push_str(&format!(
                "blend attachments={} mask={:#x} logic={} logicOn={}\n",
                pipeline.color_attachments.len(),
                pipeline.blend_attachment_mask(),
                names::logic_op(pipeline.logic_op).unwrap_or("?"),
                flag(pipeline.logic_op_enable)
            ));
            for line in pipeline_static_lines(pipeline) {
                out.push_str(&line);
                out.push('\n');
            }
            out.push_str(&format!(
                "dynamic {}\n",
                if pipeline.dynamic_states.is_empty() {
                    "-".to_owned()
                } else {
                    pipeline
                        .dynamic_states
                        .iter()
                        .map(|state| {
                            names::dynamic_state(*state)
                                .unwrap_or("?")
                                .trim_end_matches("_EXT")
                                .trim_end_matches("_KHR")
                        })
                        .collect::<Vec<_>>()
                        .join(",")
                }
            ));
        }
        Some(Object::ComputePipeline(pipeline)) => {
            out.push_str(&format!(
                "pipeline {} compute stage={}:{}@{} layout={}\n",
                label(
                    capture,
                    event.pipeline.unwrap_or(lampas_core::ObjectId::NONE)
                ),
                names::shader_stage(pipeline.stage.stage),
                pipeline.stage.entry_point,
                pipeline.stage.module.raw(),
                label(capture, pipeline.layout)
            ));
        }
        Some(Object::RayTracingPipeline(pipeline)) => {
            let stages = pipeline
                .stages
                .iter()
                .map(|stage| {
                    format!(
                        "{}:{}@{}",
                        names::shader_stage(stage.stage),
                        stage.entry_point,
                        stage.module.raw()
                    )
                })
                .collect::<Vec<_>>()
                .join(",");
            out.push_str(&format!(
                "pipeline {} rt stages={stages} groups={} layout={} recursion={} flags={:#x}\n",
                label(
                    capture,
                    event.pipeline.unwrap_or(lampas_core::ObjectId::NONE)
                ),
                pipeline.groups.len(),
                label(capture, pipeline.layout),
                pipeline.max_recursion_depth,
                pipeline.flags
            ));
        }
        _ => out.push_str("pipeline -\n"),
    }
    if !state.dynamic.is_empty() {
        out.push_str("override ");
        out.push_str(
            &state
                .sorted_dynamic()
                .into_iter()
                .map(dynamic_label)
                .collect::<Vec<_>>()
                .join(" "),
        );
        out.push('\n');
    }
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
        out.push_str(&format!(
            "vertex {} buffer={} offset={} stride={} size={}\n",
            binding.binding,
            label(capture, binding.buffer),
            binding.offset,
            stride
                .map(|value| value.to_string())
                .unwrap_or_else(|| "?".to_owned()),
            binding
                .size
                .map(|value| value.to_string())
                .unwrap_or_else(|| "rest".to_owned())
        ));
    }
    if let Some(index) = &state.index_buffer {
        out.push_str(&format!(
            "index buffer={} offset={} type={} size={}\n",
            label(capture, index.buffer),
            index.offset,
            names::index_type(index.index_type).unwrap_or("?"),
            index
                .size
                .map(|value| value.to_string())
                .unwrap_or_else(|| "rest".to_owned())
        ));
    }
    if let Some(Object::GraphicsPipeline(pipeline)) = state
        .pipeline
        .and_then(|pipeline| capture.objects.get(pipeline))
        .map(|entry| &entry.object)
    {
        for attribute in &pipeline.vertex_attributes {
            let binding = pipeline
                .vertex_bindings
                .iter()
                .find(|candidate| candidate.binding == attribute.binding);
            out.push_str(&format!(
                "vertexInput {} binding={} format={} offset={} stride={} rate={} divisor={}\n",
                attribute.location,
                attribute.binding,
                names::format(attribute.format).unwrap_or("?"),
                attribute.offset,
                binding
                    .map(|binding| binding.stride.to_string())
                    .unwrap_or_else(|| "?".to_owned()),
                binding
                    .and_then(|binding| names::vertex_input_rate(binding.input_rate))
                    .unwrap_or("?"),
                binding.map(|binding| binding.divisor).unwrap_or(0)
            ));
        }
    }
    out.push_str(&format!(
        "viewState viewport={} scissor={}\n",
        state_source(state.viewport_source),
        state_source(state.scissor_source)
    ));
    for (index, viewport) in state.viewports.iter().enumerate() {
        out.push_str(&format!(
            "viewport {index} {},{},{},{} depth={},{}\n",
            short(f64::from(viewport.x)),
            short(f64::from(viewport.y)),
            short(f64::from(viewport.width)),
            short(f64::from(viewport.height)),
            short(f64::from(viewport.min_depth)),
            short(f64::from(viewport.max_depth))
        ));
    }
    for (index, scissor) in state.scissors.iter().enumerate() {
        out.push_str(&format!(
            "scissor {index} {},{},{},{}\n",
            scissor.offset[0], scissor.offset[1], scissor.extent[0], scissor.extent[1]
        ));
    }
    for range in &state.push_constants {
        out.push_str(&format!(
            "pc stages={} offset={} data={}\n",
            names::shader_stage(range.stages),
            range.offset,
            range
                .data
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        ));
    }
    if state.shader_objects.is_empty() {
        out.push_str("shaders -\n");
    } else {
        out.push_str(&format!(
            "shaders {}\n",
            state
                .shader_objects
                .iter()
                .map(|(stage, shader)| format!(
                    "{}:{}",
                    names::shader_stage(*stage),
                    label(capture, *shader)
                ))
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    let bindings = event.descriptors(capture);
    if bindings.is_empty() {
        out.push_str("ds -\n");
    }
    for binding in bindings {
        let target = match binding.resource {
            Some(resource) => {
                let mut text = label(capture, resource);
                if binding.offset != 0 {
                    text.push_str(&format!("+{}", binding.offset));
                }
                if let Some(size) = binding.size {
                    text.push_str(&format!(" size={size}"));
                }
                text
            }
            None => binding.label.clone(),
        };
        out.push_str(&format!(
            "ds {}:{}[{}] {target}\n",
            binding.slot, binding.binding, binding.array_index
        ));
    }
    if let Some(query) = &event.query {
        out.push_str(&format!(
            "query pool={} id={} phase={:?} label={}\n",
            label(capture, query.pool),
            query.query,
            query.phase,
            quote(&query.label())
        ));
    }
    Some(out)
}

pub fn events(capture: &Capture, frame: &Frame, only_draws: bool, limit: Option<usize>) -> String {
    let mut out = String::new();
    out.push_str("event depth kind queue submit [p=] [dep=] label\n");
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
            out.push_str(&format!("more {}\n", total.saturating_sub(shown)));
            break;
        }
        let mut line = format!(
            "{} {} {} {} {}",
            event.id.raw(),
            event.depth,
            event.kind.name(),
            queue_text(capture, event.queue),
            event.submission
        );
        let pipeline = event.pipeline.map(|pipeline| label(capture, pipeline));
        if let Some(pipeline) = pipeline {
            line.push_str(&format!(" p={pipeline}"));
        }
        if event.kind == EventKind::Queue
            && let Some(tree) = frame.queue_of(position)
            && !tree.dependencies.is_empty()
        {
            line.push_str(" dep=");
            line.push_str(
                &tree
                    .dependencies
                    .iter()
                    .map(|dependency| {
                        format!(
                            "q{}:{}:{}",
                            dependency.producer,
                            dependency.semaphore.raw(),
                            dependency.value
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(","),
            );
        }
        line.push(' ');
        line.push_str(&quote(&event.label));
        out.push_str(&line);
        out.push('\n');
        shown += 1;
    }
    if frame.events.is_empty() {
        out.push_str("events 0\n");
    }
    out
}

pub fn resources(
    capture: &Capture,
    frame: u32,
    kind: Option<&str>,
    filter: Option<&BTreeSet<lampas_core::ObjectId>>,
) -> String {
    let mut out = String::from("id kind label detail\n");
    let mut rows = 0usize;
    for entry in capture.objects.iter() {
        if let Some(kind) = kind
            && !kind_matches(entry, kind)
        {
            continue;
        }
        if let Some(allowed) = filter
            && !allowed.contains(&entry.id)
        {
            continue;
        }
        let name = if entry.name.is_empty() {
            "-".to_owned()
        } else {
            quote(&entry.name)
        };
        let state = if entry.destroyed { " destroyed" } else { "" };
        out.push_str(&format!(
            "{} {} {}{} {}\n",
            entry.id.raw(),
            entry.object.kind().name().replace(' ', "_"),
            name,
            state,
            detail(capture, frame, entry)
        ));
        rows += 1;
    }
    if rows == 0 {
        out.push_str("resources 0\n");
    }
    out
}

pub fn usage(capture: &Capture, frame: &Frame, resource: lampas_core::ObjectId) -> String {
    let mut out = format!(
        "resource {} {} {}\n",
        resource.raw(),
        match capture.objects.get(resource) {
            Some(entry) => entry.object.kind().name().replace(' ', "_"),
            None => "-".to_owned(),
        },
        capture
            .objects
            .name_of(resource)
            .map(quote)
            .unwrap_or_else(|| "-".to_owned())
    );
    out.push_str("event kind access span layout label\n");
    let mut rows = 0usize;
    for event in &frame.events {
        for edge in &event.edges {
            if edge.resource != resource {
                continue;
            }
            out.push_str(&format!(
                "{} {} {} {} {} {}\n",
                event.id.raw(),
                event.kind.name(),
                access(edge.access),
                span(edge.span),
                layout(None, None),
                quote(&event.label)
            ));
            rows += 1;
        }
        for point in &event.syncs {
            if point.resource != resource {
                continue;
            }
            let (previous, next) = match point.transition {
                Some(transition) => (Some(transition.previous), Some(transition.next)),
                None => (None, None),
            };
            out.push_str(&format!(
                "{} {} S {} {} {}\n",
                event.id.raw(),
                event.kind.name(),
                span(point.span),
                layout(previous, next),
                quote(&event.label)
            ));
            rows += 1;
        }
    }
    if rows == 0 {
        out.push_str("uses 0\n");
    }
    out
}

pub fn layout_summary(capture: &Capture, id: lampas_core::ObjectId) -> String {
    let ranges = capture.image_layouts(id);
    let Some(first) = ranges.first() else {
        return "-".to_owned();
    };
    let mut layouts: Vec<&str> = ranges
        .iter()
        .filter_map(|range| names::image_layout(range.layout))
        .collect();
    layouts.sort_unstable();
    layouts.dedup();
    match layouts.as_slice() {
        [] => "-".to_owned(),
        [single] if ranges.len() == 1 => (*single).to_owned(),
        [single] => format!("{single}[{}]", ranges.len()),
        _ => format!(
            "{}[{}]",
            names::image_layout(first.layout).unwrap_or("?"),
            ranges.len()
        ),
    }
}

fn sparse_aspect_name(mask: u32) -> String {
    let mut parts = Vec::new();
    for (bit, name) in [
        (1u32, "color"),
        (2, "depth"),
        (4, "stencil"),
        (8, "metadata"),
        (16, "plane0"),
        (32, "plane1"),
        (64, "plane2"),
    ] {
        if mask & bit != 0 {
            parts.push(name);
        }
    }
    match parts.is_empty() {
        true => format!("{mask:#x}"),
        false => parts.join("+"),
    }
}

fn sparse_image_detail(memory: &lampas_model::vulkan::SparseImageMemory) -> String {
    let mut text = format!(" sparseBlock={}", bytes(memory.block_bytes));
    for aspect in &memory.aspects {
        let name = sparse_aspect_name(aspect.aspect);
        text.push_str(&format!(
            " {name}Block={}x{}x{}@{} mipTail={}..{}",
            aspect.granularity[0],
            aspect.granularity[1],
            aspect.granularity[2],
            bytes(memory.block_bytes),
            aspect.mip_tail_first_lod,
            bytes(aspect.mip_tail_size)
        ));
    }
    text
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
                    "{}@type{}+{}",
                    bytes(value.allocation_size),
                    value.memory_type_index,
                    binding.offset
                ),
                _ => format!("{}+{}", memory.raw(), binding.offset),
            },
            None => format!("{}+{}", memory.raw(), binding.offset),
        },
        None => "-".to_owned(),
    }
}

pub fn detail(capture: &Capture, frame: u32, entry: &ObjectEntry) -> String {
    match &entry.object {
        Object::Buffer(buffer) => {
            let mut text = format!(
                "size={} usage={} mem={}",
                bytes(buffer.size),
                names::buffer_usage(buffer.usage),
                memory_label(capture, &buffer.memory)
            );
            if let Some(memory) = capture.sparse_buffers.get(&entry.id) {
                text.push_str(&format!(" sparsePage={}", bytes(memory.block_bytes)));
            }
            text
        }
        Object::BufferView(view) => format!(
            "buffer={} format={} offset={} size={}",
            label(capture, view.buffer),
            names::format(view.format).unwrap_or("?"),
            view.offset,
            bytes(view.size)
        ),
        Object::Image(image) => {
            let mut text = format!(
                "size={}x{}x{} format={} mips={} layers={} samples={} usage={} tiling={} layout={} content={} mem={}",
                image.extent[0],
                image.extent[1],
                image.extent[2],
                names::format(image.format).unwrap_or("?"),
                image.mip_levels,
                image.array_layers,
                image.samples,
                names::image_usage(image.usage),
                names::image_tiling(image.tiling).unwrap_or("?"),
                layout_summary(capture, entry.id),
                capture
                    .preferred_content_size(frame, entry.id)
                    .map(bytes)
                    .unwrap_or_else(|| "-".to_owned()),
                memory_label(capture, &image.memory)
            );
            if let Some(memory) = capture.linear_image(entry.id)
                && let Some(first) = memory.subresources.first()
            {
                text.push_str(&format!(
                    " linear=row:{},array:{},offset:{},size:{}",
                    first.row_pitch,
                    first.array_pitch,
                    first.offset,
                    bytes(first.size)
                ));
            }
            if let Some(memory) = capture.sparse_images.get(&entry.id) {
                text.push_str(&sparse_image_detail(memory));
            }
            text
        }
        Object::ImageView(view) => format!(
            "image={} format={} type={} mip={}+{} layers={}",
            label(capture, view.image),
            names::format(view.format).unwrap_or("?"),
            names::image_view_type(view.view_type).unwrap_or("?"),
            view.base_mip_level,
            view.level_count,
            view.layer_count
        ),
        Object::Sampler(sampler) => format!(
            "filter={}/{} address={}/{}/{} aniso={}({}) cmp={}({}) bias={} lod={},{} border={} unnormalized={}",
            names::filter(sampler.mag_filter).unwrap_or("?"),
            names::filter(sampler.min_filter).unwrap_or("?"),
            names::sampler_address_mode(sampler.address_u).unwrap_or("?"),
            names::sampler_address_mode(sampler.address_v).unwrap_or("?"),
            names::sampler_address_mode(sampler.address_w).unwrap_or("?"),
            short(f64::from(sampler.anisotropy)),
            flag(sampler.anisotropy_enable),
            names::compare_op(sampler.compare).unwrap_or("?"),
            flag(sampler.compare_enable),
            short(f64::from(sampler.mip_lod_bias)),
            short(f64::from(sampler.min_lod)),
            short(f64::from(sampler.max_lod)),
            names::border_color(sampler.border_color).unwrap_or("?"),
            flag(sampler.unnormalized)
        ),
        Object::Shader(shader) => format!(
            "words={} bytes={}",
            shader.code.len(),
            shader.code.len() * 4
        ),
        Object::ShaderObject(shader) => format!(
            "stage={} next={} codeType={} bytes={} sets={} pushConstants={} subgroup={} linked={} heap={}",
            names::shader_stage(shader.stage),
            if shader.next_stage == 0 {
                "-".to_owned()
            } else {
                names::shader_stage(shader.next_stage)
            },
            shader.code_type,
            shader.code.len(),
            shader.set_layouts.len(),
            shader.push_constants.len(),
            shader
                .required_subgroup_size
                .map(|size| size.to_string())
                .unwrap_or_else(|| "-".to_owned()),
            flag(shader.linked()),
            flag(shader.descriptor_heap())
        ),
        Object::GraphicsPipeline(pipeline) => format!(
            "stages={} topology={} cull={} depth={}/{}/{} samples={}",
            stage_summary(pipeline),
            names::primitive_topology(pipeline.topology).unwrap_or("?"),
            names::cull_mode(pipeline.cull_mode),
            flag(pipeline.depth_test),
            flag(pipeline.depth_write),
            names::compare_op(pipeline.depth_compare).unwrap_or("?"),
            pipeline.samples
        ),
        Object::ComputePipeline(pipeline) => format!(
            "stage={}:{}@{}",
            names::shader_stage(pipeline.stage.stage),
            pipeline.stage.entry_point,
            pipeline.stage.module.raw()
        ),
        Object::RayTracingPipeline(pipeline) => format!(
            "stages={} groups={} recursion={}",
            names::shader_stage(
                pipeline
                    .stages
                    .iter()
                    .fold(0, |mask, stage| mask | stage.stage)
            ),
            pipeline.groups.len(),
            pipeline.max_recursion_depth
        ),
        Object::AccelerationStructure(structure) => {
            let builds = capture
                .acceleration_builds
                .get(&entry.id)
                .map(Vec::len)
                .unwrap_or(0);
            let builds = if builds == 0 {
                String::new()
            } else {
                format!(" builds={builds}")
            };
            format!(
                "type={} flags={:#x} size={} address={:#x}{builds}",
                names::acceleration_structure_type(structure.kind).unwrap_or("?"),
                structure.flags,
                bytes(structure.size),
                structure.device_address
            )
        }
        Object::RenderPass(pass) => format!(
            "attachments={} subpasses={}",
            pass.attachments.len(),
            pass.subpasses.len()
        ),
        Object::Framebuffer(framebuffer) => format!(
            "size={}x{} attachments={}",
            framebuffer.extent[0],
            framebuffer.extent[1],
            framebuffer
                .attachments
                .iter()
                .map(|attachment| label(capture, *attachment))
                .collect::<Vec<_>>()
                .join(",")
        ),
        Object::DescriptorSetLayout(layout) => format!("bindings={}", layout.bindings.len()),
        Object::PipelineLayout(layout) => {
            let push_constant_bytes: u64 = layout
                .push_constants
                .iter()
                .map(|range| u64::from(range.size))
                .sum();
            format!(
                "sets={} pushConstants={}B/{}",
                layout.set_layouts.len(),
                push_constant_bytes,
                layout.push_constants.len()
            )
        }
        Object::DescriptorSet(set) => format!(
            "layout={} bindings={}",
            label(capture, set.layout),
            entry.bindings.len()
        ),
        Object::Memory(memory) => format!(
            "size={} type={}",
            bytes(memory.allocation_size),
            memory.memory_type_index
        ),
        Object::Semaphore(semaphore) => {
            if semaphore.timeline {
                format!("timeline initial={}", semaphore.initial_value)
            } else {
                "binary".to_owned()
            }
        }
        Object::Swapchain(swapchain) => format!(
            "size={}x{} format={} images={} present={}",
            swapchain.extent[0],
            swapchain.extent[1],
            names::format(swapchain.format).unwrap_or("?"),
            swapchain.image_count,
            names::present_mode(swapchain.present_mode).unwrap_or("?")
        ),
        Object::CommandBuffer(command_buffer) => format!("level={}", command_buffer.level),
        Object::CommandPool(command_pool) => format!(
            "family={} flags={:#x}",
            command_pool.queue_family, command_pool.flags
        ),
        Object::QueryPool(query_pool) => format!(
            "type={} count={} statistics={:#x}",
            query_pool.kind.name(),
            query_pool.count,
            query_pool.statistics
        ),
        Object::Event(event) => format!("flags={:#x}", event.flags),
        Object::Fence(fence) => format!("signaled={}", fence.signaled),
        Object::SamplerYcbcrConversion(conversion) => format!(
            "format={} model={} range={} chroma={}",
            names::format(conversion.format).unwrap_or("?"),
            names::sampler_ycbcr_model(conversion.model),
            names::sampler_ycbcr_range(conversion.range),
            names::chroma_location(conversion.x_chroma_offset)
        ),
    }
}

fn pipeline_static_lines(pipeline: &lampas_model::vulkan::GraphicsPipeline) -> Vec<String> {
    let mut lines = Vec::new();
    if let Some(discard) = &pipeline.discard_rectangles {
        lines.push(format!(
            "discardRect mode={} {} {}",
            discard.mode,
            discard.rectangles.len(),
            rect_summary(&discard.rectangles)
        ));
    }
    if let Some(scaling) = &pipeline.viewport_w_scaling {
        lines.push(format!(
            "wScaling on={} {}",
            flag(scaling.enable),
            scaling
                .scalings
                .iter()
                .map(|entry| format!(
                    "{},{}",
                    short(f64::from(entry.xcoeff)),
                    short(f64::from(entry.ycoeff))
                ))
                .collect::<Vec<_>>()
                .join(";")
        ));
    }
    if let Some(order) = &pipeline.coarse_sample_order {
        lines.push(format!(
            "coarseSampleOrder type={} {}",
            order.order_type,
            order
                .customs
                .iter()
                .map(|custom| format!(
                    "{}@{}x{}",
                    custom.shading_rate,
                    custom.sample_count,
                    custom.locations.len()
                ))
                .collect::<Vec<_>>()
                .join(";")
        ));
    }
    if let Some(coverage) = &pipeline.coverage {
        lines.push(format!(
            "coverage modulation={} tableOn={} table={} reduction={}",
            coverage.modulation_mode,
            flag(coverage.modulation_table_enable),
            coverage.modulation_table.len(),
            coverage.reduction_mode
        ));
    }
    lines
}

fn stage_summary(pipeline: &lampas_model::vulkan::GraphicsPipeline) -> String {
    let stages = pipeline
        .stages
        .iter()
        .map(|stage| {
            format!(
                "{}:{}@{}",
                names::shader_stage(stage.stage),
                stage.entry_point,
                stage.module.raw()
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    match (stages.is_empty(), pipeline.links_libraries()) {
        (false, false) => stages,
        (true, false) => "-".to_owned(),
        (false, true) => format!("{stages}+libs"),
        (true, true) => "libs".to_owned(),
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
                            "{}:{}@{}",
                            names::shader_stage(stage.stage),
                            stage.entry_point,
                            pipeline.id.raw()
                        ));
                    }
                }
            }
            Object::ComputePipeline(compute) if compute.stage.module == id => {
                used.push(format!(
                    "{}:{}@{}",
                    names::shader_stage(compute.stage.stage),
                    compute.stage.entry_point,
                    pipeline.id.raw()
                ));
            }
            Object::RayTracingPipeline(ray) => {
                for stage in &ray.stages {
                    if stage.module == id {
                        used.push(format!(
                            "{}:{}@{}",
                            names::shader_stage(stage.stage),
                            stage.entry_point,
                            pipeline.id.raw()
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
    let mut out = String::from("id words label entries bindings pushConstants usedBy\n");
    let mut rows = 0usize;
    for entry in capture.objects.iter() {
        let Object::Shader(shader) = &entry.object else {
            continue;
        };
        let used = shader_usage(capture, entry.id);
        let (entries, bindings, push_constants) = match Reflection::parse(&shader.code) {
            Ok(reflection) => (
                reflection
                    .entry_points
                    .iter()
                    .map(|point| match point.workgroup_size {
                        [x, y, z] if x != 0 || y != 0 || z != 0 => format!(
                            "{}:{}[{}x{}x{}]",
                            point.stage.name().replace(' ', "_"),
                            point.name,
                            x,
                            y,
                            z
                        ),
                        _ => format!("{}:{}", point.stage.name().replace(' ', "_"), point.name),
                    })
                    .collect::<Vec<_>>()
                    .join(","),
                reflection
                    .bindings
                    .iter()
                    .map(|binding| {
                        format!(
                            "{}:{}={}",
                            binding.group,
                            binding.binding,
                            binding.kind.name().replace(' ', "_")
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(","),
                reflection.push_constant_bytes.to_string(),
            ),
            Err(error) => (format!("error:{error}"), "-".to_owned(), "-".to_owned()),
        };
        out.push_str(&format!(
            "{} {} {} {} {} {} {}\n",
            entry.id.raw(),
            shader.code.len(),
            if entry.name.is_empty() {
                "-".to_owned()
            } else {
                quote(&entry.name)
            },
            if entries.is_empty() { "-" } else { &entries },
            if bindings.is_empty() { "-" } else { &bindings },
            push_constants,
            if used.is_empty() {
                "-".to_owned()
            } else {
                used.join(",")
            }
        ));
        rows += 1;
    }
    if rows == 0 {
        out.push_str("shaders 0\n");
    }
    out
}

pub fn pipelines(capture: &Capture) -> String {
    let mut out = String::from("id kind stages detail\n");
    let mut rows = 0usize;
    for entry in capture.objects.iter() {
        match &entry.object {
            Object::GraphicsPipeline(pipeline) => {
                let mut details = format!(
                    "topology={} cull={} depth={}/{}/{} blend={} samples={} layout={} vertex={}/{} viewport={}/{} dynamic={}",
                    names::primitive_topology(pipeline.topology).unwrap_or("?"),
                    names::cull_mode(pipeline.cull_mode),
                    flag(pipeline.depth_test),
                    flag(pipeline.depth_write),
                    names::compare_op(pipeline.depth_compare).unwrap_or("?"),
                    pipeline.blend_attachment_mask().count_ones(),
                    pipeline.samples,
                    label(capture, pipeline.layout),
                    pipeline.vertex_attributes.len(),
                    pipeline.vertex_bindings.len(),
                    pipeline.viewports.len(),
                    pipeline.scissors.len(),
                    pipeline.dynamic_states.len()
                );
                if !pipeline.libraries.is_empty() {
                    details.push_str(&format!(
                        " libraries={}",
                        pipeline
                            .libraries
                            .iter()
                            .map(|library| library.raw().to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    ));
                }
                if pipeline.library_flags != 0 {
                    details.push_str(&format!(" interfaces={:#x}", pipeline.library_flags));
                }
                out.push_str(&format!(
                    "{} graphics {} {details}\n",
                    entry.id.raw(),
                    stage_summary(pipeline)
                ));
                rows += 1;
            }
            Object::ComputePipeline(pipeline) => {
                out.push_str(&format!(
                    "{} compute {}:{}@{} layout={}\n",
                    entry.id.raw(),
                    names::shader_stage(pipeline.stage.stage),
                    pipeline.stage.entry_point,
                    pipeline.stage.module.raw(),
                    label(capture, pipeline.layout)
                ));
                rows += 1;
            }
            Object::RayTracingPipeline(pipeline) => {
                let stages = pipeline
                    .stages
                    .iter()
                    .map(|stage| {
                        format!(
                            "{}:{}@{}",
                            names::shader_stage(stage.stage),
                            stage.entry_point,
                            stage.module.raw()
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(",");
                let mut details = format!(
                    "layout={} recursion={} flags={:#x} groups={}",
                    label(capture, pipeline.layout),
                    pipeline.max_recursion_depth,
                    pipeline.flags,
                    pipeline.groups.len()
                );
                if !pipeline.libraries.is_empty() {
                    details.push_str(&format!(
                        " libraries={}",
                        pipeline
                            .libraries
                            .iter()
                            .map(|library| library.raw().to_string())
                            .collect::<Vec<_>>()
                            .join(",")
                    ));
                }
                out.push_str(&format!(
                    "{} rt {} {details}\n",
                    entry.id.raw(),
                    if stages.is_empty() { "-" } else { &stages }
                ));
                rows += 1;
            }
            _ => {}
        }
    }
    if rows == 0 {
        out.push_str("pipelines 0\n");
    }
    out
}

pub fn submissions(capture: &Capture, frame: u32) -> String {
    let mut out = String::from("seq kind queue family detail\n");
    let mut rows = 0usize;
    for operation in capture.frame_ops_for(frame) {
        match operation {
            FrameOp::Submit(submission) => {
                let mut detail = format!(
                    "records={}",
                    list(
                        &submission
                            .command_buffers
                            .iter()
                            .map(|recording| {
                                capture
                                    .recording_buffer(recording.recording)
                                    .map(|buffer| format!("#{}", buffer.raw()))
                                    .unwrap_or_else(|| "-".to_owned())
                            })
                            .collect::<Vec<_>>()
                    )
                );
                if !submission.waits.is_empty() {
                    detail.push_str(&format!(" wait={}", signals_summary(&submission.waits)));
                }
                if !submission.signals.is_empty() {
                    detail.push_str(&format!(" signal={}", signals_summary(&submission.signals)));
                }
                out.push_str(&format!(
                    "{} submit {} {} {detail}\n",
                    submission.sequence,
                    queue_text(capture, submission.queue),
                    queue_family(capture, submission.queue)
                ));
                rows += 1;
            }
            FrameOp::Present(present) => {
                let mut detail = format!("frame={}", present.frame_index);
                detail.push_str(&format!(
                    " swapchain={}",
                    present
                        .swapchains
                        .iter()
                        .map(|entry| format!(
                            "{}:{}",
                            label(capture, entry.swapchain),
                            entry.image_index
                        ))
                        .collect::<Vec<_>>()
                        .join(",")
                ));
                if !present.waits.is_empty() {
                    detail.push_str(&format!(" wait={}", signals_summary(&present.waits)));
                }
                out.push_str(&format!(
                    "{} present {} {} {detail}\n",
                    present.sequence,
                    queue_text(capture, present.queue),
                    queue_family(capture, present.queue)
                ));
                rows += 1;
            }
            FrameOp::HostEvent(event) => {
                let detail = match &event.kind {
                    lampas_model::vulkan::HostEventKind::Event { event: target, set } => format!(
                        "{} {}",
                        if *set { "set" } else { "reset" },
                        label(capture, *target)
                    ),
                    lampas_model::vulkan::HostEventKind::FenceWait { fences, all } => format!(
                        "wait {} fence(s) {}",
                        if *all { "all" } else { "any" },
                        fences
                            .iter()
                            .map(|fence| fence.raw().to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ),
                    lampas_model::vulkan::HostEventKind::SemaphoreWait { semaphores } => format!(
                        "wait semaphore(s) {}",
                        semaphores
                            .iter()
                            .map(|(semaphore, value)| format!("{}@{}", semaphore.raw(), value))
                            .collect::<Vec<_>>()
                            .join(" ")
                    ),
                    lampas_model::vulkan::HostEventKind::QueueIdle { queue } => {
                        format!("wait queue {queue} idle")
                    }
                    lampas_model::vulkan::HostEventKind::SemaphoreSignal { semaphore, value } => {
                        format!("signal semaphore {} to {value}", semaphore.raw())
                    }
                    lampas_model::vulkan::HostEventKind::FenceReset { fences } => format!(
                        "reset fence(s) {}",
                        fences
                            .iter()
                            .map(|fence| fence.raw().to_string())
                            .collect::<Vec<_>>()
                            .join(" ")
                    ),
                    lampas_model::vulkan::HostEventKind::EventWait { event: target } => {
                        format!("wait event {}", label(capture, *target))
                    }
                };
                out.push_str(&format!("{} host {detail}\n", event.sequence));
                rows += 1;
            }
            FrameOp::EventStates(states) => {
                let signaled = states
                    .states
                    .iter()
                    .filter(|(_, set)| *set)
                    .map(|(event, _)| format!("#{}", event.raw()))
                    .collect::<Vec<_>>();
                out.push_str(&format!(
                    "{} host event-states signaled={}\n",
                    states.sequence,
                    list(&signaled)
                ));
                rows += 1;
            }
            FrameOp::HostImage(event) => {
                let detail = match &event.op {
                    lampas_model::vulkan::HostImageOp::Transition(transitions) => {
                        format!("transitions={}", transitions.len())
                    }
                    lampas_model::vulkan::HostImageOp::Upload(writes) => {
                        format!("regions={}", writes.len())
                    }
                    lampas_model::vulkan::HostImageOp::Download(ranges) => {
                        format!("regions={}", ranges.len())
                    }
                    lampas_model::vulkan::HostImageOp::Copy(regions) => {
                        format!("regions={}", regions.len())
                    }
                };
                out.push_str(&format!(
                    "{} host image {} images={} {detail}\n",
                    event.sequence,
                    match &event.op {
                        lampas_model::vulkan::HostImageOp::Transition(_) => "transition",
                        lampas_model::vulkan::HostImageOp::Upload(_) => "upload",
                        lampas_model::vulkan::HostImageOp::Download(_) => "download",
                        lampas_model::vulkan::HostImageOp::Copy(_) => "copy",
                    },
                    list(
                        &event
                            .images()
                            .iter()
                            .map(|image| label(capture, *image))
                            .collect::<Vec<_>>()
                    )
                ));
                rows += 1;
            }
            FrameOp::HostWrite(write) => {
                out.push_str(&format!(
                    "{} host write {} offset={} bytes={}\n",
                    write.sequence,
                    label(capture, write.resource),
                    write.offset,
                    write.data.len()
                ));
                rows += 1;
            }
            FrameOp::QueryPoolReset(reset) => {
                out.push_str(&format!(
                    "{} host reset-queries {} first={} count={}\n",
                    reset.sequence,
                    label(capture, reset.pool),
                    reset.first,
                    reset.count
                ));
                rows += 1;
            }
            FrameOp::Acquire(acquire) => {
                out.push_str(&format!(
                    "{} acquire {} {} {} image={} sem={}\n",
                    acquire.sequence,
                    queue_text(capture, acquire.queue),
                    queue_family(capture, acquire.queue),
                    label(capture, acquire.swapchain),
                    acquire.image_index,
                    match acquire.semaphore {
                        Some(semaphore) => label(capture, semaphore),
                        None => "-".to_owned(),
                    }
                ));
                rows += 1;
            }
            FrameOp::SparseBind(bind) => {
                let mut detail = format!(
                    "buffers={} opaque={} images={}",
                    bind.buffers.len(),
                    bind.opaque_images.len(),
                    bind.images.len()
                );
                if !bind.waits.is_empty() {
                    detail.push_str(&format!(" wait={}", signals_summary(&bind.waits)));
                }
                if !bind.signals.is_empty() {
                    detail.push_str(&format!(" signal={}", signals_summary(&bind.signals)));
                }
                out.push_str(&format!(
                    "{} sparse {} {} {detail}\n",
                    bind.sequence,
                    queue_text(capture, bind.queue),
                    queue_family(capture, bind.queue)
                ));
                rows += 1;
            }
        }
    }
    if rows == 0 {
        out.push_str("submissions 0\n");
    }
    out
}

fn queue_family(capture: &Capture, queue: u32) -> String {
    capture
        .queues
        .get(&queue)
        .map(|info| info.family.to_string())
        .unwrap_or_else(|| "-".to_owned())
}

fn signals_summary(signals: &[lampas_model::vulkan::SemaphoreSignal]) -> String {
    signals
        .iter()
        .map(|signal| {
            if signal.value == 0 {
                signal.semaphore.raw().to_string()
            } else {
                format!("{}:{}", signal.semaphore.raw(), signal.value)
            }
        })
        .collect::<Vec<_>>()
        .join(",")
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
        let path = directory.join(format!("shader-{}.spv", entry.id.raw()));
        crate::content::write_file(&path, &bytes, force)?;
        written += 1;
    }
    Ok(written)
}

pub fn issues(frame: &Frame) {
    for warning in &frame.warnings {
        eprintln!("w {warning}");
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
    pub blockers: Vec<String>,
    pub warning_text: Vec<String>,
    pub unverifiable_features: usize,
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
            submissions: capture
                .frame_ops
                .iter()
                .filter(|operation| matches!(operation, FrameOp::Submit(_)))
                .count(),
            presents: capture
                .frame_ops
                .iter()
                .filter(|operation| matches!(operation, FrameOp::Present(_)))
                .count(),
            warnings: capture.warnings.len(),
            frame_warnings: frame.map(|frame| frame.warnings.len()).unwrap_or(0),
            categories: lampas_format::Category::ALL
                .into_iter()
                .map(|category| (category.name(), stats.category(category)))
                .collect(),
            blockers: capture.blockers.clone(),
            warning_text: capture.warnings.clone(),
            unverifiable_features: capture.unknown_features().len(),
        }
    }
}

pub fn validate(validation: &Validation, path: &Path) -> String {
    let mut out = String::new();
    out.push_str(&format!("valid {}\n", path.display()));
    out.push_str(&format!("api {}\n", validation.api));
    out.push_str(&format!("chunks {}\n", validation.chunks));
    out.push_str(&format!(
        "raw {} stored {} ratio {}%\n",
        bytes(validation.raw_bytes),
        bytes(validation.stored_bytes),
        decimal(validation.ratio * 100.0, 1)
    ));
    out.push_str(&format!("compressed {}\n", validation.compressed_chunks));
    out.push_str(&format!("resources {}\n", validation.resources));
    out.push_str(&format!(
        "content {} {}\n",
        validation.content_resources,
        bytes(validation.content_bytes)
    ));
    out.push_str(&format!(
        "events {}\n",
        validation
            .events
            .map(|events| events.to_string())
            .unwrap_or_else(|| "-".to_owned())
    ));
    out.push_str(&format!(
        "submits {} presents {}\n",
        validation.submissions, validation.presents
    ));
    out.push_str(&format!("warnings {}\n", validation.warnings));
    out.push_str(&format!("frameWarnings {}\n", validation.frame_warnings));
    if validation.unverifiable_features > 0 {
        out.push_str(&format!(
            "unverifiableFeatures {}\n",
            validation.unverifiable_features
        ));
    }
    out.push_str(&format!(
        "categories {}\n",
        validation
            .categories
            .iter()
            .map(|(category, chunks)| format!("{category}={chunks}"))
            .collect::<Vec<_>>()
            .join(" ")
    ));
    for blocker in &validation.blockers {
        out.push_str(&format!("blocker {}\n", quote(blocker)));
    }
    for warning in &validation.warning_text {
        out.push_str(&format!("warning {}\n", quote(warning)));
    }
    out
}

pub fn diff(
    left_path: &Path,
    right_path: &Path,
    difference: &lampas_frame::digest::Difference,
) -> String {
    let mut out = format!(
        "left {}\nright {}\n",
        left_path.display(),
        right_path.display()
    );
    out.push_str(&format!("identical {}\n", flag(difference.identical)));
    let pair = |values: (usize, usize)| {
        (
            values.0.to_string(),
            values.1.to_string(),
            flag(values.0 == values.1),
        )
    };
    let mut row = |field: &str, values: (usize, usize)| {
        let (left, right, same) = pair(values);
        out.push_str(&format!("{field} {left} {right} {same}\n"));
    };
    row("events", difference.events);
    row("resources", difference.resources);
    row("operations", difference.operations);
    out.push_str(&format!(
        "eventDivergences {}\nresourceDivergences {}\ncontentDivergences {}\n",
        difference.event_count, difference.resource_count, difference.content_count
    ));
    for message in &difference.structure {
        out.push_str(&format!("structure {}\n", quote(message)));
    }
    if let Some(event) = &difference.first_event {
        out.push_str(&format!(
            "firstEvent {} {}\n",
            event.index,
            quote(&event.left)
        ));
        if event.left != event.right {
            out.push_str(&format!("rightLabel {}\n", quote(&event.right)));
        }
        for field in &event.fields {
            out.push_str(&format!(
                "field {} left={} right={}\n",
                field.field,
                quote(&field.left),
                quote(&field.right)
            ));
        }
    }
    for key in &difference.only_left {
        out.push_str(&format!("onlyLeft {}\n", quote(key)));
    }
    for key in &difference.only_right {
        out.push_str(&format!("onlyRight {}\n", quote(key)));
    }
    for resource in &difference.resource_divergences {
        out.push_str(&format!("resource {}\n", quote(&resource.key)));
        for field in &resource.fields {
            out.push_str(&format!(
                "field {} left={} right={}\n",
                field.field,
                quote(&field.left),
                quote(&field.right)
            ));
        }
    }
    for content in &difference.content_divergences {
        let Some(slot) = &content.slot else {
            out.push_str(&format!(
                "content {} {} absent left={} right={}\n",
                quote(&content.key),
                content.stage,
                content.left,
                content.right
            ));
            continue;
        };
        let (first, left, right) = match content.first_difference {
            Some((offset, left, right)) => (
                offset.to_string(),
                format!("0x{left:02x}"),
                format!("0x{right:02x}"),
            ),
            None => ("-".to_owned(), content.left.clone(), content.right.clone()),
        };
        out.push_str(&format!(
            "content {} {} {} firstByte={first} left={left} right={right}\n",
            quote(&content.key),
            content.stage,
            quote(slot),
        ));
    }
    out
}

pub fn timing(capture: &Capture, frame: &Frame) -> String {
    let Some(timing) = lampas_frame::Timing::measure(capture, frame) else {
        return "timing 0\n".to_owned();
    };
    let mut out = String::new();
    out.push_str(&format!(
        "device {} period={} valid={}\n",
        timing
            .device
            .map(|device| device.to_string())
            .unwrap_or_else(|| "-".to_owned()),
        timing
            .period
            .map(|period| format!("{}ns", short(f64::from(period))))
            .unwrap_or_else(|| "-".to_owned()),
        timing
            .valid_bits
            .map(|bits| bits.to_string())
            .unwrap_or_else(|| "-".to_owned())
    ));
    if let Some(offset) = timing.wall_clock_offset_nanoseconds {
        out.push_str(&format!(
            "clock offset={}ns deviation={}\n",
            short(offset as f64),
            timing
                .max_deviation
                .map(|value| format!("{}ns", short(value as f64)))
                .unwrap_or_else(|| "-".to_owned())
        ));
    }
    if timing.spans.is_empty() {
        out.push_str("spans 0\n");
    } else {
        let total = timing.total_nanoseconds();
        out.push_str("event pool queries ns share label\n");
        for span in &timing.spans {
            let share = if total > 0.0 {
                span.nanoseconds / total * 100.0
            } else {
                0.0
            };
            out.push_str(&format!(
                "{} {} {}..{} {} {}% {}\n",
                span.event,
                span.pool.raw(),
                span.begin,
                span.end,
                decimal(span.nanoseconds, 3),
                decimal(share, 1),
                quote(&span.label)
            ));
        }
        out.push_str(&format!("total {}ns\n", decimal(total, 3)));
    }
    if !timing.points.is_empty() {
        out.push_str("event pool query ns\n");
        for point in &timing.points {
            out.push_str(&format!(
                "{} {} {} {}\n",
                point.event,
                point.pool.raw(),
                point.query,
                point
                    .nanoseconds
                    .map(|value| decimal(value, 3))
                    .unwrap_or_else(|| "-".to_owned())
            ));
        }
    }
    if !timing.counters.is_empty() {
        out.push_str("event pool query stats label\n");
        for counter in &timing.counters {
            out.push_str(&format!(
                "{} {} {} {} {}\n",
                counter.event,
                counter.pool.raw(),
                counter.query,
                counter
                    .statistics
                    .iter()
                    .map(|(name, value)| format!("{name}={value}"))
                    .collect::<Vec<_>>()
                    .join(","),
                quote(&counter.label)
            ));
        }
    }
    for entry in &timing.unpaired {
        out.push_str(&format!(
            "unpaired event={} pool={} query={}\n",
            entry.event,
            entry.pool.raw(),
            entry.query
        ));
    }
    for entry in &timing.unavailable {
        out.push_str(&format!(
            "unavailable event={} pool={} query={}\n",
            entry.event,
            entry.pool.raw(),
            entry.query
        ));
    }
    out
}

pub fn replay(report: &lampas_replay::Report, capture: &Capture, output: Option<&Path>) -> String {
    let mut out = String::new();
    out.push_str(&format!("device {}\n", quote(&report.device)));
    out.push_str(&format!(
        "image {} {}x{} {} {}\n",
        report.image.raw(),
        report.width,
        report.height,
        pixel_name(report.format),
        report.aspect.name()
    ));
    out.push_str(&format!(
        "replayed submits={} cbs={}\n",
        report.submissions, report.command_buffers
    ));
    match &report.comparison {
        Some(comparison) => {
            if comparison.differing_bytes > 0 {
                out.push_str(&format!(
                    "compare differ={}/{} max={}\n",
                    comparison.differing_bytes, comparison.total_bytes, comparison.max_difference
                ));
            } else if comparison.proven {
                out.push_str("compare identical\n");
            } else {
                out.push_str("compare unproven\n");
            }
            out.push_str(&format!(
                "compare resources={} uncovered={}\n",
                comparison.compared_resources, comparison.uncovered_resources
            ));
            if comparison.total_bytes == 0 {
                out.push_str("compare comparedBytes=0\n");
                out.push_str(
                    "w replay compared zero bytes, so nothing is proven; the warnings below name the reason\n",
                );
            }
            if comparison.end_only_resources > 0 {
                out.push_str(&format!(
                    "compare endOnly={} endOnlyBytes={}\n",
                    comparison.end_only_resources, comparison.end_only_bytes
                ));
                out.push_str(&format!(
                    "w {} resource(s) hold the frame end content only, because the capture recorded them without frame start content and the frame never uses them, so replay left them out of the comparison\n",
                    comparison.end_only_resources
                ));
            }
            if comparison.unreadable_bytes > 0 {
                out.push_str(&format!(
                    "compare unreadable={}\n",
                    comparison.unreadable_bytes
                ));
            }
            if comparison.uncovered_resources > 0 {
                out.push_str(&format!(
                    "compare uncoveredBytes={}\n",
                    comparison.uncovered_bytes
                ));
                out.push_str(&format!(
                    "w {} resource(s) hold no complete frame end content, so replay could not compare them\n",
                    comparison.uncovered_resources
                ));
            }
            if comparison.uncaptured_resources > 0 {
                out.push_str(&format!(
                    "compare uncaptured={} uncapturedBytes={}\n",
                    comparison.uncaptured_resources, comparison.uncaptured_bytes
                ));
                out.push_str(&format!(
                    "w {} resource(s) are used by the frame but the capture holds no content for them, so replay could not compare them\n",
                    comparison.uncaptured_resources
                ));
            }
            if comparison.unverified_bytes > 0 {
                out.push_str(&format!(
                    "compare unverified={}\n",
                    comparison.unverified_bytes
                ));
                out.push_str(&format!(
                    "w {} byte(s) belong to multisampled content whose capture stored fewer samples than the image holds, so those samples were not compared\n",
                    comparison.unverified_bytes
                ));
            }
            if comparison.unproven_bytes > 0 {
                out.push_str(&format!("compare unproven={}\n", comparison.unproven_bytes));
                out.push_str(&format!(
                    "w {} byte(s) have no frame start content and no write the frame replays proves their value, so they were not compared\n",
                    comparison.unproven_bytes
                ));
            }
            if comparison.discarded_bytes > 0 {
                out.push_str(&format!(
                    "compare discarded={}\n",
                    comparison.discarded_bytes
                ));
                out.push_str(&format!(
                    "w {} byte(s) belong to attachments stored with VK_ATTACHMENT_STORE_OP_DONT_CARE, whose content Vulkan leaves undefined, so replay reported them without comparing them\n",
                    comparison.discarded_bytes
                ));
            }
            if comparison.nondeterministic_bytes > 0 {
                out.push_str(&format!(
                    "compare nondeterministic={}\n",
                    comparison.nondeterministic_bytes
                ));
                out.push_str(&format!(
                    "w {} byte(s) hold timestamp or performance query results, which differ by construction between the captured run and replay, so those bytes were excluded from the comparison\n",
                    comparison.nondeterministic_bytes
                ));
            }
            if comparison.relocated_bytes > 0 {
                out.push_str(&format!(
                    "compare relocated={}\n",
                    comparison.relocated_bytes
                ));
                out.push_str(&format!(
                    "w {} byte(s) hold acceleration structure addresses or shader group handles, which replay relocates to its own objects, so those bytes are device specific and were not compared\n",
                    comparison.relocated_bytes
                ));
            }
            if comparison.unordered_bytes > 0 {
                out.push_str(&format!(
                    "compare unorderedBytes={}\n",
                    comparison.unordered_bytes
                ));
                out.push_str(&format!(
                    "w {} byte(s) belong to spans the frame accesses without any ordering that the capture proves, so replay reported them without comparing them\n",
                    comparison.unordered_bytes
                ));
            }
            for difference in &comparison.differences {
                let id = difference.resource.raw();
                let resource = match capture.objects.name_of(difference.resource) {
                    Some(name) => format!("#{id}({})", quote(name)),
                    None => format!("#{id}"),
                };
                out.push_str(&format!(
                    "compare resource {resource} differing={} compared={} max={} firstDifference={}\n",
                    difference.differing,
                    difference.compared,
                    difference.max_difference,
                    difference.first_difference
                ));
            }
            if let Some((resource, offset)) = comparison.first_difference {
                out.push_str(&format!(
                    "compare firstDifference=#{}@{offset}\n",
                    resource.raw()
                ));
            }
            if !comparison.unordered.is_empty() {
                out.push_str(&format!(
                    "compare unordered={}\n",
                    comparison
                        .unordered
                        .iter()
                        .map(|span| span.describe())
                        .collect::<Vec<_>>()
                        .join(",")
                ));
            }
        }
        None => match report.boundary {
            Some(_) => out.push_str("compare notApplicable boundary\n"),
            None => out.push_str("compare unavailable\n"),
        },
    }
    match &report.validation {
        Some(validation) => {
            out.push_str(&format!(
                "validate active messages={}\n",
                validation.messages.len()
            ));
            for message in &validation.messages {
                out.push_str(&format!("v {}\n", quote(message)));
            }
        }
        None => out.push_str("validate inactive\n"),
    }
    if let Some(boundary) = report.boundary {
        out.push_str(&format!("boundary {boundary}\n"));
    }
    let queries = report.queries;
    if queries.verified + queries.mismatched + queries.unavailable + queries.skipped_commands > 0 {
        out.push_str(&format!(
            "queries verified={} unavailable={} mismatched={} superseded={} notReproducible={} skippedCommands={}\n",
            queries.verified,
            queries.unavailable,
            queries.mismatched,
            queries.superseded,
            queries.not_reproducible,
            queries.skipped_commands
        ));
    }
    if let Some(path) = output {
        out.push_str(&format!("output {}\n", path.display()));
    }
    out.push_str(&format!("warnings {}\n", report.warnings.len()));
    for warning in &report.warnings {
        out.push_str(&format!("w {}\n", quote(warning)));
    }
    out
}

pub fn profile(profile: &lampas_replay::Profile) -> String {
    let mut out = format!(
        "gpu total={} measured={} spans={}\n",
        duration(profile.total_nanos as u64),
        profile.measured,
        profile.spans.len()
    );
    if profile.spans.is_empty() {
        return out;
    }
    out.push_str("event kind gpu share pass label\n");
    for span in &profile.spans {
        let share = if profile.total_nanos > 0.0 {
            span.nanos.unwrap_or_default() / profile.total_nanos * 100.0
        } else {
            0.0
        };
        out.push_str(&format!(
            "{} {} {} {}% {} {}\n",
            span.event,
            span.kind.name(),
            span.nanos
                .map(|nanos| duration(nanos as u64))
                .unwrap_or_else(|| "-".to_owned()),
            decimal(share, 1),
            span.pass
                .map(|pass| pass.to_string())
                .unwrap_or_else(|| "-".to_owned()),
            quote(&span.label)
        ));
    }
    out
}

pub fn geometry(geometry: &lampas_frame::geometry::Geometry) -> String {
    let draw = geometry.draw;
    let mut out = format!(
        "event {} draw {}\nsub={} of {} {} elements={} instances={} firstInstance={} firstElement={} vertexOffset={} instance={} shown={} skipped={}\n",
        geometry.event,
        quote(&geometry.label),
        draw.sub,
        geometry.draws,
        match geometry.indexed {
            true => "indices",
            false => "vertices",
        },
        draw.elements(),
        draw.instance_count,
        draw.first_instance,
        match geometry.indexed {
            true => draw.first_index,
            false => draw.first_vertex,
        },
        draw.vertex_offset,
        geometry.instance,
        geometry.rows.len(),
        geometry.skipped
    );
    for column in &geometry.columns {
        out.push_str(&format!(
            "column location={} binding={} format={} components={}\n",
            column.location, column.binding, column.format_name, column.components
        ));
    }
    out.push_str("index vertex");
    for column in &geometry.columns {
        out.push_str(&format!(" a{}", column.location));
    }
    out.push('\n');
    for row in &geometry.rows {
        out.push_str(&match row.index {
            Some(index) => index.to_string(),
            None => "-".to_owned(),
        });
        out.push(' ');
        if row.restart {
            out.push_str("restart");
        } else {
            out.push_str(
                &row.vertex
                    .map(|vertex| vertex.to_string())
                    .unwrap_or_else(|| "-".to_owned()),
            );
        }
        for (column, values) in geometry.columns.iter().zip(row.values.iter()) {
            out.push(' ');
            let shown = usize::from(column.components).max(1);
            let parts: Vec<String> = values[..shown].iter().map(|value| short(*value)).collect();
            out.push_str(&parts.join(","));
        }
        out.push('\n');
    }
    out
}

pub fn mesh_geometry(geometry: &lampas_frame::meshgeom::MeshGeometry) -> String {
    let mut out = format!(
        "event {} meshlets={}\n",
        geometry.event,
        geometry.meshlets.len()
    );
    for column in &geometry.vertex_columns {
        out.push_str(&format!(
            "vertexColumn name={} location={} builtin={} components={}\n",
            quote(&column.name),
            column
                .location
                .map(|location| location.to_string())
                .unwrap_or_else(|| "-".to_owned()),
            column.built_in.clone().unwrap_or_else(|| "-".to_owned()),
            column.components
        ));
    }
    for column in &geometry.primitive_columns {
        out.push_str(&format!(
            "primitiveColumn name={} location={} builtin={} components={}\n",
            quote(&column.name),
            column
                .location
                .map(|location| location.to_string())
                .unwrap_or_else(|| "-".to_owned()),
            column.built_in.clone().unwrap_or_else(|| "-".to_owned()),
            column.components
        ));
    }
    for meshlet in &geometry.meshlets {
        out.push_str(&format!(
            "meshlet {} vertices={} primitives={}\n",
            meshlet.meshlet, meshlet.vertex_count, meshlet.primitive_count
        ));
        out.push_str("vertex");
        for column in &geometry.vertex_columns {
            out.push_str(&format!(" {}", column.name));
        }
        out.push('\n');
        for vertex in &meshlet.vertices {
            out.push_str(&vertex.vertex.to_string());
            for (column, values) in geometry.vertex_columns.iter().zip(vertex.values.iter()) {
                out.push(' ');
                let shown = usize::from(column.components).max(1);
                let parts: Vec<String> = values[..shown.min(values.len())]
                    .iter()
                    .map(|value| short(*value))
                    .collect();
                out.push_str(&parts.join(","));
            }
            out.push('\n');
        }
        out.push_str("primitive indices");
        for column in &geometry.primitive_columns {
            out.push_str(&format!(" {}", column.name));
        }
        out.push('\n');
        for primitive in &meshlet.primitives {
            out.push_str(&primitive.primitive.to_string());
            out.push(' ');
            out.push_str(
                &primitive
                    .indices
                    .iter()
                    .map(u32::to_string)
                    .collect::<Vec<_>>()
                    .join(","),
            );
            for (column, values) in geometry
                .primitive_columns
                .iter()
                .zip(primitive.values.iter())
            {
                out.push(' ');
                let shown = usize::from(column.components).max(1);
                let parts: Vec<String> = values[..shown.min(values.len())]
                    .iter()
                    .map(|value| short(*value))
                    .collect();
                out.push_str(&parts.join(","));
            }
            if primitive.culled {
                out.push_str(" culled");
            }
            out.push('\n');
        }
    }
    out
}

pub fn geometry_draws(list: &lampas_frame::geometry::DrawList) -> String {
    let mut out = format!(
        "event {} draw {} ({})\n",
        list.event,
        quote(&list.label),
        match list.indirect {
            true => "indirect",
            false => "direct",
        }
    );
    out.push_str(&format!(
        "draws={} indexed={} columns: sub vertexCount indexCount instanceCount firstVertex firstIndex vertexOffset firstInstance instances\n",
        list.draws.len(),
        list.indexed
    ));
    for draw in &list.draws {
        out.push_str(&format!(
            "{} {} {} {} {} {} {} {} {}\n",
            draw.sub,
            draw.vertex_count,
            draw.index_count,
            draw.instance_count,
            draw.first_vertex,
            draw.first_index,
            draw.vertex_offset,
            draw.first_instance,
            match draw.instance_count {
                0 => "none".to_owned(),
                count => format!(
                    "{}..{}",
                    draw.first_instance,
                    draw.first_instance.saturating_add(count)
                ),
            }
        ));
    }
    out
}

fn history_value(
    reading: Option<&lampas_frame::history::Reading>,
    aspect: lampas_image::ImageAspect,
) -> String {
    let Some(reading) = reading else {
        return "unknown".to_owned();
    };
    let value = reading.value();
    match aspect {
        lampas_image::ImageAspect::Color => format!(
            "({},{},{},{})",
            short(value[0]),
            short(value[1]),
            short(value[2]),
            short(value[3])
        ),
        lampas_image::ImageAspect::Depth => short(value[0]),
        lampas_image::ImageAspect::Stencil => {
            format!("{}", value[0].round() as u32)
        }
        lampas_image::ImageAspect::Plane0
        | lampas_image::ImageAspect::Plane1
        | lampas_image::ImageAspect::Plane2 => {
            let channels = usize::from(reading.channels()).max(1);
            let parts: Vec<String> = value[..channels.min(4)]
                .iter()
                .map(|channel| short(*channel))
                .collect();
            format!("({})", parts.join(","))
        }
    }
}

fn history_snapshot(
    snapshot: &lampas_frame::history::Snapshot,
    aspect: lampas_image::ImageAspect,
) -> String {
    history_value(snapshot.value.as_ref(), aspect)
}

fn history_mask(
    before: &[lampas_frame::history::Reading],
    after: &[lampas_frame::history::Reading],
) -> Option<u64> {
    if before.is_empty() || after.is_empty() {
        return None;
    }
    let mut mask = 0u64;
    for (index, (left, right)) in before.iter().zip(after.iter()).enumerate() {
        if index >= 64 {
            break;
        }
        if left.bytes() != right.bytes() {
            mask |= 1u64 << index;
        }
    }
    Some(mask)
}

fn history_samples(
    snapshot: &lampas_frame::history::Snapshot,
    aspect: lampas_image::ImageAspect,
) -> String {
    snapshot
        .samples
        .iter()
        .map(|sample| history_value(Some(sample), aspect))
        .collect::<Vec<_>>()
        .join(",")
}

fn history_tests(tests: &lampas_frame::history::Tests) -> String {
    let compare = lampas_model::vulkan::names::compare_op(tests.depth_compare).unwrap_or("?");
    let cull = lampas_model::vulkan::names::cull_mode(tests.cull_mode);
    let topology = lampas_model::vulkan::names::primitive_topology(tests.topology).unwrap_or("?");
    let mask = tests
        .color_write_mask
        .map(|mask| format!("{mask:#x}"))
        .unwrap_or_else(|| "-".to_owned());
    let write_enable = tests
        .color_write_enable
        .map(|enable| if enable { "on" } else { "off" })
        .unwrap_or("-");
    let logic = match tests.logic_op_enable {
        true => lampas_model::vulkan::names::logic_op(tests.logic_op).unwrap_or("?"),
        false => "off",
    };
    let mut text = format!(
        "depthTest={} depthWrite={} depthCompare={compare} stencilTest={} cull={cull} topology={topology} writeMask={mask} writeEnable={write_enable} blend={} logicOp={logic} channels={:#x} rasterizerDiscard={} sampleMask={:#x}/{:#x} depthReadOnly={} stencilReadOnly={} discardRectangles={} exclusiveScissors={}",
        flag(tests.depth_test),
        flag(tests.depth_write),
        flag(tests.stencil_test),
        flag(tests.blend),
        tests.channels,
        flag(tests.rasterizer_discard),
        tests.sample_mask[0],
        tests.sample_mask[1],
        flag(tests.depth_read_only),
        flag(tests.stencil_read_only),
        match &tests.discard_rectangles {
            Some(discard) => format!(
                "{}:{}",
                match discard.mode {
                    0 => "inclusive",
                    _ => "exclusive",
                },
                discard.rectangles.len()
            ),
            None => "-".to_owned(),
        },
        tests.exclusive_scissors.len(),
    );
    if !tests.viewport_known || !tests.scissor_known {
        text.push_str(&format!(
            " viewportKnown={} scissorKnown={}",
            flag(tests.viewport_known),
            flag(tests.scissor_known)
        ));
    }
    text
}

fn history_outcome(entry: &lampas_frame::history::Entry) -> &'static str {
    if !entry.probed {
        return "unprobed";
    }
    if !entry.writer.blockers.is_empty() {
        return "blocked";
    }
    if entry.changed {
        return "wrote";
    }
    let depth = entry.depth_changed();
    let stencil = entry.stencil_changed();
    if depth == Some(true) {
        return "depthWritten";
    }
    if stencil == Some(true) {
        return "stencilWritten";
    }
    if depth == Some(false) || stencil == Some(false) {
        return "untouched";
    }
    "sameValue"
}

pub fn history(history: &lampas_frame::history::History) -> String {
    let plan = &history.plan;
    let aspect = plan.aspect;
    let mut out = format!(
        "image {} {} {}x{} pixel {},{}\n",
        plan.image.raw(),
        plan.format,
        plan.extent[0],
        plan.extent[1],
        plan.x,
        plan.y
    );
    out.push_str(&format!(
        "mip={} layer={} aspect={} samples={} writers={}",
        plan.mip_level,
        plan.array_layer,
        aspect.name(),
        plan.samples,
        plan.writers.len()
    ));
    if plan.window.is_plane() {
        out.push_str(&format!(
            " element={},{} elementBytes={}",
            plan.window.element[0], plan.window.element[1], plan.window.element_bytes
        ));
    } else if plan.window.is_block() {
        out.push_str(&format!(
            " block={},{} texel={},{} blockBytes={}",
            plan.window.offset[0],
            plan.window.offset[1],
            plan.window.local[0],
            plan.window.local[1],
            plan.window.element_bytes
        ));
    }
    out.push('\n');
    out.push_str(&format!(
        "initial {}\n",
        history_snapshot(&history.initial, aspect)
    ));
    for entry in &history.entries {
        out.push_str(&format!(
            "event {} {} {}",
            entry.writer.event,
            entry.writer.kind.name(),
            quote(&entry.writer.label)
        ));
        if entry.writer.kind.carries_value() {
            if !entry.probed {
                out.push_str(&format!(
                    " {} changed=-",
                    history_snapshot(&entry.after, aspect)
                ));
            } else if entry.changed {
                out.push_str(&format!(
                    " {}>{} changed=1",
                    history_snapshot(&entry.before, aspect),
                    history_snapshot(&entry.after, aspect)
                ));
            } else {
                out.push_str(&format!(
                    " {} changed=0",
                    history_snapshot(&entry.after, aspect)
                ));
            }
        } else {
            out.push_str(&format!(
                " changed=- resolution={:?}",
                entry.writer.resolution
            ));
        }
        if plan.samples > 1
            && let Some(mask) = entry.change.written_mask()
        {
            out.push_str(&format!(
                " sampleChangedMask={mask:#x} sampleChangeComplete={}",
                flag(entry.change.complete)
            ));
        }
        if !entry.after.samples.is_empty() {
            out.push_str(&format!(
                " samples={}",
                history_samples(&entry.after, aspect)
            ));
        }
        if let Some(mask) = history_mask(&entry.before.depth, &entry.after.depth) {
            out.push_str(&format!(" depthChangedMask={mask:#x}"));
        }
        if let Some(mask) = history_mask(&entry.before.stencil, &entry.after.stencil) {
            out.push_str(&format!(" stencilChangedMask={mask:#x}"));
        }
        if entry.writer.kind.carries_value() {
            out.push_str(&format!(" outcome={}", history_outcome(entry)));
        }
        if !entry.writer.blockers.is_empty() {
            out.push_str(&format!(" blockedBy={}", entry.writer.blockers.join("+")));
        }
        if let Some(clear) = entry.writer.clear
            && entry.changed
        {
            out.push_str(&format!(" clear={}", clear.summary()));
        }
        if let Some(tests) = &entry.writer.tests
            && !entry.changed
            && entry.probed
        {
            out.push_str(&format!(" tests=({})", history_tests(tests)));
            if !entry.variants.is_empty() {
                let tried: Vec<String> = entry
                    .variants
                    .iter()
                    .map(|variant| {
                        format!(
                            "{}={}",
                            variant.kind.name(),
                            match variant.wrote {
                                true => "wrote",
                                false => "blocked",
                            }
                        )
                    })
                    .collect();
                out.push_str(&format!(" variants=({})", tried.join(",")));
                let blocked = entry.blocked_by();
                out.push_str(&format!(
                    " blockedBy={}",
                    match blocked.is_empty() {
                        true => "none".to_owned(),
                        false => blocked.join("+"),
                    }
                ));
            }
        }
        out.push('\n');
    }
    match history.first_change {
        Some(index) => out.push_str(&format!("firstChange {index}\n")),
        None => out.push_str("firstChange -\n"),
    }
    if plan.truncated {
        out.push_str("truncated 1\n");
    }
    for note in &plan.notes {
        out.push_str(&format!("note {}\n", quote(note)));
    }
    out
}

pub fn minimize(outcome: &lampas_minimize::Outcome, notes: &[String]) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "minimized {}
",
        outcome.path.display()
    ));
    out.push_str(&format!(
        "recordings {}/{}
",
        outcome.progress.kept, outcome.progress.total
    ));
    out.push_str(&format!(
        "commands {}/{}
",
        outcome.progress.units_kept, outcome.progress.units_total
    ));
    out.push_str(&format!(
        "bytes {} of {}
",
        bytes(outcome.progress.bytes),
        bytes(outcome.progress.original_bytes)
    ));
    out.push_str(&format!(
        "iterations {}
",
        outcome.progress.iterations
    ));
    for line in notes.iter().chain(outcome.progress.log.iter()) {
        out.push_str(&format!(
            "note {}
",
            quote(line)
        ));
    }
    out
}
