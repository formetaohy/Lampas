use std::path::Path;

use lampas_frame::{Capture, EventKind, Frame, ObjectEntry};
use lampas_model::vulkan::names;
use lampas_model::vulkan::{MemoryBinding, Object};
use lampas_shader::Reflection;

use crate::table::{Table, format_bytes};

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

pub fn summary(capture: &Capture, path: &Path) -> String {
    let frame = Frame::build(capture);
    let stats = frame.stats();
    let mut rows: Vec<(String, String)> = Vec::new();
    rows.push(("capture".to_owned(), path.display().to_string()));
    rows.push((
        "size".to_owned(),
        format!(
            "{} in {} chunks",
            format_bytes(capture.stored_bytes),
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
        let memory: u64 = device.memory_heaps.iter().map(|heap| heap.size).sum();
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
            "{} (markers {}, passes {}, draws {}, dispatches {}, copies {}, clears {}, barriers {})",
            stats.events,
            stats.markers,
            stats.passes,
            stats.draws,
            stats.dispatches,
            stats.copies,
            stats.clears,
            stats.barriers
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
    let content_bytes: u64 = capture
        .contents
        .values()
        .map(|content| content.byte_len())
        .sum();
    rows.push((
        "content".to_owned(),
        format!(
            "{} resources, {}",
            capture.contents.len(),
            format_bytes(content_bytes)
        ),
    ));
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

pub fn events(capture: &Capture, frame: &Frame, only_draws: bool, limit: Option<usize>) -> String {
    let mut output = String::new();
    let mut shown = 0usize;
    for event in &frame.events {
        if only_draws && !matches!(event.kind, EventKind::Draw | EventKind::Dispatch) {
            continue;
        }
        if let Some(limit) = limit
            && shown >= limit
        {
            output.push_str(&format!(
                "... {} more events\n",
                frame.events.len().saturating_sub(shown)
            ));
            break;
        }
        let indent = "  ".repeat(event.depth as usize);
        let pipeline = match event.state.as_ref().and_then(|state| state.pipeline) {
            Some(pipeline) => format!("  [pipeline {}]", capture.object_label(pipeline)),
            None => String::new(),
        };
        let queue = match capture.queues.get(&event.queue) {
            Some(queue) => format!("q{}", queue.id),
            None => format!("q{}", event.queue),
        };
        output.push_str(&format!(
            "{:>5}  {:9}  {:>3}  {:12}  {indent}{}{pipeline}\n",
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

pub fn resources(capture: &Capture, kind: Option<&str>) -> String {
    let mut table = Table::new(&["id", "kind", "name", "content", "layout", "details"]);
    for entry in capture.objects.iter() {
        if let Some(filter) = kind
            && !kind_matches(entry, filter)
        {
            continue;
        }
        let content = capture
            .content(entry.id)
            .map(|content| format_bytes(content.byte_len()))
            .unwrap_or_default();
        let layout = capture
            .image_layout(entry.id)
            .and_then(names::image_layout)
            .unwrap_or("")
            .to_owned();
        table.row([
            entry.id.to_string(),
            entry.object.kind().name().to_owned(),
            identified(
                &entry.name,
                if entry.destroyed { "(destroyed)" } else { "" },
            ),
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
            Object::GraphicsPipeline(_) | Object::ComputePipeline(_)
        ),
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
        Object::Image(image) => format!(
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
        ),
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
            "{} / {}  address {}/{}/{}  anisotropy {}",
            names::filter(sampler.mag_filter).unwrap_or("unknown"),
            names::filter(sampler.min_filter).unwrap_or("unknown"),
            names::sampler_address_mode(sampler.address_u).unwrap_or("unknown"),
            names::sampler_address_mode(sampler.address_v).unwrap_or("unknown"),
            names::sampler_address_mode(sampler.address_w).unwrap_or("unknown"),
            sampler.anisotropy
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
        Object::RenderPass(pass) => format!(
            "{} attachments, {} subpasses",
            pass.attachments.len(),
            pass.subpass_count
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
        Object::PipelineLayout(layout) => format!(
            "{} set layouts, {} push constant bytes",
            layout.set_layouts.len(),
            layout.push_constant_size
        ),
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
    }
}

fn stage_summary(pipeline: &lampas_model::vulkan::GraphicsPipeline) -> String {
    pipeline
        .stages
        .iter()
        .map(|stage| format!("{}:{}", names::shader_stage(stage.stage), stage.entry_point))
        .collect::<Vec<_>>()
        .join(" ")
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
            Object::GraphicsPipeline(pipeline) => table.row([
                entry.id.to_string(),
                "graphics".to_owned(),
                stage_summary(pipeline),
                format!(
                    "topology {}  cull {}  depth {}/{}/{}  blend {}  samples {}",
                    names::primitive_topology(pipeline.topology).unwrap_or("unknown"),
                    names::cull_mode(pipeline.cull_mode),
                    pipeline.depth_test,
                    pipeline.depth_write,
                    names::compare_op(pipeline.depth_compare).unwrap_or("unknown"),
                    pipeline.blend_enabled.count_ones(),
                    pipeline.samples
                ),
            ]),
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
    for submission in capture.submissions() {
        let family = capture
            .queues
            .get(&submission.queue)
            .map(|queue| queue.family.to_string())
            .unwrap_or_else(|| "-".to_owned());
        table.row([
            submission.sequence.to_string(),
            "submit".to_owned(),
            submission.queue.to_string(),
            family,
            submission
                .command_buffers
                .iter()
                .map(|recording| capture.recording_label(*recording))
                .collect::<Vec<_>>()
                .join(", "),
            signals_summary(&submission.waits),
            signals_summary(&submission.signals),
        ]);
    }
    for present in capture.presents() {
        table.row([
            present.sequence.to_string(),
            "present".to_owned(),
            "-".to_owned(),
            "-".to_owned(),
            capture.object_label(present.image),
            format!("image index {}", present.image_index),
            format!("frame {}", present.frame_index),
        ]);
    }
    if table.is_empty() {
        return "no submissions were captured\n".to_owned();
    }
    table.render()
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

pub fn dump_shaders(capture: &Capture, directory: &Path) -> std::io::Result<usize> {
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
        std::fs::write(directory.join(format!("shader-{}.spv", entry.id)), bytes)?;
        written += 1;
    }
    Ok(written)
}

pub fn validate(path: &Path) -> Result<String, lampas_frame::Error> {
    let capture = Capture::load(path)?;
    let mut output = String::new();
    output.push_str(&format!("capture {} is valid\n", path.display()));
    let content_bytes: u64 = capture
        .contents
        .values()
        .map(|content| content.byte_len())
        .sum();
    output.push_str(&format!(
        "  api             {}\n  chunks          {}\n  payload         {}\n  resources       {}\n  content         {} in {} resources\n  events          {}\n  submissions     {} submits, {} presents\n  warnings        {}\n",
        capture.api.name(),
        capture.chunks,
        format_bytes(capture.stored_bytes),
        capture.objects.len(),
        format_bytes(content_bytes),
        capture.contents.len(),
        Frame::build(&capture).events.len(),
        capture.submissions().count(),
        capture.presents().count(),
        capture.warnings.len()
    ));
    Ok(output)
}
