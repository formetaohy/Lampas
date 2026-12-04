use std::path::Path;

use lampas_frame::{Capture, EventKind, Frame, ObjectEntry};
use lampas_model::vulkan::Object;
use lampas_model::vulkan::names;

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
                "{} in {} heaps",
                format_bytes(memory),
                device.memory_heaps.len()
            ),
        ));
    }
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
            "{} (markers {}, passes {}, draws {}, dispatches {}, copies {}, barriers {})",
            stats.events,
            stats.markers,
            stats.passes,
            stats.draws,
            stats.dispatches,
            stats.copies,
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
    let shader_words: usize = capture
        .objects
        .iter()
        .filter_map(|entry| match &entry.object {
            Object::Shader(shader) => Some(shader.code.len()),
            _ => None,
        })
        .sum();
    rows.push((
        "shaders".to_owned(),
        format!(
            "{} modules, {} bytes",
            capture
                .objects
                .iter()
                .filter(|entry| matches!(entry.object, Object::Shader(_)))
                .count(),
            shader_words * 4
        ),
    ));
    rows.push((
        "submissions".to_owned(),
        format!(
            "{} submits, {} presents",
            capture.submissions.len(),
            capture.presents.len()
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

fn api_version(value: u32) -> String {
    format!(
        "{}.{}.{}",
        value >> 22,
        (value >> 12) & 0x3ff,
        value & 0xfff
    )
}

pub fn events(capture: &Capture, frame: &Frame, only_draws: bool, limit: Option<usize>) -> String {
    let mut output = String::new();
    let mut shown = 0usize;
    for event in &frame.events {
        if only_draws && event.kind != EventKind::Draw {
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
        output.push_str(&format!(
            "{:>5}  {:12}  {indent}{}{pipeline}\n",
            event.id.raw(),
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
    let mut table = Table::new(&["id", "kind", "name", "details"]);
    for entry in capture.objects.iter() {
        let entry_kind = entry.object.kind().name();
        if let Some(filter) = kind
            && !kind_matches(entry, filter)
        {
            continue;
        }
        table.row([
            entry.id.to_string(),
            entry_kind.to_owned(),
            identified(
                &entry.name,
                if entry.destroyed { "(destroyed)" } else { "" },
            ),
            detail(capture, entry),
        ]);
    }
    if table.is_empty() {
        return "no resources matched\n".to_owned();
    }
    table.render()
}

fn kind_matches(entry: &ObjectEntry, filter: &str) -> bool {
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
        _ => false,
    }
}

fn detail(capture: &Capture, entry: &ObjectEntry) -> String {
    match &entry.object {
        Object::Buffer(buffer) => format!(
            "{}  usage {}",
            format_bytes(buffer.size),
            names::buffer_usage(buffer.usage)
        ),
        Object::Image(image) => format!(
            "{}x{}x{}  {}  {} mips  {} samples  {}  {}",
            image.extent[0],
            image.extent[1],
            image.extent[2],
            names::format(image.format).unwrap_or("unknown"),
            image.mip_levels,
            image.samples,
            names::image_usage(image.usage),
            names::image_tiling(image.tiling).unwrap_or("unknown")
        ),
        Object::ImageView(view) => format!(
            "{}  {}  {} base mip {} layers {}",
            capture.object_label(view.image),
            names::format(view.format).unwrap_or("unknown"),
            names::image_view_type(view.view_type).unwrap_or("unknown"),
            view.base_mip_level,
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

pub fn shaders(capture: &Capture) -> String {
    let mut table = Table::new(&["id", "name", "words", "bytes", "used as"]);
    for entry in capture.objects.iter() {
        let Object::Shader(shader) = &entry.object else {
            continue;
        };
        let mut used = Vec::new();
        for pipeline in capture.objects.iter() {
            match &pipeline.object {
                Object::GraphicsPipeline(graphics) => {
                    for stage in &graphics.stages {
                        if stage.module == entry.id {
                            used.push(format!(
                                "{}:{} ({})",
                                names::shader_stage(stage.stage),
                                stage.entry_point,
                                pipeline.id
                            ));
                        }
                    }
                }
                Object::ComputePipeline(compute) if compute.stage.module == entry.id => {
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
        table.row([
            entry.id.to_string(),
            identified(
                &entry.name,
                if entry.destroyed { "(destroyed)" } else { "" },
            ),
            shader.code.len().to_string(),
            (shader.code.len() * 4).to_string(),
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
                    "topology {}  cull {}  depth {}/{}/{}  blend {}",
                    names::primitive_topology(pipeline.topology).unwrap_or("unknown"),
                    names::cull_mode(pipeline.cull_mode),
                    pipeline.depth_test,
                    pipeline.depth_write,
                    names::compare_op(pipeline.depth_compare).unwrap_or("unknown"),
                    pipeline.blend_enabled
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
        let path = directory.join(format!("shader-{}.spv", entry.id));
        std::fs::write(path, bytes)?;
        written += 1;
    }
    Ok(written)
}

pub fn validate(path: &Path) -> Result<String, lampas_frame::Error> {
    let capture = Capture::load(path)?;
    let mut output = String::new();
    output.push_str(&format!("capture {} is valid\n", path.display()));
    output.push_str(&format!(
        "  api         {}\n  chunks      {}\n  payload     {}\n  resources   {}\n  events      {}\n  warnings    {}\n",
        capture.api.name(),
        capture.chunks,
        format_bytes(capture.stored_bytes),
        capture.objects.len(),
        Frame::build(&capture).events.len(),
        capture.warnings.len()
    ));
    Ok(output)
}
