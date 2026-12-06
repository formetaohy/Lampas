use std::path::Path;

use lampas_frame::{Capture, Event, EventKind, Frame};
use lampas_model::vulkan::names;
use lampas_model::vulkan::{Object, SemaphoreSignal};
use serde::Serialize;

pub fn encode<T: Serialize>(value: &T) -> Result<String, serde_json::Error> {
    let mut text = serde_json::to_string_pretty(value)?;
    text.push('\n');
    Ok(text)
}

#[derive(Serialize)]
pub struct NameVersion {
    pub name: String,
    pub version: u32,
}

#[derive(Serialize)]
pub struct HeapJson {
    pub size_bytes: u64,
    pub device_local: bool,
}

#[derive(Serialize)]
pub struct MemoryTypeJson {
    pub flags: String,
    pub heap: u32,
}

#[derive(Serialize)]
pub struct DeviceJson {
    pub index: u32,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub api_version: String,
    pub device_type: String,
    pub driver_name: String,
    pub driver_info: String,
    pub memory_heaps: Vec<HeapJson>,
    pub memory_types: Vec<MemoryTypeJson>,
}

#[derive(Serialize)]
pub struct QueueFamilyJson {
    pub index: u32,
    pub queue_count: u32,
    pub flags: String,
}

#[derive(Serialize)]
pub struct QueueJson {
    pub id: u32,
    pub family: u32,
    pub index: u32,
}

#[derive(Serialize)]
pub struct DeviceProfileJson {
    pub extensions: Vec<String>,
    pub feature_structures: Vec<FeatureJson>,
}

#[derive(Serialize)]
pub struct FeatureJson {
    pub structure: String,
    pub enabled_fields: Vec<usize>,
}

#[derive(Serialize)]
pub struct EventStatsJson {
    pub events: usize,
    pub markers: usize,
    pub passes: usize,
    pub draws: usize,
    pub dispatches: usize,
    pub copies: usize,
    pub clears: usize,
    pub barriers: usize,
    pub queries: usize,
    pub queues: usize,
}

#[derive(Serialize)]
pub struct ResourceCountJson {
    pub kind: String,
    pub count: usize,
}

#[derive(Serialize)]
pub struct SummaryJson {
    pub capture: String,
    pub api: String,
    pub size_bytes: u64,
    pub payload_bytes: u64,
    pub chunks: u64,
    pub tool_version: Option<String>,
    pub created_unix_seconds: Option<u64>,
    pub application: Option<NameVersion>,
    pub engine: Option<NameVersion>,
    pub executable: Option<String>,
    pub process_id: Option<u32>,
    pub devices: Vec<DeviceJson>,
    pub device_profile: Option<DeviceProfileJson>,
    pub queue_families: Vec<QueueFamilyJson>,
    pub queues: Vec<QueueJson>,
    pub frame: Option<u32>,
    pub events: EventStatsJson,
    pub resources: Vec<ResourceCountJson>,
    pub shader_modules: usize,
    pub shader_bytes: u64,
    pub submissions: usize,
    pub presents: usize,
    pub content_resources: usize,
    pub content_bytes: u64,
    pub overhead: Option<OverheadJson>,
    pub lossy_content: Vec<LossyJson>,
    pub warnings: Vec<String>,
    pub frame_warnings: Vec<String>,
}

#[derive(Serialize)]
pub struct LossyJson {
    pub resource: u32,
    pub stage: String,
    pub source_samples: u32,
    pub stored_samples: u32,
    pub resolve_mode: Option<String>,
}

#[derive(Serialize)]
pub struct OverheadJson {
    pub session_nanos: u64,
    pub content_nanos: u64,
    pub content_snapshots: u32,
    pub readback_bytes: u64,
    pub record_nanos: u64,
    pub record_commands: u64,
}

pub fn api_version(value: u32) -> String {
    format!(
        "{}.{}.{}",
        value >> 22,
        (value >> 12) & 0x3ff,
        value & 0xfff
    )
}

pub fn summary(capture: &Capture, path: &Path, frame: &Frame) -> SummaryJson {
    let stats = frame.stats();
    let mut counts: std::collections::BTreeMap<&'static str, usize> =
        std::collections::BTreeMap::new();
    let mut shader_modules = 0usize;
    let mut shader_bytes = 0u64;
    for entry in capture.objects.iter() {
        *counts.entry(entry.object.kind().name()).or_insert(0) += 1;
        if let Object::Shader(shader) = &entry.object {
            shader_modules += 1;
            shader_bytes += (shader.code.len() * 4) as u64;
        }
    }
    let devices = capture
        .physical_devices
        .iter()
        .map(|device| DeviceJson {
            index: device.index,
            name: device.name.clone(),
            vendor_id: device.vendor_id,
            device_id: device.device_id,
            driver_version: device.driver_version,
            api_version: api_version(device.api_version),
            device_type: names::physical_device_type(device.device_type)
                .unwrap_or("unknown")
                .to_owned(),
            driver_name: device.driver_name.clone(),
            driver_info: device.driver_info.clone(),
            memory_heaps: device
                .memory_heaps
                .iter()
                .map(|heap| HeapJson {
                    size_bytes: heap.size,
                    device_local: heap.device_local,
                })
                .collect(),
            memory_types: device
                .memory_types
                .iter()
                .map(|memory_type| MemoryTypeJson {
                    flags: names::memory_property(memory_type.flags),
                    heap: memory_type.heap,
                })
                .collect(),
        })
        .collect();
    let mut queue_families = Vec::new();
    let mut device_profile = None;
    if let Some(device) = capture.devices.first() {
        queue_families = device
            .queue_families
            .iter()
            .map(|family| QueueFamilyJson {
                index: family.index,
                queue_count: family.queue_count,
                flags: names::queue_flag(family.flags),
            })
            .collect();
        device_profile = Some(DeviceProfileJson {
            extensions: device.enabled_extensions.clone(),
            feature_structures: device
                .enabled_features
                .iter()
                .map(|block| FeatureJson {
                    structure: block.name.clone(),
                    enabled_fields: block.enabled().collect(),
                })
                .collect(),
        });
    }
    let queues = capture
        .queues
        .values()
        .map(|queue| QueueJson {
            id: queue.id,
            family: queue.family,
            index: queue.index,
        })
        .collect();
    let information = capture.info.as_ref();
    SummaryJson {
        capture: path.display().to_string(),
        api: capture.api.name().to_owned(),
        size_bytes: capture.file_bytes,
        payload_bytes: capture.stored_bytes,
        chunks: capture.chunks,
        tool_version: information.map(|info| info.tool_version.clone()),
        created_unix_seconds: information.map(|info| info.started_unix_seconds),
        application: information.map(|info| NameVersion {
            name: info.app_name.clone(),
            version: info.app_version,
        }),
        engine: information.map(|info| NameVersion {
            name: info.engine_name.clone(),
            version: info.engine_version,
        }),
        executable: information.map(|info| info.executable.clone()),
        process_id: information.map(|info| info.process_id),
        devices,
        device_profile,
        queue_families,
        queues,
        frame: capture.frame_index(),
        events: EventStatsJson {
            events: stats.events,
            markers: stats.markers,
            passes: stats.passes,
            draws: stats.draws,
            dispatches: stats.dispatches,
            copies: stats.copies,
            clears: stats.clears,
            barriers: stats.barriers,
            queries: stats.queries,
            queues: stats.queues,
        },
        resources: counts
            .into_iter()
            .map(|(kind, count)| ResourceCountJson {
                kind: kind.to_owned(),
                count,
            })
            .collect(),
        shader_modules,
        shader_bytes,
        submissions: capture.submissions().count(),
        presents: capture.presents().count(),
        content_resources: capture.content_count(),
        content_bytes: capture.content_bytes(),
        lossy_content: capture
            .lossy_content()
            .iter()
            .map(|entry| LossyJson {
                resource: entry.resource.raw(),
                stage: entry.stage.name().to_owned(),
                source_samples: entry.source_samples,
                stored_samples: entry.samples.stored_samples(),
                resolve_mode: entry
                    .samples
                    .resolve_mode()
                    .map(|mode| mode.name().to_owned()),
            })
            .collect(),
        overhead: capture.overhead.map(|overhead| OverheadJson {
            session_nanos: overhead.session_nanos,
            content_nanos: overhead.content_nanos,
            content_snapshots: overhead.content_snapshots,
            readback_bytes: overhead.readback_bytes,
            record_nanos: overhead.record_nanos,
            record_commands: overhead.record_commands,
        }),
        warnings: capture.warnings.clone(),
        frame_warnings: frame.warnings.clone(),
    }
}

#[derive(Serialize)]
pub struct DescriptorJson {
    pub set: u32,
    pub binding: u32,
    pub array_index: u32,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sampler: Option<u32>,
    pub offset: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
    pub label: String,
}

#[derive(Serialize)]
pub struct VertexBufferJson {
    pub binding: u32,
    pub buffer: u32,
    pub offset: u64,
    pub size: Option<u64>,
    pub stride: Option<u64>,
}

#[derive(Serialize)]
pub struct IndexBufferJson {
    pub buffer: u32,
    pub offset: u64,
    pub index_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub size: Option<u64>,
}

#[derive(Serialize)]
pub struct DrawStateJson {
    pub pipeline: Option<u32>,
    pub compute_pipeline: Option<u32>,
    pub vertex_buffers: Vec<VertexBufferJson>,
    pub index_buffer: Option<IndexBufferJson>,
    pub viewports: Vec<[f32; 6]>,
    pub scissors: Vec<[i32; 4]>,
    pub dynamic_states: Vec<String>,
    pub push_constant_bytes: usize,
    pub descriptors: Vec<DescriptorJson>,
}

#[derive(Serialize)]
pub struct UsageEntryJson {
    pub event: u32,
    pub kind: String,
    pub access: &'static str,
    pub label: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_layout: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layout: Option<String>,
}

#[derive(Serialize)]
pub struct UsageJson {
    pub resource: u32,
    pub name: String,
    pub kind: String,
    pub events: Vec<UsageEntryJson>,
}

pub fn usage(capture: &Capture, frame: &Frame, resource: lampas_core::ObjectId) -> UsageJson {
    let entry = capture.objects.get(resource);
    UsageJson {
        resource: resource.raw(),
        name: entry.map(|entry| entry.name.clone()).unwrap_or_default(),
        kind: entry
            .map(|entry| entry.object.kind().name().to_owned())
            .unwrap_or_default(),
        events: frame
            .events
            .iter()
            .flat_map(|event| {
                event
                    .edges
                    .iter()
                    .filter(|edge| edge.resource == resource)
                    .map(|edge| UsageEntryJson {
                        event: event.id.raw(),
                        kind: event.kind.name().to_owned(),
                        access: edge.access.name(),
                        label: event.label.clone(),
                        previous_layout: edge.previous_layout.map(|layout| {
                            names::image_layout(layout).unwrap_or("unknown").to_owned()
                        }),
                        layout: edge.layout.map(|layout| {
                            names::image_layout(layout).unwrap_or("unknown").to_owned()
                        }),
                    })
            })
            .collect(),
    }
}

#[derive(Serialize)]
pub struct SideCountJson {
    pub left: u64,
    pub right: u64,
    pub same: bool,
}

#[derive(Serialize)]
pub struct ResourceKeyJson {
    pub id: u32,
    pub kind: String,
    pub name: String,
    pub ordinal: u32,
}

#[derive(Serialize)]
pub struct DiffJson {
    pub left: String,
    pub right: String,
    pub api: SideCountJson,
    pub submissions: SideCountJson,
    pub events: SideCountJson,
    pub draws: SideCountJson,
    pub dispatches: SideCountJson,
    pub resources: SideCountJson,
    pub shader_bytes: SideCountJson,
    pub content_bytes: SideCountJson,
    pub warnings: SideCountJson,
    pub resources_only_left: Vec<ResourceKeyJson>,
    pub resources_only_right: Vec<ResourceKeyJson>,
}

pub fn diff(
    left: &Capture,
    left_path: &std::path::Path,
    right: &Capture,
    right_path: &std::path::Path,
    difference: &crate::report::Difference,
) -> DiffJson {
    let api = SideCountJson {
        left: u64::from(left.api.code()),
        right: u64::from(right.api.code()),
        same: left.api == right.api,
    };
    DiffJson {
        left: left_path.display().to_string(),
        right: right_path.display().to_string(),
        api,
        submissions: SideCountJson {
            left: difference.submissions.0 as u64,
            right: difference.submissions.1 as u64,
            same: difference.submissions.0 == difference.submissions.1,
        },
        events: SideCountJson {
            left: difference.events.0 as u64,
            right: difference.events.1 as u64,
            same: difference.events.0 == difference.events.1,
        },
        draws: SideCountJson {
            left: difference.draws.0 as u64,
            right: difference.draws.1 as u64,
            same: difference.draws.0 == difference.draws.1,
        },
        dispatches: SideCountJson {
            left: difference.dispatches.0 as u64,
            right: difference.dispatches.1 as u64,
            same: difference.dispatches.0 == difference.dispatches.1,
        },
        resources: SideCountJson {
            left: difference.resources.0 as u64,
            right: difference.resources.1 as u64,
            same: difference.resources.0 == difference.resources.1,
        },
        shader_bytes: SideCountJson {
            left: difference.shader_bytes.0,
            right: difference.shader_bytes.1,
            same: difference.shader_bytes.0 == difference.shader_bytes.1,
        },
        content_bytes: SideCountJson {
            left: difference.content_bytes.0,
            right: difference.content_bytes.1,
            same: difference.content_bytes.0 == difference.content_bytes.1,
        },
        warnings: SideCountJson {
            left: difference.warnings.0 as u64,
            right: difference.warnings.1 as u64,
            same: difference.warnings.0 == difference.warnings.1,
        },
        resources_only_left: difference
            .resources_only_left
            .iter()
            .map(|key| ResourceKeyJson {
                id: key.id,
                kind: key.kind.to_owned(),
                name: key.name.clone(),
                ordinal: key.ordinal,
            })
            .collect(),
        resources_only_right: difference
            .resources_only_right
            .iter()
            .map(|key| ResourceKeyJson {
                id: key.id,
                kind: key.kind.to_owned(),
                name: key.name.clone(),
                ordinal: key.ordinal,
            })
            .collect(),
    }
}

#[derive(Serialize)]
pub struct TimingSpanJson {
    pub event: u32,
    pub label: String,
    pub pool: u32,
    pub depth: u32,
    pub begin: u32,
    pub end: u32,
    pub start_nanoseconds: f64,
    pub nanoseconds: f64,
}

#[derive(Serialize)]
pub struct TimingCounterJson {
    pub event: u32,
    pub label: String,
    pub pool: u32,
    pub query: u32,
    pub statistics: Vec<TimingStatisticJson>,
}

#[derive(Serialize)]
pub struct TimingStatisticJson {
    pub name: &'static str,
    pub value: u64,
}

#[derive(Serialize)]
pub struct TimingMarkerJson {
    pub event: u32,
    pub label: String,
    pub pool: u32,
    pub query: u32,
}

#[derive(Serialize)]
pub struct TimingPointJson {
    pub event: u32,
    pub label: String,
    pub pool: u32,
    pub query: u32,
    pub nanoseconds: Option<f64>,
}

#[derive(Serialize)]
pub struct TimingJson {
    pub available: bool,
    pub device: Option<u32>,
    pub period: Option<f32>,
    pub valid_bits: Option<u32>,
    pub wall_clock_offset_nanoseconds: Option<i64>,
    pub max_deviation: Option<u64>,
    pub total_nanoseconds: f64,
    pub spans: Vec<TimingSpanJson>,
    pub points: Vec<TimingPointJson>,
    pub counters: Vec<TimingCounterJson>,
    pub unpaired: Vec<TimingMarkerJson>,
    pub unavailable: Vec<TimingMarkerJson>,
}

pub fn timing(capture: &Capture, frame: &Frame) -> TimingJson {
    let Some(timing) = lampas_frame::Timing::measure(capture, frame) else {
        return TimingJson {
            available: false,
            device: None,
            period: None,
            valid_bits: None,
            wall_clock_offset_nanoseconds: None,
            max_deviation: None,
            total_nanoseconds: 0.0,
            spans: Vec::new(),
            points: Vec::new(),
            counters: Vec::new(),
            unpaired: Vec::new(),
            unavailable: Vec::new(),
        };
    };
    let describe = |entry: &lampas_frame::Marker| TimingMarkerJson {
        event: entry.event,
        label: entry.label.clone(),
        pool: entry.pool.raw(),
        query: entry.query,
    };
    TimingJson {
        available: !timing.spans.is_empty()
            || timing
                .points
                .iter()
                .any(|point| point.nanoseconds.is_some())
            || !timing.counters.is_empty(),
        device: timing.device,
        period: timing.period,
        valid_bits: timing.valid_bits,
        wall_clock_offset_nanoseconds: timing.wall_clock_offset_nanoseconds,
        max_deviation: timing.max_deviation,
        total_nanoseconds: timing.total_nanoseconds(),
        spans: timing
            .spans
            .iter()
            .map(|span| TimingSpanJson {
                event: span.event,
                label: span.label.clone(),
                pool: span.pool.raw(),
                depth: span.depth,
                begin: span.begin,
                end: span.end,
                start_nanoseconds: span.start_nanoseconds,
                nanoseconds: span.nanoseconds,
            })
            .collect(),
        points: timing
            .points
            .iter()
            .map(|point| TimingPointJson {
                event: point.event,
                label: point.label.clone(),
                pool: point.pool.raw(),
                query: point.query,
                nanoseconds: point.nanoseconds,
            })
            .collect(),
        counters: timing
            .counters
            .iter()
            .map(|counter| TimingCounterJson {
                event: counter.event,
                label: counter.label.clone(),
                pool: counter.pool.raw(),
                query: counter.query,
                statistics: counter
                    .statistics
                    .iter()
                    .map(|(name, value)| TimingStatisticJson {
                        name,
                        value: *value,
                    })
                    .collect(),
            })
            .collect(),
        unpaired: timing.unpaired.iter().map(describe).collect(),
        unavailable: timing.unavailable.iter().map(describe).collect(),
    }
}

#[derive(Serialize)]
pub struct ValidateJson {
    pub capture: String,
    pub valid: bool,
    pub api: String,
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
    pub categories: Vec<ValidateCategoryJson>,
}

#[derive(Serialize)]
pub struct ValidateCategoryJson {
    pub category: &'static str,
    pub chunks: u64,
}

pub fn validate(
    validation: &crate::report::Validation,
    path: &std::path::Path,
) -> Result<ValidateJson, crate::Error> {
    Ok(ValidateJson {
        capture: path.display().to_string(),
        valid: true,
        api: validation.api.to_owned(),
        chunks: validation.chunks,
        raw_bytes: validation.raw_bytes,
        stored_bytes: validation.stored_bytes,
        compressed_chunks: validation.compressed_chunks,
        ratio: validation.ratio,
        resources: validation.resources,
        content_bytes: validation.content_bytes,
        content_resources: validation.content_resources,
        events: validation.events,
        submissions: validation.submissions,
        presents: validation.presents,
        warnings: validation.warnings,
        frame_warnings: validation.frame_warnings,
        categories: validation
            .categories
            .iter()
            .map(|(category, chunks)| ValidateCategoryJson {
                category,
                chunks: *chunks,
            })
            .collect(),
    })
}

#[derive(Serialize)]
pub struct ResourceEdgeJson {
    pub resource: u32,
    pub label: String,
    pub access: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub previous_layout: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub layout: Option<String>,
}

#[derive(Serialize)]
pub struct AttachmentJson {
    pub index: u32,
    pub view: u32,
    pub image: u32,
    pub resolve: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resolve_mode: Option<String>,
    pub format: Option<String>,
    pub usage: String,
    pub layout: String,
    pub load_op: String,
    pub store_op: String,
    pub clear: String,
}

#[derive(Serialize)]
pub struct EventJson {
    pub id: u32,
    pub parent: Option<u32>,
    pub depth: u32,
    pub kind: String,
    pub queue: u32,
    pub submission: u64,
    pub label: String,
    pub pipeline: Option<u32>,
    pub targets: Vec<u32>,
    pub depth_target: Option<u32>,
    pub render_area: [u32; 4],
    pub edges: Vec<ResourceEdgeJson>,
    pub attachments: Vec<AttachmentJson>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub state: Option<DrawStateJson>,
}

#[derive(Serialize)]
pub struct EventsJson {
    pub truncated: bool,
    pub events: Vec<EventJson>,
}

pub fn events(
    capture: &Capture,
    frame: &Frame,
    only_draws: bool,
    limit: Option<usize>,
) -> EventsJson {
    let mut entries = Vec::new();
    let mut truncated = false;
    for event in &frame.events {
        if only_draws && !matches!(event.kind, EventKind::Draw | EventKind::Dispatch) {
            continue;
        }
        if let Some(limit) = limit
            && entries.len() >= limit
        {
            truncated = true;
            break;
        }
        entries.push(event_json(capture, frame, event));
    }
    EventsJson {
        truncated,
        events: entries,
    }
}

pub fn event(capture: &Capture, frame: &Frame, id: u32) -> Option<EventJson> {
    frame
        .events
        .iter()
        .find(|event| event.id.raw() == id)
        .map(|event| event_json(capture, frame, event))
}

fn event_json(capture: &Capture, frame: &Frame, event: &Event) -> EventJson {
    let state = event.state.as_ref().map(|state| DrawStateJson {
        pipeline: state.pipeline.map(|pipeline| pipeline.raw()),
        compute_pipeline: state.compute_pipeline.map(|pipeline| pipeline.raw()),
        vertex_buffers: state
            .vertex_buffers
            .iter()
            .map(|binding| VertexBufferJson {
                binding: binding.binding,
                buffer: binding.buffer.raw(),
                offset: binding.offset,
                size: binding.size,
                stride: binding.stride,
            })
            .collect(),
        index_buffer: state.index_buffer.as_ref().map(|index| IndexBufferJson {
            buffer: index.buffer.raw(),
            offset: index.offset,
            index_type: names::index_type(index.index_type)
                .unwrap_or("unknown")
                .to_owned(),
            size: index.size,
        }),
        viewports: state
            .viewports
            .iter()
            .map(|viewport| {
                [
                    viewport.x,
                    viewport.y,
                    viewport.width,
                    viewport.height,
                    viewport.min_depth,
                    viewport.max_depth,
                ]
            })
            .collect(),
        scissors: state
            .scissors
            .iter()
            .map(|rect| {
                [
                    rect.offset[0],
                    rect.offset[1],
                    rect.extent[0] as i32,
                    rect.extent[1] as i32,
                ]
            })
            .collect(),
        dynamic_states: state
            .sorted_dynamic()
            .into_iter()
            .map(crate::report::dynamic_label)
            .collect(),
        push_constant_bytes: state
            .push_constants
            .iter()
            .map(|range| range.data.len())
            .sum(),
        descriptors: event
            .descriptors(capture)
            .into_iter()
            .map(|binding| DescriptorJson {
                set: binding.slot,
                binding: binding.binding,
                array_index: binding.array_index,
                resource: binding.resource.map(|resource| resource.raw()),
                sampler: binding.secondary.map(|sampler| sampler.raw()),
                offset: binding.offset,
                size: binding.size,
                label: binding.label,
            })
            .collect(),
    });
    let edges = event
        .edges
        .iter()
        .map(|edge| ResourceEdgeJson {
            resource: edge.resource.raw(),
            label: capture.object_label(edge.resource),
            access: edge.access.name(),
            previous_layout: edge
                .previous_layout
                .map(|layout| names::image_layout(layout).unwrap_or("unknown").to_owned()),
            layout: edge
                .layout
                .map(|layout| names::image_layout(layout).unwrap_or("unknown").to_owned()),
        })
        .collect();
    let attachments = event
        .attachments
        .iter()
        .map(|attachment| AttachmentJson {
            index: attachment.index,
            view: attachment.view.raw(),
            image: attachment.image.raw(),
            resolve: attachment.resolve.map(|resolve| resolve.raw()),
            resolve_mode: attachment
                .resolve_mode
                .map(|mode| names::resolve_mode(mode).unwrap_or("unknown").to_owned()),
            format: attachment.format.map(|format| format.to_string()),
            usage: attachment.usage.name().to_owned(),
            layout: names::image_layout(attachment.layout)
                .unwrap_or("unknown")
                .to_owned(),
            load_op: names::attachment_load_op(attachment.load_op)
                .unwrap_or("unknown")
                .to_owned(),
            store_op: names::attachment_store_op(attachment.store_op)
                .unwrap_or("unknown")
                .to_owned(),
            clear: attachment.clear.summary(),
        })
        .collect();
    EventJson {
        id: event.id.raw(),
        parent: event.parent.map(|parent| frame.events[parent].id.raw()),
        depth: event.depth,
        kind: event.kind.name().to_owned(),
        queue: event.queue,
        submission: event.submission,
        label: event.label.clone(),
        pipeline: event.pipeline.map(|pipeline| pipeline.raw()),
        targets: event.targets.iter().map(|target| target.raw()).collect(),
        depth_target: event.depth_target.map(|target| target.raw()),
        render_area: event.render_area,
        edges,
        attachments,
        state,
    }
}

#[derive(Serialize)]
pub struct LayoutRangeJson {
    pub aspect: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub layout: String,
}

#[derive(Serialize)]
pub struct ResourceJson {
    pub id: u32,
    pub kind: String,
    pub name: String,
    pub destroyed: bool,
    pub layout: Option<String>,
    pub layout_ranges: Vec<LayoutRangeJson>,
    pub content_bytes: Option<u64>,
    pub detail: String,
}

#[derive(Serialize)]
pub struct ResourcesJson {
    pub resources: Vec<ResourceJson>,
}

#[derive(Serialize)]
pub struct ReplayComparisonJson {
    pub identical: bool,
    pub total_bytes: u64,
    pub differing_bytes: u64,
    pub max_difference: u8,
    pub first_difference: Option<u64>,
}

#[derive(Serialize)]
pub struct ReplayQueryJson {
    pub verified: usize,
    pub mismatched: usize,
    pub unavailable: usize,
}

#[derive(Serialize)]
pub struct ReplayJson {
    pub capture: String,
    pub device: String,
    pub image: u32,
    pub width: u32,
    pub height: u32,
    pub format: String,
    pub submissions: usize,
    pub command_buffers: usize,
    pub boundary: Option<u32>,
    pub output: Option<String>,
    pub comparison: Option<ReplayComparisonJson>,
    pub queries: ReplayQueryJson,
    pub warnings: Vec<String>,
}

pub fn replay(
    report: &lampas_replay::Report,
    capture: &std::path::Path,
    output: Option<&std::path::Path>,
) -> ReplayJson {
    ReplayJson {
        capture: capture.display().to_string(),
        device: report.device.clone(),
        image: report.image.raw(),
        width: report.width,
        height: report.height,
        format: report.format.name().to_owned(),
        submissions: report.submissions,
        command_buffers: report.command_buffers,
        boundary: report.boundary,
        output: output.map(|path| path.display().to_string()),
        comparison: report
            .comparison
            .as_ref()
            .map(|comparison| ReplayComparisonJson {
                identical: comparison.identical,
                total_bytes: comparison.total_bytes,
                differing_bytes: comparison.differing_bytes,
                max_difference: comparison.max_difference,
                first_difference: comparison.first_difference,
            }),
        queries: ReplayQueryJson {
            verified: report.queries.verified,
            mismatched: report.queries.mismatched,
            unavailable: report.queries.unavailable,
        },
        warnings: report.warnings.clone(),
    }
}

pub fn resources(
    capture: &Capture,
    kind: Option<&str>,
    filter: Option<&std::collections::BTreeSet<lampas_core::ObjectId>>,
) -> ResourcesJson {
    let mut entries = Vec::new();
    for entry in capture.objects.iter() {
        if let Some(filter) = kind
            && !crate::report::kind_matches(entry, filter)
        {
            continue;
        }
        if let Some(allowed) = filter
            && !allowed.contains(&entry.id)
        {
            continue;
        }
        let layout = crate::report::layout_summary(capture, entry.id);
        let layout = (!layout.is_empty()).then_some(layout);
        let layout_ranges: Vec<LayoutRangeJson> = capture
            .image_layouts(entry.id)
            .iter()
            .map(|range| LayoutRangeJson {
                aspect: range.range.aspect,
                base_mip_level: range.range.base_mip_level,
                level_count: range.range.level_count,
                base_array_layer: range.range.base_array_layer,
                layer_count: range.range.layer_count,
                layout: names::image_layout(range.layout)
                    .unwrap_or("unknown")
                    .to_owned(),
            })
            .collect();
        entries.push(ResourceJson {
            id: entry.id.raw(),
            kind: entry.object.kind().name().to_owned(),
            name: entry.name.clone(),
            destroyed: entry.destroyed,
            layout,
            layout_ranges,
            content_bytes: capture.preferred_content_size(entry.id),
            detail: crate::report::detail(capture, entry),
        });
    }
    ResourcesJson { resources: entries }
}

#[derive(Serialize)]
pub struct EntryPointJson {
    pub name: String,
    pub stage: String,
    pub workgroup_size: [u32; 3],
}

#[derive(Serialize)]
pub struct BindingJson {
    pub group: u32,
    pub binding: u32,
    pub kind: String,
    pub name: String,
    pub buffer_size: Option<u32>,
}

#[derive(Serialize)]
pub struct ShaderJson {
    pub id: u32,
    pub name: String,
    pub words: usize,
    pub bytes: usize,
    pub used_as: Vec<String>,
    pub entry_points: Vec<EntryPointJson>,
    pub bindings: Vec<BindingJson>,
    pub push_constant_bytes: u32,
    pub reflection_error: Option<String>,
}

#[derive(Serialize)]
pub struct ShadersJson {
    pub shaders: Vec<ShaderJson>,
}

pub fn shaders(capture: &Capture) -> ShadersJson {
    let mut entries = Vec::new();
    for entry in capture.objects.iter() {
        let Object::Shader(shader) = &entry.object else {
            continue;
        };
        let reflection = lampas_shader::Reflection::parse(&shader.code);
        let (entry_points, bindings, push_constant_bytes, error) = match &reflection {
            Ok(reflection) => (
                reflection
                    .entry_points
                    .iter()
                    .map(|point| EntryPointJson {
                        name: point.name.clone(),
                        stage: point.stage.name().to_owned(),
                        workgroup_size: point.workgroup_size,
                    })
                    .collect(),
                reflection
                    .bindings
                    .iter()
                    .map(|binding| BindingJson {
                        group: binding.group,
                        binding: binding.binding,
                        kind: binding.kind.name().to_owned(),
                        name: binding.name.clone(),
                        buffer_size: binding.buffer_size,
                    })
                    .collect(),
                reflection.push_constant_bytes,
                None,
            ),
            Err(error) => (Vec::new(), Vec::new(), 0, Some(error.to_string())),
        };
        entries.push(ShaderJson {
            id: entry.id.raw(),
            name: entry.name.clone(),
            words: shader.code.len(),
            bytes: shader.code.len() * 4,
            used_as: crate::report::shader_usage(capture, entry.id),
            entry_points,
            bindings,
            push_constant_bytes,
            reflection_error: error,
        });
    }
    ShadersJson { shaders: entries }
}

#[derive(Serialize)]
pub struct StageJson {
    pub stage: String,
    pub entry_point: String,
    pub module: u32,
}

#[derive(Serialize)]
pub struct PipelineJson {
    pub id: u32,
    pub kind: String,
    pub stages: Vec<StageJson>,
    pub topology: String,
    pub cull_mode: String,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: String,
    pub blend_attachments: u32,
    pub samples: u32,
    pub vertex_attributes: usize,
    pub dynamic_states: Vec<String>,
    pub libraries: Vec<u32>,
    pub library_interfaces: u32,
    pub library: bool,
}

#[derive(Serialize)]
pub struct PipelinesJson {
    pub pipelines: Vec<PipelineJson>,
}

pub fn pipelines(capture: &Capture) -> PipelinesJson {
    let mut entries = Vec::new();
    for entry in capture.objects.iter() {
        match &entry.object {
            Object::GraphicsPipeline(pipeline) => entries.push(PipelineJson {
                id: entry.id.raw(),
                kind: "graphics".to_owned(),
                stages: pipeline
                    .stages
                    .iter()
                    .map(|stage| StageJson {
                        stage: names::shader_stage(stage.stage),
                        entry_point: stage.entry_point.clone(),
                        module: stage.module.raw(),
                    })
                    .collect(),
                topology: names::primitive_topology(pipeline.topology)
                    .unwrap_or("unknown")
                    .to_owned(),
                cull_mode: names::cull_mode(pipeline.cull_mode),
                depth_test: pipeline.depth_test,
                depth_write: pipeline.depth_write,
                depth_compare: names::compare_op(pipeline.depth_compare)
                    .unwrap_or("unknown")
                    .to_owned(),
                blend_attachments: pipeline.blend_attachment_mask().count_ones(),
                samples: pipeline.samples,
                vertex_attributes: pipeline.vertex_attributes.len(),
                dynamic_states: pipeline
                    .dynamic_states
                    .iter()
                    .map(|state| names::dynamic_state(*state).unwrap_or("unknown").to_owned())
                    .collect(),
                libraries: pipeline
                    .libraries
                    .iter()
                    .map(|library| library.raw())
                    .collect(),
                library_interfaces: pipeline.library_flags,
                library: pipeline.is_library(),
            }),
            Object::ComputePipeline(pipeline) => entries.push(PipelineJson {
                id: entry.id.raw(),
                kind: "compute".to_owned(),
                stages: vec![StageJson {
                    stage: names::shader_stage(pipeline.stage.stage),
                    entry_point: pipeline.stage.entry_point.clone(),
                    module: pipeline.stage.module.raw(),
                }],
                topology: String::new(),
                cull_mode: String::new(),
                depth_test: false,
                depth_write: false,
                depth_compare: String::new(),
                blend_attachments: 0,
                samples: 0,
                vertex_attributes: 0,
                dynamic_states: Vec::new(),
                libraries: Vec::new(),
                library_interfaces: 0,
                library: false,
            }),
            _ => {}
        }
    }
    PipelinesJson { pipelines: entries }
}

#[derive(Serialize)]
pub struct SemaphoreJson {
    pub semaphore: u32,
    pub value: u64,
    pub stage_mask: u64,
}

#[derive(Serialize)]
pub struct RecordingJson {
    pub buffer: u32,
    pub recording: u32,
}

#[derive(Serialize)]
pub struct SubmitJson {
    pub sequence: u64,
    pub queue: u32,
    pub queue_family: Option<u32>,
    pub descriptor_sequence: u64,
    pub command_buffers: Vec<RecordingJson>,
    pub waits: Vec<SemaphoreJson>,
    pub signals: Vec<SemaphoreJson>,
}

#[derive(Serialize)]
pub struct PresentSwapchainJson {
    pub swapchain: u32,
    pub image: u32,
    pub image_index: u32,
}

#[derive(Serialize)]
pub struct PresentJson {
    pub sequence: u64,
    pub queue: u32,
    pub frame_index: u32,
    pub present_id: u64,
    pub swapchains: Vec<PresentSwapchainJson>,
    pub waits: Vec<SemaphoreJson>,
}

#[derive(Serialize)]
pub struct SubmissionsJson {
    pub submissions: Vec<SubmitJson>,
    pub presents: Vec<PresentJson>,
    pub host_events: Vec<HostEventJson>,
}

#[derive(Serialize)]
pub struct HostEventJson {
    pub sequence: u64,
    pub event: u32,
    pub set: bool,
}

fn semaphore_json(signals: &[SemaphoreSignal]) -> Vec<SemaphoreJson> {
    signals
        .iter()
        .map(|signal| SemaphoreJson {
            semaphore: signal.semaphore.raw(),
            value: signal.value,
            stage_mask: signal.stage_mask,
        })
        .collect()
}

pub fn submissions(capture: &Capture) -> SubmissionsJson {
    let submissions = capture
        .submissions()
        .map(|submission| SubmitJson {
            sequence: submission.sequence,
            queue: submission.queue,
            queue_family: capture
                .queues
                .get(&submission.queue)
                .map(|queue| queue.family),
            descriptor_sequence: submission.descriptor_sequence,
            command_buffers: submission
                .command_buffers
                .iter()
                .map(|recording| RecordingJson {
                    buffer: recording.buffer.raw(),
                    recording: recording.recording,
                })
                .collect(),
            waits: semaphore_json(&submission.waits),
            signals: semaphore_json(&submission.signals),
        })
        .collect();
    let presents = capture
        .presents()
        .map(|present| PresentJson {
            sequence: present.sequence,
            queue: present.queue,
            frame_index: present.frame_index,
            present_id: present.present_id,
            swapchains: present
                .swapchains
                .iter()
                .map(|entry| PresentSwapchainJson {
                    swapchain: entry.swapchain.raw(),
                    image: entry.image.raw(),
                    image_index: entry.image_index,
                })
                .collect(),
            waits: semaphore_json(&present.waits),
        })
        .collect();
    let host_events = capture
        .host_events()
        .map(|event| HostEventJson {
            sequence: event.sequence,
            event: event.event.raw(),
            set: event.set,
        })
        .collect();
    SubmissionsJson {
        submissions,
        presents,
        host_events,
    }
}
