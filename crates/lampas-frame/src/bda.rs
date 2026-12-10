use std::collections::BTreeMap;

use lampas_core::ObjectId;
use lampas_model::vulkan::Object;

use crate::capture::Capture;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SnapshotRoute {
    Device,
    Host,
}

pub struct BdaModel {
    pipeline_stages: BTreeMap<ObjectId, Vec<(u32, u64)>>,
    object_stages: BTreeMap<ObjectId, u64>,
    pub buffers: Vec<ObjectId>,
}

fn combine_stage(entries: &mut Vec<(u32, u64)>, flag: u32, bits: u64) {
    match entries.iter_mut().find(|(existing, _)| *existing == flag) {
        Some((_, mask)) => *mask |= bits,
        None => entries.push((flag, bits)),
    }
}

impl BdaModel {
    pub fn build(capture: &Capture) -> Self {
        let mut shaders: BTreeMap<ObjectId, bool> = BTreeMap::new();
        let mut object_stages: BTreeMap<ObjectId, u64> = BTreeMap::new();
        for entry in capture.objects.iter() {
            match &entry.object {
                Object::Shader(shader) => {
                    let writes =
                        lampas_shader::bda::classify(&shader.code) == lampas_shader::BdaUse::Writes;
                    shaders.insert(entry.id, writes);
                }
                Object::ShaderObject(object) => {
                    let words = shader_object_words(&object.code, object.code_type);
                    let writes =
                        lampas_shader::bda::classify(&words) == lampas_shader::BdaUse::Writes;
                    if writes {
                        object_stages
                            .insert(entry.id, crate::access::shader_stage_bits(object.stage));
                    }
                }
                _ => {}
            }
        }
        let mut pipeline_stages: BTreeMap<ObjectId, Vec<(u32, u64)>> = BTreeMap::new();
        for entry in capture.objects.iter() {
            let mut stages: Vec<(u32, u64)> = Vec::new();
            match &entry.object {
                Object::GraphicsPipeline(pipeline) => {
                    let mut visiting = Vec::new();
                    collect_graphics_stages(
                        capture,
                        &shaders,
                        pipeline,
                        &mut stages,
                        &mut visiting,
                    );
                }
                Object::ComputePipeline(pipeline) => {
                    if shaders
                        .get(&pipeline.stage.module)
                        .copied()
                        .unwrap_or(false)
                    {
                        combine_stage(
                            &mut stages,
                            pipeline.stage.stage,
                            crate::access::shader_stage_bits(pipeline.stage.stage),
                        );
                    }
                }
                Object::RayTracingPipeline(pipeline) => {
                    let mut visiting = Vec::new();
                    collect_ray_stages(capture, &shaders, pipeline, &mut stages, &mut visiting);
                }
                _ => {}
            }
            if !stages.is_empty() {
                pipeline_stages.insert(entry.id, stages);
            }
        }
        let buffers: Vec<ObjectId> = capture
            .buffer_addresses
            .iter()
            .filter_map(|(&buffer, _)| {
                match capture.objects.get(buffer).map(|entry| &entry.object) {
                    Some(Object::Buffer(record)) if record.size != 0 => Some(buffer),
                    _ => None,
                }
            })
            .collect();
        Self {
            pipeline_stages,
            object_stages,
            buffers,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.buffers.is_empty()
    }

    pub fn writes(&self, pipeline: Option<ObjectId>, objects: &BTreeMap<u32, ObjectId>) -> u64 {
        let mut mask = 0u64;
        if let Some(stages) = pipeline.and_then(|pipeline| self.pipeline_stages.get(&pipeline)) {
            for (flag, bits) in stages {
                if objects.contains_key(flag) {
                    continue;
                }
                mask |= bits;
            }
        }
        for object in objects.values() {
            if let Some(bits) = self.object_stages.get(object) {
                mask |= bits;
            }
        }
        mask
    }
}

fn shader_object_words(code: &[u8], code_type: u32) -> Vec<u32> {
    if code_type != 1 || !code.len().is_multiple_of(4) || code.is_empty() {
        return vec![0];
    }
    code.as_chunks::<4>()
        .0
        .iter()
        .map(|chunk| u32::from_le_bytes(*chunk))
        .collect()
}

fn module_writes(shaders: &BTreeMap<ObjectId, bool>, module: ObjectId) -> bool {
    shaders.get(&module).copied().unwrap_or(false)
}

fn collect_graphics_stages(
    capture: &Capture,
    shaders: &BTreeMap<ObjectId, bool>,
    pipeline: &lampas_model::vulkan::GraphicsPipeline,
    stages: &mut Vec<(u32, u64)>,
    visiting: &mut Vec<ObjectId>,
) {
    for stage in &pipeline.stages {
        if module_writes(shaders, stage.module) {
            combine_stage(
                stages,
                stage.stage,
                crate::access::shader_stage_bits(stage.stage),
            );
        }
    }
    for library in &pipeline.libraries {
        if visiting.contains(library) {
            continue;
        }
        visiting.push(*library);
        if let Some(entry) = capture.objects.get(*library)
            && let Object::GraphicsPipeline(library_pipeline) = &entry.object
        {
            collect_graphics_stages(capture, shaders, library_pipeline, stages, visiting);
        }
    }
}

fn collect_ray_stages(
    capture: &Capture,
    shaders: &BTreeMap<ObjectId, bool>,
    pipeline: &lampas_model::vulkan::RayTracingPipeline,
    stages: &mut Vec<(u32, u64)>,
    visiting: &mut Vec<ObjectId>,
) {
    for stage in &pipeline.stages {
        if module_writes(shaders, stage.module) {
            combine_stage(
                stages,
                stage.stage,
                crate::access::shader_stage_bits(stage.stage),
            );
        }
    }
    for library in &pipeline.libraries {
        if visiting.contains(library) {
            continue;
        }
        visiting.push(*library);
        if let Some(entry) = capture.objects.get(*library)
            && let Object::RayTracingPipeline(library_pipeline) = &entry.object
        {
            collect_ray_stages(capture, shaders, library_pipeline, stages, visiting);
        }
    }
}

pub fn host_write_intervals(capture: &Capture, frame: u32) -> BTreeMap<ObjectId, Vec<(u64, u64)>> {
    let mut intervals: BTreeMap<ObjectId, Vec<(u64, u64)>> = BTreeMap::new();
    for operation in &capture.frame_ops {
        let crate::capture::FrameOp::HostWrite(write) = operation else {
            continue;
        };
        if write.frame_index > frame {
            continue;
        }
        let end = write.memory_offset.saturating_add(write.data.len() as u64);
        if end <= write.memory_offset {
            continue;
        }
        intervals
            .entry(write.memory)
            .or_default()
            .push((write.memory_offset, end));
    }
    for ranges in intervals.values_mut() {
        ranges.sort_unstable();
        let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
        for &(start, end) in ranges.iter() {
            match merged.last_mut() {
                Some(last) if last.1 >= start => {
                    last.1 = last.1.max(end);
                }
                _ => merged.push((start, end)),
            }
        }
        *ranges = merged;
    }
    intervals
}

fn overlaps(ranges: &[(u64, u64)], start: u64, end: u64) -> bool {
    ranges.iter().any(|&(low, high)| low < end && start < high)
}

const PREINITIALIZED_LAYOUT: u32 = 8;

pub fn snapshot_route(
    capture: &Capture,
    frame: u32,
    resource: ObjectId,
    intervals: &BTreeMap<ObjectId, Vec<(u64, u64)>>,
) -> SnapshotRoute {
    match capture.objects.get(resource).map(|entry| &entry.object) {
        Some(Object::Buffer(buffer)) => {
            let host = buffer
                .memory
                .memory
                .and_then(|memory| intervals.get(&memory).map(|ranges| (ranges, memory)))
                .is_some_and(|(ranges, _)| {
                    let size = buffer.memory.size.max(buffer.size);
                    overlaps(
                        ranges,
                        buffer.memory.offset,
                        buffer.memory.offset.saturating_add(size),
                    )
                });
            match host {
                true => SnapshotRoute::Host,
                false => SnapshotRoute::Device,
            }
        }
        Some(Object::Memory(_)) => {
            let Some(ranges) = intervals.get(&resource) else {
                return SnapshotRoute::Device;
            };
            let snapshot_ranges: Vec<(u64, u64)> = capture
                .resource_content(frame, resource)
                .and_then(|content| content.at(lampas_model::vulkan::ContentStage::End))
                .map(|snapshot| match &snapshot.content {
                    lampas_model::vulkan::Content::Memory { ranges, .. } => ranges
                        .iter()
                        .map(|range| {
                            (
                                range.offset,
                                range.offset.saturating_add(range.data.len() as u64),
                            )
                        })
                        .collect(),
                    _ => Vec::new(),
                })
                .unwrap_or_default();
            let host = match snapshot_ranges.is_empty() {
                true => true,
                false => ranges.iter().any(|&(low, high)| {
                    snapshot_ranges
                        .iter()
                        .any(|&(start, end)| low < end && start < high)
                }),
            };
            match host {
                true => SnapshotRoute::Host,
                false => SnapshotRoute::Device,
            }
        }
        Some(Object::Image(_)) => {
            let host = capture.linear_images.contains_key(&resource)
                && capture.image_layouts.get(&resource).is_some_and(|layouts| {
                    layouts
                        .iter()
                        .any(|range| range.layout == PREINITIALIZED_LAYOUT)
                });
            match host {
                true => SnapshotRoute::Host,
                false => SnapshotRoute::Device,
            }
        }
        _ => SnapshotRoute::Device,
    }
}

pub fn end_snapshot_resources(capture: &Capture, frame: u32) -> Vec<(ObjectId, SnapshotRoute)> {
    let intervals = host_write_intervals(capture, frame);
    capture
        .content_summaries
        .iter()
        .filter(|&(key, _)| key.0 == frame && key.2 == lampas_model::vulkan::ContentStage::End)
        .map(|(key, _)| (key.1, snapshot_route(capture, frame, key.1, &intervals)))
        .collect()
}
