use std::collections::BTreeMap;

use lampas_core::ObjectId;

use crate::capture::{Capture, FrameOp};
use crate::span::ResourceSpan;

#[derive(Clone, Debug, Default)]
pub struct SparseResidency {
    pub memory_ranges: Vec<(ObjectId, u64, u64)>,
    pub resident_bytes: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct TexelPlacement {
    pub aspect: u32,
    pub mip_level: u32,
    pub array_layer: u32,
    pub memory: ObjectId,
    pub memory_offset: u64,
    pub memory_size: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct OpaquePlacement {
    pub memory: ObjectId,
    pub memory_offset: u64,
    pub memory_size: u64,
}

#[derive(Clone, Debug, Default)]
pub struct SparsePlacements {
    pub texel: Vec<TexelPlacement>,
    pub opaque: Vec<OpaquePlacement>,
    pub memory_ranges: Vec<(ObjectId, u64, u64)>,
    pub resident_bytes: u64,
}

#[derive(Clone, Copy)]
struct OpaqueBind {
    start: u64,
    end: u64,
    memory: Option<ObjectId>,
    memory_offset: u64,
}

fn overlay_interval(
    intervals: &mut Vec<OpaqueBind>,
    start: u64,
    end: u64,
    memory: Option<ObjectId>,
    memory_offset: u64,
) {
    if end <= start {
        return;
    }
    let mut result = Vec::with_capacity(intervals.len() + 2);
    for &existing in intervals.iter() {
        if existing.end <= start || existing.start >= end {
            result.push(existing);
            continue;
        }
        if existing.start < start {
            result.push(OpaqueBind {
                end: start,
                ..existing
            });
        }
        if existing.end > end {
            let shift = end - existing.start;
            result.push(OpaqueBind {
                start: end,
                memory_offset: existing.memory_offset.saturating_add(shift),
                ..existing
            });
        }
    }
    result.push(OpaqueBind {
        start,
        end,
        memory,
        memory_offset,
    });
    result.sort_by_key(|entry| entry.start);
    *intervals = result;
}

fn push_memory_range(
    ranges: &mut Vec<(ObjectId, u64, u64)>,
    memory: ObjectId,
    offset: u64,
    size: u64,
) {
    if size != 0 {
        ranges.push((memory, offset, size));
    }
}

fn merge_memory_ranges(ranges: &mut Vec<(ObjectId, u64, u64)>) {
    ranges.sort_by_key(|range| (range.0, range.1));
    let mut merged: Vec<(ObjectId, u64, u64)> = Vec::with_capacity(ranges.len());
    for &(memory, offset, size) in ranges.iter() {
        match merged.last_mut() {
            Some((last_memory, last_offset, last_size))
                if *last_memory == memory && *last_offset + *last_size >= offset =>
            {
                let end = (*last_offset + *last_size).max(offset + size);
                *last_size = end - *last_offset;
            }
            _ => merged.push((memory, offset, size)),
        }
    }
    merged.retain(|range| range.2 > 0);
    *ranges = merged;
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct BlockKey {
    aspect: u32,
    mip_level: u32,
    array_layer: u32,
    z: u32,
    y: u32,
    x: u32,
}

struct TexelBlocks {
    blocks: BTreeMap<BlockKey, (ObjectId, u64)>,
}

impl TexelBlocks {
    fn granularity_of(
        geometry: Option<&lampas_model::vulkan::SparseImageMemory>,
        aspect: u32,
    ) -> [u32; 3] {
        geometry
            .and_then(|memory| memory.aspect(aspect))
            .map(|properties| {
                [
                    properties.granularity[0].max(1),
                    properties.granularity[1].max(1),
                    properties.granularity[2].max(1),
                ]
            })
            .unwrap_or([1, 1, 1])
    }

    fn overlay(&mut self, key: BlockKey, placement: Option<(ObjectId, u64)>) {
        match placement {
            Some(placement) => {
                self.blocks.insert(key, placement);
            }
            None => {
                self.blocks.remove(&key);
            }
        }
    }
}

struct FoldedResource {
    opaque: Vec<OpaqueBind>,
    texel: BTreeMap<(u32, u32, u32), TexelBlocks>,
}

fn fold_resource(resource: ObjectId, capture: &Capture, frame: u32) -> FoldedResource {
    let mut opaque: Vec<OpaqueBind> = Vec::new();
    let mut texel: BTreeMap<(u32, u32, u32), TexelBlocks> = BTreeMap::new();
    let geometry = capture.sparse_images.get(&resource);
    let mut ops: Vec<&lampas_model::vulkan::SparseBind> = capture
        .frame_ops
        .iter()
        .filter_map(|op| match op {
            FrameOp::SparseBind(bind) if bind.frame_index <= frame => Some(bind),
            _ => None,
        })
        .collect();
    ops.sort_by_key(|bind| bind.sequence);
    for bind in ops {
        for batch in bind
            .buffers
            .iter()
            .chain(bind.opaque_images.iter())
            .filter(|batch| batch.resource == resource)
        {
            for entry in &batch.binds {
                overlay_interval(
                    &mut opaque,
                    entry.resource_offset,
                    entry.resource_offset.saturating_add(entry.size),
                    entry.memory,
                    entry.memory_offset,
                );
            }
        }
        for batch in bind
            .images
            .iter()
            .filter(|batch| batch.resource == resource)
        {
            for entry in &batch.binds {
                if entry.metadata {
                    continue;
                }
                let subresource = (entry.aspect, entry.mip_level, entry.array_layer);
                let granularity = TexelBlocks::granularity_of(geometry, entry.aspect);
                let x0 = entry.offset[0].max(0) as u32;
                let y0 = entry.offset[1].max(0) as u32;
                let z0 = entry.offset[2].max(0) as u32;
                let x1 = x0.saturating_add(entry.extent[0]);
                let y1 = y0.saturating_add(entry.extent[1]);
                let z1 = z0.saturating_add(entry.extent[2]);
                if x1 <= x0 || y1 <= y0 || z1 <= z0 {
                    continue;
                }
                let blocks = texel.entry(subresource).or_insert_with(|| TexelBlocks {
                    blocks: BTreeMap::new(),
                });
                let block_bytes = geometry.map(|memory| memory.block_bytes).unwrap_or(0);
                let mut ordinal = 0u64;
                for z in z0 / granularity[2]..z1.div_ceil(granularity[2]) {
                    for y in y0 / granularity[1]..y1.div_ceil(granularity[1]) {
                        for x in x0 / granularity[0]..x1.div_ceil(granularity[0]) {
                            let key = BlockKey {
                                aspect: entry.aspect,
                                mip_level: entry.mip_level,
                                array_layer: entry.array_layer,
                                z,
                                y,
                                x,
                            };
                            let placement = entry.memory.map(|memory| {
                                (
                                    memory,
                                    entry
                                        .memory_offset
                                        .saturating_add(ordinal.saturating_mul(block_bytes)),
                                )
                            });
                            blocks.overlay(key, placement);
                            ordinal = ordinal.saturating_add(1);
                        }
                    }
                }
            }
        }
    }
    FoldedResource { opaque, texel }
}

fn texel_placements(
    geometry: &lampas_model::vulkan::SparseImageMemory,
    subresources: &BTreeMap<(u32, u32, u32), TexelBlocks>,
) -> Vec<TexelPlacement> {
    let mut placements = Vec::new();
    for (&(aspect, mip_level, array_layer), blocks) in subresources {
        let mut merged: Option<TexelPlacement> = None;
        for &(memory, offset) in blocks.blocks.values() {
            let contiguous = merged.as_mut().is_some_and(|placement| {
                placement.memory == memory
                    && placement
                        .memory_offset
                        .saturating_add(placement.memory_size)
                        == offset
            });
            if contiguous {
                if let Some(placement) = merged.as_mut() {
                    placement.memory_size =
                        placement.memory_size.saturating_add(geometry.block_bytes);
                }
                continue;
            }
            if let Some(placement) = merged.take() {
                placements.push(placement);
            }
            merged = Some(TexelPlacement {
                aspect,
                mip_level,
                array_layer,
                memory,
                memory_offset: offset,
                memory_size: geometry.block_bytes,
            });
        }
        if let Some(placement) = merged.take() {
            placements.push(placement);
        }
    }
    placements
}

fn opaque_placements(folded: &[OpaqueBind]) -> Vec<OpaquePlacement> {
    folded
        .iter()
        .filter_map(|bind| {
            let memory = bind.memory?;
            Some(OpaquePlacement {
                memory,
                memory_offset: bind.memory_offset,
                memory_size: bind.end - bind.start,
            })
        })
        .collect()
}

pub fn placements(capture: &Capture, resource: ObjectId, frame: u32) -> SparsePlacements {
    let folded = fold_resource(resource, capture, frame);
    let texel = capture
        .sparse_images
        .get(&resource)
        .map(|geometry| texel_placements(geometry, &folded.texel))
        .unwrap_or_default();
    let opaque = opaque_placements(&folded.opaque);
    let mut memory_ranges: Vec<(ObjectId, u64, u64)> = Vec::new();
    for placement in &texel {
        push_memory_range(
            &mut memory_ranges,
            placement.memory,
            placement.memory_offset,
            placement.memory_size,
        );
    }
    for placement in &opaque {
        push_memory_range(
            &mut memory_ranges,
            placement.memory,
            placement.memory_offset,
            placement.memory_size,
        );
    }
    merge_memory_ranges(&mut memory_ranges);
    let resident_bytes = memory_ranges
        .iter()
        .fold(0u64, |total, range| total.saturating_add(range.2));
    SparsePlacements {
        texel,
        opaque,
        memory_ranges,
        resident_bytes,
    }
}

pub fn residency(capture: &Capture, frame: u32) -> BTreeMap<ObjectId, SparseResidency> {
    let mut table: BTreeMap<ObjectId, SparseResidency> = BTreeMap::new();
    for entry in capture.objects.iter() {
        let sparse = match &entry.object {
            lampas_model::vulkan::Object::Image(image) => image.sparse(),
            lampas_model::vulkan::Object::Buffer(buffer) => buffer.sparse(),
            _ => false,
        };
        if sparse {
            let placed = placements(capture, entry.id, frame);
            table.insert(
                entry.id,
                SparseResidency {
                    memory_ranges: placed.memory_ranges,
                    resident_bytes: placed.resident_bytes,
                },
            );
        }
    }
    table
}

fn project_opaque(
    segments: &mut Vec<(ObjectId, u64, u64)>,
    folded: &[OpaqueBind],
    start: u64,
    end: u64,
) {
    for bind in folded {
        let Some(memory) = bind.memory else {
            continue;
        };
        let lower = start.max(bind.start);
        let upper = end.min(bind.end);
        if lower >= upper {
            continue;
        }
        push_memory_range(
            segments,
            memory,
            bind.memory_offset.saturating_add(lower - bind.start),
            upper - lower,
        );
    }
}

fn covers_placement(
    range: &lampas_model::vulkan::SubresourceRange,
    placement: &TexelPlacement,
) -> bool {
    range.aspect & placement.aspect != 0
        && placement.mip_level >= range.base_mip_level
        && placement.mip_level
            < range
                .base_mip_level
                .saturating_add(range.level_count.max(1))
        && placement.array_layer >= range.base_array_layer
        && placement.array_layer
            < range
                .base_array_layer
                .saturating_add(range.layer_count.max(1))
}

fn push_texel(segments: &mut Vec<(ObjectId, u64, u64)>, placements: &[TexelPlacement]) {
    for placement in placements {
        push_memory_range(
            segments,
            placement.memory,
            placement.memory_offset,
            placement.memory_size,
        );
    }
}

pub fn unordered_memory_spans(
    capture: &Capture,
    frame: u32,
    resource: ObjectId,
    spans: &[ResourceSpan],
) -> Vec<(ObjectId, u64, u64)> {
    let image = capture.sparse_images.contains_key(&resource);
    if !image && !capture.sparse_buffers.contains_key(&resource) {
        return Vec::new();
    }
    let folded = fold_resource(resource, capture, frame);
    let texel = capture
        .sparse_images
        .get(&resource)
        .map(|geometry| texel_placements(geometry, &folded.texel))
        .unwrap_or_default();
    let mut segments: Vec<(ObjectId, u64, u64)> = Vec::new();
    for span in spans {
        match span {
            ResourceSpan::Whole => {
                project_opaque(&mut segments, &folded.opaque, 0, u64::MAX);
                push_texel(&mut segments, &texel);
            }
            ResourceSpan::Bytes { offset, size } => {
                if image {
                    continue;
                }
                project_opaque(
                    &mut segments,
                    &folded.opaque,
                    *offset,
                    offset.saturating_add(*size),
                );
            }
            ResourceSpan::Subresource(range) => {
                if !image {
                    continue;
                }
                for placement in &texel {
                    if covers_placement(range, placement) {
                        push_memory_range(
                            &mut segments,
                            placement.memory,
                            placement.memory_offset,
                            placement.memory_size,
                        );
                    }
                }
                project_opaque(&mut segments, &folded.opaque, 0, u64::MAX);
            }
        }
    }
    merge_memory_ranges(&mut segments);
    segments
}
