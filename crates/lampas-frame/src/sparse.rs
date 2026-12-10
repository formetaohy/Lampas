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
struct TexelBox {
    x0: u32,
    y0: u32,
    z0: u32,
    x1: u32,
    y1: u32,
    z1: u32,
}

impl TexelBox {
    fn empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0 || self.z1 <= self.z0
    }

    fn extent(self) -> [u32; 3] {
        [self.x1 - self.x0, self.y1 - self.y0, self.z1 - self.z0]
    }

    fn contains(self, other: Self) -> bool {
        other.x0 >= self.x0
            && other.y0 >= self.y0
            && other.z0 >= self.z0
            && other.x1 <= self.x1
            && other.y1 <= self.y1
            && other.z1 <= self.z1
    }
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

#[derive(Clone, Copy)]
struct PlacedBox {
    region: TexelBox,
    memory: Option<ObjectId>,
    memory_offset: u64,
    aspect: u32,
    mip_level: u32,
    array_layer: u32,
}

impl PlacedBox {
    fn key(&self) -> u32 {
        self.aspect | (self.mip_level << 8) | (self.array_layer << 20)
    }
}

struct FoldedResource {
    opaque: Vec<OpaqueBind>,
    texel: Vec<PlacedBox>,
}

fn fold_resource(resource: ObjectId, capture: &Capture, frame: u32) -> FoldedResource {
    let mut opaque: Vec<OpaqueBind> = Vec::new();
    let mut texel: Vec<PlacedBox> = Vec::new();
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
                let x0 = entry.offset[0].max(0) as u32;
                let y0 = entry.offset[1].max(0) as u32;
                let z0 = entry.offset[2].max(0) as u32;
                let region = TexelBox {
                    x0,
                    y0,
                    z0,
                    x1: x0.saturating_add(entry.extent[0]),
                    y1: y0.saturating_add(entry.extent[1]),
                    z1: z0.saturating_add(entry.extent[2]),
                };
                if region.empty() {
                    continue;
                }
                let incoming = PlacedBox {
                    region,
                    memory: entry.memory,
                    memory_offset: entry.memory_offset,
                    aspect: entry.aspect,
                    mip_level: entry.mip_level,
                    array_layer: entry.array_layer,
                };
                let mut kept: Vec<PlacedBox> = Vec::with_capacity(texel.len() + 1);
                for existing in texel.drain(..) {
                    if existing.key() != incoming.key() || !region.contains(existing.region) {
                        kept.push(existing);
                    }
                }
                kept.push(incoming);
                texel = kept;
            }
        }
    }
    FoldedResource { opaque, texel }
}

fn texel_placements(
    geometry: &lampas_model::vulkan::SparseImageMemory,
    boxes: &[PlacedBox],
) -> Vec<TexelPlacement> {
    boxes
        .iter()
        .filter_map(|placed| {
            let memory = placed.memory?;
            let memory_size = geometry.span(placed.aspect, placed.region.extent())?;
            Some(TexelPlacement {
                aspect: placed.aspect,
                mip_level: placed.mip_level,
                array_layer: placed.array_layer,
                memory,
                memory_offset: placed.memory_offset,
                memory_size,
            })
        })
        .collect()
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
