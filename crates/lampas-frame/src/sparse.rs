use std::collections::BTreeMap;

use lampas_core::ObjectId;

use crate::capture::{Capture, FrameOp};

#[derive(Clone, Debug, Default)]
pub struct SparseResidency {
    pub memory_ranges: Vec<(ObjectId, u64, u64)>,
    pub resident_bytes: u64,
}

impl SparseResidency {
    pub fn backed_ranges(&self, memory: ObjectId) -> impl Iterator<Item = (u64, u64)> + '_ {
        self.memory_ranges
            .iter()
            .filter(move |(owner, _, _)| *owner == memory)
            .map(|(_, offset, size)| (*offset, *size))
    }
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

fn overlay_interval(
    intervals: &mut Vec<(u64, u64, Option<ObjectId>, u64)>,
    start: u64,
    end: u64,
    memory: Option<ObjectId>,
    memory_offset: u64,
) {
    if end <= start {
        return;
    }
    let mut result = Vec::with_capacity(intervals.len() + 2);
    for &(existing_start, existing_end, existing_memory, existing_offset) in intervals.iter() {
        if existing_end <= start || existing_start >= end {
            result.push((
                existing_start,
                existing_end,
                existing_memory,
                existing_offset,
            ));
            continue;
        }
        if existing_start < start {
            result.push((existing_start, start, existing_memory, existing_offset));
        }
        if existing_end > end {
            let shift = end - existing_start;
            result.push((end, existing_end, existing_memory, existing_offset + shift));
        }
    }
    result.push((start, end, memory, memory_offset));
    result.sort_by_key(|entry| entry.0);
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

struct PlacedBox {
    region: TexelBox,
    key: u32,
    memory: Option<ObjectId>,
    memory_offset: u64,
    aspect: u32,
}

fn fold_resource(resource: ObjectId, capture: &Capture, frame: u32) -> SparseResidency {
    let geometry = capture.sparse_images.get(&resource).cloned();
    let mut intervals: Vec<(u64, u64, Option<ObjectId>, u64)> = Vec::new();
    let mut boxes: Vec<PlacedBox> = Vec::new();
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
                    &mut intervals,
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
                let key = entry.aspect | (entry.mip_level << 8) | (entry.array_layer << 20);
                let incoming = PlacedBox {
                    region,
                    key,
                    memory: entry.memory,
                    memory_offset: entry.memory_offset,
                    aspect: entry.aspect,
                };
                let mut kept: Vec<PlacedBox> = Vec::with_capacity(boxes.len() + 1);
                for existing in boxes.drain(..) {
                    if existing.key != key || !region.contains(existing.region) {
                        kept.push(existing);
                    }
                }
                kept.push(incoming);
                boxes = kept;
            }
        }
    }
    let mut memory_ranges: Vec<(ObjectId, u64, u64)> = Vec::new();
    for &(start, end, memory, memory_offset) in intervals.iter() {
        if let Some(memory) = memory {
            push_memory_range(&mut memory_ranges, memory, memory_offset, end - start);
        }
    }
    for placed in &boxes {
        let Some(memory) = placed.memory else {
            continue;
        };
        let Some(geometry) = geometry.as_ref() else {
            continue;
        };
        let Some(span) = geometry.span(placed.aspect, placed.region.extent()) else {
            continue;
        };
        push_memory_range(&mut memory_ranges, memory, placed.memory_offset, span);
    }
    merge_memory_ranges(&mut memory_ranges);
    let resident_bytes = memory_ranges
        .iter()
        .fold(0u64, |total, range| total.saturating_add(range.2));
    SparseResidency {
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
            table.insert(entry.id, fold_resource(entry.id, capture, frame));
        }
    }
    table
}
