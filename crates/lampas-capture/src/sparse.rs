use std::collections::BTreeMap;
use std::collections::HashMap;

use lampas_core::ObjectId;
use lampas_model::vulkan::SparseImageMemory;

use crate::state::{MemoryObject, SparseBindEntry};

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

fn coalesce(
    intervals: Vec<(u64, u64, Option<ObjectId>, u64)>,
    ranges: &mut BTreeMap<ObjectId, Vec<(u64, u64)>>,
) {
    let mut windows: Vec<(u64, u64, Option<ObjectId>, u64)> = Vec::new();
    for entry in intervals {
        match windows.last_mut() {
            Some(last)
                if last.1 == entry.0
                    && last.2 == entry.2
                    && entry.2.is_some()
                    && last.3 + (last.1 - last.0) == entry.3 =>
            {
                last.1 = entry.1;
            }
            _ => windows.push(entry),
        }
    }
    for (start, end, memory, memory_offset) in windows {
        let Some(memory) = memory else {
            continue;
        };
        ranges
            .entry(memory)
            .or_default()
            .push((memory_offset, end - start));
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

fn fold_texel_binds(
    entries: &[SparseBindEntry],
    memory: SparseImageMemory,
    ranges: &mut BTreeMap<ObjectId, Vec<(u64, u64)>>,
) {
    struct PlacedBox {
        region: TexelBox,
        key: u32,
        memory: Option<ObjectId>,
        memory_offset: u64,
        aspect: u32,
    }
    let mut boxes: Vec<PlacedBox> = Vec::new();
    for entry in entries {
        let Some(texel) = entry.texel else {
            continue;
        };
        if texel.metadata {
            continue;
        }
        let region = TexelBox {
            x0: texel.offset[0].max(0) as u32,
            y0: texel.offset[1].max(0) as u32,
            z0: texel.offset[2].max(0) as u32,
            x1: (texel.offset[0].max(0) as u32).saturating_add(texel.extent[0]),
            y1: (texel.offset[1].max(0) as u32).saturating_add(texel.extent[1]),
            z1: (texel.offset[2].max(0) as u32).saturating_add(texel.extent[2]),
        };
        if region.empty() {
            continue;
        }
        let key = texel.aspect | (texel.mip_level << 8) | (texel.array_layer << 20);
        let incoming = PlacedBox {
            region,
            key,
            memory: entry.memory,
            memory_offset: entry.memory_offset,
            aspect: texel.aspect,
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
    for placed in boxes {
        let Some(memory_id) = placed.memory else {
            continue;
        };
        let Some(span) = memory.span(placed.aspect, placed.region.extent()) else {
            continue;
        };
        if span == 0 {
            continue;
        }
        ranges
            .entry(memory_id)
            .or_default()
            .push((placed.memory_offset, span));
    }
}

pub fn merge_ranges(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_by_key(|range| range.0);
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for &(offset, size) in ranges.iter() {
        match merged.last_mut() {
            Some((last_offset, last_size)) if *last_offset + *last_size >= offset => {
                let end = (*last_offset + *last_size).max(offset + size);
                *last_size = end - *last_offset;
            }
            _ => merged.push((offset, size)),
        }
    }
    ranges.retain(|range| range.1 > 0);
    *ranges = merged;
}

pub fn resident_ranges(
    table: &BTreeMap<ObjectId, Vec<SparseBindEntry>>,
    images: &HashMap<ObjectId, SparseImageMemory>,
    memories: &HashMap<ObjectId, MemoryObject>,
) -> BTreeMap<usize, BTreeMap<ObjectId, Vec<(u64, u64)>>> {
    let mut per_device: BTreeMap<usize, BTreeMap<ObjectId, Vec<(u64, u64)>>> = BTreeMap::new();
    for (resource, entries) in table {
        let mut memory_ranges: BTreeMap<ObjectId, Vec<(u64, u64)>> = BTreeMap::new();
        let mut intervals: Vec<(u64, u64, Option<ObjectId>, u64)> = Vec::new();
        for entry in entries {
            if entry.texel.is_none() {
                overlay_interval(
                    &mut intervals,
                    entry.resource_offset,
                    entry.resource_offset.saturating_add(entry.size),
                    entry.memory,
                    entry.memory_offset,
                );
            }
        }
        coalesce(intervals, &mut memory_ranges);
        if let Some(memory) = images.get(resource) {
            fold_texel_binds(entries, memory.clone(), &mut memory_ranges);
        }
        for (memory, ranges) in memory_ranges {
            let Some(object) = memories.get(&memory) else {
                continue;
            };
            per_device
                .entry(object.device)
                .or_default()
                .entry(memory)
                .or_default()
                .extend(ranges);
        }
    }
    for memory_map in per_device.values_mut() {
        for ranges in memory_map.values_mut() {
            merge_ranges(ranges);
        }
    }
    per_device
}

pub fn uncovered_aspect(
    table: &BTreeMap<ObjectId, Vec<SparseBindEntry>>,
    images: &HashMap<ObjectId, SparseImageMemory>,
) -> Vec<ObjectId> {
    let mut uncovered = Vec::new();
    for (resource, entries) in table {
        let Some(memory) = images.get(resource) else {
            continue;
        };
        let missing = entries.iter().any(|entry| {
            entry
                .texel
                .is_some_and(|texel| !texel.metadata && memory.matching(texel.aspect).is_empty())
        });
        if missing {
            uncovered.push(*resource);
        }
    }
    uncovered
}
