use std::collections::BTreeMap;
use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use lampas_core::ObjectId;
use lampas_model::vulkan::SparseImageMemory;

use crate::state::{MemoryObject, SparseBindEntry, tables};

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

    fn intersection(self, other: Self) -> Self {
        Self {
            x0: self.x0.max(other.x0),
            y0: self.y0.max(other.y0),
            z0: self.z0.max(other.z0),
            x1: self.x1.min(other.x1),
            y1: self.y1.min(other.y1),
            z1: self.z1.min(other.z1),
        }
    }

    fn overlaps(self, other: Self) -> bool {
        !self.intersection(other).empty()
    }

    fn subtract(self, cut: Self) -> Vec<Self> {
        let inner = self.intersection(cut);
        if inner.empty() {
            return vec![self];
        }
        let mut pieces = Vec::with_capacity(6);
        if self.z0 < inner.z0 {
            pieces.push(Self {
                z1: inner.z0,
                ..self
            });
        }
        if inner.z1 < self.z1 {
            pieces.push(Self {
                z0: inner.z1,
                ..self
            });
        }
        let shared_z = Self {
            z0: inner.z0,
            z1: inner.z1,
            ..self
        };
        if self.y0 < inner.y0 {
            pieces.push(Self {
                y1: inner.y0,
                ..shared_z
            });
        }
        if inner.y1 < self.y1 {
            pieces.push(Self {
                y0: inner.y1,
                ..shared_z
            });
        }
        let shared_zy = Self {
            y0: inner.y0,
            y1: inner.y1,
            ..shared_z
        };
        if self.x0 < inner.x0 {
            pieces.push(Self {
                x1: inner.x0,
                ..shared_zy
            });
        }
        if inner.x1 < self.x1 {
            pieces.push(Self {
                x0: inner.x1,
                ..shared_zy
            });
        }
        pieces.retain(|piece| !piece.empty());
        pieces
    }
}

pub struct TexelPlacementOwned {
    pub key: u32,
    pub memory: ObjectId,
    pub ranges: Vec<(u64, u64)>,
}

struct PlacedBox {
    region: TexelBox,
    origin: TexelBox,
    key: u32,
    memory: Option<ObjectId>,
    memory_offset: u64,
    aspect: u32,
}

impl PlacedBox {
    fn block_lines(&self, granularity: [u32; 3], block_bytes: u64, out: &mut Vec<(u64, u64)>) {
        let stride_x = u64::from((self.origin.x1 - self.origin.x0).div_ceil(granularity[0].max(1)));
        let stride_y = u64::from((self.origin.y1 - self.origin.y0).div_ceil(granularity[1].max(1)));
        if stride_x == 0 || stride_y == 0 {
            return;
        }
        let mut z = self.region.z0;
        while z < self.region.z1 {
            let mut y = self.region.y0;
            while y < self.region.y1 {
                let bx0 = u64::from((self.region.x0 - self.origin.x0) / granularity[0].max(1));
                let bx1 =
                    u64::from((self.region.x1 - self.origin.x0).div_ceil(granularity[0].max(1)));
                let by = u64::from((y - self.origin.y0) / granularity[1].max(1));
                let bz = u64::from((z - self.origin.z0) / granularity[2].max(1));
                let linear = bx0 + stride_x * (by + stride_y * bz);
                let length = bx1.saturating_sub(bx0);
                if length > 0 {
                    out.push((
                        self.memory_offset
                            .saturating_add(linear.saturating_mul(block_bytes)),
                        length.saturating_mul(block_bytes),
                    ));
                }
                y = y.saturating_add(granularity[1].max(1));
            }
            z = z.saturating_add(granularity[2].max(1));
        }
    }
}

fn granularity_of(memory: &SparseImageMemory, aspect: u32) -> Option<([u32; 3], u64)> {
    let found = memory
        .aspect(aspect)
        .or_else(|| memory.matching(aspect).into_iter().next())?;
    Some((found.granularity, memory.block_bytes))
}

fn fold_texel_binds(
    entries: &[SparseBindEntry],
    memory: &SparseImageMemory,
) -> Vec<TexelPlacementOwned> {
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
            origin: region,
            key,
            memory: entry.memory,
            memory_offset: entry.memory_offset,
            aspect: texel.aspect,
        };
        let mut kept: Vec<PlacedBox> = Vec::with_capacity(boxes.len() + 1);
        for existing in boxes.drain(..) {
            if existing.key != key || !existing.region.overlaps(region) {
                kept.push(existing);
                continue;
            }
            for piece in existing.region.subtract(region) {
                kept.push(PlacedBox {
                    region: piece,
                    ..existing
                });
            }
        }
        kept.push(incoming);
        boxes = kept;
    }
    let mut placements = Vec::new();
    for placed in boxes {
        let Some(memory_id) = placed.memory else {
            continue;
        };
        let Some((granularity, block_bytes)) = granularity_of(memory, placed.aspect) else {
            continue;
        };
        let mut lines = Vec::new();
        placed.block_lines(granularity, block_bytes, &mut lines);
        merge_ranges(&mut lines);
        if lines.is_empty() {
            continue;
        }
        placements.push(TexelPlacementOwned {
            key: placed.key,
            memory: memory_id,
            ranges: lines,
        });
    }
    placements
}

fn fold_texel_ranges(
    entries: &[SparseBindEntry],
    memory: SparseImageMemory,
    ranges: &mut BTreeMap<ObjectId, Vec<(u64, u64)>>,
) {
    for placement in fold_texel_binds(entries, &memory) {
        ranges
            .entry(placement.memory)
            .or_default()
            .extend(placement.ranges);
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

fn byte_placements(entries: &[SparseBindEntry]) -> Vec<(u64, u64, Option<ObjectId>, u64)> {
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
    intervals
}

pub fn resident_ranges(
    table: &BTreeMap<ObjectId, Vec<SparseBindEntry>>,
    images: &HashMap<ObjectId, SparseImageMemory>,
    memories: &HashMap<ObjectId, MemoryObject>,
) -> BTreeMap<usize, BTreeMap<ObjectId, Vec<(u64, u64)>>> {
    let mut per_device: BTreeMap<usize, BTreeMap<ObjectId, Vec<(u64, u64)>>> = BTreeMap::new();
    for (resource, entries) in table {
        let mut memory_ranges: BTreeMap<ObjectId, Vec<(u64, u64)>> = BTreeMap::new();
        coalesce(byte_placements(entries), &mut memory_ranges);
        if let Some(memory) = images.get(resource) {
            fold_texel_ranges(entries, memory.clone(), &mut memory_ranges);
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

pub struct SparseAttribution {
    pub bytes: Vec<(u64, u64, ObjectId, u64)>,
    pub texels: Vec<TexelPlacementOwned>,
    pub tail_first_lods: Vec<(u32, u32)>,
    pub geometry_missing: bool,
}

impl SparseAttribution {
    pub fn write_ranges(&self, start: u64, end: u64) -> Vec<(ObjectId, u64, u64)> {
        let mut out = Vec::new();
        for &(placement_start, placement_end, memory, memory_offset) in &self.bytes {
            let first = start.max(placement_start);
            let last = end.min(placement_end);
            if last <= first {
                continue;
            }
            out.push((
                memory,
                memory_offset.saturating_add(first - placement_start),
                memory_offset.saturating_add(last - placement_start),
            ));
        }
        out
    }

    pub fn whole_ranges(&self) -> Vec<(ObjectId, u64, u64)> {
        let mut out: Vec<(ObjectId, u64, u64)> = Vec::new();
        for &(start, end, memory, memory_offset) in &self.bytes {
            out.push((
                memory,
                memory_offset,
                memory_offset.saturating_add(end - start),
            ));
        }
        for placement in &self.texels {
            for &(offset, size) in &placement.ranges {
                out.push((placement.memory, offset, offset.saturating_add(size)));
            }
        }
        out
    }

    pub fn cell_ranges(
        &self,
        keys: &std::collections::BTreeSet<u32>,
        mip_levels: u32,
    ) -> Vec<(ObjectId, u64, u64)> {
        let mut out = Vec::new();
        for placement in &self.texels {
            if !keys.contains(&placement.key) {
                continue;
            }
            for &(offset, size) in &placement.ranges {
                out.push((placement.memory, offset, offset.saturating_add(size)));
            }
        }
        let needs_tail = keys.iter().any(|key| {
            let aspect_bit = key & 0xff;
            let mip_level = (key >> 8) & 0xfff;
            mip_level < mip_levels
                && self
                    .tail_first_lods
                    .iter()
                    .any(|&(tail_aspect, first_lod)| {
                        tail_aspect & aspect_bit != 0 && mip_level >= first_lod
                    })
        });
        if needs_tail {
            for &(start, end, memory, memory_offset) in &self.bytes {
                out.push((
                    memory,
                    memory_offset,
                    memory_offset.saturating_add(end - start),
                ));
            }
        }
        out
    }

    pub fn memories(&self) -> std::collections::BTreeSet<ObjectId> {
        let mut set = std::collections::BTreeSet::new();
        for &(_, _, memory, _) in &self.bytes {
            set.insert(memory);
        }
        for placement in &self.texels {
            set.insert(placement.memory);
        }
        set
    }
}

struct AttributionEntry {
    binds: usize,
    attribution: Arc<SparseAttribution>,
}

#[derive(Default)]
struct AttributionCache {
    entries: HashMap<ObjectId, AttributionEntry>,
}

fn attribution_cache() -> &'static RwLock<AttributionCache> {
    static CACHE: OnceLock<RwLock<AttributionCache>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(AttributionCache::default()))
}

fn build_attribution(resource: ObjectId, entries: &[SparseBindEntry]) -> SparseAttribution {
    let mut bytes = Vec::new();
    for (start, end, memory, memory_offset) in byte_placements(entries) {
        let Some(memory) = memory else {
            continue;
        };
        bytes.push((start, end, memory, memory_offset));
    }
    let has_texel_entries = entries
        .iter()
        .any(|entry| entry.texel.is_some_and(|texel| !texel.metadata));
    let mut geometry_missing = false;
    let mut tail_first_lods = Vec::new();
    let texels = {
        let images = tables()
            .sparse_images
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match images.get(&resource) {
            Some(geometry) => {
                tail_first_lods = geometry
                    .aspects
                    .iter()
                    .filter(|aspect| aspect.mip_tail_first_lod > 0)
                    .map(|aspect| (aspect.aspect, aspect.mip_tail_first_lod))
                    .collect();
                fold_texel_binds(entries, geometry)
            }
            None => {
                geometry_missing = has_texel_entries;
                Vec::new()
            }
        }
    };
    SparseAttribution {
        bytes,
        texels,
        tail_first_lods,
        geometry_missing,
    }
}

pub fn attribution_of(resource: ObjectId) -> Option<Arc<SparseAttribution>> {
    let (binds, entries) = {
        let table = tables()
            .sparse_binds
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let entries = table.get(&resource)?;
        (entries.len(), entries.clone())
    };
    {
        let cache = attribution_cache()
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(entry) = cache.entries.get(&resource)
            && entry.binds == binds
        {
            return Some(Arc::clone(&entry.attribution));
        }
    }
    let attribution = Arc::new(build_attribution(resource, &entries));
    attribution_cache()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .entries
        .insert(
            resource,
            AttributionEntry {
                binds,
                attribution: Arc::clone(&attribution),
            },
        );
    Some(attribution)
}

pub fn reset_attribution() {
    attribution_cache()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .entries
        .clear();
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
