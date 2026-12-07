use std::collections::BTreeMap;
use std::collections::HashMap;

use ash::vk;
use lampas_core::ObjectId;

use crate::state::{MemoryObject, SparseBindEntry};

pub enum SparseResourceKind {
    Buffer,
    Image { extent: [u32; 3] },
}

#[derive(Clone, Copy, Debug)]
pub struct SparseImageShape {
    pub granularity: [u32; 3],
    pub aspect_block_bytes: [u64; 3],
}

impl SparseImageShape {
    fn block_bytes(&self, aspect: u32) -> u64 {
        let index = match aspect {
            2 => 1,
            4 => 2,
            _ => 0,
        };
        self.aspect_block_bytes[index].max(1)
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

    fn subtract(self, hole: Self) -> Vec<Self> {
        let intersection = self.intersection(hole);
        if intersection.empty() {
            return vec![self];
        }
        let mut parts = Vec::with_capacity(6);
        if intersection.x0 > self.x0 {
            parts.push(Self {
                x1: intersection.x0,
                ..self
            });
        }
        if intersection.x1 < self.x1 {
            parts.push(Self {
                x0: intersection.x1,
                ..self
            });
        }
        if intersection.y0 > self.y0 {
            parts.push(Self {
                x0: intersection.x0,
                x1: intersection.x1,
                y1: intersection.y0,
                ..self
            });
        }
        if intersection.y1 < self.y1 {
            parts.push(Self {
                x0: intersection.x0,
                x1: intersection.x1,
                y0: intersection.y1,
                ..self
            });
        }
        if intersection.z0 > self.z0 {
            parts.push(Self {
                x0: intersection.x0,
                x1: intersection.x1,
                y0: intersection.y0,
                y1: intersection.y1,
                z1: intersection.z0,
                ..self
            });
        }
        if intersection.z1 < self.z1 {
            parts.push(Self {
                x0: intersection.x0,
                x1: intersection.x1,
                y0: intersection.y0,
                y1: intersection.y1,
                z0: intersection.z1,
                ..self
            });
        }
        parts.retain(|part| !part.empty());
        parts
    }
}

fn fold_texel_binds(
    entries: &[SparseBindEntry],
    shape: SparseImageShape,
    extent: [u32; 3],
    ranges: &mut BTreeMap<ObjectId, Vec<(u64, u64)>>,
) {
    struct PlacedBox {
        region: TexelBox,
        mip_level: u32,
        bytes_per_block: u64,
        memory: Option<ObjectId>,
        memory_offset: u64,
        key: u32,
    }
    let granularity = shape.granularity;
    let unit_x = granularity[0].max(1);
    let unit_y = granularity[1].max(1);
    let unit_z = granularity[2].max(1);
    let mip_extent = |mip_level: u32| -> [u32; 3] {
        [
            (extent[0] >> mip_level).max(1),
            (extent[1] >> mip_level).max(1),
            (extent[2] >> mip_level).max(1),
        ]
    };
    let block_stride = |mip_level: u32, bytes_per_block: u64| -> (u64, u64) {
        let mip = mip_extent(mip_level);
        let row_blocks = u64::from(mip[0].div_ceil(unit_x));
        let slice_blocks = row_blocks * u64::from(mip[1].div_ceil(unit_y));
        (row_blocks * bytes_per_block, slice_blocks * bytes_per_block)
    };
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
            mip_level: texel.mip_level,
            bytes_per_block: shape.block_bytes(texel.aspect),
            memory: entry.memory,
            memory_offset: entry.memory_offset,
            key,
        };
        let mut kept: Vec<PlacedBox> = Vec::with_capacity(boxes.len() + 1);
        for existing in boxes.drain(..) {
            if existing.key != key {
                kept.push(existing);
                continue;
            }
            let pieces = existing.region.subtract(region);
            if pieces.len() == 1
                && pieces[0].x0 == existing.region.x0
                && pieces[0].x1 == existing.region.x1
                && pieces[0].y0 == existing.region.y0
                && pieces[0].y1 == existing.region.y1
                && pieces[0].z0 == existing.region.z0
                && pieces[0].z1 == existing.region.z1
            {
                kept.push(existing);
                continue;
            }
            let (row_stride, slice_stride) =
                block_stride(existing.mip_level, existing.bytes_per_block);
            for piece in pieces {
                let shift_blocks_x = u64::from(piece.x0 - existing.region.x0) / u64::from(unit_x);
                let shift_blocks_y = u64::from(piece.y0 - existing.region.y0) / u64::from(unit_y);
                let shift_blocks_z = u64::from(piece.z0 - existing.region.z0) / u64::from(unit_z);
                let shift = shift_blocks_x * existing.bytes_per_block
                    + shift_blocks_y * row_stride
                    + shift_blocks_z * slice_stride;
                kept.push(PlacedBox {
                    region: piece,
                    memory_offset: existing.memory_offset + shift,
                    ..existing
                });
            }
        }
        kept.push(incoming);
        boxes = kept;
    }
    for placed in boxes {
        let Some(memory) = placed.memory else {
            continue;
        };
        let (row_stride, slice_stride) = block_stride(placed.mip_level, placed.bytes_per_block);
        let block_x0 = placed.region.x0 / unit_x;
        let block_x1 = placed.region.x1.div_ceil(unit_x);
        let block_y0 = placed.region.y0 / unit_y;
        let block_y1 = placed.region.y1.div_ceil(unit_y);
        let block_z0 = placed.region.z0 / unit_z;
        let block_z1 = placed.region.z1.div_ceil(unit_z);
        if block_x1 <= block_x0 || block_y1 <= block_y0 || block_z1 <= block_z0 {
            continue;
        }
        let width_bytes = u64::from(block_x1 - block_x0) * placed.bytes_per_block;
        let base = placed.memory_offset;
        for block_z in block_z0..block_z1 {
            for block_y in block_y0..block_y1 {
                let row_offset = base
                    + u64::from(block_y - block_y0) * row_stride
                    + u64::from(block_z - block_z0) * slice_stride;
                ranges
                    .entry(memory)
                    .or_default()
                    .push((row_offset, width_bytes));
            }
        }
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
    sparse_resources: &BTreeMap<ObjectId, SparseResourceKind>,
    shapes: &HashMap<ObjectId, SparseImageShape>,
    memories: &HashMap<ObjectId, MemoryObject>,
) -> BTreeMap<usize, BTreeMap<ObjectId, Vec<(u64, u64)>>> {
    let mut per_device: BTreeMap<usize, BTreeMap<ObjectId, Vec<(u64, u64)>>> = BTreeMap::new();
    for (resource, entries) in table {
        let Some(kind) = sparse_resources.get(resource) else {
            continue;
        };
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
        if let SparseResourceKind::Image { extent } = kind
            && let Some(shape) = shapes.get(resource)
        {
            fold_texel_binds(entries, *shape, *extent, &mut memory_ranges);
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

pub fn sparse_image_shape(
    instance: crate::ffi::InstanceNext,
    physical_device: vk::PhysicalDevice,
    format: vk::Format,
    samples: vk::SampleCountFlags,
    usage: vk::ImageUsageFlags,
    pixel_format: lampas_image::PixelFormat,
) -> Option<SparseImageShape> {
    let mut count = 0u32;
    unsafe {
        (instance.get_physical_device_sparse_image_format_properties)(
            physical_device,
            format,
            vk::ImageType::TYPE_2D,
            samples,
            usage,
            vk::ImageTiling::OPTIMAL,
            &mut count,
            std::ptr::null_mut(),
        );
    }
    if count == 0 {
        return None;
    }
    let mut properties = vec![vk::SparseImageFormatProperties::default(); count as usize];
    unsafe {
        (instance.get_physical_device_sparse_image_format_properties)(
            physical_device,
            format,
            vk::ImageType::TYPE_2D,
            samples,
            usage,
            vk::ImageTiling::OPTIMAL,
            &mut count,
            properties.as_mut_ptr(),
        );
    }
    properties.truncate(count as usize);
    let mut granularity = [0u32; 3];
    let mut aspects = 0u32;
    for property in &properties {
        if property
            .flags
            .contains(vk::SparseImageFormatFlags::NONSTANDARD_BLOCK_SIZE)
        {
            return None;
        }
        granularity = [
            property.image_granularity.width,
            property.image_granularity.height,
            property.image_granularity.depth,
        ];
        aspects |= property.aspect_mask.as_raw();
    }
    if granularity.contains(&0) {
        return None;
    }
    let texel_units =
        u64::from(granularity[0]) * u64::from(granularity[1]) * u64::from(granularity[2]);
    let mut aspect_block_bytes = [0u64; 3];
    for (index, bit, aspect) in [
        (0usize, 1u32, lampas_image::ImageAspect::Color),
        (1, 2, lampas_image::ImageAspect::Depth),
        (2, 4, lampas_image::ImageAspect::Stencil),
    ] {
        if aspects & bit == 0 {
            continue;
        }
        let bytes = pixel_format.aspect_bytes(aspect)?;
        aspect_block_bytes[index] = texel_units * u64::from(bytes);
    }
    if aspect_block_bytes[0] == 0 && aspects & 1 != 0 {
        return None;
    }
    Some(SparseImageShape {
        granularity,
        aspect_block_bytes,
    })
}
