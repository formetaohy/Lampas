use std::collections::BTreeSet;

use ash::vk::{self, Handle};
use lampas_core::ObjectId;
use lampas_model::vulkan::{HostWrite, Object};

use crate::state::{self, Layer, ResourceEntry, tables};

const WRITE_ALIGNMENT: u64 = 4;

#[derive(Clone, Copy)]
struct ResourceSpan {
    memory: ObjectId,
    bind: u64,
    lower: u64,
    upper: u64,
}

fn host_flags(memory: ObjectId) -> Option<vk::MemoryPropertyFlags> {
    let (device, index) = {
        let objects = tables()
            .memory_objects
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let object = objects.get(&memory)?;
        (object.device, object.memory_type_index)
    };
    let registry = tables().registry_read();
    let physical = registry.devices.get(&device)?.physical_device.as_raw() as usize;
    let devices = registry.physical_devices.get(&physical)?;
    let memory_type = devices.memory_types.get(index as usize)?;
    Some(vk::MemoryPropertyFlags::from_raw(memory_type.flags))
}

fn host_visible(memory: ObjectId) -> bool {
    host_flags(memory).is_some_and(|flags| flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE))
}

fn linear_memory_of(
    image: ObjectId,
) -> Option<std::sync::Arc<lampas_model::vulkan::LinearImageMemory>> {
    let entry = tables().resources_read().get(&image).cloned()?;
    let ResourceEntry::Image { linear, sparse, .. } = entry else {
        return None;
    };
    if !linear || sparse {
        return None;
    }
    tables()
        .linear_memory
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&image)
        .cloned()
}

fn footprint_union(image: ObjectId) -> Option<(u64, u64)> {
    let memory = linear_memory_of(image)?;
    let mut lower = u64::MAX;
    let mut upper = 0u64;
    for subresource in &memory.subresources {
        lower = lower.min(subresource.offset);
        upper = upper.max(subresource.offset.saturating_add(subresource.size));
    }
    (upper > lower).then_some((lower, upper))
}

fn resource_span(resource: ObjectId) -> Option<ResourceSpan> {
    let object = state::object_clone_of(resource)?;
    match object {
        Object::Buffer(buffer) => {
            if buffer.sparse() {
                return None;
            }
            let memory = buffer.memory.memory?;
            Some(ResourceSpan {
                memory,
                bind: buffer.memory.offset,
                lower: 0,
                upper: buffer.size,
            })
        }
        Object::Image(image) => {
            if image.sparse() {
                return None;
            }
            let memory = image.memory.memory?;
            let (lower, upper) = footprint_union(resource)?;
            Some(ResourceSpan {
                memory,
                bind: image.memory.offset,
                lower,
                upper,
            })
        }
        _ => None,
    }
}

fn aspect_of_flag(flag: u32) -> Option<lampas_image::ImageAspect> {
    [
        lampas_image::ImageAspect::Color,
        lampas_image::ImageAspect::Depth,
        lampas_image::ImageAspect::Stencil,
        lampas_image::ImageAspect::Plane0,
        lampas_image::ImageAspect::Plane1,
        lampas_image::ImageAspect::Plane2,
    ]
    .into_iter()
    .find(|aspect| flag & lampas_model::vulkan::layout::aspect_flag(*aspect) != 0)
}

#[derive(Clone, Copy)]
struct ImageRow {
    start: u64,
    end: u64,
    unit: u64,
}

fn image_rows(image: ObjectId) -> Option<Vec<ImageRow>> {
    let (format, extent) = match tables().resources_read().get(&image) {
        Some(ResourceEntry::Image {
            pixel_format: Some(format),
            extent,
            ..
        }) => (*format, *extent),
        _ => return None,
    };
    let memory = linear_memory_of(image)?;
    let mut rows = Vec::new();
    for subresource in &memory.subresources {
        let Some(aspect) = aspect_of_flag(subresource.aspect) else {
            continue;
        };
        let Some(layout) = format.aspect_layout(aspect) else {
            continue;
        };
        let geometry = layout.geometry(extent, subresource.mip_level);
        let unit = u64::from(layout.element_bytes);
        if unit == 0 {
            continue;
        }
        let compressed = aspect == lampas_image::ImageAspect::Color && format.is_compressed();
        let block = format.block();
        let (unit_width, unit_height) = if compressed {
            (block.width.max(1), block.height.max(1))
        } else {
            (1, 1)
        };
        let row_content =
            u64::from(geometry.copy_extent[0].div_ceil(unit_width).max(1)).saturating_mul(unit);
        let block_rows = geometry.copy_extent[1].div_ceil(unit_height).max(1);
        if row_content == 0 {
            continue;
        }
        let row_pitch = subresource.row_pitch.max(row_content);
        let fallback_depth_pitch = row_pitch.saturating_mul(u64::from(block_rows));
        let depth_pitch = match subresource.depth_pitch {
            0 => fallback_depth_pitch,
            pitch => pitch,
        };
        for slice in 0..geometry.copy_extent[2] {
            let slice_start = subresource
                .offset
                .saturating_add(u64::from(slice).saturating_mul(depth_pitch));
            for row in 0..block_rows {
                let start = slice_start.saturating_add(u64::from(row).saturating_mul(row_pitch));
                rows.push(ImageRow {
                    start,
                    end: start.saturating_add(row_content),
                    unit,
                });
            }
        }
    }
    rows.sort_unstable_by_key(|row| row.start);
    Some(rows)
}

fn merge_rows(rows: Vec<ImageRow>) -> Vec<ImageRow> {
    let mut merged: Vec<ImageRow> = Vec::with_capacity(rows.len());
    for row in rows {
        if row.end <= row.start {
            continue;
        }
        match merged.last_mut() {
            Some(last)
                if last.unit == row.unit
                    && row.start == last.end
                    && (row.start - last.start) % row.unit == 0 =>
            {
                last.end = row.end;
            }
            _ => merged.push(row),
        }
    }
    merged
}

fn expand_aligned(runs: &[(u64, u64)], window: (u64, u64)) -> Vec<(u64, u64)> {
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(runs.len());
    for (start, end) in runs {
        let first = (start - start % WRITE_ALIGNMENT).max(window.0);
        let last = end
            .div_ceil(WRITE_ALIGNMENT)
            .saturating_mul(WRITE_ALIGNMENT)
            .min(window.1);
        if last <= first {
            continue;
        }
        match spans.last_mut() {
            Some((_, tail)) if first <= *tail => *tail = (*tail).max(last),
            _ => spans.push((first, last)),
        }
    }
    spans
}

fn expand_in_rows(rows: &[ImageRow], runs: &[(u64, u64)], window: (u64, u64)) -> Vec<ImageRow> {
    let mut fragments = Vec::new();
    for (start, end) in runs {
        for row in rows {
            if row.end <= *start || *end <= row.start {
                continue;
            }
            let first_dirty = (*start).max(row.start);
            let last_dirty = (*end).min(row.end);
            let first = row
                .start
                .saturating_add((first_dirty - row.start) / row.unit * row.unit)
                .max(window.0);
            let last = row
                .start
                .saturating_add((last_dirty - row.start).div_ceil(row.unit) * row.unit)
                .min(row.end)
                .min(window.1);
            if last <= first {
                continue;
            }
            fragments.push(ImageRow {
                start: first,
                end: last,
                unit: row.unit,
            });
        }
    }
    fragments.sort_unstable_by_key(|row| row.start);
    merge_rows(fragments)
}

fn image_of_resource(resource: ObjectId) -> bool {
    matches!(
        tables().resources_read().get(&resource),
        Some(ResourceEntry::Image { .. })
    )
}

fn rows_of_resource(resource: ObjectId) -> Option<Vec<ImageRow>> {
    if !image_of_resource(resource) {
        return None;
    }
    Some(image_rows(resource).unwrap_or_default())
}

fn tiled_host_image(resource: ObjectId) -> bool {
    let entry = tables().resources_read().get(&resource).cloned();
    if !matches!(
        entry,
        Some(ResourceEntry::Image {
            linear: false,
            sparse: false,
            ..
        })
    ) {
        return false;
    }
    let object = state::object_clone_of(resource);
    let Some(Object::Image(image)) = object else {
        return false;
    };
    let Some(memory) = image.memory.memory else {
        return false;
    };
    host_visible(memory)
}

struct Attributed {
    resource: ObjectId,
    offset: u64,
    data: Vec<u8>,
}

fn attribute_segment(
    memory: ObjectId,
    start: u64,
    bytes: &[u8],
    tiled: &mut BTreeSet<ObjectId>,
    into: &mut Vec<Attributed>,
) {
    let end = start.saturating_add(bytes.len() as u64);
    let owners: Vec<state::MemoryOwner> = tables()
        .memory_owners_read()
        .get(&memory)
        .cloned()
        .unwrap_or_default();
    for owner in owners {
        let Some(span) = resource_span(owner.resource) else {
            continue;
        };
        if span.memory != memory {
            continue;
        }
        let first = start.max(span.bind.saturating_add(span.lower));
        let last = end.min(span.bind.saturating_add(span.upper));
        if last <= first {
            continue;
        }
        if tiled_host_image(owner.resource) {
            if tiled.insert(owner.resource) {
                state::warning_now(format!(
                    "image #{} uses optimal tiling in host visible memory and the application wrote to it, so host writes to it are unreproducible",
                    owner.resource
                ));
            }
            continue;
        }
        let run = (first - span.bind, last - span.bind);
        let window = (span.lower, span.upper);
        let lower = usize::try_from(first - start).unwrap_or(0);
        let upper = usize::try_from(last - start).unwrap_or(0);
        if upper <= lower || upper > bytes.len() {
            continue;
        }
        match rows_of_resource(owner.resource) {
            Some(rows) if !rows.is_empty() => {
                let fragments = expand_in_rows(&rows, &[run], window);
                for fragment in fragments {
                    let shadow_start = span.bind.saturating_add(fragment.start);
                    let length = fragment.end.saturating_sub(fragment.start);
                    if length == 0 {
                        continue;
                    }
                    let data = match crate::watch::read_shadow(memory, shadow_start, length) {
                        Some(data) => data,
                        None => {
                            let overlap_lower = fragment.start.max(run.0);
                            let overlap_upper = fragment.end.min(run.1);
                            if overlap_upper <= overlap_lower {
                                continue;
                            }
                            let slice_lower =
                                usize::try_from(span.bind + overlap_lower - start).unwrap_or(0);
                            let slice_upper =
                                usize::try_from(span.bind + overlap_upper - start).unwrap_or(0);
                            if slice_upper > bytes.len() || slice_lower >= slice_upper {
                                continue;
                            }
                            bytes[slice_lower..slice_upper].to_vec()
                        }
                    };
                    into.push(Attributed {
                        resource: owner.resource,
                        offset: fragment.start,
                        data,
                    });
                }
            }
            _ => {
                let fragments = expand_aligned(&[run], window);
                for (first, last) in fragments {
                    let overlap_lower = first.max(run.0);
                    let overlap_upper = last.min(run.1);
                    let slice_lower =
                        usize::try_from(span.bind.saturating_add(overlap_lower) - start)
                            .unwrap_or(0);
                    let slice_upper =
                        usize::try_from(span.bind.saturating_add(overlap_upper) - start)
                            .unwrap_or(0);
                    let (data, offset) = if slice_upper > slice_lower
                        && slice_upper <= bytes.len()
                        && (first, last) == (overlap_lower, overlap_upper)
                    {
                        (bytes[slice_lower..slice_upper].to_vec(), first)
                    } else {
                        let shadow_start = span.bind.saturating_add(first);
                        let length = last.saturating_sub(first);
                        let Some(data) = crate::watch::read_shadow(memory, shadow_start, length)
                        else {
                            continue;
                        };
                        (data, first)
                    };
                    into.push(Attributed {
                        resource: owner.resource,
                        offset,
                        data,
                    });
                }
            }
        }
    }
}

impl Layer {
    pub fn scan_watches(&mut self) {
        let sweep = crate::watch::scan();
        self.commit_sweep(sweep);
    }

    pub fn commit_sweep(&mut self, sweep: crate::watch::Sweep) {
        let mut attributed = Vec::new();
        let mut tiled = BTreeSet::new();
        for (memory, start, bytes) in sweep.writes() {
            attribute_segment(*memory, *start, bytes, &mut tiled, &mut attributed);
        }
        for write in attributed {
            self.record_host_write(write.resource, write.offset, write.data);
        }
        if !sweep.uncovered.is_empty() {
            self.warning(
                "host writes could not be copied back because no live mapping covers them, so the device reads stale content there"
                    .to_owned(),
            );
        }
    }

    fn record_host_write(&mut self, resource: ObjectId, offset: u64, data: Vec<u8>) {
        if data.is_empty()
            || !self.capturing()
            || self.boundary_taken
            || !self.frame_open
            || !self.captures_frame()
            || !self.frame.contains(resource)
        {
            return;
        }
        let sequence = self.next_sequence();
        self.extend_frame_stream(lampas_model::Record::HostWrite(HostWrite {
            sequence,
            frame_index: self.frame_index,
            resource,
            offset,
            data,
        }));
    }
}

pub fn finish_memory(memory: ObjectId) -> crate::watch::Sweep {
    crate::watch::finish(memory)
}
