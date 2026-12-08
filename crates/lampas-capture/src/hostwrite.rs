use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_model::vulkan::{HostWrite, Object};

use crate::state::{self, Layer, MemoryMapTable, MemoryOwnerKind, ResourceEntry, tables};

const WRITE_ALIGNMENT: u64 = 4;

#[derive(Clone, Copy)]
struct ResourceSpan {
    memory: ObjectId,
    bind: u64,
    lower: u64,
    upper: u64,
}

impl ResourceSpan {
    fn size(&self) -> u64 {
        self.upper.saturating_sub(self.lower)
    }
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

fn coherent(memory: ObjectId) -> bool {
    host_flags(memory).is_some_and(|flags| {
        flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            && flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
    })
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

fn coherent_span(resource: ObjectId) -> Option<ResourceSpan> {
    let span = resource_span(resource)?;
    coherent(span.memory).then_some(span)
}

pub fn memory_write(resource: ObjectId, start: u64, end: u64) -> Option<(ObjectId, u64, u64)> {
    let span = resource_span(resource)?;
    let first = start.max(span.lower);
    let last = end.min(span.upper);
    if last <= first {
        return None;
    }
    Some((
        span.memory,
        span.bind.saturating_add(first),
        span.bind.saturating_add(last),
    ))
}

fn copy_mapped(
    table: &MemoryMapTable,
    memory: ObjectId,
    offset: u64,
    size: u64,
) -> Option<Vec<u8>> {
    if size == 0 {
        return None;
    }
    let handle = tables().handles().handle(memory)?;
    let mapping = table.memory_maps.get(&handle).copied()?;
    if !mapping.covers(offset, size) {
        return None;
    }
    let length = usize::try_from(size).ok()?;
    let mut bytes = vec![0u8; length];
    unsafe {
        std::ptr::copy_nonoverlapping(mapping.pointer_at(offset), bytes.as_mut_ptr(), length);
    }
    Some(bytes)
}

pub fn read_resource_while_mapped(table: &MemoryMapTable, resource: ObjectId) -> Option<Vec<u8>> {
    let span = coherent_span(resource)?;
    copy_mapped(
        table,
        span.memory,
        span.bind.saturating_add(span.lower),
        span.size(),
    )
}

fn changed_spans(previous: &[u8], current: &[u8]) -> Vec<(u64, u64)> {
    let mut runs: Vec<(u64, u64)> = Vec::new();
    let mut index = 0usize;
    while index < current.len() {
        if previous[index] == current[index] {
            index = index.saturating_add(1);
            continue;
        }
        let start = index;
        while index < current.len() && previous[index] != current[index] {
            index = index.saturating_add(1);
        }
        runs.push((start as u64, index as u64));
    }
    runs
}

fn allocation_size(memory: ObjectId) -> Option<u64> {
    tables()
        .memory_objects
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&memory)
        .map(|object| object.size)
}

pub fn journal_allocation_size(memory: ObjectId) -> Option<u64> {
    allocation_size(memory)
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

fn shrink_inward(start: u64, end: u64, unit: u64, base: u64) -> Option<(u64, u64)> {
    if end <= start || unit == 0 || start < base {
        return None;
    }
    let first = base.saturating_add((start - base).div_ceil(unit) * unit);
    let last = base.saturating_add((end - base) / unit * unit);
    (last > first).then_some((first, last))
}

struct WindowWrite {
    offset: u64,
    data: Vec<u8>,
}

fn subtract_journal(
    journal: &[(ObjectId, u64, u64)],
    span: &ResourceSpan,
    fragments: &[ImageRow],
) -> Vec<ImageRow> {
    let mut survivors = Vec::new();
    for fragment in fragments {
        let memory_start = span.bind.saturating_add(fragment.start);
        let memory_end = span.bind.saturating_add(fragment.end);
        for (first, last) in
            crate::journal::uncovered(journal, span.memory, memory_start, memory_end)
        {
            let start = first.saturating_sub(span.bind);
            let end = last.saturating_sub(span.bind);
            let Some((start, end)) = shrink_inward(start, end, fragment.unit, fragment.start)
            else {
                continue;
            };
            survivors.push(ImageRow {
                start,
                end,
                unit: fragment.unit,
            });
        }
    }
    survivors.sort_unstable_by_key(|row| row.start);
    merge_rows(survivors)
}

fn plan_window(
    journal: &[(ObjectId, u64, u64)],
    baseline: Option<&[u8]>,
    zero_fill: bool,
    span: &ResourceSpan,
    window: (u64, u64),
    bytes: &[u8],
    rows: Option<&[ImageRow]>,
) -> Vec<WindowWrite> {
    let length = (window.1 - window.0) as usize;
    if bytes.len() != length {
        return Vec::new();
    }
    let zeroes;
    let previous = match baseline {
        Some(baseline) if baseline.len() == length => baseline,
        _ if zero_fill => {
            zeroes = vec![0u8; length];
            &zeroes
        }
        _ => return Vec::new(),
    };
    let runs = changed_spans(previous, bytes);
    if runs.is_empty() {
        return Vec::new();
    }
    let runs: Vec<(u64, u64)> = runs
        .into_iter()
        .map(|(start, end)| (start + window.0, end + window.0))
        .collect();
    let fragments = match rows {
        Some(rows) => expand_in_rows(rows, &runs, window),
        None => expand_aligned(&runs, window)
            .into_iter()
            .map(|(start, end)| ImageRow {
                start,
                end,
                unit: 1,
            })
            .collect(),
    };
    let survivors = subtract_journal(journal, span, &fragments);
    let mut writes = Vec::new();
    for fragment in survivors {
        let lower = usize::try_from(fragment.start - window.0).unwrap_or(0);
        let upper = usize::try_from(fragment.end - window.0).unwrap_or(0);
        if upper <= lower || upper > bytes.len() {
            continue;
        }
        writes.push(WindowWrite {
            offset: fragment.start,
            data: bytes[lower..upper].to_vec(),
        });
    }
    writes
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

fn memory_mapped(memory: ObjectId) -> bool {
    let Some(handle) = tables().handles().handle(memory) else {
        return false;
    };
    tables()
        .memory_maps_read()
        .memory_maps
        .contains_key(&handle)
}

fn unscanable_host_image(resource: ObjectId) -> bool {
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
    coherent(memory) && host_visible(memory) && memory_mapped(memory)
}

pub struct FlushedCopy {
    pub owner: state::MemoryOwner,
    pub start: u64,
    pub end: u64,
    pub bytes: Option<Vec<u8>>,
    pub journal: crate::journal::Snapshot,
}

impl Layer {
    pub fn commit_host_copies(&mut self, copies: Vec<crate::scan::HostCopy>) {
        if !self.capturing() {
            return;
        }
        for copy in copies {
            let Some(bytes) = copy.bytes else {
                if unscanable_host_image(copy.resource) {
                    self.blocker(format!(
                        "image #{} uses optimal tiling in host visible coherent memory, so the capture cannot scan its content and host writes to it are unreproducible",
                        copy.resource
                    ));
                }
                continue;
            };
            let Some(span) = resource_span(copy.resource) else {
                continue;
            };
            if bytes.len() as u64 != span.size() {
                continue;
            }
            let rows = rows_of_resource(copy.resource);
            let records = {
                let baseline = self.host_versions.get(&copy.resource);
                let baseline = baseline.and_then(|baseline| {
                    let length = usize::try_from(span.size()).ok()?;
                    (baseline.len() == length).then_some(&baseline[..])
                });
                plan_window(
                    &copy.journal,
                    baseline,
                    false,
                    &span,
                    (span.lower, span.upper),
                    &bytes,
                    rows.as_deref(),
                )
            };
            self.host_versions.insert(copy.resource, bytes);
            for write in records {
                self.record_host_write(copy.resource, write.offset, write.data);
            }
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

    pub fn commit_flushed_copies(&mut self, copies: Vec<FlushedCopy>) {
        if !self.capturing() {
            return;
        }
        for copy in copies {
            self.commit_flushed_copy(&copy);
        }
    }

    fn commit_flushed_copy(&mut self, copy: &FlushedCopy) {
        let resource = copy.owner.resource;
        if copy.owner.kind == MemoryOwnerKind::Image && footprint_union(resource).is_none() {
            self.blocker(format!(
                "the application flushed {} byte(s) of mapped memory that backs image #{resource}, whose tiling is not host linear, so the capture cannot reproduce what that image held",
                copy.end - copy.start
            ));
            return;
        }
        let Some(bytes) = copy.bytes.as_ref() else {
            self.warning(format!(
                "the application flushed {} byte(s) of mapped memory that backs resource #{resource} but the capture no longer sees a mapping there, so those bytes are unrecorded",
                copy.end - copy.start
            ));
            return;
        };
        let Some(span) = resource_span(resource) else {
            return;
        };
        let window = (
            copy.start.saturating_sub(copy.owner.offset),
            copy.end.saturating_sub(copy.owner.offset),
        );
        if window.1 <= window.0 || window.0 < span.lower || window.1 > span.upper {
            return;
        }
        if bytes.len() as u64 != window.1 - window.0 {
            return;
        }
        let rows = rows_of_resource(resource);
        let records = {
            let baseline = self.host_versions.get(&resource).and_then(|baseline| {
                let length = usize::try_from(span.size()).ok()?;
                if baseline.len() != length {
                    return None;
                }
                let lower = usize::try_from(window.0 - span.lower).ok()?;
                let upper = usize::try_from(window.1 - span.lower).ok()?;
                (upper <= length).then_some(&baseline[lower..upper])
            });
            plan_window(
                &copy.journal,
                baseline,
                true,
                &span,
                window,
                bytes,
                rows.as_deref(),
            )
        };
        self.splice_host_version(resource, &span, window, bytes);
        for write in records {
            self.record_host_write(resource, write.offset, write.data);
        }
    }

    fn splice_host_version(
        &mut self,
        resource: ObjectId,
        span: &ResourceSpan,
        window: (u64, u64),
        bytes: &[u8],
    ) {
        let Ok(size) = usize::try_from(span.size()) else {
            return;
        };
        let (Ok(lower), Ok(upper)) = (
            usize::try_from(window.0 - span.lower),
            usize::try_from(window.1 - span.lower),
        ) else {
            return;
        };
        if upper > size || lower >= upper || upper - lower != bytes.len() {
            return;
        }
        let slot = self
            .host_versions
            .entry(resource)
            .or_insert_with(|| vec![0u8; size]);
        if slot.len() != size {
            return;
        }
        slot[lower..upper].copy_from_slice(bytes);
    }
}

pub fn scan_unmapped_memory(memory: ObjectId) -> Vec<crate::scan::HostCopy> {
    let mut copies = Vec::new();
    let owners: Vec<state::MemoryOwner> = tables()
        .memory_owners_read()
        .get(&memory)
        .cloned()
        .unwrap_or_default();
    if owners.is_empty() {
        return copies;
    }
    let journal = crate::journal::snapshot();
    let table = tables().memory_maps_read();
    for owner in owners {
        let Some(span) = coherent_span(owner.resource) else {
            continue;
        };
        if span.memory != memory {
            continue;
        }
        copies.push(crate::scan::HostCopy {
            resource: owner.resource,
            bytes: copy_mapped(
                &table,
                memory,
                span.bind.saturating_add(span.lower),
                span.size(),
            ),
            journal: std::sync::Arc::clone(&journal),
        });
    }
    copies
}

pub fn scan_flushed_ranges(flushed: &[(vk::DeviceMemory, u64, u64)]) -> Vec<FlushedCopy> {
    let mut copies = Vec::new();
    let journal = crate::journal::snapshot();
    let table = tables().memory_maps_read();
    for (handle, start, size) in flushed {
        let Some(memory) = tables()
            .handles()
            .id(ObjectKind::Memory, handle.as_raw() as usize)
        else {
            continue;
        };
        let owners: Vec<state::MemoryOwner> = tables()
            .memory_owners_read()
            .get(&memory)
            .cloned()
            .unwrap_or_default();
        if owners.is_empty() {
            continue;
        }
        let Some(allocation) = allocation_size(memory) else {
            continue;
        };
        let (start, size) = if *size == u64::MAX {
            (0u64, allocation)
        } else {
            (*start, *size)
        };
        let end = start.saturating_add(size);
        for owner in owners {
            scan_flushed_owner(
                &table,
                memory,
                allocation,
                (start, end),
                owner,
                &journal,
                &mut copies,
            );
        }
    }
    copies
}

fn scan_flushed_owner(
    table: &MemoryMapTable,
    memory: ObjectId,
    allocation: u64,
    window: (u64, u64),
    owner: state::MemoryOwner,
    journal: &crate::journal::Snapshot,
    copies: &mut Vec<FlushedCopy>,
) {
    match owner.kind {
        MemoryOwnerKind::Buffer => {
            let span = (
                owner.offset,
                owner.end(allocation).min(allocation).max(owner.offset),
            );
            let lower = window.0.max(span.0);
            let upper = window.1.min(span.1);
            if upper <= lower {
                return;
            }
            let first = lower - (lower - span.0) % WRITE_ALIGNMENT;
            let last = upper
                .saturating_add(
                    (WRITE_ALIGNMENT - (upper - span.0) % WRITE_ALIGNMENT) % WRITE_ALIGNMENT,
                )
                .min(span.1);
            if last <= first {
                return;
            }
            let bytes = copy_mapped(table, memory, first, last - first);
            copies.push(FlushedCopy {
                owner,
                start: first,
                end: last,
                bytes,
                journal: std::sync::Arc::clone(journal),
            });
        }
        MemoryOwnerKind::Image => {
            let Some(rows) = image_rows(owner.resource) else {
                if footprint_union(owner.resource).is_some() {
                    return;
                }
                let lower = window.0.max(owner.offset);
                let upper = window.1.min(allocation);
                if upper <= lower {
                    return;
                }
                copies.push(FlushedCopy {
                    owner,
                    start: lower,
                    end: upper,
                    bytes: copy_mapped(table, memory, lower, upper - lower),
                    journal: std::sync::Arc::clone(journal),
                });
                return;
            };
            let run = (
                window.0.saturating_sub(owner.offset),
                window.1.saturating_sub(owner.offset),
            );
            if run.1 <= run.0 {
                return;
            }
            let fragments = expand_in_rows(&rows, &[run], (0, u64::MAX));
            for fragment in fragments {
                let start = owner.offset.saturating_add(fragment.start);
                let end = owner.offset.saturating_add(fragment.end);
                let bytes = copy_mapped(table, memory, start, end - start);
                copies.push(FlushedCopy {
                    owner,
                    start,
                    end,
                    bytes,
                    journal: std::sync::Arc::clone(journal),
                });
            }
        }
    }
}
