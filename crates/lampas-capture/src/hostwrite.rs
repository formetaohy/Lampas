use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_model::vulkan::{HostWrite, Object};

use crate::state::{self, Layer, MemoryMapTable, MemoryOwnerKind, tables};

const WRITE_ALIGNMENT: u64 = 4;

#[derive(Clone, Copy, Debug)]
struct BufferBinding {
    memory: ObjectId,
    offset: u64,
    size: u64,
}

fn buffer_binding(buffer: ObjectId) -> Option<BufferBinding> {
    let object = state::object_clone_of(buffer)?;
    let Object::Buffer(recorded) = object else {
        return None;
    };
    let memory = recorded.memory.memory?;
    if recorded.sparse() {
        return None;
    }
    Some(BufferBinding {
        memory,
        offset: recorded.memory.offset,
        size: recorded.size,
    })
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

fn coherent_of_buffer(buffer: ObjectId) -> bool {
    buffer_binding(buffer).is_some_and(|binding| coherent(binding.memory))
}

fn image_footprint(
    image: ObjectId,
) -> Option<(
    std::sync::Arc<lampas_model::vulkan::LinearImageMemory>,
    u64,
    u64,
)> {
    let entry = tables().resources_read().get(&image).cloned()?;
    let crate::state::ResourceEntry::Image { linear, sparse, .. } = entry else {
        return None;
    };
    if !linear || sparse {
        return None;
    }
    let memory = tables()
        .linear_memory
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&image)
        .cloned()?;
    let mut lower = u64::MAX;
    let mut upper = 0u64;
    for subresource in &memory.subresources {
        lower = lower.min(subresource.offset);
        upper = upper.max(subresource.offset.saturating_add(subresource.size));
    }
    (upper > lower).then_some((memory, lower, upper))
}

fn image_binding(image: ObjectId) -> Option<BufferBinding> {
    let object = state::object_clone_of(image)?;
    let Object::Image(recorded) = object else {
        return None;
    };
    let memory = recorded.memory.memory?;
    let (_, lower, upper) = image_footprint(image)?;
    Some(BufferBinding {
        memory,
        offset: recorded.memory.offset.saturating_add(lower),
        size: upper.saturating_sub(lower),
    })
}

fn eligible_image(image: ObjectId) -> Option<BufferBinding> {
    let binding = image_binding(image)?;
    if !coherent(binding.memory) {
        return None;
    }
    Some(binding)
}

pub fn texel_alignment_of(resource: ObjectId) -> u64 {
    let Some(entry) = tables().resources_read().get(&resource).cloned() else {
        return WRITE_ALIGNMENT;
    };
    let crate::state::ResourceEntry::Image {
        pixel_format: Some(format),
        ..
    } = entry
    else {
        return WRITE_ALIGNMENT;
    };
    let mut alignment = WRITE_ALIGNMENT;
    for aspect in [
        lampas_image::ImageAspect::Color,
        lampas_image::ImageAspect::Depth,
        lampas_image::ImageAspect::Stencil,
        lampas_image::ImageAspect::Plane0,
        lampas_image::ImageAspect::Plane1,
        lampas_image::ImageAspect::Plane2,
    ] {
        let Some(bytes) = format.aspect_bytes(aspect) else {
            continue;
        };
        alignment = lcm(alignment, u64::from(bytes));
    }
    alignment
}

fn lcm(first: u64, second: u64) -> u64 {
    if first == 0 || second == 0 {
        return first.max(second);
    }
    let mut a = first;
    let mut b = second;
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    first / a * second
}

fn eligible(buffer: ObjectId) -> Option<BufferBinding> {
    let binding = buffer_binding(buffer)?;
    if !coherent(binding.memory) {
        return None;
    }
    Some(binding)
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
    let buffer = eligible(resource);
    let image = eligible_image(resource);
    let binding = buffer.or(image)?;
    copy_mapped(table, binding.memory, binding.offset, binding.size)
}

fn align_to(granularity: u64, start: u64, length: u64, limit: u64) -> Option<(u64, u64)> {
    let aligned_start = start - start % granularity;
    let aligned_end = (start.saturating_add(length))
        .div_ceil(granularity)
        .saturating_mul(granularity)
        .min(limit);
    (aligned_end > aligned_start).then_some((aligned_start, aligned_end))
}

fn changed_runs(previous: &[u8], current: &[u8], granularity: u64) -> Vec<(u64, u64)> {
    let limit = current.len() as u64;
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
        let Some((start, end)) = align_to(granularity, start as u64, (index - start) as u64, limit)
        else {
            continue;
        };
        match runs.last_mut() {
            Some(last) if start <= last.1 => last.1 = last.1.max(end),
            _ => runs.push((start, end)),
        }
    }
    runs
}

fn allocation_size(memory: ObjectId) -> u64 {
    tables()
        .memory_objects
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&memory)
        .map(|object| object.size)
        .unwrap_or(u64::MAX)
}

fn image_span(image: ObjectId) -> Option<(u64, u64)> {
    let memory = tables()
        .linear_memory
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let memory = memory.get(&image)?;
    let mut lower = u64::MAX;
    let mut upper = 0u64;
    for subresource in &memory.subresources {
        lower = lower.min(subresource.offset);
        upper = upper.max(subresource.offset.saturating_add(subresource.size));
    }
    (upper > lower).then_some((lower, upper))
}

pub struct FlushedCopy {
    pub memory: ObjectId,
    pub owner: state::MemoryOwner,
    pub resource_offset: u64,
    pub start: u64,
    pub end: u64,
    pub bytes: Option<Vec<u8>>,
}

impl Layer {
    pub fn commit_host_copies(&mut self, copies: Vec<crate::scan::HostCopy>) {
        if !self.capturing() {
            return;
        }
        for copy in copies {
            let Some(bytes) = copy.bytes else {
                continue;
            };
            let resource = copy.resource;
            let granularity = texel_alignment_of(resource);
            let previous = self.host_versions.get(&resource);
            let runs = match previous {
                Some(previous) if previous.len() == bytes.len() => {
                    changed_runs(previous, &bytes, granularity)
                }
                _ => Vec::new(),
            };
            let base = image_footprint(resource).map_or(0, |(_, lower, _)| lower);
            for (start, end) in runs {
                let data = bytes[start as usize..end as usize].to_vec();
                self.record_host_write(resource, base + start, data);
            }
            self.host_versions.insert(resource, bytes);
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
            match copy.owner.kind {
                MemoryOwnerKind::Buffer => self.commit_flushed_buffer(&copy),
                MemoryOwnerKind::Image => self.commit_flushed_image(&copy),
            }
        }
    }

    fn commit_flushed_buffer(&mut self, copy: &FlushedCopy) {
        let Some(bytes) = copy.bytes.as_ref() else {
            self.warning(format!(
                "the application flushed {} byte(s) of mapped memory that backs buffer #{} but the capture no longer sees a mapping there, so those bytes are unrecorded",
                copy.end - copy.start,
                copy.owner.resource
            ));
            return;
        };
        self.record_host_write(copy.owner.resource, copy.resource_offset, bytes.clone());
        self.refresh_host_version(copy, bytes);
    }

    fn refresh_host_version(&mut self, copy: &FlushedCopy, bytes: &[u8]) {
        let binding = match copy.owner.kind {
            MemoryOwnerKind::Buffer => {
                if !coherent_of_buffer(copy.owner.resource) {
                    return;
                }
                buffer_binding(copy.owner.resource)
            }
            MemoryOwnerKind::Image => eligible_image(copy.owner.resource),
        };
        let Some(binding) = binding else {
            return;
        };
        let size = binding.size as usize;
        let lower = copy.start.saturating_sub(binding.offset) as usize;
        let upper = copy.end.saturating_sub(binding.offset) as usize;
        if upper > size || lower >= upper {
            return;
        }
        let slot = self
            .host_versions
            .entry(copy.owner.resource)
            .or_insert_with(|| vec![0u8; size]);
        if slot.len() != size {
            return;
        }
        slot[lower..upper].copy_from_slice(&bytes[..upper - lower]);
    }

    fn commit_flushed_image(&mut self, copy: &FlushedCopy) {
        if image_footprint(copy.owner.resource).is_none() {
            self.blocker(format!(
                "the application flushed {} byte(s) of mapped memory that backs image #{}, whose tiling is not host linear, so the capture cannot reproduce what that image held",
                copy.end - copy.start,
                copy.owner.resource
            ));
            return;
        }
        let Some(bytes) = copy.bytes.as_ref() else {
            self.warning(format!(
                "the application flushed {} byte(s) of mapped memory that backs image #{} but the capture no longer sees a mapping there, so those bytes are unrecorded",
                copy.end - copy.start,
                copy.owner.resource
            ));
            return;
        };
        self.record_host_write(copy.owner.resource, copy.resource_offset, bytes.clone());
        self.refresh_host_version(copy, bytes);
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
    let allocation = allocation_size(memory);
    let table = tables().memory_maps_read();
    for owner in owners {
        let (offset, size) = match owner.kind {
            MemoryOwnerKind::Buffer => {
                if !coherent_of_buffer(owner.resource) {
                    continue;
                }
                (
                    owner.offset,
                    owner
                        .size
                        .unwrap_or(allocation.saturating_sub(owner.offset)),
                )
            }
            MemoryOwnerKind::Image => {
                let Some(binding) = eligible_image(owner.resource) else {
                    continue;
                };
                if binding.memory != memory {
                    continue;
                }
                (binding.offset, binding.size)
            }
        };
        copies.push(crate::scan::HostCopy {
            resource: owner.resource,
            bytes: copy_mapped(&table, memory, offset, size),
        });
    }
    copies
}

pub fn scan_flushed_ranges(flushed: &[(vk::DeviceMemory, u64, u64)]) -> Vec<FlushedCopy> {
    let mut copies = Vec::new();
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
        let allocation = allocation_size(memory);
        let (start, size) = if *size == u64::MAX {
            (0u64, allocation)
        } else {
            (*start, *size)
        };
        let end = start.saturating_add(size);
        for owner in owners {
            let span = match owner.kind {
                MemoryOwnerKind::Buffer => (
                    owner.offset,
                    owner.end(allocation).min(allocation).max(owner.offset),
                ),
                MemoryOwnerKind::Image => {
                    let (first, last) = image_span(owner.resource)
                        .unwrap_or((0, allocation.saturating_sub(owner.offset)));
                    (
                        owner.offset.saturating_add(first),
                        owner.offset.saturating_add(last),
                    )
                }
            };
            let lower = start.max(span.0);
            let upper = end.min(span.1);
            if upper <= lower {
                continue;
            }
            let limit = allocation.max(span.1);
            let granularity = match owner.kind {
                MemoryOwnerKind::Image => texel_alignment_of(owner.resource),
                MemoryOwnerKind::Buffer => WRITE_ALIGNMENT,
            };
            let Some((aligned_start, aligned_end)) =
                align_to(granularity, lower, upper - lower, limit)
            else {
                continue;
            };
            let bytes = copy_mapped(
                &table,
                memory,
                aligned_start,
                aligned_end.saturating_sub(aligned_start),
            );
            let resource_offset = aligned_start.saturating_sub(owner.offset);
            copies.push(FlushedCopy {
                memory,
                owner,
                resource_offset,
                start: aligned_start,
                end: aligned_end,
                bytes,
            });
        }
    }
    copies
}
