use std::collections::BTreeSet;

use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_model::vulkan::{HostWrite, Object};

use crate::state::{self, Layer, MemoryOwnerKind, tables};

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

fn read_mapped(memory: ObjectId, offset: u64, size: u64) -> Option<Vec<u8>> {
    if size == 0 {
        return None;
    }
    let handle = tables().handles().handle(memory)?;
    let mapping = tables()
        .memory_maps_read()
        .memory_maps
        .get(&handle)
        .copied()?;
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

fn coherent(memory: ObjectId) -> bool {
    host_flags(memory).is_some_and(|flags| {
        flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            && flags.contains(vk::MemoryPropertyFlags::HOST_COHERENT)
    })
}

fn align(start: u64, length: u64, limit: u64) -> Option<(u64, u64)> {
    let aligned_start = start - start % WRITE_ALIGNMENT;
    let aligned_end = (start.saturating_add(length))
        .div_ceil(WRITE_ALIGNMENT)
        .saturating_mul(WRITE_ALIGNMENT)
        .min(limit);
    (aligned_end > aligned_start).then_some((aligned_start, aligned_end))
}

fn changed_runs(previous: &[u8], current: &[u8]) -> Vec<(u64, u64)> {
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
        let Some((start, end)) = align(start as u64, (index - start) as u64, limit) else {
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
    let linear = tables()
        .linear_memory
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&image)
        .cloned()?;
    let mut start = u64::MAX;
    let mut end = 0u64;
    for subresource in &linear.subresources {
        start = start.min(subresource.offset);
        end = end.max(subresource.offset.saturating_add(subresource.size));
    }
    (end > start).then_some((start, end))
}

impl Layer {
    pub fn record_host_write(&mut self, resource: ObjectId, offset: u64, data: Vec<u8>) {
        if data.is_empty() || !self.capturing() || self.boundary_taken {
            return;
        }
        if !self.frame_open || !self.captures_frame() || !self.frame.contains(resource) {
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

    pub fn capture_host_versions(&mut self, resources: &BTreeSet<ObjectId>) {
        if !self.capturing() || self.boundary_taken || !self.frame_open || !self.captures_frame() {
            return;
        }
        for resource in resources {
            self.capture_host_version(*resource);
        }
    }

    pub fn capture_unmapped_memory(&mut self, memory: ObjectId) {
        if !self.capturing() || self.boundary_taken || !self.frame_open || !self.captures_frame() {
            return;
        }
        let owners = tables()
            .memory_owners_read()
            .get(&memory)
            .cloned()
            .unwrap_or_default();
        for owner in owners {
            self.capture_host_version(owner.resource);
        }
    }

    fn capture_host_version(&mut self, resource: ObjectId) {
        if !self.frame.contains(resource) {
            return;
        }
        let Some(binding) = buffer_binding(resource) else {
            return;
        };
        if binding.size == 0 || !coherent(binding.memory) {
            return;
        }
        let Some(bytes) = read_mapped(binding.memory, binding.offset, binding.size) else {
            return;
        };
        let runs: Vec<(u64, u64)> = match self.host_versions.get(&resource) {
            Some(previous) if previous.len() == bytes.len() => changed_runs(previous, &bytes),
            _ => Vec::new(),
        };
        for (start, end) in runs {
            let (Ok(start), Ok(end)) = (usize::try_from(start), usize::try_from(end)) else {
                continue;
            };
            self.record_host_write(resource, start as u64, bytes[start..end].to_vec());
        }
        self.host_versions.insert(resource, bytes);
    }

    pub fn capture_flushed_ranges(&mut self, ranges: &[(vk::DeviceMemory, u64, u64)]) {
        if !self.capturing() || self.boundary_taken || !self.frame_open || !self.captures_frame() {
            return;
        }
        for (handle, offset, size) in ranges {
            let Some(memory) = tables()
                .handles()
                .id(ObjectKind::Memory, handle.as_raw() as usize)
            else {
                continue;
            };
            let owners = tables()
                .memory_owners_read()
                .get(&memory)
                .cloned()
                .unwrap_or_default();
            let allocation = allocation_size(memory);
            let flushed_end = if *size == u64::MAX {
                allocation
            } else {
                offset.saturating_add(*size)
            };
            for owner in owners {
                if !self.frame.contains(owner.resource) {
                    continue;
                }
                let owner_end = owner.end(allocation);
                if owner_end <= *offset || owner.offset >= flushed_end {
                    continue;
                }
                match owner.kind {
                    MemoryOwnerKind::Buffer => {
                        self.capture_flushed_buffer(memory, &owner, *offset, flushed_end)
                    }
                    MemoryOwnerKind::Image => {
                        self.capture_flushed_image(memory, &owner, *offset, flushed_end)
                    }
                }
            }
        }
    }

    fn capture_flushed_buffer(
        &mut self,
        memory: ObjectId,
        owner: &state::MemoryOwner,
        start: u64,
        end: u64,
    ) {
        let allocation = allocation_size(memory);
        let Some(binding) = buffer_binding(owner.resource) else {
            return;
        };
        let lower = start.max(owner.offset);
        let upper = end
            .min(owner.end(allocation))
            .min(owner.offset.saturating_add(binding.size));
        if upper <= lower {
            return;
        }
        let Some((aligned_start, aligned_end)) =
            align(lower - owner.offset, upper - lower, binding.size)
        else {
            return;
        };
        let span = aligned_end - aligned_start;
        let Some(bytes) = read_mapped(memory, owner.offset.saturating_add(aligned_start), span)
        else {
            self.warning(format!(
                "the application flushed {span} byte(s) of host memory backing buffer #{}, which this capture never mapped, so the write is missing from the capture",
                owner.resource
            ));
            return;
        };
        self.record_host_write(owner.resource, aligned_start, bytes.clone());
        self.refresh_host_version(owner.resource, binding, aligned_start, &bytes);
    }

    fn refresh_host_version(
        &mut self,
        resource: ObjectId,
        binding: BufferBinding,
        start: u64,
        bytes: &[u8],
    ) {
        let Some(version) = self.host_versions.get_mut(&resource) else {
            if let Some(full) = read_mapped(binding.memory, binding.offset, binding.size) {
                self.host_versions.insert(resource, full);
            }
            return;
        };
        if version.len() != usize::try_from(binding.size).unwrap_or(0) {
            return;
        }
        let offset = usize::try_from(start).unwrap_or(usize::MAX);
        let Some(slot) = version.get_mut(offset..offset.saturating_add(bytes.len())) else {
            return;
        };
        slot.copy_from_slice(bytes);
    }

    fn capture_flushed_image(
        &mut self,
        memory: ObjectId,
        owner: &state::MemoryOwner,
        start: u64,
        end: u64,
    ) {
        let allocation = allocation_size(memory);
        let span = image_span(owner.resource).unwrap_or((owner.offset, owner.end(allocation)));
        let lower = start.max(owner.offset.saturating_add(span.0));
        let upper = end.min(owner.offset.saturating_add(span.1));
        if upper <= lower {
            return;
        }
        self.blocker(format!(
            "the application flushed {} byte(s) of mapped memory that backs image #{}, and this build records host writes to buffers only, so the capture cannot reproduce what that image held",
            upper - lower,
            owner.resource
        ));
    }
}
