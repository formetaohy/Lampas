use std::sync::Arc;

use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};

use crate::state::{self, tables};

pub fn invalidate_read(memory: usize, start: u64, end: u64, window: Option<(u64, u64)>) {
    let Some(id) = tables().handles().id(ObjectKind::Memory, memory) else {
        return;
    };
    let Some(domain) = memory_domain(id) else {
        return;
    };
    domain.invalidate(start, end, window);
}

const HOST_COHERENT: u32 = vk::MemoryPropertyFlags::HOST_COHERENT.as_raw();

pub struct MemoryDomain {
    device: vk::Device,
    memory: vk::DeviceMemory,
    allocation_size: u64,
    memory_type_index: u32,
    atom: u64,
    next: Arc<crate::ffi::DeviceNext>,
    instance: crate::ffi::InstanceNext,
    physical_device: vk::PhysicalDevice,
}

pub fn memory_domain(memory: ObjectId) -> Option<MemoryDomain> {
    let object = {
        tables()
            .memory_objects
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&memory)
            .copied()?
    };
    let registry = tables().registry_read();
    let device = registry.devices.get(&object.device)?;
    let physical = registry
        .physical_devices
        .get(&(device.physical_device.as_raw() as usize))?;
    Some(MemoryDomain {
        device: vk::Device::from_raw(object.device as u64),
        memory: vk::DeviceMemory::from_raw(object.handle as u64),
        allocation_size: object.size,
        memory_type_index: object.memory_type_index,
        atom: physical.noncoherent_atom.max(1),
        next: Arc::clone(&device.next),
        instance: device.instance,
        physical_device: device.physical_device,
    })
}

impl MemoryDomain {
    fn ensure_types(&self) {
        let key = self.physical_device.as_raw() as usize;
        let known = tables()
            .registry_read()
            .physical_devices
            .get(&key)
            .is_some_and(|data| !data.memory_types.is_empty());
        if known {
            return;
        }
        let mut properties = vk::PhysicalDeviceMemoryProperties::default();
        unsafe {
            (self.instance.get_physical_device_memory_properties)(
                self.physical_device,
                &mut properties,
            )
        };
        let heaps = crate::translate::memory_heaps(&properties);
        let types = crate::translate::memory_types(&properties);
        let mut registry = tables().registry_write();
        if let Some(data) = registry.physical_devices.get_mut(&key)
            && data.memory_types.is_empty()
        {
            data.memory_heaps = heaps;
            data.memory_types = types;
        }
    }

    fn rounded(&self, start: u64, end: u64) -> (u64, u64) {
        let atom = self.atom;
        let lower = start / atom * atom;
        let upper = end.min(self.allocation_size).div_ceil(atom) * atom;
        (lower, upper.min(self.allocation_size))
    }

    fn clamped(&self, start: u64, end: u64, window: (u64, u64)) -> Option<(u64, u64)> {
        let (start, end) = (start.max(window.0), end.min(window.1));
        if end <= start {
            return None;
        }
        let (lower, upper) = self.rounded(start, end);
        (upper > lower).then_some((lower, upper))
    }

    fn emit(&self, ranges: Vec<(u64, u64)>, flush: bool) {
        if ranges.is_empty() {
            return;
        }
        let mut ranges = ranges;
        ranges.retain(|(start, end)| end > start);
        ranges.sort_unstable();
        ranges.dedup();
        let merged = ranges
            .into_iter()
            .map(|(start, end)| {
                vk::MappedMemoryRange::default()
                    .memory(self.memory)
                    .offset(start)
                    .size(end - start)
            })
            .collect::<Vec<vk::MappedMemoryRange<'static>>>();
        if merged.is_empty() {
            return;
        }
        let result = unsafe {
            if flush {
                (self.next.flush_mapped_memory_ranges)(
                    self.device,
                    merged.len() as u32,
                    merged.as_ptr(),
                )
            } else {
                (self.next.invalidate_mapped_memory_ranges)(
                    self.device,
                    merged.len() as u32,
                    merged.as_ptr(),
                )
            }
        };
        if result != vk::Result::SUCCESS {
            let action = if flush { "flush" } else { "invalidate" };
            state::warning_now(format!(
                "capture could not {action} non-coherent memory ranges: {result:?}"
            ));
        }
    }

    fn active(&self) -> bool {
        self.ensure_types();
        let registry = tables().registry_read();
        let Some(physical) = registry
            .physical_devices
            .get(&(self.physical_device.as_raw() as usize))
        else {
            return false;
        };
        physical
            .memory_types
            .get(self.memory_type_index as usize)
            .is_some_and(|memory_type| memory_type.flags & HOST_COHERENT == 0)
    }

    pub fn flush(&self, writes: Vec<(u64, u64)>, windows: &[(u64, u64)]) {
        if writes.is_empty() || !self.active() {
            return;
        }
        let mut ranges = Vec::new();
        for (start, end) in writes {
            for window in windows {
                if let Some(range) = self.clamped(start, end, *window) {
                    ranges.push(range);
                }
            }
        }
        self.emit(ranges, true);
    }

    pub fn invalidate(&self, start: u64, end: u64, window: Option<(u64, u64)>) {
        if end <= start || !self.active() {
            return;
        }
        let window = window.unwrap_or((0, self.allocation_size));
        let ranges: Vec<(u64, u64)> = self.clamped(start, end, window).into_iter().collect();
        self.emit(ranges, false);
    }
}
