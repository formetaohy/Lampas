use std::collections::BTreeMap;
use std::collections::BTreeSet;

use ash::vk::{self, Handle};
use lampas_core::ObjectId;
use lampas_model::vulkan::{
    BufferSlice, DescriptorBindingContent, DescriptorContent, Indirect2Dispatch, SbtRegion,
};

use crate::state::tables;

pub const INDIRECT2_WIDTH: u64 = lampas_model::vulkan::INDIRECT2_BYTES;

#[derive(Clone)]
pub struct IndirectScan {
    pub recording: u32,
    pub dispatches: Vec<(u32, BufferSlice)>,
    pub range_arrays: Vec<(lampas_core::ObjectId, u64, u64)>,
    pub reads: BTreeMap<u32, Vec<u8>>,
}

#[derive(Clone, Copy)]
pub struct IndirectDeclaration {
    pub command: u32,
    pub dispatch: Indirect2Dispatch,
}

pub fn scan(recordings: &BTreeSet<u32>, declared: &BTreeSet<(u32, u32)>) -> Vec<IndirectScan> {
    let table = tables().recordings_read();
    let mut scans = Vec::new();
    for recording in recordings {
        let Some(entry) = table.get(recording) else {
            continue;
        };
        let buffer = crate::state::lock_recording(entry);
        let dispatches: Vec<(u32, BufferSlice)> = buffer
            .indirect2
            .iter()
            .filter(|(ordinal, _)| !declared.contains(&(*recording, *ordinal)))
            .copied()
            .collect();
        let mut range_arrays: Vec<(lampas_core::ObjectId, u64, u64)> = buffer
            .range_arrays
            .iter()
            .copied()
            .filter(|(buffer, _, _)| !buffer.is_none())
            .collect();
        range_arrays.sort();
        range_arrays.dedup();
        if dispatches.is_empty() && range_arrays.is_empty() {
            continue;
        }
        scans.push(IndirectScan {
            recording: *recording,
            dispatches,
            range_arrays,
            reads: BTreeMap::new(),
        });
    }
    scans
}

pub fn read_structs(mut scans: Vec<IndirectScan>, trigger: vk::Queue) -> Vec<IndirectScan> {
    let mut grouped: BTreeMap<usize, Vec<(usize, u32, vk::Buffer, u64)>> = BTreeMap::new();
    for (scan_index, scan) in scans.iter().enumerate() {
        for (ordinal, slice) in &scan.dispatches {
            let device = match tables().resources_read().get(&slice.buffer) {
                Some(crate::state::ResourceEntry::Buffer {
                    device, readable, ..
                }) if *readable => Some(*device),
                _ => None,
            };
            let handle = tables().handles().handle(slice.buffer);
            let (Some(device), Some(handle)) = (device, handle) else {
                continue;
            };
            grouped.entry(device).or_default().push((
                scan_index,
                *ordinal,
                vk::Buffer::from_raw(handle as u64),
                slice.offset,
            ));
        }
    }
    for (device, reads) in grouped {
        let Some(snapshot) = harness(device, trigger) else {
            continue;
        };
        let ranges: Vec<(vk::Buffer, u64, u64)> = reads
            .iter()
            .map(|&(_, _, buffer, offset)| (buffer, offset, INDIRECT2_WIDTH))
            .collect();
        let mut read_warnings = Vec::new();
        let Some(contents) = snapshot.read_ranges(&ranges, &mut read_warnings) else {
            continue;
        };
        for (position, (scan_index, ordinal, _, _)) in reads.iter().enumerate() {
            if let Some(scan) = scans.get_mut(*scan_index) {
                scan.reads.insert(*ordinal, contents[position].clone());
            }
        }
    }
    scans
}

pub fn device_of_slice(slice: &BufferSlice) -> Option<usize> {
    match tables().resources_read().get(&slice.buffer) {
        Some(crate::state::ResourceEntry::Buffer { device, .. }) => Some(*device),
        _ => None,
    }
}

pub fn queues_of_device(device: usize) -> Vec<vk::Queue> {
    tables()
        .registry_read()
        .queues
        .iter()
        .filter(|(_, candidate)| candidate.device == device)
        .map(|(handle, _)| vk::Queue::from_raw(*handle as u64))
        .collect()
}

fn harness(device: usize, trigger: vk::Queue) -> Option<crate::readback::Snapshot> {
    let registry = tables().registry_read();
    let data = registry.devices.get(&device)?;
    let (queue, family) = {
        if let Some(trigger_data) = crate::state::queue_data_of(trigger)
            && trigger_data.device == device
        {
            (trigger, trigger_data.info.family)
        } else {
            let (handle, family) = registry
                .queues
                .iter()
                .find(|(_, candidate)| candidate.device == device)
                .map(|(handle, candidate)| (*handle, candidate.info.family))?;
            (vk::Queue::from_raw(handle as u64), family)
        }
    };
    Some(crate::readback::Snapshot {
        spool: tables().spool.clone(),
        device: vk::Device::from_raw(device as u64),
        next: std::sync::Arc::clone(&data.next),
        instance: data.instance,
        physical_device: data.physical_device,
        queue,
        family,
        graphics: true,
        set_device_loader_data: data.set_device_loader_data,
        features: data.features,
        ash: std::sync::Arc::clone(&data.ash),
        buffers: Vec::new(),
        images: Vec::new(),
        memories: Vec::new(),
    })
}

fn u64_at(bytes: &[u8], offset: usize) -> u64 {
    let end = offset.saturating_add(8).min(bytes.len());
    if offset >= end || end - offset < 8 {
        return 0;
    }
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap_or([0; 8]))
}

fn u32_at(bytes: &[u8], offset: usize) -> u32 {
    let end = offset.saturating_add(4).min(bytes.len());
    if offset >= end || end - offset < 4 {
        return 0;
    }
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap_or([0; 4]))
}

fn resolve_region(
    address: u64,
    stride: u64,
    size: u64,
    raygen: bool,
    warnings: &mut Vec<String>,
) -> SbtRegion {
    let empty = SbtRegion {
        buffer: ObjectId::NONE,
        offset: 0,
        stride,
        size,
    };
    if address == 0 || size == 0 {
        return empty;
    }
    if !raygen && stride == 0 {
        warnings.push(
            "an indirect ray tracing structure names a shader binding table region whose stride is zero, so the table cannot be rebuilt"
                .to_owned(),
        );
        return empty;
    }
    let Some((buffer, offset)) = crate::state::buffer_span_at_address(address, size) else {
        warnings.push(format!(
            "an indirect ray tracing structure points its shader binding table at device address 0x{address:x}, which does not cover a buffer range of {size} byte(s) the capture saw, so the table cannot be rebuilt"
        ));
        return empty;
    };
    SbtRegion {
        buffer,
        offset,
        stride,
        size,
    }
}

pub fn resolve_scan(scan: &IndirectScan, blockers: &mut Vec<String>) -> Vec<IndirectDeclaration> {
    let mut declarations = Vec::new();
    for (ordinal, slice) in &scan.dispatches {
        let Some(bytes) = scan.reads.get(ordinal) else {
            blockers.push(format!(
                "vkCmdTraceRaysIndirect2KHR in recording {} command {ordinal} reads its indirect structure from buffer #{}, but the capture could not read that structure back, so the shader binding tables cannot be declared",
                scan.recording, slice.buffer
            ));
            continue;
        };
        let mut invalid = Vec::new();
        let dispatch = parse_structure(bytes, &mut invalid);
        for message in invalid {
            blockers.push(format!(
                "vkCmdTraceRaysIndirect2KHR in recording {} command {ordinal}: {message}",
                scan.recording
            ));
        }
        declarations.push(IndirectDeclaration {
            command: *ordinal,
            dispatch,
        });
    }
    declarations
}

pub fn check_structure_writes(
    scan: &IndirectScan,
    regions: &[(ObjectId, u64, u64)],
    batch: &BTreeSet<u32>,
    submitted: &BTreeSet<u32>,
) -> Vec<String> {
    let mut blockers = Vec::new();
    let mut window = crate::state::reachable_recordings(scan.recording);
    window.extend(batch.iter().copied());
    window.extend(submitted.iter().copied());
    let mut current = batch.clone();
    current.extend(crate::state::reachable_recordings(scan.recording));
    let structures: Vec<(ObjectId, u64, u64)> = scan
        .dispatches
        .iter()
        .map(|(_, slice)| {
            (
                slice.buffer,
                slice.offset,
                slice.offset.saturating_add(INDIRECT2_WIDTH),
            )
        })
        .chain(
            scan.range_arrays
                .iter()
                .map(|(buffer, offset, size)| (*buffer, *offset, offset.saturating_add(*size))),
        )
        .collect();
    if !structures.is_empty() && shader_written(&window, &structures) {
        blockers.push(format!(
            "recording {} traces rays or builds acceleration structures from an indirect structure shaders write inside the captured frame, and replay cannot track relocated values shaders move into the structure",
            scan.recording
        ));
    }
    if !structures.is_empty() && transfer_written(&current, &structures) {
        blockers.push(format!(
            "recording {} traces rays or builds acceleration structures from an indirect structure transfer commands write inside its own submission batch, so the structure the capture read back does not match the execution content",
            scan.recording
        ));
    }
    if !regions.is_empty() && shader_written(&window, regions) {
        blockers.push(format!(
            "recording {} traces rays through a shader binding table shaders write inside the captured frame, and replay cannot track relocated shader group handles shaders move into the table",
            scan.recording
        ));
    }
    blockers
}

pub fn parse_structure(bytes: &[u8], warnings: &mut Vec<String>) -> Indirect2Dispatch {
    const ADDRESS_OFFSETS: [usize; 4] = [0, 16, 40, 64];
    const SIZE_OFFSETS: [usize; 4] = [8, 32, 56, 80];
    const STRIDE_OFFSETS: [usize; 4] = [8, 24, 48, 72];
    let mut regions = Vec::with_capacity(4);
    for field in 0..4 {
        let address = u64_at(bytes, ADDRESS_OFFSETS[field]);
        let size = u64_at(bytes, SIZE_OFFSETS[field]);
        let stride = u64_at(bytes, STRIDE_OFFSETS[field]);
        regions.push(resolve_region(address, stride, size, field == 0, warnings));
    }
    Indirect2Dispatch {
        raygen: regions[0],
        miss: regions[1],
        hit: regions[2],
        callable: regions[3],
        width: u32_at(bytes, 88),
        height: u32_at(bytes, 92),
        depth: u32_at(bytes, 96),
    }
}

pub fn transfer_written(recordings: &BTreeSet<u32>, targets: &[(ObjectId, u64, u64)]) -> bool {
    let table = tables().recordings_read();
    for recording in recordings {
        let Some(entry) = table.get(recording) else {
            continue;
        };
        let buffer = crate::state::lock_recording(entry);
        let hit = buffer.transfer_writes.iter().any(|(target, start, end)| {
            targets
                .iter()
                .any(|(buffer, first, last)| *target == *buffer && start < last && first < end)
        });
        if hit {
            return true;
        }
    }
    false
}

pub fn shader_written(recordings: &BTreeSet<u32>, targets: &[(ObjectId, u64, u64)]) -> bool {
    let table = tables().recordings_read();
    let mut shader_buffers: BTreeSet<ObjectId> = BTreeSet::new();
    let mut writes = false;
    for recording in recordings {
        let Some(entry) = table.get(recording) else {
            continue;
        };
        let buffer = crate::state::lock_recording(entry);
        if !buffer.shader_writes {
            continue;
        }
        writes = true;
        for set in &buffer.descriptor_sets {
            if let Some(bindings) = crate::state::descriptor_bindings(*set) {
                storage_buffers(&bindings, &mut shader_buffers);
            }
        }
        for (backing, offset, layout) in &buffer.descriptor_buffers {
            if let Ok(resolved) =
                crate::state::resolve_descriptor_buffer_set_shared(*backing, *offset, *layout)
            {
                storage_buffers(&resolved.bindings, &mut shader_buffers);
            }
        }
    }
    writes
        && targets
            .iter()
            .any(|(buffer, _, _)| shader_buffers.contains(buffer))
}

fn storage_buffers(bindings: &[DescriptorBindingContent], buffers: &mut BTreeSet<ObjectId>) {
    for binding in bindings {
        let writable = matches!(
            binding.descriptor_type,
            lampas_model::vulkan::DescriptorKind::StorageBuffer
                | lampas_model::vulkan::DescriptorKind::StorageBufferDynamic
                | lampas_model::vulkan::DescriptorKind::StorageTexelBuffer
        );
        if !writable {
            continue;
        }
        match &binding.content {
            DescriptorContent::Buffer { buffer, .. }
            | DescriptorContent::TexelBufferRange { buffer, .. } => {
                if !buffer.is_none() {
                    buffers.insert(*buffer);
                }
            }
            DescriptorContent::TexelBuffer { view } => {
                if let Some(buffer) = crate::state::buffer_of_view(*view)
                    && !buffer.is_none()
                {
                    buffers.insert(buffer);
                }
            }
            _ => {}
        }
    }
}
