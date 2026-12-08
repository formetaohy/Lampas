use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_model::vulkan::{DescriptorBindingContent, DescriptorContent, DescriptorKind};

use crate::state::{self, RecordingUpdate, tables};

pub struct SubmitScan {
    pub batch: BTreeSet<u32>,
    pub resources: BTreeSet<ObjectId>,
    pub descriptor_sets: Vec<(ObjectId, u32, Vec<DescriptorBindingContent>)>,
    pub descriptor_buffers: Vec<DescriptorBufferScan>,
    pub write_generation: u64,
    pub host: Vec<HostCopy>,
    pub queries: BTreeMap<ObjectId, BTreeSet<u32>>,
    pub indirect: Vec<crate::indirect::IndirectScan>,
    pub journal_writes: Vec<(ObjectId, u64, u64)>,
}

pub struct DescriptorBufferScan {
    pub buffer: ObjectId,
    pub offset: u64,
    pub layout: ObjectId,
    pub resolved: Result<crate::state::DescriptorBufferSetResolve, String>,
}

pub struct HostCopy {
    pub resource: ObjectId,
    pub bytes: Option<Vec<u8>>,
    pub journal: crate::journal::Snapshot,
}

pub fn scans_of(scan: &mut SubmitScan) -> Vec<crate::indirect::IndirectScan> {
    std::mem::take(&mut scan.indirect)
}

pub fn scan_submit(submits: &[crate::frame::SubmitCapture]) -> SubmitScan {
    let mut batch = BTreeSet::new();
    for submit in submits {
        for recording in &submit.recordings {
            batch.extend(crate::state::reachable_recordings(recording.recording));
        }
    }
    scan_batch(submits, batch)
}

fn scan_batch(_submits: &[crate::frame::SubmitCapture], batch: BTreeSet<u32>) -> SubmitScan {
    let resources = frame_resource_set(&batch);
    let mut descriptor_sets = Vec::new();
    for set in crate::state::referenced_sets(&batch) {
        if set.is_none() {
            continue;
        }
        let snapshot = {
            let sets = tables()
                .descriptor_sets
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            sets.get(&set)
                .map(|state| (state.generation, state.bindings.clone()))
        };
        if let Some((generation, bindings)) = snapshot {
            descriptor_sets.push((set, generation, bindings));
        }
    }
    let write_generation = crate::state::descriptor_write_generation();
    let mut descriptor_buffers = Vec::new();
    for (buffer, offset, layout) in crate::state::referenced_descriptor_buffers(&batch) {
        let resolved = crate::state::resolve_descriptor_buffer_set_shared(buffer, offset, layout);
        descriptor_buffers.push(DescriptorBufferScan {
            buffer,
            offset,
            layout,
            resolved,
        });
    }
    let mut queries: BTreeMap<ObjectId, BTreeSet<u32>> = BTreeMap::new();
    collect_recording_queries(&batch, &mut queries);
    let indirect = crate::indirect::scan_all(&batch);
    let host = copy_host_resources(&resources);
    let journal_writes = collect_journal_writes(&batch, &descriptor_sets, &descriptor_buffers);
    SubmitScan {
        batch,
        resources,
        descriptor_sets,
        descriptor_buffers,
        write_generation,
        host,
        queries,
        indirect,
        journal_writes,
    }
}

fn storage_intervals(bindings: &[DescriptorBindingContent], into: &mut Vec<(ObjectId, u64, u64)>) {
    for binding in bindings {
        let writable = matches!(
            binding.descriptor_type,
            DescriptorKind::StorageBuffer
                | DescriptorKind::StorageBufferDynamic
                | DescriptorKind::StorageTexelBuffer
        );
        if !writable {
            continue;
        }
        match &binding.content {
            DescriptorContent::Buffer {
                buffer,
                offset,
                size,
            } => {
                if buffer.is_none() {
                    continue;
                }
                let dynamic = matches!(
                    binding.descriptor_type,
                    DescriptorKind::StorageBufferDynamic
                );
                if dynamic {
                    into.push((*buffer, 0, u64::MAX));
                } else {
                    into.push((*buffer, *offset, offset.saturating_add(*size)));
                }
            }
            DescriptorContent::TexelBufferRange {
                buffer,
                offset,
                size,
                ..
            } => {
                if !buffer.is_none() {
                    into.push((*buffer, *offset, offset.saturating_add(*size)));
                }
            }
            DescriptorContent::TexelBuffer { view } => {
                if let Some(lampas_model::vulkan::Object::BufferView(object)) =
                    state::object_clone_of(*view)
                    && !object.buffer.is_none()
                {
                    into.push((
                        object.buffer,
                        object.offset,
                        object.offset.saturating_add(object.size),
                    ));
                }
            }
            _ => {}
        }
    }
}

fn collect_journal_writes(
    batch: &BTreeSet<u32>,
    descriptor_sets: &[(ObjectId, u32, Vec<DescriptorBindingContent>)],
    descriptor_buffers: &[DescriptorBufferScan],
) -> Vec<(ObjectId, u64, u64)> {
    let mut writes = Vec::new();
    let mut shaded = false;
    {
        let table = tables().recordings_read();
        for recording in batch {
            let Some(entry) = table.get(recording) else {
                continue;
            };
            let buffer = crate::state::lock_recording(entry);
            writes.extend(buffer.transfer_writes.iter().copied());
            shaded = shaded || buffer.shader_writes;
        }
    }
    if !shaded {
        return writes;
    }
    for (_, _, bindings) in descriptor_sets {
        storage_intervals(bindings, &mut writes);
    }
    for scan in descriptor_buffers {
        if let Ok(resolved) = &scan.resolved {
            storage_intervals(&resolved.bindings, &mut writes);
        }
    }
    writes
}

pub fn copy_host_resources(resources: &BTreeSet<ObjectId>) -> Vec<HostCopy> {
    let mut copies = Vec::new();
    let journal = crate::journal::snapshot();
    let table = tables().memory_maps_read();
    for resource in resources {
        copies.push(HostCopy {
            resource: *resource,
            bytes: crate::hostwrite::read_resource_while_mapped(&table, *resource),
            journal: std::sync::Arc::clone(&journal),
        });
    }
    copies
}

pub fn frame_resource_set(recordings: &BTreeSet<u32>) -> BTreeSet<ObjectId> {
    let mut used = Vec::new();
    let mut visited = BTreeSet::new();
    for recording in recordings {
        collect_recording_resources(*recording, &mut used, &mut visited);
    }
    for set in state::referenced_sets(recordings) {
        if set.is_none() {
            continue;
        }
        if let Some(bindings) = crate::state::descriptor_bindings(set) {
            crate::frame::collect_binding_resources(&bindings, &mut used);
        }
    }
    for (buffer, offset, layout) in crate::state::referenced_descriptor_buffers(recordings) {
        if let Ok(resolved) =
            crate::state::resolve_descriptor_buffer_set_shared(buffer, offset, layout)
        {
            crate::frame::collect_binding_resources(&resolved.bindings, &mut used);
        }
    }
    used.sort_unstable();
    used.dedup();
    used.into_iter().collect()
}

fn collect_recording_resources(
    recording: u32,
    used: &mut Vec<ObjectId>,
    visited: &mut BTreeSet<u32>,
) {
    if !visited.insert(recording) {
        return;
    }
    let entry = tables().recordings_read().get(&recording).cloned();
    let Some(entry) = entry else {
        return;
    };
    let (resources, children): (Vec<ObjectId>, Vec<u32>) = {
        let buffer = crate::state::lock_recording(&entry);
        (
            buffer.resources.clone(),
            buffer
                .updates
                .iter()
                .filter_map(|update| match update {
                    RecordingUpdate::Execute { recording: child } => Some(*child),
                    _ => None,
                })
                .collect(),
        )
    };
    used.extend(resources);
    for child in children {
        collect_recording_resources(child, used, visited);
    }
}

pub fn collect_recording_queries(
    recordings: &BTreeSet<u32>,
    into: &mut BTreeMap<ObjectId, BTreeSet<u32>>,
) {
    let table = tables().recordings_read();
    for recording in recordings {
        let Some(entry) = table.get(recording) else {
            continue;
        };
        let writes = crate::state::lock_recording(entry).queries.clone();
        for (pool, indices) in writes {
            into.entry(pool).or_default().extend(indices);
        }
    }
}

pub fn collect_recording_updates(
    recording: u32,
    visited: &mut BTreeSet<u32>,
    updates: &mut Vec<(ObjectId, lampas_model::vulkan::SubresourceRange, u32)>,
    transfers: &mut Vec<(ObjectId, Option<u32>, Option<u32>)>,
) {
    if !visited.insert(recording) {
        return;
    }
    let entry = tables().recordings_read().get(&recording).cloned();
    let Some(entry) = entry else {
        return;
    };
    let updates_of_recording = crate::state::lock_recording(&entry).updates.clone();
    for update in &updates_of_recording {
        match update {
            RecordingUpdate::Layout {
                image,
                range,
                layout,
            } => {
                updates.push((*image, *range, *layout));
            }
            RecordingUpdate::Transfer {
                resource,
                source,
                destination,
            } => {
                transfers.push((*resource, *source, *destination));
            }
            RecordingUpdate::Execute { recording: child } => {
                collect_recording_updates(*child, visited, updates, transfers);
            }
        }
    }
}

pub struct ResolvedIndirect {
    pub recording: u32,
    pub declarations: Vec<crate::indirect::IndirectDeclaration>,
    pub dispatches: Vec<(u32, lampas_model::vulkan::BufferSlice)>,
    pub range_arrays: Vec<(ObjectId, u64, u64)>,
    pub blockers: Vec<String>,
}

pub fn resolve_indirect(scans: Vec<crate::indirect::IndirectScan>) -> Vec<ResolvedIndirect> {
    let mut resolved_scans = Vec::new();
    for scan in scans {
        let mut blockers = Vec::new();
        let declarations = crate::indirect::resolve_scan(&scan, &mut blockers);
        resolved_scans.push(ResolvedIndirect {
            recording: scan.recording,
            declarations,
            dispatches: scan.dispatches,
            range_arrays: scan.range_arrays,
            blockers,
        });
    }
    resolved_scans
}
