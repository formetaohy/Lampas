use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, OnceLock, RwLock};

use lampas_core::ObjectId;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Coverage {
    Clean,
    Ranges,
    Whole,
}

#[derive(Clone, Default)]
pub struct DirtyRanges {
    ranges: Vec<(u64, u64)>,
    whole: bool,
}

impl DirtyRanges {
    pub fn note(&mut self, start: u64, end: u64) {
        if end == u64::MAX {
            self.whole = true;
            self.ranges.clear();
            return;
        }
        if self.whole || end <= start {
            return;
        }
        self.ranges.push((start, end));
    }

    pub fn coverage(&self) -> Coverage {
        if self.whole {
            return Coverage::Whole;
        }
        if self.ranges.is_empty() {
            Coverage::Clean
        } else {
            Coverage::Ranges
        }
    }

    pub fn merged(&self) -> Vec<(u64, u64)> {
        let mut ranges = self.ranges.clone();
        crate::sparse::merge_ranges(&mut ranges);
        ranges
    }

    pub fn subtract(&mut self, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let mut kept = Vec::with_capacity(self.ranges.len());
        for &(lo, hi) in &self.ranges {
            if hi <= start || lo >= end {
                kept.push((lo, hi));
                continue;
            }
            if lo < start {
                kept.push((lo, start));
            }
            if hi > end {
                kept.push((end, hi));
            }
        }
        self.ranges = kept;
    }

    pub fn clip(&self, offset: u64, size: u64) -> Vec<(u64, u64)> {
        let end = offset.saturating_add(size);
        match self.coverage() {
            Coverage::Clean => Vec::new(),
            Coverage::Whole => vec![(offset, size)],
            Coverage::Ranges => self
                .merged()
                .iter()
                .filter_map(|&(lo, hi)| {
                    let first = lo.max(offset);
                    let last = hi.min(end);
                    (last > first).then_some((first, last - first))
                })
                .collect(),
        }
    }
}

#[derive(Default)]
pub struct DirtyTracker {
    resources: BTreeMap<ObjectId, DirtyRanges>,
    unproven: BTreeSet<ObjectId>,
}

impl DirtyTracker {
    pub fn note(&mut self, resource: ObjectId, start: u64, end: u64) {
        if resource.is_none() {
            return;
        }
        self.resources.entry(resource).or_default().note(start, end);
    }

    pub fn note_whole(&mut self, resource: ObjectId) {
        self.note(resource, 0, u64::MAX);
    }

    pub fn break_proof(&mut self, resource: ObjectId) {
        if !resource.is_none() {
            self.unproven.insert(resource);
        }
    }

    pub fn consume(&mut self, resource: ObjectId) {
        self.resources.remove(&resource);
    }

    pub fn consume_ranges(&mut self, resource: ObjectId, ranges: &[(u64, u64)]) {
        let Some(entry) = self.resources.get_mut(&resource) else {
            return;
        };
        if entry.whole {
            return;
        }
        for &(start, end) in ranges {
            entry.subtract(start, end);
        }
        if entry.ranges.is_empty() {
            self.resources.remove(&resource);
        }
    }

    pub fn forget(&mut self, resource: ObjectId) {
        self.resources.remove(&resource);
        self.unproven.remove(&resource);
    }

    pub fn dirty(&self, resource: ObjectId) -> Option<&DirtyRanges> {
        self.resources.get(&resource)
    }

    pub fn is_unproven(&self, resource: ObjectId) -> bool {
        self.unproven.contains(&resource)
    }
}

fn tracker() -> &'static RwLock<DirtyTracker> {
    static TRACKER: OnceLock<RwLock<DirtyTracker>> = OnceLock::new();
    TRACKER.get_or_init(|| RwLock::new(DirtyTracker::default()))
}

fn tracker_write() -> std::sync::RwLockWriteGuard<'static, DirtyTracker> {
    tracker()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn tracker_read() -> std::sync::RwLockReadGuard<'static, DirtyTracker> {
    tracker()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub fn note_write(resource: ObjectId, start: u64, end: u64) {
    tracker_write().note(resource, start, end);
}

pub fn note_memory_write(memory: ObjectId, start: u64, end: u64) {
    note_write(memory, start, end);
}

pub fn break_proof(resource: ObjectId) {
    tracker_write().break_proof(resource);
}

pub fn consume_resource(resource: ObjectId) {
    tracker_write().consume(resource);
}

pub fn consume_memory_ranges(resource: ObjectId, ranges: &[(u64, u64)]) {
    tracker_write().consume_ranges(resource, ranges);
}

pub fn forget_resource(resource: ObjectId) {
    tracker_write().forget(resource);
    baselines()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .remove(&resource);
}

pub fn reset() {
    *tracker_write() = DirtyTracker::default();
    baselines()
        .write()
        .unwrap_or_else(|p| p.into_inner())
        .clear();
}

pub fn merge_scan_writes(scans: &BTreeMap<u32, Arc<crate::state::RecordingScan>>) {
    let mut tracker = tracker_write();
    let mut shader_writes = false;
    let mut sets = BTreeSet::new();
    let mut triplets = BTreeSet::new();
    for scan in scans.values() {
        for &(resource, start, end) in scan.transfer_writes.iter() {
            tracker.note(resource, start, end);
        }
        if scan.shader_writes {
            shader_writes = true;
            sets.extend(scan.descriptor_sets.iter().copied());
            triplets.extend(scan.descriptor_buffers.iter().copied());
        }
    }
    if !shader_writes {
        return;
    }
    let mut targets = BTreeSet::new();
    for set in sets {
        if set.is_none() {
            continue;
        }
        if let Some(bindings) = crate::state::descriptor_bindings(set) {
            collect_storage_targets(&bindings, &mut targets);
        }
    }
    for (buffer, offset, layout) in triplets {
        if let Ok(resolved) = crate::state::resolve_descriptor_buffer_cached(buffer, offset, layout)
        {
            collect_storage_targets(&resolved.bindings, &mut targets);
        }
    }
    for resource in targets {
        tracker.note_whole(resource);
    }
}

pub fn translate_scan_writes(scans: &BTreeMap<u32, Arc<crate::state::RecordingScan>>) {
    let mut tracker = tracker_write();
    for scan in scans.values() {
        for &(resource, start, end) in scan.transfer_writes.iter() {
            let Some((memory, offset, size)) = crate::state::binding_of(resource) else {
                continue;
            };
            if end == u64::MAX {
                tracker.note(memory, offset, u64::MAX);
                continue;
            }
            let last = end.min(size);
            let first = start.min(last);
            if last > first {
                tracker.note(
                    memory,
                    offset.saturating_add(first),
                    offset.saturating_add(last),
                );
            }
        }
    }
}

fn collect_storage_targets(
    bindings: &[lampas_model::vulkan::DescriptorBindingContent],
    targets: &mut BTreeSet<ObjectId>,
) {
    use lampas_model::vulkan::{DescriptorContent, DescriptorKind};
    for binding in bindings {
        let writable = matches!(
            binding.descriptor_type,
            DescriptorKind::StorageImage
                | DescriptorKind::StorageTexelBuffer
                | DescriptorKind::StorageBuffer
                | DescriptorKind::StorageBufferDynamic
        );
        if !writable {
            continue;
        }
        match &binding.content {
            DescriptorContent::Buffer { buffer, .. } => {
                targets.insert(*buffer);
            }
            DescriptorContent::Image { view, .. } => {
                if let Some(image) = crate::emit::image_of_view_shared(*view) {
                    targets.insert(image);
                }
            }
            DescriptorContent::TexelBuffer { view } => {
                if let Some(buffer) = crate::emit::buffer_of_view_shared(*view) {
                    targets.insert(buffer);
                }
            }
            DescriptorContent::TexelBufferRange { buffer, .. } => {
                targets.insert(*buffer);
            }
            _ => {}
        }
    }
}

pub enum Clip {
    Skip,
    Full,
    Partial(Vec<(u64, u64)>),
}

pub fn clip_ranges(resource: ObjectId, offset: u64, size: u64) -> Clip {
    let tracker = tracker_read();
    if tracker.is_unproven(resource) {
        return Clip::Full;
    }
    if !has_baseline(resource) {
        return Clip::Full;
    }
    let Some(dirty) = tracker.dirty(resource) else {
        return Clip::Skip;
    };
    match dirty.coverage() {
        Coverage::Clean => Clip::Skip,
        Coverage::Whole => Clip::Full,
        Coverage::Ranges => {
            let clipped = dirty.clip(offset, size);
            if clipped.is_empty() {
                return Clip::Skip;
            }
            let end_bound = offset.saturating_add(size);
            let aligned: Vec<(u64, u64)> = clipped
                .iter()
                .map(|&(start, length)| {
                    let end = start.saturating_add(length);
                    let aligned_start = start & !3u64;
                    let aligned_end = end.saturating_add(3) & !3u64;
                    let first = aligned_start.max(offset);
                    let last = aligned_end.min(end_bound);
                    (first, last.saturating_sub(first))
                })
                .collect();
            if aligned.len() == 1 && aligned[0] == (offset, size) {
                Clip::Full
            } else {
                let mut merged = aligned;
                crate::sparse::merge_ranges(&mut merged);
                if merged.len() == 1 && merged[0] == (offset, size) {
                    Clip::Full
                } else {
                    Clip::Partial(merged)
                }
            }
        }
    }
}

pub fn copy_needed(resource: ObjectId) -> bool {
    !matches!(clip_ranges(resource, 0, u64::MAX), Clip::Skip)
}

#[derive(Clone, Default)]
pub struct ResourceBaseline {
    pub buffer: Option<Arc<Vec<u8>>>,
    pub memory_ranges: BTreeMap<(u64, u64), Arc<Vec<u8>>>,
    pub image_layers: BTreeMap<(u32, u32, u32, u32), Arc<Vec<u8>>>,
}

fn baselines() -> &'static RwLock<BTreeMap<ObjectId, ResourceBaseline>> {
    static BASELINES: OnceLock<RwLock<BTreeMap<ObjectId, ResourceBaseline>>> = OnceLock::new();
    BASELINES.get_or_init(|| RwLock::new(BTreeMap::new()))
}

pub fn has_baseline(resource: ObjectId) -> bool {
    baselines()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .contains_key(&resource)
}

pub fn baseline_of(resource: ObjectId) -> Option<ResourceBaseline> {
    baselines()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&resource)
        .cloned()
}

pub fn baseline_covers_memory_range(resource: ObjectId, offset: u64, size: u64) -> bool {
    baselines()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&resource)
        .is_some_and(|baseline| baseline.memory_ranges.contains_key(&(offset, size)))
}

pub fn baseline_covers_image_layer(resource: ObjectId, key: (u32, u32, u32, u32)) -> bool {
    baselines()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&resource)
        .is_some_and(|baseline| baseline.image_layers.contains_key(&key))
}

pub fn update_baseline(resource: ObjectId, update: impl FnOnce(&mut ResourceBaseline)) {
    let mut table = baselines()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    update(table.entry(resource).or_default());
}
