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
pub struct IntervalMap {
    ranges: BTreeMap<u64, u64>,
    whole: bool,
}

impl IntervalMap {
    pub fn is_empty(&self) -> bool {
        !self.whole && self.ranges.is_empty()
    }

    pub fn is_whole(&self) -> bool {
        self.whole
    }

    pub fn coverage(&self) -> Coverage {
        if self.whole {
            Coverage::Whole
        } else if self.ranges.is_empty() {
            Coverage::Clean
        } else {
            Coverage::Ranges
        }
    }

    pub fn insert(&mut self, start: u64, end: u64) {
        if end == u64::MAX {
            self.whole = true;
            self.ranges.clear();
            return;
        }
        if self.whole || end <= start {
            return;
        }
        let mut start = start;
        let mut end = end;
        if let Some((&pred_start, &pred_end)) = self.ranges.range(..=start).next_back()
            && pred_end >= start
        {
            start = pred_start;
            end = end.max(pred_end);
            self.ranges.remove(&pred_start);
        }
        let overlapping: Vec<u64> = self
            .ranges
            .range(start..=end)
            .map(|(&key, _)| key)
            .collect();
        for key in overlapping {
            if let Some(&existing_end) = self.ranges.get(&key) {
                end = end.max(existing_end);
                self.ranges.remove(&key);
            }
        }
        self.ranges.insert(start, end);
    }

    pub fn subtract(&mut self, start: u64, end: u64) {
        if end <= start || self.whole {
            return;
        }
        let mut pieces: Vec<(u64, u64)> = Vec::new();
        if let Some((&pred_start, &pred_end)) = self.ranges.range(..=start).next_back()
            && pred_end > start
        {
            self.ranges.remove(&pred_start);
            if pred_start < start {
                pieces.push((pred_start, start));
            }
            if pred_end > end {
                pieces.push((end, pred_end));
            }
        }
        let overlapping: Vec<(u64, u64)> = self
            .ranges
            .range(start..end)
            .map(|(&key, &value)| (key, value))
            .collect();
        for (key, value) in overlapping {
            self.ranges.remove(&key);
            if value > end {
                pieces.push((end, value));
            }
        }
        for (piece_start, piece_end) in pieces {
            self.ranges.insert(piece_start, piece_end);
        }
    }

    pub fn intersects(&self, start: u64, end: u64) -> bool {
        if end <= start {
            return false;
        }
        if self.whole {
            return true;
        }
        if let Some((_, &pred_end)) = self.ranges.range(..=start).next_back()
            && pred_end > start
        {
            return true;
        }
        self.ranges
            .range(start..end)
            .next()
            .is_some_and(|(&key, _)| key < end)
    }

    pub fn clipped(&self, offset: u64, size: u64) -> Vec<(u64, u64)> {
        let end = offset.saturating_add(size);
        match self.coverage() {
            Coverage::Clean => Vec::new(),
            Coverage::Whole => vec![(offset, size)],
            Coverage::Ranges => {
                let mut out = Vec::new();
                if let Some((&pred_start, &pred_end)) = self.ranges.range(..=offset).next_back()
                    && pred_end > offset
                {
                    let first = pred_start.max(offset);
                    let last = pred_end.min(end);
                    if last > first {
                        out.push((first, last - first));
                    }
                }
                for (&lo, &hi) in self.ranges.range(offset..end) {
                    let first = lo.max(offset);
                    let last = hi.min(end);
                    if last > first {
                        out.push((first, last - first));
                    }
                }
                out
            }
        }
    }

    pub fn ranges(&self) -> Vec<(u64, u64)> {
        self.ranges
            .iter()
            .map(|(&start, &end)| (start, end))
            .collect()
    }
}

#[derive(Clone, Default)]
pub struct DirtyRanges {
    pub map: IntervalMap,
}

impl DirtyRanges {
    pub fn note(&mut self, start: u64, end: u64) {
        self.map.insert(start, end);
    }

    pub fn coverage(&self) -> Coverage {
        self.map.coverage()
    }

    pub fn subtract(&mut self, start: u64, end: u64) {
        self.map.subtract(start, end);
    }

    pub fn clip(&self, offset: u64, size: u64) -> Vec<(u64, u64)> {
        self.map.clipped(offset, size)
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

#[derive(Default)]
pub struct ImageDirty {
    cells: BTreeSet<(u32, u32, u32)>,
    whole: bool,
}

impl ImageDirty {
    pub fn note(&mut self, aspect: u32, mip_level: u32, array_layer: u32) {
        self.cells.insert((aspect, mip_level, array_layer));
    }

    pub fn dirty(&self, aspect: u32, mip_level: u32, array_layer: u32) -> bool {
        self.whole || self.cells.contains(&(aspect, mip_level, array_layer))
    }

    pub fn consume(&mut self, copied: &BTreeSet<(u32, u32, u32)>, covered: bool) {
        if self.whole {
            if covered {
                self.whole = false;
                self.cells.clear();
            }
            return;
        }
        for cell in copied {
            self.cells.remove(cell);
        }
    }

    pub fn is_clean(&self) -> bool {
        !self.whole && self.cells.is_empty()
    }
}

#[derive(Default)]
pub struct DirtyTracker {
    resources: BTreeMap<ObjectId, DirtyRanges>,
    images: BTreeMap<ObjectId, ImageDirty>,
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

    pub fn note_image_cell(
        &mut self,
        resource: ObjectId,
        aspect: u32,
        mip_level: u32,
        array_layer: u32,
    ) {
        if resource.is_none() {
            return;
        }
        self.images
            .entry(resource)
            .or_default()
            .note(aspect, mip_level, array_layer);
    }

    pub fn note_image_whole(&mut self, resource: ObjectId) {
        if resource.is_none() {
            return;
        }
        self.images.entry(resource).or_default().whole = true;
    }

    pub fn image_cell_dirty(
        &self,
        resource: ObjectId,
        aspect: u32,
        mip_level: u32,
        array_layer: u32,
    ) -> bool {
        self.images
            .get(&resource)
            .is_some_and(|entry| entry.dirty(aspect, mip_level, array_layer))
    }

    pub fn consume_image(
        &mut self,
        resource: ObjectId,
        copied: &BTreeSet<(u32, u32, u32)>,
        covered: bool,
    ) {
        let remove = {
            let Some(entry) = self.images.get_mut(&resource) else {
                return;
            };
            entry.consume(copied, covered);
            entry.is_clean()
        };
        if remove {
            self.images.remove(&resource);
        }
    }

    pub fn break_proof(&mut self, resource: ObjectId) {
        if !resource.is_none() {
            self.unproven.insert(resource);
        }
    }

    pub fn consume_ranges(&mut self, resource: ObjectId, ranges: &[(u64, u64)]) {
        let Some(entry) = self.resources.get_mut(&resource) else {
            return;
        };
        if entry.map.is_whole() {
            return;
        }
        for &(start, end) in ranges {
            entry.subtract(start, end);
        }
        if entry.is_empty() {
            self.resources.remove(&resource);
        }
    }

    pub fn claim_ranges(&mut self, resource: ObjectId, ranges: &[(u64, u64)]) -> DirtyClaim {
        self.consume_ranges(resource, ranges);
        DirtyClaim {
            payload: ClaimPayload::Ranges {
                resource,
                ranges: ranges.to_vec(),
            },
            committed: false,
        }
    }

    pub fn claim_image(
        &mut self,
        resource: ObjectId,
        copied: &BTreeSet<(u32, u32, u32)>,
        covered: bool,
    ) -> DirtyClaim {
        let restore_whole = self
            .images
            .get(&resource)
            .is_some_and(|entry| entry.whole && covered);
        self.consume_image(resource, copied, covered);
        DirtyClaim {
            payload: ClaimPayload::Image {
                resource,
                cells: copied.iter().copied().collect(),
                restore_whole,
            },
            committed: false,
        }
    }

    pub fn forget(&mut self, resource: ObjectId) {
        self.resources.remove(&resource);
        self.images.remove(&resource);
        self.unproven.remove(&resource);
    }

    pub fn dirty(&self, resource: ObjectId) -> Option<&DirtyRanges> {
        self.resources.get(&resource)
    }

    pub fn is_unproven(&self, resource: ObjectId) -> bool {
        self.unproven.contains(&resource)
    }
}

enum ClaimPayload {
    Ranges {
        resource: ObjectId,
        ranges: Vec<(u64, u64)>,
    },
    Image {
        resource: ObjectId,
        cells: Vec<(u32, u32, u32)>,
        restore_whole: bool,
    },
}

pub struct DirtyClaim {
    payload: ClaimPayload,
    committed: bool,
}

impl DirtyClaim {
    pub fn commit(mut self) {
        self.committed = true;
    }
}

fn rollback_payload(tracker: &mut DirtyTracker, payload: &ClaimPayload) {
    match payload {
        ClaimPayload::Ranges { resource, ranges } => {
            for &(start, end) in ranges {
                tracker.note(*resource, start, end);
            }
        }
        ClaimPayload::Image {
            resource,
            cells,
            restore_whole,
        } => {
            if *restore_whole {
                tracker.note_image_whole(*resource);
            }
            for &(aspect, mip_level, array_layer) in cells {
                tracker.note_image_cell(*resource, aspect, mip_level, array_layer);
            }
        }
    }
}

impl Drop for DirtyClaim {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        rollback_payload(&mut tracker_write(), &self.payload);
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

pub fn image_cell_dirty(resource: ObjectId, aspect: u32, mip_level: u32, array_layer: u32) -> bool {
    tracker_read().image_cell_dirty(resource, aspect, mip_level, array_layer)
}

pub fn claim_image_copy(
    resource: ObjectId,
    copied: &BTreeSet<(u32, u32, u32)>,
    covered: bool,
) -> DirtyClaim {
    tracker_write().claim_image(resource, copied, covered)
}

pub fn break_proof(resource: ObjectId) {
    tracker_write().break_proof(resource);
}

pub fn claim_memory_ranges(resource: ObjectId, ranges: &[(u64, u64)]) -> DirtyClaim {
    tracker_write().claim_ranges(resource, ranges)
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
    crate::sparse::reset_attribution();
}

fn collect_shader_targets(
    scans: &BTreeMap<u32, Arc<crate::state::RecordingScan>>,
) -> BTreeSet<ObjectId> {
    let mut sets = BTreeSet::new();
    let mut triplets = BTreeSet::new();
    let mut targets = BTreeSet::new();
    let mut any = false;
    for scan in scans.values() {
        any |= scan.shader_writes;
        sets.extend(scan.descriptor_sets.iter().copied());
        triplets.extend(scan.descriptor_buffers.iter().copied());
        targets.extend(scan.storage_targets.iter().copied());
    }
    if !any {
        return BTreeSet::new();
    }
    for set in sets {
        if set.is_none() {
            continue;
        }
        if let Some(bindings) = crate::state::descriptor_bindings(set) {
            crate::emit::collect_storage_targets(&bindings, &mut targets);
        }
    }
    for (buffer, offset, layout) in triplets {
        if let Ok(resolved) = crate::state::resolve_descriptor_buffer_cached(buffer, offset, layout)
        {
            crate::emit::collect_storage_targets(&resolved.bindings, &mut targets);
        }
    }
    targets
}

pub fn note_scan_writes(scans: &BTreeMap<u32, Arc<crate::state::RecordingScan>>) {
    let mut sink = MemoryWriteSink::journal_only();
    let mut shader_writes = false;
    for scan in scans.values() {
        shader_writes |= scan.shader_writes;
        for note in scan.transfer_writes.iter() {
            match note {
                crate::state::WriteNote::Bytes {
                    resource,
                    start,
                    end,
                } => translate_write(&mut sink, *resource, *start, *end),
                crate::state::WriteNote::ImageCells { resource, range } => {
                    translate_image_write(&mut sink, *resource, range);
                }
            }
        }
    }
    if shader_writes {
        crate::writerproof::note_shader_writes();
    }
    for resource in collect_shader_targets(scans) {
        translate_write(&mut sink, resource, 0, u64::MAX);
    }
}

pub fn merge_scan_writes(scans: &BTreeMap<u32, Arc<crate::state::RecordingScan>>) {
    let mut tracker = tracker_write();
    let mut shader_writes = false;
    for scan in scans.values() {
        for note in scan.transfer_writes.iter() {
            match note {
                crate::state::WriteNote::Bytes {
                    resource,
                    start,
                    end,
                } => tracker.note(*resource, *start, *end),
                crate::state::WriteNote::ImageCells { resource, range } => {
                    note_image_cells(&mut tracker, *resource, range);
                }
            }
        }
        shader_writes |= scan.shader_writes;
    }
    if !shader_writes {
        return;
    }
    for resource in collect_shader_targets(scans) {
        note_whole_resource(&mut tracker, resource);
    }
}

fn note_whole_resource(tracker: &mut DirtyTracker, resource: ObjectId) {
    let entry = crate::state::tables()
        .resources_read()
        .get(&resource)
        .cloned();
    match entry {
        Some(crate::state::ResourceEntry::Image { sparse, .. }) => {
            if !sparse {
                tracker.note_image_whole(resource);
            }
        }
        Some(crate::state::ResourceEntry::Buffer { sparse, .. }) => {
            if !sparse {
                tracker.note_whole(resource);
            }
        }
        _ => {
            tracker.note_whole(resource);
        }
    }
    let mut sink = MemoryWriteSink::dirty_only(tracker);
    translate_write(&mut sink, resource, 0, u64::MAX);
}

fn image_geometry(resource: ObjectId) -> Option<(u32, u32, [u32; 3], bool)> {
    match crate::state::tables().resources_read().get(&resource) {
        Some(crate::state::ResourceEntry::Image {
            mip_levels,
            array_layers,
            extent,
            sparse,
            ..
        }) => Some((*mip_levels, *array_layers, *extent, *sparse)),
        _ => None,
    }
}

fn aspect_ordinals_of(mask: u32) -> Vec<u32> {
    let mut ordinals = Vec::new();
    for (bit, ordinal) in [
        (lampas_model::vulkan::layout::ASPECT_COLOR, 0u32),
        (lampas_model::vulkan::layout::ASPECT_DEPTH, 1),
        (lampas_model::vulkan::layout::ASPECT_STENCIL, 2),
        (lampas_model::vulkan::layout::ASPECT_PLANE_0, 3),
        (lampas_model::vulkan::layout::ASPECT_PLANE_1, 4),
        (lampas_model::vulkan::layout::ASPECT_PLANE_2, 5),
    ] {
        if mask & bit != 0 {
            ordinals.push(ordinal);
        }
    }
    ordinals
}

fn aspect_bit_of_ordinal(ordinal: u32) -> u32 {
    match ordinal {
        0 => lampas_model::vulkan::layout::ASPECT_COLOR,
        1 => lampas_model::vulkan::layout::ASPECT_DEPTH,
        2 => lampas_model::vulkan::layout::ASPECT_STENCIL,
        3 => lampas_model::vulkan::layout::ASPECT_PLANE_0,
        4 => lampas_model::vulkan::layout::ASPECT_PLANE_1,
        _ => lampas_model::vulkan::layout::ASPECT_PLANE_2,
    }
}

fn cells_of_range(
    resource: ObjectId,
    range: &lampas_model::vulkan::SubresourceRange,
) -> Vec<(u32, u32, u32)> {
    let Some((mip_levels, array_layers, _, _)) = image_geometry(resource) else {
        return Vec::new();
    };
    let mip_end = if range.level_count == lampas_model::vulkan::layout::REMAINING_MIP_LEVELS {
        mip_levels
    } else {
        range
            .base_mip_level
            .saturating_add(range.level_count)
            .min(mip_levels)
    };
    let layer_end = if range.layer_count == lampas_model::vulkan::layout::REMAINING_ARRAY_LAYERS {
        array_layers
    } else {
        range
            .base_array_layer
            .saturating_add(range.layer_count)
            .min(array_layers)
    };
    let mut cells = Vec::new();
    for aspect in aspect_ordinals_of(range.aspect) {
        for mip_level in range.base_mip_level..mip_end {
            for array_layer in range.base_array_layer..layer_end {
                cells.push((aspect, mip_level, array_layer));
            }
        }
    }
    cells
}

fn note_image_cells(
    tracker: &mut DirtyTracker,
    resource: ObjectId,
    range: &lampas_model::vulkan::SubresourceRange,
) {
    let Some((_, _, _, sparse)) = image_geometry(resource) else {
        tracker.note_image_whole(resource);
        return;
    };
    if sparse {
        return;
    }
    for &(aspect, mip_level, array_layer) in &cells_of_range(resource, range) {
        tracker.note_image_cell(resource, aspect, mip_level, array_layer);
    }
}

pub struct MemoryWriteSink<'a> {
    pub tracker: Option<&'a mut DirtyTracker>,
    pub journal: bool,
}

impl<'a> MemoryWriteSink<'a> {
    pub fn both(tracker: &'a mut DirtyTracker) -> Self {
        Self {
            tracker: Some(tracker),
            journal: true,
        }
    }

    pub fn dirty_only(tracker: &'a mut DirtyTracker) -> Self {
        Self {
            tracker: Some(tracker),
            journal: false,
        }
    }

    pub fn journal_only() -> Self {
        Self {
            tracker: None,
            journal: true,
        }
    }

    fn note(&mut self, memory: ObjectId, start: u64, end: u64) {
        if end <= start || memory.is_none() {
            return;
        }
        if let Some(tracker) = self.tracker.as_deref_mut() {
            tracker.note(memory, start, end);
        }
        if self.journal {
            crate::writerproof::note_write(memory, start, end);
        }
    }
}

pub fn translate_image_write(
    sink: &mut MemoryWriteSink<'_>,
    resource: ObjectId,
    range: &lampas_model::vulkan::SubresourceRange,
) {
    let Some((mip_levels, _, _, sparse)) = image_geometry(resource) else {
        return;
    };
    if !sparse {
        translate_write(sink, resource, 0, u64::MAX);
        return;
    }
    let whole = range.level_count == lampas_model::vulkan::layout::REMAINING_MIP_LEVELS
        && range.layer_count == lampas_model::vulkan::layout::REMAINING_ARRAY_LAYERS
        && range.aspect == u32::MAX;
    if whole {
        translate_write(sink, resource, 0, u64::MAX);
        return;
    }
    let Some(attribution) = crate::sparse::attribution_of(resource) else {
        return;
    };
    if attribution.geometry_missing {
        for memory in attribution.memories() {
            sink.note(memory, 0, u64::MAX);
        }
        return;
    }
    let keys: BTreeSet<u32> = cells_of_range(resource, range)
        .iter()
        .map(|&(aspect, mip_level, array_layer)| {
            aspect_bit_of_ordinal(aspect) | (mip_level << 8) | (array_layer << 20)
        })
        .collect();
    for (memory, first, last) in attribution.cell_ranges(&keys, mip_levels) {
        sink.note(memory, first, last);
    }
}

pub fn translate_write(sink: &mut MemoryWriteSink<'_>, resource: ObjectId, start: u64, end: u64) {
    let Some((memory, offset, size)) = crate::state::binding_of(resource) else {
        let Some(attribution) = crate::sparse::attribution_of(resource) else {
            return;
        };
        if attribution.geometry_missing {
            for memory in attribution.memories() {
                sink.note(memory, 0, u64::MAX);
            }
            return;
        }
        let ranges = if end == u64::MAX {
            attribution.whole_ranges()
        } else {
            attribution.write_ranges(start, end)
        };
        for (memory, first, last) in ranges {
            sink.note(memory, first, last);
        }
        return;
    };
    if end == u64::MAX {
        sink.note(memory, offset, offset.saturating_add(size));
        return;
    }
    let last = end.min(size);
    let first = start.min(last);
    if last > first {
        sink.note(
            memory,
            offset.saturating_add(first),
            offset.saturating_add(last),
        );
    }
}

pub fn note_image_write(resource: ObjectId, range: &lampas_model::vulkan::SubresourceRange) {
    if resource.is_none() {
        return;
    }
    let mut tracker = tracker_write();
    note_image_cells(&mut tracker, resource, range);
    let mut sink = MemoryWriteSink::both(&mut tracker);
    translate_image_write(&mut sink, resource, range);
}

pub fn translate_scan_writes(scans: &BTreeMap<u32, Arc<crate::state::RecordingScan>>) {
    let mut tracker = tracker_write();
    let mut sink = MemoryWriteSink::dirty_only(&mut tracker);
    for scan in scans.values() {
        for note in scan.transfer_writes.iter() {
            match note {
                crate::state::WriteNote::Bytes {
                    resource,
                    start,
                    end,
                } => translate_write(&mut sink, *resource, *start, *end),
                crate::state::WriteNote::ImageCells { resource, range } => {
                    translate_image_write(&mut sink, *resource, range);
                }
            }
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
    if crate::state::binding_of(resource)
        .is_some_and(|(memory, _, _)| crate::writerproof::poisoned(memory))
    {
        return Clip::Full;
    }
    if !baseline_buffer_covers(resource, offset, offset.saturating_add(size)) {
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
            clip_of(aligned_segments(clipped, offset, size), offset, size)
        }
    }
}

pub struct MemorySpan {
    pub end: u64,
    pub offset: u64,
    pub bytes: Arc<Vec<u8>>,
}

#[derive(Default)]
pub struct MemoryCoverage {
    spans: BTreeMap<u64, MemorySpan>,
}

impl MemoryCoverage {
    fn span_at(&self, position: u64) -> Option<(u64, &MemorySpan)> {
        self.spans
            .range(..=position)
            .next_back()
            .filter(|(_, span)| span.end > position)
            .map(|(start, span)| (*start, span))
    }

    pub fn uncovered(&self, start: u64, end: u64) -> Vec<(u64, u64)> {
        let mut holes = Vec::new();
        let mut cursor = start;
        while cursor < end {
            match self.span_at(cursor) {
                Some((_, span)) => cursor = span.end,
                None => {
                    let hole_end = self
                        .spans
                        .range((cursor + 1)..end)
                        .next()
                        .map(|(key, _)| (*key).min(end))
                        .unwrap_or(end);
                    holes.push((cursor, hole_end.saturating_sub(cursor)));
                    cursor = hole_end;
                }
            }
        }
        holes
    }

    pub fn pieces(&self, start: u64, end: u64) -> Vec<(u64, Arc<Vec<u8>>, u64)> {
        let mut pieces = Vec::new();
        let mut cursor = start;
        while cursor < end {
            let Some((span_start, span)) = self.span_at(cursor) else {
                break;
            };
            let piece_end = span.end.min(end);
            pieces.push((
                piece_end - cursor,
                Arc::clone(&span.bytes),
                span.offset.saturating_add(cursor - span_start),
            ));
            cursor = piece_end;
        }
        pieces
    }

    pub fn trim(&mut self, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let overlapping: Vec<(u64, u64, u64, Arc<Vec<u8>>)> = self
            .spans
            .range(..end)
            .rev()
            .take_while(|(_, span)| span.end > start)
            .map(|(key, span)| (*key, span.end, span.offset, Arc::clone(&span.bytes)))
            .collect();
        for (key, _, _, _) in &overlapping {
            self.spans.remove(key);
        }
        for (span_start, span_end, span_offset, bytes) in overlapping {
            if span_start < start {
                self.spans.insert(
                    span_start,
                    MemorySpan {
                        end: start,
                        offset: span_offset,
                        bytes: Arc::clone(&bytes),
                    },
                );
            }
            if span_end > end {
                self.spans.insert(
                    end,
                    MemorySpan {
                        end: span_end,
                        offset: span_offset.saturating_add(end - span_start),
                        bytes,
                    },
                );
            }
        }
    }

    pub fn insert(&mut self, start: u64, len: u64, bytes: Arc<Vec<u8>>, offset: u64) {
        let end = start.saturating_add(len);
        if end <= start {
            return;
        }
        self.trim(start, end);
        self.spans.insert(start, MemorySpan { end, offset, bytes });
    }
}

#[derive(Default)]
pub struct ResourceBaseline {
    pub buffer: MemoryCoverage,
    pub memory: MemoryCoverage,
    pub image_layers: BTreeMap<(u32, u32, u32, u32), Arc<Vec<u8>>>,
}

fn baselines() -> &'static RwLock<BTreeMap<ObjectId, ResourceBaseline>> {
    static BASELINES: OnceLock<RwLock<BTreeMap<ObjectId, ResourceBaseline>>> = OnceLock::new();
    BASELINES.get_or_init(|| RwLock::new(BTreeMap::new()))
}

pub fn baseline_buffer_view(
    resource: ObjectId,
    start: u64,
    end: u64,
) -> Vec<(u64, Arc<Vec<u8>>, u64)> {
    baselines()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&resource)
        .map(|baseline| baseline.buffer.pieces(start, end))
        .unwrap_or_default()
}

pub fn baseline_buffer_covers(resource: ObjectId, start: u64, end: u64) -> bool {
    if end <= start {
        return true;
    }
    let table = baselines()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    table
        .get(&resource)
        .is_some_and(|baseline| baseline.buffer.uncovered(start, end).is_empty())
}

pub fn insert_buffer_span(
    resource: ObjectId,
    start: u64,
    len: u64,
    bytes: Arc<Vec<u8>>,
    offset: u64,
) {
    baselines()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .entry(resource)
        .or_default()
        .buffer
        .insert(start, len, bytes, offset);
}

pub fn baseline_memory_view(
    resource: ObjectId,
    start: u64,
    end: u64,
) -> Vec<(u64, Arc<Vec<u8>>, u64)> {
    baselines()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&resource)
        .map(|baseline| baseline.memory.pieces(start, end))
        .unwrap_or_default()
}

pub fn trim_memory_baseline(resource: ObjectId, ranges: &[(u64, u64)]) {
    if ranges.is_empty() {
        return;
    }
    let mut table = baselines()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(baseline) = table.get_mut(&resource) else {
        return;
    };
    for &(start, end) in ranges {
        baseline.memory.trim(start, end);
    }
}

pub fn insert_memory_span(
    resource: ObjectId,
    start: u64,
    len: u64,
    bytes: Arc<Vec<u8>>,
    offset: u64,
) {
    baselines()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .entry(resource)
        .or_default()
        .memory
        .insert(start, len, bytes, offset);
}

pub fn baseline_image_layer(resource: ObjectId, key: (u32, u32, u32, u32)) -> Option<Arc<Vec<u8>>> {
    baselines()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&resource)
        .and_then(|baseline| baseline.image_layers.get(&key).cloned())
}

pub fn baseline_covers_image_layer(resource: ObjectId, key: (u32, u32, u32, u32)) -> bool {
    baselines()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&resource)
        .is_some_and(|baseline| baseline.image_layers.contains_key(&key))
}

pub fn insert_image_layer_baseline(
    resource: ObjectId,
    key: (u32, u32, u32, u32),
    bytes: Arc<Vec<u8>>,
) {
    baselines()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .entry(resource)
        .or_default()
        .image_layers
        .insert(key, bytes);
}

pub fn retain_image_layers(resource: ObjectId, keep: &BTreeSet<(u32, u32, u32, u32)>) {
    let mut table = baselines()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(baseline) = table.get_mut(&resource) {
        baseline.image_layers.retain(|key, _| keep.contains(key));
    }
}

fn aligned_segments(mut ranges: Vec<(u64, u64)>, offset: u64, size: u64) -> Vec<(u64, u64)> {
    let end_bound = offset.saturating_add(size);
    crate::sparse::merge_ranges(&mut ranges);
    let aligned: Vec<(u64, u64)> = ranges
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
    let mut merged = aligned;
    crate::sparse::merge_ranges(&mut merged);
    merged
}

fn clip_of(merged: Vec<(u64, u64)>, offset: u64, size: u64) -> Clip {
    let kind = if merged.is_empty() {
        "skip"
    } else if merged.len() == 1 && merged[0] == (offset, size) {
        "full"
    } else {
        "partial"
    };
    if std::env::var_os("LAMPAS_CLIP_TRACE").is_some() {
        eprintln!(
            "cliptrace {kind} offset={offset} size={size} spans={}",
            merged.len()
        );
    }
    if merged.is_empty() {
        return Clip::Skip;
    }
    if merged.len() == 1 && merged[0] == (offset, size) {
        Clip::Full
    } else {
        Clip::Partial(merged)
    }
}

pub fn clip_memory(resource: ObjectId, range_offset: u64, size: u64) -> Clip {
    let trace = std::env::var_os("LAMPAS_CLIP_TRACE").is_some();
    let tracker = tracker_read();
    if tracker.is_unproven(resource) || crate::writerproof::poisoned(resource) {
        if trace {
            eprintln!("cliptrace memory#{resource} full-reason=proof");
        }
        return Clip::Full;
    }
    let end = range_offset.saturating_add(size);
    let mut need: Vec<(u64, u64)> = Vec::new();
    if let Some(dirty) = tracker.dirty(resource) {
        match dirty.coverage() {
            Coverage::Whole => {
                if trace {
                    eprintln!("cliptrace memory#{resource} full-reason=whole");
                }
                return Clip::Full;
            }
            Coverage::Ranges => need.extend(dirty.clip(range_offset, size)),
            Coverage::Clean => {}
        }
    }
    drop(tracker);
    let holes = {
        let table = baselines()
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match table.get(&resource) {
            Some(baseline) => baseline.memory.uncovered(range_offset, end),
            None => vec![(range_offset, size)],
        }
    };
    if trace {
        let hole_bytes: u64 = holes.iter().map(|&(_, len)| len).sum();
        eprintln!(
            "cliptrace memory#{resource} holes={hole_bytes} needspans={}",
            need.len()
        );
    }
    need.extend(holes);
    clip_of(
        aligned_segments(need, range_offset, size),
        range_offset,
        size,
    )
}
