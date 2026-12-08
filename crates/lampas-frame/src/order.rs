use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_model::vulkan::{Object, Submission, SubresourceRange};

use crate::capture::{Capture, FrameOp};
use crate::frame::{Event, HOST_QUEUE, ResourceEdge, SyncPoint};
use crate::span::ResourceSpan;

const ASPECT_SLOT: [u32; 6] = [1, 2, 4, 16, 32, 64];
const WARNING_LIMIT: usize = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct UnorderedSpan {
    pub resource: ObjectId,
    pub span: ResourceSpan,
}

impl UnorderedSpan {
    pub fn describe(self) -> String {
        format!("#{}@{}", self.resource.raw(), self.span.describe())
    }
}

#[derive(Clone, Copy, Debug)]
enum Space {
    Buffer { size: u64 },
    Image { mips: u64, layers: u64 },
    Opaque,
}

impl Space {
    fn len(self) -> u64 {
        match self {
            Self::Buffer { size } => size.max(1),
            Self::Image { mips, layers } => {
                mips.max(1).saturating_mul(layers.max(1)) * ASPECT_SLOT.len() as u64
            }
            Self::Opaque => 1,
        }
    }

    fn intervals(self, span: ResourceSpan) -> Vec<(u64, u64)> {
        match (self, span) {
            (
                Self::Buffer { size },
                ResourceSpan::Bytes {
                    offset,
                    size: width,
                },
            ) => {
                let start = offset.min(size);
                let end = offset.saturating_add(width).min(size);
                match start < end {
                    true => vec![(start, end)],
                    false => Vec::new(),
                }
            }
            (Self::Image { mips, layers }, ResourceSpan::Subresource(range)) => {
                let mips = mips.max(1);
                let layers = layers.max(1);
                let cells = mips * layers;
                let base_mip = u64::from(range.base_mip_level).min(mips - 1);
                let last_mip =
                    (base_mip + u64::from(range.level_count.max(1))).clamp(base_mip + 1, mips);
                let base_layer = u64::from(range.base_array_layer).min(layers - 1);
                let last_layer = (base_layer + u64::from(range.layer_count.max(1)))
                    .clamp(base_layer + 1, layers);
                let mut intervals = Vec::new();
                for (slot, bit) in ASPECT_SLOT.iter().enumerate() {
                    if range.aspect & bit == 0 {
                        continue;
                    }
                    for mip in base_mip..last_mip {
                        let start = slot as u64 * cells + mip * layers + base_layer;
                        intervals.push((start, start + (last_layer - base_layer)));
                    }
                }
                intervals
            }
            (_, ResourceSpan::Whole) | (Self::Opaque, _) => vec![(0, self.len())],
            (Self::Buffer { .. }, ResourceSpan::Subresource(_)) => vec![(0, self.len())],
            (Self::Image { .. }, ResourceSpan::Bytes { .. }) => vec![(0, self.len())],
        }
    }

    fn spans(self, start: u64, end: u64, out: &mut Vec<ResourceSpan>) {
        match self {
            Self::Buffer { .. } => out.push(ResourceSpan::bytes(start, end - start)),
            Self::Image { mips, layers } => {
                let mips = mips.max(1);
                let layers = layers.max(1);
                let cells = mips * layers;
                let mut cursor = start;
                while cursor < end {
                    let slot = cursor / cells;
                    let offset = cursor % cells;
                    let mip = offset / layers;
                    let layer = offset % layers;
                    let run = (end - cursor).min(layers - layer).min(cells - offset);
                    let aspect = ASPECT_SLOT.get(slot as usize).copied().unwrap_or(0);
                    out.push(ResourceSpan::subresource(SubresourceRange {
                        aspect,
                        base_mip_level: u32::try_from(mip).unwrap_or(u32::MAX),
                        level_count: 1,
                        base_array_layer: u32::try_from(layer).unwrap_or(u32::MAX),
                        layer_count: u32::try_from(run).unwrap_or(u32::MAX),
                    }));
                    cursor += run;
                }
            }
            Self::Opaque => out.push(ResourceSpan::Whole),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Access {
    event: u32,
    index: usize,
    queue: u32,
    submission: u64,
}

#[derive(Clone, Copy, Debug)]
struct Barrier {
    index: usize,
    start: u64,
    end: u64,
}

#[derive(Clone, Copy, Debug)]
struct Transfer {
    index: usize,
    queue: u32,
    start: u64,
    end: u64,
    source_family: u32,
    destination_family: u32,
}

#[derive(Clone, Copy, Debug)]
struct TransferPair {
    release: Transfer,
    acquire: Transfer,
}

#[derive(Clone, Debug)]
struct Cell {
    end: u64,
    writers: Vec<Access>,
    readers: Vec<Access>,
    ambiguous: bool,
}

struct Track {
    space: Space,
    cells: BTreeMap<u64, Cell>,
    barriers: BTreeMap<u32, Vec<Barrier>>,
    transfers: Vec<Transfer>,
    pairs: Vec<TransferPair>,
    write_combined: bool,
}

#[derive(Clone, Copy, Debug)]
struct Conflict {
    resource: ObjectId,
    earlier: Access,
    later: Access,
    start: u64,
    end: u64,
    kind: ConflictKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ConflictKind {
    SameQueue,
    CrossQueue,
    Host,
}

impl Track {
    fn new(space: Space, write_combined: bool) -> Self {
        let mut cells = BTreeMap::new();
        cells.insert(
            0,
            Cell {
                end: space.len(),
                writers: Vec::new(),
                readers: Vec::new(),
                ambiguous: false,
            },
        );
        Self {
            space,
            cells,
            barriers: BTreeMap::new(),
            transfers: Vec::new(),
            pairs: Vec::new(),
            write_combined,
        }
    }

    fn sync(&mut self, index: usize, event: &Event, point: &SyncPoint) {
        for (start, end) in self.space.intervals(point.span) {
            self.barriers
                .entry(event.queue)
                .or_default()
                .push(Barrier { index, start, end });
            if let Some(ownership) = point.ownership {
                self.transfers.push(Transfer {
                    index,
                    queue: event.queue,
                    start,
                    end,
                    source_family: ownership.source_family,
                    destination_family: ownership.destination_family,
                });
            }
        }
    }

    fn resolve_transfers(&mut self, families: &BTreeMap<u32, u32>) {
        let mut pairs = Vec::new();
        for acquire in &self.transfers {
            let Some(family) = families.get(&acquire.queue).copied() else {
                continue;
            };
            if family != acquire.destination_family {
                continue;
            }
            let mut releases = self
                .transfers
                .iter()
                .filter(|release| {
                    release.index < acquire.index
                        && release.source_family == acquire.source_family
                        && release.destination_family == acquire.destination_family
                        && release.start < acquire.end
                        && acquire.start < release.end
                        && families.get(&release.queue).copied() == Some(release.source_family)
                })
                .copied()
                .collect::<Vec<_>>();
            releases.sort_by_key(|release| release.index);
            if let Some(release) = releases.last() {
                pairs.push(TransferPair {
                    release: *release,
                    acquire: *acquire,
                });
            }
        }
        self.pairs = pairs;
    }

    fn access(
        &mut self,
        index: usize,
        event: &Event,
        edge: &ResourceEdge,
        order: &SubmissionOrder,
        families: &BTreeMap<u32, u32>,
        conflicts: &mut Vec<Conflict>,
        seen: &mut std::collections::BTreeSet<(u32, u32, u32)>,
        resource: ObjectId,
    ) {
        let access = Access {
            event: event.id.raw(),
            index,
            queue: event.queue,
            submission: event.submission,
        };
        let writes = edge.access.writes();
        for (start, end) in self.space.intervals(edge.span) {
            self.align(start, end);
            let covered: Vec<u64> = self.cells.range(start..end).map(|(key, _)| *key).collect();
            for key in covered {
                let Some(cell) = self.cells.get(&key) else {
                    continue;
                };
                let stop = cell.end;
                let previous_writers = cell.writers.clone();
                let previous_readers = cell.readers.clone();
                let mut cell_unresolved = false;
                let mut candidates = previous_writers.clone();
                if writes {
                    candidates.extend(previous_readers.iter().copied());
                }
                for previous in candidates {
                    if !self.unordered(previous, access, key, stop, order, families) {
                        continue;
                    }
                    cell_unresolved = true;
                    if !seen.insert((resource.raw(), previous.event, access.event)) {
                        continue;
                    }
                    conflicts.push(Conflict {
                        resource,
                        earlier: previous,
                        later: access,
                        start: key,
                        end: stop,
                        kind: match previous.queue == HOST_QUEUE || access.queue == HOST_QUEUE {
                            true => ConflictKind::Host,
                            false => match previous.queue == access.queue {
                                true => ConflictKind::SameQueue,
                                false => ConflictKind::CrossQueue,
                            },
                        },
                    });
                }
                if let Some(cell) = self.cells.get_mut(&key) {
                    if writes {
                        cell.writers = vec![access];
                        cell.readers = Vec::new();
                        cell.ambiguous = cell_unresolved;
                    } else {
                        cell.readers.push(access);
                        cell.ambiguous |= cell_unresolved;
                    }
                }
            }
        }
    }

    fn align(&mut self, start: u64, end: u64) {
        for boundary in [start, end] {
            if self.cells.contains_key(&boundary) {
                continue;
            }
            let Some((key, cell)) = self
                .cells
                .range(..boundary)
                .next_back()
                .map(|(key, cell)| (*key, cell.clone()))
            else {
                continue;
            };
            if boundary >= cell.end {
                continue;
            }
            if let Some(existing) = self.cells.get_mut(&key) {
                existing.end = boundary;
            }
            self.cells.insert(
                boundary,
                Cell {
                    end: cell.end,
                    writers: cell.writers,
                    readers: cell.readers,
                    ambiguous: cell.ambiguous,
                },
            );
        }
    }

    fn transfer_ordered(
        &self,
        previous: Access,
        current: Access,
        start: u64,
        end: u64,
        families: &BTreeMap<u32, u32>,
    ) -> bool {
        let (Some(previous_family), Some(current_family)) = (
            families.get(&previous.queue).copied(),
            families.get(&current.queue).copied(),
        ) else {
            return false;
        };
        self.pairs.iter().any(|pair| {
            pair.acquire.queue == current.queue
                && pair.acquire.source_family == previous_family
                && pair.acquire.destination_family == current_family
                && pair.release.queue == previous.queue
                && previous.index < pair.release.index
                && pair.release.index < pair.acquire.index
                && pair.acquire.index < current.index
                && pair.release.start <= start
                && end <= pair.release.end
                && pair.acquire.start <= start
                && end <= pair.acquire.end
        })
    }

    fn unordered(
        &self,
        previous: Access,
        current: Access,
        start: u64,
        end: u64,
        order: &SubmissionOrder,
        families: &BTreeMap<u32, u32>,
    ) -> bool {
        if previous.queue == HOST_QUEUE || current.queue == HOST_QUEUE {
            if previous.queue == HOST_QUEUE && current.queue == HOST_QUEUE {
                return false;
            }
            if previous.queue == HOST_QUEUE && current.queue != HOST_QUEUE {
                return self.write_combined;
            }
            return !order.ordered_after_wait(previous.submission, current.submission);
        }
        if previous.queue == current.queue {
            if previous.submission == current.submission {
                return false;
            }
            if order.ordered(previous.submission, current.submission) {
                return false;
            }
            return !self.barriers.get(&previous.queue).is_some_and(|points| {
                points.iter().any(|point| {
                    point.index > previous.index
                        && point.index < current.index
                        && point.start < end
                        && start < point.end
                })
            });
        }
        if order.ordered(previous.submission, current.submission)
            || order.ordered(current.submission, previous.submission)
        {
            return false;
        }
        !self.transfer_ordered(previous, current, start, end, families)
    }

    fn unproven(&self) -> Vec<(u64, u64)> {
        let mut intervals: Vec<(u64, u64)> = Vec::new();
        for (key, cell) in &self.cells {
            if !cell.ambiguous {
                continue;
            }
            match intervals.last_mut() {
                Some(last) if last.1 == *key => last.1 = cell.end,
                _ => intervals.push((*key, cell.end)),
            }
        }
        intervals
    }
}

const HOST_VISIBLE: u32 = 1 << 1;
const HOST_CACHED: u32 = 1 << 3;

fn write_combined_resources(capture: &Capture) -> BTreeSet<ObjectId> {
    let mut resources = BTreeSet::new();
    for entry in capture.objects.iter() {
        let Some(binding) = entry.object.memory() else {
            continue;
        };
        let Some(memory) = binding.memory.filter(|id| !id.is_none()) else {
            continue;
        };
        let Some(lampas_model::vulkan::Object::Memory(object)) =
            capture.objects.get(memory).map(|entry| &entry.object)
        else {
            continue;
        };
        let write_combined = capture.physical_devices.iter().any(|device| {
            device
                .memory_types
                .get(object.memory_type_index as usize)
                .is_some_and(|memory_type| {
                    memory_type.flags & HOST_VISIBLE != 0 && memory_type.flags & HOST_CACHED == 0
                })
        });
        if write_combined {
            resources.insert(entry.id);
        }
    }
    resources
}

pub fn analyze(
    capture: &Capture,
    frame: u32,
    events: &[Event],
    warnings: &mut Vec<String>,
) -> Vec<UnorderedSpan> {
    let order = SubmissionOrder::build(capture, frame);
    let families: BTreeMap<u32, u32> = capture
        .queues
        .values()
        .map(|info| (info.id, info.family))
        .collect();
    let write_combined = write_combined_resources(capture);
    let mut tracks: BTreeMap<ObjectId, Track> = BTreeMap::new();
    for (index, event) in events.iter().enumerate() {
        for point in &event.syncs {
            if point.resource.is_none() {
                continue;
            }
            tracks
                .entry(point.resource)
                .or_insert_with(|| {
                    Track::new(
                        space_of(capture, point.resource),
                        write_combined.contains(&point.resource),
                    )
                })
                .sync(index, event, point);
        }
    }
    for track in tracks.values_mut() {
        track.resolve_transfers(&families);
    }
    let mut conflicts: Vec<Conflict> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (index, event) in events.iter().enumerate() {
        for edge in &event.edges {
            if edge.resource.is_none() {
                continue;
            }
            tracks
                .entry(edge.resource)
                .or_insert_with(|| {
                    Track::new(
                        space_of(capture, edge.resource),
                        write_combined.contains(&edge.resource),
                    )
                })
                .access(
                    index,
                    event,
                    edge,
                    &order,
                    &families,
                    &mut conflicts,
                    &mut seen,
                    edge.resource,
                );
        }
    }
    let mut spans = Vec::new();
    let mut report: BTreeMap<ObjectId, Vec<String>> = BTreeMap::new();
    for (resource, track) in &tracks {
        let intervals = track.unproven();
        if intervals.is_empty() {
            continue;
        }
        let mut unproven = Vec::new();
        for (start, end) in intervals {
            track.space.spans(start, end, &mut unproven);
        }
        for span in unproven {
            spans.push(UnorderedSpan {
                resource: *resource,
                span,
            });
        }
        let lines = report.entry(*resource).or_default();
        for conflict in conflicts
            .iter()
            .filter(|conflict| conflict.resource == *resource)
            .take(WARNING_LIMIT)
        {
            let mut span = Vec::new();
            track.space.spans(conflict.start, conflict.end, &mut span);
            let place = span
                .iter()
                .map(|span| span.describe())
                .collect::<Vec<_>>()
                .join(",");
            lines.push(describe(conflict, *resource, &place));
        }
    }
    for lines in report.into_values() {
        for line in lines {
            if !warnings.contains(&line) {
                warnings.push(line);
            }
        }
    }
    spans.sort_unstable();
    spans.dedup();
    spans
}

fn describe(conflict: &Conflict, resource: ObjectId, place: &str) -> String {
    match conflict.kind {
        ConflictKind::SameQueue => format!(
            "event {} and event {} both access resource #{} at {place} on queue {} from different submissions with no barrier between them, so the content there is undefined and replay cannot prove it",
            conflict.earlier.event,
            conflict.later.event,
            resource.raw(),
            conflict.later.queue
        ),
        ConflictKind::CrossQueue => format!(
            "event {} on queue {} and event {} on queue {} both access resource #{} at {place} with no semaphore chain ordering the two submissions, so the capture only reflects one possible interleaving and replay cannot prove it",
            conflict.earlier.event,
            conflict.earlier.queue,
            conflict.later.event,
            conflict.later.queue,
            resource.raw()
        ),
        ConflictKind::Host => {
            let (host, device) = match conflict.earlier.queue == HOST_QUEUE {
                true => (conflict.earlier, conflict.later),
                false => (conflict.later, conflict.earlier),
            };
            format!(
                "host event {} and event {} on queue {} both access resource #{} at {place} with no host synchronization recorded between them, so the capture only reflects one possible interleaving and replay cannot prove it",
                host.event,
                device.event,
                device.queue,
                resource.raw()
            )
        }
    }
}

fn space_of(capture: &Capture, resource: ObjectId) -> Space {
    match capture.objects.get(resource).map(|entry| &entry.object) {
        Some(Object::Buffer(buffer)) => Space::Buffer { size: buffer.size },
        Some(Object::Image(image)) => Space::Image {
            mips: u64::from(image.mip_levels),
            layers: u64::from(image.array_layers),
        },
        _ => Space::Opaque,
    }
}

struct SubmissionOrder {
    index_of: BTreeMap<u64, usize>,
    reachable: Vec<Vec<bool>>,
    host_coverage: BTreeMap<u64, u64>,
}

impl SubmissionOrder {
    fn build(capture: &Capture, frame: u32) -> Self {
        let mut host_coverage: BTreeMap<u64, u64> = BTreeMap::new();
        {
            let mut covers = |submission: u64, wait: u64| {
                host_coverage
                    .entry(submission)
                    .and_modify(|covered| *covered = (*covered).min(wait))
                    .or_insert(wait);
            };
            let submissions: Vec<&Submission> = capture
                .frame_ops_for(frame)
                .filter_map(|operation| match operation {
                    FrameOp::Submit(submission) => Some(submission),
                    _ => None,
                })
                .collect();
            for operation in capture.frame_ops_for(frame) {
                let FrameOp::HostEvent(event) = operation else {
                    continue;
                };
                match &event.kind {
                    lampas_model::vulkan::HostEventKind::QueueIdle { queue } => {
                        for submission in &submissions {
                            if submission.queue == *queue && submission.sequence < event.sequence {
                                covers(submission.sequence, event.sequence);
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::FenceWait { fences, .. } => {
                        for fence in fences {
                            let latest = submissions
                                .iter()
                                .filter(|submission| {
                                    submission.fence == *fence
                                        && submission.sequence < event.sequence
                                })
                                .max_by_key(|submission| submission.sequence);
                            if let Some(submission) = latest {
                                covers(submission.sequence, event.sequence);
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::SemaphoreWait { semaphores } => {
                        for (semaphore, value) in semaphores {
                            let timeline = capture.objects.iter().any(|entry| {
                                entry.id == *semaphore
                                    && matches!(&entry.object, Object::Semaphore(object) if object.timeline)
                            });
                            if !timeline {
                                continue;
                            }
                            let candidates: Vec<u64> = submissions
                                .iter()
                                .filter(|submission| {
                                    submission.sequence < event.sequence
                                        && submission.signals.iter().any(|signal| {
                                            signal.semaphore == *semaphore && signal.value >= *value
                                        })
                                })
                                .map(|submission| submission.sequence)
                                .collect();
                            if let [submission] = candidates.as_slice() {
                                covers(*submission, event.sequence);
                            }
                        }
                    }
                    lampas_model::vulkan::HostEventKind::Event { .. } => {}
                }
            }
        }
        let timeline: std::collections::BTreeSet<ObjectId> = capture
            .objects
            .iter()
            .filter_map(|entry| match &entry.object {
                Object::Semaphore(semaphore) if semaphore.timeline => Some(entry.id),
                _ => None,
            })
            .collect();
        let mut nodes: Vec<u64> = capture
            .frame_ops_for(frame)
            .map(FrameOp::sequence)
            .collect();
        nodes.sort_unstable();
        nodes.dedup();
        let index_of: BTreeMap<u64, usize> = nodes
            .iter()
            .enumerate()
            .map(|(index, sequence)| (*sequence, index))
            .collect();
        let mut signals: BTreeMap<ObjectId, Vec<(u64, u64)>> = BTreeMap::new();
        let mut waits: Vec<(u64, ObjectId, u64)> = Vec::new();
        for operation in capture.frame_ops_for(frame) {
            match operation {
                FrameOp::Submit(submission) => {
                    for signal in &submission.signals {
                        signals
                            .entry(signal.semaphore)
                            .or_default()
                            .push((submission.sequence, signal.value));
                    }
                    for wait in &submission.waits {
                        waits.push((submission.sequence, wait.semaphore, wait.value));
                    }
                }
                FrameOp::Acquire(acquire) => {
                    if let Some(semaphore) = acquire.semaphore {
                        signals
                            .entry(semaphore)
                            .or_default()
                            .push((acquire.sequence, 0));
                    }
                }
                FrameOp::Present(present) => {
                    for wait in &present.waits {
                        waits.push((present.sequence, wait.semaphore, wait.value));
                    }
                }
                FrameOp::HostEvent(_)
                | FrameOp::HostImage(_)
                | FrameOp::HostWrite(_)
                | FrameOp::QueryPoolReset(_)
                | FrameOp::SparseBind(_) => {}
            }
        }
        for candidates in signals.values_mut() {
            candidates.sort_by_key(|(sequence, _)| *sequence);
        }
        let mut successors: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
        let mut consumed: BTreeMap<ObjectId, std::collections::BTreeSet<u64>> = BTreeMap::new();
        for (consumer, semaphore, value) in &waits {
            let Some(candidates) = signals.get(semaphore) else {
                continue;
            };
            let producers: Vec<u64> = if timeline.contains(semaphore) {
                candidates
                    .iter()
                    .filter(|(sequence, signaled)| sequence != consumer && signaled >= value)
                    .map(|(sequence, _)| *sequence)
                    .collect()
            } else {
                let candidate = candidates
                    .iter()
                    .filter(|(sequence, _)| sequence < consumer)
                    .filter(|(sequence, _)| {
                        !consumed
                            .get(semaphore)
                            .is_some_and(|used| used.contains(sequence))
                    })
                    .max_by_key(|(sequence, _)| *sequence);
                match candidate {
                    Some((sequence, _)) => {
                        consumed.entry(*semaphore).or_default().insert(*sequence);
                        vec![*sequence]
                    }
                    None => Vec::new(),
                }
            };
            let Some(&to) = index_of.get(consumer) else {
                continue;
            };
            for producer in producers {
                let Some(&from) = index_of.get(&producer) else {
                    continue;
                };
                if from != to && !successors[from].contains(&to) {
                    successors[from].push(to);
                }
            }
        }
        let mut reachable = vec![vec![false; nodes.len()]; nodes.len()];
        for (start, entry) in reachable.iter_mut().enumerate() {
            let mut pending = successors[start].clone();
            while let Some(node) = pending.pop() {
                if entry[node] {
                    continue;
                }
                entry[node] = true;
                pending.extend(successors[node].iter().copied());
            }
        }
        Self {
            index_of,
            reachable,
            host_coverage,
        }
    }

    fn ordered_after_wait(&self, producer: u64, consumer: u64) -> bool {
        self.host_coverage
            .get(&producer)
            .is_some_and(|wait| *wait < consumer)
    }

    fn ordered(&self, producer: u64, consumer: u64) -> bool {
        if producer == consumer {
            return true;
        }
        match (self.index_of.get(&producer), self.index_of.get(&consumer)) {
            (Some(&from), Some(&to)) => self.reachable[from][to],
            _ => false,
        }
    }
}
