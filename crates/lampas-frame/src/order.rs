use std::collections::BTreeMap;

use lampas_core::ObjectId;
use lampas_model::vulkan::{Object, SubresourceRange};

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
    fn new(space: Space) -> Self {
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
        }
    }

    fn sync(&mut self, index: usize, event: &Event, point: &SyncPoint) {
        for (start, end) in self.space.intervals(point.span) {
            self.barriers
                .entry(event.queue)
                .or_default()
                .push(Barrier { index, start, end });
        }
    }

    fn access(
        &mut self,
        index: usize,
        event: &Event,
        edge: &ResourceEdge,
        order: &SubmissionOrder,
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
            let unresolved =
                self.inspect(start, end, access, writes, order, resource, conflicts, seen);
            self.apply(start, end, access, writes, unresolved);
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

    fn inspect(
        &self,
        start: u64,
        end: u64,
        access: Access,
        writes: bool,
        order: &SubmissionOrder,
        resource: ObjectId,
        conflicts: &mut Vec<Conflict>,
        seen: &mut std::collections::BTreeSet<(u32, u32, u32)>,
    ) -> bool {
        let mut unresolved = false;
        for (key, cell) in self.cells.range(start..end) {
            let (key, stop) = (*key, cell.end);
            let mut check = |previous: Access| {
                if !self.unordered(previous, access, key, stop, order) {
                    return;
                }
                unresolved = true;
                if !seen.insert((resource.raw(), previous.event, access.event)) {
                    return;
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
            };
            for previous in &cell.writers {
                check(*previous);
            }
            if writes {
                for previous in &cell.readers {
                    check(*previous);
                }
            }
        }
        unresolved
    }

    fn apply(&mut self, start: u64, end: u64, access: Access, writes: bool, ambiguous: bool) {
        match writes {
            true => {
                let covered: Vec<u64> = self.cells.range(start..end).map(|(key, _)| *key).collect();
                for key in covered {
                    self.cells.remove(&key);
                }
                self.cells.insert(
                    start,
                    Cell {
                        end,
                        writers: vec![access],
                        readers: Vec::new(),
                        ambiguous,
                    },
                );
            }
            false => {
                let covered: Vec<u64> = self.cells.range(start..end).map(|(key, _)| *key).collect();
                for key in covered {
                    if let Some(cell) = self.cells.get_mut(&key) {
                        cell.readers.push(access);
                        cell.ambiguous |= ambiguous;
                    }
                }
            }
        }
    }

    fn unordered(
        &self,
        previous: Access,
        current: Access,
        start: u64,
        end: u64,
        order: &SubmissionOrder,
    ) -> bool {
        if previous.queue == HOST_QUEUE || current.queue == HOST_QUEUE {
            if previous.queue == HOST_QUEUE && current.queue == HOST_QUEUE {
                return false;
            }
            return !(previous.queue == HOST_QUEUE && current.queue != HOST_QUEUE);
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
        !order.ordered(previous.submission, current.submission)
            && !order.ordered(current.submission, previous.submission)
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

pub fn analyze(
    capture: &Capture,
    frame: u32,
    events: &[Event],
    warnings: &mut Vec<String>,
) -> Vec<UnorderedSpan> {
    let order = SubmissionOrder::build(capture, frame);
    let mut tracks: BTreeMap<ObjectId, Track> = BTreeMap::new();
    let mut conflicts: Vec<Conflict> = Vec::new();
    let mut seen = std::collections::BTreeSet::new();
    for (index, event) in events.iter().enumerate() {
        for point in &event.syncs {
            if point.resource.is_none() {
                continue;
            }
            tracks
                .entry(point.resource)
                .or_insert_with(|| Track::new(space_of(capture, point.resource)))
                .sync(index, event, point);
        }
        for edge in &event.edges {
            if edge.resource.is_none() {
                continue;
            }
            tracks
                .entry(edge.resource)
                .or_insert_with(|| Track::new(space_of(capture, edge.resource)))
                .access(
                    index,
                    event,
                    edge,
                    &order,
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
}

impl SubmissionOrder {
    fn build(capture: &Capture, frame: u32) -> Self {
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
        }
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
