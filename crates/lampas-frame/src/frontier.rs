use crate::access;
use crate::capture::{Capture, FrameOp};
use crate::frame::{DeviceEvent, Event, Frame};
use crate::order::{
    Frontier, FrontierAccess, FrontierEvent, FrontierRelease, FrontierSignal, space_of,
};
use lampas_core::ObjectId;
use lampas_model::vulkan::{HostEventKind, Object};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

type ReleaseKey = (ObjectId, u32, u32, u32, Vec<(u64, u64)>);

struct ReleaseHalf {
    resource: ObjectId,
    queue: u32,
    submission: u64,
    spans: Vec<(u64, u64)>,
    source_family: u32,
    destination_family: u32,
}

#[derive(Clone, Default)]
struct FoldCell {
    writer: Option<usize>,
    readers: BTreeMap<u32, usize>,
}

struct FoldResource {
    cells: BTreeMap<u64, (u64, FoldCell)>,
}

pub(crate) struct FrontierState {
    advanced: u32,
    pending: BTreeMap<ObjectId, VecDeque<FrontierSignal>>,
    timeline: BTreeSet<ObjectId>,
    latest_event: BTreeMap<ObjectId, FrontierEvent>,
    latest_release: BTreeMap<ReleaseKey, ReleaseHalf>,
    families: BTreeMap<u32, u32>,
    folds: BTreeMap<ObjectId, FoldResource>,
    accesses: Vec<FrontierAccess>,
}

impl FrontierState {
    fn new(capture: &Capture) -> Self {
        Self {
            advanced: 0,
            pending: BTreeMap::new(),
            timeline: capture
                .objects
                .iter()
                .filter_map(|entry| match &entry.object {
                    Object::Semaphore(semaphore) if semaphore.timeline => Some(entry.id),
                    _ => None,
                })
                .collect(),
            latest_event: BTreeMap::new(),
            latest_release: BTreeMap::new(),
            families: capture
                .queues
                .values()
                .map(|info| (info.id, info.family))
                .collect(),
            folds: BTreeMap::new(),
            accesses: Vec::new(),
        }
    }

    fn advance(&mut self, capture: &Capture, target: u32) -> Result<(), crate::Error> {
        while self.advanced < target {
            let frame = self.advanced;
            for operation in capture.ops_of_frame(frame) {
                self.absorb_operation(operation);
            }
            let events = Frame::walk_events(capture, frame)?;
            let mut frame_accesses: Vec<FrontierAccess> = Vec::new();
            for (position, event) in events.iter().enumerate() {
                let mut halves: Vec<ReleaseHalf> = Vec::new();
                convert_event(
                    capture,
                    event,
                    position,
                    &mut self.latest_event,
                    &mut halves,
                    &mut frame_accesses,
                );
                for half in halves {
                    self.absorb_release(half);
                }
            }
            frame_accesses.sort_by_key(|entry| (entry.sequence, entry.index));
            for access in frame_accesses {
                self.insert_access(capture, access);
            }
            self.advanced += 1;
        }
        Ok(())
    }

    fn absorb_operation(&mut self, operation: &FrameOp) {
        match operation {
            FrameOp::Submit(submission) => {
                for wait in &submission.waits {
                    consume(&mut self.pending, wait.semaphore, &self.timeline);
                }
                for signal in &submission.signals {
                    self.pending
                        .entry(signal.semaphore)
                        .or_default()
                        .push_back(FrontierSignal {
                            semaphore: signal.semaphore,
                            sequence: submission.sequence,
                            value: signal.value,
                            queue: Some(submission.queue),
                        });
                }
            }
            FrameOp::Acquire(acquire) => {
                if let Some(semaphore) = acquire.semaphore {
                    self.pending
                        .entry(semaphore)
                        .or_default()
                        .push_back(FrontierSignal {
                            semaphore,
                            sequence: acquire.sequence,
                            value: 0,
                            queue: Some(acquire.queue),
                        });
                }
            }
            FrameOp::Present(present) => {
                for wait in &present.waits {
                    consume(&mut self.pending, wait.semaphore, &self.timeline);
                }
            }
            FrameOp::HostEvent(event) => match &event.kind {
                HostEventKind::SemaphoreSignal { semaphore, value } => {
                    self.pending
                        .entry(*semaphore)
                        .or_default()
                        .push_back(FrontierSignal {
                            semaphore: *semaphore,
                            sequence: event.sequence,
                            value: *value,
                            queue: None,
                        });
                }
                HostEventKind::SemaphoreWait { semaphores } => {
                    for (semaphore, _) in semaphores {
                        consume(&mut self.pending, *semaphore, &self.timeline);
                    }
                }
                _ => {}
            },
            FrameOp::SparseBind(bind) => {
                for wait in &bind.waits {
                    consume(&mut self.pending, wait.semaphore, &self.timeline);
                }
                for signal in &bind.signals {
                    self.pending
                        .entry(signal.semaphore)
                        .or_default()
                        .push_back(FrontierSignal {
                            semaphore: signal.semaphore,
                            sequence: bind.sequence,
                            value: signal.value,
                            queue: Some(bind.queue),
                        });
                }
            }
            FrameOp::HostWrite(_)
            | FrameOp::EventStates(_)
            | FrameOp::HostImage(_)
            | FrameOp::QueryPoolReset(_) => {}
        }
    }

    fn absorb_release(&mut self, half: ReleaseHalf) {
        if self.families.get(&half.queue).copied() != Some(half.source_family) {
            return;
        }
        let key = (
            half.resource,
            half.source_family,
            half.destination_family,
            half.queue,
            half.spans.clone(),
        );
        match self.latest_release.get(&key) {
            Some(existing) if existing.submission > half.submission => {}
            _ => {
                self.latest_release.insert(key, half);
            }
        }
    }

    fn insert_access(&mut self, capture: &Capture, access: FrontierAccess) {
        let position = self.accesses.len();
        let resource = access.resource;
        let length = space_of(capture, resource).len();
        let fold = self.folds.entry(resource).or_insert_with(|| {
            let mut cells: BTreeMap<u64, (u64, FoldCell)> = BTreeMap::new();
            cells.insert(0, (length, FoldCell::default()));
            FoldResource { cells }
        });
        let cells = &mut fold.cells;
        for &(start, end) in &access.spans {
            if start >= end || start >= length {
                continue;
            }
            let end = end.min(length);
            for boundary in [start, end] {
                if cells.contains_key(&boundary) {
                    continue;
                }
                let Some((key, (stop, owner))) = cells
                    .range(..boundary)
                    .next_back()
                    .map(|(key, value)| (*key, value.clone()))
                else {
                    continue;
                };
                if boundary >= stop {
                    continue;
                }
                cells.insert(key, (boundary, owner.clone()));
                cells.insert(boundary, (stop, owner));
            }
            for (_, cell) in cells.range_mut(start..end) {
                if access.write {
                    cell.1.writer = Some(position);
                    cell.1.readers.clear();
                } else {
                    cell.1.readers.insert(access.queue, position);
                }
            }
        }
        let mut stored = access;
        stored.spans = Vec::new();
        self.accesses.push(stored);
    }

    fn snapshot(&self, capture: &Capture, frame: u32) -> Frontier {
        let mut frontier = Frontier::default();
        let mut waits: BTreeMap<ObjectId, Vec<u64>> = BTreeMap::new();
        for operation in capture.ops_of_frame(frame) {
            match operation {
                FrameOp::Submit(submission) => {
                    for wait in &submission.waits {
                        waits.entry(wait.semaphore).or_default().push(wait.value);
                    }
                }
                FrameOp::SparseBind(bind) => {
                    for wait in &bind.waits {
                        waits.entry(wait.semaphore).or_default().push(wait.value);
                    }
                }
                FrameOp::Present(present) => {
                    for wait in &present.waits {
                        waits.entry(wait.semaphore).or_default().push(wait.value);
                    }
                }
                FrameOp::HostEvent(event) => {
                    if let HostEventKind::SemaphoreWait { semaphores } = &event.kind {
                        for (semaphore, value) in semaphores {
                            waits.entry(*semaphore).or_default().push(*value);
                        }
                    }
                }
                FrameOp::Acquire(_)
                | FrameOp::EventStates(_)
                | FrameOp::HostImage(_)
                | FrameOp::HostWrite(_)
                | FrameOp::QueryPoolReset(_) => {}
            }
        }
        let mut signals: Vec<FrontierSignal> = Vec::new();
        for (semaphore, queue) in &self.pending {
            if self.timeline.contains(semaphore) {
                let Some(thresholds) = waits.get(semaphore) else {
                    continue;
                };
                let distinct: BTreeSet<u64> = thresholds.iter().copied().collect();
                let mut kept: Vec<usize> = Vec::new();
                for threshold in distinct {
                    let earliest = queue
                        .iter()
                        .enumerate()
                        .filter(|(_, signal)| signal.value >= threshold)
                        .min_by_key(|(_, signal)| signal.sequence)
                        .map(|(position, _)| position);
                    let latest = queue
                        .iter()
                        .enumerate()
                        .filter(|(_, signal)| signal.value >= threshold)
                        .max_by_key(|(_, signal)| signal.sequence)
                        .map(|(position, _)| position);
                    kept.extend(earliest);
                    kept.extend(latest);
                }
                kept.sort_unstable();
                kept.dedup();
                signals.extend(kept.into_iter().map(|position| queue[position].clone()));
            } else if waits.contains_key(semaphore) {
                signals.extend(queue.iter().cloned());
            }
        }
        signals.sort_by_key(|signal| signal.sequence);
        frontier.signals = signals;
        frontier.events = self.latest_event.values().cloned().collect();
        frontier.releases = self
            .latest_release
            .values()
            .map(|half| FrontierRelease {
                resource: half.resource,
                queue: half.queue,
                submission: half.submission,
                spans: half.spans.clone(),
                source_family: half.source_family,
                destination_family: half.destination_family,
            })
            .collect();
        let mut spans: BTreeMap<usize, Vec<(u64, u64)>> = BTreeMap::new();
        for fold in self.folds.values() {
            for (&start, &(stop, ref cell)) in &fold.cells {
                if let Some(position) = cell.writer {
                    push_span(&mut spans, position, start, stop);
                }
                for &position in cell.readers.values() {
                    push_span(&mut spans, position, start, stop);
                }
            }
        }
        let mut accesses: Vec<FrontierAccess> = spans
            .into_iter()
            .map(|(position, spans)| {
                let mut entry = self.accesses[position].clone();
                entry.spans = spans;
                entry
            })
            .collect();
        accesses.sort_by_key(|entry| (entry.sequence, entry.index));
        frontier.accesses = accesses;
        frontier
    }
}

fn push_span(spans: &mut BTreeMap<usize, Vec<(u64, u64)>>, position: usize, start: u64, stop: u64) {
    let covered = spans.entry(position).or_default();
    match covered.last_mut() {
        Some(last) if last.1 == start => last.1 = stop,
        _ => covered.push((start, stop)),
    }
}

pub(crate) fn collect(capture: &Capture, frame: u32) -> Result<Frontier, crate::Error> {
    if frame == 0 {
        return Ok(Frontier::default());
    }
    let stamp = (
        capture.frame_ops.len(),
        capture.objects.len(),
        capture.recordings.len(),
        capture.queues.len(),
    );
    let mut cache = capture.frontier_cache_lock();
    let reset = match cache.as_ref() {
        Some((cached, state)) => *cached != stamp || frame < state.advanced,
        None => true,
    };
    if reset {
        *cache = Some((stamp, FrontierState::new(capture)));
    }
    let (_, state) = cache.as_mut().expect("frontier cache was just populated");
    state.advance(capture, frame)?;
    Ok(state.snapshot(capture, frame))
}

fn convert_event(
    capture: &Capture,
    event: &Event,
    position: usize,
    latest_event: &mut BTreeMap<ObjectId, FrontierEvent>,
    halves: &mut Vec<ReleaseHalf>,
    accesses: &mut Vec<FrontierAccess>,
) {
    for edge in &event.edges {
        if edge.resource.is_none() {
            continue;
        }
        let mut spans = space_of(capture, edge.resource).intervals(edge.span);
        spans.sort_unstable();
        spans.dedup();
        if spans.is_empty() {
            continue;
        }
        accesses.push(FrontierAccess {
            resource: edge.resource,
            queue: event.queue,
            sequence: event.submission,
            index: position as i64,
            spans,
            stage: access::expand_stage_mask(edge.detail.stage),
            reads: access::expand_access_mask(edge.detail.reads),
            writes: access::expand_access_mask(edge.detail.writes),
            write: edge.access.writes(),
        });
    }
    for point in &event.syncs {
        let Some(transfer) = point.ownership else {
            continue;
        };
        if point.resource.is_none() {
            continue;
        }
        let mut spans = space_of(capture, point.resource).intervals(point.span);
        spans.sort_unstable();
        spans.dedup();
        if spans.is_empty() {
            continue;
        }
        halves.push(ReleaseHalf {
            resource: point.resource,
            queue: event.queue,
            submission: event.submission,
            spans,
            source_family: transfer.source_family,
            destination_family: transfer.destination_family,
        });
    }
    if let Some(device_event) = &event.device_event {
        match device_event {
            DeviceEvent::Set {
                event: target,
                stage,
            } => {
                latest_event.insert(
                    *target,
                    FrontierEvent::DeviceSet {
                        event: *target,
                        queue: event.queue,
                        submission: event.submission,
                        stage: *stage,
                    },
                );
            }
            DeviceEvent::Reset { event: target, .. } => {
                latest_event.insert(
                    *target,
                    FrontierEvent::DeviceReset {
                        event: *target,
                        queue: event.queue,
                        submission: event.submission,
                    },
                );
            }
            DeviceEvent::HostSet { event: target } => {
                latest_event.insert(
                    *target,
                    FrontierEvent::HostSet {
                        event: *target,
                        submission: event.submission,
                    },
                );
            }
            DeviceEvent::HostReset { event: target } => {
                latest_event.insert(
                    *target,
                    FrontierEvent::HostReset {
                        event: *target,
                        submission: event.submission,
                    },
                );
            }
            DeviceEvent::Wait { .. } | DeviceEvent::HostWait { .. } => {}
        }
    }
}

fn consume(
    pending: &mut BTreeMap<ObjectId, VecDeque<FrontierSignal>>,
    semaphore: ObjectId,
    timeline: &BTreeSet<ObjectId>,
) {
    if timeline.contains(&semaphore) {
        return;
    }
    let Some(queue) = pending.get_mut(&semaphore) else {
        return;
    };
    queue.pop_front();
    if queue.is_empty() {
        pending.remove(&semaphore);
    }
}
