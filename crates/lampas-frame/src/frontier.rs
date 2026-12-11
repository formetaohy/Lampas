use crate::access;
use crate::capture::{Capture, FrameOp};
use crate::frame::{DeviceEvent, Event, Frame};
use crate::order::{
    Frontier, FrontierAccess, FrontierEvent, FrontierRelease, FrontierSignal, space_of,
};
use lampas_core::ObjectId;
use lampas_model::vulkan::{HostEventKind, Object};
use std::collections::{BTreeMap, BTreeSet};

struct ReleaseHalf {
    resource: ObjectId,
    queue: u32,
    submission: u64,
    spans: Vec<(u64, u64)>,
    source_family: u32,
    destination_family: u32,
}

pub(crate) fn collect(capture: &Capture, frame: u32) -> Result<Frontier, crate::Error> {
    let mut frontier = Frontier::default();
    if frame == 0 {
        return Ok(frontier);
    }
    let mut pending: BTreeMap<ObjectId, std::collections::VecDeque<FrontierSignal>> =
        BTreeMap::new();
    let mut waits: BTreeMap<ObjectId, Vec<u64>> = BTreeMap::new();
    for operation in &capture.frame_ops {
        if operation.frame_index() != frame {
            continue;
        }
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
    let mut history_frames: BTreeSet<u32> = BTreeSet::new();
    let timeline: BTreeSet<ObjectId> = capture
        .objects
        .iter()
        .filter_map(|entry| match &entry.object {
            Object::Semaphore(semaphore) if semaphore.timeline => Some(entry.id),
            _ => None,
        })
        .collect();
    for operation in &capture.frame_ops {
        if operation.frame_index() >= frame {
            continue;
        }
        history_frames.insert(operation.frame_index());
        match operation {
            FrameOp::Submit(submission) => {
                for wait in &submission.waits {
                    consume(&mut pending, wait.semaphore, &timeline);
                }
                for signal in &submission.signals {
                    pending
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
                    pending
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
                    consume(&mut pending, wait.semaphore, &timeline);
                }
            }
            FrameOp::HostEvent(event) => match &event.kind {
                HostEventKind::SemaphoreSignal { semaphore, value } => {
                    pending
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
                        consume(&mut pending, *semaphore, &timeline);
                    }
                }
                _ => {}
            },
            FrameOp::SparseBind(bind) => {
                for wait in &bind.waits {
                    consume(&mut pending, wait.semaphore, &timeline);
                }
                for signal in &bind.signals {
                    pending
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
    let history = collect_history(capture, &history_frames)?;
    frontier.events = history.events;
    let mut signals: Vec<FrontierSignal> = Vec::new();
    for (semaphore, queue) in pending {
        if timeline.contains(&semaphore) {
            let Some(thresholds) = waits.get(&semaphore) else {
                continue;
            };
            let list: Vec<FrontierSignal> = queue.into_iter().collect();
            let distinct: BTreeSet<u64> = thresholds.iter().copied().collect();
            let mut kept: Vec<usize> = Vec::new();
            for threshold in distinct {
                let earliest = list
                    .iter()
                    .enumerate()
                    .filter(|(_, signal)| signal.value >= threshold)
                    .min_by_key(|(_, signal)| signal.sequence)
                    .map(|(position, _)| position);
                let latest = list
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
            signals.extend(kept.into_iter().map(|position| list[position].clone()));
        } else if waits.contains_key(&semaphore) {
            signals.extend(queue);
        }
    }
    signals.sort_by_key(|signal| signal.sequence);
    frontier.signals = signals;
    let families: BTreeMap<u32, u32> = capture
        .queues
        .values()
        .map(|info| (info.id, info.family))
        .collect();
    let mut latest: BTreeMap<ReleaseKey, ReleaseHalf> = BTreeMap::new();
    for half in history.halves {
        if families.get(&half.queue).copied() != Some(half.source_family) {
            continue;
        }
        let key = (
            half.resource,
            half.source_family,
            half.destination_family,
            half.queue,
            half.spans.clone(),
        );
        match latest.get(&key) {
            Some(existing) if existing.submission > half.submission => {}
            _ => {
                latest.insert(key, half);
            }
        }
    }
    frontier.releases = latest
        .into_values()
        .map(|half| FrontierRelease {
            resource: half.resource,
            queue: half.queue,
            submission: half.submission,
            spans: half.spans,
            source_family: half.source_family,
            destination_family: half.destination_family,
        })
        .collect();
    let mut accesses = history.accesses;
    accesses.sort_by_key(|entry| (entry.sequence, entry.index));
    frontier.accesses = fold_accesses(capture, accesses);
    Ok(frontier)
}

type ReleaseKey = (ObjectId, u32, u32, u32, Vec<(u64, u64)>);

struct CollectedHistory {
    events: Vec<FrontierEvent>,
    halves: Vec<ReleaseHalf>,
    accesses: Vec<FrontierAccess>,
}

fn collect_history(
    capture: &Capture,
    history_frames: &BTreeSet<u32>,
) -> Result<CollectedHistory, crate::Error> {
    let mut latest_event: BTreeMap<ObjectId, FrontierEvent> = BTreeMap::new();
    let mut halves: Vec<ReleaseHalf> = Vec::new();
    let mut accesses: Vec<FrontierAccess> = Vec::new();
    for &previous in history_frames {
        let events = Frame::walk_events(capture, previous)?;
        for (position, event) in events.iter().enumerate() {
            convert_event(
                capture,
                event,
                position,
                &mut latest_event,
                &mut halves,
                &mut accesses,
            );
        }
    }
    Ok(CollectedHistory {
        events: latest_event.into_values().collect(),
        halves,
        accesses,
    })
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

#[derive(Clone, Default)]
struct FoldCell {
    writer: Option<usize>,
    readers: BTreeMap<u32, usize>,
}

fn fold_accesses(capture: &Capture, accesses: Vec<FrontierAccess>) -> Vec<FrontierAccess> {
    let mut resources: BTreeMap<ObjectId, Vec<usize>> = BTreeMap::new();
    for (position, entry) in accesses.iter().enumerate() {
        resources.entry(entry.resource).or_default().push(position);
    }
    let mut spans: Vec<Vec<(u64, u64)>> = vec![Vec::new(); accesses.len()];
    for positions in resources.values() {
        let resource = accesses[positions[0]].resource;
        let length = space_of(capture, resource).len();
        let mut cells: BTreeMap<u64, (u64, FoldCell)> = BTreeMap::new();
        cells.insert(0, (length, FoldCell::default()));
        for &position in positions {
            let access = &accesses[position];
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
        }
        let mut covered: Vec<(u64, u64, usize)> = Vec::new();
        for (&start, &(stop, ref cell)) in &cells {
            if let Some(position) = cell.writer {
                covered.push((start, stop, position));
            }
            for &position in cell.readers.values() {
                covered.push((start, stop, position));
            }
        }
        for (start, stop, position) in covered {
            match spans[position].last_mut() {
                Some(last) if last.1 == start => last.1 = stop,
                _ => spans[position].push((start, stop)),
            }
        }
    }
    accesses
        .into_iter()
        .enumerate()
        .filter_map(|(position, mut entry)| {
            if spans[position].is_empty() {
                return None;
            }
            entry.spans = std::mem::take(&mut spans[position]);
            Some(entry)
        })
        .collect()
}

fn consume(
    pending: &mut BTreeMap<ObjectId, std::collections::VecDeque<FrontierSignal>>,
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
