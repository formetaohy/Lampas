use crate::access;
use crate::capture::{Capture, FrameOp};
use crate::order::{
    Frontier, FrontierAccess, FrontierEvent, FrontierRelease, FrontierSignal, space_of,
};
use crate::span::ResourceSpan;
use lampas_core::ObjectId;
use lampas_model::vulkan::{Command, EventDependency, HostEventKind, Object};
use std::collections::{BTreeMap, BTreeSet};
struct ReleaseHalf {
    resource: ObjectId,
    queue: u32,
    submission: u64,
    spans: Vec<(u64, u64)>,
    source_family: u32,
    destination_family: u32,
}
pub(crate) fn collect(capture: &Capture, frame: u32) -> Frontier {
    let mut frontier = Frontier::default();
    if frame == 0 {
        return frontier;
    }
    let mut pending: BTreeMap<ObjectId, Vec<FrontierSignal>> = BTreeMap::new();
    let mut latest_event: BTreeMap<ObjectId, FrontierEvent> = BTreeMap::new();
    let mut halves: Vec<ReleaseHalf> = Vec::new();
    let mut accesses: Vec<FrontierAccess> = Vec::new();
    let mut ordinal: i64 = -1;
    let families: BTreeMap<u32, u32> = capture
        .queues
        .values()
        .map(|info| (info.id, info.family))
        .collect();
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
        match operation {
            FrameOp::Submit(submission) => {
                for wait in &submission.waits {
                    consume(&mut pending, wait.semaphore, &timeline);
                }
                for signal in &submission.signals {
                    pending
                        .entry(signal.semaphore)
                        .or_default()
                        .push(FrontierSignal {
                            semaphore: signal.semaphore,
                            sequence: submission.sequence,
                            value: signal.value,
                            queue: Some(submission.queue),
                        });
                }
                for recording in &submission.command_buffers {
                    if let Ok(stream) = capture.command_stream(recording.recording) {
                        scan_recording(
                            capture,
                            submission.queue,
                            submission.sequence,
                            stream,
                            &mut halves,
                            &mut latest_event,
                            &mut accesses,
                            &mut ordinal,
                            0,
                        );
                    }
                }
            }
            FrameOp::Acquire(acquire) => {
                if let Some(semaphore) = acquire.semaphore {
                    pending.entry(semaphore).or_default().push(FrontierSignal {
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
                    pending.entry(*semaphore).or_default().push(FrontierSignal {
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
                HostEventKind::Event { event: target, set } => match set {
                    true => {
                        latest_event.insert(
                            *target,
                            FrontierEvent::HostSet {
                                event: *target,
                                submission: event.sequence,
                            },
                        );
                    }
                    false => {
                        latest_event.insert(
                            *target,
                            FrontierEvent::HostReset {
                                event: *target,
                                submission: event.sequence,
                            },
                        );
                    }
                },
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
                        .push(FrontierSignal {
                            semaphore: signal.semaphore,
                            sequence: bind.sequence,
                            value: signal.value,
                            queue: Some(bind.queue),
                        });
                }
            }
            FrameOp::HostWrite(write) => {
                ordinal -= 1;
                let span = ResourceSpan::bytes(write.offset, write.data.len() as u64);
                let mut spans = space_of(capture, write.resource).intervals(span);
                spans.sort_unstable();
                spans.dedup();
                if !spans.is_empty() {
                    accesses.push(FrontierAccess {
                        resource: write.resource,
                        queue: crate::frame::HOST_QUEUE,
                        sequence: write.sequence,
                        index: ordinal,
                        spans,
                        stage: access::expand_stage_mask(access::HOST_WRITE_DETAIL.stage),
                        reads: access::expand_access_mask(access::HOST_WRITE_DETAIL.reads),
                        writes: access::expand_access_mask(access::HOST_WRITE_DETAIL.writes),
                    });
                }
            }
            FrameOp::EventStates(_) | FrameOp::HostImage(_) | FrameOp::QueryPoolReset(_) => {}
        }
    }
    frontier.events = latest_event.into_values().collect();
    let mut signals: Vec<FrontierSignal> = pending.into_values().flatten().collect();
    signals.sort_by_key(|signal| signal.sequence);
    frontier.signals = signals;
    let mut latest: BTreeMap<(ObjectId, u32, u32), ReleaseHalf> = BTreeMap::new();
    for half in halves {
        if families.get(&half.queue).copied() != Some(half.source_family) {
            continue;
        }
        let key = (half.resource, half.source_family, half.destination_family);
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
    accesses.sort_by_key(|entry| (entry.sequence, entry.index));
    frontier.accesses = fold_accesses(capture, accesses);
    frontier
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
        let mut cells: BTreeMap<u64, (u64, Option<usize>)> = BTreeMap::new();
        cells.insert(0, (length, None));
        for &position in positions {
            for &(start, end) in &accesses[position].spans {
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
                        .map(|(key, value)| (*key, *value))
                    else {
                        continue;
                    };
                    if boundary >= stop {
                        continue;
                    }
                    cells.insert(key, (boundary, owner));
                    cells.insert(boundary, (stop, owner));
                }
                for (_, entry) in cells.range_mut(start..end) {
                    entry.1 = Some(position);
                }
            }
        }
        let mut covered: Vec<(u64, u64, usize)> = Vec::new();
        for (&start, &(stop, owner)) in &cells {
            if let Some(position) = owner {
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
    pending: &mut BTreeMap<ObjectId, Vec<FrontierSignal>>,
    semaphore: ObjectId,
    timeline: &BTreeSet<ObjectId>,
) {
    if timeline.contains(&semaphore) {
        return;
    }
    let Some(queue) = pending.get_mut(&semaphore) else {
        return;
    };
    if queue.is_empty() {
        return;
    }
    queue.remove(0);
    if queue.is_empty() {
        pending.remove(&semaphore);
    }
}
fn scan_recording(
    capture: &Capture,
    queue: u32,
    submission: u64,
    stream: crate::stream::CommandStream,
    halves: &mut Vec<ReleaseHalf>,
    latest_event: &mut BTreeMap<ObjectId, FrontierEvent>,
    accesses: &mut Vec<FrontierAccess>,
    ordinal: &mut i64,
    depth: u32,
) {
    for command in stream {
        let Ok(command) = command else {
            continue;
        };
        match &command {
            Command::Barrier {
                buffer_barriers,
                image_barriers,
                ..
            } => {
                for barrier in buffer_barriers {
                    if let Some(buffer) = barrier.buffer
                        && !buffer.is_none()
                        && let Some(transfer) = ownership_of(
                            barrier.source_queue_family,
                            barrier.destination_queue_family,
                        )
                    {
                        halves.push(ReleaseHalf {
                            resource: buffer,
                            queue,
                            submission,
                            spans: buffer_intervals(
                                capture,
                                buffer,
                                barrier.offset,
                                Some(barrier.size),
                            ),
                            source_family: transfer.0,
                            destination_family: transfer.1,
                        });
                    }
                }
                for barrier in image_barriers {
                    if let Some(image) = barrier.image
                        && !image.is_none()
                        && let Some(transfer) = ownership_of(
                            barrier.source_queue_family,
                            barrier.destination_queue_family,
                        )
                    {
                        halves.push(ReleaseHalf {
                            resource: image,
                            queue,
                            submission,
                            spans: image_intervals(capture, image, Some(barrier.range)),
                            source_family: transfer.0,
                            destination_family: transfer.1,
                        });
                    }
                }
            }
            Command::FillBuffer {
                buffer,
                offset,
                size,
                ..
            } => {
                *ordinal -= 1;
                let mut spans = buffer_intervals(capture, *buffer, *offset, Some(*size));
                spans.sort_unstable();
                spans.dedup();
                if !spans.is_empty() && !buffer.is_none() {
                    accesses.push(FrontierAccess {
                        resource: *buffer,
                        queue,
                        sequence: submission,
                        index: *ordinal,
                        spans,
                        stage: access::expand_stage_mask(access::TRANSFER_WRITE_DETAIL.stage),
                        reads: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.reads),
                        writes: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.writes),
                    });
                }
            }
            Command::CopyBuffer {
                source,
                destination,
                regions,
            } => {
                for region in regions {
                    *ordinal -= 1;
                    let mut read_spans =
                        buffer_intervals(capture, *source, region.source_offset, Some(region.size));
                    read_spans.sort_unstable();
                    read_spans.dedup();
                    if !read_spans.is_empty() && !source.is_none() {
                        accesses.push(FrontierAccess {
                            resource: *source,
                            queue,
                            sequence: submission,
                            index: *ordinal,
                            spans: read_spans,
                            stage: access::expand_stage_mask(access::TRANSFER_READ_DETAIL.stage),
                            reads: access::expand_access_mask(access::TRANSFER_READ_DETAIL.reads),
                            writes: access::expand_access_mask(access::TRANSFER_READ_DETAIL.writes),
                        });
                    }
                    let mut write_spans = buffer_intervals(
                        capture,
                        *destination,
                        region.destination_offset,
                        Some(region.size),
                    );
                    write_spans.sort_unstable();
                    write_spans.dedup();
                    if !write_spans.is_empty() && !destination.is_none() {
                        accesses.push(FrontierAccess {
                            resource: *destination,
                            queue,
                            sequence: submission,
                            index: *ordinal,
                            spans: write_spans,
                            stage: access::expand_stage_mask(access::TRANSFER_WRITE_DETAIL.stage),
                            reads: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.reads),
                            writes: access::expand_access_mask(
                                access::TRANSFER_WRITE_DETAIL.writes,
                            ),
                        });
                    }
                }
            }
            Command::WaitEvents { dependencies, .. } => {
                for dependency in dependencies {
                    scan_dependency(capture, queue, submission, dependency, halves);
                }
            }
            Command::SetEvent {
                event, dependency, ..
            } => {
                let stage = dependency.source_stage
                    | dependency
                        .memory_barriers
                        .iter()
                        .fold(0u64, |stages, barrier| stages | barrier.source_stage)
                    | dependency
                        .buffer_barriers
                        .iter()
                        .fold(0u64, |stages, barrier| stages | barrier.source_stage)
                    | dependency
                        .image_barriers
                        .iter()
                        .fold(0u64, |stages, barrier| stages | barrier.source_stage);
                latest_event.insert(
                    *event,
                    FrontierEvent::DeviceSet {
                        event: *event,
                        queue,
                        submission,
                        stage,
                    },
                );
            }
            Command::ResetEvent { event, .. } => {
                latest_event.insert(
                    *event,
                    FrontierEvent::DeviceReset {
                        event: *event,
                        queue,
                        submission,
                    },
                );
            }
            Command::CopyMemory { regions } => {
                for region in regions {
                    *ordinal -= 1;
                    let source = region.source.buffer;
                    let destination = region.destination.buffer;
                    let mut read_spans = buffer_intervals(
                        capture,
                        source,
                        region.source.offset,
                        Some(region.source_size),
                    );
                    read_spans.sort_unstable();
                    read_spans.dedup();
                    if !read_spans.is_empty() && !source.is_none() {
                        accesses.push(FrontierAccess {
                            resource: source,
                            queue,
                            sequence: submission,
                            index: *ordinal,
                            spans: read_spans,
                            stage: access::expand_stage_mask(access::TRANSFER_READ_DETAIL.stage),
                            reads: access::expand_access_mask(access::TRANSFER_READ_DETAIL.reads),
                            writes: access::expand_access_mask(access::TRANSFER_READ_DETAIL.writes),
                        });
                    }
                    let mut write_spans = buffer_intervals(
                        capture,
                        destination,
                        region.destination.offset,
                        Some(region.source_size.min(region.destination_size)),
                    );
                    write_spans.sort_unstable();
                    write_spans.dedup();
                    if !write_spans.is_empty() && !destination.is_none() {
                        accesses.push(FrontierAccess {
                            resource: destination,
                            queue,
                            sequence: submission,
                            index: *ordinal,
                            spans: write_spans,
                            stage: access::expand_stage_mask(access::TRANSFER_WRITE_DETAIL.stage),
                            reads: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.reads),
                            writes: access::expand_access_mask(
                                access::TRANSFER_WRITE_DETAIL.writes,
                            ),
                        });
                    }
                }
            }
            Command::FillMemory {
                destination, size, ..
            } => {
                *ordinal -= 1;
                let buffer = destination.buffer;
                let mut spans = buffer_intervals(capture, buffer, destination.offset, Some(*size));
                spans.sort_unstable();
                spans.dedup();
                if !spans.is_empty() && !buffer.is_none() {
                    accesses.push(FrontierAccess {
                        resource: buffer,
                        queue,
                        sequence: submission,
                        index: *ordinal,
                        spans,
                        stage: access::expand_stage_mask(access::TRANSFER_WRITE_DETAIL.stage),
                        reads: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.reads),
                        writes: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.writes),
                    });
                }
            }
            Command::UpdateMemory { destination, data } => {
                *ordinal -= 1;
                let buffer = destination.buffer;
                let mut spans =
                    buffer_intervals(capture, buffer, destination.offset, Some(data.len() as u64));
                spans.sort_unstable();
                spans.dedup();
                if !spans.is_empty() && !buffer.is_none() {
                    accesses.push(FrontierAccess {
                        resource: buffer,
                        queue,
                        sequence: submission,
                        index: *ordinal,
                        spans,
                        stage: access::expand_stage_mask(access::TRANSFER_WRITE_DETAIL.stage),
                        reads: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.reads),
                        writes: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.writes),
                    });
                }
            }
            Command::CopyQueryPoolResultsMemory {
                destination,
                stride,
                count,
                ..
            } => {
                *ordinal -= 1;
                let buffer = destination.buffer;
                let size = u64::from(*count).saturating_mul(*stride);
                let mut spans = buffer_intervals(capture, buffer, destination.offset, Some(size));
                spans.sort_unstable();
                spans.dedup();
                if !spans.is_empty() && !buffer.is_none() {
                    accesses.push(FrontierAccess {
                        resource: buffer,
                        queue,
                        sequence: submission,
                        index: *ordinal,
                        spans,
                        stage: access::expand_stage_mask(access::TRANSFER_WRITE_DETAIL.stage),
                        reads: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.reads),
                        writes: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.writes),
                    });
                }
            }
            Command::WriteMemoryMarker { destination, .. } => {
                *ordinal -= 1;
                let buffer = destination.buffer;
                let mut spans = buffer_intervals(capture, buffer, destination.offset, Some(4));
                spans.sort_unstable();
                spans.dedup();
                if !spans.is_empty() && !buffer.is_none() {
                    accesses.push(FrontierAccess {
                        resource: buffer,
                        queue,
                        sequence: submission,
                        index: *ordinal,
                        spans,
                        stage: access::expand_stage_mask(access::TRANSFER_WRITE_DETAIL.stage),
                        reads: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.reads),
                        writes: access::expand_access_mask(access::TRANSFER_WRITE_DETAIL.writes),
                    });
                }
            }
            Command::CopyMemoryImage { .. } => {
                *ordinal -= 1;
            }
            Command::ExecuteCommands { command_buffers } => {
                if depth >= 8 {
                    continue;
                }
                for recording in command_buffers {
                    if let Ok(child) = capture.command_stream(recording.recording) {
                        scan_recording(
                            capture,
                            queue,
                            submission,
                            child,
                            halves,
                            latest_event,
                            accesses,
                            ordinal,
                            depth + 1,
                        );
                    }
                }
            }
            _ => {}
        }
    }
}
fn scan_dependency(
    capture: &Capture,
    queue: u32,
    submission: u64,
    dependency: &EventDependency,
    halves: &mut Vec<ReleaseHalf>,
) {
    for barrier in &dependency.buffer_barriers {
        if let Some(buffer) = barrier.buffer
            && !buffer.is_none()
            && let Some(transfer) = ownership_of(
                barrier.source_queue_family,
                barrier.destination_queue_family,
            )
        {
            halves.push(ReleaseHalf {
                resource: buffer,
                queue,
                submission,
                spans: buffer_intervals(capture, buffer, barrier.offset, Some(barrier.size)),
                source_family: transfer.0,
                destination_family: transfer.1,
            });
        }
    }
    for barrier in &dependency.image_barriers {
        if let Some(image) = barrier.image
            && !image.is_none()
            && let Some(transfer) = ownership_of(
                barrier.source_queue_family,
                barrier.destination_queue_family,
            )
        {
            halves.push(ReleaseHalf {
                resource: image,
                queue,
                submission,
                spans: image_intervals(capture, image, Some(barrier.range)),
                source_family: transfer.0,
                destination_family: transfer.1,
            });
        }
    }
}
fn ownership_of(source: u32, destination: u32) -> Option<(u32, u32)> {
    const IGNORED: u32 = u32::MAX;
    if source == IGNORED
        || destination == IGNORED
        || source == destination
        || source == u32::MAX - 1
        || destination == u32::MAX - 1
        || source == u32::MAX - 2
        || destination == u32::MAX - 2
    {
        return None;
    }
    Some((source, destination))
}
fn buffer_intervals(
    capture: &Capture,
    buffer: ObjectId,
    offset: u64,
    size: Option<u64>,
) -> Vec<(u64, u64)> {
    let span = buffer_span_of(capture, buffer, offset, size);
    let mut intervals = space_of(capture, buffer).intervals(span);
    intervals.sort_unstable();
    intervals.dedup();
    intervals
}
fn image_intervals(
    capture: &Capture,
    image: ObjectId,
    range: Option<lampas_model::vulkan::SubresourceRange>,
) -> Vec<(u64, u64)> {
    let span = image_span_of(capture, image, range);
    let mut intervals = space_of(capture, image).intervals(span);
    intervals.sort_unstable();
    intervals.dedup();
    intervals
}
fn buffer_span_of(
    capture: &Capture,
    buffer: ObjectId,
    offset: u64,
    size: Option<u64>,
) -> ResourceSpan {
    match capture.objects.get(buffer).map(|entry| &entry.object) {
        Some(Object::Buffer(record)) => {
            let offset = offset.min(record.size);
            let available = record.size.saturating_sub(offset);
            ResourceSpan::bytes(offset, size.unwrap_or(available).min(available))
        }
        _ => ResourceSpan::Whole,
    }
}
fn image_span_of(
    capture: &Capture,
    image: ObjectId,
    range: Option<lampas_model::vulkan::SubresourceRange>,
) -> ResourceSpan {
    let Some(range) = range else {
        return ResourceSpan::Whole;
    };
    match capture.image_levels(image) {
        Some((mip_levels, array_layers)) => {
            ResourceSpan::subresource(range.normalized(mip_levels, array_layers))
        }
        None => ResourceSpan::Whole,
    }
}
