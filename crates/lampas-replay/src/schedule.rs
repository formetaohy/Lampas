use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{Object, SemaphoreSignal, SparseBind, Submission};

use crate::error::Error;

pub enum Operation<'a> {
    Submit(&'a Submission),
    SparseBind(&'a SparseBind),
}

impl Operation<'_> {
    pub fn sequence(&self) -> u64 {
        match self {
            Self::Submit(submission) => submission.sequence,
            Self::SparseBind(bind) => bind.sequence,
        }
    }

    fn waits(&self) -> &[SemaphoreSignal] {
        match self {
            Self::Submit(submission) => &submission.waits,
            Self::SparseBind(bind) => &bind.waits,
        }
    }

    fn signals(&self) -> &[SemaphoreSignal] {
        match self {
            Self::Submit(submission) => &submission.signals,
            Self::SparseBind(bind) => &bind.signals,
        }
    }
}

pub struct Plan {
    pub order: Vec<usize>,
    pub waits: Vec<Vec<SemaphoreSignal>>,
    pub external: Vec<Vec<(SemaphoreSignal, ExternalSource, u64)>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExternalSource {
    Acquired,
    Timeline,
    SignaledBeforeFrame,
}

struct Producer {
    operation: usize,
    value: u64,
}

pub fn plan(capture: &Capture, frame: u32, operations: &[Operation<'_>]) -> Result<Plan, Error> {
    let mut timeline: BTreeSet<ObjectId> = BTreeSet::new();
    for entry in capture.objects.iter() {
        if let Object::Semaphore(semaphore) = &entry.object
            && semaphore.timeline
        {
            timeline.insert(entry.id);
        }
    }
    let acquired: BTreeSet<ObjectId> = capture
        .frame_ops_for(frame)
        .filter_map(|operation| match operation {
            lampas_frame::FrameOp::Acquire(acquire) => acquire.semaphore,
            _ => None,
        })
        .collect();

    let mut producers: BTreeMap<ObjectId, Vec<Producer>> = BTreeMap::new();
    for (index, operation) in operations.iter().enumerate() {
        for signal in operation.signals() {
            producers
                .entry(signal.semaphore)
                .or_default()
                .push(Producer {
                    operation: index,
                    value: signal.value,
                });
        }
    }

    let mut dependencies: Vec<Vec<usize>> = vec![Vec::new(); operations.len()];
    let mut waits: Vec<Vec<SemaphoreSignal>> = vec![Vec::new(); operations.len()];
    let mut external: Vec<Vec<SemaphoreSignal>> = vec![Vec::new(); operations.len()];
    let mut consumed: BTreeMap<ObjectId, BTreeSet<usize>> = BTreeMap::new();
    for (index, operation) in operations.iter().enumerate() {
        for wait in operation.waits() {
            let producer = producers.get(&wait.semaphore).and_then(|candidates| {
                if timeline.contains(&wait.semaphore) {
                    candidates
                        .iter()
                        .filter(|candidate| {
                            candidate.operation != index && candidate.value >= wait.value
                        })
                        .min_by_key(|candidate| (candidate.value, candidate.operation))
                } else {
                    candidates
                        .iter()
                        .filter(|candidate| candidate.operation < index)
                        .filter(|candidate| {
                            !consumed
                                .get(&wait.semaphore)
                                .is_some_and(|used| used.contains(&candidate.operation))
                        })
                        .min_by_key(|candidate| candidate.operation)
                }
            });
            match producer {
                Some(producer) => {
                    if !timeline.contains(&wait.semaphore) {
                        consumed
                            .entry(wait.semaphore)
                            .or_default()
                            .insert(producer.operation);
                    }
                    waits[index].push(*wait);
                    if !dependencies[index].contains(&producer.operation) {
                        dependencies[index].push(producer.operation);
                    }
                }
                None => external[index].push(*wait),
            }
        }
    }

    Ok(Plan {
        order: topological(&dependencies)?,
        waits,
        external: external
            .into_iter()
            .zip(operations.iter())
            .map(|(entries, operation)| {
                entries
                    .into_iter()
                    .map(|wait| {
                        let source = if acquired.contains(&wait.semaphore) {
                            ExternalSource::Acquired
                        } else if timeline.contains(&wait.semaphore) {
                            ExternalSource::Timeline
                        } else {
                            ExternalSource::SignaledBeforeFrame
                        };
                        (wait, source, operation.sequence())
                    })
                    .collect()
            })
            .collect(),
    })
}

fn topological(dependencies: &[Vec<usize>]) -> Result<Vec<usize>, Error> {
    let count = dependencies.len();
    let mut remaining: Vec<usize> = dependencies.iter().map(Vec::len).collect();
    let mut consumers: Vec<Vec<usize>> = vec![Vec::new(); count];
    for (index, items) in dependencies.iter().enumerate() {
        for dependency in items {
            consumers[*dependency].push(index);
        }
    }
    let mut ready: BTreeSet<usize> = (0..count).filter(|index| remaining[*index] == 0).collect();
    let mut order = Vec::with_capacity(count);
    while let Some(index) = ready.pop_first() {
        order.push(index);
        for consumer in &consumers[index] {
            remaining[*consumer] -= 1;
            if remaining[*consumer] == 0 {
                ready.insert(*consumer);
            }
        }
    }
    if order.len() != count {
        return Err(Error::SubmissionCycle);
    }
    Ok(order)
}
