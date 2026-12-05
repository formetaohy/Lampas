use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{Object, SemaphoreSignal, Submission};

use crate::error::Error;

pub struct Plan {
    pub order: Vec<usize>,
    pub waits: Vec<Vec<SemaphoreSignal>>,
    pub external: Vec<Vec<SemaphoreSignal>>,
}

struct Producer {
    submission: usize,
    value: u64,
}

pub fn plan(capture: &Capture, submissions: &[&Submission]) -> Result<Plan, Error> {
    let mut timeline: BTreeSet<ObjectId> = BTreeSet::new();
    for entry in capture.objects.iter() {
        if let Object::Semaphore(semaphore) = &entry.object
            && semaphore.timeline
        {
            timeline.insert(entry.id);
        }
    }

    let mut producers: BTreeMap<ObjectId, Vec<Producer>> = BTreeMap::new();
    for (index, submission) in submissions.iter().enumerate() {
        for signal in &submission.signals {
            producers
                .entry(signal.semaphore)
                .or_default()
                .push(Producer {
                    submission: index,
                    value: signal.value,
                });
        }
    }

    let mut captured: BTreeSet<ObjectId> = BTreeSet::new();
    for acquire in capture.acquires() {
        if let Some(semaphore) = acquire.semaphore {
            captured.insert(semaphore);
        }
    }
    for present in capture.presents() {
        for wait in &present.waits {
            captured.insert(wait.semaphore);
        }
    }

    let mut dependencies: Vec<Vec<usize>> = vec![Vec::new(); submissions.len()];
    let mut waits: Vec<Vec<SemaphoreSignal>> = vec![Vec::new(); submissions.len()];
    let mut external: Vec<Vec<SemaphoreSignal>> = vec![Vec::new(); submissions.len()];
    for (index, submission) in submissions.iter().enumerate() {
        for wait in &submission.waits {
            let candidates = producers.get(&wait.semaphore);
            let producer = match candidates {
                Some(candidates) if timeline.contains(&wait.semaphore) => candidates
                    .iter()
                    .filter(|candidate| candidate.value >= wait.value)
                    .min_by_key(|candidate| candidate.value),
                Some(candidates) => candidates
                    .iter()
                    .rev()
                    .find(|candidate| candidate.submission <= index)
                    .or_else(|| candidates.last()),
                None => None,
            };
            match producer {
                Some(producer) => {
                    waits[index].push(*wait);
                    if producer.submission != index
                        && !dependencies[index].contains(&producer.submission)
                    {
                        dependencies[index].push(producer.submission);
                    }
                }
                None if captured.contains(&wait.semaphore) => external[index].push(*wait),
                None => {
                    return Err(Error::MissingSemaphoreProducer {
                        semaphore: wait.semaphore.raw(),
                        sequence: submission.sequence,
                    });
                }
            }
        }
    }

    Ok(Plan {
        order: topological(&dependencies)?,
        waits,
        external,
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
    let mut ready: Vec<usize> = (0..count)
        .filter(|index| remaining[*index] == 0)
        .rev()
        .collect();
    let mut order = Vec::with_capacity(count);
    while let Some(index) = ready.pop() {
        order.push(index);
        for consumer in consumers[index].iter().rev() {
            remaining[*consumer] -= 1;
            if remaining[*consumer] == 0 {
                ready.push(*consumer);
            }
        }
    }
    if order.len() != count {
        return Err(Error::SubmissionCycle);
    }
    Ok(order)
}
