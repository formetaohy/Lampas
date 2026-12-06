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

    let mut dependencies: Vec<Vec<usize>> = vec![Vec::new(); submissions.len()];
    let mut waits: Vec<Vec<SemaphoreSignal>> = vec![Vec::new(); submissions.len()];
    let mut external: Vec<Vec<SemaphoreSignal>> = vec![Vec::new(); submissions.len()];
    let mut consumed: BTreeMap<ObjectId, BTreeSet<usize>> = BTreeMap::new();
    for (index, submission) in submissions.iter().enumerate() {
        for wait in &submission.waits {
            let producer = producers.get(&wait.semaphore).and_then(|candidates| {
                if timeline.contains(&wait.semaphore) {
                    candidates
                        .iter()
                        .filter(|candidate| {
                            candidate.submission != index && candidate.value >= wait.value
                        })
                        .min_by_key(|candidate| (candidate.value, candidate.submission))
                } else {
                    candidates
                        .iter()
                        .filter(|candidate| candidate.submission < index)
                        .filter(|candidate| {
                            !consumed
                                .get(&wait.semaphore)
                                .is_some_and(|used| used.contains(&candidate.submission))
                        })
                        .max_by_key(|candidate| candidate.submission)
                }
            });
            match producer {
                Some(producer) => {
                    if !timeline.contains(&wait.semaphore) {
                        consumed
                            .entry(wait.semaphore)
                            .or_default()
                            .insert(producer.submission);
                    }
                    waits[index].push(*wait);
                    if !dependencies[index].contains(&producer.submission) {
                        dependencies[index].push(producer.submission);
                    }
                }
                None => external[index].push(*wait),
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
