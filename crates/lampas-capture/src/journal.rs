use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock, RwLock};

use lampas_core::ObjectId;

struct PendingSubmission {
    queue: u32,
    ranges: Vec<(ObjectId, u64, u64)>,
}

#[derive(Default)]
pub struct WriteJournal {
    pending: BTreeMap<u64, PendingSubmission>,
    fences: BTreeMap<ObjectId, Vec<u64>>,
    signals: BTreeMap<(ObjectId, u64), Vec<u64>>,
}

impl WriteJournal {
    fn record(&mut self, sequence: u64, queue: u32, ranges: Vec<(ObjectId, u64, u64)>) {
        self.pending
            .insert(sequence, PendingSubmission { queue, ranges });
    }

    fn associate_fence(&mut self, fence: ObjectId, sequences: &[u64]) {
        if fence.is_none() || sequences.is_empty() {
            return;
        }
        self.fences
            .entry(fence)
            .or_default()
            .extend(sequences.iter().copied());
    }

    fn associate_signal(&mut self, semaphore: ObjectId, value: u64, sequence: u64) {
        if semaphore.is_none() || value == 0 {
            return;
        }
        self.signals
            .entry((semaphore, value))
            .or_default()
            .push(sequence);
    }

    fn retire_fence(&mut self, fence: ObjectId) {
        let Some(ordinals) = self.fences.remove(&fence) else {
            return;
        };
        for ordinal in ordinals {
            self.pending.remove(&ordinal);
        }
    }

    fn retire_signal(&mut self, semaphore: ObjectId, value: u64) {
        let reached: Vec<(ObjectId, u64)> = self
            .signals
            .range((semaphore, 0)..=(semaphore, value))
            .map(|(key, _)| *key)
            .collect();
        for key in reached {
            if let Some(ordinals) = self.signals.remove(&key) {
                for ordinal in ordinals {
                    self.pending.remove(&ordinal);
                }
            }
        }
    }

    fn retire_queue(&mut self, queue: u32) {
        self.pending.retain(|_, pending| pending.queue != queue);
    }

    fn flatten(&self) -> Vec<(ObjectId, u64, u64)> {
        let mut ranges = Vec::new();
        for pending in self.pending.values() {
            ranges.extend(pending.ranges.iter().copied());
        }
        ranges
    }
}

fn journal() -> &'static RwLock<WriteJournal> {
    static JOURNAL: OnceLock<RwLock<WriteJournal>> = OnceLock::new();
    JOURNAL.get_or_init(|| RwLock::new(WriteJournal::default()))
}

fn write() -> std::sync::RwLockWriteGuard<'static, WriteJournal> {
    journal()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub fn record_submission(sequence: u64, queue: u32, ranges: Vec<(ObjectId, u64, u64)>) {
    write().record(sequence, queue, ranges);
}

pub fn associate_fence(fence: ObjectId, sequences: &[u64]) {
    write().associate_fence(fence, sequences);
}

pub fn associate_signal(semaphore: ObjectId, value: u64, sequence: u64) {
    write().associate_signal(semaphore, value, sequence);
}

pub fn retire_fence(fence: ObjectId) {
    write().retire_fence(fence);
}

pub fn retire_signal(semaphore: ObjectId, value: u64) {
    write().retire_signal(semaphore, value);
}

pub fn retire_queue(queue: u32) {
    write().retire_queue(queue);
}

pub type Snapshot = Arc<Vec<(ObjectId, u64, u64)>>;

pub fn snapshot() -> Snapshot {
    let ranges = journal()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .flatten();
    Arc::new(ranges)
}

pub fn uncovered(
    journal: &[(ObjectId, u64, u64)],
    memory: ObjectId,
    start: u64,
    end: u64,
) -> Vec<(u64, u64)> {
    if end <= start {
        return Vec::new();
    }
    let mut covered: Vec<(u64, u64)> = Vec::new();
    for (candidate, first, last) in journal {
        if *candidate != memory || *last <= start || end <= *first {
            continue;
        }
        covered.push(((*first).max(start), (*last).min(end)));
    }
    if covered.is_empty() {
        return vec![(start, end)];
    }
    covered.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(covered.len());
    for (first, last) in covered {
        match merged.last_mut() {
            Some((_, tail)) if first <= *tail => *tail = (*tail).max(last),
            _ => merged.push((first, last)),
        }
    }
    let mut exposed = Vec::new();
    let mut cursor = start;
    for (first, last) in merged {
        if first > cursor {
            exposed.push((cursor, first));
        }
        cursor = cursor.max(last);
    }
    if end > cursor {
        exposed.push((cursor, end));
    }
    exposed
}
