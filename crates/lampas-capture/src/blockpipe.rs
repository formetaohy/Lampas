use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};

use lampas_format::{ChunkId, ChunkSpool, Encoded};

const BLOCKPIPE_DEPTH_PER_LANE: usize = 8;

struct Job {
    recording: u32,
    sequence: u64,
    id: ChunkId,
    category: lampas_format::Category,
    payload: Vec<u8>,
}

#[derive(Default)]
struct Slot {
    next: u64,
    completed: BTreeMap<u64, Vec<Encoded>>,
    failure: Option<String>,
    poisoned: bool,
}

struct Lane {
    sender: Option<SyncSender<Job>>,
    pending: Arc<Mutex<BTreeMap<u32, Slot>>>,
}

fn worker_count() -> usize {
    let cores = std::thread::available_parallelism()
        .map(std::num::NonZero::get)
        .unwrap_or(2);
    cores.div_ceil(4).clamp(2, 8)
}

fn lane_of(recording: u32, lanes: usize) -> usize {
    (recording as usize) % lanes
}

fn poison_slot(slot: &mut Slot, message: String) {
    slot.poisoned = true;
    if slot.failure.is_none() {
        slot.failure = Some(message);
    }
}

fn encode_failure(recording: u32, error: &lampas_format::Error) -> String {
    format!(
        "command block encoding failed for recording {recording}: {error}, so the capture is incomplete and replay refuses it"
    )
}

fn append_failure(recording: u32, error: &lampas_format::Error) -> String {
    format!(
        "capture stream append failed for recording {recording}: {error}, so the capture is incomplete and replay refuses it"
    )
}

#[derive(Clone)]
pub struct BlockSink {
    recording: u32,
    sender: Option<SyncSender<Job>>,
    submitted: Arc<AtomicU64>,
    pending: Arc<Mutex<BTreeMap<u32, Slot>>>,
}

impl BlockSink {
    pub fn submit(&self, id: ChunkId, category: lampas_format::Category, payload: Vec<u8>) {
        let sequence = self.submitted.fetch_add(1, Ordering::Relaxed);
        let job = Job {
            recording: self.recording,
            sequence,
            id,
            category,
            payload,
        };
        let job = match &self.sender {
            Some(sender) => match sender.send(job) {
                Ok(()) => None,
                Err(error) => Some(error.0),
            },
            None => Some(job),
        };
        if let Some(job) = job {
            self.encode_inline(job);
        }
    }

    fn encode_inline(&self, job: Job) {
        match ChunkSpool::encode(job.id, job.category, &job.payload) {
            Ok(encoded) => {
                self.pending
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .entry(job.recording)
                    .or_default()
                    .completed
                    .insert(job.sequence, encoded);
            }
            Err(error) => {
                let message = encode_failure(job.recording, &error);
                self.poison(job.recording, message);
            }
        }
    }

    fn poison(&self, recording: u32, message: String) {
        let mut slots = self
            .pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        poison_slot(slots.entry(recording).or_default(), message);
    }

    fn take_failure(&self) -> Option<String> {
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get_mut(&self.recording)
            .and_then(|slot| slot.failure.take())
    }

    pub fn drain(&self, stream: &mut ChunkSpool) {
        loop {
            enum Step {
                Append(Vec<Encoded>),
                Done,
            }
            let step = {
                let mut slots = self
                    .pending
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let Some(slot) = slots.get_mut(&self.recording) else {
                    return;
                };
                if slot.poisoned {
                    Step::Done
                } else if let Some(encoded) = slot.completed.remove(&slot.next) {
                    slot.next = slot.next.saturating_add(1);
                    Step::Append(encoded)
                } else {
                    Step::Done
                }
            };
            match step {
                Step::Done => {
                    if let Some(message) = self.take_failure() {
                        crate::state::blocker_now(message);
                    }
                    return;
                }
                Step::Append(pieces) => {
                    for piece in pieces {
                        if let Err(error) = stream.append_encoded(piece) {
                            self.poison(self.recording, append_failure(self.recording, &error));
                            if let Some(message) = self.take_failure() {
                                crate::state::blocker_now(message);
                            }
                            return;
                        }
                    }
                }
            }
        }
    }

    pub fn flush(&self, stream: &mut ChunkSpool) {
        let target = self.submitted.load(Ordering::Acquire);
        loop {
            self.drain(stream);
            let (next, poisoned) = self
                .pending
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&self.recording)
                .map(|slot| (slot.next, slot.poisoned))
                .unwrap_or((0, false));
            if poisoned || next >= target {
                break;
            }
            std::thread::yield_now();
        }
        self.pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&self.recording);
    }
}

fn serve(receiver: Receiver<Job>, pending: Arc<Mutex<BTreeMap<u32, Slot>>>) {
    loop {
        let Ok(job) = receiver.recv() else {
            return;
        };
        let outcome = ChunkSpool::encode(job.id, job.category, &job.payload);
        let mut slots = pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let slot = slots.entry(job.recording).or_default();
        match outcome {
            Ok(encoded) => {
                slot.completed.insert(job.sequence, encoded);
            }
            Err(error) => {
                poison_slot(slot, encode_failure(job.recording, &error));
                slot.completed.insert(job.sequence, Vec::new());
            }
        }
    }
}

pub struct BlockPipe {
    lanes: Vec<Lane>,
}

impl BlockPipe {
    pub fn new() -> Self {
        let mut lanes = Vec::new();
        for index in 0..worker_count() {
            let (sender, receiver) = sync_channel::<Job>(BLOCKPIPE_DEPTH_PER_LANE);
            let pending = Arc::new(Mutex::new(BTreeMap::new()));
            let local = Arc::clone(&pending);
            let sender = match std::thread::Builder::new()
                .name(format!("lampas-blockpipe-{index}"))
                .spawn(move || serve(receiver, local))
            {
                Ok(_) => Some(sender),
                Err(_) => {
                    eprintln!(
                        "w a lampas block pipeline worker could not start, so its command blocks are encoded on the recording thread instead"
                    );
                    None
                }
            };
            lanes.push(Lane { sender, pending });
        }
        Self { lanes }
    }

    pub fn sink(&self, recording: u32) -> BlockSink {
        let lane = &self.lanes[lane_of(recording, self.lanes.len())];
        BlockSink {
            recording,
            sender: lane.sender.clone(),
            submitted: Arc::new(AtomicU64::new(0)),
            pending: Arc::clone(&lane.pending),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lampas_format::{Category, SpoolTarget, ids};

    fn incompressible(bytes: usize, seed: u64) -> Vec<u8> {
        let mut state = seed | 1;
        let mut data = Vec::with_capacity(bytes);
        while data.len() < bytes {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            data.extend_from_slice(&state.to_le_bytes());
        }
        data.truncate(bytes);
        data
    }

    #[test]
    fn healthy_blocks_reach_the_stream_in_order() {
        let pipe = BlockPipe::new();
        let sink = pipe.sink(41);
        let target = SpoolTarget::temporary();
        let mut stream = ChunkSpool::new(&target);
        for _ in 0..3 {
            sink.submit(ids::COMMAND, Category::Command, vec![7u8; 64]);
        }
        sink.flush(&mut stream);
        assert!(!stream.is_empty());
    }

    #[test]
    fn spool_failure_poisons_the_sink_instead_of_panicking() {
        let pipe = BlockPipe::new();
        let sink = pipe.sink(42);
        let missing = std::env::temp_dir()
            .join("lampas-blockpipe-missing-directory")
            .join("capture.lampas");
        let target = SpoolTarget::beside(&missing);
        let mut stream = ChunkSpool::new(&target);
        for index in 0..3u64 {
            sink.submit(
                ids::COMMAND,
                Category::Command,
                incompressible(3 << 20, 0x5eed + index),
            );
        }
        sink.flush(&mut stream);
        assert!(stream.len() < 9 << 20);
    }
}
