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
}

struct Lane {
    sender: SyncSender<Job>,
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

#[derive(Clone)]
pub struct BlockSink {
    recording: u32,
    sender: SyncSender<Job>,
    submitted: Arc<AtomicU64>,
    pending: Arc<Mutex<BTreeMap<u32, Slot>>>,
}

impl BlockSink {
    pub fn submit(&self, id: ChunkId, category: lampas_format::Category, payload: Vec<u8>) {
        let sequence = self.submitted.fetch_add(1, Ordering::Relaxed);
        self.sender
            .send(Job {
                recording: self.recording,
                sequence,
                id,
                category,
                payload,
            })
            .expect("lampas block pipeline worker must stay alive");
    }

    pub fn drain(&self, stream: &mut ChunkSpool) {
        let mut slots = self
            .pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(slot) = slots.get_mut(&self.recording) else {
            return;
        };
        while let Some(encoded) = slot.completed.remove(&slot.next) {
            slot.next = slot.next.saturating_add(1);
            for piece in encoded {
                stream
                    .append_encoded(piece)
                    .expect("lampas capture stream append must succeed");
            }
        }
    }

    pub fn flush(&self, stream: &mut ChunkSpool) {
        let target = self.submitted.load(Ordering::Acquire);
        loop {
            self.drain(stream);
            let next = self
                .pending
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&self.recording)
                .map(|slot| slot.next)
                .unwrap_or(0);
            if next >= target {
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
        let encoded = lampas_format::ChunkSpool::encode(job.id, job.category, &job.payload)
            .expect("lampas command block encoding must succeed");
        pending
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .entry(job.recording)
            .or_default()
            .completed
            .insert(job.sequence, encoded);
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
            std::thread::Builder::new()
                .name(format!("lampas-blockpipe-{index}"))
                .spawn(move || serve(receiver, local))
                .expect("lampas block pipeline worker must start");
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
