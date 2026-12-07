use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Arc, Mutex};

use lampas_format::{ChunkId, ChunkSpool, Encoded};

const BLOCKPIPE_WORKERS: usize = 2;
const BLOCKPIPE_DEPTH: usize = 24;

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
                return;
            }
            std::thread::yield_now();
        }
    }
}

fn serve(receiver: &Arc<Mutex<Receiver<Job>>>, pending: &Arc<Mutex<BTreeMap<u32, Slot>>>) {
    loop {
        let job = {
            let locked = receiver
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            locked.recv()
        };
        let Ok(job) = job else {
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
    sender: SyncSender<Job>,
    pending: Arc<Mutex<BTreeMap<u32, Slot>>>,
}

impl BlockPipe {
    pub fn new() -> Self {
        let (sender, receiver) = sync_channel::<Job>(BLOCKPIPE_DEPTH);
        let receiver = Arc::new(Mutex::new(receiver));
        let pending = Arc::new(Mutex::new(BTreeMap::new()));
        for index in 0..BLOCKPIPE_WORKERS {
            let local = Arc::clone(&pending);
            let local_receiver = Arc::clone(&receiver);
            std::thread::Builder::new()
                .name(format!("lampas-blockpipe-{index}"))
                .spawn(move || serve(&local_receiver, &local))
                .expect("lampas block pipeline worker must start");
        }
        Self { sender, pending }
    }

    pub fn sink(&self, recording: u32) -> BlockSink {
        BlockSink {
            recording,
            sender: self.sender.clone(),
            submitted: Arc::new(AtomicU64::new(0)),
            pending: Arc::clone(&self.pending),
        }
    }
}
