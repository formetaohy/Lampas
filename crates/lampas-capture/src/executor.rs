use std::collections::{BTreeMap, BTreeSet};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use lampas_core::ObjectId;
use lampas_format::{ChunkSpool, SpoolTarget};
use lampas_model::vulkan::ContentStage;

use crate::readback::Pending;
pub use crate::readback::Resolved;

struct Shared {
    completed: Mutex<BTreeMap<u64, Resolved>>,
    in_flight: Mutex<BTreeMap<u64, BTreeSet<ObjectId>>>,
    ready: Condvar,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, Resolved>> {
        self.completed
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn reserve(&self, sequence: u64, resources: BTreeSet<ObjectId>) {
        self.in_flight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(sequence, resources);
    }

    fn deposit(&self, resolved: Resolved) {
        self.in_flight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&resolved.sequence);
        self.lock().insert(resolved.sequence, resolved);
        self.ready.notify_all();
    }
}

fn abandoned(
    sequence: u64,
    stage: ContentStage,
    frame_index: u32,
    spool: &SpoolTarget,
) -> Resolved {
    Resolved {
        stage,
        sequence,
        frame_index,
        stream: ChunkSpool::new(spool),
        warnings: vec![format!(
            "content snapshot {sequence} was lost because the readback worker failed"
        )],
        slots: Vec::new(),
        poisoned: Vec::new(),
        resources: std::collections::BTreeSet::new(),
        bytes: 0,
    }
}

fn serve(receiver: &Receiver<Pending>, shared: &Shared, spool: &SpoolTarget) {
    while let Ok(pending) = receiver.recv() {
        let sequence = pending.sequence;
        let stage = pending.stage;
        let frame_index = pending.frame_index;
        let resolved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pending.resolve()))
            .unwrap_or_else(|_| abandoned(sequence, stage, frame_index, spool));
        shared.deposit(resolved);
    }
}

pub struct Executor {
    sender: Option<Sender<Pending>>,
    shared: Arc<Shared>,
    worker: Option<JoinHandle<()>>,
    sequence: u64,
}

impl Executor {
    pub fn new(spool: SpoolTarget) -> Self {
        let shared = Arc::new(Shared {
            completed: Mutex::new(BTreeMap::new()),
            in_flight: Mutex::new(BTreeMap::new()),
            ready: Condvar::new(),
        });
        let (sender, receiver) = channel::<Pending>();
        let local = Arc::clone(&shared);
        let worker = std::thread::Builder::new()
            .name("lampas-readback".to_owned())
            .spawn(move || serve(&receiver, &local, &spool))
            .expect("lampas readback worker must start");
        Self {
            sender: Some(sender),
            shared,
            worker: Some(worker),
            sequence: 0,
        }
    }

    pub fn submit(&mut self, mut pending: Pending) -> u64 {
        let sequence = self.sequence;
        self.sequence = self.sequence.saturating_add(1);
        pending.sequence = sequence;
        self.shared.reserve(sequence, pending.resources.clone());
        if let Some(sender) = self.sender.as_ref()
            && let Err(std::sync::mpsc::SendError(returned)) = sender.send(pending)
        {
            self.shared.deposit(returned.resolve());
        }
        sequence
    }

    pub fn in_flight_resources(&self) -> BTreeSet<ObjectId> {
        self.shared
            .in_flight
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .values()
            .flatten()
            .copied()
            .collect()
    }

    pub fn take(&self, sequence: u64) -> Option<Resolved> {
        self.shared.lock().remove(&sequence)
    }

    pub fn wait(&self, sequence: u64) -> Option<Resolved> {
        let mut completed = self.shared.lock();
        loop {
            if let Some(resolved) = completed.remove(&sequence) {
                return Some(resolved);
            }
            let (guard, _) = self
                .shared
                .ready
                .wait_timeout(completed, Duration::from_millis(50))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            completed = guard;
        }
    }

    pub fn next_sequence(&self) -> u64 {
        self.sequence
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        self.sender = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
