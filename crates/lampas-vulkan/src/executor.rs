use std::collections::BTreeMap;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Duration;

use lampas_capture::ChunkStream;
use lampas_model::vulkan::ContentStage;

use crate::readback::Pending;
pub use crate::readback::Resolved;

struct Shared {
    completed: Mutex<BTreeMap<u64, Resolved>>,
    ready: Condvar,
}

impl Shared {
    fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<u64, Resolved>> {
        self.completed
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    fn deposit(&self, resolved: Resolved) {
        self.lock().insert(resolved.sequence, resolved);
        self.ready.notify_all();
    }
}

fn abandoned(sequence: u64, stage: ContentStage) -> Resolved {
    Resolved {
        stage,
        sequence,
        stream: ChunkStream::new(),
        warnings: vec![format!(
            "content snapshot {sequence} was lost because the readback worker failed"
        )],
        slots: Vec::new(),
        poisoned: Vec::new(),
        retained: Vec::new(),
        resources: std::collections::BTreeSet::new(),
        bytes: 0,
    }
}

fn serve(receiver: &Receiver<Pending>, shared: &Shared) {
    while let Ok(pending) = receiver.recv() {
        let sequence = pending.sequence;
        let stage = pending.stage;
        let resolved = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pending.resolve()))
            .unwrap_or_else(|_| abandoned(sequence, stage));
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
    pub fn new() -> Self {
        let shared = Arc::new(Shared {
            completed: Mutex::new(BTreeMap::new()),
            ready: Condvar::new(),
        });
        let (sender, receiver) = channel::<Pending>();
        let local = Arc::clone(&shared);
        let worker = std::thread::Builder::new()
            .name("lampas-readback".to_owned())
            .spawn(move || serve(&receiver, &local))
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
        if let Some(sender) = self.sender.as_ref()
            && let Err(std::sync::mpsc::SendError(returned)) = sender.send(pending)
        {
            self.shared.deposit(returned.resolve());
        }
        sequence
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
