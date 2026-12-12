use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::Duration;

use lampas_core::ObjectId;
use lampas_format::{ChunkSpool, SpoolTarget};
use lampas_model::vulkan::ContentStage;

pub use crate::readback::Resolved;
use crate::readback::{Pending, PreparedRead, SlotId};

pub struct Flight {
    pub device_resources: BTreeSet<ObjectId>,
    pub memories: BTreeSet<ObjectId>,
}

pub struct ReadControl {
    pub queue: usize,
    signaled: AtomicBool,
    state: Mutex<()>,
    ready: Condvar,
}

impl ReadControl {
    pub fn new(queue: usize) -> Self {
        Self {
            queue,
            signaled: AtomicBool::new(false),
            state: Mutex::new(()),
            ready: Condvar::new(),
        }
    }

    pub fn is_signaled(&self) -> bool {
        self.signaled.load(Ordering::Acquire)
    }

    pub fn signal(&self) {
        self.signaled.store(true, Ordering::Release);
        let _guard = lock(&self.state);
        self.ready.notify_all();
    }

    pub fn wait_signaled(&self) {
        if self.is_signaled() {
            return;
        }
        let mut guard = lock(&self.state);
        while !self.is_signaled() {
            let (next, _) = self
                .ready
                .wait_timeout(guard, Duration::from_millis(50))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next;
        }
    }
}

struct InFlight {
    flight: Flight,
    reads: Vec<Arc<ReadControl>>,
}

struct TaskQueue<T> {
    tasks: Mutex<VecDeque<T>>,
    ready: Condvar,
    closed: AtomicBool,
}

impl<T> Default for TaskQueue<T> {
    fn default() -> Self {
        Self {
            tasks: Mutex::new(VecDeque::new()),
            ready: Condvar::new(),
            closed: AtomicBool::new(false),
        }
    }
}

impl<T> TaskQueue<T> {
    fn push(&self, task: T) {
        lock(&self.tasks).push_back(task);
        self.ready.notify_one();
    }

    fn pop(&self) -> Option<T> {
        let mut guard = lock(&self.tasks);
        loop {
            if let Some(task) = guard.pop_front() {
                return Some(task);
            }
            if self.closed.load(Ordering::Acquire) {
                return None;
            }
            let (next, _) = self
                .ready
                .wait_timeout(guard, Duration::from_millis(50))
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard = next;
        }
    }

    fn try_pop(&self) -> Option<T> {
        lock(&self.tasks).pop_front()
    }

    fn close(&self) {
        self.closed.store(true, Ordering::Release);
        self.ready.notify_all();
    }
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn worker_count() -> usize {
    let cores = std::thread::available_parallelism()
        .map(std::num::NonZero::get)
        .unwrap_or(2);
    (cores / 2).clamp(2, 16)
}

pub struct EncodeTask {
    sequence: u64,
    index: usize,
    prepared: Option<Arc<PreparedRead>>,
}

enum PrepareTask {
    Read {
        sequence: u64,
        read: crate::readback::DeviceRead,
    },
    Stitch {
        sequence: u64,
        indices: Vec<usize>,
    },
}

pub(crate) struct JobState {
    stage: ContentStage,
    frame_index: u32,
    spool: SpoolTarget,
    warnings: Mutex<Vec<String>>,
    slots: Mutex<Vec<SlotId>>,
    poisoned: Mutex<Vec<SlotId>>,
    items: Mutex<Vec<Option<crate::readback::Item>>>,
    encoded: Mutex<Vec<Option<ChunkSpool>>>,
    remaining: AtomicUsize,
    bytes: AtomicU64,
}

impl JobState {
    fn warn(&self, message: String) {
        lock(&self.warnings).push(message);
    }

    fn finish_item(&self, sequence: u64, lanes: &Lanes) {
        if self.remaining.fetch_sub(1, Ordering::AcqRel) == 1
            && std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                self.assemble(sequence, lanes)
            }))
            .is_err()
        {
            self.warn(format!(
                "content snapshot {sequence} assembly panicked and its content was dropped"
            ));
            lanes.shared.deposit(self.failure_resolved(sequence));
        }
    }

    fn failure_resolved(&self, sequence: u64) -> Resolved {
        Resolved {
            sequence,
            stream: ChunkSpool::new(&self.spool),
            warnings: std::mem::take(&mut *lock(&self.warnings)),
            slots: std::mem::take(&mut *lock(&self.slots)),
            poisoned: std::mem::take(&mut *lock(&self.poisoned)),
            bytes: 0,
        }
    }

    fn assemble(&self, sequence: u64, lanes: &Lanes) {
        lanes.jobs.remove(sequence);
        let mut stream = ChunkSpool::new(&self.spool);
        let mut assembly = Ok(());
        {
            let mut encoded = lock(&self.encoded);
            for slot in encoded.iter_mut() {
                if let Some(segment) = slot.take()
                    && assembly.is_ok()
                {
                    assembly = stream.merge(segment);
                }
            }
        }
        let resolved = match assembly {
            Ok(()) => Resolved {
                sequence,
                stream,
                warnings: std::mem::take(&mut *lock(&self.warnings)),
                slots: std::mem::take(&mut *lock(&self.slots)),
                poisoned: std::mem::take(&mut *lock(&self.poisoned)),
                bytes: self.bytes.load(Ordering::Acquire),
            },
            Err(error) => {
                self.warn(format!(
                    "content snapshot {sequence} could not be assembled because its spool merge failed: {error}"
                ));
                self.failure_resolved(sequence)
            }
        };
        lanes.shared.deposit(resolved);
    }
}

enum Progress {
    Tracking(InFlight),
    Finished(Box<Resolved>),
}

pub struct Shared {
    progress: Mutex<BTreeMap<u64, Progress>>,
    ready: Condvar,
}

impl Shared {
    fn deposit(&self, resolved: Resolved) {
        lock(&self.progress).insert(resolved.sequence, Progress::Finished(Box::new(resolved)));
        self.ready.notify_all();
    }

    pub fn blocking_reads(&self, queue: usize) -> Vec<Arc<ReadControl>> {
        lock(&self.progress)
            .values()
            .filter_map(|progress| match progress {
                Progress::Tracking(in_flight) => Some(in_flight),
                Progress::Finished(_) => None,
            })
            .flat_map(|in_flight| in_flight.reads.iter().cloned())
            .filter(|control| control.queue != queue)
            .filter(|control| !control.is_signaled())
            .collect()
    }

    pub fn referencing(&self, hazard: impl Fn(&Flight) -> bool) -> Vec<Arc<ReadControl>> {
        lock(&self.progress)
            .values()
            .filter_map(|progress| match progress {
                Progress::Tracking(in_flight) => Some(in_flight),
                Progress::Finished(_) => None,
            })
            .filter(|in_flight| hazard(&in_flight.flight))
            .flat_map(|in_flight| in_flight.reads.iter().cloned())
            .filter(|control| !control.is_signaled())
            .collect()
    }
}

fn prepare_stitch(sequence: u64, indices: Vec<usize>, lanes: &Lanes) {
    let Some(job) = lanes.jobs.get(&sequence) else {
        return;
    };
    {
        let mut items = lock(&job.items);
        for index in &indices {
            if let Some(Some(item)) = items.get_mut(*index) {
                item.apply_stitch(None);
            }
        }
    }
    for index in indices {
        lanes.encode.push(EncodeTask {
            sequence,
            index,
            prepared: None,
        });
    }
}

fn prepare(task: PrepareTask, lanes: &Lanes) {
    let (sequence, read) = match task {
        PrepareTask::Read { sequence, read } => (sequence, read),
        PrepareTask::Stitch { sequence, indices } => {
            prepare_stitch(sequence, indices, lanes);
            return;
        }
    };
    let control = Arc::clone(&read.control);
    let indices = read.items.clone();
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut warnings = Vec::new();
        let result = read.prepare(&mut warnings);
        (result, warnings)
    }));
    control.signal();
    let Some(job) = lanes.jobs.get(&sequence) else {
        return;
    };
    match outcome {
        Err(_) => {
            job.warn(format!(
                "content snapshot {sequence} readback preparation panicked"
            ));
            countdown(&job, sequence, lanes, indices);
        }
        Ok((Ok(prepared), warnings)) => {
            for warning in warnings {
                job.warn(warning);
            }
            let prepared = Arc::new(prepared);
            {
                let mut items = lock(&job.items);
                for index in &indices {
                    if let Some(Some(item)) = items.get_mut(*index) {
                        item.apply_stitch(Some(&prepared));
                    }
                }
            }
            for index in indices {
                lanes.encode.push(EncodeTask {
                    sequence,
                    index,
                    prepared: Some(Arc::clone(&prepared)),
                });
            }
        }
        Ok((Err(failure), warnings)) => {
            for warning in warnings {
                job.warn(warning);
            }
            job.warn(failure.message);
            if failure.abandoned {
                job.warn(format!(
                    "content snapshot on vk device 0x{:x} was abandoned, so its staging memory stays allocated instead of racing the driver",
                    failure.slot.device
                ));
                lock(&job.poisoned).push(failure.slot);
            }
            countdown(&job, sequence, lanes, failure.items);
        }
    }
}

fn countdown(job: &JobState, sequence: u64, lanes: &Lanes, indices: Vec<usize>) {
    {
        let mut items = lock(&job.items);
        for index in &indices {
            if let Some(Some(item)) = items.get_mut(*index) {
                item.strip_device_pieces();
            }
        }
    }
    for index in indices {
        lanes.encode.push(EncodeTask {
            sequence,
            index,
            prepared: None,
        });
    }
}

fn encode(task: EncodeTask, lanes: &Lanes) {
    let EncodeTask {
        sequence,
        index,
        prepared,
    } = task;
    let Some(job) = lanes.jobs.get(&sequence) else {
        return;
    };
    let taken = {
        let mut items = lock(&job.items);
        items.get_mut(index).and_then(Option::take)
    };
    let Some(mut content_item) = taken else {
        job.finish_item(sequence, lanes);
        return;
    };
    let segment = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        content_item.encode(prepared.as_ref(), &job.spool, job.stage, job.frame_index)
    }))
    .unwrap_or_else(|_| {
        job.warn(format!(
            "content item {index} of snapshot {sequence} could not be encoded because the compression worker panicked"
        ));
        None
    });
    if let Some((segment, bytes)) = segment {
        job.bytes.fetch_add(bytes, Ordering::AcqRel);
        let mut encoded = lock(&job.encoded);
        if index < encoded.len() {
            encoded[index] = Some(segment);
        }
        content_item.commit_claims();
    }
    job.finish_item(sequence, lanes);
}

pub(crate) struct Lanes {
    shared: Arc<Shared>,
    prepare: Arc<TaskQueue<PrepareTask>>,
    encode: Arc<TaskQueue<EncodeTask>>,
    jobs: Jobs,
}

pub(crate) struct Jobs {
    map: Mutex<BTreeMap<u64, Arc<JobState>>>,
}

impl Jobs {
    fn get(&self, sequence: &u64) -> Option<Arc<JobState>> {
        lock(&self.map).get(sequence).cloned()
    }

    fn insert(&self, sequence: u64, job: Arc<JobState>) {
        lock(&self.map).insert(sequence, job);
    }

    fn remove(&self, sequence: u64) {
        lock(&self.map).remove(&sequence);
    }
}

fn prepare_once(task: PrepareTask, lanes: &Lanes) {
    let (sequence, indices) = match &task {
        PrepareTask::Read { sequence, read } => (*sequence, read.items.clone()),
        PrepareTask::Stitch { sequence, indices } => (*sequence, indices.clone()),
    };
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| prepare(task, lanes))).is_err()
        && let Some(job) = lanes.jobs.get(&sequence)
    {
        job.warn(format!(
            "content snapshot {sequence} preparation panicked and the worker survived it"
        ));
        countdown(&job, sequence, lanes, indices);
    }
}

fn serve_prepare(lanes: Arc<Lanes>) {
    while let Some(task) = lanes.prepare.pop() {
        prepare_once(task, &lanes);
    }
}

fn encode_once(task: EncodeTask, lanes: &Lanes) {
    let sequence = task.sequence;
    if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| encode(task, lanes))).is_err()
        && let Some(job) = lanes.jobs.get(&sequence)
    {
        job.warn(format!(
            "content snapshot {sequence} encoding panicked and the worker survived it"
        ));
        job.finish_item(sequence, lanes);
    }
}

fn serve_encode(lanes: Arc<Lanes>) {
    while let Some(task) = lanes.encode.pop() {
        encode_once(task, &lanes);
    }
}

pub struct Executor {
    lanes: Arc<Lanes>,
    prepare_workers: Vec<JoinHandle<()>>,
    encode_workers: Vec<JoinHandle<()>>,
    sequence: u64,
}

impl Executor {
    pub fn new() -> Self {
        let lanes = Arc::new(Lanes {
            shared: Arc::new(Shared {
                progress: Mutex::new(BTreeMap::new()),
                ready: Condvar::new(),
            }),
            prepare: Arc::new(TaskQueue::default()),
            encode: Arc::new(TaskQueue::default()),
            jobs: Jobs {
                map: Mutex::new(BTreeMap::new()),
            },
        });
        let count = worker_count();
        let mut prepare_workers = Vec::new();
        for index in 0..count {
            let lanes = Arc::clone(&lanes);
            if let Ok(worker) = std::thread::Builder::new()
                .name(format!("lampas-readback-prepare-{index}"))
                .spawn(move || serve_prepare(lanes))
            {
                prepare_workers.push(worker);
            }
        }
        let mut encode_workers = Vec::new();
        for index in 0..count {
            let lanes = Arc::clone(&lanes);
            if let Ok(worker) = std::thread::Builder::new()
                .name(format!("lampas-readback-encode-{index}"))
                .spawn(move || serve_encode(lanes))
            {
                encode_workers.push(worker);
            }
        }
        if prepare_workers.is_empty() || encode_workers.is_empty() {
            crate::state::warning_now(
                "a lampas readback worker could not start, so the missing readback lanes run synchronously on the submitting thread instead"
                    .to_owned(),
            );
        }
        Self {
            lanes,
            prepare_workers,
            encode_workers,
            sequence: 0,
        }
    }

    pub fn submit(&mut self, mut pending: Pending) -> u64 {
        let sequence = self.sequence;
        self.sequence = self.sequence.saturating_add(1);
        pending.sequence = sequence;
        let total = pending.item_count();
        let reads = std::mem::take(&mut pending.reads);
        let hosts = std::mem::take(&mut pending.hosts);
        let mut controls = Vec::new();
        for read in &reads {
            controls.push(Arc::clone(&read.control));
        }
        lock(&self.lanes.shared.progress).insert(
            sequence,
            Progress::Tracking(InFlight {
                flight: Flight {
                    device_resources: std::mem::take(&mut pending.device_resources),
                    memories: std::mem::take(&mut pending.memories),
                },
                reads: controls,
            }),
        );
        let job = Arc::new(JobState {
            stage: pending.stage,
            frame_index: pending.frame_index,
            spool: pending.spool.clone(),
            warnings: Mutex::new(std::mem::take(&mut pending.warnings)),
            slots: Mutex::new(reads.iter().map(|read| read.slot).collect()),
            poisoned: Mutex::new(Vec::new()),
            items: Mutex::new(std::mem::take(&mut pending.items)),
            encoded: Mutex::new(std::iter::repeat_with(|| None).take(total).collect()),
            remaining: AtomicUsize::new(total),
            bytes: AtomicU64::new(0),
        });
        self.lanes.jobs.insert(sequence, Arc::clone(&job));
        for read in reads {
            self.lanes
                .prepare
                .push(PrepareTask::Read { sequence, read });
        }
        let mut plain_hosts = Vec::new();
        let mut stitch_hosts = Vec::new();
        {
            let items = lock(&job.items);
            for index in hosts {
                let stitch = items
                    .get(index)
                    .and_then(|item| item.as_ref())
                    .is_some_and(|item| item.needs_commit());
                if stitch {
                    stitch_hosts.push(index);
                } else {
                    plain_hosts.push(index);
                }
            }
        }
        if !stitch_hosts.is_empty() {
            self.lanes.prepare.push(PrepareTask::Stitch {
                sequence,
                indices: stitch_hosts,
            });
        }
        for index in plain_hosts {
            self.lanes.encode.push(EncodeTask {
                sequence,
                index,
                prepared: None,
            });
        }
        if total == 0 {
            job.assemble(sequence, &self.lanes);
        } else if self.prepare_workers.is_empty() || self.encode_workers.is_empty() {
            self.drain_inline(sequence);
        }
        sequence
    }

    fn finished(&self, sequence: u64) -> bool {
        matches!(
            lock(&self.lanes.shared.progress).get(&sequence),
            Some(Progress::Finished(_))
        )
    }

    fn drain_inline(&self, sequence: u64) {
        loop {
            if self.finished(sequence) {
                return;
            }
            let mut progressed = false;
            if self.prepare_workers.is_empty() {
                while let Some(task) = self.lanes.prepare.try_pop() {
                    prepare_once(task, &self.lanes);
                    progressed = true;
                }
            }
            if self.encode_workers.is_empty() {
                while let Some(task) = self.lanes.encode.try_pop() {
                    encode_once(task, &self.lanes);
                    progressed = true;
                }
            }
            if self.finished(sequence) {
                return;
            }
            if !progressed {
                std::thread::yield_now();
            }
        }
    }

    pub fn shared(&self) -> Arc<Shared> {
        Arc::clone(&self.lanes.shared)
    }

    pub fn take(&self, sequence: u64) -> Option<Resolved> {
        let mut progress = lock(&self.lanes.shared.progress);
        if !matches!(progress.get(&sequence), Some(Progress::Finished(_))) {
            return None;
        }
        match progress.remove(&sequence) {
            Some(Progress::Finished(resolved)) => Some(*resolved),
            _ => None,
        }
    }

    pub fn wait(&self, sequence: u64) -> Option<Resolved> {
        let mut progress = lock(&self.lanes.shared.progress);
        loop {
            match progress.get(&sequence) {
                Some(Progress::Finished(_)) => {
                    if let Some(Progress::Finished(resolved)) = progress.remove(&sequence) {
                        return Some(*resolved);
                    }
                }
                Some(Progress::Tracking(_)) => {
                    let (guard, _) = self
                        .lanes
                        .shared
                        .ready
                        .wait_timeout(progress, Duration::from_millis(50))
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    progress = guard;
                }
                None => {
                    return None;
                }
            }
        }
    }

    pub fn next_sequence(&self) -> u64 {
        self.sequence
    }
}

impl Drop for Executor {
    fn drop(&mut self) {
        self.lanes.prepare.close();
        self.lanes.encode.close();
        for worker in std::mem::take(&mut self.prepare_workers) {
            let _ = worker.join();
        }
        for worker in std::mem::take(&mut self.encode_workers) {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use lampas_format::{Category, chunk::ids};

    fn lanes() -> Arc<Lanes> {
        Arc::new(Lanes {
            shared: Arc::new(Shared {
                progress: Mutex::new(BTreeMap::new()),
                ready: Condvar::new(),
            }),
            prepare: Arc::new(TaskQueue::default()),
            encode: Arc::new(TaskQueue::default()),
            jobs: Jobs {
                map: Mutex::new(BTreeMap::new()),
            },
        })
    }

    fn job(
        spool: &SpoolTarget,
        encoded: Vec<Option<ChunkSpool>>,
        items: Vec<Option<crate::readback::Item>>,
        remaining: usize,
    ) -> Arc<JobState> {
        Arc::new(JobState {
            stage: ContentStage::Start,
            frame_index: 0,
            spool: spool.clone(),
            warnings: Mutex::new(vec!["earlier".to_owned()]),
            slots: Mutex::new(vec![SlotId {
                device: 0,
                family: 0,
                index: 0,
            }]),
            poisoned: Mutex::new(Vec::new()),
            items: Mutex::new(items),
            encoded: Mutex::new(encoded),
            remaining: AtomicUsize::new(remaining),
            bytes: AtomicU64::new(5),
        })
    }

    fn segment(spool: &SpoolTarget, payload: &[u8]) -> ChunkSpool {
        let mut segment = ChunkSpool::new(spool);
        segment
            .push(ids::CONTENT, Category::Texture, payload)
            .unwrap();
        segment
    }

    fn finished(lanes: &Lanes, sequence: u64) -> Option<Resolved> {
        let mut progress = lanes.shared.progress.lock().unwrap();
        match progress.remove(&sequence) {
            Some(Progress::Finished(resolved)) => Some(*resolved),
            _ => None,
        }
    }

    #[test]
    fn assemble_merges_segments_and_deposits() {
        let spool = SpoolTarget::temporary();
        let first = segment(&spool, b"alpha");
        let second = segment(&spool, b"beta");
        let state = job(&spool, vec![Some(first), Some(second)], Vec::new(), 0);
        let lanes = lanes();
        lanes.jobs.insert(3, Arc::clone(&state));
        state.assemble(3, &lanes);
        let resolved = finished(&lanes, 3).expect("assembly deposits a finished result");
        assert_eq!(resolved.stream.chunk_count(), 2);
        assert_eq!(resolved.bytes, 5);
        assert_eq!(resolved.slots.len(), 1);
        assert_eq!(resolved.warnings, vec!["earlier".to_owned()]);
    }

    #[test]
    fn failure_resolved_drops_stream_and_bytes_but_keeps_slots() {
        let spool = SpoolTarget::temporary();
        let state = job(&spool, Vec::new(), Vec::new(), 0);
        let resolved = state.failure_resolved(9);
        assert_eq!(resolved.stream.chunk_count(), 0);
        assert_eq!(resolved.bytes, 0);
        assert_eq!(resolved.slots.len(), 1);
        assert_eq!(resolved.warnings, vec!["earlier".to_owned()]);
    }

    #[test]
    fn encode_missing_item_still_assembles() {
        let spool = SpoolTarget::temporary();
        let state = job(&spool, vec![None], vec![None], 1);
        let lanes = lanes();
        lanes.jobs.insert(4, Arc::clone(&state));
        encode(
            EncodeTask {
                sequence: 4,
                index: 0,
                prepared: None,
            },
            &lanes,
        );
        let resolved = finished(&lanes, 4).expect("missing item still deposits a finished result");
        assert_eq!(resolved.stream.chunk_count(), 0);
        assert_eq!(resolved.bytes, 5);
    }

    #[test]
    fn executor_without_workers_finishes_inline() {
        let mut executor = Executor {
            lanes: lanes(),
            prepare_workers: Vec::new(),
            encode_workers: Vec::new(),
            sequence: 0,
        };
        let sequence = executor.submit(Pending {
            sequence: 0,
            stage: ContentStage::Start,
            frame_index: 0,
            spool: SpoolTarget::temporary(),
            warnings: Vec::new(),
            device_resources: BTreeSet::new(),
            memories: BTreeSet::new(),
            items: vec![None],
            hosts: vec![0],
            reads: Vec::new(),
        });
        let resolved = executor
            .take(sequence)
            .expect("synchronous submission deposits a finished result");
        assert_eq!(resolved.sequence, sequence);
    }
}
