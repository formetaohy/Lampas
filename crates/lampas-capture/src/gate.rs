use ash::vk::Handle;
use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock, RwLock};

#[derive(Default)]
pub struct Gate {
    state: Mutex<State>,
    idle: Condvar,
}

#[derive(Default)]
struct State {
    active: usize,
    closed: bool,
}

pub struct Ticket {
    gate: Arc<Gate>,
}

impl Gate {
    pub fn enter(self: &Arc<Self>) -> Option<Ticket> {
        let mut state = self.lock();
        if state.closed {
            return None;
        }
        state.active += 1;
        Some(Ticket {
            gate: Arc::clone(self),
        })
    }

    pub fn close(&self) {
        self.lock().closed = true;
    }

    pub fn wait_idle(&self) {
        let mut state = self.lock();
        while state.active != 0 {
            state = self
                .idle
                .wait(state)
                .unwrap_or_else(|poisoned| poisoned.into_inner());
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut state = self.gate.lock();
        state.active = state.active.saturating_sub(1);
        if state.active == 0 {
            self.gate.idle.notify_all();
        }
    }
}

#[derive(Default)]
pub struct DriverGate {
    queues: RwLock<HashMap<usize, &'static Mutex<()>>>,
}

pub type DriverCall = MutexGuard<'static, ()>;

impl DriverGate {
    pub fn enter(&self, queue: ash::vk::Queue) -> DriverCall {
        let key = queue.as_raw() as usize;
        let known = self
            .queues
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&key)
            .copied();
        let mutex = known.unwrap_or_else(|| {
            let mut queues = self
                .queues
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *queues
                .entry(key)
                .or_insert_with(|| Box::leak(Box::new(Mutex::new(()))))
        });
        mutex
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

pub fn driver() -> &'static DriverGate {
    static DRIVER: OnceLock<DriverGate> = OnceLock::new();
    DRIVER.get_or_init(DriverGate::default)
}
