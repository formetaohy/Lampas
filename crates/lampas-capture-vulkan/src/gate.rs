use std::sync::{Arc, Condvar, Mutex, MutexGuard, OnceLock};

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
    state: Mutex<()>,
}

pub struct DriverCall<'a> {
    _state: MutexGuard<'a, ()>,
}

impl DriverGate {
    pub fn enter(&self) -> DriverCall<'_> {
        DriverCall {
            _state: self
                .state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        }
    }
}

pub fn driver() -> &'static DriverGate {
    static DRIVER: OnceLock<DriverGate> = OnceLock::new();
    DRIVER.get_or_init(DriverGate::default)
}
