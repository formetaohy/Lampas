use std::sync::{Mutex, MutexGuard, OnceLock};

pub fn submission_order() -> MutexGuard<'static, ()> {
    static ORDER: OnceLock<Mutex<()>> = OnceLock::new();
    let started = std::time::Instant::now();
    let guard = ORDER
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    crate::state::account_gate(started.elapsed());
    guard
}
