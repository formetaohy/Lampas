use std::sync::{Arc, Mutex, OnceLock};

use crate::io::CapturePayload;

struct Pending {
    path: String,
    handle: std::thread::JoinHandle<()>,
}

fn pending() -> &'static Mutex<Option<Pending>> {
    static PENDING: OnceLock<Mutex<Option<Pending>>> = OnceLock::new();
    PENDING.get_or_init(|| Mutex::new(None))
}

fn lock_pending() -> std::sync::MutexGuard<'static, Option<Pending>> {
    pending()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub fn submit(payload: CapturePayload) {
    join();
    let path = payload.path.display().to_string();
    let shared = Arc::new(Mutex::new(Some(payload)));
    let worker = Arc::clone(&shared);
    let spawned = std::thread::Builder::new()
        .name("lampas-finalize".to_owned())
        .spawn(move || {
            let payload = worker
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
                .expect("lampas finalize payload must be present exactly once");
            crate::io::write_reported(payload);
        });
    match spawned {
        Ok(handle) => {
            *lock_pending() = Some(Pending { path, handle });
        }
        Err(_) => {
            let payload = shared
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .take()
                .expect("lampas finalize payload must survive a failed spawn");
            crate::io::write_reported(payload);
        }
    }
}

pub fn join() {
    let waiting = lock_pending().take();
    if let Some(Pending { path, handle }) = waiting
        && handle.join().is_err()
    {
        eprintln!("w capture failed {path}: lampas finalize thread panicked");
    }
}

pub fn register_exit() {
    #[cfg(unix)]
    {
        static REGISTERED: std::sync::Once = std::sync::Once::new();
        REGISTERED.call_once(|| {
            extern "C" fn join_at_exit() {
                join();
            }
            unsafe {
                libc::atexit(join_at_exit);
            }
        });
    }
}
