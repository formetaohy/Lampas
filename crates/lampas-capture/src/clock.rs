use std::sync::atomic::{AtomicU64, Ordering};

static NANOS_PER_TICK_NUMERATOR: AtomicU64 = AtomicU64::new(1);
static NANOS_PER_TICK_DENOMINATOR: AtomicU64 = AtomicU64::new(1);

#[cfg(target_arch = "x86_64")]
#[inline]
fn tick() -> u64 {
    unsafe { std::arch::x86_64::_rdtsc() }
}

#[cfg(not(target_arch = "x86_64"))]
thread_local! {
    static CLOCK_EPOCH: std::time::Instant = std::time::Instant::now();
}

#[cfg(not(target_arch = "x86_64"))]
#[inline]
fn tick() -> u64 {
    CLOCK_EPOCH.with(|epoch| epoch.elapsed().as_nanos() as u64)
}

#[cfg(target_arch = "x86_64")]
pub fn calibrate() {
    let ticks_start = tick();
    let instant_start = std::time::Instant::now();
    let mut spun = 0u64;
    while instant_start.elapsed().as_micros() < 2000 {
        spun = spun.wrapping_add(1);
        std::hint::spin_loop();
    }
    let ticks_end = tick();
    let nanos = instant_start.elapsed().as_nanos() as u64;
    let ticks = ticks_end.wrapping_sub(ticks_start).max(1);
    if nanos == 0 || spun == 0 {
        return;
    }
    NANOS_PER_TICK_NUMERATOR.store(nanos, Ordering::Relaxed);
    NANOS_PER_TICK_DENOMINATOR.store(ticks, Ordering::Relaxed);
}

#[cfg(not(target_arch = "x86_64"))]
pub fn calibrate() {}

#[inline]
pub fn nanos_between(start: u64, end: u64) -> u64 {
    let elapsed = end.wrapping_sub(start);
    let numerator = NANOS_PER_TICK_NUMERATOR.load(Ordering::Relaxed);
    let denominator = NANOS_PER_TICK_DENOMINATOR.load(Ordering::Relaxed);
    let nanos = u128::from(elapsed) * u128::from(numerator) / u128::from(denominator.max(1));
    nanos.min(u128::from(u64::MAX)) as u64
}

thread_local! {
    static RECORD_COMMANDS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static RECORD_TICKS: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
    static SAMPLE_PHASE: std::cell::Cell<u8> = const { std::cell::Cell::new(0) };
}

const SAMPLE_STRIDE: u8 = 16;

pub enum RecordClock {
    Active { start: u64 },
    Idle,
}

impl RecordClock {
    #[inline]
    pub fn begin() -> Self {
        let phase = SAMPLE_PHASE.with(|phase| {
            let next = phase.get().wrapping_add(1) % SAMPLE_STRIDE;
            phase.replace(next)
        });
        if phase == 0 {
            Self::Active { start: tick() }
        } else {
            Self::Idle
        }
    }

    #[inline]
    pub fn charge(self) {
        let Self::Active { start } = self else {
            return;
        };
        let end = tick();
        let elapsed = end.wrapping_sub(start);
        RECORD_COMMANDS
            .with(|commands| commands.set(commands.get().saturating_add(u64::from(SAMPLE_STRIDE))));
        RECORD_TICKS.with(|ticks| {
            ticks.set(
                ticks
                    .get()
                    .wrapping_add(elapsed.saturating_mul(u64::from(SAMPLE_STRIDE))),
            )
        });
    }
}

struct ThreadFlush;

impl Drop for ThreadFlush {
    fn drop(&mut self) {
        flush_thread_clock();
    }
}

thread_local! {
    static FLUSH_GUARD: ThreadFlush = const { ThreadFlush };
}

pub fn flush_thread_clock() {
    let commands = RECORD_COMMANDS.with(|commands| commands.replace(0));
    let ticks = RECORD_TICKS.with(|ticks| ticks.replace(0));
    if commands == 0 && ticks == 0 {
        return;
    }
    crate::state::tables()
        .overhead_record_commands
        .fetch_add(commands, Ordering::Relaxed);
    crate::state::tables()
        .overhead_record_nanos
        .fetch_add(nanos_between(0, ticks), Ordering::Relaxed);
}

pub fn prime_flush_guard() {
    FLUSH_GUARD.with(|_| {});
}
