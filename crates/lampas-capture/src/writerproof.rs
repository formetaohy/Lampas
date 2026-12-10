use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{OnceLock, RwLock};

use lampas_core::ObjectId;

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Proven,
    Unproven,
}

impl Verdict {
    pub fn fast(self) -> bool {
        self == Self::Proven
    }
}

#[derive(Default)]
struct MemoryWrites {
    ranges: Vec<(u64, u64)>,
    whole: bool,
}

impl MemoryWrites {
    fn insert(&mut self, start: u64, end: u64) {
        if end == u64::MAX {
            self.whole = true;
            self.ranges.clear();
            return;
        }
        if self.whole || end <= start {
            return;
        }
        self.ranges.push((start, end));
        if self.ranges.len() > 64 {
            self.compact();
        }
    }

    fn compact(&mut self) {
        crate::sparse::merge_ranges(&mut self.ranges);
    }

    fn intersects(&mut self, start: u64, end: u64) -> bool {
        if end <= start {
            return false;
        }
        if self.whole {
            return true;
        }
        if self.ranges.len() > 16 {
            self.compact();
        }
        self.ranges.iter().any(|&(lo, hi)| hi > start && lo < end)
    }
}

#[derive(Clone, Copy, Default)]
struct MemoryClass {
    cached: Option<bool>,
    queried: bool,
}

#[derive(Default)]
struct MemoryEntry {
    writes: MemoryWrites,
    poisoned: bool,
    class: MemoryClass,
}

#[derive(Default)]
struct Journal {
    memories: BTreeMap<ObjectId, MemoryEntry>,
    suspects: BTreeSet<ObjectId>,
    shader_writes_seen: bool,
}

impl Journal {
    fn entry(&mut self, memory: ObjectId) -> &mut MemoryEntry {
        self.memories.entry(memory).or_default()
    }

    fn class_is_cached(&mut self, memory: ObjectId) -> bool {
        if let Some(known) = self
            .memories
            .get(&memory)
            .and_then(|entry| entry.class.queried.then_some(entry.class.cached))
        {
            return known.unwrap_or(false);
        }
        let cached = crate::state::memory_cached(memory);
        let entry = self.entry(memory);
        entry.class.cached = cached;
        entry.class.queried = true;
        cached.unwrap_or(false)
    }

    fn unproven(&mut self, memory: ObjectId, start: u64, end: u64) -> bool {
        let Some(entry) = self.memories.get_mut(&memory) else {
            return false;
        };
        entry.poisoned || entry.writes.intersects(start, end)
    }
}

fn journal() -> &'static RwLock<Journal> {
    static JOURNAL: OnceLock<RwLock<Journal>> = OnceLock::new();
    JOURNAL.get_or_init(|| RwLock::new(Journal::default()))
}

fn journal_write() -> std::sync::RwLockWriteGuard<'static, Journal> {
    journal()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub fn note_write(memory: ObjectId, start: u64, end: u64) {
    if memory.is_none() || end <= start {
        return;
    }
    let _critical = crate::watch::fault_critical();
    journal_write().entry(memory).writes.insert(start, end);
    crate::watch::seed_pages_locked(memory, start, end);
}

pub fn poison(memory: ObjectId) {
    if memory.is_none() {
        return;
    }
    let _critical = crate::watch::fault_critical();
    journal_write().entry(memory).poisoned = true;
    crate::watch::seed_pages_locked(memory, 0, u64::MAX);
}

pub fn note_bda_binding(memory: ObjectId) {
    if memory.is_none() {
        return;
    }
    let _critical = crate::watch::fault_critical();
    let poisoned = {
        let mut journal = journal_write();
        if journal.shader_writes_seen {
            journal.entry(memory).poisoned = true;
            true
        } else {
            journal.suspects.insert(memory);
            false
        }
    };
    if poisoned {
        crate::watch::seed_pages_locked(memory, 0, u64::MAX);
    }
}

pub fn note_shader_writes() {
    let _critical = crate::watch::fault_critical();
    let suspects = {
        let mut journal = journal_write();
        if journal.shader_writes_seen {
            return;
        }
        journal.shader_writes_seen = true;
        let suspects = std::mem::take(&mut journal.suspects);
        for memory in &suspects {
            journal.entry(*memory).poisoned = true;
        }
        suspects
    };
    for memory in suspects {
        crate::watch::seed_pages_locked(memory, 0, u64::MAX);
    }
}

fn disabled() -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    *DISABLED.get_or_init(|| std::env::var_os("LAMPAS_WRITER_DISABLE").is_some())
}

pub fn poisoned(memory: ObjectId) -> bool {
    journal_write()
        .memories
        .get(&memory)
        .is_some_and(|entry| entry.poisoned)
}

pub fn verdict(memory: ObjectId, start: u64, end: u64) -> Verdict {
    if disabled() {
        return Verdict::Unproven;
    }
    let mut journal = journal_write();
    if journal.unproven(memory, start, end) {
        return Verdict::Unproven;
    }
    if !journal.class_is_cached(memory) {
        return Verdict::Unproven;
    }
    Verdict::Proven
}

pub fn forget(memory: ObjectId) {
    let mut journal = journal_write();
    journal.memories.remove(&memory);
    journal.suspects.remove(&memory);
}

pub fn reset() {
    *journal_write() = Journal::default();
    stats_reset();
}

#[derive(Default)]
pub struct ScanStats {
    pub fast_pages: AtomicU64,
    pub slow_pages: AtomicU64,
    pub fast_bytes: AtomicU64,
    pub slow_bytes: AtomicU64,
    pub scans: AtomicU64,
}

fn stats() -> &'static ScanStats {
    static STATS: OnceLock<ScanStats> = OnceLock::new();
    STATS.get_or_init(ScanStats::default)
}

fn stats_reset() {
    let stats = stats();
    stats.fast_pages.store(0, Ordering::Relaxed);
    stats.slow_pages.store(0, Ordering::Relaxed);
    stats.fast_bytes.store(0, Ordering::Relaxed);
    stats.slow_bytes.store(0, Ordering::Relaxed);
    stats.scans.store(0, Ordering::Relaxed);
}

pub fn account_page(fast: bool, bytes: u64) {
    let stats = stats();
    if fast {
        stats.fast_pages.fetch_add(1, Ordering::Relaxed);
        stats.fast_bytes.fetch_add(bytes, Ordering::Relaxed);
    } else {
        stats.slow_pages.fetch_add(1, Ordering::Relaxed);
        stats.slow_bytes.fetch_add(bytes, Ordering::Relaxed);
    }
}

pub fn account_scan() {
    stats().scans.fetch_add(1, Ordering::Relaxed);
}

pub fn report() -> String {
    let stats = stats();
    let scans = stats.scans.load(Ordering::Relaxed);
    let fast_pages = stats.fast_pages.load(Ordering::Relaxed);
    let slow_pages = stats.slow_pages.load(Ordering::Relaxed);
    let fast_bytes = stats.fast_bytes.load(Ordering::Relaxed);
    let slow_bytes = stats.slow_bytes.load(Ordering::Relaxed);
    let total = fast_pages + slow_pages;
    let rate = if total == 0 {
        0.0
    } else {
        fast_pages as f64 * 100.0 / total as f64
    };
    format!(
        "writer proof: {scans} scans, {fast_pages} fast pages ({rate:.1}%) vs {slow_pages} slow pages, fast bytes {fast_bytes}, slow bytes {slow_bytes}"
    )
}

pub fn memory_summary(memory: ObjectId) -> String {
    let mut journal = journal_write();
    let Some(entry) = journal.memories.get_mut(&memory) else {
        return format!("memory #{}: no recorded device writes", memory.raw());
    };
    let mut ranges = entry.writes.ranges.clone();
    crate::sparse::merge_ranges(&mut ranges);
    let covered: u64 = ranges.iter().map(|(lo, hi)| hi - lo).sum();
    format!(
        "memory #{}: {} written bytes across {} ranges{}{}",
        memory.raw(),
        if entry.writes.whole {
            "whole".to_owned()
        } else {
            covered.to_string()
        },
        ranges.len(),
        if entry.poisoned { ", poisoned" } else { "" },
        match entry.class.cached {
            Some(true) => ", host cached",
            Some(false) => ", host uncached",
            None => "",
        },
    )
}

pub fn memories() -> Vec<ObjectId> {
    journal_write().memories.keys().copied().collect()
}

pub fn poisoned_memories() -> Vec<ObjectId> {
    journal_write()
        .memories
        .iter()
        .filter_map(|(&memory, entry)| entry.poisoned.then_some(memory))
        .collect()
}
