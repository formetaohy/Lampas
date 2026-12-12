use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use lampas_core::ObjectId;

#[cfg(windows)]
#[path = "watch_windows.rs"]
mod platform;
#[cfg(not(windows))]
#[path = "watch_posix.rs"]
mod platform;

const PROTECTED: u8 = 0;
const OPEN: u8 = 1;
const SCANNING: u8 = 2;
const DIRTY: u8 = 3;
const GAP_MERGE_TOLERANCE: u64 = 256;

#[derive(Clone)]
pub struct Mapping {
    pub offset: u64,
    pub size: u64,
    pub real: usize,
}

impl Mapping {
    fn end(&self) -> u64 {
        self.offset.saturating_add(self.size)
    }
}

pub struct Watch {
    memory: ObjectId,
    size: u64,
    shadow: platform::Block,
    baseline: platform::LazyBlock,
    states: Vec<AtomicU8>,
    baselined: Vec<AtomicU8>,
    open: AtomicUsize,
    scan: Mutex<()>,
    mappings: Mutex<Vec<Mapping>>,
    dirty: Mutex<Vec<usize>>,
}

impl Watch {
    fn real_spans(&self, start: u64, end: u64, mappings: &[Mapping]) -> Vec<(u64, u64, usize)> {
        let mut spans = Vec::new();
        for mapping in mappings {
            let first = start.max(mapping.offset);
            let last = end.min(mapping.end());
            if last <= first {
                continue;
            }
            let delta = usize::try_from(first - mapping.offset).unwrap_or(0);
            spans.push((first, last, mapping.real.wrapping_add(delta)));
        }
        spans
    }

    fn seed_page(&self, page: usize, mappings: &[Mapping]) {
        let start = page as u64 * platform::page_size();
        let end = (start + platform::page_size()).min(self.size);
        let page_offset = page * platform::page_size() as usize;
        let length = usize::try_from(end - start).unwrap_or(0);
        if length == 0 {
            return;
        }
        self.baseline.commit_page(page);
        unsafe {
            std::ptr::write_bytes(self.baseline.ops().add(page_offset), 0, length);
        }
        for (first, last, real) in self.real_spans(start, end, mappings) {
            let delta = usize::try_from(first - start).unwrap_or(0);
            let span = usize::try_from(last - first).unwrap_or(0);
            if span == 0 {
                continue;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    real as *const u8,
                    self.baseline.ops().add(page_offset + delta),
                    span,
                );
            }
        }
        self.baselined[page].store(1, Ordering::Release);
    }

    fn refresh_page(&self, page: usize, mappings: &[Mapping]) {
        let start = page as u64 * platform::page_size();
        let end = (start + platform::page_size()).min(self.size);
        let page_offset = page * platform::page_size() as usize;
        for (first, last, real) in self.real_spans(start, end, mappings) {
            let delta = usize::try_from(first - start).unwrap_or(0);
            let length = usize::try_from(last - first).unwrap_or(0);
            if length == 0 {
                continue;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    real as *const u8,
                    self.shadow.ops().add(page_offset + delta),
                    length,
                );
            }
        }
        let (_, full) = coverage(start, end, mappings);
        let proven = crate::writerproof::verdict(self.memory, start, end).fast();
        if !proven || !full {
            self.seed_page(page, mappings);
        } else {
            self.baselined[page].store(0, Ordering::Release);
        }
    }

    fn baseline_seeded(&self, page: usize) -> bool {
        self.baselined[page].load(Ordering::Acquire) != 0
    }

    fn queue_dirty(&self, page: usize) {
        self.dirty
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(page);
    }
}

impl Drop for Watch {
    fn drop(&mut self) {
        let mut registry = registry()
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let base = self.shadow.app() as usize;
        if registry
            .get(&base)
            .is_some_and(|existing| std::ptr::eq(Arc::as_ptr(existing), self))
        {
            registry.remove(&base);
            memory_index()
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .remove(&self.memory);
        }
    }
}

fn registry() -> &'static RwLock<BTreeMap<usize, Arc<Watch>>> {
    static REGISTRY: OnceLock<RwLock<BTreeMap<usize, Arc<Watch>>>> = OnceLock::new();
    REGISTRY.get_or_init(|| RwLock::new(BTreeMap::new()))
}

fn memory_index() -> &'static RwLock<std::collections::HashMap<ObjectId, usize>> {
    static INDEX: OnceLock<RwLock<std::collections::HashMap<ObjectId, usize>>> = OnceLock::new();
    INDEX.get_or_init(|| RwLock::new(std::collections::HashMap::new()))
}

fn open_watches() -> &'static AtomicUsize {
    static OPEN: AtomicUsize = AtomicUsize::new(0);
    &OPEN
}

pub fn any_open() -> bool {
    open_watches().load(Ordering::Acquire) != 0
}

fn fault_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

pub(crate) fn fault_critical() -> MutexGuard<'static, ()> {
    fault_lock()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

fn lookup(address: usize) -> Option<(Arc<Watch>, usize)> {
    let registry = registry()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let (_, watch) = registry.range(..=address).next_back()?;
    let base = watch.shadow.app() as usize;
    let size = usize::try_from(watch.size).unwrap_or(usize::MAX);
    if address < base || address >= base.saturating_add(size) {
        return None;
    }
    Some((Arc::clone(watch), address - base))
}

fn find(memory: ObjectId) -> Option<Arc<Watch>> {
    let base = *memory_index()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&memory)?;
    registry()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&base)
        .cloned()
}

fn faulted(address: usize) -> bool {
    let Some((watch, delta)) = lookup(address) else {
        return false;
    };
    let _critical = fault_critical();
    let page = delta / platform::page_size() as usize;
    let Some(state) = watch.states.get(page) else {
        return false;
    };
    match state.load(Ordering::Acquire) {
        PROTECTED => {
            let mappings = watch
                .mappings
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            watch.refresh_page(page, &mappings);
            watch.shadow.open_page(page);
            drop(mappings);
            state.store(OPEN, Ordering::Release);
            if watch.open.fetch_add(1, Ordering::AcqRel) == 0 {
                open_watches().fetch_add(1, Ordering::AcqRel);
            }
            watch.queue_dirty(page);
            true
        }
        SCANNING => {
            state.store(DIRTY, Ordering::Release);
            watch.shadow.open_page(page);
            true
        }
        OPEN => {
            watch.shadow.open_page(page);
            true
        }
        _ => false,
    }
}

fn install() {
    platform::install();
}

pub fn map(
    memory: ObjectId,
    allocation: u64,
    offset: u64,
    size: u64,
    real: usize,
) -> Option<usize> {
    install();
    if size == 0 || real == 0 || allocation == 0 {
        return None;
    }
    let watch = match find(memory) {
        Some(watch) => watch,
        None => {
            let shadow = platform::Block::create(allocation)?;
            let baseline = platform::LazyBlock::create(allocation)?;
            let states = (0..allocation.div_ceil(platform::page_size()))
                .map(|_| AtomicU8::new(PROTECTED))
                .collect();
            let baselined = (0..allocation.div_ceil(platform::page_size()))
                .map(|_| AtomicU8::new(0))
                .collect();
            let watch = Arc::new(Watch {
                memory,
                size: allocation,
                shadow,
                baseline,
                states,
                baselined,
                open: AtomicUsize::new(0),
                scan: Mutex::new(()),
                mappings: Mutex::new(Vec::new()),
                dirty: Mutex::new(Vec::new()),
            });
            let base = watch.shadow.app() as usize;
            let mut registry = registry()
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match registry.get(&base).cloned() {
                Some(existing) => existing,
                None => {
                    registry.insert(base, Arc::clone(&watch));
                    memory_index()
                        .write()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .insert(memory, base);
                    watch
                }
            }
        }
    };
    watch
        .mappings
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .push(Mapping { offset, size, real });
    let base = watch.shadow.app() as usize;
    Some(base.wrapping_add(usize::try_from(offset).ok()?))
}

pub struct Sweep {
    writes: Vec<(ObjectId, u64, Vec<u8>)>,
    pub uncovered: Vec<(ObjectId, u64, u64)>,
    pub overlapping: Vec<(ObjectId, u64, u64)>,
}

impl Sweep {
    pub fn writes(&self) -> &[(ObjectId, u64, Vec<u8>)] {
        &self.writes
    }

    pub fn is_empty(&self) -> bool {
        self.writes.is_empty()
    }

    pub fn empty() -> Self {
        Self {
            writes: Vec::new(),
            uncovered: Vec::new(),
            overlapping: Vec::new(),
        }
    }
}

pub(crate) fn seed_pages_locked(memory: ObjectId, start: u64, end: u64) {
    if end <= start {
        return;
    }
    let Some(watch) = find(memory) else {
        return;
    };
    let mappings = watch
        .mappings
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clone();
    let page_size = platform::page_size();
    let first_page = usize::try_from(start / page_size).unwrap_or(0);
    let last_page = usize::try_from(end.saturating_sub(1) / page_size).unwrap_or(usize::MAX);
    for page in first_page..=last_page.min(watch.states.len().saturating_sub(1)) {
        if watch.baseline_seeded(page) {
            continue;
        }
        watch.seed_page(page, &mappings);
    }
}

pub fn read_shadow(memory: ObjectId, offset: u64, len: u64) -> Option<Vec<u8>> {
    let watch = find(memory)?;
    if len == 0 {
        return Some(Vec::new());
    }
    if offset.saturating_add(len) > watch.size {
        return None;
    }
    let start = usize::try_from(offset).ok()?;
    let length = usize::try_from(len).ok()?;
    let base = watch.shadow.ops();
    let slice = unsafe { std::slice::from_raw_parts(base.add(start), length) };
    Some(slice.to_vec())
}

pub fn scan() -> Sweep {
    if !any_open() {
        return Sweep::empty();
    }
    let watches: Vec<Arc<Watch>> = {
        let registry = registry()
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        registry.values().cloned().collect()
    };
    let mut sweep = Sweep::empty();
    for watch in watches {
        scan_watch(&watch, &mut sweep);
    }
    sweep
}

pub fn scan_memory(memory: ObjectId) -> Sweep {
    let Some(watch) = find(memory) else {
        return Sweep::empty();
    };
    let mut sweep = Sweep::empty();
    scan_watch(&watch, &mut sweep);
    sweep
}

pub fn finish(memory: ObjectId) -> Sweep {
    let sweep = scan_memory(memory);
    let Some(watch) = find(memory) else {
        return sweep;
    };
    {
        let mut mappings = watch
            .mappings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        mappings.clear();
    }
    if watch
        .mappings
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .is_empty()
    {
        let mut registry = registry()
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let base = watch.shadow.app() as usize;
        if registry
            .get(&base)
            .is_some_and(|existing| Arc::ptr_eq(existing, &watch))
        {
            registry.remove(&base);
            memory_index()
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .remove(&memory);
        }
    }
    sweep
}

fn collect_diff(
    shadow: &[u8],
    baseline: &[u8],
    base: u64,
    tolerance: usize,
    segments: &mut Vec<(u64, usize, usize)>,
) {
    let length = shadow.len().min(baseline.len());
    let mut index = 0usize;
    while index < length {
        let mismatch = if index + 8 <= length {
            let left = u64::from_le_bytes(shadow[index..index + 8].try_into().expect("lane"));
            let right = u64::from_le_bytes(baseline[index..index + 8].try_into().expect("lane"));
            let xor = left ^ right;
            if xor == 0 {
                index += 8;
                continue;
            }
            (xor.trailing_zeros() / 8) as usize
        } else if shadow[index] != baseline[index] {
            0
        } else {
            index += 1;
            continue;
        };
        let first = index + mismatch;
        let mut last_diff = first;
        index = first + 1;
        while index < length {
            if shadow[index] != baseline[index] {
                last_diff = index;
            } else if index - last_diff > tolerance {
                break;
            }
            index += 1;
        }
        segments.push((base + first as u64, first, last_diff + 1));
        index = last_diff + 1;
    }
}

fn coverage(start: u64, end: u64, mappings: &[Mapping]) -> (bool, bool) {
    let mut spans: Vec<(u64, u64)> = mappings
        .iter()
        .filter_map(|mapping| {
            let first = start.max(mapping.offset);
            let last = end.min(mapping.end());
            (last > first).then_some((first, last))
        })
        .collect();
    spans.sort_unstable();
    let mut covered = false;
    let mut full = true;
    let mut cursor = start;
    for (first, last) in spans {
        if first > cursor {
            full = false;
        }
        covered = true;
        cursor = cursor.max(last);
    }
    if cursor < end {
        full = false;
    }
    (covered, full && covered)
}

struct PageScan {
    page: usize,
    segments: Vec<(u64, Vec<u8>)>,
}

fn scan_watch(watch: &Arc<Watch>, sweep: &mut Sweep) {
    let _serial = watch
        .scan
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if watch.open.load(Ordering::Acquire) == 0 {
        return;
    }
    let mut candidates: Vec<usize> = std::mem::take(
        &mut *watch
            .dirty
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()),
    );
    candidates.sort_unstable();
    candidates.dedup();
    let claimed: Vec<(usize, bool)>;
    let mappings: Vec<Mapping>;
    {
        let _critical = fault_critical();
        mappings = watch
            .mappings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let mut pages = Vec::new();
        for page in candidates {
            if !matches!(watch.states[page].load(Ordering::Acquire), OPEN | DIRTY) {
                continue;
            }
            watch.shadow.seal_page(page);
            if watch.states[page]
                .compare_exchange(OPEN, SCANNING, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
                || watch.states[page]
                    .compare_exchange(DIRTY, SCANNING, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
            {
                pages.push(page);
            }
        }
        if pages.is_empty() {
            return;
        }
        crate::writerproof::account_scan();
        let mut claimed_pages = Vec::with_capacity(pages.len());
        for page in pages {
            let start = page as u64 * platform::page_size();
            let end = (start + platform::page_size()).min(watch.size);
            let (covered, full) = coverage(start, end, &mappings);
            let proven = crate::writerproof::verdict(watch.memory, start, end).fast();
            let fast = proven && full && covered;
            if !fast && !watch.baseline_seeded(page) {
                watch.seed_page(page, &mappings);
            }
            claimed_pages.push((page, fast));
        }
        claimed = claimed_pages;
    }
    let mut scans: Vec<PageScan> = Vec::new();
    for &(page, use_real_reference) in &claimed {
        let start = page as u64 * platform::page_size();
        let end = (start + platform::page_size()).min(watch.size);
        let length = usize::try_from(end - start).unwrap_or(0);
        if length == 0 {
            continue;
        }
        crate::writerproof::account_page(use_real_reference, length as u64);
        let page_size = platform::page_size() as usize;
        let shadow =
            unsafe { std::slice::from_raw_parts(watch.shadow.ops().add(page * page_size), length) };
        let mut segments = Vec::new();
        if use_real_reference {
            let mut pieces: Vec<(u64, Vec<u8>)> = Vec::new();
            for (first, last, real) in watch.real_spans(start, end, &mappings) {
                if last <= first {
                    continue;
                }
                let lower = usize::try_from(first - start).unwrap_or(0);
                let upper = usize::try_from(last - start).unwrap_or(0);
                let reference =
                    unsafe { std::slice::from_raw_parts(real as *const u8, upper - lower) };
                let slice = &shadow[lower..upper];
                let mut spans: Vec<(u64, usize, usize)> = Vec::new();
                collect_diff(slice, reference, first, 64, &mut spans);
                for (base, first, last) in spans {
                    pieces.push((base, slice[first..last].to_vec()));
                }
            }
            pieces.sort_unstable_by_key(|(base, _)| *base);
            pieces.dedup();
            segments.append(&mut pieces);
        } else {
            let baseline = unsafe {
                std::slice::from_raw_parts(watch.baseline.ops().add(page * page_size), length)
            };
            let mut spans: Vec<(u64, usize, usize)> = Vec::new();
            collect_diff(shadow, baseline, start, 0, &mut spans);
            for (base, first, last) in spans {
                segments.push((base, shadow[first..last].to_vec()));
            }
        }
        scans.push(PageScan { page, segments });
    }
    let mut segments: Vec<(u64, Vec<u8>)> = Vec::new();
    for scan in &scans {
        for (base, bytes) in &scan.segments {
            segments.push((*base, bytes.clone()));
        }
    }
    segments.sort_unstable_by_key(|(start, _)| *start);
    let mut runs: Vec<(u64, Vec<u8>)> = Vec::with_capacity(segments.len());
    for (start, bytes) in segments {
        match runs.last_mut() {
            Some((tail_start, tail_bytes)) => {
                let tail_end = tail_start.saturating_add(tail_bytes.len() as u64);
                if tail_end >= start {
                    let overlap =
                        usize::try_from((tail_end - start).min(bytes.len() as u64)).unwrap_or(0);
                    tail_bytes.extend_from_slice(&bytes[overlap..]);
                    continue;
                }
                let gap = start - tail_end;
                if gap <= GAP_MERGE_TOLERANCE {
                    let fill_start = usize::try_from(tail_end).unwrap_or(0);
                    let fill_len = usize::try_from(gap).unwrap_or(0);
                    let base = watch.shadow.ops();
                    if fill_start.saturating_add(fill_len)
                        <= usize::try_from(watch.size).unwrap_or(0)
                    {
                        let fill =
                            unsafe { std::slice::from_raw_parts(base.add(fill_start), fill_len) };
                        tail_bytes.extend_from_slice(fill);
                        tail_bytes.extend_from_slice(&bytes);
                        continue;
                    }
                }
                runs.push((start, bytes));
            }
            _ => runs.push((start, bytes)),
        }
    }
    let segments = runs;
    if !segments.is_empty() {
        let started = std::time::Instant::now();
        let mut waited = false;
        for control in crate::state::reads_referencing_memory(watch.memory) {
            control.wait_signaled();
            waited = true;
        }
        if waited {
            crate::state::account_gate(started.elapsed());
        }
    }
    let mut written: Vec<(u64, u64)> = Vec::new();
    for (start, bytes) in &segments {
        let end = start.saturating_add(bytes.len() as u64);
        for (first, last, real) in watch.real_spans(*start, end, &mappings) {
            let lower = usize::try_from(first - start).unwrap_or(0);
            let upper = usize::try_from(last - start).unwrap_or(0);
            if upper <= lower || upper > bytes.len() {
                continue;
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes[lower..upper].as_ptr(),
                    real as *mut u8,
                    upper - lower,
                );
            }
            written.push((first, last));
        }
        let covered = watch
            .real_spans(*start, end, &mappings)
            .iter()
            .fold(0u64, |total, (first, last, _)| total + (last - first));
        if covered < end - start {
            sweep.uncovered.push((watch.memory, *start, end));
        }
        let offset = usize::try_from(*start).unwrap_or(0);
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                watch.baseline.ops().add(offset),
                bytes.len(),
            );
        }
        for (first, last) in crate::writerproof::device_write_overlaps(watch.memory, *start, end) {
            sweep.overlapping.push((watch.memory, first, last));
        }
    }
    {
        let _critical = fault_critical();
        let mut reprotect = Vec::new();
        let mut release = Vec::new();
        let mut reopen = Vec::new();
        for scan in &scans {
            let page = scan.page;
            let state = &watch.states[page];
            match state.load(Ordering::Acquire) {
                SCANNING => {
                    state.store(PROTECTED, Ordering::Release);
                    if watch.open.fetch_sub(1, Ordering::AcqRel) == 1 {
                        open_watches().fetch_sub(1, Ordering::AcqRel);
                    }
                    reprotect.push(page);
                    if watch.baseline_seeded(page) {
                        release.push(page);
                    }
                }
                DIRTY => {
                    state.store(OPEN, Ordering::Release);
                    reopen.push(page);
                }
                _ => {}
            }
        }
        for page in reopen {
            watch.shadow.open_page(page);
            watch.queue_dirty(page);
        }
        watch.shadow.discard_pages(&reprotect);
        watch.baseline.release_pages(&release);
    }
    if !written.is_empty()
        && let Some(domain) = crate::coherence::memory_domain(watch.memory)
    {
        let windows: Vec<(u64, u64)> = mappings
            .iter()
            .map(|mapping| (mapping.offset, mapping.end()))
            .collect();
        domain.flush(written, &windows);
    }
    for (start, bytes) in segments {
        sweep.writes.push((watch.memory, start, bytes));
    }
}
