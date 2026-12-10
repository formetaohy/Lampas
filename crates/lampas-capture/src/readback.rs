use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::c_void;
use std::sync::Arc;

use ash::vk::{self, Handle};
use lampas_core::ObjectId;
use lampas_core::binary::PayloadSink;
use lampas_format::{ChunkSpool, SpoolTarget, ids};
use lampas_image::{AspectLayout, ImageAspect, PixelFormat};
use lampas_model::Record;
use lampas_model::vulkan::layout::{
    LayoutRange, REMAINING_ARRAY_LAYERS, REMAINING_MIP_LEVELS, UNDEFINED_LAYOUT,
};
use lampas_model::vulkan::{
    Content, ContentLayer, ContentSamples, ContentSnapshot, ContentStage, LayerData,
    SubresourceRange,
};

use crate::ffi::{DeviceNext, InstanceNext};
use crate::memory::HostMemory;
use crate::state::DeviceFeatures;
use crate::state::tables;

const SUBRESOURCE_ALIGNMENT: u64 = 16;
const STAGING_TIERS: [u64; 4] = [4 << 20, 16 << 20, 64 << 20, 256 << 20];
const STAGING_MAX_BLOCKS: u64 = 8;
const FENCE_TIMEOUT_NANOSECONDS: u64 = 10_000_000_000;
const STAGING_BUDGET_BYTES: u64 = 1 << 30;

pub const STAGING_BUDGET_MEGABYTES: u64 = STAGING_BUDGET_BYTES >> 20;

pub enum Staged {
    Ready(Pending),
    Deferred,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferRequest {
    pub id: ObjectId,
    pub buffer: vk::Buffer,
    pub size: u64,
    pub host_read: Option<(vk::DeviceMemory, u64)>,
}

#[derive(Clone, Debug)]
pub struct MemoryRequest {
    pub id: ObjectId,
    pub memory: vk::DeviceMemory,
    pub ranges: Vec<(u64, u64)>,
}

#[derive(Clone, Copy)]
struct MemoryChunk {
    id: ObjectId,
    memory: vk::DeviceMemory,
    range_offset: u64,
    index: usize,
}

struct Plan {
    buffers: Vec<Placement<BufferRequest>>,
    images: Vec<Placement<ImageRequest>>,
    memories: Vec<Placement<MemoryChunk>>,
    total: u64,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Route {
    Device,
    Host,
}

#[derive(Clone)]
pub struct ImageRequest {
    pub id: ObjectId,
    pub image: vk::Image,
    pub vk_format: vk::Format,
    pub format: PixelFormat,
    pub aspect: ImageAspect,
    pub layout: AspectLayout,
    pub extent: [u32; 3],
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub sampled: bool,
    pub mutable: bool,
    pub device: Vec<LayoutRange>,
    pub host: Vec<LayoutRange>,
    pub memory: Option<HostMemory>,
    pub subresources: Option<Arc<lampas_model::vulkan::LinearImageMemory>>,
    pub host_unreachable: bool,
}

impl ImageRequest {
    fn content_layouts(&self) -> impl Iterator<Item = LayoutRange> + '_ {
        self.device.iter().chain(self.host.iter()).copied()
    }
}

pub struct Snapshot {
    pub spool: SpoolTarget,
    pub device: vk::Device,
    pub ash: Arc<ash::Device>,
    pub next: Arc<DeviceNext>,
    pub instance: InstanceNext,
    pub physical_device: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pub family: u32,
    pub graphics: bool,
    pub set_device_loader_data: Option<crate::ffi::SetDeviceLoaderData>,
    pub features: DeviceFeatures,
    pub buffers: Vec<BufferRequest>,
    pub images: Vec<ImageRequest>,
    pub memories: Vec<MemoryRequest>,
}

pub struct Captured {
    pub content: Content,
    pub layouts: Vec<LayoutRange>,
    pub completeness: lampas_model::vulkan::Completeness,
}

pub struct CaptureJob {
    pub snapshots: Vec<Snapshot>,
    pub queries: Vec<crate::query::Request>,
    pub warnings: Vec<String>,
    pub stage: ContentStage,
    pub frame_index: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct SlotId {
    pub device: usize,
    pub family: u32,
    pub index: usize,
}

#[derive(Clone)]
struct Placement<T> {
    request: T,
    route: Route,
    mip_level: u32,
    array_layer: u32,
    sample: u32,
    offset: u64,
    size: u64,
    block: usize,
    block_offset: u64,
    segments: Vec<(u64, u64)>,
}

impl<T> Placement<T> {
    fn full_segments(size: u64) -> Vec<(u64, u64)> {
        if size == 0 {
            Vec::new()
        } else {
            vec![(0, size)]
        }
    }
}

struct ImageGroup<'a> {
    request: &'a ImageRequest,
    placements: Vec<&'a Placement<ImageRequest>>,
    aspects: Vec<ImageAspect>,
    device: Vec<LayoutRange>,
    host: Vec<LayoutRange>,
}

impl ImageGroup<'_> {
    fn has_device(&self) -> bool {
        !self.device.is_empty()
    }

    fn route(&self, route: Route) -> impl Iterator<Item = &Placement<ImageRequest>> {
        self.placements
            .iter()
            .filter(move |placement| placement.route == route)
            .copied()
    }

    fn contents(&self) -> Vec<LayoutRange> {
        let mut layouts: Vec<LayoutRange> = self
            .placements
            .iter()
            .flat_map(|placement| placement.request.content_layouts())
            .collect();
        layouts.sort_by_key(layout_key);
        layouts.dedup();
        layouts
    }
}

fn layout_key(layout: &LayoutRange) -> (u32, u32, u32) {
    (
        layout.range.aspect,
        layout.range.base_mip_level,
        layout.range.base_array_layer,
    )
}

struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    host_coherent: bool,
    size: u64,
}

struct CommandSlot {
    pool: vk::CommandPool,
    buffer: vk::CommandBuffer,
    fence: vk::Fence,
    descriptors: vk::DescriptorPool,
}

pub const SLOT_FREE: u8 = 0;
pub const SLOT_RECORDING: u8 = 1;
pub const SLOT_GPU_IN_FLIGHT: u8 = 2;
pub const SLOT_READING: u8 = 3;

pub type SlotState = Arc<std::sync::atomic::AtomicU8>;

fn slot_state(state: &SlotState) -> u8 {
    state.load(std::sync::atomic::Ordering::Acquire)
}

fn slot_transition(state: &SlotState, next: u8) {
    state.store(next, std::sync::atomic::Ordering::Release);
}

struct Slot {
    stagings: Vec<Staging>,
    commands: Option<CommandSlot>,
    pending_views: Vec<vk::ImageView>,
    pending_buffers: Vec<vk::Buffer>,
    state: SlotState,
    poisoned: bool,
}

impl Slot {
    fn suits(&self, sizes: &[u64]) -> bool {
        slot_state(&self.state) == SLOT_FREE
            && !self.poisoned
            && self.stagings.len() >= sizes.len()
            && sizes
                .iter()
                .enumerate()
                .all(|(index, size)| self.stagings[index].size >= *size)
    }

    fn bytes(&self) -> u64 {
        self.stagings
            .iter()
            .map(|staging| staging.size)
            .fold(0u64, u64::saturating_add)
    }
}

pub struct Domain {
    pools: HashMap<(usize, u32), Pool>,
    executor: Option<crate::executor::Executor>,
    pub contents: ChunkSpool,
    content_sequence: u64,
    discarded: BTreeSet<u64>,
    content_snapshots: u64,
    readback_bytes: u64,
    content_nanos: u64,
}

impl Domain {
    pub fn new() -> Self {
        Self {
            pools: HashMap::new(),
            executor: None,
            contents: ChunkSpool::new(&tables().spool),
            content_sequence: 0,
            discarded: BTreeSet::new(),
            content_snapshots: 0,
            readback_bytes: 0,
            content_nanos: 0,
        }
    }

    fn account(&mut self, elapsed: std::time::Duration) {
        self.content_nanos = self
            .content_nanos
            .saturating_add(elapsed.as_nanos().min(u128::from(u64::MAX)) as u64);
    }

    pub fn counters(&self) -> (u64, u64, u64) {
        (
            self.content_snapshots,
            self.readback_bytes,
            self.content_nanos,
        )
    }

    pub fn discard(&mut self, sequence: u64) {
        self.discarded.insert(sequence);
    }

    pub fn read_controls(
        &self,
        hazard: impl Fn(&crate::executor::Flight) -> bool,
    ) -> Vec<Arc<crate::executor::ReadControl>> {
        match self.executor.as_ref() {
            Some(executor) => executor.shared().referencing(hazard),
            None => Vec::new(),
        }
    }

    pub fn stage_job(&mut self, job: CaptureJob, warnings: Vec<String>) -> Option<u64> {
        let started = std::time::Instant::now();
        self.drain_content();
        let stage = job.stage;
        let mut pending = Pending::new(stage, job.frame_index, &tables().spool);
        let mut messages = job.warnings;
        messages.extend(warnings);
        let memory_maps = tables().memory_maps_read();
        for snapshot in &job.snapshots {
            let key = (snapshot.device.as_raw() as usize, snapshot.family);
            loop {
                let busy = self
                    .pools
                    .values()
                    .map(Pool::busy_bytes)
                    .fold(0u64, u64::saturating_add);
                let pool = self.pools.entry(key).or_default();
                match snapshot.stage(
                    pool,
                    &memory_maps.memory_maps,
                    stage,
                    job.frame_index,
                    &mut messages,
                    busy,
                ) {
                    Staged::Ready(staged) => {
                        pending.merge(staged);
                        break;
                    }
                    Staged::Deferred => {
                        if !self.content_in_flight() {
                            messages.push(format!(
                                "content snapshot on vk device 0x{:x} needed more than the {} MiB staging budget in one frame, so the capture exceeded it instead of waiting for readbacks that were not in flight",
                                snapshot.device.as_raw(),
                                STAGING_BUDGET_MEGABYTES
                            ));
                            let pool = self.pools.entry(key).or_default();
                            let Staged::Ready(staged) = snapshot.stage(
                                pool,
                                &memory_maps.memory_maps,
                                stage,
                                job.frame_index,
                                &mut messages,
                                0,
                            ) else {
                                unreachable!("lampas staging without a budget always proceeds");
                            };
                            pending.merge(staged);
                            break;
                        }
                        self.wait_earliest();
                    }
                }
            }
        }
        drop(memory_maps);
        pending.warnings = messages;
        let executor = self
            .executor
            .get_or_insert_with(crate::executor::Executor::new);
        let sequence = executor.submit(pending);
        self.account(started.elapsed());
        Some(sequence)
    }

    fn wait_earliest(&mut self) {
        let sequence = self.content_sequence;
        let Some(executor) = self.executor.as_mut() else {
            return;
        };
        if let Some(resolved) = executor.wait(sequence) {
            self.content_sequence = sequence.saturating_add(1);
            self.append_resolved(resolved);
        }
    }

    fn content_in_flight(&self) -> bool {
        self.executor
            .as_ref()
            .is_some_and(|executor| executor.next_sequence() > self.content_sequence)
    }

    pub fn blocking_readbacks(&self, queue: usize) -> Vec<Arc<crate::executor::ReadControl>> {
        match self.executor.as_ref() {
            Some(executor) => executor.shared().blocking_reads(queue),
            None => Vec::new(),
        }
    }

    pub fn drain_content(&mut self) {
        let started = std::time::Instant::now();
        let mut drained = 0usize;
        loop {
            let sequence = self.content_sequence;
            let Some(executor) = self.executor.as_mut() else {
                break;
            };
            let Some(resolved) = executor.take(sequence) else {
                break;
            };
            self.content_sequence = sequence.saturating_add(1);
            self.append_resolved(resolved);
            drained = drained.saturating_add(1);
        }
        if drained > 0 {
            self.account(started.elapsed());
        }
    }

    pub fn join_content(&mut self) {
        let last = match self.executor.as_ref() {
            Some(executor) => executor.next_sequence(),
            None => return,
        };
        while self.content_sequence < last {
            let sequence = self.content_sequence;
            let Some(executor) = self.executor.as_mut() else {
                break;
            };
            let Some(resolved) = executor.wait(sequence) else {
                break;
            };
            self.content_sequence = sequence.saturating_add(1);
            self.append_resolved(resolved);
        }
        self.drain_content();
    }

    fn append_resolved(&mut self, resolved: crate::executor::Resolved) {
        let crate::executor::Resolved {
            sequence,
            stream,
            warnings,
            slots,
            poisoned,
            bytes,
            ..
        } = resolved;
        for slot in &slots {
            if let Some(pool) = self.pools.get_mut(&(slot.device, slot.family)) {
                pool.release(slot.index);
            }
        }
        for slot in &poisoned {
            if let Some(pool) = self.pools.get_mut(&(slot.device, slot.family)) {
                pool.poison(slot.index);
            }
        }
        let discarded = self.discarded.remove(&sequence);
        for message in warnings {
            crate::state::warning_now(message);
        }
        if discarded || bytes == 0 {
            return;
        }
        self.content_snapshots = self.content_snapshots.saturating_add(1);
        self.readback_bytes = self.readback_bytes.saturating_add(bytes);
        self.contents
            .merge(stream)
            .expect("lampas content stream append must succeed");
    }

    pub fn take_contents(&mut self) -> ChunkSpool {
        std::mem::replace(&mut self.contents, ChunkSpool::new(&tables().spool))
    }

    pub fn release(&mut self) {
        let registry = tables().registry_read();
        for ((device, _), pool) in std::mem::take(&mut self.pools) {
            if let Some(data) = registry.devices.get(&device) {
                pool.destroy(&data.ash);
            }
        }
        drop(registry);
        self.executor = None;
    }
}

pub fn readback() -> std::sync::MutexGuard<'static, Domain> {
    static DOMAIN: std::sync::OnceLock<std::sync::Mutex<Domain>> = std::sync::OnceLock::new();
    DOMAIN
        .get_or_init(|| std::sync::Mutex::new(Domain::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

#[derive(Default)]
pub struct Pool {
    slots: Vec<Slot>,
    extractor: Option<Result<lampas_multisample::Extractor, ()>>,
}

impl Pool {
    fn extractor(&mut self, device: &ash::Device) -> Option<&lampas_multisample::Extractor> {
        self.extractor
            .get_or_insert_with(|| lampas_multisample::Extractor::create(device).map_err(|_| ()))
            .as_ref()
            .ok()
    }

    pub fn release(&mut self, index: usize) {
        if let Some(slot) = self.slots.get_mut(index) {
            slot_transition(&slot.state, SLOT_FREE);
        }
    }

    pub fn poison(&mut self, index: usize) {
        if let Some(slot) = self.slots.get_mut(index) {
            slot.poisoned = true;
            slot_transition(&slot.state, SLOT_FREE);
        }
    }

    pub fn busy_bytes(&self) -> u64 {
        self.slots
            .iter()
            .filter(|slot| slot_state(&slot.state) != SLOT_FREE && !slot.poisoned)
            .map(Slot::bytes)
            .fold(0u64, u64::saturating_add)
    }

    pub fn total_bytes(&self) -> u64 {
        self.slots
            .iter()
            .flat_map(|slot| &slot.stagings)
            .map(|staging| staging.size)
            .fold(0u64, u64::saturating_add)
    }

    fn take_evictable(&mut self, excess: u64) -> Vec<Slot> {
        let mut evicted = Vec::new();
        let mut remaining = excess;
        for index in 0..self.slots.len() {
            if remaining == 0 {
                break;
            }
            let slot = &self.slots[index];
            if slot_state(&slot.state) != SLOT_FREE || slot.poisoned || slot.stagings.is_empty() {
                continue;
            }
            let released = slot
                .stagings
                .iter()
                .map(|staging| staging.size)
                .fold(0u64, u64::saturating_add);
            evicted.push(std::mem::replace(
                &mut self.slots[index],
                Slot {
                    stagings: Vec::new(),
                    commands: None,
                    pending_views: Vec::new(),
                    pending_buffers: Vec::new(),
                    state: Arc::new(std::sync::atomic::AtomicU8::new(SLOT_FREE)),
                    poisoned: false,
                },
            ));
            remaining = remaining.saturating_sub(released);
        }
        evicted
    }

    fn has_suitable(&self, sizes: &[u64]) -> bool {
        self.slots.iter().any(|slot| slot.suits(sizes))
    }

    fn claim(&mut self, sizes: &[u64]) -> Option<usize> {
        let index = self.slots.iter().position(|slot| slot.suits(sizes))?;
        slot_transition(&self.slots[index].state, SLOT_RECORDING);
        Some(index)
    }

    pub fn destroy(self, device: &ash::Device) {
        if let Some(Ok(extractor)) = &self.extractor {
            extractor.destroy(device);
        }
        for slot in self.slots {
            if slot.poisoned {
                continue;
            }
            for staging in slot.stagings {
                unsafe {
                    device.destroy_buffer(staging.buffer, None);
                    device.free_memory(staging.memory, None);
                }
            }
            for view in slot.pending_views {
                unsafe { device.destroy_image_view(view, None) };
            }
            for buffer in slot.pending_buffers {
                unsafe { device.destroy_buffer(buffer, None) };
            }
            if let Some(commands) = slot.commands {
                unsafe {
                    device.destroy_fence(commands.fence, None);
                    device.destroy_descriptor_pool(commands.descriptors, None);
                    device.destroy_command_pool(commands.pool, None);
                }
            }
        }
    }
}

pub struct Item {
    captured: Captured,
    layers: Vec<Option<LayerFeed>>,
    buffer: Option<Feed>,
    gaps: Vec<lampas_model::vulkan::ContentGap>,
    pub stitch: Stitch,
}

#[derive(Clone, Copy)]
pub struct SegmentPlacement {
    pub start: u64,
    pub length: u64,
    pub block: usize,
    pub block_offset: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum StitchLayer {
    Copy,
    Inherit,
    Partial,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LayerKey {
    Memory(u64, u64),
    Image(u32, u32, u32, u32),
}

#[derive(Clone)]
pub struct LayerStitch {
    pub key: LayerKey,
    pub decision: StitchLayer,
    pub segments: Vec<SegmentPlacement>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum BufferStitch {
    Copy,
    Inherit,
    Partial,
}

#[derive(Clone, Default)]
pub struct Stitch {
    pub buffer: Option<(BufferStitch, Vec<SegmentPlacement>)>,
    pub layers: Vec<LayerStitch>,
}

impl Stitch {
    pub fn needs_prepare(&self) -> bool {
        self.buffer.is_some() || !self.layers.is_empty()
    }
}

fn aspect_key(aspect: ImageAspect) -> u32 {
    aspect as u32
}

impl Item {
    pub fn apply_stitch(&mut self, prepared: Option<&Arc<PreparedRead>>) {
        if !self.stitch.needs_prepare() {
            return;
        }
        let stitch = std::mem::take(&mut self.stitch);
        let id = self.captured.content.resource();
        let mut refresh = crate::dirty::baseline_of(id).unwrap_or_default();
        if let Some((decision, segments)) = stitch.buffer {
            self.stitch_buffer(prepared, &mut refresh, decision, &segments);
        }
        for layer in stitch.layers {
            self.stitch_layer(prepared, &mut refresh, layer);
        }
        crate::dirty::update_baseline(id, |target| *target = refresh);
    }

    fn stitch_buffer(
        &mut self,
        prepared: Option<&Arc<PreparedRead>>,
        refresh: &mut crate::dirty::ResourceBaseline,
        decision: BufferStitch,
        segments: &[SegmentPlacement],
    ) {
        let baseline = refresh.clone();
        let Content::Buffer { data, .. } = &mut self.captured.content else {
            return;
        };
        let feed = self.buffer;
        match decision {
            BufferStitch::Copy => {
                if let Some(feed) = feed {
                    let prepared = prepared
                        .expect("lampas buffer copy stitch requires a prepared staging read");
                    let bytes = prepared.bytes(feed.block, feed.offset, feed.size).to_vec();
                    if !bytes.is_empty() {
                        refresh.buffer = Some(Arc::new(bytes));
                    }
                } else if !data.is_empty() {
                    refresh.buffer = Some(Arc::new(data.clone()));
                }
                return;
            }
            BufferStitch::Inherit => {
                if let Some(anchor) = &baseline.buffer {
                    *data = anchor.as_ref().clone();
                }
            }
            BufferStitch::Partial => {
                let mut bytes = baseline
                    .buffer
                    .as_ref()
                    .map(|bytes| bytes.as_ref().clone())
                    .unwrap_or_default();
                for segment in segments {
                    let prepared = prepared
                        .expect("lampas buffer partial stitch requires a prepared staging read");
                    let copied =
                        prepared.bytes(segment.block, segment.block_offset, segment.length);
                    let start = usize::try_from(segment.start).unwrap_or(usize::MAX);
                    let end = start.saturating_add(copied.len());
                    if end > bytes.len() {
                        bytes.resize(end, 0);
                    }
                    bytes[start..end].copy_from_slice(copied);
                }
                *data = bytes;
            }
        }
        self.buffer = None;
        if !data.is_empty() {
            refresh.buffer = Some(Arc::new(data.clone()));
        }
    }

    fn stitch_layer(
        &mut self,
        prepared: Option<&Arc<PreparedRead>>,
        refresh: &mut crate::dirty::ResourceBaseline,
        plan: LayerStitch,
    ) {
        let baseline = refresh.clone();
        let index = self.layer_position(plan.key);
        let feed = index.and_then(|index| self.layers.get(index).copied().flatten());
        let host = index.and_then(|index| self.host_layer(index));
        let anchor = match plan.key {
            LayerKey::Memory(offset, size) => baseline.memory_ranges.get(&(offset, size)),
            LayerKey::Image(aspect, mip, layer, sample) => {
                baseline.image_layers.get(&(aspect, mip, layer, sample))
            }
        };
        let bytes: Vec<u8> = match plan.decision {
            StitchLayer::Inherit => anchor
                .map(|bytes| bytes.as_ref().clone())
                .unwrap_or_default(),
            StitchLayer::Copy => match feed {
                Some(LayerFeed::Device(feed)) => prepared
                    .expect("lampas layer copy stitch requires a prepared staging read")
                    .bytes(feed.block, feed.offset, feed.size)
                    .to_vec(),
                Some(LayerFeed::Host { .. }) | None => host.map(<[u8]>::to_vec).unwrap_or_default(),
            },
            StitchLayer::Partial => {
                let mut bytes = anchor
                    .map(|bytes| bytes.as_ref().clone())
                    .unwrap_or_default();
                for segment in &plan.segments {
                    let copied_segment = prepared
                        .expect("lampas layer partial stitch requires a prepared staging read")
                        .bytes(segment.block, segment.block_offset, segment.length);
                    let start = usize::try_from(segment.start).unwrap_or(usize::MAX);
                    let end = start.saturating_add(copied_segment.len());
                    if end > bytes.len() {
                        bytes.resize(end, 0);
                    }
                    bytes[start..end].copy_from_slice(copied_segment);
                }
                bytes
            }
        };
        if !bytes.is_empty() || plan.decision != StitchLayer::Copy {
            match plan.key {
                LayerKey::Memory(offset, size) => {
                    refresh
                        .memory_ranges
                        .insert((offset, size), Arc::new(bytes.clone()));
                }
                LayerKey::Image(aspect, mip, layer, sample) => {
                    refresh
                        .image_layers
                        .insert((aspect, mip, layer, sample), Arc::new(bytes.clone()));
                }
            }
        }
        if plan.decision == StitchLayer::Copy {
            return;
        }
        if let Some(index) = index {
            let size = bytes.len() as u64;
            match &mut self.captured.content {
                Content::Image { layers, .. } => {
                    if let Some(entry) = layers.get_mut(index) {
                        entry.data = bytes;
                    }
                }
                Content::Memory { ranges, .. } => {
                    if let Some(entry) = ranges.get_mut(index) {
                        entry.data = bytes;
                    }
                }
                Content::Buffer { .. } => {}
            }
            if let Some(feed) = self.layers.get_mut(index) {
                *feed = Some(LayerFeed::Host { size });
            }
        }
    }

    fn host_layer(&self, layer: usize) -> Option<&[u8]> {
        match &self.captured.content {
            Content::Image { layers, .. } => layers.get(layer).map(|layer| layer.data.as_slice()),
            Content::Memory { ranges, .. } => ranges.get(layer).map(|range| range.data.as_slice()),
            Content::Buffer { data, .. } => Some(data.as_slice()),
        }
    }

    fn layer_position(&self, key: LayerKey) -> Option<usize> {
        match (&self.captured.content, key) {
            (Content::Image { layers, .. }, LayerKey::Image(aspect, mip, layer, sample)) => {
                layers.iter().position(|entry| {
                    aspect_key(entry.aspect) == aspect
                        && entry.mip_level == mip
                        && entry.array_layer == layer
                        && entry.sample == sample
                })
            }
            (Content::Memory { ranges, .. }, LayerKey::Memory(offset, _)) => {
                ranges.iter().position(|entry| entry.offset == offset)
            }
            _ => None,
        }
    }
}

impl Item {
    fn structurally_complete(&self) -> bool {
        match &self.captured.content {
            Content::Buffer { data, .. } => self.buffer.is_some() || !data.is_empty(),
            Content::Image { layers, .. } => {
                self.layers
                    .iter()
                    .zip(layers)
                    .all(|(feed, layer)| match feed {
                        Some(LayerFeed::Device(_)) => true,
                        Some(LayerFeed::Host { size }) => layer.data.len() as u64 == *size,
                        None => false,
                    })
            }
            Content::Memory { .. } => self.layers.iter().all(Option::is_some),
        }
    }

    fn push_gap(&mut self, gap: lampas_model::vulkan::ContentGap) {
        if !self.gaps.contains(&gap) {
            self.gaps.push(gap);
        }
    }

    fn completeness(&self) -> lampas_model::vulkan::Completeness {
        let mut gaps = self.gaps.clone();
        if !self.structurally_complete() && gaps.is_empty() {
            gaps.push(lampas_model::vulkan::ContentGap::Unexplained);
        }
        gaps.sort();
        gaps.dedup();
        lampas_model::vulkan::Completeness { gaps }
    }

    fn byte_len(&self) -> u64 {
        match &self.captured.content {
            Content::Buffer { data, .. } => self
                .buffer
                .map(|feed| feed.size)
                .unwrap_or(data.len() as u64),
            Content::Image { layers, .. } => layers
                .iter()
                .zip(&self.layers)
                .map(|(layer, feed)| match feed {
                    Some(LayerFeed::Device(feed)) => feed.size,
                    Some(LayerFeed::Host { .. }) | None => layer.data.len() as u64,
                })
                .sum(),
            Content::Memory { ranges, .. } => self
                .layers
                .iter()
                .zip(ranges)
                .map(|(feed, range)| match feed {
                    Some(LayerFeed::Device(feed)) => feed.size,
                    Some(LayerFeed::Host { .. }) | None => range.data.len() as u64,
                })
                .sum(),
        }
    }

    fn has_device_feed(&self) -> bool {
        if self.buffer.is_some() {
            return true;
        }
        self.layers
            .iter()
            .flatten()
            .any(|feed| matches!(feed, LayerFeed::Device(_)))
    }
}

#[derive(Clone, Copy, Debug)]
struct Feed {
    block: usize,
    offset: u64,
    size: u64,
}

#[derive(Clone, Copy, Debug)]
enum LayerFeed {
    Device(Feed),
    Host { size: u64 },
}

pub struct BlockView {
    memory: vk::DeviceMemory,
    size: u64,
    host_coherent: bool,
}

pub struct DeviceRead {
    ash: Arc<ash::Device>,
    fence: vk::Fence,
    blocks: Vec<BlockView>,
    pub items: Vec<usize>,
    pub slot: SlotId,
    pub slot_state: SlotState,
    pub queue: vk::Queue,
    pub control: Arc<crate::executor::ReadControl>,
}

struct MappedBlock {
    memory: vk::DeviceMemory,
    pointer: *mut u8,
    size: u64,
}

pub struct PreparedRead {
    ash: Arc<ash::Device>,
    blocks: Vec<MappedBlock>,
}

unsafe impl Send for PreparedRead {}
unsafe impl Sync for PreparedRead {}

impl PreparedRead {
    fn bytes(&self, block: usize, offset: u64, size: u64) -> &[u8] {
        let mapped = self
            .blocks
            .get(block)
            .expect("lampas content feed names a staging block that exists");
        assert!(
            offset
                .checked_add(size)
                .is_some_and(|end| end <= mapped.size),
            "lampas content feed reads past the staging block it was planned in"
        );
        unsafe { std::slice::from_raw_parts(mapped.pointer.add(offset as usize), size as usize) }
    }
}

impl Drop for PreparedRead {
    fn drop(&mut self) {
        for block in &self.blocks {
            unsafe { self.ash.unmap_memory(block.memory) };
        }
    }
}

pub struct Pending {
    pub sequence: u64,
    pub stage: ContentStage,
    pub frame_index: u32,
    pub spool: SpoolTarget,
    pub warnings: Vec<String>,
    pub device_resources: BTreeSet<ObjectId>,
    pub memories: BTreeSet<ObjectId>,
    pub items: Vec<Option<Item>>,
    pub hosts: Vec<usize>,
    pub reads: Vec<DeviceRead>,
}

impl Pending {
    pub fn item_count(&self) -> usize {
        self.items.len()
    }
}

pub struct Failure {
    pub message: String,
    pub abandoned: bool,
    pub slot: SlotId,
    pub items: Vec<usize>,
}

struct Recorded {
    positions: BTreeMap<ObjectId, BTreeSet<usize>>,
    memories: BTreeSet<(ObjectId, usize)>,
    extraction_gaps: Vec<(ObjectId, lampas_model::vulkan::ContentGap)>,
}

struct ItemData<'a> {
    item: &'a Item,
    prepared: Option<&'a PreparedRead>,
}

impl ItemData<'_> {
    fn feed(&self, layer: usize) -> Option<LayerFeed> {
        match &self.item.captured.content {
            Content::Buffer { .. } => match self.item.buffer {
                Some(feed) => Some(LayerFeed::Device(feed)),
                None if !self.host_layer(0).is_none_or(<[u8]>::is_empty) => {
                    Some(LayerFeed::Host { size: 0 })
                }
                None => None,
            },
            Content::Image { .. } | Content::Memory { .. } => {
                self.item.layers.get(layer).copied().flatten()
            }
        }
    }

    fn host_layer(&self, layer: usize) -> Option<&[u8]> {
        match &self.item.captured.content {
            Content::Image { layers, .. } => layers.get(layer).map(|layer| layer.data.as_slice()),
            Content::Memory { ranges, .. } => ranges.get(layer).map(|range| range.data.as_slice()),
            Content::Buffer { data, .. } => Some(data.as_slice()),
        }
    }
}

impl LayerData for ItemData<'_> {
    fn layer_len(&self, layer: usize) -> usize {
        match self.feed(layer) {
            Some(LayerFeed::Device(feed)) => feed.size as usize,
            Some(LayerFeed::Host { .. }) | None => {
                self.host_layer(layer).map(<[u8]>::len).unwrap_or(0)
            }
        }
    }

    fn layer_bytes(&self, layer: usize, sink: &mut dyn PayloadSink) {
        match self.feed(layer) {
            Some(LayerFeed::Device(feed)) => {
                let prepared = self
                    .prepared
                    .expect("lampas content feed reads a prepared staging block");
                sink.bytes(prepared.bytes(feed.block, feed.offset, feed.size));
            }
            Some(LayerFeed::Host { .. }) => {
                if let Some(bytes) = self.host_layer(layer) {
                    sink.bytes(bytes);
                }
            }
            None => {}
        }
    }
}

impl Item {
    pub(crate) fn encode(
        &mut self,
        prepared: Option<&Arc<PreparedRead>>,
        spool: &SpoolTarget,
        stage: ContentStage,
        frame: u32,
    ) -> Option<(ChunkSpool, u64)> {
        self.captured.completeness = self.completeness();
        let bytes = self.byte_len();
        let resource = self.captured.content.resource();
        let mut stream = ChunkSpool::new(spool);
        push_record(
            &mut stream,
            Record::ContentHeader {
                resource,
                stage,
                frame,
            },
        );
        push_record(
            &mut stream,
            Record::ContentSummary {
                resource,
                stage,
                frame,
                bytes,
                source_samples: self.captured.content.source_samples(),
                samples: self.captured.content.samples(),
            },
        );
        let mut record = stream.stream(ids::CONTENT, self.captured.content.category());
        ContentSnapshot::encode_parts(
            &mut record,
            stage,
            &self.captured.layouts,
            &self.captured.completeness,
            &self.captured.content,
            &ItemData {
                item: self,
                prepared: prepared.map(Arc::as_ref),
            },
        )
        .expect("lampas content encoding must succeed");
        record.finish();
        Some((stream, bytes))
    }
}

pub struct Resolved {
    pub sequence: u64,
    pub stream: ChunkSpool,
    pub warnings: Vec<String>,
    pub slots: Vec<SlotId>,
    pub poisoned: Vec<SlotId>,
    pub bytes: u64,
}

fn push_record(stream: &mut ChunkSpool, record: Record) {
    let payload = record
        .encode()
        .expect("lampas content record encoding must succeed");
    stream
        .push(record.chunk_id(), record.category(), &payload)
        .expect("lampas content stream append must succeed");
}

impl DeviceRead {
    pub fn prepare(self, warnings: &mut Vec<String>) -> Result<PreparedRead, Failure> {
        slot_transition(&self.slot_state, SLOT_READING);
        let device = &*self.ash;
        let mut reported = false;
        loop {
            match unsafe { device.wait_for_fences(&[self.fence], true, FENCE_TIMEOUT_NANOSECONDS) }
            {
                Ok(()) => break,
                Err(vk::Result::TIMEOUT) => {
                    if !reported {
                        reported = true;
                        warnings.push(format!(
                            "content snapshot on vk device 0x{:x} is still executing after {} seconds; the capture waits rather than reading or releasing memory the device still uses",
                            self.slot.device,
                            FENCE_TIMEOUT_NANOSECONDS / 1_000_000_000
                        ));
                    }
                }
                Err(_) => {
                    return Err(Failure {
                        message: format!(
                            "content snapshot on vk device 0x{:x} lost its device and was abandoned",
                            self.slot.device
                        ),
                        abandoned: true,
                        slot: self.slot,
                        items: self.items,
                    });
                }
            }
        }
        let mut blocks: Vec<MappedBlock> = Vec::with_capacity(self.blocks.len());
        for block in &self.blocks {
            let pointer = match unsafe {
                device.map_memory(block.memory, 0, block.size, vk::MemoryMapFlags::empty())
            } {
                Ok(pointer) => pointer,
                Err(error) => {
                    for mapped in &blocks {
                        unsafe { device.unmap_memory(mapped.memory) };
                    }
                    return Err(Failure {
                        message: format!("content snapshot staging map failed: {error}"),
                        abandoned: false,
                        slot: self.slot,
                        items: self.items,
                    });
                }
            };
            if !block.host_coherent {
                let range = vk::MappedMemoryRange::default()
                    .memory(block.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                if let Err(error) = unsafe { device.invalidate_mapped_memory_ranges(&[range]) } {
                    warnings.push(format!(
                        "content snapshot staging invalidate failed: {error}"
                    ));
                }
            }
            blocks.push(MappedBlock {
                memory: block.memory,
                pointer: pointer.cast::<u8>(),
                size: block.size,
            });
        }
        Ok(PreparedRead {
            ash: Arc::clone(&self.ash),
            blocks,
        })
    }
}

impl Snapshot {
    pub fn stage(
        &self,
        pool: &mut Pool,
        mappings: &HashMap<usize, crate::memory::Mapping>,
        stage: ContentStage,
        frame_index: u32,
        warnings: &mut Vec<String>,
        busy: u64,
    ) -> Staged {
        let plan = self.plan();
        let tier = Packer::tier(&plan);
        let Plan {
            mut buffers,
            mut images,
            mut memories,
            total,
        } = plan;
        if stage == ContentStage::End {
            for placement in &buffers {
                if placement.route == Route::Device && placement.segments.is_empty() {
                    continue;
                }
                crate::dirty::consume_resource(placement.request.id);
            }
            {
                let mut consumed_images = BTreeSet::new();
                for placement in &images {
                    if placement.route == Route::Device && placement.segments.is_empty() {
                        continue;
                    }
                    if consumed_images.insert(placement.request.id) {
                        crate::dirty::consume_resource(placement.request.id);
                    }
                }
            }
            for placement in &memories {
                if placement.route == Route::Device && placement.segments.is_empty() {
                    continue;
                }
                let whole = placement.segments.is_empty()
                    || (placement.segments.len() == 1
                        && placement.segments[0] == (0, placement.size))
                    || placement.route == Route::Host;
                if whole {
                    crate::dirty::consume_memory_ranges(
                        placement.request.id,
                        &[(
                            placement.request.range_offset,
                            placement
                                .request
                                .range_offset
                                .saturating_add(placement.size),
                        )],
                    );
                } else {
                    let ranges: Vec<(u64, u64)> = placement
                        .segments
                        .iter()
                        .map(|&(start, length)| {
                            (
                                placement.request.range_offset.saturating_add(start),
                                placement
                                    .request
                                    .range_offset
                                    .saturating_add(start)
                                    .saturating_add(length),
                            )
                        })
                        .collect();
                    crate::dirty::consume_memory_ranges(placement.request.id, &ranges);
                }
            }
        }
        if total == 0 {
            return Staged::Ready(Pending::new(stage, frame_index, &self.spool));
        }
        let mut items: Vec<Option<Item>> =
            Vec::with_capacity(buffers.len() + images.len() + memories.len());
        let mut buffer_items = Vec::with_capacity(buffers.len());
        for placement in &buffers {
            buffer_items.push(items.len());
            items.push(Some(Item {
                captured: Captured {
                    completeness: lampas_model::vulkan::Completeness::complete(),
                    content: Content::Buffer {
                        buffer: placement.request.id,
                        data: Vec::new(),
                    },
                    layouts: Vec::new(),
                },
                layers: Vec::new(),
                buffer: None,
                gaps: Vec::new(),
                stitch: Stitch::default(),
            }));
        }
        let mut memory_items: Vec<(ObjectId, usize)> = Vec::new();
        for request in &self.memories {
            let first = items.len();
            items.push(Some(Item {
                captured: Captured {
                    completeness: lampas_model::vulkan::Completeness::complete(),
                    content: Content::Memory {
                        memory: request.id,
                        ranges: request
                            .ranges
                            .iter()
                            .map(
                                |&(range_offset, _)| lampas_model::vulkan::MemoryContentRange {
                                    offset: range_offset,
                                    data: Vec::new(),
                                },
                            )
                            .collect(),
                    },
                    layouts: Vec::new(),
                },
                layers: vec![None; request.ranges.len()],
                buffer: None,
                gaps: Vec::new(),
                stitch: Stitch::default(),
            }));
            memory_items.push((request.id, first));
        }
        let device = &*self.ash;
        let mut packer = Packer {
            blocks: Vec::new(),
            capacity: tier,
        };
        packer.assign(
            buffers
                .iter_mut()
                .filter(|placement| placement.route == Route::Device),
        );
        packer.assign(
            memories
                .iter_mut()
                .filter(|placement| placement.route == Route::Device),
        );
        packer.assign(
            images
                .iter_mut()
                .filter(|placement| placement.route == Route::Device),
        );
        let blocks = packer.blocks.clone();
        let sizes: Vec<u64> = blocks.iter().map(|_| tier).collect();
        let has_device_content = !sizes.is_empty();
        let required = sizes
            .iter()
            .fold(0u64, |total, size| total.saturating_add(*size));
        let mut index = None;
        if has_device_content {
            if !pool.has_suitable(&sizes) {
                if busy > 0 && busy.saturating_add(required) > STAGING_BUDGET_BYTES {
                    return Staged::Deferred;
                }
                self.trim_pool(pool, required);
            }
            index = match pool.claim(&sizes) {
                Some(claimed) => Some(claimed),
                None => self.create_slot(pool, &sizes, warnings),
            };
            if index.is_none() {
                return Staged::Ready(Pending::new(stage, frame_index, &self.spool));
            }
        }
        let groups = group_images(&images);
        let mut extractable: BTreeMap<ObjectId, bool> = BTreeMap::new();
        let mut group_gaps: BTreeMap<ObjectId, lampas_model::vulkan::ContentGap> = BTreeMap::new();
        for (id, group) in &groups {
            if group.request.samples <= 1 || !group.has_device() {
                continue;
            }
            let packing_ok = group.placements.iter().all(|placement| {
                lampas_multisample::SamplePacking::of(
                    placement.request.format,
                    placement.request.aspect,
                )
                .is_some()
            });
            let color_placements = group
                .placements
                .iter()
                .any(|placement| placement.request.aspect == ImageAspect::Color);
            let usage_ok = group.request.sampled && (!color_placements || group.request.mutable);
            let supported = packing_ok && usage_ok;
            extractable.insert(*id, supported);
            if !supported {
                if !packing_ok {
                    warnings.push(format!(
                        "image #{id} is multisampled with {samples} samples and its format is not extractable sample by sample, so its content was not captured",
                        samples = group.request.samples
                    ));
                    group_gaps.insert(*id, lampas_model::vulkan::ContentGap::UnpackableSamples);
                } else if !group.request.sampled {
                    warnings.push(format!(
                        "image #{id} is multisampled with {samples} samples and was created before capture without sampled usage, so its content was not captured",
                        samples = group.request.samples
                    ));
                    group_gaps.insert(*id, lampas_model::vulkan::ContentGap::UnsampledMsaa);
                } else {
                    warnings.push(format!(
                        "image #{id} is multisampled with {samples} samples and was created before capture without mutable format, so its color content was not captured",
                        samples = group.request.samples
                    ));
                    group_gaps.insert(*id, lampas_model::vulkan::ContentGap::UnmutableMsaa);
                }
            }
        }
        let mut group_items: BTreeMap<ObjectId, (usize, &ImageGroup<'_>)> = BTreeMap::new();
        for (id, group) in &groups {
            let first = items.len();
            let mut layers = Vec::with_capacity(group.placements.len());
            for placement in &group.placements {
                let geometry = placement
                    .request
                    .layout
                    .geometry(group.request.extent, placement.mip_level);
                layers.push(ContentLayer {
                    mip_level: placement.mip_level,
                    array_layer: placement.array_layer,
                    sample: placement.sample,
                    aspect: placement.request.aspect,
                    row_pitch: geometry.row_bytes,
                    data: Vec::new(),
                });
            }
            let samples = if group.request.samples <= 1 {
                ContentSamples::Single
            } else {
                ContentSamples::Sampled {
                    samples: group.request.samples,
                }
            };
            let mut gaps = Vec::new();
            if let Some(gap) = group_gaps.get(id) {
                gaps.push(*gap);
            }
            if group.request.host_unreachable {
                gaps.push(lampas_model::vulkan::ContentGap::HostUnreachable);
            }
            items.push(Some(Item {
                captured: Captured {
                    completeness: lampas_model::vulkan::Completeness::complete(),
                    content: Content::Image {
                        image: *id,
                        format: group.request.format,
                        extent: group.request.extent,
                        source_samples: group.request.samples,
                        samples,
                        layers,
                    },
                    layouts: group.contents(),
                },
                layers: vec![None; group.placements.len()],
                buffer: None,
                gaps,
                stitch: Stitch::default(),
            }));
            group_items.insert(*id, (first, group));
        }
        let needs_extraction = group_items.values().any(|(_, group)| {
            group.request.samples > 1
                && group.has_device()
                && extractable.get(&group.request.id).copied().unwrap_or(false)
        });
        let extractor_created = if needs_extraction {
            pool.extractor(device).is_some()
        } else {
            false
        };
        if needs_extraction && !extractor_created {
            warnings.push(format!(
                "multisample extraction pipelines could not be created on vk device 0x{:x}, so multisampled content was not captured",
                self.device.as_raw()
            ));
            for (id, (first, group)) in &group_items {
                let extractable_msaa = group.request.samples > 1
                    && group.has_device()
                    && extractable.get(id).copied().unwrap_or(false);
                if extractable_msaa && let Some(Some(item)) = items.get_mut(*first) {
                    item.push_gap(lampas_model::vulkan::ContentGap::ExtractorUnavailable);
                }
            }
        }
        let recorded = index.map(|index| {
            if needs_extraction {
                let extractor = pool
                    .extractor
                    .as_ref()
                    .and_then(|entry| entry.as_ref().ok());
                self.record_device(
                    device,
                    extractor,
                    &mut pool.slots[index],
                    &buffers,
                    &memories,
                    &group_items,
                    &extractable,
                    warnings,
                )
            } else {
                self.record_device(
                    device,
                    None,
                    &mut pool.slots[index],
                    &buffers,
                    &memories,
                    &group_items,
                    &extractable,
                    warnings,
                )
            }
        });
        let recorded = recorded.flatten();
        for placement in &memories {
            if placement.route != Route::Host {
                continue;
            }
            let Some((_, first)) = memory_items
                .iter()
                .find(|(id, _)| *id == placement.request.id)
            else {
                continue;
            };
            if let Some(Some(item)) = items.get_mut(*first)
                && let Some(feed) = item.layers.get_mut(placement.request.index)
            {
                *feed = Some(LayerFeed::Host {
                    size: placement.size,
                });
            }
        }
        for (first, group) in group_items.values() {
            for (position, placement) in group.placements.iter().enumerate() {
                if placement.route != Route::Host {
                    continue;
                }
                if let Some(Some(item)) = items.get_mut(*first)
                    && let Some(feed) = item.layers.get_mut(position)
                {
                    *feed = Some(LayerFeed::Host {
                        size: placement.size,
                    });
                }
            }
        }
        let mut reads = Vec::new();
        if let Some(recorded) = &recorded {
            for (position, placement) in buffers.iter().enumerate() {
                if placement.route == Route::Host {
                    continue;
                }
                if placement.segments.is_empty() {
                    continue;
                }
                if let Some(Some(item)) = items.get_mut(buffer_items[position]) {
                    item.buffer = Some(Feed {
                        block: placement.block,
                        offset: placement.block_offset,
                        size: placement.size,
                    });
                }
            }
            for placement in &memories {
                if placement.route == Route::Host {
                    continue;
                }
                if placement.segments.is_empty() {
                    continue;
                }
                if !recorded
                    .memories
                    .contains(&(placement.request.id, placement.request.index))
                {
                    let Some((_, first)) = memory_items
                        .iter()
                        .find(|(id, _)| *id == placement.request.id)
                    else {
                        continue;
                    };
                    if let Some(Some(item)) = items.get_mut(*first) {
                        item.push_gap(lampas_model::vulkan::ContentGap::AliasFailed);
                    }
                    continue;
                }
                let Some((_, first)) = memory_items
                    .iter()
                    .find(|(id, _)| *id == placement.request.id)
                else {
                    continue;
                };
                let Some(Some(item)) = items.get_mut(*first) else {
                    continue;
                };
                if let Some(feed) = item.layers.get_mut(placement.request.index) {
                    *feed = Some(LayerFeed::Device(Feed {
                        block: placement.block,
                        offset: placement.block_offset,
                        size: placement.size,
                    }));
                }
            }
            for (gap_id, gap) in &recorded.extraction_gaps {
                let Some((first, _)) = group_items.get(gap_id) else {
                    continue;
                };
                if let Some(Some(item)) = items.get_mut(*first) {
                    item.push_gap(*gap);
                }
            }
            for (id, (first, group)) in &group_items {
                let positions = recorded.positions.get(id);
                for (position, placement) in group.placements.iter().enumerate() {
                    if placement.route == Route::Host {
                        continue;
                    }
                    let Some(Some(item)) = items.get_mut(*first) else {
                        continue;
                    };
                    let Some(feed) = item.layers.get_mut(position) else {
                        continue;
                    };
                    if !positions.is_some_and(|recorded| recorded.contains(&position)) {
                        continue;
                    }
                    *feed = Some(LayerFeed::Device(Feed {
                        block: placement.block,
                        offset: placement.block_offset,
                        size: placement.size,
                    }));
                }
            }
        }
        if let (Some(index), true) = (index, recorded.is_some()) {
            let slot = SlotId {
                device: self.device.as_raw() as usize,
                family: self.family,
                index,
            };
            let commands = pool.slots[index]
                .commands
                .as_ref()
                .expect("lampas readback slot keeps its command resources");
            reads.push(DeviceRead {
                ash: Arc::clone(&self.ash),
                fence: commands.fence,
                blocks: pool.slots[index]
                    .stagings
                    .iter()
                    .map(|staging| BlockView {
                        memory: staging.memory,
                        size: staging.size,
                        host_coherent: staging.host_coherent,
                    })
                    .collect(),
                items: Vec::new(),
                slot,
                slot_state: Arc::clone(&pool.slots[index].state),
                queue: self.queue,
                control: Arc::new(crate::executor::ReadControl::new(
                    self.queue.as_raw() as usize
                )),
            });
            slot_transition(&pool.slots[index].state, SLOT_GPU_IN_FLIGHT);
        } else if let Some(index) = index {
            pool.release(index);
        }
        self.host_written_content(
            device,
            mappings,
            &buffers,
            &memories,
            &memory_items,
            &buffer_items,
            &mut items,
            warnings,
        );
        self.host_content(device, mappings, &group_items, &mut items, warnings);
        let mut memories_referenced: BTreeSet<ObjectId> = BTreeSet::new();
        for placement in &memories {
            if placement.route == Route::Device {
                memories_referenced.insert(placement.request.id);
            }
        }
        let mut hosts = Vec::new();
        let all_items: Vec<usize> = buffer_items
            .iter()
            .copied()
            .chain(memory_items.iter().map(|(_, first)| *first))
            .chain(group_items.values().map(|(first, _)| *first))
            .collect();
        for (position, placement) in buffers.iter().enumerate() {
            let Some(Some(item)) = items.get_mut(buffer_items[position]) else {
                continue;
            };
            if placement.route == Route::Host {
                if placement.size > 0 {
                    item.stitch.buffer = Some((BufferStitch::Copy, Vec::new()));
                }
                continue;
            }
            let decision = if placement.segments.is_empty() {
                BufferStitch::Inherit
            } else if placement.segments.len() == 1 && placement.segments[0] == (0, placement.size)
            {
                BufferStitch::Copy
            } else {
                BufferStitch::Partial
            };
            let segments = placement
                .segments
                .iter()
                .map(|&(start, length)| SegmentPlacement {
                    start,
                    length,
                    block: placement.block,
                    block_offset: placement.block_offset + start,
                })
                .collect();
            item.stitch.buffer = Some((decision, segments));
        }
        for placement in &memories {
            let Some((_, first)) = memory_items
                .iter()
                .find(|(id, _)| *id == placement.request.id)
            else {
                continue;
            };
            let Some(Some(item)) = items.get_mut(*first) else {
                continue;
            };
            let key = LayerKey::Memory(placement.request.range_offset, placement.size);
            let decision = if placement.route == Route::Host {
                StitchLayer::Copy
            } else if placement.segments.is_empty() {
                StitchLayer::Inherit
            } else if placement.segments.len() == 1 && placement.segments[0] == (0, placement.size)
            {
                StitchLayer::Copy
            } else {
                StitchLayer::Partial
            };
            let segments = placement
                .segments
                .iter()
                .map(|&(start, length)| SegmentPlacement {
                    start,
                    length,
                    block: placement.block,
                    block_offset: placement.block_offset + start,
                })
                .collect();
            item.stitch.layers.push(LayerStitch {
                key,
                decision,
                segments,
            });
        }
        for (first, group) in group_items.values() {
            let Some(Some(item)) = items.get_mut(*first) else {
                continue;
            };
            for placement in group.placements.iter() {
                let key = LayerKey::Image(
                    aspect_key(placement.request.aspect),
                    placement.mip_level,
                    placement.array_layer,
                    placement.sample,
                );
                let decision = if placement.route == Route::Host {
                    StitchLayer::Copy
                } else if placement.segments.is_empty() {
                    StitchLayer::Inherit
                } else {
                    StitchLayer::Copy
                };
                item.stitch.layers.push(LayerStitch {
                    key,
                    decision,
                    segments: Vec::new(),
                });
            }
        }
        for index in all_items {
            let needs_prepare = items
                .get(index)
                .and_then(|item| item.as_ref())
                .is_some_and(|item| item.has_device_feed() || item.stitch.needs_prepare());
            if needs_prepare {
                if let Some(read) = reads.last_mut() {
                    read.items.push(index);
                } else {
                    hosts.push(index);
                }
            } else {
                hosts.push(index);
            }
        }
        let mut device_resources: BTreeSet<ObjectId> = buffers
            .iter()
            .filter(|placement| placement.route == Route::Device)
            .map(|placement| placement.request.id)
            .collect();
        device_resources.extend(memories.iter().filter_map(|placement| {
            (placement.route == Route::Device).then_some(placement.request.id)
        }));
        for (id, (_, group)) in &group_items {
            if group
                .placements
                .iter()
                .any(|placement| placement.route == Route::Device)
            {
                device_resources.insert(*id);
            }
        }
        Staged::Ready(Pending {
            sequence: 0,
            stage,
            frame_index,
            spool: self.spool.clone(),
            warnings: Vec::new(),
            device_resources,
            memories: memories_referenced,
            items,
            hosts,
            reads,
        })
    }

    fn trim_pool(&self, pool: &mut Pool, required: u64) {
        let total = pool.total_bytes();
        let excess = total
            .saturating_add(required)
            .saturating_sub(STAGING_BUDGET_BYTES);
        if excess == 0 {
            return;
        }
        for slot in pool.take_evictable(excess) {
            self.destroy_slot(slot);
        }
    }

    fn destroy_slot(&self, slot: Slot) {
        for staging in slot.stagings {
            unsafe {
                self.ash.destroy_buffer(staging.buffer, None);
                self.ash.free_memory(staging.memory, None);
            }
        }
        for view in slot.pending_views {
            unsafe { self.ash.destroy_image_view(view, None) };
        }
        for buffer in slot.pending_buffers {
            unsafe { self.ash.destroy_buffer(buffer, None) };
        }
        if let Some(commands) = slot.commands {
            unsafe {
                self.ash.destroy_fence(commands.fence, None);
                self.ash.destroy_descriptor_pool(commands.descriptors, None);
                self.ash.destroy_command_pool(commands.pool, None);
            }
        }
    }

    fn create_slot(
        &self,
        pool: &mut Pool,
        sizes: &[u64],
        warnings: &mut Vec<String>,
    ) -> Option<usize> {
        let device = &*self.ash;
        let mut stagings = Vec::with_capacity(sizes.len());
        for size in sizes {
            match Staging::create(device, self, *size, warnings) {
                Some(staging) => stagings.push(staging),
                None => {
                    for staging in stagings {
                        unsafe {
                            device.destroy_buffer(staging.buffer, None);
                            device.free_memory(staging.memory, None);
                        }
                    }
                    return None;
                }
            }
        }
        let commands = match self.create_commands(device, warnings) {
            Some(commands) => commands,
            None => {
                for staging in stagings {
                    unsafe {
                        device.destroy_buffer(staging.buffer, None);
                        device.free_memory(staging.memory, None);
                    }
                }
                return None;
            }
        };
        let index = pool.slots.len();
        pool.slots.push(Slot {
            stagings,
            commands: Some(commands),
            pending_views: Vec::new(),
            pending_buffers: Vec::new(),
            state: Arc::new(std::sync::atomic::AtomicU8::new(SLOT_RECORDING)),
            poisoned: false,
        });
        Some(index)
    }

    fn create_commands(
        &self,
        device: &ash::Device,
        warnings: &mut Vec<String>,
    ) -> Option<CommandSlot> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(error) => {
                warnings.push(format!("content snapshot command pool failed: {error}"));
                return None;
            }
        };
        let allocate_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let buffers = match unsafe { device.allocate_command_buffers(&allocate_info) } {
            Ok(buffers) => buffers,
            Err(error) => {
                warnings.push(format!("content snapshot command buffer failed: {error}"));
                unsafe { device.destroy_command_pool(pool, None) };
                return None;
            }
        };
        let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(fence) => fence,
            Err(error) => {
                warnings.push(format!("content snapshot fence failed: {error}"));
                unsafe {
                    device.free_command_buffers(pool, &buffers);
                    device.destroy_command_pool(pool, None);
                }
                return None;
            }
        };
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 256,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 256,
            },
        ];
        let descriptor_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(128)
            .pool_sizes(&pool_sizes);
        let descriptors = match unsafe { device.create_descriptor_pool(&descriptor_info, None) } {
            Ok(descriptors) => descriptors,
            Err(error) => {
                warnings.push(format!("content snapshot descriptor pool failed: {error}"));
                unsafe {
                    device.destroy_fence(fence, None);
                    device.free_command_buffers(pool, &buffers);
                    device.destroy_command_pool(pool, None);
                }
                return None;
            }
        };
        Some(CommandSlot {
            pool,
            buffer: buffers[0],
            fence,
            descriptors,
        })
    }

    fn plan(&self) -> Plan {
        let mut offset = 0u64;
        let mut buffers = Vec::with_capacity(self.buffers.len());
        for request in &self.buffers {
            let size = request.size;
            let route = if request.host_read.is_some() {
                Route::Host
            } else {
                Route::Device
            };
            let segments = if route == Route::Host {
                Vec::new()
            } else {
                match crate::dirty::clip_ranges(request.id, 0, size) {
                    crate::dirty::Clip::Skip => Vec::new(),
                    crate::dirty::Clip::Full => Placement::<BufferRequest>::full_segments(size),
                    crate::dirty::Clip::Partial(segments) => segments,
                }
            };
            buffers.push(Placement {
                request: *request,
                route,
                mip_level: 0,
                array_layer: 0,
                sample: 0,
                offset,
                size,
                block: 0,
                block_offset: 0,
                segments,
            });
            offset = align(offset + size);
        }
        let mut memories = Vec::new();
        for request in &self.memories {
            for (index, &(range_offset, size)) in request.ranges.iter().enumerate() {
                let end = range_offset.saturating_add(size);
                let host_written = crate::state::tables()
                    .host_write_ranges_read()
                    .of(request.id)
                    .iter()
                    .any(|&(lo, hi)| lo < end && range_offset < hi);
                let route = if host_written {
                    Route::Host
                } else {
                    Route::Device
                };
                let segments = if route == Route::Host {
                    Vec::new()
                } else if !crate::dirty::baseline_covers_memory_range(
                    request.id,
                    range_offset,
                    size,
                ) {
                    Placement::<MemoryChunk>::full_segments(size)
                } else {
                    match crate::dirty::clip_ranges(request.id, range_offset, size) {
                        crate::dirty::Clip::Skip => Vec::new(),
                        crate::dirty::Clip::Full => Placement::<MemoryChunk>::full_segments(size),
                        crate::dirty::Clip::Partial(segments) => segments
                            .iter()
                            .map(|&(start, length)| (start - range_offset, length))
                            .collect(),
                    }
                };
                memories.push(Placement {
                    request: MemoryChunk {
                        id: request.id,
                        memory: request.memory,
                        range_offset,
                        index,
                    },
                    route,
                    mip_level: 0,
                    array_layer: 0,
                    sample: 0,
                    offset,
                    size,
                    block: 0,
                    block_offset: 0,
                    segments,
                });
                offset = align(offset + size);
            }
        }
        let mut images = Vec::new();
        for request in &self.images {
            let routes = [
                (Route::Device, request.device.as_slice()),
                (Route::Host, request.host.as_slice()),
            ];
            let samples = if request.samples > 1 {
                request.samples
            } else {
                1
            };
            for (route, layouts) in routes {
                for layout in layouts {
                    let mip_end = resolve_count(
                        layout.range.base_mip_level,
                        layout.range.level_count,
                        request.mip_levels,
                        REMAINING_MIP_LEVELS,
                    );
                    let layer_end = resolve_count(
                        layout.range.base_array_layer,
                        layout.range.layer_count,
                        request.array_layers,
                        REMAINING_ARRAY_LAYERS,
                    );
                    for mip_level in layout.range.base_mip_level..mip_end {
                        let extent = mip_extent(request.extent, mip_level);
                        let size = if request.samples > 1 {
                            match lampas_multisample::SamplePacking::of(
                                request.format,
                                request.aspect,
                            ) {
                                Some(packing) => packing.padded_plane_bytes(extent[0], extent[1]),
                                None => request.layout.size_of_extent(extent, 1, 1),
                            }
                        } else {
                            request.layout.size_of_extent(extent, 1, 1)
                        };
                        for array_layer in layout.range.base_array_layer..layer_end {
                            for sample in 0..samples {
                                images.push(Placement {
                                    request: request.clone(),
                                    route,
                                    mip_level,
                                    array_layer,
                                    sample,
                                    offset,
                                    size,
                                    block: 0,
                                    block_offset: 0,
                                    segments: Placement::<ImageRequest>::full_segments(size),
                                });
                                offset = align(offset + size);
                            }
                        }
                    }
                }
            }
        }
        let mut skips: BTreeMap<ObjectId, bool> = BTreeMap::new();
        for placement in &images {
            if placement.route != Route::Device {
                continue;
            }
            let entry = skips.entry(placement.request.id).or_insert(true);
            let key = (
                placement.request.aspect as u32,
                placement.mip_level,
                placement.array_layer,
                placement.sample,
            );
            if !crate::dirty::baseline_covers_image_layer(placement.request.id, key) {
                *entry = false;
            }
        }
        let dirty_images: BTreeSet<ObjectId> = images
            .iter()
            .filter(|placement| placement.route == Route::Device)
            .filter(|placement| crate::dirty::copy_needed(placement.request.id))
            .map(|placement| placement.request.id)
            .collect();
        for placement in &mut images {
            if placement.route != Route::Device {
                continue;
            }
            let covered = skips.get(&placement.request.id).copied().unwrap_or(false);
            if covered && !dirty_images.contains(&placement.request.id) {
                placement.segments.clear();
            }
        }
        Plan {
            buffers,
            images,
            memories,
            total: offset,
        }
    }

    fn record_device(
        &self,
        device: &ash::Device,
        extractor: Option<&lampas_multisample::Extractor>,
        slot: &mut Slot,
        buffers: &[Placement<BufferRequest>],
        memories: &[Placement<MemoryChunk>],
        groups: &BTreeMap<ObjectId, (usize, &ImageGroup<'_>)>,
        extractable: &BTreeMap<ObjectId, bool>,
        warnings: &mut Vec<String>,
    ) -> Option<Recorded> {
        let commands = slot
            .commands
            .as_ref()
            .expect("lampas readback slot keeps its command resources");
        let pool = commands.pool;
        let command_buffer = commands.buffer;
        let fence = commands.fence;
        let descriptors = commands.descriptors;
        if unsafe { device.reset_command_pool(pool, vk::CommandPoolResetFlags::empty()) }.is_err() {
            warnings.push("content snapshot command pool could not be reset".to_owned());
            return None;
        }
        if unsafe {
            device.reset_descriptor_pool(descriptors, vk::DescriptorPoolResetFlags::empty())
        }
        .is_err()
        {
            warnings.push("content snapshot descriptor pool could not be reset".to_owned());
            return None;
        }
        for view in std::mem::take(&mut slot.pending_views) {
            unsafe { device.destroy_image_view(view, None) };
        }
        for buffer in std::mem::take(&mut slot.pending_buffers) {
            unsafe { device.destroy_buffer(buffer, None) };
        }
        if !self.adopt_dispatch(command_buffer, warnings) {
            return None;
        }
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        if unsafe { device.begin_command_buffer(command_buffer, &begin) }.is_err() {
            warnings.push("content snapshot command buffer could not be recorded".to_owned());
            return None;
        }
        Self::record_availability(device, command_buffer);
        let mut copied_bytes = 0u64;
        let mut full_bytes = 0u64;
        for placement in buffers {
            if placement.route == Route::Host {
                continue;
            }
            full_bytes = full_bytes.saturating_add(placement.size);
            copied_bytes = copied_bytes.saturating_add(
                placement
                    .segments
                    .iter()
                    .map(|&(_, length)| length)
                    .sum::<u64>(),
            );
            for &(start, length) in &placement.segments {
                let region = vk::BufferCopy::default()
                    .src_offset(start)
                    .dst_offset(placement.block_offset + start)
                    .size(length);
                unsafe {
                    device.cmd_copy_buffer(
                        command_buffer,
                        placement.request.buffer,
                        slot.stagings[placement.block].buffer,
                        &[region],
                    )
                };
            }
        }
        let mut extraction_gaps: Vec<(ObjectId, lampas_model::vulkan::ContentGap)> = Vec::new();
        let mut memory_positions: BTreeSet<(ObjectId, usize)> = BTreeSet::new();
        for placement in memories {
            if placement.route == Route::Host {
                memory_positions.insert((placement.request.id, placement.request.index));
                continue;
            }
            if placement.segments.is_empty() {
                memory_positions.insert((placement.request.id, placement.request.index));
                full_bytes = full_bytes.saturating_add(placement.size);
                continue;
            }
            full_bytes = full_bytes.saturating_add(placement.size);
            copied_bytes = copied_bytes.saturating_add(
                placement
                    .segments
                    .iter()
                    .map(|&(_, length)| length)
                    .sum::<u64>(),
            );
            let Some((alias, head)) = self.alias_buffer(
                device,
                placement.request.memory,
                placement.request.range_offset,
                placement.size,
                slot,
                warnings,
            ) else {
                continue;
            };
            for &(start, length) in &placement.segments {
                let region = vk::BufferCopy::default()
                    .src_offset(head + start)
                    .dst_offset(placement.block_offset + start)
                    .size(length);
                unsafe {
                    device.cmd_copy_buffer(
                        command_buffer,
                        alias,
                        slot.stagings[placement.block].buffer,
                        &[region],
                    )
                };
            }
            memory_positions.insert((placement.request.id, placement.request.index));
        }
        let mut recorded: BTreeMap<ObjectId, BTreeSet<usize>> = BTreeMap::new();
        for (id, (_, group)) in groups {
            if !group.has_device() {
                continue;
            }
            let positions = if group.request.samples <= 1 {
                self.record_single_sample(device, command_buffer, slot, group);
                Self::device_positions(group).collect()
            } else if extractable.get(id).copied().unwrap_or(false) {
                if let Some(extractor) = extractor {
                    let (positions, mut gaps) = self.record_extraction(
                        device,
                        extractor,
                        command_buffer,
                        slot,
                        group,
                        warnings,
                    );
                    extraction_gaps.append(&mut gaps);
                    positions
                } else {
                    BTreeSet::new()
                }
            } else {
                BTreeSet::new()
            };
            recorded.insert(*id, positions);
        }
        Self::record_host_read_barrier(device, command_buffer);
        if unsafe { device.end_command_buffer(command_buffer) }.is_err() {
            warnings.push("content snapshot command buffer could not be recorded".to_owned());
            return None;
        }
        let command_buffers = [command_buffer];
        let timeline = crate::state::queue_timeline_sync(self.queue).map(|(owner, sync)| {
            let mut waits: Vec<(vk::Semaphore, u64)> = Vec::new();
            for (handle, sibling) in crate::state::device_queue_syncs(owner) {
                if handle == self.queue.as_raw() as usize {
                    continue;
                }
                let water = sibling.work.high_water();
                if water > 0 {
                    waits.push((sibling.work.semaphore, water));
                }
            }
            (sync, waits)
        });
        if unsafe { device.reset_fences(&[fence]) }.is_err() {
            warnings.push("content snapshot fence could not be reset".to_owned());
            return None;
        }
        let submitted = match &timeline {
            Some((sync, waits)) => {
                let value = sync.copies.allocate();
                let built = crate::timelines::InjectedSubmits::build(
                    &[vk::SubmitInfo::default().command_buffers(&command_buffers)],
                    waits,
                    Some((sync.copies.semaphore, value)),
                )
                .expect("lampas copy submissions carry no chained structures");
                unsafe {
                    let _call = crate::gate::driver().enter(self.queue);
                    device.queue_submit(self.queue, built.infos(), fence)
                }
            }
            None => {
                let submits = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
                unsafe {
                    let _call = crate::gate::driver().enter(self.queue);
                    device.queue_submit(self.queue, &submits, fence)
                }
            }
        };
        if submitted.is_err() {
            warnings.push("content snapshot could not be submitted".to_owned());
            return None;
        }
        let mut copied_image_bytes = 0u64;
        let mut image_full_bytes = 0u64;
        for (_, group) in groups.values() {
            for placement in &group.placements {
                if placement.route != Route::Device {
                    continue;
                }
                image_full_bytes = image_full_bytes.saturating_add(placement.size);
                if !placement.segments.is_empty() {
                    copied_image_bytes = copied_image_bytes.saturating_add(placement.size);
                }
            }
        }
        crate::state::account_copy(
            copied_bytes.saturating_add(copied_image_bytes),
            full_bytes.saturating_add(image_full_bytes),
        );
        Some(Recorded {
            positions: recorded,
            memories: memory_positions,
            extraction_gaps,
        })
    }

    fn alias_buffer(
        &self,
        device: &ash::Device,
        memory: vk::DeviceMemory,
        range_offset: u64,
        size: u64,
        slot: &mut Slot,
        warnings: &mut Vec<String>,
    ) -> Option<(vk::Buffer, u64)> {
        let object = {
            let id = crate::state::tables()
                .handles()
                .id(lampas_core::ObjectKind::Memory, memory.as_raw() as usize);
            id.and_then(|id| {
                crate::state::tables()
                    .memory_objects
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(&id)
                    .copied()
            })
        };
        let Some(object) = object else {
            warnings.push(
                "a sparse memory range names a device memory allocation that no longer exists"
                    .to_owned(),
            );
            return None;
        };
        if range_offset >= object.size {
            warnings.push(
                "a sparse memory range starts past the end of its allocation and was skipped"
                    .to_owned(),
            );
            return None;
        }
        let mut create_size = size;
        for _ in 0..2 {
            let buffer_info = vk::BufferCreateInfo::default()
                .size(create_size)
                .usage(vk::BufferUsageFlags::TRANSFER_SRC)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);
            let buffer = match unsafe { device.create_buffer(&buffer_info, None) } {
                Ok(buffer) => buffer,
                Err(error) => {
                    warnings.push(format!("sparse memory readback buffer failed: {error}"));
                    return None;
                }
            };
            let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
            if requirements.memory_type_bits & (1 << object.memory_type_index) == 0 {
                warnings.push(
                    "sparse memory readback cannot alias memory whose type the transfer buffer rejects"
                        .to_owned(),
                );
                unsafe { device.destroy_buffer(buffer, None) };
                return None;
            }
            let alignment = requirements.alignment.max(1);
            let bind_offset = range_offset - range_offset % alignment;
            let head = range_offset - bind_offset;
            let needed = head.saturating_add(size);
            let available = object.size.saturating_sub(bind_offset);
            if needed > create_size || create_size > available {
                unsafe { device.destroy_buffer(buffer, None) };
                if needed > available {
                    warnings.push(
                        "a sparse memory range cannot be read because its aligned alias exceeds the allocation"
                            .to_owned(),
                    );
                    return None;
                }
                create_size = needed;
                continue;
            }
            return match unsafe { device.bind_buffer_memory(buffer, memory, bind_offset) } {
                Ok(()) => {
                    slot.pending_buffers.push(buffer);
                    Some((buffer, head))
                }
                Err(error) => {
                    warnings.push(format!("sparse memory readback bind failed: {error}"));
                    unsafe { device.destroy_buffer(buffer, None) };
                    None
                }
            };
        }
        None
    }

    fn record_host_read_barrier(device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        unsafe {
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            )
        };
    }

    fn device_positions<'a>(group: &'a ImageGroup<'a>) -> impl Iterator<Item = usize> + 'a {
        group
            .placements
            .iter()
            .enumerate()
            .filter(|(_, placement)| {
                placement.route == Route::Device && !placement.segments.is_empty()
            })
            .map(|(position, _)| position)
    }

    fn record_single_sample(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        slot: &Slot,
        group: &ImageGroup<'_>,
    ) {
        self.record_group_layouts(
            device,
            command_buffer,
            group,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::TRANSFER_READ,
            true,
        );
        for placement in group.route(Route::Device) {
            if placement.segments.is_empty() {
                continue;
            }
            self.record_image_copy(device, command_buffer, slot, placement);
        }
        self.record_group_layouts(
            device,
            command_buffer,
            group,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            vk::AccessFlags::TRANSFER_READ,
            false,
        );
    }
    fn record_extraction(
        &self,
        device: &ash::Device,
        extractor: &lampas_multisample::Extractor,
        command_buffer: vk::CommandBuffer,
        slot: &mut Slot,
        group: &ImageGroup<'_>,
        warnings: &mut Vec<String>,
    ) -> (
        BTreeSet<usize>,
        Vec<(ObjectId, lampas_model::vulkan::ContentGap)>,
    ) {
        let request = group.request;
        let depth_or_stencil = group
            .aspects
            .iter()
            .any(|aspect| *aspect != ImageAspect::Color);
        let read_layout = if depth_or_stencil {
            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
        } else {
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
        };
        self.record_group_layouts(
            device,
            command_buffer,
            group,
            read_layout,
            vk::AccessFlags::SHADER_READ,
            true,
        );
        let mut recorded = BTreeSet::new();
        let mut gaps: Vec<(ObjectId, lampas_model::vulkan::ContentGap)> = Vec::new();
        for position in Self::device_positions(group) {
            let placement = group.placements[position];
            let Some(packing) = lampas_multisample::SamplePacking::of(
                placement.request.format,
                placement.request.aspect,
            ) else {
                warnings.push(format!(
                    "image #{} sample {} layer {} has no multisample packing for its aspect, so it was not extracted",
                    request.id, placement.sample, placement.array_layer
                ));
                gaps.push((
                    request.id,
                    lampas_model::vulkan::ContentGap::UnpackableSamples,
                ));
                continue;
            };
            let aspect = aspect_flags(placement.request.aspect);
            let Some(view_format) = lampas_multisample::sample_view_format(
                placement.request.format,
                placement.request.aspect,
                placement.request.vk_format.as_raw() as u32,
            ) else {
                warnings.push(format!(
                    "image #{} {} aspect has no per-sample extraction view format, so sample {} layer {} was not extracted",
                    request.id,
                    placement.request.aspect.name(),
                    placement.sample,
                    placement.array_layer
                ));
                gaps.push((
                    request.id,
                    lampas_model::vulkan::ContentGap::ExtractionViewFormat,
                ));
                continue;
            };
            let view_format = vk::Format::from_raw(view_format as i32);
            let extent = mip_extent(request.extent, placement.mip_level);
            let view = unsafe {
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(request.image)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .format(view_format)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(aspect)
                                .base_mip_level(placement.mip_level)
                                .level_count(1)
                                .base_array_layer(placement.array_layer)
                                .layer_count(1),
                        ),
                    None,
                )
            };
            let view = match view {
                Ok(view) => view,
                Err(error) => {
                    warnings.push(format!(
                        "image #{} extraction view failed: {error}, so sample {} layer {} was not captured",
                        request.id, placement.sample, placement.array_layer
                    ));
                    gaps.push((
                        request.id,
                        lampas_model::vulkan::ContentGap::ExtractionViewFailed,
                    ));
                    continue;
                }
            };
            let set_layouts = [extractor.set_layout()];
            let allocate = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(
                    slot.commands
                        .as_ref()
                        .map_or(vk::DescriptorPool::null(), |commands| commands.descriptors),
                )
                .set_layouts(&set_layouts);
            let sets = match unsafe { device.allocate_descriptor_sets(&allocate) } {
                Ok(sets) => sets,
                Err(error) => {
                    warnings.push(format!(
                        "content snapshot descriptor allocation failed: {error}, so sample {} layer {} of image #{} was not captured",
                        placement.sample, placement.array_layer, request.id
                    ));
                    gaps.push((
                        request.id,
                        lampas_model::vulkan::ContentGap::DescriptorExhausted,
                    ));
                    unsafe { device.destroy_image_view(view, None) };
                    break;
                }
            };
            let set = sets[0];
            let mut image_info = vk::DescriptorImageInfo::default();
            let mut buffer_info = vk::DescriptorBufferInfo::default();
            let writes = lampas_multisample::extract_descriptor_writes(
                set,
                view,
                read_layout,
                slot.stagings[placement.block].buffer,
                &mut image_info,
                &mut buffer_info,
            );
            unsafe { device.update_descriptor_sets(&writes, &[]) };
            extractor.record(
                device,
                command_buffer,
                set,
                packing,
                [0, 0],
                extent[0],
                extent[1],
                placement.sample,
                placement.block_offset,
            );
            slot.pending_views.push(view);
            recorded.insert(position);
        }
        self.record_group_layouts(
            device,
            command_buffer,
            group,
            read_layout,
            vk::AccessFlags::SHADER_READ,
            false,
        );
        (recorded, gaps)
    }

    fn record_group_layouts(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        group: &ImageGroup<'_>,
        target: vk::ImageLayout,
        access: vk::AccessFlags,
        forward: bool,
    ) {
        let request = group.request;
        let aspects = aspect_bits(&group.aspects);
        let combined = !self.features.separate_depth_stencil_layouts
            && aspects == aspect_flag(ImageAspect::Depth) | aspect_flag(ImageAspect::Stencil);
        let ranges = &group.device;
        for layout in ranges {
            let mut range = layout.range;
            if combined {
                if range.aspect != aspect_flag(ImageAspect::Depth) {
                    continue;
                }
                range.aspect = aspects;
            }
            let recorded = image_layout(layout.layout);
            let (old, new, source_access, destination_access) = if forward {
                (recorded, target, vk::AccessFlags::MEMORY_WRITE, access)
            } else {
                (
                    target,
                    recorded,
                    access | vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                )
            };
            barrier(
                device,
                command_buffer,
                request.image,
                old,
                new,
                concrete_range(&range, request.mip_levels, request.array_layers),
                source_access,
                destination_access,
            );
        }
    }

    fn record_image_copy(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        slot: &Slot,
        placement: &Placement<ImageRequest>,
    ) {
        let request = placement.request.clone();
        let geometry = request.layout.geometry(request.extent, placement.mip_level);
        let extent = geometry.copy_extent;
        let region = vk::BufferImageCopy::default()
            .buffer_offset(placement.block_offset)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect_flags(request.aspect))
                    .mip_level(placement.mip_level)
                    .base_array_layer(placement.array_layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: extent[0],
                height: extent[1],
                depth: extent[2],
            });
        unsafe {
            device.cmd_copy_image_to_buffer(
                command_buffer,
                request.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                slot.stagings[placement.block].buffer,
                &[region],
            )
        };
    }

    fn record_availability(device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        unsafe {
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            )
        };
    }

    fn adopt_dispatch(
        &self,
        command_buffer: vk::CommandBuffer,
        warnings: &mut Vec<String>,
    ) -> bool {
        let object = command_buffer.as_raw() as *mut c_void;
        match self.set_device_loader_data {
            Some(callback) => {
                let result = unsafe { callback(self.device, object) };
                if result != vk::Result::SUCCESS {
                    warnings.push(format!(
                        "content snapshot could not attach loader dispatch to its command buffer: {result:?}"
                    ));
                    return false;
                }
                true
            }
            None => {
                let dispatch = unsafe { *(self.device.as_raw() as *const usize) };
                unsafe { *(object as *mut usize) = dispatch };
                true
            }
        }
    }

    fn host_written_content(
        &self,
        device: &ash::Device,
        mappings: &HashMap<usize, crate::memory::Mapping>,
        buffers: &[Placement<BufferRequest>],
        memories: &[Placement<MemoryChunk>],
        memory_items: &[(ObjectId, usize)],
        buffer_items: &[usize],
        items: &mut [Option<Item>],
        warnings: &mut Vec<String>,
    ) {
        let mut mapped: Vec<(vk::DeviceMemory, u64)> = Vec::new();
        let mut memory_view =
            |memory: vk::DeviceMemory, start: u64, size: u64| -> Option<(usize, (u64, u64))> {
                if let Some(mapping) = mappings.get(&(memory.as_raw() as usize))
                    && mapping.covers(start, size)
                {
                    return Some((
                        mapping.real_at(start) as usize,
                        (mapping.offset, mapping.end()),
                    ));
                }
                let pointer = unsafe {
                    device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
                }
                .ok()?;
                mapped.push((memory, start));
                Some((pointer as usize + start as usize, (0, u64::MAX)))
            };
        for (position, placement) in buffers.iter().enumerate() {
            if placement.route != Route::Host {
                continue;
            }
            let Some((memory, bind)) = placement.request.host_read else {
                continue;
            };
            let Some((base, window)) = memory_view(memory, bind, placement.size) else {
                warnings.push(format!(
                    "buffer #{} lives in host written memory that could not be mapped at the snapshot boundary, so its content was not captured",
                    placement.request.id
                ));
                continue;
            };
            crate::coherence::invalidate_read(
                memory.as_raw() as usize,
                bind,
                bind.saturating_add(placement.size),
                Some(window),
            );
            let data = unsafe {
                std::slice::from_raw_parts(base as *const u8, placement.size as usize).to_vec()
            };
            if let Some(Some(item)) = items.get_mut(buffer_items[position])
                && let Content::Buffer { data: target, .. } = &mut item.captured.content
            {
                *target = data;
            }
        }
        for placement in memories {
            if placement.route != Route::Host {
                continue;
            }
            let Some((base, window)) = memory_view(
                placement.request.memory,
                placement.request.range_offset,
                placement.size,
            ) else {
                warnings.push(format!(
                    "memory #{} host written range could not be mapped at the snapshot boundary, so its content was not captured",
                    placement.request.id
                ));
                continue;
            };
            crate::coherence::invalidate_read(
                placement.request.memory.as_raw() as usize,
                placement.request.range_offset,
                placement
                    .request
                    .range_offset
                    .saturating_add(placement.size),
                Some(window),
            );
            let data = unsafe {
                std::slice::from_raw_parts(base as *const u8, placement.size as usize).to_vec()
            };
            let Some((_, first)) = memory_items
                .iter()
                .find(|(id, _)| *id == placement.request.id)
            else {
                continue;
            };
            if let Some(Some(item)) = items.get_mut(*first)
                && let Content::Memory { ranges, .. } = &mut item.captured.content
                && let Some(range) = ranges.get_mut(placement.request.index)
            {
                range.data = data;
            }
        }
        for (memory, _) in mapped {
            unsafe { device.unmap_memory(memory) };
        }
    }

    fn host_content(
        &self,
        device: &ash::Device,
        mappings: &HashMap<usize, crate::memory::Mapping>,
        groups: &BTreeMap<ObjectId, (usize, &ImageGroup<'_>)>,
        items: &mut [Option<Item>],
        warnings: &mut Vec<String>,
    ) {
        for (id, (first, group)) in groups {
            if group.host.is_empty() {
                continue;
            }
            let Some(host) = group.request.memory else {
                warnings.push(format!(
                    "image #{id} has no device layout yet and its memory is not host visible, so its content could not be captured"
                ));
                if let Some(Some(item)) = items.get_mut(*first) {
                    item.push_gap(lampas_model::vulkan::ContentGap::HostUnreachable);
                }
                continue;
            };
            let Some((view, owned)) = self.map_host(device, mappings, &host, group, warnings, *id)
            else {
                if let Some(Some(item)) = items.get_mut(*first) {
                    item.push_gap(lampas_model::vulkan::ContentGap::HostUnreachable);
                }
                continue;
            };
            for (index, placement) in group.placements.iter().enumerate() {
                if placement.route != Route::Host {
                    continue;
                }
                match read_host_placement(&view, &host, placement) {
                    Some(data) => {
                        let length_match = data.len() as u64 == placement.size;
                        if !length_match {
                            warnings.push(format!(
                                "image #{id} subresource mip {} layer {} was read from host memory with a length that does not match its footprint",
                                placement.mip_level, placement.array_layer
                            ));
                            if let Some(Some(item)) = items.get_mut(*first) {
                                item.push_gap(lampas_model::vulkan::ContentGap::HostUnreachable);
                            }
                        }
                        if let Some(Some(item)) = items.get_mut(*first)
                            && let Content::Image { layers, .. } = &mut item.captured.content
                            && let Some(layer) = layers.get_mut(index)
                        {
                            layer.data = data;
                        }
                    }
                    None => {
                        warnings.push(format!(
                            "image #{id} subresource mip {} layer {} could not be read from host memory",
                            placement.mip_level, placement.array_layer
                        ));
                        if let Some(Some(item)) = items.get_mut(*first) {
                            item.push_gap(lampas_model::vulkan::ContentGap::HostUnreachable);
                        }
                    }
                }
            }
            if owned {
                unsafe { device.unmap_memory(host.memory) };
            }
        }
    }

    fn map_host(
        &self,
        device: &ash::Device,
        mappings: &HashMap<usize, crate::memory::Mapping>,
        host: &HostMemory,
        group: &ImageGroup<'_>,
        warnings: &mut Vec<String>,
        id: ObjectId,
    ) -> Option<(HostView, bool)> {
        let end = group
            .placements
            .iter()
            .filter(|placement| placement.route == Route::Host)
            .filter_map(|placement| {
                let memory = placement.request.subresources.as_ref()?;
                let entry = memory.find(
                    aspect_flag(placement.request.aspect),
                    placement.mip_level,
                    placement.array_layer,
                )?;
                Some(
                    host.offset
                        .saturating_add(entry.offset)
                        .saturating_add(entry.size),
                )
            })
            .max()?;
        let start = host.offset;
        let (view, owned) = match mappings.get(&(host.memory.as_raw() as usize)) {
            Some(mapping) if mapping.covers(start, end.saturating_sub(start)) => (
                HostView {
                    pointer: mapping.real_at(start),
                    start,
                    end,
                },
                false,
            ),
            Some(_) => {
                warnings.push(format!(
                    "image #{id} lives in memory the application mapped over a range that does not cover it, so its content could not be captured"
                ));
                return None;
            }
            None => {
                let pointer = match unsafe {
                    device.map_memory(host.memory, 0, host.size, vk::MemoryMapFlags::empty())
                } {
                    Ok(pointer) => pointer,
                    Err(error) => {
                        warnings.push(format!(
                            "image #{id} host memory could not be mapped: {error}"
                        ));
                        return None;
                    }
                };
                (
                    HostView {
                        pointer: pointer.cast::<u8>(),
                        start: 0,
                        end: host.size,
                    },
                    true,
                )
            }
        };
        crate::coherence::invalidate_read(
            host.memory.as_raw() as usize,
            view.start,
            view.end,
            Some((view.start, view.end)),
        );
        Some((view, owned))
    }
}

impl Pending {
    pub fn new(stage: ContentStage, frame_index: u32, spool: &SpoolTarget) -> Self {
        Self {
            sequence: 0,
            stage,
            frame_index,
            spool: spool.clone(),
            warnings: Vec::new(),
            device_resources: BTreeSet::new(),
            memories: BTreeSet::new(),
            items: Vec::new(),
            hosts: Vec::new(),
            reads: Vec::new(),
        }
    }

    pub fn merge(&mut self, mut other: Self) {
        let item_base = self.items.len();
        for item in &mut other.reads {
            for index in &mut item.items {
                *index += item_base;
            }
        }
        for index in &mut other.hosts {
            *index += item_base;
        }
        self.items.append(&mut other.items);
        self.hosts.append(&mut other.hosts);
        self.reads.append(&mut other.reads);
        self.device_resources.append(&mut other.device_resources);
        self.memories.append(&mut other.memories);
        self.warnings.append(&mut other.warnings);
    }
}

struct HostView {
    pointer: *const u8,
    start: u64,
    end: u64,
}

impl HostView {
    fn bytes(&self, offset: u64, size: u64) -> Option<&[u8]> {
        if offset < self.start || offset.saturating_add(size) > self.end {
            return None;
        }
        let delta = usize::try_from(offset - self.start).ok()?;
        let length = usize::try_from(size).ok()?;
        Some(unsafe { std::slice::from_raw_parts(self.pointer.add(delta), length) })
    }
}

fn read_host_placement(
    view: &HostView,
    host: &HostMemory,
    placement: &Placement<ImageRequest>,
) -> Option<Vec<u8>> {
    let request = &placement.request;
    let memory = request.subresources.as_ref()?;
    let entry = memory.find(
        aspect_flag(request.aspect),
        placement.mip_level,
        placement.array_layer,
    )?;
    let layout = request.layout;
    let extent = mip_extent(request.extent, placement.mip_level);
    let pitch = u64::from(layout.row_bytes(extent));
    let rows = u64::from(layout.element_rows(extent));
    let slices = u64::from(extent[2]);
    let mut data = Vec::with_capacity(usize::try_from(pitch * rows * slices).ok()?);
    for slice in 0..slices {
        for row in 0..rows {
            let offset = host
                .offset
                .saturating_add(entry.offset)
                .saturating_add(slice.saturating_mul(entry.depth_pitch))
                .saturating_add(row.saturating_mul(entry.row_pitch));
            data.extend_from_slice(view.bytes(offset, pitch)?);
        }
    }
    Some(data)
}

#[derive(Clone, Copy, Default)]
struct Block {
    base: u64,
    size: u64,
}

struct Packer {
    blocks: Vec<Block>,
    capacity: u64,
}

impl Packer {
    fn tier(plan: &Plan) -> u64 {
        fn largest_of<T>(placements: &[Placement<T>]) -> u64 {
            placements
                .iter()
                .filter(|placement| placement.route == Route::Device)
                .map(|placement| placement.size)
                .max()
                .unwrap_or(0)
        }
        let largest = largest_of(&plan.buffers)
            .max(largest_of(&plan.memories))
            .max(largest_of(&plan.images))
            .max(1);
        for tier in STAGING_TIERS {
            if largest <= tier && plan.total.div_ceil(tier) <= STAGING_MAX_BLOCKS {
                return tier;
            }
        }
        *STAGING_TIERS.last().expect("lampas staging tiers exist")
    }

    fn assign<'a, T: 'a>(&mut self, placements: impl Iterator<Item = &'a mut Placement<T>>) {
        for placement in placements {
            let overflow = self
                .blocks
                .last()
                .is_some_and(|block| block.size + placement.size > self.capacity);
            if self.blocks.is_empty() || overflow {
                self.blocks.push(Block {
                    base: placement.offset,
                    size: 0,
                });
            }
            let block_index = self.blocks.len() - 1;
            let block = self.blocks.last_mut().expect("lampas staging block exists");
            placement.block = block_index;
            placement.block_offset = placement.offset - block.base;
            block.size = placement.block_offset + placement.size;
        }
    }
}

impl Staging {
    fn create(
        device: &ash::Device,
        snapshot: &Snapshot,
        size: u64,
        warnings: &mut Vec<String>,
    ) -> Option<Staging> {
        let size = size.max(1);
        let buffer_info = vk::BufferCreateInfo::default()
            .size(size)
            .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = match unsafe { device.create_buffer(&buffer_info, None) } {
            Ok(buffer) => buffer,
            Err(error) => {
                warnings.push(format!("content snapshot staging buffer failed: {error}"));
                return None;
            }
        };
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let properties = snapshot.memory_properties();
        let selected = properties.memory_types[..properties.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(index, _)| requirements.memory_type_bits & (1 << index) != 0)
            .filter(|(_, memory_type)| {
                memory_type
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
            .max_by_key(|(_, memory_type)| {
                u8::from(
                    memory_type
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_CACHED),
                ) * 2
                    + u8::from(
                        memory_type
                            .property_flags
                            .contains(vk::MemoryPropertyFlags::HOST_COHERENT),
                    )
            })
            .map(|(index, memory_type)| {
                (
                    index as u32,
                    memory_type
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_COHERENT),
                )
            });
        let Some((memory_type_index, host_coherent)) = selected else {
            warnings.push(
                "content snapshot found no host visible memory for its staging buffer".to_owned(),
            );
            unsafe { device.destroy_buffer(buffer, None) };
            return None;
        };
        let allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index);
        let memory = match unsafe { device.allocate_memory(&allocate_info, None) } {
            Ok(memory) => memory,
            Err(error) => {
                warnings.push(format!("content snapshot staging memory failed: {error}"));
                unsafe { device.destroy_buffer(buffer, None) };
                return None;
            }
        };
        match unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            Ok(()) => Some(Staging {
                buffer,
                memory,
                host_coherent,
                size,
            }),
            Err(error) => {
                warnings.push(format!("content snapshot staging bind failed: {error}"));
                unsafe {
                    device.free_memory(memory, None);
                    device.destroy_buffer(buffer, None);
                }
                None
            }
        }
    }
}

impl Snapshot {
    fn memory_properties(&self) -> vk::PhysicalDeviceMemoryProperties {
        let mut properties = vk::PhysicalDeviceMemoryProperties::default();
        unsafe {
            (self.instance.get_physical_device_memory_properties)(
                self.physical_device,
                &mut properties,
            )
        };
        properties
    }

    pub fn read_ranges(
        &self,
        ranges: &[(vk::Buffer, u64, u64)],
        warnings: &mut Vec<String>,
    ) -> Option<Vec<Vec<u8>>> {
        if ranges.is_empty() {
            return Some(Vec::new());
        }
        let device = &*self.ash;
        let mut total = 0u64;
        let mut spans = Vec::with_capacity(ranges.len());
        for &(_, _, size) in ranges {
            spans.push(total);
            total = align(total.saturating_add(size));
        }
        let staging = Staging::create(device, self, total, warnings)?;
        let outcome = self.record_ranges(device, &staging, ranges, &spans, warnings);
        let result = outcome.and_then(|(pool, fence)| {
            let collected = self.collect_ranges(device, &staging, fence, ranges, &spans, warnings);
            unsafe { device.destroy_command_pool(pool, None) };
            collected
        });
        unsafe {
            device.destroy_buffer(staging.buffer, None);
            device.free_memory(staging.memory, None);
        }
        result
    }

    fn record_ranges(
        &self,
        device: &ash::Device,
        staging: &Staging,
        ranges: &[(vk::Buffer, u64, u64)],
        spans: &[u64],
        warnings: &mut Vec<String>,
    ) -> Option<(vk::CommandPool, vk::Fence)> {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(error) => {
                warnings.push(format!("indirect readback command pool failed: {error}"));
                return None;
            }
        };
        let result = self.record_ranges_inner(device, pool, staging, ranges, spans, warnings);
        if result.is_none() {
            unsafe { device.destroy_command_pool(pool, None) };
            return None;
        }
        result.map(|fence| (pool, fence))
    }

    fn record_ranges_inner(
        &self,
        device: &ash::Device,
        pool: vk::CommandPool,
        staging: &Staging,
        ranges: &[(vk::Buffer, u64, u64)],
        spans: &[u64],
        warnings: &mut Vec<String>,
    ) -> Option<vk::Fence> {
        let allocate_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let buffers = match unsafe { device.allocate_command_buffers(&allocate_info) } {
            Ok(buffers) => buffers,
            Err(error) => {
                warnings.push(format!("indirect readback command buffer failed: {error}"));
                return None;
            }
        };
        let command_buffer = buffers[0];
        let fence = match unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) } {
            Ok(fence) => fence,
            Err(error) => {
                warnings.push(format!("indirect readback fence failed: {error}"));
                unsafe { device.free_command_buffers(pool, &buffers) };
                return None;
            }
        };
        let mut failed = false;
        if !self.adopt_dispatch(command_buffer, warnings) {
            failed = true;
        }
        if !failed {
            let begin = vk::CommandBufferBeginInfo::default()
                .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            if unsafe { device.begin_command_buffer(command_buffer, &begin) }.is_err() {
                warnings.push("indirect readback command buffer could not be recorded".to_owned());
                failed = true;
            }
        }
        if !failed {
            Snapshot::record_availability(device, command_buffer);
            for (index, &(source, source_offset, size)) in ranges.iter().enumerate() {
                let region = vk::BufferCopy::default()
                    .src_offset(source_offset)
                    .dst_offset(spans[index])
                    .size(size);
                unsafe {
                    device.cmd_copy_buffer(command_buffer, source, staging.buffer, &[region])
                };
            }
            Snapshot::record_host_read_barrier(device, command_buffer);
            if unsafe { device.end_command_buffer(command_buffer) }.is_err() {
                warnings.push("indirect readback command buffer could not be recorded".to_owned());
                failed = true;
            }
        }
        if !failed && unsafe { device.reset_fences(&[fence]) }.is_err() {
            warnings.push("indirect readback fence could not be reset".to_owned());
            failed = true;
        }
        if !failed {
            let command_buffers = [command_buffer];
            let submits = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
            if unsafe {
                let _call = crate::gate::driver().enter(self.queue);
                device.queue_submit(self.queue, &submits, fence)
            }
            .is_err()
            {
                warnings.push("indirect readback could not be submitted".to_owned());
                failed = true;
            }
        }
        if failed {
            unsafe {
                device.destroy_fence(fence, None);
                device.free_command_buffers(pool, &buffers);
            }
            return None;
        }
        Some(fence)
    }

    fn collect_ranges(
        &self,
        device: &ash::Device,
        staging: &Staging,
        fence: vk::Fence,
        ranges: &[(vk::Buffer, u64, u64)],
        spans: &[u64],
        warnings: &mut Vec<String>,
    ) -> Option<Vec<Vec<u8>>> {
        let status = unsafe { device.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NANOSECONDS) };
        unsafe { device.destroy_fence(fence, None) };
        if status.is_err() {
            warnings.push(
                "indirect readback is still executing after its timeout and was abandoned"
                    .to_owned(),
            );
            return None;
        }
        let pointer = match unsafe {
            device.map_memory(staging.memory, 0, staging.size, vk::MemoryMapFlags::empty())
        } {
            Ok(pointer) => pointer.cast::<u8>(),
            Err(error) => {
                warnings.push(format!("indirect readback staging map failed: {error}"));
                return None;
            }
        };
        if !staging.host_coherent {
            let range = vk::MappedMemoryRange::default()
                .memory(staging.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            if let Err(error) = unsafe { device.invalidate_mapped_memory_ranges(&[range]) } {
                warnings.push(format!(
                    "indirect readback staging invalidate failed: {error}"
                ));
            }
        }
        let mut output = Vec::with_capacity(ranges.len());
        for (index, &(_, _, size)) in ranges.iter().enumerate() {
            let size = usize::try_from(size).unwrap_or(usize::MAX);
            let start = usize::try_from(spans[index]).unwrap_or(usize::MAX);
            if start.saturating_add(size) > staging.size as usize {
                unsafe { device.unmap_memory(staging.memory) };
                warnings.push("indirect readback staging overflowed its mapping".to_owned());
                return None;
            }
            let mut bytes = vec![0u8; size];
            unsafe {
                std::ptr::copy_nonoverlapping(pointer.add(start), bytes.as_mut_ptr(), size);
            }
            output.push(bytes);
        }
        unsafe { device.unmap_memory(staging.memory) };
        Some(output)
    }
}

fn group_images<'a>(
    placements: &'a [Placement<ImageRequest>],
) -> BTreeMap<ObjectId, ImageGroup<'a>> {
    let mut groups: BTreeMap<ObjectId, ImageGroup<'a>> = BTreeMap::new();
    for placement in placements {
        let group = groups
            .entry(placement.request.id)
            .or_insert_with(|| ImageGroup {
                request: &placement.request,
                placements: Vec::new(),
                aspects: Vec::new(),
                device: Vec::new(),
                host: Vec::new(),
            });
        if !group.aspects.contains(&placement.request.aspect) {
            group.aspects.push(placement.request.aspect);
        }
        for layout in &placement.request.device {
            if !group.device.contains(layout) {
                group.device.push(*layout);
            }
        }
        for layout in &placement.request.host {
            if !group.host.contains(layout) {
                group.host.push(*layout);
            }
        }
        group.placements.push(placement);
    }
    for group in groups.values_mut() {
        group.device.sort_by_key(layout_key);
        group.host.sort_by_key(layout_key);
    }
    groups
}

pub fn mip_extent(extent: [u32; 3], mip_level: u32) -> [u32; 3] {
    lampas_image::mip_extent(extent, mip_level)
}

fn resolve_count(base: u32, count: u32, limit: u32, remaining: u32) -> u32 {
    if count == remaining {
        limit
    } else {
        base.saturating_add(count).min(limit)
    }
}

fn align(value: u64) -> u64 {
    value.div_ceil(SUBRESOURCE_ALIGNMENT) * SUBRESOURCE_ALIGNMENT
}

fn aspect_flags(aspect: ImageAspect) -> vk::ImageAspectFlags {
    match aspect {
        ImageAspect::Color => vk::ImageAspectFlags::COLOR,
        ImageAspect::Depth => vk::ImageAspectFlags::DEPTH,
        ImageAspect::Stencil => vk::ImageAspectFlags::STENCIL,
        ImageAspect::Plane0 => vk::ImageAspectFlags::PLANE_0,
        ImageAspect::Plane1 => vk::ImageAspectFlags::PLANE_1,
        ImageAspect::Plane2 => vk::ImageAspectFlags::PLANE_2,
    }
}

fn aspect_flag(aspect: ImageAspect) -> u32 {
    lampas_model::vulkan::layout::aspect_flag(aspect)
}

fn aspect_bits(aspects: &[ImageAspect]) -> u32 {
    aspects.iter().map(|aspect| aspect_flag(*aspect)).sum()
}

fn image_layout(layout: u32) -> vk::ImageLayout {
    if layout == UNDEFINED_LAYOUT {
        vk::ImageLayout::UNDEFINED
    } else {
        vk::ImageLayout::from_raw(layout as i32)
    }
}

fn concrete_range(
    range: &SubresourceRange,
    mip_levels: u32,
    array_layers: u32,
) -> vk::ImageSubresourceRange {
    let base_mip_level = range.base_mip_level.min(mip_levels.max(1) - 1);
    let base_array_layer = range.base_array_layer.min(array_layers.max(1) - 1);
    let mip_end = resolve_count(
        base_mip_level,
        range.level_count,
        mip_levels,
        REMAINING_MIP_LEVELS,
    )
    .max(base_mip_level + 1)
    .min(mip_levels.max(1));
    let layer_end = resolve_count(
        base_array_layer,
        range.layer_count,
        array_layers,
        REMAINING_ARRAY_LAYERS,
    )
    .max(base_array_layer + 1)
    .min(array_layers.max(1));
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::from_raw(range.aspect))
        .base_mip_level(base_mip_level)
        .level_count(mip_end - base_mip_level)
        .base_array_layer(base_array_layer)
        .layer_count(layer_end - base_array_layer)
}

fn barrier(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    range: vk::ImageSubresourceRange,
    source_access: vk::AccessFlags,
    destination_access: vk::AccessFlags,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_access_mask(source_access)
        .dst_access_mask(destination_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range);
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        )
    };
}
