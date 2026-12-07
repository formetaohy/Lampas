use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use ash::vk::{self, Handle};
use lampas_capture::{ChunkSpool, SpoolTarget};
use lampas_core::{ObjectAllocator, ObjectId, ObjectKind};
use lampas_image::{ClearValue, PixelFormat};
use lampas_model::Record;
use lampas_model::vulkan::{
    AccelerationStructureBuild, Acquire, CaptureInfo, DescriptorBindingContent, DescriptorContent,
    DescriptorCounts, DescriptorKind, DeviceInfo, InstanceInfo, LayoutRange, LinearImageMemory,
    MemoryBinding, MemoryHeap, MemoryType, Object, PhysicalDeviceInfo, QueryCalibration,
    QueryClock, QueryOrigin, QueryResult, QueueFamilyInfo, QueueInfo, Recording, RecordingBegin,
    SubresourceLayouts, SubresourceMemory, SubresourceRange,
};

struct ImageAspectSet {
    color: bool,
    depth: bool,
    stencil: bool,
    planes: [bool; 3],
}

impl ImageAspectSet {
    fn of(format: PixelFormat) -> Self {
        Self {
            color: format
                .aspect_bytes(lampas_image::ImageAspect::Color)
                .is_some(),
            depth: format
                .aspect_bytes(lampas_image::ImageAspect::Depth)
                .is_some(),
            stencil: format
                .aspect_bytes(lampas_image::ImageAspect::Stencil)
                .is_some(),
            planes: [
                format
                    .aspect_bytes(lampas_image::ImageAspect::Plane0)
                    .is_some(),
                format
                    .aspect_bytes(lampas_image::ImageAspect::Plane1)
                    .is_some(),
                format
                    .aspect_bytes(lampas_image::ImageAspect::Plane2)
                    .is_some(),
            ],
        }
    }
}

use crate::ffi::{DeviceNext, InstanceNext};
use crate::host::CaptureRequest;

#[derive(Clone, Copy)]
pub struct InstanceData {
    pub next: InstanceNext,
    pub properties2: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FormatQuery {
    physical: usize,
    format: i32,
    image_type: i32,
    tiling: i32,
    usage: u32,
    flags: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceFeatures {
    pub dynamic_rendering: bool,
    pub separate_depth_stencil_layouts: bool,
    pub depth_resolve_modes: u32,
    pub stencil_resolve_modes: u32,
}

impl DeviceFeatures {
    pub fn supports_depth_resolve(self) -> bool {
        self.dynamic_rendering && (self.depth_resolve_modes != 0 || self.stencil_resolve_modes != 0)
    }
}

pub struct DeviceData {
    pub next: Arc<DeviceNext>,
    pub instance: InstanceNext,
    pub physical_device: vk::PhysicalDevice,
    pub set_device_loader_data: Option<crate::ffi::SetDeviceLoaderData>,
    pub features: DeviceFeatures,
    pub ash: Arc<ash::Device>,
}

pub struct QueueData {
    pub next: Arc<DeviceNext>,
    pub info: QueueInfo,
    pub device: usize,
}
pub struct CommandBufferData {
    pub id: ObjectId,
    pub recording: u32,
    pub level: u32,
    pub pool: usize,
    pub descriptor_buffers: Vec<lampas_model::vulkan::DescriptorBufferBinding>,
}

#[derive(Default)]
pub struct DescriptorSetState {
    pub bindings: Vec<DescriptorBindingContent>,
    pub generation: u32,
    pub pool: usize,
}

#[derive(Clone, Debug)]
pub struct DescriptorWrite {
    pub size: u64,
    pub kind: DescriptorKind,
    pub content: DescriptorContent,
}

pub struct DescriptorBufferSetResolve {
    pub bindings: Vec<DescriptorBindingContent>,
    pub counts: DescriptorCounts,
    pub missing: usize,
}

#[derive(Clone, Copy)]
pub struct BindingCapacity {
    pub binding: u32,
    pub count: u32,
    pub inline: bool,
}

fn consecutive_targets(
    capacity: &[BindingCapacity],
    binding: u32,
    array_element: u32,
    count: usize,
) -> Vec<(u32, u32)> {
    let Some(position) = capacity.iter().position(|entry| entry.binding == binding) else {
        return Vec::new();
    };
    let inline = capacity[position].inline;
    let mut remaining = count as u64;
    let mut targets = Vec::with_capacity(count);
    let mut start = u64::from(array_element);
    for entry in &capacity[position..] {
        if remaining == 0 {
            break;
        }
        let available = u64::from(entry.count);
        if start >= available {
            start = 0;
            if inline {
                return Vec::new();
            }
            continue;
        }
        let take = remaining.min(available - start);
        for offset in 0..take {
            targets.push((
                entry.binding,
                u32::try_from(start + offset).unwrap_or(u32::MAX),
            ));
        }
        remaining -= take;
        start = 0;
    }
    targets
}

#[derive(Clone, Copy, Debug)]
pub struct UpdateTemplateEntry {
    pub binding: u32,
    pub array_element: u32,
    pub descriptor_type: u32,
    pub offset: u64,
    pub stride: u64,
    pub count: u32,
}

#[derive(Clone, Debug)]
pub struct UpdateTemplateData {
    pub set_layout: ObjectId,
    pub pipeline_layout: ObjectId,
    pub bind_point: u32,
    pub set: u32,
    pub entries: Vec<UpdateTemplateEntry>,
}

pub struct PhysicalDeviceData {
    pub index: u32,
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub driver_version: u32,
    pub device_type: u32,
    pub api_version: u32,
    pub driver_name: String,
    pub driver_info: String,
    pub memory_heaps: Vec<MemoryHeap>,
    pub memory_types: Vec<MemoryType>,
    pub queue_families: Vec<QueueFamilyInfo>,
    pub query_period: f32,
    pub query_valid_bits: u32,
    pub depth_resolve_modes: u32,
    pub stencil_resolve_modes: u32,
    pub resolve_modes_known: bool,
}

impl PhysicalDeviceData {
    fn new(index: u32) -> Self {
        Self {
            index,
            name: String::new(),
            vendor_id: 0,
            device_id: 0,
            driver_version: 0,
            device_type: 0,
            api_version: 0,
            driver_name: String::new(),
            driver_info: String::new(),
            memory_heaps: Vec::new(),
            memory_types: Vec::new(),
            queue_families: Vec::new(),
            query_period: 0.0,
            query_valid_bits: 0,
            depth_resolve_modes: 0,
            stencil_resolve_modes: 0,
            resolve_modes_known: false,
        }
    }

    fn snapshot(&self) -> PhysicalDeviceInfo {
        PhysicalDeviceInfo {
            index: self.index,
            name: self.name.clone(),
            vendor_id: self.vendor_id,
            device_id: self.device_id,
            driver_version: self.driver_version,
            device_type: self.device_type,
            api_version: self.api_version,
            driver_name: self.driver_name.clone(),
            driver_info: self.driver_info.clone(),
            memory_heaps: self.memory_heaps.clone(),
            memory_types: self.memory_types.clone(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SwapchainTemplate {
    pub format: u32,
    pub extent: [u32; 2],
    pub usage: u32,
    pub readable: bool,
    pub array_layers: u32,
    pub flags: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Ownership {
    Unused,
    Shared,
    Exclusive {
        family: u32,
        queue: Option<usize>,
        released_from: Option<u32>,
    },
}

impl Ownership {
    pub fn of(sharing_mode: vk::SharingMode) -> Self {
        match sharing_mode {
            vk::SharingMode::CONCURRENT => Self::Shared,
            _ => Self::Unused,
        }
    }

    pub fn family(self) -> Option<u32> {
        match self {
            Self::Exclusive { family, .. } => Some(family),
            Self::Unused | Self::Shared => None,
        }
    }

    pub fn queue(self) -> Option<usize> {
        match self {
            Self::Exclusive { queue, .. } => queue,
            Self::Unused | Self::Shared => None,
        }
    }

    pub fn released_from(self) -> Option<u32> {
        match self {
            Self::Exclusive { released_from, .. } => released_from,
            Self::Unused | Self::Shared => None,
        }
    }

    pub fn claimed(self, family: u32, queue: usize) -> Self {
        if self == Self::Shared {
            return self;
        }
        Self::Exclusive {
            family,
            queue: Some(queue),
            released_from: None,
        }
    }

    pub fn released(self, family: u32, from: u32, queue: usize) -> Self {
        if self == Self::Shared {
            return self;
        }
        Self::Exclusive {
            family,
            queue: Some(queue),
            released_from: Some(from),
        }
    }

    pub fn acquired(self, family: u32, queue: usize) -> Self {
        if self == Self::Shared {
            return self;
        }
        Self::Exclusive {
            family,
            queue: Some(queue),
            released_from: None,
        }
    }
}

#[derive(Clone, Debug)]
pub enum ResourceEntry {
    Buffer {
        device: usize,
        size: u64,
        readable: bool,
        owner: Ownership,
    },
    Image {
        device: usize,
        format: u32,
        pixel_format: Option<PixelFormat>,
        extent: [u32; 3],
        mip_levels: u32,
        array_layers: u32,
        samples: u32,
        linear: bool,
        layouts: SubresourceLayouts,
        swapchain: bool,
        readable: bool,
        owner: Ownership,
    },
    View {
        image: ObjectId,
    },
    BufferView {
        buffer: ObjectId,
    },
    Other,
}

impl ResourceEntry {
    pub fn device(&self) -> Option<usize> {
        match self {
            Self::Buffer { device, .. } | Self::Image { device, .. } => Some(*device),
            Self::View { .. } | Self::BufferView { .. } | Self::Other => None,
        }
    }
}

pub struct PendingObject {
    pub name: String,
    pub object: Object,
    pub written: bool,
}

pub struct RecordingBuffer {
    pub recording: u32,
    pub id: ObjectId,
    pub level: u32,
    pub begin: RecordingBegin,
    pub commands: Vec<lampas_model::vulkan::Command>,
    pub submitted: bool,
}

pub struct Layer {
    pub request: Option<CaptureRequest>,
    pub spool: SpoolTarget,
    pub objects: ChunkSpool,
    pub contents: ChunkSpool,
    pub frames: ChunkSpool,
    pub last_frames: ChunkSpool,
    pub frame_open: bool,
    pub frame_index: u32,
    pub present_count: u32,
    pub presented_image: Option<ObjectId>,
    pub sequence: u64,
    pub recording_sequence: u32,
    pub queue_sequence: u32,
    pub finished: bool,
    pub boundary_taken: bool,
    pub instances: HashMap<usize, InstanceData>,
    pub devices: HashMap<usize, DeviceData>,
    pub queues: HashMap<usize, QueueData>,
    pub command_buffers: HashMap<usize, CommandBufferData>,
    pub recordings: BTreeMap<u32, RecordingBuffer>,
    pub recording_children: BTreeMap<u32, BTreeSet<u32>>,
    pub frame_recordings: BTreeSet<u32>,
    pub last_frame_recordings: BTreeSet<u32>,
    pub submitted_recordings: BTreeSet<u32>,
    pub last_submitted_recordings: BTreeSet<u32>,
    pub physical_devices: HashMap<usize, PhysicalDeviceData>,
    pub physical_device_instances: HashMap<usize, vk::Instance>,
    pub swapchains: HashMap<usize, (SwapchainTemplate, Vec<ObjectId>)>,
    pub framebuffer_images: HashMap<ObjectId, Vec<ObjectId>>,
    pub render_pass_final_layouts: HashMap<ObjectId, Vec<u32>>,
    pub resources: HashMap<ObjectId, ResourceEntry>,
    pub linear_memory: HashMap<ObjectId, Arc<lampas_model::vulkan::LinearImageMemory>>,
    pub memory_maps: HashMap<usize, crate::memory::Mapping>,
    pub memory_map_counts: HashMap<usize, u32>,
    pub pending: BTreeMap<ObjectId, PendingObject>,
    pub descriptor_sets: BTreeMap<ObjectId, DescriptorSetState>,
    pub update_templates: HashMap<usize, UpdateTemplateData>,
    pub descriptor_snapshot_sequences: HashMap<(ObjectId, u32), u64>,
    pub descriptor_sequence: u64,
    pub referenced_descriptor_sets: BTreeMap<u32, BTreeSet<ObjectId>>,
    pub descriptor_writes: BTreeMap<(ObjectId, u64), DescriptorWrite>,
    pub descriptor_write_generation: u64,
    pub descriptor_buffer_sequences: HashMap<(ObjectId, u64, ObjectId), (u64, u64)>,
    pub referenced_descriptor_buffers: BTreeMap<u32, BTreeSet<(ObjectId, u64, ObjectId)>>,
    pub mapping_starts: BTreeMap<usize, usize>,
    pub acceleration_structures: BTreeMap<u64, ObjectId>,
    pub acceleration_builds:
        BTreeMap<ObjectId, Vec<lampas_model::vulkan::AccelerationStructureBuild>>,
    pub object_ids: HashMap<(ObjectKind, usize), ObjectId>,
    pub handles: HashMap<ObjectId, usize>,
    pub buffer_addresses: BTreeMap<u64, usize>,
    pub buffer_address_of_handle: HashMap<usize, u64>,
    pub referenced: HashSet<ObjectId>,
    pub last_referenced: HashSet<ObjectId>,
    pub frame_used: BTreeSet<ObjectId>,
    pub clock_devices: HashSet<usize>,
    pub image_format_cache: HashMap<FormatQuery, bool>,
    pub format_properties_cache: HashMap<(usize, i32), vk::FormatProperties>,
    pub allocator: ObjectAllocator,
    pub warnings: HashSet<String>,
    pub blockers: HashSet<String>,
    pub session_start: std::time::Instant,
    pub overhead: lampas_model::vulkan::CaptureOverhead,
    pub readback: HashMap<(usize, u32), crate::readback::Pool>,
    pub executor: Option<crate::executor::Executor>,
    pub gate: Arc<crate::gate::Gate>,
    pub content_sequence: u64,
    pub discarded: BTreeSet<u64>,
    pub dirty_queues: BTreeSet<usize>,
}

impl Layer {
    fn new() -> Self {
        let request = match CaptureRequest::from_environment() {
            Ok(request) => request,
            Err(error) => {
                eprintln!("w layer configuration: {error}");
                None
            }
        };
        let spool = match request.as_ref() {
            Some(request) => SpoolTarget::beside(&request.path),
            None => SpoolTarget::temporary(),
        };
        Self {
            request,
            objects: ChunkSpool::new(&spool),
            contents: ChunkSpool::new(&spool),
            frames: ChunkSpool::new(&spool),
            last_frames: ChunkSpool::new(&spool),
            spool,
            frame_open: false,
            frame_index: 1,
            present_count: 0,
            presented_image: None,
            sequence: 0,
            recording_sequence: 0,
            queue_sequence: 0,
            finished: false,
            boundary_taken: false,
            instances: HashMap::new(),
            devices: HashMap::new(),
            queues: HashMap::new(),
            command_buffers: HashMap::new(),
            recordings: BTreeMap::new(),
            recording_children: BTreeMap::new(),
            frame_recordings: BTreeSet::new(),
            last_frame_recordings: BTreeSet::new(),
            submitted_recordings: BTreeSet::new(),
            last_submitted_recordings: BTreeSet::new(),
            physical_devices: HashMap::new(),
            physical_device_instances: HashMap::new(),
            swapchains: HashMap::new(),
            framebuffer_images: HashMap::new(),
            render_pass_final_layouts: HashMap::new(),
            resources: HashMap::new(),
            linear_memory: HashMap::new(),
            memory_maps: HashMap::new(),
            memory_map_counts: HashMap::new(),
            pending: BTreeMap::new(),
            descriptor_sets: BTreeMap::new(),
            update_templates: HashMap::new(),
            descriptor_snapshot_sequences: HashMap::new(),
            descriptor_sequence: 0,
            referenced_descriptor_sets: BTreeMap::new(),
            descriptor_writes: BTreeMap::new(),
            descriptor_write_generation: 0,
            descriptor_buffer_sequences: HashMap::new(),
            referenced_descriptor_buffers: BTreeMap::new(),
            mapping_starts: BTreeMap::new(),
            acceleration_structures: BTreeMap::new(),
            acceleration_builds: BTreeMap::new(),
            object_ids: HashMap::new(),
            handles: HashMap::new(),
            buffer_addresses: BTreeMap::new(),
            buffer_address_of_handle: HashMap::new(),
            referenced: HashSet::new(),
            last_referenced: HashSet::new(),
            frame_used: BTreeSet::new(),
            clock_devices: HashSet::new(),
            image_format_cache: HashMap::new(),
            format_properties_cache: HashMap::new(),
            allocator: ObjectAllocator::default(),
            warnings: HashSet::new(),
            blockers: HashSet::new(),
            session_start: std::time::Instant::now(),
            overhead: lampas_model::vulkan::CaptureOverhead::default(),
            readback: HashMap::new(),
            executor: None,
            gate: Arc::new(crate::gate::Gate::default()),
            content_sequence: 0,
            discarded: BTreeSet::new(),
            dirty_queues: BTreeSet::new(),
        }
    }

    pub fn capturing(&self) -> bool {
        self.request.is_some() && !self.finished
    }

    pub fn begin_submission(&mut self) -> Option<crate::gate::Ticket> {
        if !self.capturing() {
            return None;
        }
        self.gate.enter()
    }

    pub fn record_content_capture(
        &mut self,
        elapsed: std::time::Duration,
        captured: &[crate::readback::Captured],
    ) {
        if !self.capturing() {
            return;
        }
        self.overhead.content_nanos = self
            .overhead
            .content_nanos
            .saturating_add(elapsed.as_nanos().min(u128::from(u64::MAX)) as u64);
        self.overhead.content_snapshots = self.overhead.content_snapshots.saturating_add(1);
        self.overhead.readback_bytes = self.overhead.readback_bytes.saturating_add(
            captured
                .iter()
                .map(|entry| entry.content.byte_len())
                .sum::<u64>(),
        );
    }

    fn account_content(&mut self, elapsed: std::time::Duration) {
        self.overhead.content_nanos = self
            .overhead
            .content_nanos
            .saturating_add(elapsed.as_nanos().min(u128::from(u64::MAX)) as u64);
    }

    pub fn stage_job(
        &mut self,
        job: crate::readback::CaptureJob,
        warnings: Vec<String>,
    ) -> Option<u64> {
        let started = std::time::Instant::now();
        self.drain_content();
        let stage = job.stage;
        let mut pending = crate::readback::Pending::new(stage, &self.spool);
        let mut messages = job.warnings;
        messages.extend(warnings);
        for snapshot in &job.snapshots {
            let key = (snapshot.device.as_raw() as usize, snapshot.family);
            loop {
                let busy = self
                    .readback
                    .values()
                    .map(crate::readback::Pool::busy_bytes)
                    .fold(0u64, u64::saturating_add);
                let Self {
                    readback,
                    memory_maps,
                    ..
                } = self;
                let pool = readback.entry(key).or_default();
                match snapshot.stage(pool, memory_maps, stage, &mut messages, busy) {
                    crate::readback::Staged::Ready(staged) => {
                        pending.merge(staged);
                        break;
                    }
                    crate::readback::Staged::Deferred => {
                        if !self.content_in_flight() {
                            messages.push(format!(
                                "content snapshot on vk device 0x{:x} needed more than the {} MiB staging budget in one frame, so the capture exceeded it instead of waiting for readbacks that were not in flight",
                                snapshot.device.as_raw(),
                                crate::readback::STAGING_BUDGET_MEGABYTES
                            ));
                            let Self {
                                readback,
                                memory_maps,
                                ..
                            } = self;
                            let pool = readback.entry(key).or_default();
                            let crate::readback::Staged::Ready(staged) =
                                snapshot.stage(pool, memory_maps, stage, &mut messages, 0)
                            else {
                                unreachable!("lampas staging without a budget always proceeds");
                            };
                            pending.merge(staged);
                            break;
                        }
                        self.join_content();
                    }
                }
            }
        }
        pending.warnings = messages;
        let executor = self
            .executor
            .get_or_insert_with(|| crate::executor::Executor::new(self.spool.clone()));
        let sequence = executor.submit(pending);
        self.account_content(started.elapsed());
        Some(sequence)
    }

    pub fn dirty_queues(
        &mut self,
        triggers: &BTreeSet<usize>,
    ) -> Vec<(vk::Queue, crate::ffi::FnQueueWaitIdle)> {
        let mut pending = Vec::new();
        for handle in std::mem::take(&mut self.dirty_queues) {
            if triggers.contains(&handle) {
                self.dirty_queues.insert(handle);
                continue;
            }
            let Some(data) = self.queues.get(&handle) else {
                continue;
            };
            if let Some(wait) = data.next.queue_wait_idle {
                pending.push((vk::Queue::from_raw(handle as u64), wait));
            }
        }
        pending
    }

    pub fn discard_content(&mut self, sequence: u64) {
        self.discarded.insert(sequence);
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
            self.account_content(started.elapsed());
        }
    }

    pub fn settle_resources(&mut self, ids: impl IntoIterator<Item = ObjectId>) {
        let Some(executor) = self.executor.as_ref() else {
            return;
        };
        let pending = executor.in_flight_resources();
        if pending.is_empty() {
            return;
        }
        let waiting: Vec<ObjectId> = ids.into_iter().filter(|id| pending.contains(id)).collect();
        if waiting.is_empty() {
            return;
        }
        for id in waiting {
            self.warning(format!(
                "object #{id} was destroyed while a content snapshot still referenced it, so the capture waited for those copies before releasing it"
            ));
        }
        self.join_content();
    }

    pub fn settle_handle(&mut self, kind: ObjectKind, handle: usize) {
        if let Some(id) = self.object_ids.get(&(kind, handle)).copied() {
            self.settle_resources([id]);
        }
    }

    pub fn settle_memory(&mut self, handle: usize) {
        let Some(executor) = self.executor.as_ref() else {
            return;
        };
        let pending = executor.in_flight_resources();
        if pending.is_empty() {
            return;
        }
        let Some(memory) = self.object_ids.get(&(ObjectKind::Memory, handle)).copied() else {
            return;
        };
        if pending
            .iter()
            .any(|id| self.bound_memory(*id) == Some(memory))
        {
            self.warning(format!(
                "memory 0x{handle:x} was freed while a content snapshot still referenced resources it backs, so the capture waited for those copies before releasing it"
            ));
            self.join_content();
        }
    }

    fn bound_memory(&self, id: ObjectId) -> Option<ObjectId> {
        match self.pending.get(&id).map(|entry| &entry.object)? {
            Object::Buffer(buffer) => buffer.memory.memory,
            Object::Image(image) => image.memory.memory,
            _ => None,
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

    fn content_in_flight(&self) -> bool {
        self.executor
            .as_ref()
            .is_some_and(|executor| executor.next_sequence() > self.content_sequence)
    }

    fn append_resolved(&mut self, resolved: crate::executor::Resolved) {
        let crate::executor::Resolved {
            sequence,
            stream,
            warnings,
            slots,
            poisoned,
            retained,
            bytes,
            ..
        } = resolved;
        for slot in &slots {
            if let Some(pool) = self.readback.get_mut(&(slot.device, slot.family)) {
                pool.release(slot.index);
            }
        }
        for slot in &poisoned {
            if let Some(pool) = self.readback.get_mut(&(slot.device, slot.family)) {
                pool.poison(slot.index);
            }
        }
        for entry in retained {
            entry.destroy();
        }
        let discarded = self.discarded.remove(&sequence);
        for message in warnings {
            self.warning(message);
        }
        if discarded || bytes == 0 {
            return;
        }
        self.overhead.content_snapshots = self.overhead.content_snapshots.saturating_add(1);
        self.overhead.readback_bytes = self.overhead.readback_bytes.saturating_add(bytes);
        self.contents
            .merge(stream)
            .expect("lampas content stream append must succeed");
    }

    pub fn release_readback(&mut self) {
        for ((device, _), pool) in std::mem::take(&mut self.readback) {
            if let Some(data) = self.devices.get(&device) {
                pool.destroy(&data.ash);
            }
        }
        self.executor = None;
    }

    pub fn device_features(&self, device: vk::Device) -> Option<DeviceFeatures> {
        self.devices
            .get(&(device.as_raw() as usize))
            .map(|data| data.features)
    }

    pub fn session_nanos(&self) -> u64 {
        self.session_start
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64
    }

    pub fn register_instance(
        &mut self,
        instance: vk::Instance,
        next: InstanceNext,
        properties2: bool,
    ) {
        self.instances.insert(
            instance.as_raw() as usize,
            InstanceData { next, properties2 },
        );
    }

    fn instance_supports_properties2(&self, instance: vk::Instance) -> bool {
        self.instances
            .get(&(instance.as_raw() as usize))
            .is_some_and(|data| data.properties2)
    }

    pub fn unregister_instance(&mut self, instance: vk::Instance) {
        self.instances.remove(&(instance.as_raw() as usize));
    }

    pub fn instance_next(&self, instance: vk::Instance) -> Option<InstanceNext> {
        self.instances
            .get(&(instance.as_raw() as usize))
            .map(|data| data.next)
    }

    pub fn register_physical_devices(
        &mut self,
        instance: vk::Instance,
        devices: impl Iterator<Item = vk::PhysicalDevice>,
    ) {
        for device in devices {
            self.physical_device_instances
                .insert(device.as_raw() as usize, instance);
            self.physical_device_index(device);
        }
    }

    pub fn instance_for_physical_device(
        &self,
        physical_device: vk::PhysicalDevice,
    ) -> Option<vk::Instance> {
        if let Some(instance) = self
            .physical_device_instances
            .get(&(physical_device.as_raw() as usize))
        {
            return Some(*instance);
        }
        if self.instances.len() != 1 {
            return None;
        }
        self.instances
            .keys()
            .next()
            .map(|key| vk::Instance::from_raw(*key as u64))
    }

    pub fn physical_device_index(&mut self, physical_device: vk::PhysicalDevice) -> u32 {
        let key = physical_device.as_raw() as usize;
        if let Some(data) = self.physical_devices.get(&key) {
            return data.index;
        }
        let index = self.physical_devices.len() as u32;
        self.physical_devices
            .insert(key, PhysicalDeviceData::new(index));
        index
    }

    pub fn update_physical_device(
        &mut self,
        physical_device: vk::PhysicalDevice,
        update: impl FnOnce(&mut PhysicalDeviceData) -> bool,
    ) {
        let key = physical_device.as_raw() as usize;
        let index = self.physical_device_index(physical_device);
        let data = self
            .physical_devices
            .entry(key)
            .or_insert_with(|| PhysicalDeviceData::new(index));
        if update(data) {
            let snapshot = data.snapshot();
            self.record(Record::PhysicalDevice(snapshot));
        }
    }

    pub fn physical_device_data(
        &self,
        physical_device: vk::PhysicalDevice,
    ) -> Option<&PhysicalDeviceData> {
        self.physical_devices
            .get(&(physical_device.as_raw() as usize))
    }

    pub fn register_device(&mut self, device: vk::Device, data: DeviceData) {
        self.devices.insert(device.as_raw() as usize, data);
    }

    pub fn unregister_device(&mut self, device: vk::Device) {
        let handle = device.as_raw() as usize;
        self.devices.remove(&handle);
        self.queues.retain(|_, data| data.device != handle);
    }

    pub fn device_next(&self, device: vk::Device) -> Option<Arc<DeviceNext>> {
        self.devices
            .get(&(device.as_raw() as usize))
            .map(|data| Arc::clone(&data.next))
    }

    pub fn register_swapchain(&mut self, swapchain: vk::SwapchainKHR, template: SwapchainTemplate) {
        self.swapchains
            .insert(swapchain.as_raw() as usize, (template, Vec::new()));
    }

    pub fn swapchain_template(&self, swapchain: vk::SwapchainKHR) -> Option<SwapchainTemplate> {
        self.swapchains
            .get(&(swapchain.as_raw() as usize))
            .map(|entry| entry.0)
    }

    pub fn unregister_swapchain(&mut self, swapchain: vk::SwapchainKHR) -> Vec<ObjectId> {
        self.swapchains
            .remove(&(swapchain.as_raw() as usize))
            .map(|entry| entry.1)
            .unwrap_or_default()
    }

    pub fn register_swapchain_image(&mut self, swapchain: vk::SwapchainKHR, image: ObjectId) {
        if image.raw() == 0 && !self.resources.contains_key(&image) {
            return;
        }
        if let Some(entry) = self.swapchains.get_mut(&(swapchain.as_raw() as usize))
            && !entry.1.contains(&image)
        {
            entry.1.push(image);
        }
    }

    pub fn swapchain_image(
        &self,
        swapchain: vk::SwapchainKHR,
        image_index: u32,
    ) -> Option<ObjectId> {
        self.swapchains
            .get(&(swapchain.as_raw() as usize))
            .and_then(|entry| entry.1.get(image_index as usize).copied())
    }

    pub fn record_acquire(
        &mut self,
        swapchain: vk::SwapchainKHR,
        image_index: u32,
        semaphore: Option<ObjectId>,
        device_group: bool,
        queue: Option<vk::Queue>,
    ) {
        if !self.capturing() {
            return;
        }
        let image = self.swapchain_image(swapchain, image_index);
        if image.is_none() {
            self.warning(format!(
                "swapchain 0x{:x} acquired image {image_index} before its images were enumerated",
                swapchain.as_raw()
            ));
        }
        let sequence = self.reserve_sequence();
        let swapchain_id = self.object_id(ObjectKind::Swapchain, swapchain.as_raw() as usize);
        if let Some(image) = image {
            self.set_image_layouts(
                image,
                &present_range(),
                lampas_model::vulkan::layout::UNDEFINED_LAYOUT,
            );
            if self.frame_used.insert(image) {
                self.referenced.insert(image);
            }
        }
        self.record(Record::Acquire(Acquire {
            sequence,
            queue: queue
                .and_then(|queue| self.queue_info(queue))
                .map(|info| info.id)
                .unwrap_or(0),
            swapchain: swapchain_id,
            image: image.unwrap_or(ObjectId::NONE),
            image_index,
            semaphore,
            device_group,
            frame_index: self.present_count + 1,
        }));
    }

    pub fn register_queue(
        &mut self,
        queue: vk::Queue,
        family: u32,
        index: u32,
        next: Arc<DeviceNext>,
        device: usize,
    ) -> QueueInfo {
        if let Some(data) = self.queues.get(&(queue.as_raw() as usize)) {
            return data.info;
        }
        let id = self.queue_sequence;
        self.queue_sequence = self
            .queue_sequence
            .checked_add(1)
            .expect("lampas queue ids exhausted");
        let info = QueueInfo { id, family, index };
        self.queues
            .insert(queue.as_raw() as usize, QueueData { next, info, device });
        self.record(Record::Queue(info));
        info
    }

    pub fn queue_data(&self, queue: vk::Queue) -> Option<&QueueData> {
        self.queues.get(&(queue.as_raw() as usize))
    }

    pub fn queue_info(&self, queue: vk::Queue) -> Option<QueueInfo> {
        self.queue_data(queue).map(|data| data.info)
    }

    pub fn record(&mut self, record: Record) {
        if !self.capturing() {
            return;
        }
        self.push(record);
    }

    pub fn record_shader_group_handles(
        &mut self,
        pipeline: ObjectId,
        first: u32,
        groups: u32,
        data: Vec<u8>,
    ) {
        self.record(Record::ShaderGroupHandles {
            pipeline,
            first,
            groups,
            data,
        });
    }

    pub fn warning(&mut self, message: String) {
        if self.warnings.insert(message.clone()) {
            eprintln!("w {message}");
            self.record(Record::Warning(message));
        }
    }

    pub fn allocate_object(&mut self, kind: ObjectKind, handle: usize) -> ObjectId {
        let id = self.allocator.allocate();
        self.object_ids.insert((kind, handle), id);
        self.handles.insert(id, handle);
        id
    }

    pub fn object_id(&mut self, kind: ObjectKind, handle: usize) -> ObjectId {
        if let Some(id) = self.object_ids.get(&(kind, handle)) {
            let id = *id;
            self.referenced.insert(id);
            return id;
        }
        if handle == 0 {
            return ObjectId::NONE;
        }
        self.warning(format!(
            "capture referenced an unknown {} handle (vk:0x{handle:x})",
            kind.name()
        ));
        ObjectId::NONE
    }

    pub fn object_known(&self, kind: ObjectKind, handle: usize) -> bool {
        self.object_ids.contains_key(&(kind, handle))
    }

    pub fn pipeline_kind(&self, handle: usize) -> Option<ObjectKind> {
        if self
            .object_ids
            .contains_key(&(ObjectKind::GraphicsPipeline, handle))
        {
            return Some(ObjectKind::GraphicsPipeline);
        }
        if self
            .object_ids
            .contains_key(&(ObjectKind::ComputePipeline, handle))
        {
            return Some(ObjectKind::ComputePipeline);
        }
        self.object_ids
            .contains_key(&(ObjectKind::RayTracingPipeline, handle))
            .then_some(ObjectKind::RayTracingPipeline)
    }

    pub fn register_buffer_address(&mut self, handle: usize, address: u64) {
        if address == 0 {
            return;
        }
        if let Some(previous) = self.buffer_address_of_handle.insert(handle, address) {
            if previous == address {
                return;
            }
            self.buffer_addresses.remove(&previous);
        }
        self.buffer_addresses.insert(address, handle);
    }

    pub fn buffer_address(&self, buffer: ObjectId) -> Option<u64> {
        let handle = self.handles.get(&buffer)?;
        self.buffer_address_of_handle.get(handle).copied()
    }

    pub fn buffer_at_address(&mut self, address: u64) -> Option<(ObjectId, u64)> {
        let (&base, &handle) = self.buffer_addresses.range(..=address).next_back()?;
        let offset = address.saturating_sub(base);
        let id = self
            .object_ids
            .get(&(ObjectKind::Buffer, handle))
            .copied()?;
        let size = match self.resources.get(&id) {
            Some(ResourceEntry::Buffer { size, .. }) => *size,
            _ => 0,
        };
        if offset >= size && size != 0 {
            return None;
        }
        self.referenced.insert(id);
        Some((id, offset))
    }

    fn forget_buffer_address(&mut self, handle: usize) {
        if let Some(address) = self.buffer_address_of_handle.remove(&handle) {
            self.buffer_addresses.remove(&address);
        }
    }

    pub fn set_acceleration_structure_address(&mut self, id: ObjectId, address: u64) {
        let previous = match self.object(id) {
            Some(Object::AccelerationStructure(structure)) => {
                let previous = structure.device_address;
                structure.device_address = address;
                previous
            }
            _ => 0,
        };
        if previous == address {
            return;
        }
        if previous != 0 {
            self.acceleration_structures.remove(&previous);
        }
        if address != 0 {
            self.acceleration_structures.insert(address, id);
        }
        self.refresh_object(id);
    }

    pub fn acceleration_structure_at_address(&mut self, address: u64) -> Option<ObjectId> {
        let id = self.acceleration_structures.get(&address).copied()?;
        self.referenced.insert(id);
        Some(id)
    }

    pub fn note_acceleration_build(&mut self, build: &AccelerationStructureBuild) {
        let update = build.mode == vk::BuildAccelerationStructureModeKHR::UPDATE.as_raw() as u32;
        let chain = self
            .acceleration_builds
            .entry(build.destination)
            .or_default();
        if !update {
            chain.clear();
        }
        chain.push(build.clone());
    }

    pub fn note_acceleration_clone(&mut self, source: ObjectId, destination: ObjectId) {
        let Some(chain) = self.acceleration_builds.get(&source).cloned() else {
            self.acceleration_builds.remove(&destination);
            return;
        };
        let chain = chain
            .into_iter()
            .map(|mut build| {
                build.destination = destination;
                build
            })
            .collect();
        self.acceleration_builds.insert(destination, chain);
    }

    pub fn acceleration_inputs(&self, targets: &mut BTreeSet<ObjectId>) {
        for (structure, chain) in &self.acceleration_builds {
            if !self.pending.contains_key(structure) {
                continue;
            }
            for build in chain {
                for geometry in &build.geometries {
                    crate::frame::collect_geometry_resources(geometry, targets);
                }
            }
        }
    }

    pub fn blocker(&mut self, message: String) {
        if !self.capturing() {
            return;
        }
        if self.blockers.insert(message.clone()) {
            eprintln!("w {message}");
            self.record(Record::ReplayBlocker(message));
        }
    }

    pub fn register_object(
        &mut self,
        kind: ObjectKind,
        handle: usize,
        object: Object,
        entry: ResourceEntry,
    ) -> ObjectId {
        let id = self.allocate_object(kind, handle);
        self.pending.insert(
            id,
            PendingObject {
                name: String::new(),
                object,
                written: false,
            },
        );
        self.resources.insert(id, entry);
        id
    }

    pub fn resource(&self, id: ObjectId) -> Option<&ResourceEntry> {
        self.resources.get(&id)
    }

    pub fn object(&mut self, id: ObjectId) -> Option<&mut Object> {
        self.pending.get_mut(&id).map(|entry| &mut entry.object)
    }

    pub fn refresh_object(&mut self, id: ObjectId) {
        if let Some(entry) = self.pending.get_mut(&id) {
            entry.written = false;
        }
        self.write_object(id);
    }

    fn write_object(&mut self, id: ObjectId) {
        let Some(entry) = self.pending.get_mut(&id) else {
            return;
        };
        if entry.written {
            return;
        }
        entry.written = true;
        let record = Record::ObjectCreated {
            id,
            name: entry.name.clone(),
            object: Box::new(entry.object.clone()),
        };
        let payload = record
            .encode()
            .expect("lampas object record encoding must succeed");
        self.objects
            .push(record.chunk_id(), record.category(), &payload)
            .expect("lampas object stream append must succeed");
    }

    pub fn destroy_object(&mut self, kind: ObjectKind, handle: usize) {
        let Some(id) = self.object_ids.remove(&(kind, handle)) else {
            return;
        };
        if kind == ObjectKind::Buffer {
            self.forget_buffer_address(handle);
        }
        if kind == ObjectKind::AccelerationStructure {
            self.acceleration_builds.remove(&id);
        }
        self.write_object(id);
        self.handles.remove(&id);
        self.resources.remove(&id);
        self.descriptor_sets.remove(&id);
        self.pending.remove(&id);
        self.referenced.remove(&id);
        if kind == ObjectKind::DescriptorSet {
            self.forget_descriptor_sequences(id);
        }
        self.record(Record::ObjectDestroyed(id));
    }

    fn forget_descriptor_sequences(&mut self, set: ObjectId) {
        self.descriptor_snapshot_sequences
            .retain(|(candidate, _), _| *candidate != set);
    }

    pub fn destroy_resource(&mut self, kind: ObjectKind, id: ObjectId) {
        if let Some(handle) = self.handles.get(&id).copied() {
            self.destroy_object(kind, handle);
        }
    }

    pub fn reset_command_pool(&mut self, pool: usize) {
        for data in self.command_buffers.values_mut() {
            if data.pool == pool {
                data.recording = 0;
            }
        }
        self.retain_recordings();
    }

    pub fn retain_recordings(&mut self) {
        let mut keep: BTreeSet<u32> = BTreeSet::new();
        for data in self.command_buffers.values() {
            if data.recording != 0 {
                keep.insert(data.recording);
            }
        }
        keep.extend(self.frame_recordings.iter().copied());
        keep.extend(self.last_frame_recordings.iter().copied());
        keep.extend(self.submitted_recordings.iter().copied());
        keep.extend(self.last_submitted_recordings.iter().copied());
        let mut pending: Vec<u32> = keep.iter().copied().collect();
        while let Some(recording) = pending.pop() {
            if let Some(children) = self.recording_children.get(&recording) {
                for child in children {
                    if keep.insert(*child) {
                        pending.push(*child);
                    }
                }
            }
        }
        self.recordings
            .retain(|recording, _| keep.contains(recording));
        self.recording_children
            .retain(|recording, _| keep.contains(recording));
        self.referenced_descriptor_sets
            .retain(|recording, _| keep.contains(recording));
        self.submitted_recordings
            .retain(|recording| keep.contains(recording));
    }

    pub fn destroy_command_pool(&mut self, pool: usize) {
        let command_buffers: Vec<usize> = self
            .command_buffers
            .iter()
            .filter(|(_, data)| data.pool == pool)
            .map(|(handle, _)| *handle)
            .collect();
        for handle in command_buffers {
            self.command_buffers.remove(&handle);
            detach_command_buffer(vk::CommandBuffer::from_raw(handle as u64));
            self.destroy_object(ObjectKind::CommandBuffer, handle);
        }
        self.destroy_object(ObjectKind::CommandPool, pool);
    }

    pub fn name_object(&mut self, kind: ObjectKind, handle: usize, name: String) {
        if let Some(id) = self.object_ids.get(&(kind, handle)).copied() {
            self.write_object(id);
            if let Some(entry) = self.pending.get_mut(&id) {
                entry.name = name.clone();
            }
            self.record(Record::ObjectNamed { id, name });
        }
    }

    pub fn record_instance_info(&mut self, info: InstanceInfo) {
        self.record(Record::Instance(info));
    }

    pub fn record_capture_info(&mut self, info: CaptureInfo) {
        self.record(Record::CaptureInfo(info));
    }

    pub fn record_query_results(
        &mut self,
        pool: ObjectId,
        device: usize,
        first: u32,
        count: u32,
        data_size: usize,
        data: *const std::ffi::c_void,
        stride: u64,
        flags: vk::QueryResultFlags,
    ) {
        if !self.capturing() || count == 0 {
            return;
        }
        let Some(Object::QueryPool(query_pool)) =
            self.pending.get(&pool).map(|entry| &entry.object)
        else {
            self.warning(format!(
                "query results of pool #{} were not recorded because capture holds no query pool object for it",
                pool.raw()
            ));
            return;
        };
        let counters = query_pool.counters();
        if counters == 0 {
            self.warning(format!(
                "query results of pool #{} were not recorded because the pool stores no counters",
                pool.raw()
            ));
            return;
        }
        let physical = self.devices.get(&device).map(|data| data.physical_device);
        let index = physical
            .and_then(|physical| {
                self.physical_devices
                    .get(&(physical.as_raw() as usize))
                    .map(|data| data.index)
            })
            .unwrap_or(0);
        let width = if flags.contains(vk::QueryResultFlags::TYPE_64) {
            8u64
        } else {
            4u64
        };
        let statuses = flags.contains(vk::QueryResultFlags::WITH_STATUS_KHR);
        let availability = statuses || flags.contains(vk::QueryResultFlags::WITH_AVAILABILITY);
        let slot = width * u64::from(counters) + if availability { width } else { 0 };
        let extent = if count == 1 {
            slot
        } else {
            (u64::from(count) - 1)
                .checked_mul(stride)
                .and_then(|span| span.checked_add(slot))
                .unwrap_or(u64::MAX)
        };
        if stride < slot && count > 1 {
            self.warning(format!(
                "query results of pool #{} for {count} queries were not recorded because a stride of {stride} bytes cannot hold a {slot} byte slot",
                pool.raw()
            ));
            return;
        }
        if u64::try_from(data_size).unwrap_or(0) < extent {
            self.warning(format!(
                "query results of pool #{} were not recorded because {data_size} bytes cannot hold the {extent} bytes of {count} queries",
                pool.raw()
            ));
            return;
        }
        let base = data.cast::<u8>();
        let read = |offset: u64| -> u64 {
            unsafe {
                if width == 8 {
                    std::ptr::read_unaligned(base.add(offset as usize).cast::<u64>())
                } else {
                    u64::from(std::ptr::read_unaligned(
                        base.add(offset as usize).cast::<u32>(),
                    ))
                }
            }
        };
        let mut values = Vec::with_capacity(count as usize * counters as usize);
        let mut available = Vec::with_capacity(count as usize);
        for position in 0..count {
            let offset = u64::from(position) * stride;
            for counter in 0..counters {
                values.push(read(offset + width * u64::from(counter)));
            }
            if availability {
                let raw = read(offset + width * u64::from(counters));
                let signed = if width == 8 {
                    raw as i64
                } else {
                    i64::from((raw as u32) as i32)
                };
                available.push(if statuses { signed >= 0 } else { raw != 0 });
            }
        }
        let origin = QueryOrigin::Application;
        let sequence = self.reserve_sequence();
        let result = match QueryResult::new(
            pool,
            index,
            first,
            count,
            counters,
            self.query_period(index),
            self.query_valid_bits(index),
            origin,
            values,
            availability.then_some(available),
            sequence,
        ) {
            Ok(result) => result,
            Err(error) => {
                self.warning(format!(
                    "query pool #{} result of {count} queries could not be recorded: {error}",
                    pool.raw()
                ));
                return;
            }
        };
        self.record(Record::QueryResult(result));
    }

    fn query_period(&self, device: u32) -> f32 {
        self.physical_devices
            .values()
            .find(|data| data.index == device)
            .map(|data| data.query_period)
            .unwrap_or(0.0)
    }

    pub fn record_query_clock(&mut self, device: vk::Device) {
        if !self.capturing() {
            return;
        }
        let handle = device.as_raw() as usize;
        let Some(device_data) = self.devices.get(&handle) else {
            return;
        };
        let calibrate = device_data.next.get_calibrated_timestamps;
        let physical_device = device_data.physical_device;
        let instance = self.instance_for_physical_device(physical_device);
        let index = self
            .physical_devices
            .get(&(physical_device.as_raw() as usize))
            .map(|data| data.index);
        let period = index.map(|index| self.query_period(index)).unwrap_or(0.0);
        let valid_bits = index
            .map(|index| self.query_valid_bits(index))
            .unwrap_or(64);
        let Some(calibrate) = calibrate else {
            return;
        };
        let Some(index) = index else {
            return;
        };
        let Some(instance) = instance else {
            return;
        };
        let Some(enumerator) = self
            .instance_next(instance)
            .and_then(|next| next.get_physical_device_calibrateable_time_domains)
        else {
            return;
        };
        let mut count = 0u32;
        if unsafe { enumerator(physical_device, &mut count, std::ptr::null_mut()) }
            != vk::Result::SUCCESS
            || count == 0
        {
            return;
        }
        let mut domains = vec![0i32; count as usize];
        if unsafe { enumerator(physical_device, &mut count, domains.as_mut_ptr()) }
            != vk::Result::SUCCESS
        {
            return;
        }
        domains.truncate(count as usize);
        let wanted: Vec<lampas_model::vulkan::TimeDomain> = domains
            .iter()
            .filter_map(|code| lampas_model::vulkan::TimeDomain::from_vulkan(*code))
            .collect();
        if wanted.is_empty() {
            return;
        }
        let infos: Vec<vk::CalibratedTimestampInfoKHR<'_>> = wanted
            .iter()
            .map(|domain| {
                vk::CalibratedTimestampInfoKHR::default()
                    .time_domain(vk::TimeDomainKHR::from_raw(domain.vulkan_code()))
            })
            .collect();
        let mut readings = vec![0u64; infos.len()];
        let mut deviation = 0u64;
        if unsafe {
            calibrate(
                device,
                infos.len() as u32,
                infos.as_ptr(),
                readings.as_mut_ptr(),
                &mut deviation,
            )
        } != vk::Result::SUCCESS
        {
            return;
        }
        let clock = QueryClock {
            device: index,
            period,
            valid_bits,
            max_deviation: deviation,
            calibrations: wanted
                .into_iter()
                .zip(readings)
                .map(|(domain, reading)| QueryCalibration { domain, reading })
                .collect(),
        };
        self.record(Record::QueryClock(clock));
    }

    fn query_valid_bits(&self, device: u32) -> u32 {
        self.physical_devices
            .values()
            .find(|data| data.index == device)
            .map(|data| data.query_valid_bits)
            .unwrap_or(64)
    }

    pub fn record_device_info(&mut self, info: DeviceInfo) {
        self.record(Record::Device(info));
    }

    pub fn probe_linear_image(&mut self, device: vk::Device, id: ObjectId) {
        let Some(ResourceEntry::Image {
            linear,
            mip_levels,
            array_layers,
            ..
        }) = self.resources.get(&id)
        else {
            return;
        };
        if !*linear {
            return;
        }
        let (mip_levels, array_layers) = (*mip_levels, *array_layers);
        let Some(handle) = self.handles.get(&id).copied() else {
            return;
        };
        self.probe_image_subresource_layout(
            device,
            vk::Image::from_raw(handle as u64),
            mip_levels,
            array_layers,
        );
    }

    pub fn probe_image_subresource_layout(
        &mut self,
        device: vk::Device,
        image: vk::Image,
        mip_levels: u32,
        array_layers: u32,
    ) {
        let Some(id) = self
            .object_ids
            .get(&(ObjectKind::Image, image.as_raw() as usize))
            .copied()
        else {
            return;
        };
        let Some(data) = self.devices.get(&(device.as_raw() as usize)) else {
            return;
        };
        let next = Arc::clone(&data.next);
        let Some(query) = next.get_image_subresource_layout else {
            return;
        };
        let Some(ImageAspectSet {
            color,
            depth,
            stencil,
            planes,
        }) = self.asset_aspects(id)
        else {
            return;
        };
        let mut entries = Vec::new();
        let mut record = |aspect: u32, mip_level: u32, array_layer: u32| {
            let subresource = vk::ImageSubresource::default()
                .aspect_mask(vk::ImageAspectFlags::from_raw(aspect))
                .mip_level(mip_level)
                .array_layer(array_layer);
            let mut layout = vk::SubresourceLayout::default();
            unsafe { query(device, image, &subresource, &mut layout) };
            entries.push(SubresourceMemory {
                aspect,
                mip_level,
                array_layer,
                offset: layout.offset,
                size: layout.size,
                row_pitch: layout.row_pitch,
                array_pitch: layout.array_pitch,
                depth_pitch: layout.depth_pitch,
            });
        };
        let aspects = [
            (
                lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Color),
                color,
            ),
            (
                lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Depth),
                depth,
            ),
            (
                lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Stencil),
                stencil,
            ),
            (
                lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Plane0),
                planes[0],
            ),
            (
                lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Plane1),
                planes[1],
            ),
            (
                lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Plane2),
                planes[2],
            ),
        ];
        for (aspect, present) in aspects {
            if !present {
                continue;
            }
            for mip_level in 0..mip_levels {
                for array_layer in 0..array_layers {
                    record(aspect, mip_level, array_layer);
                }
            }
        }
        if entries.is_empty() {
            return;
        }
        let memory = LinearImageMemory {
            image: id,
            subresources: entries,
        };
        self.linear_memory.insert(id, Arc::new(memory.clone()));
        self.record(Record::LinearImageMemory(memory));
    }

    fn asset_aspects(&self, id: ObjectId) -> Option<ImageAspectSet> {
        let format = match self.resources.get(&id) {
            Some(ResourceEntry::Image { pixel_format, .. }) => (*pixel_format)?,
            _ => return None,
        };
        Some(ImageAspectSet::of(format))
    }

    pub fn set_image_layouts(&mut self, image: ObjectId, range: &SubresourceRange, layout: u32) {
        let referenced = &mut self.referenced;
        if let Some(ResourceEntry::Image { layouts, .. }) = self.resources.get_mut(&image) {
            layouts.set(range, layout);
            referenced.insert(image);
        }
    }

    pub fn image_layouts(&self, image: ObjectId) -> Option<&SubresourceLayouts> {
        match self.resources.get(&image) {
            Some(ResourceEntry::Image { layouts, .. }) => Some(layouts),
            _ => None,
        }
    }

    pub fn image_layout_ranges(&self, image: ObjectId) -> Vec<LayoutRange> {
        self.image_layouts(image)
            .map(SubresourceLayouts::ranges)
            .unwrap_or_default()
    }

    pub fn reserve_sequence(&mut self) -> u64 {
        self.sequence = self.sequence.saturating_add(1);
        self.sequence
    }

    pub fn image_of_view(&self, view: ObjectId) -> Option<ObjectId> {
        match self.resources.get(&view) {
            Some(ResourceEntry::View { image }) => Some(*image),
            _ => None,
        }
    }

    pub fn buffer_of_view(&self, view: ObjectId) -> Option<ObjectId> {
        match self.resources.get(&view) {
            Some(ResourceEntry::BufferView { buffer }) => Some(*buffer),
            _ => None,
        }
    }

    pub fn pixel_format_of_view(&self, view: ObjectId) -> Option<PixelFormat> {
        match self.resources.get(&self.image_of_view(view)?) {
            Some(ResourceEntry::Image { pixel_format, .. }) => *pixel_format,
            _ => None,
        }
    }

    pub fn physical_device_of(&self, device: vk::Device) -> Option<vk::PhysicalDevice> {
        self.devices
            .get(&(device.as_raw() as usize))
            .map(|data| data.physical_device)
    }

    pub fn surface_supported_usage(
        &self,
        physical: vk::PhysicalDevice,
        surface: vk::SurfaceKHR,
    ) -> Option<vk::ImageUsageFlags> {
        if surface.as_raw() == 0 {
            return None;
        }
        let instance = self.instance_for_physical_device(physical)?;
        let next = self.instance_next(instance)?;
        let query = next.get_physical_device_surface_capabilities?;
        let mut capabilities = vk::SurfaceCapabilitiesKHR::default();
        let result = unsafe { query(physical, surface, &mut capabilities) };
        (result == vk::Result::SUCCESS).then_some(capabilities.supported_usage_flags)
    }

    pub fn format_supports_transfer(
        &mut self,
        device: vk::Device,
        format: vk::Format,
        tiling: vk::ImageTiling,
    ) -> bool {
        let Some(properties) = self.format_properties(device, format) else {
            return false;
        };
        let features = match tiling {
            vk::ImageTiling::LINEAR => properties.linear_tiling_features,
            _ => properties.optimal_tiling_features,
        };
        features.contains(vk::FormatFeatureFlags::TRANSFER_SRC)
    }

    fn format_properties(
        &mut self,
        device: vk::Device,
        format: vk::Format,
    ) -> Option<vk::FormatProperties> {
        let physical = self.physical_device_of(device)?;
        let key = (physical.as_raw() as usize, format.as_raw());
        if let Some(properties) = self.format_properties_cache.get(&key) {
            return Some(*properties);
        }
        let instance = self.instance_for_physical_device(physical)?;
        let next = self.instance_next(instance)?;
        let mut properties = vk::FormatProperties::default();
        unsafe { (next.get_physical_device_format_properties)(physical, format, &mut properties) };
        self.format_properties_cache.insert(key, properties);
        Some(properties)
    }

    pub fn image_format_supports(
        &mut self,
        device: vk::Device,
        info: &vk::ImageCreateInfo<'_>,
        usage: vk::ImageUsageFlags,
    ) -> bool {
        let Some(physical) = self.physical_device_of(device) else {
            return false;
        };
        let Some(instance) = self.instance_for_physical_device(physical) else {
            return false;
        };
        let Some(next) = self.instance_next(instance) else {
            return false;
        };
        if !self.instance_supports_properties2(instance) {
            return self.format_supports_transfer(device, info.format, info.tiling);
        }
        let Some(query) = next.get_physical_device_image_format_properties2 else {
            return self.format_supports_transfer(device, info.format, info.tiling);
        };
        let key = FormatQuery {
            physical: physical.as_raw() as usize,
            format: info.format.as_raw(),
            image_type: info.image_type.as_raw(),
            tiling: info.tiling.as_raw(),
            usage: usage.as_raw(),
            flags: info.flags.as_raw(),
        };
        if let Some(answer) = self.image_format_cache.get(&key) {
            return *answer;
        }
        let mut properties = vk::ImageFormatProperties2::default();
        let query_info = vk::PhysicalDeviceImageFormatInfo2::default()
            .format(info.format)
            .ty(info.image_type)
            .tiling(info.tiling)
            .usage(usage)
            .flags(info.flags);
        let answer = unsafe {
            query(
                physical,
                (&raw const query_info).cast(),
                (&raw mut properties).cast(),
            )
        } == vk::Result::SUCCESS;
        self.image_format_cache.insert(key, answer);
        answer
    }

    pub fn view_range(&self, view: ObjectId) -> Option<(ObjectId, SubresourceRange)> {
        match self.pending.get(&view).map(|entry| &entry.object) {
            Some(Object::ImageView(image_view)) => Some((
                image_view.image,
                SubresourceRange {
                    aspect: image_view.aspects,
                    base_mip_level: image_view.base_mip_level,
                    level_count: image_view.level_count,
                    base_array_layer: image_view.base_array_layer,
                    layer_count: image_view.layer_count,
                },
            )),
            _ => None,
        }
    }

    pub fn framebuffer(&self, id: ObjectId) -> Option<&lampas_model::vulkan::Framebuffer> {
        match self.pending.get(&id).map(|entry| &entry.object) {
            Some(Object::Framebuffer(framebuffer)) => Some(framebuffer),
            _ => None,
        }
    }

    pub fn render_pass(&self, id: ObjectId) -> Option<&lampas_model::vulkan::RenderPass> {
        match self.pending.get(&id).map(|entry| &entry.object) {
            Some(Object::RenderPass(render_pass)) => Some(render_pass),
            _ => None,
        }
    }

    pub fn render_pass_clear(
        &self,
        render_pass: ObjectId,
        index: u32,
        value: &vk::ClearValue,
    ) -> ClearValue {
        let depth_stencil = match self.render_pass(render_pass) {
            Some(pass) => match pass.attachments.get(index as usize) {
                Some(attachment) => depth_stencil_format(attachment.format),
                None => false,
            },
            None => false,
        };
        if depth_stencil {
            unsafe {
                ClearValue::DepthStencil {
                    depth: value.depth_stencil.depth,
                    stencil: value.depth_stencil.stencil,
                }
            }
        } else {
            let format = self
                .render_pass(render_pass)
                .and_then(|pass| pass.attachments.get(index as usize))
                .and_then(|attachment| PixelFormat::from_vulkan_raw(attachment.format));
            match format.and_then(PixelFormat::numeric_class) {
                Some(lampas_image::NumericClass::Uint) => {
                    ClearValue::Uint(unsafe { value.color.uint32 })
                }
                Some(lampas_image::NumericClass::Sint) => {
                    ClearValue::Sint(unsafe { value.color.int32 })
                }
                Some(lampas_image::NumericClass::Float) | None => {
                    ClearValue::Float(unsafe { value.color.float32 })
                }
            }
        }
    }

    pub fn bind_memory(&mut self, id: ObjectId, memory: ObjectId, offset: u64) {
        let binding = MemoryBinding {
            memory: Some(memory),
            offset,
        };
        let Some(object) = self.object(id) else {
            return;
        };
        object.set_memory(binding);
        self.write_object_memory(id, binding);
    }

    pub fn record_map(
        &mut self,
        memory: vk::DeviceMemory,
        offset: u64,
        size: u64,
        pointer: *mut std::ffi::c_void,
    ) {
        if pointer.is_null() {
            return;
        }
        if let Some(count) = self.memory_map_counts.get_mut(&(memory.as_raw() as usize)) {
            *count = count.saturating_add(1);
            return;
        }
        let size = self
            .allocation_size(vk::DeviceMemory::from_raw(memory.as_raw()))
            .map(|total| size.min(total.saturating_sub(offset)))
            .unwrap_or(size);
        self.memory_maps.insert(
            memory.as_raw() as usize,
            crate::memory::Mapping {
                memory,
                offset,
                size,
                pointer: pointer as usize,
            },
        );
        self.mapping_starts
            .insert(pointer as usize, memory.as_raw() as usize);
        self.memory_map_counts.insert(memory.as_raw() as usize, 1);
    }

    pub fn memory_at_pointer(&self, pointer: usize, len: u64) -> Option<(ObjectId, u64)> {
        let (start, memory) = self.mapping_starts.range(..=pointer).next_back()?;
        let mapping = self.memory_maps.get(memory)?;
        let offset = pointer - start;
        if u64::try_from(offset).ok()? + len > mapping.size {
            return None;
        }
        let id = self
            .object_ids
            .get(&(ObjectKind::Memory, *memory))
            .copied()?;
        Some((id, mapping.offset + offset as u64))
    }

    pub fn allocation_size(&self, memory: vk::DeviceMemory) -> Option<u64> {
        let id = self
            .object_ids
            .get(&(ObjectKind::Memory, memory.as_raw() as usize))
            .copied()?;
        match self.pending.get(&id).map(|entry| &entry.object)? {
            Object::Memory(allocation) => Some(allocation.allocation_size),
            _ => None,
        }
    }

    pub fn forget_map(&mut self, memory: vk::DeviceMemory) {
        let key = memory.as_raw() as usize;
        let Some(count) = self.memory_map_counts.get_mut(&key) else {
            if let Some(mapping) = self.memory_maps.remove(&key) {
                self.mapping_starts.remove(&mapping.pointer);
            }
            return;
        };
        if *count > 1 {
            *count -= 1;
            return;
        }
        self.memory_map_counts.remove(&key);
        if let Some(mapping) = self.memory_maps.remove(&key) {
            self.mapping_starts.remove(&mapping.pointer);
        }
    }

    pub fn host_memory_of_image(&self, id: ObjectId) -> Option<crate::memory::HostMemory> {
        let ResourceEntry::Image {
            device,
            linear: true,
            ..
        } = self.resources.get(&id)?
        else {
            return None;
        };
        let Object::Image(image) = &self.pending.get(&id)?.object else {
            return None;
        };
        let memory_id = image.memory.memory?;
        let Object::Memory(allocation) = &self.pending.get(&memory_id)?.object else {
            return None;
        };
        let physical = self.devices.get(device)?.physical_device;
        let type_index = usize::try_from(allocation.memory_type_index).ok()?;
        let type_flags = self
            .physical_device_data(physical)?
            .memory_types
            .get(type_index)?
            .flags;
        let flags = vk::MemoryPropertyFlags::from_raw(type_flags);
        if !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            return None;
        }
        let handle = *self.handles.get(&memory_id)?;
        Some(crate::memory::HostMemory {
            memory: vk::DeviceMemory::from_raw(handle as u64),
            offset: image.memory.offset,
            size: allocation.allocation_size,
        })
    }

    fn write_object_memory(&mut self, id: ObjectId, binding: MemoryBinding) {
        self.write_object(id);
        self.record(Record::ObjectMemory { id, binding });
    }

    pub fn register_descriptor_set(&mut self, set: ObjectId, pool: usize) {
        self.descriptor_sets.insert(
            set,
            DescriptorSetState {
                bindings: Vec::new(),
                generation: 0,
                pool,
            },
        );
    }

    pub fn forget_descriptor_set(&mut self, set: ObjectId) {
        self.descriptor_sets.remove(&set);
        self.forget_descriptor_sequences(set);
        if let Some(handle) = self.handles.get(&set).copied() {
            self.destroy_object(ObjectKind::DescriptorSet, handle);
        }
    }

    pub fn forget_descriptor_sets(&mut self, sets: &[ObjectId]) {
        for set in sets {
            self.forget_descriptor_set(*set);
        }
    }

    pub fn forget_descriptor_pool(&mut self, pool: usize) {
        let sets: Vec<ObjectId> = self
            .descriptor_sets
            .iter()
            .filter(|(_, state)| state.pool == pool)
            .map(|(set, _)| *set)
            .collect();
        self.forget_descriptor_sets(&sets);
    }

    pub fn apply_descriptor_write(&mut self, set: ObjectId, bindings: &[DescriptorBindingContent]) {
        let state = self.descriptor_sets.entry(set).or_default();
        for binding in bindings {
            match state.bindings.iter_mut().find(|existing| {
                existing.binding == binding.binding && existing.array_index == binding.array_index
            }) {
                Some(existing) => existing.content = binding.content.clone(),
                None => state.bindings.push(binding.clone()),
            }
        }
        state.generation = state.generation.saturating_add(1);
    }

    pub fn descriptor_generation(&self, set: ObjectId) -> u32 {
        self.descriptor_sets
            .get(&set)
            .map(|state| state.generation)
            .unwrap_or(0)
    }

    pub fn descriptor_bindings(&self, set: ObjectId) -> Option<&[DescriptorBindingContent]> {
        self.descriptor_sets
            .get(&set)
            .map(|state| state.bindings.as_slice())
    }

    pub fn layout_binding_counts(
        &self,
        layout: ObjectId,
        variable: Option<u32>,
    ) -> Option<DescriptorCounts> {
        let Object::DescriptorSetLayout(layout) =
            self.pending.get(&layout).map(|entry| &entry.object)?
        else {
            return None;
        };
        let mut entries = Vec::with_capacity(layout.bindings.len());
        for binding in &layout.bindings {
            let is_variable =
                binding.flags & vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT.as_raw() != 0;
            let count = if is_variable {
                variable.unwrap_or(0)
            } else {
                binding.count
            };
            entries.push(lampas_model::vulkan::DescriptorCount {
                binding: binding.binding,
                count,
            });
        }
        Some(DescriptorCounts::new(entries))
    }
    pub fn layout_binding_capacities(
        &self,
        layout: ObjectId,
        counts: Option<&DescriptorCounts>,
    ) -> Option<Vec<BindingCapacity>> {
        let Object::DescriptorSetLayout(layout) =
            self.pending.get(&layout).map(|entry| &entry.object)?
        else {
            return None;
        };
        const INLINE_UNIFORM: u32 = 1_000_138_000;
        let mut capacity: Vec<BindingCapacity> = layout
            .bindings
            .iter()
            .filter(|binding| binding.count > 0)
            .map(|binding| BindingCapacity {
                binding: binding.binding,
                count: counts
                    .and_then(|counts| counts.get(binding.binding))
                    .unwrap_or(binding.count),
                inline: binding.descriptor_type == INLINE_UNIFORM,
            })
            .collect();
        capacity.sort_by_key(|entry| entry.binding);
        Some(capacity)
    }

    pub fn descriptor_write_targets(
        &self,
        set: ObjectId,
        binding: u32,
        array_element: u32,
        count: usize,
    ) -> Option<Vec<(u32, u32)>> {
        let Object::DescriptorSet(descriptor_set) =
            self.pending.get(&set).map(|entry| &entry.object)?
        else {
            return None;
        };
        let capacity =
            self.layout_binding_capacities(descriptor_set.layout, Some(&descriptor_set.counts))?;
        Some(consecutive_targets(
            &capacity,
            binding,
            array_element,
            count,
        ))
    }

    pub fn push_descriptor_targets(
        &self,
        layout: ObjectId,
        set: u32,
        binding: u32,
        array_element: u32,
        count: usize,
    ) -> Option<Vec<(u32, u32)>> {
        let Object::PipelineLayout(pipeline_layout) =
            self.pending.get(&layout).map(|entry| &entry.object)?
        else {
            return None;
        };
        let set_layout = pipeline_layout.set_layouts.get(set as usize).copied()?;
        let capacity = self.layout_binding_capacities(set_layout, None)?;
        Some(consecutive_targets(
            &capacity,
            binding,
            array_element,
            count,
        ))
    }

    pub fn snapshot_descriptor_sets(&mut self, sets: &BTreeSet<ObjectId>) -> u64 {
        if !self.capturing() {
            return self.descriptor_sequence;
        }
        for set in sets {
            if set.is_none() {
                continue;
            }
            let Some(state) = self.descriptor_sets.get(set) else {
                continue;
            };
            let generation = state.generation;
            if self
                .descriptor_snapshot_sequences
                .contains_key(&(*set, generation))
            {
                continue;
            }
            self.descriptor_sequence = self
                .descriptor_sequence
                .checked_add(1)
                .expect("lampas descriptor snapshot ids exhausted");
            let sequence = self.descriptor_sequence;
            self.descriptor_snapshot_sequences
                .insert((*set, generation), sequence);
            let bindings = state.bindings.clone();
            self.record(Record::DescriptorSetSnapshot {
                set: *set,
                sequence,
                bindings,
            });
        }
        self.descriptor_sequence
    }

    pub fn referenced_sets(&self, recordings: &[Recording]) -> BTreeSet<ObjectId> {
        let mut sets = BTreeSet::new();
        for recording in recordings {
            for reachable in self.reachable_recordings(recording.recording) {
                if let Some(referenced) = self.referenced_descriptor_sets.get(&reachable) {
                    sets.extend(referenced.iter().copied());
                }
            }
        }
        sets
    }

    pub fn snapshot_descriptors_for(&mut self, recordings: &[Recording]) -> u64 {
        if !self.capturing() {
            return self.descriptor_sequence;
        }
        let sets: BTreeSet<ObjectId> = self.referenced_sets(recordings);
        self.snapshot_descriptor_sets(&sets)
    }

    pub fn reachable_recordings(&self, root: u32) -> BTreeSet<u32> {
        let mut reachable = BTreeSet::new();
        let mut pending = vec![root];
        while let Some(recording) = pending.pop() {
            if !reachable.insert(recording) {
                continue;
            }
            if let Some(children) = self.recording_children.get(&recording) {
                pending.extend(children.iter().copied());
            }
        }
        reachable
    }

    pub fn flush_objects(&mut self) {
        let ids: Vec<ObjectId> = self.pending.keys().copied().collect();
        for id in ids {
            self.write_object(id);
        }
        self.pending.clear();
    }

    fn push(&mut self, record: Record) {
        let payload = record
            .encode()
            .expect("lampas capture record encoding must succeed");
        self.objects
            .push(record.chunk_id(), record.category(), &payload)
            .expect("lampas capture stream append must succeed");
    }

    pub fn record_descriptor_write(
        &mut self,
        pointer: usize,
        size: u64,
        kind: DescriptorKind,
        content: DescriptorContent,
    ) {
        let Some((memory, offset)) = self.memory_at_pointer(pointer, size) else {
            return;
        };
        self.descriptor_writes.insert(
            (memory, offset),
            DescriptorWrite {
                size,
                kind,
                content,
            },
        );
        self.descriptor_write_generation = self.descriptor_write_generation.saturating_add(1);
    }

    pub fn forget_memory_writes(&mut self, memory: ObjectId) {
        let stale: Vec<(ObjectId, u64)> = self
            .descriptor_writes
            .range((memory, 0)..=(memory, u64::MAX))
            .map(|(key, _)| *key)
            .collect();
        for key in stale {
            self.descriptor_writes.remove(&key);
        }
    }

    pub fn resolve_descriptor_buffer_set(
        &self,
        buffer: ObjectId,
        offset: u64,
        layout: ObjectId,
    ) -> Result<DescriptorBufferSetResolve, String> {
        let Some(Object::Buffer(buffer_object)) =
            self.pending.get(&buffer).map(|entry| &entry.object)
        else {
            return Err(format!("buffer #{buffer} is not part of the capture"));
        };
        let Some(memory) = buffer_object.memory.memory else {
            return Err(format!("buffer #{buffer} has no memory binding"));
        };
        let Some(Object::DescriptorSetLayout(layout_object)) =
            self.pending.get(&layout).map(|entry| &entry.object)
        else {
            return Err(format!("set layout #{layout} is not part of the capture"));
        };
        let Some(descriptor_buffer) = layout_object.descriptor_buffer.as_ref() else {
            return Err(format!(
                "set layout #{layout} carries no descriptor buffer layout, so its content cannot be read back"
            ));
        };
        if descriptor_buffer.binding_offsets.len() != layout_object.bindings.len() {
            return Err(format!(
                "set layout #{layout} records {} binding offsets for {} bindings",
                descriptor_buffer.binding_offsets.len(),
                layout_object.bindings.len()
            ));
        }
        let base = buffer_object.memory.offset.saturating_add(offset);
        let mut slots: Vec<(u64, usize)> = descriptor_buffer
            .binding_offsets
            .iter()
            .enumerate()
            .map(|(index, binding_offset)| (*binding_offset, index))
            .collect();
        slots.sort_unstable();
        let mut bindings = Vec::new();
        let mut counts = Vec::with_capacity(layout_object.bindings.len());
        let mut missing = 0usize;
        let mut unsupported = None;
        for (position, (start, index)) in slots.iter().enumerate() {
            let binding = &layout_object.bindings[*index];
            let end = slots
                .get(position + 1)
                .map(|(next, _)| *next)
                .unwrap_or(descriptor_buffer.size);
            let Some(declared) = DescriptorKind::from_vulkan(binding.descriptor_type) else {
                unsupported = Some(binding.descriptor_type);
                continue;
            };
            if declared == DescriptorKind::Mutable {
                unsupported = Some(binding.descriptor_type);
                continue;
            }
            let lower = base.saturating_add(*start);
            let upper = base.saturating_add(end).max(lower);
            let stride = self
                .descriptor_writes
                .range((memory, lower)..(memory, upper))
                .map(|(_, write)| write.size)
                .max()
                .unwrap_or(0);
            let variable =
                binding.flags & vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT.as_raw() != 0;
            let count = if variable {
                if stride == 0 {
                    return Err(format!(
                        "set layout #{layout} declares variable binding {} in a descriptor buffer, but no descriptor of it was written, so its allocated count is unknown",
                        binding.binding
                    ));
                }
                let span = end.saturating_sub(*start);
                let count = u32::try_from(span / stride).unwrap_or(u32::MAX);
                if count == 0 {
                    return Err(format!(
                        "set layout #{layout} variable binding {} spans {span} bytes, less than one {stride} byte descriptor",
                        binding.binding
                    ));
                }
                count
            } else {
                binding.count
            };
            counts.push(lampas_model::vulkan::DescriptorCount {
                binding: binding.binding,
                count,
            });
            let mut written = 0u32;
            for (key, write) in self
                .descriptor_writes
                .range((memory, lower)..(memory, upper))
            {
                let descriptor_size = write.size.max(1);
                let relative = key.1.saturating_sub(lower);
                let array_index = u32::try_from(relative / descriptor_size).unwrap_or(u32::MAX);
                if array_index >= count || write.kind != declared {
                    continue;
                }
                bindings.push(DescriptorBindingContent {
                    binding: binding.binding,
                    array_index,
                    descriptor_type: declared,
                    content: write.content.clone(),
                });
                written += 1;
            }
            missing += count.saturating_sub(written) as usize;
        }
        if let Some(code) = unsupported {
            return Err(format!(
                "set layout #{layout} declares descriptor type {code}, which a descriptor buffer capture cannot express"
            ));
        }
        bindings.sort_by_key(|binding| (binding.binding, binding.array_index));
        bindings.dedup_by_key(|binding| (binding.binding, binding.array_index));
        Ok(DescriptorBufferSetResolve {
            bindings,
            counts: DescriptorCounts::new(counts),
            missing,
        })
    }

    pub fn referenced_descriptor_buffers(
        &self,
        recordings: &[Recording],
    ) -> BTreeSet<(ObjectId, u64, ObjectId)> {
        let mut entries = BTreeSet::new();
        for recording in recordings {
            for reachable in self.reachable_recordings(recording.recording) {
                if let Some(referenced) = self.referenced_descriptor_buffers.get(&reachable) {
                    entries.extend(referenced.iter().copied());
                }
            }
        }
        entries
    }

    pub fn snapshot_descriptor_buffers_for(&mut self, recordings: &[Recording]) -> u64 {
        if !self.capturing() {
            return self.descriptor_sequence;
        }
        for (buffer, offset, layout) in self.referenced_descriptor_buffers(recordings) {
            if let Some((generation, _)) = self
                .descriptor_buffer_sequences
                .get(&(buffer, offset, layout))
                && *generation == self.descriptor_write_generation
            {
                continue;
            }
            let resolved = match self.resolve_descriptor_buffer_set(buffer, offset, layout) {
                Ok(resolved) => resolved,
                Err(reason) => {
                    self.blocker(reason);
                    continue;
                }
            };
            if resolved.bindings.is_empty() {
                self.blocker(format!(
                    "descriptor buffer #{buffer} at offset {offset} holds no captured descriptor writes, so its content cannot be replayed"
                ));
                continue;
            }
            if resolved.missing != 0 {
                self.warning(format!(
                    "descriptor buffer #{buffer} at offset {offset} leaves {} of the descriptors of set layout #{layout} unwritten",
                    resolved.missing
                ));
            }
            self.descriptor_sequence = self
                .descriptor_sequence
                .checked_add(1)
                .expect("lampas descriptor snapshot ids exhausted");
            let sequence = self.descriptor_sequence;
            self.descriptor_buffer_sequences.insert(
                (buffer, offset, layout),
                (self.descriptor_write_generation, sequence),
            );
            self.record(Record::DescriptorBufferSet {
                buffer,
                offset,
                layout,
                sequence,
                set: lampas_model::vulkan::DescriptorSetContent::new(
                    resolved.counts,
                    resolved.bindings,
                ),
            });
        }
        self.descriptor_sequence
    }
}

fn depth_stencil_format(format: u32) -> bool {
    PixelFormat::from_vulkan_raw(format)
        .is_some_and(|format| format.is_depth() || matches!(format, PixelFormat::S8Uint))
}

pub fn present_range() -> SubresourceRange {
    SubresourceRange {
        aspect: 1,
        base_mip_level: 0,
        level_count: lampas_model::vulkan::layout::REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: lampas_model::vulkan::layout::REMAINING_ARRAY_LAYERS,
    }
}

static LAYER: OnceLock<Mutex<Layer>> = OnceLock::new();

pub fn layer() -> MutexGuard<'static, Layer> {
    LAYER
        .get_or_init(|| Mutex::new(Layer::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub fn missing_function(name: &str) {
    warning_now(format!(
        "the next Vulkan implementation provides no {name}; the call was not recorded or forwarded"
    ));
}

pub fn warning_now(message: String) {
    let mut layer = layer();
    layer.warning(message);
}

pub fn instance_next(instance: vk::Instance) -> Option<InstanceNext> {
    let layer = layer();
    let next = layer.instance_next(instance);
    drop(layer);
    next
}

pub fn device_next(device: vk::Device) -> Option<Arc<DeviceNext>> {
    let layer = layer();
    let next = layer.device_next(device);
    drop(layer);
    next
}

pub fn command_buffer_next(command_buffer: vk::CommandBuffer) -> Option<Arc<DeviceNext>> {
    command_buffer_dispatch()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&(command_buffer.as_raw() as usize))
        .cloned()
}

type CommandBufferDispatch = RwLock<HashMap<usize, Arc<DeviceNext>>>;

fn command_buffer_dispatch() -> &'static CommandBufferDispatch {
    static TABLE: OnceLock<CommandBufferDispatch> = OnceLock::new();
    TABLE.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn attach_command_buffer(command_buffer: vk::CommandBuffer, next: Arc<DeviceNext>) {
    command_buffer_dispatch()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(command_buffer.as_raw() as usize, next);
}

pub fn detach_command_buffer(command_buffer: vk::CommandBuffer) {
    command_buffer_dispatch()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(&(command_buffer.as_raw() as usize));
}

pub fn queue_next(queue: vk::Queue) -> Option<Arc<DeviceNext>> {
    let layer = layer();
    let next = layer.queue_data(queue).map(|data| Arc::clone(&data.next));
    drop(layer);
    next
}

pub fn instance_for_physical_device(physical_device: vk::PhysicalDevice) -> Option<vk::Instance> {
    let layer = layer();
    let instance = layer.instance_for_physical_device(physical_device);
    drop(layer);
    instance
}

pub fn complete_capture() {
    let gate = Arc::clone(&layer().gate);
    gate.close();
    gate.wait_idle();
    layer().complete();
}

pub fn detach_capture(
    layer: &mut Layer,
) -> Result<Option<crate::io::CapturePayload>, lampas_capture::Error> {
    let Some(path) = layer.request.as_ref().map(|request| request.path.clone()) else {
        layer.release_capture_state();
        return Ok(None);
    };
    let payload = crate::io::CapturePayload {
        path,
        spool: layer.spool.clone(),
        objects: std::mem::replace(&mut layer.objects, ChunkSpool::new(&layer.spool)),
        contents: std::mem::replace(&mut layer.contents, ChunkSpool::new(&layer.spool)),
        recordings: std::mem::take(&mut layer.recordings)
            .into_values()
            .collect(),
        frames: std::mem::replace(&mut layer.frames, ChunkSpool::new(&layer.spool)),
    };
    layer.release_capture_state();
    Ok(Some(payload))
}
