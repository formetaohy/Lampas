use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use ash::vk::{self, Handle};
use lampas_core::binary::Writer;
use lampas_core::{ObjectAllocator, ObjectId, ObjectKind};
use lampas_format::{ChunkSpool, SpoolTarget};
use lampas_image::{ClearValue, PixelFormat};
use lampas_model::Record;
use lampas_model::vulkan::{
    AccelerationStructureBuild, Acquire, DescriptorBindingContent, DescriptorContent,
    DescriptorCounts, DescriptorKind, DeviceInfo, LinearImageMemory, MemoryBinding, MemoryHeap,
    MemoryType, Object, PhysicalDeviceInfo, QueryCalibration, QueryClock, QueryOrigin, QueryResult,
    QueueFamilyInfo, QueueInfo, RecordingBegin, SubresourceLayouts, SubresourceMemory,
    SubresourceRange,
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
    pub api_version: u32,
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
    pub sync: Arc<crate::timelines::DeviceSync>,
    pub index: u32,
}

pub struct QueueData {
    pub next: Arc<DeviceNext>,
    pub info: QueueInfo,
    pub device: usize,
    pub sync: Option<Arc<crate::timelines::QueueSync>>,
}
pub struct CommandBufferData {
    pub id: ObjectId,
    pub recording: u32,
    pub level: u32,
    pub pool: usize,
    pub descriptor_buffers: Vec<lampas_model::vulkan::DescriptorBufferBinding>,
    pub entry: Option<Arc<Mutex<RecordingBuffer>>>,
    pub next: Arc<DeviceNext>,
    pub epoch: Arc<CommandBufferEpoch>,
}

#[derive(Default)]
pub struct DescriptorSetState {
    pub bindings: Arc<Vec<DescriptorBindingContent>>,
    pub generation: u32,
    pub pool: usize,
}

#[derive(Clone, Debug)]
pub struct DescriptorWrite {
    pub size: u64,
    pub kind: DescriptorKind,
    pub content: DescriptorContent,
    pub bytes: Vec<u8>,
}

#[derive(Clone)]
pub struct DescriptorBufferSetResolve {
    pub bindings: Vec<DescriptorBindingContent>,
    pub counts: DescriptorCounts,
    pub missing: usize,
}

type DescriptorResolveKey = (ObjectId, u64, ObjectId);
type DescriptorResolveValue = (u64, Result<DescriptorBufferSetResolve, String>);

fn descriptor_resolve_cache()
-> &'static RwLock<HashMap<DescriptorResolveKey, DescriptorResolveValue>> {
    static CACHE: OnceLock<RwLock<HashMap<DescriptorResolveKey, DescriptorResolveValue>>> =
        OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn clear_descriptor_resolve_cache() {
    descriptor_resolve_cache()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clear();
}

pub fn resolve_descriptor_buffer_cached(
    buffer: ObjectId,
    offset: u64,
    layout: ObjectId,
) -> Result<DescriptorBufferSetResolve, String> {
    let generation = descriptor_write_generation();
    let key = (buffer, offset, layout);
    let hit = {
        let cache = descriptor_resolve_cache()
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache
            .get(&key)
            .filter(|(cached_generation, _)| *cached_generation == generation)
            .map(|(_, resolved)| resolved.clone())
    };
    if let Some(resolved) = hit {
        return resolved;
    }
    let resolved = resolve_descriptor_buffer_set_shared(buffer, offset, layout);
    descriptor_resolve_cache()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(key, (generation, resolved.clone()));
    resolved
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
    pub bind_point: u32,
    pub entries: Vec<UpdateTemplateEntry>,
}

#[derive(Clone)]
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
    pub noncoherent_atom: u64,
    pub device_uuid: [u8; 16],
    pub driver_uuid: [u8; 16],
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
            noncoherent_atom: 1,
            device_uuid: [0; 16],
            driver_uuid: [0; 16],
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
            queue_families: self.queue_families.clone(),
            noncoherent_atom: self.noncoherent_atom,
            timestamp_period: self.query_period,
            device_uuid: self.device_uuid,
            driver_uuid: self.driver_uuid,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct AttachmentLayouts {
    pub color: u32,
    pub stencil: Option<u32>,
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

    pub fn queue(self) -> Option<usize> {
        match self {
            Self::Exclusive { queue, .. } => queue,
            Self::Unused | Self::Shared => None,
        }
    }

    pub fn owner_family(self) -> Option<u32> {
        match self {
            Self::Exclusive {
                family,
                released_from,
                ..
            } => Some(released_from.unwrap_or(family)),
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
        sparse: bool,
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
        usage: u32,
        linear: bool,
        sparse: bool,
        layouts: SubresourceLayouts,
        swapchain: bool,
        readable: bool,
        sampled: bool,
        mutable: bool,
        owner: Ownership,
    },
    View {
        image: ObjectId,
    },
    BufferView {
        buffer: ObjectId,
    },
    Pool {
        device: usize,
    },
    Other,
}

impl ResourceEntry {
    pub fn device(&self) -> Option<usize> {
        match self {
            Self::Buffer { device, .. } | Self::Image { device, .. } | Self::Pool { device } => {
                Some(*device)
            }
            Self::View { .. } | Self::BufferView { .. } | Self::Other => None,
        }
    }

    pub fn sparse(&self) -> bool {
        matches!(
            self,
            Self::Buffer { sparse: true, .. } | Self::Image { sparse: true, .. }
        )
    }

    pub fn pool(&self) -> Option<usize> {
        match self {
            Self::Pool { device } => Some(*device),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryObject {
    pub handle: usize,
    pub device: usize,
    pub size: u64,
    pub memory_type_index: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryOwner {
    pub resource: ObjectId,
}

#[derive(Clone, Copy, Debug)]
pub struct SparseBindEntry {
    pub memory: Option<ObjectId>,
    pub memory_offset: u64,
    pub resource_offset: u64,
    pub size: u64,
    pub texel: Option<SparseTexelBind>,
}

#[derive(Clone, Copy, Debug)]
pub struct SparseTexelBind {
    pub aspect: u32,
    pub mip_level: u32,
    pub array_layer: u32,
    pub offset: [i32; 3],
    pub extent: [u32; 3],
    pub metadata: bool,
}

impl SparseBindEntry {
    pub fn memory(
        memory: Option<ObjectId>,
        memory_offset: u64,
        resource_offset: u64,
        size: u64,
    ) -> Self {
        Self {
            memory,
            memory_offset,
            resource_offset,
            size,
            texel: None,
        }
    }

    pub fn texel(
        memory: Option<ObjectId>,
        memory_offset: u64,
        bind: lampas_model::vulkan::SparseImageBind,
    ) -> Self {
        Self {
            memory,
            memory_offset,
            resource_offset: 0,
            size: 0,
            texel: Some(SparseTexelBind {
                aspect: bind.aspect,
                mip_level: bind.mip_level,
                array_layer: bind.array_layer,
                offset: bind.offset,
                extent: bind.extent,
                metadata: bind.metadata,
            }),
        }
    }
}

pub struct PendingObject {
    pub device: Option<u32>,
    pub name: String,
    pub object: Object,
    pub written: bool,
}

#[derive(Clone)]
pub enum RecordingUpdate {
    Layout {
        image: ObjectId,
        range: lampas_model::vulkan::SubresourceRange,
        layout: u32,
    },
    Transfer {
        resource: ObjectId,
        source: Option<u32>,
        destination: Option<u32>,
    },
    Execute {
        recording: u32,
    },
}

#[derive(Clone)]
pub enum ColorState {
    Absent,
    Views(Vec<ObjectId>),
    RenderPass { render_pass: ObjectId, subpass: u32 },
    InheritedFormats(Vec<u32>),
}

pub struct JournalVec<T> {
    sealed: Vec<Arc<Vec<T>>>,
    open: Vec<T>,
}

impl<T> Default for JournalVec<T> {
    fn default() -> Self {
        Self {
            sealed: Vec::new(),
            open: Vec::new(),
        }
    }
}

impl<T> JournalVec<T> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&mut self, value: T) {
        self.open.push(value);
    }

    pub fn insert(&mut self, value: T) {
        self.open.push(value);
    }
}

impl<T> Extend<T> for JournalVec<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        self.open.extend(iter);
    }
}

impl<T: Clone> JournalVec<T> {
    fn seal(&mut self) -> JournalSnapshot<T> {
        if !self.open.is_empty() {
            self.sealed.push(Arc::new(std::mem::take(&mut self.open)));
        }
        if self.sealed.len() > 64 {
            let total: usize = self.sealed.iter().map(|chunk| chunk.len()).sum();
            let mut merged = Vec::with_capacity(total);
            for chunk in self.sealed.drain(..) {
                merged.extend_from_slice(&chunk);
            }
            self.sealed.push(Arc::new(merged));
        }
        JournalSnapshot {
            chunks: Arc::new(self.sealed.clone()),
            total: self.sealed.iter().map(|chunk| chunk.len()).sum(),
        }
    }
}

#[derive(Clone)]
pub struct JournalSnapshot<T> {
    chunks: Arc<Vec<Arc<Vec<T>>>>,
    total: usize,
}

impl<T> JournalSnapshot<T> {
    pub fn iter(&self) -> impl Iterator<Item = &T> {
        self.chunks.iter().flat_map(|chunk| chunk.iter())
    }

    pub fn is_empty(&self) -> bool {
        self.total == 0
    }

    pub fn len(&self) -> usize {
        self.total
    }
}

enum QueryEvent {
    Note(ObjectId, Vec<u32>),
    Reset(ObjectId, u32, u32),
}

#[derive(Default)]
pub struct QueryJournal {
    pending: Vec<QueryEvent>,
}

impl QueryJournal {
    pub fn note(&mut self, pool: ObjectId, indices: impl IntoIterator<Item = u32>) {
        self.pending
            .push(QueryEvent::Note(pool, indices.into_iter().collect()));
    }

    pub fn reset(&mut self, pool: ObjectId, first: u32, count: u32) {
        self.pending.push(QueryEvent::Reset(pool, first, count));
    }
}

pub struct RecordingScan {
    pub generation: u32,
    pub resources: JournalSnapshot<ObjectId>,
    pub updates: JournalSnapshot<RecordingUpdate>,
    pub children: JournalSnapshot<u32>,
    pub descriptor_sets: JournalSnapshot<ObjectId>,
    pub descriptor_buffers: JournalSnapshot<(ObjectId, u64, ObjectId)>,
    pub storage_targets: JournalSnapshot<ObjectId>,
    pub queries: Arc<BTreeMap<ObjectId, BTreeSet<u32>>>,
    pub indirect2: JournalSnapshot<(u32, lampas_model::vulkan::BufferSlice)>,
    pub range_arrays: JournalSnapshot<(lampas_core::ObjectId, u64, u64)>,
    pub transfer_writes: JournalSnapshot<WriteNote>,
    pub shader_writes: bool,
}

#[derive(Clone, Copy, Debug)]
pub enum WriteNote {
    Bytes {
        resource: ObjectId,
        start: u64,
        end: u64,
    },
    ImageCells {
        resource: ObjectId,
        range: lampas_model::vulkan::SubresourceRange,
    },
}

impl WriteNote {
    pub fn bytes(resource: ObjectId, start: u64, end: u64) -> Self {
        Self::Bytes {
            resource,
            start,
            end,
        }
    }

    pub fn image(resource: ObjectId, range: lampas_model::vulkan::SubresourceRange) -> Self {
        Self::ImageCells { resource, range }
    }

    pub fn whole_image(resource: ObjectId) -> Self {
        Self::ImageCells {
            resource,
            range: lampas_model::vulkan::SubresourceRange {
                aspect: u32::MAX,
                base_mip_level: 0,
                level_count: lampas_model::vulkan::layout::REMAINING_MIP_LEVELS,
                base_array_layer: 0,
                layer_count: lampas_model::vulkan::layout::REMAINING_ARRAY_LAYERS,
            },
        }
    }

    pub fn resource(&self) -> ObjectId {
        match *self {
            Self::Bytes { resource, .. } | Self::ImageCells { resource, .. } => resource,
        }
    }
}

pub struct RecordingState {
    pub updates: JournalVec<RecordingUpdate>,
    pub resources: JournalVec<ObjectId>,
    pub passes: Vec<(ObjectId, ObjectId, Vec<ObjectId>)>,
    pub colors: ColorState,
    pub children: JournalVec<u32>,
    pub descriptor_sets: JournalVec<ObjectId>,
    pub descriptor_buffers: JournalVec<(ObjectId, u64, ObjectId)>,
    pub storage_targets: JournalVec<ObjectId>,
    pub queries: QueryJournal,
    pub indirect2: JournalVec<(u32, lampas_model::vulkan::BufferSlice)>,
    pub range_arrays: JournalVec<(lampas_core::ObjectId, u64, u64)>,
    pub transfer_writes: JournalVec<WriteNote>,
    pub shader_writes: bool,
    pub commands: u32,
}

impl RecordingState {
    pub fn new(colors: ColorState) -> Self {
        Self {
            updates: JournalVec::new(),
            resources: JournalVec::new(),
            passes: Vec::new(),
            colors,
            children: JournalVec::new(),
            descriptor_sets: JournalVec::new(),
            descriptor_buffers: JournalVec::new(),
            storage_targets: JournalVec::new(),
            queries: QueryJournal::default(),
            indirect2: JournalVec::new(),
            range_arrays: JournalVec::new(),
            transfer_writes: JournalVec::new(),
            shader_writes: false,
            commands: 0,
        }
    }

    pub fn use_resource(&mut self, resource: ObjectId) {
        self.resources.push(resource);
    }
}

pub struct RecordingBuffer {
    pub recording: u32,
    pub id: ObjectId,
    pub level: u32,
    pub begin: RecordingBegin,
    pub stream: ChunkSpool,
    pub block: lampas_model::CommandBlockEncoder,
    pub sink: crate::blockpipe::BlockSink,
    pub commands: u32,
    pub state: RecordingState,
    pub submitted: bool,
    pub superseded: bool,
    pub referenced: bool,
    pub scan_cache: Option<Arc<RecordingScan>>,
    pub query_mirror: BTreeMap<ObjectId, BTreeSet<u32>>,
}

impl RecordingBuffer {
    pub fn scan(&mut self) -> Arc<RecordingScan> {
        if let Some(cache) = &self.scan_cache
            && cache.generation == self.commands
        {
            return Arc::clone(cache);
        }
        let queries = if self.state.queries.pending.is_empty() {
            match &self.scan_cache {
                Some(cache) => Arc::clone(&cache.queries),
                None => Arc::new(BTreeMap::new()),
            }
        } else {
            for event in std::mem::take(&mut self.state.queries.pending) {
                match event {
                    QueryEvent::Note(pool, indices) => {
                        self.query_mirror.entry(pool).or_default().extend(indices);
                    }
                    QueryEvent::Reset(pool, first, count) => {
                        if let Some(indices) = self.query_mirror.get_mut(&pool) {
                            let end = first.saturating_add(count);
                            indices.retain(|index| *index < first || *index >= end);
                        }
                    }
                }
            }
            Arc::new(self.query_mirror.clone())
        };
        let scan = Arc::new(RecordingScan {
            generation: self.commands,
            resources: self.state.resources.seal(),
            updates: self.state.updates.seal(),
            children: self.state.children.seal(),
            descriptor_sets: self.state.descriptor_sets.seal(),
            descriptor_buffers: self.state.descriptor_buffers.seal(),
            storage_targets: self.state.storage_targets.seal(),
            queries,
            indirect2: self.state.indirect2.seal(),
            range_arrays: self.state.range_arrays.seal(),
            transfer_writes: self.state.transfer_writes.seal(),
            shader_writes: self.state.shader_writes,
        });
        self.scan_cache = Some(Arc::clone(&scan));
        scan
    }

    pub fn emit<R>(&mut self, write: impl FnOnce(&mut RecordingState, &mut Writer) -> R) -> R {
        if self.block.commands() > 0
            && self.block.bytes() >= lampas_model::COMMAND_BLOCK_TARGET_BYTES
        {
            self.seal()
                .expect("lampas capture stream append must succeed");
        }
        self.state.commands = self.commands;
        let state = &mut self.state;
        let result = self.block.emit(|writer| write(state, writer));
        self.commands = self.commands.saturating_add(1);
        result
    }

    pub fn seal(&mut self) -> Result<(), lampas_format::Error> {
        self.sink.drain(&mut self.stream);
        if self.block.commands() == 0 {
            return Ok(());
        }
        let block = std::mem::replace(
            &mut self.block,
            lampas_model::CommandBlockEncoder::with_capacity(
                self.recording,
                lampas_model::COMMAND_BLOCK_TARGET_BYTES,
            ),
        );
        let payload = block.finish();
        self.sink.submit(
            lampas_format::ids::COMMAND,
            lampas_format::Category::Command,
            payload,
        );
        Ok(())
    }

    pub fn flush_blocks(&mut self) {
        self.sink.flush(&mut self.stream);
    }
}

#[derive(Default, Clone, Copy)]
pub struct FxHasher {
    hash: u64,
}

impl FxHasher {
    const SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

    fn add(&mut self, word: u64) {
        self.hash = (self.hash.rotate_left(5) ^ word).wrapping_mul(Self::SEED);
    }
}

impl std::hash::Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.add(u64::from_le_bytes(word));
        }
    }

    fn finish(&self) -> u64 {
        self.hash
    }
}

#[derive(Default, Clone, Copy)]
pub struct FxBuildHasher;

impl std::hash::BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    fn build_hasher(&self) -> FxHasher {
        FxHasher::default()
    }
}

pub const HANDLE_SHARDS: usize = 64;

type HandleMap = HashMap<(ObjectKind, usize), ObjectId, FxBuildHasher>;

pub struct HandleTable {
    shards: [RwLock<HandleMap>; HANDLE_SHARDS],
    handles: RwLock<HashMap<ObjectId, usize, FxBuildHasher>>,
    allocator: Mutex<ObjectAllocator>,
}

impl HandleTable {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(HashMap::default())),
            handles: RwLock::new(HashMap::default()),
            allocator: Mutex::new(ObjectAllocator::default()),
        }
    }

    fn shard(kind: ObjectKind, handle: usize) -> usize {
        let mixed = (handle as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (kind as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        (mixed >> (64 - HANDLE_SHARDS.trailing_zeros())) as usize
    }

    pub fn id(&self, kind: ObjectKind, handle: usize) -> Option<ObjectId> {
        self.shards[Self::shard(kind, handle)]
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&(kind, handle))
            .copied()
    }

    pub fn contains(&self, kind: ObjectKind, handle: usize) -> bool {
        self.shards[Self::shard(kind, handle)]
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(&(kind, handle))
    }

    pub fn handle(&self, id: ObjectId) -> Option<usize> {
        self.handles
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&id)
            .copied()
    }

    pub fn register(&self, kind: ObjectKind, handle: usize) -> ObjectId {
        let id = self
            .allocator
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .allocate();
        self.shards[Self::shard(kind, handle)]
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert((kind, handle), id);
        self.handles
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(id, handle);
        id
    }

    pub fn unregister(&self, kind: ObjectKind, handle: usize) -> Option<ObjectId> {
        let id = self.shards[Self::shard(kind, handle)]
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&(kind, handle))?;
        self.handles
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&id);
        Some(id)
    }

    pub fn clear(&self) {
        for shard in &self.shards {
            shard
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clear();
        }
        self.handles
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }
}

pub const REFERENCED_SHARDS: usize = 32;

struct ReferencedShard {
    segments: Vec<Box<[std::sync::atomic::AtomicU64; 1024]>>,
}

impl ReferencedShard {
    const BITS: usize = 1024 * 64;

    fn new() -> Self {
        Self {
            segments: Vec::new(),
        }
    }

    fn insert(&self, index: usize) -> bool {
        let segment = index / Self::BITS;
        let Some(bits) = self.segments.get(segment) else {
            return false;
        };
        bits[index % Self::BITS / 64]
            .fetch_or(1u64 << (index % 64), std::sync::atomic::Ordering::Relaxed);
        true
    }

    fn grow(&mut self, index: usize) {
        let segment = index / Self::BITS;
        while self.segments.len() <= segment {
            self.segments.push(Box::new(
                [const { std::sync::atomic::AtomicU64::new(0) }; 1024],
            ));
        }
        self.insert(index);
    }

    fn remove(&mut self, index: usize) {
        let segment = index / Self::BITS;
        if let Some(bits) = self.segments.get(segment) {
            bits[index % Self::BITS / 64].fetch_and(
                !(1u64 << (index % 64)),
                std::sync::atomic::Ordering::Relaxed,
            );
        }
    }

    fn drain(&mut self, shard: usize, referenced: &mut HashSet<ObjectId>) {
        for (segment, bits) in self.segments.iter().enumerate() {
            for (word, value) in bits.iter().enumerate() {
                let value = value.swap(0, std::sync::atomic::Ordering::Relaxed);
                if value == 0 {
                    continue;
                }
                for bit in 0..64 {
                    if value & (1u64 << bit) != 0 {
                        let index = segment * Self::BITS + word * 64 + bit;
                        let raw = index * REFERENCED_SHARDS + shard;
                        referenced.insert(ObjectId::from_raw(raw as u32 + 1));
                    }
                }
            }
        }
        self.segments.clear();
    }
}

pub struct ReferencedSet {
    shards: [RwLock<ReferencedShard>; REFERENCED_SHARDS],
}

impl Default for ReferencedSet {
    fn default() -> Self {
        Self::new()
    }
}

impl ReferencedSet {
    pub fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| RwLock::new(ReferencedShard::new())),
        }
    }

    fn shard_of(id: ObjectId) -> usize {
        id.index().saturating_sub(1) % REFERENCED_SHARDS
    }

    fn index_of(id: ObjectId) -> usize {
        id.index().saturating_sub(1) / REFERENCED_SHARDS
    }

    pub fn insert(&self, id: ObjectId) {
        if id.is_none() {
            return;
        }
        let index = Self::index_of(id);
        let shard = &self.shards[Self::shard_of(id)];
        if shard
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(index)
        {
            return;
        }
        shard
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .grow(index);
    }

    pub fn remove(&self, id: ObjectId) {
        if id.is_none() {
            return;
        }
        self.shards[Self::shard_of(id)]
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(Self::index_of(id));
    }

    pub fn take(&self) -> HashSet<ObjectId> {
        let mut guards: Vec<_> = self
            .shards
            .iter()
            .map(|shard| {
                shard
                    .write()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
            })
            .collect();
        let mut referenced = HashSet::new();
        for (shard, guard) in guards.iter_mut().enumerate() {
            guard.drain(shard, &mut referenced);
        }
        referenced
    }

    pub fn clear(&self) {
        for shard in &self.shards {
            shard
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .segments
                .clear();
        }
    }
}

type WriteEntry = ((ObjectId, u64), DescriptorWrite);

pub struct DescriptorWriteTable {
    pub writes: BTreeMap<(ObjectId, u64), DescriptorWrite>,
    pub opaque: BTreeMap<ObjectId, Vec<(u64, u64)>>,
    pub molested: BTreeMap<ObjectId, Vec<(u64, u64)>>,
    pub descriptor_memories: BTreeSet<ObjectId>,
    pub generation: u64,
}

impl DescriptorWriteTable {
    pub(crate) fn opaque_insert(&mut self, memory: ObjectId, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let spans = self.opaque.entry(memory).or_default();
        spans.push((start, end));
        crate::sparse::merge_ranges(spans);
    }

    pub(crate) fn opaque_clip(&mut self, memory: ObjectId, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let Some(spans) = self.opaque.get_mut(&memory) else {
            return;
        };
        let mut clipped: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
        for &(span_start, span_end) in spans.iter() {
            if span_end <= start || span_start >= end {
                clipped.push((span_start, span_end));
                continue;
            }
            if span_start < start {
                clipped.push((span_start, start));
            }
            if span_end > end {
                clipped.push((end, span_end));
            }
        }
        *spans = clipped;
    }

    pub fn opaque_intersects(&self, memory: ObjectId, start: u64, end: u64) -> bool {
        if end <= start {
            return false;
        }
        let Some(spans) = self.opaque.get(&memory) else {
            return false;
        };
        spans
            .iter()
            .any(|&(span_start, span_end)| span_end > start && span_start < end)
    }

    pub(crate) fn molest(&mut self, memory: ObjectId, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let spans = self.molested.entry(memory).or_default();
        spans.push((start, end));
        crate::sparse::merge_ranges(spans);
    }

    pub(crate) fn heal(&mut self, memory: ObjectId, start: u64, end: u64) {
        if end <= start {
            return;
        }
        let Some(spans) = self.molested.get_mut(&memory) else {
            return;
        };
        let mut clipped: Vec<(u64, u64)> = Vec::with_capacity(spans.len());
        for &(span_start, span_end) in spans.iter() {
            if span_end <= start || span_start >= end {
                clipped.push((span_start, span_end));
                continue;
            }
            if span_start < start {
                clipped.push((span_start, start));
            }
            if span_end > end {
                clipped.push((end, span_end));
            }
        }
        *spans = clipped;
    }
}

#[derive(Default)]
pub struct FrameResources {
    recorded: BTreeSet<ObjectId>,
    host: BTreeSet<ObjectId>,
}

impl FrameResources {
    pub fn insert(&mut self, id: ObjectId) -> bool {
        self.recorded.insert(id)
    }

    pub fn insert_all(&mut self, ids: impl IntoIterator<Item = ObjectId>) {
        self.recorded.extend(ids);
    }

    pub fn insert_host(&mut self, id: ObjectId) {
        self.host.insert(id);
    }

    pub fn drain_host(&mut self) -> BTreeSet<ObjectId> {
        std::mem::take(&mut self.host)
    }

    pub fn contains(&self, id: ObjectId) -> bool {
        self.recorded.contains(&id) || self.host.contains(&id)
    }

    pub fn iter(&self) -> impl Iterator<Item = ObjectId> + '_ {
        self.recorded.iter().chain(self.host.iter()).copied()
    }

    pub fn clear(&mut self) {
        self.recorded.clear();
        self.host.clear();
    }
}

#[derive(Default)]
pub struct HostWriteRanges {
    ranges: BTreeMap<ObjectId, crate::dirty::IntervalMap>,
}

impl HostWriteRanges {
    pub fn insert(&mut self, memory: ObjectId, start: u64, end: u64) {
        self.ranges.entry(memory).or_default().insert(start, end);
    }

    pub fn of(&self, memory: ObjectId) -> Vec<(u64, u64)> {
        self.ranges
            .get(&memory)
            .map(|map| map.ranges())
            .unwrap_or_default()
    }

    pub fn intersects(&self, memory: ObjectId, start: u64, end: u64) -> bool {
        self.ranges
            .get(&memory)
            .is_some_and(|map| map.intersects(start, end))
    }

    pub fn remove(&mut self, memory: ObjectId) {
        self.ranges.remove(&memory);
    }
}

#[derive(Default)]
pub struct AddressTable {
    pub buffer_addresses: BTreeMap<u64, usize>,
    pub buffer_address_of_handle: HashMap<usize, u64>,
    pub acceleration_structures: BTreeMap<u64, ObjectId>,
}

#[derive(Default)]
pub struct MemoryMapTable {
    pub memory_maps: HashMap<usize, crate::memory::Mapping>,
    pub memory_map_counts: HashMap<usize, u32>,
    pub mapping_starts: BTreeMap<usize, usize>,
}

pub struct Tables {
    pub spool: SpoolTarget,
    pub capture_phase: std::sync::atomic::AtomicU8,
    pub recording_sequence: std::sync::atomic::AtomicU32,
    pub overhead_record_commands: std::sync::atomic::AtomicU64,
    pub overhead_record_nanos: std::sync::atomic::AtomicU64,
    pub copy_bytes: std::sync::atomic::AtomicU64,
    pub copy_bytes_full: std::sync::atomic::AtomicU64,
    pub stitch_bytes: std::sync::atomic::AtomicU64,
    pub overhead_drain_nanos: std::sync::atomic::AtomicU64,
    pub overhead_gate_nanos: std::sync::atomic::AtomicU64,
    pub overhead_join_nanos: std::sync::atomic::AtomicU64,
    pub overhead_finalize_nanos: std::sync::atomic::AtomicU64,
    pub queue_sequence: std::sync::atomic::AtomicU32,
    pub handles: HandleTable,
    pub referenced: ReferencedSet,
    pub pending: RwLock<BTreeMap<ObjectId, PendingObject>>,
    pub resources: RwLock<HashMap<ObjectId, ResourceEntry>>,
    pub descriptor_sets: RwLock<BTreeMap<ObjectId, DescriptorSetState>>,
    pub descriptor_writes: RwLock<DescriptorWriteTable>,
    pub framebuffer_images: RwLock<HashMap<ObjectId, Vec<ObjectId>>>,
    pub render_pass_final_layouts: RwLock<HashMap<ObjectId, Vec<AttachmentLayouts>>>,
    pub command_buffers: RwLock<HashMap<usize, CommandBufferData>>,
    pub recordings: RwLock<BTreeMap<u32, Arc<Mutex<RecordingBuffer>>>>,
    pub addresses: RwLock<AddressTable>,
    pub memory_maps: RwLock<MemoryMapTable>,
    pub sparse_binds: RwLock<BTreeMap<ObjectId, Vec<SparseBindEntry>>>,
    pub sparse_images: RwLock<HashMap<ObjectId, lampas_model::vulkan::SparseImageMemory>>,
    pub sparse_buffers: RwLock<HashMap<ObjectId, lampas_model::vulkan::SparseBufferMemory>>,
    pub memory_objects: RwLock<HashMap<ObjectId, MemoryObject>>,
    pub memory_owners: RwLock<HashMap<ObjectId, Vec<MemoryOwner>>>,
    pub host_write_ranges: RwLock<HostWriteRanges>,
    pub acceleration_builds: RwLock<BTreeMap<ObjectId, Vec<AccelerationStructureBuild>>>,
    pub update_templates: RwLock<HashMap<usize, UpdateTemplateData>>,
    pub warnings: Mutex<(HashSet<String>, Vec<String>)>,
    pub blockers: Mutex<(HashSet<String>, Vec<String>)>,
    pub object_spools: [Mutex<lampas_format::ChunkSpool>; OBJECT_SPOOL_SHARDS],
    pub swapchains: RwLock<HashMap<usize, (SwapchainTemplate, Vec<ObjectId>)>>,
    pub linear_memory: RwLock<HashMap<ObjectId, Arc<lampas_model::vulkan::LinearImageMemory>>>,
    pub format_caches: RwLock<FormatCaches>,
    pub descriptor_sequences: RwLock<HashMap<(ObjectId, u32), u64>>,
    pub registry: RwLock<Registry>,
    pub blockpipe: crate::blockpipe::BlockPipe,
}

pub const OBJECT_SPOOL_SHARDS: usize = 16;

pub const CAPTURE_INACTIVE: u8 = 0;
pub const CAPTURE_ACTIVE: u8 = 1;
pub const CAPTURE_FINISHED: u8 = 2;

#[derive(Default)]
pub struct FormatCaches {
    pub image_format: HashMap<FormatQuery, bool>,
    pub format_properties: HashMap<(usize, i32), vk::FormatProperties>,
}

#[derive(Default)]
pub struct Registry {
    pub instances: HashMap<usize, InstanceData>,
    pub devices: HashMap<usize, DeviceData>,
    pub queues: HashMap<usize, QueueData>,
    pub physical_devices: HashMap<usize, PhysicalDeviceData>,
    pub physical_device_instances: HashMap<usize, vk::Instance>,
    pub device_sequence: u32,
}

impl Tables {
    fn new(spool: SpoolTarget, active: bool) -> Self {
        let object_spools =
            std::array::from_fn(|_| Mutex::new(lampas_format::ChunkSpool::new(&spool)));
        Self {
            spool,
            capture_phase: std::sync::atomic::AtomicU8::new(if active {
                CAPTURE_ACTIVE
            } else {
                CAPTURE_INACTIVE
            }),
            recording_sequence: std::sync::atomic::AtomicU32::new(0),
            overhead_record_commands: std::sync::atomic::AtomicU64::new(0),
            overhead_record_nanos: std::sync::atomic::AtomicU64::new(0),
            copy_bytes: std::sync::atomic::AtomicU64::new(0),
            copy_bytes_full: std::sync::atomic::AtomicU64::new(0),
            stitch_bytes: std::sync::atomic::AtomicU64::new(0),
            overhead_drain_nanos: std::sync::atomic::AtomicU64::new(0),
            overhead_gate_nanos: std::sync::atomic::AtomicU64::new(0),
            overhead_join_nanos: std::sync::atomic::AtomicU64::new(0),
            overhead_finalize_nanos: std::sync::atomic::AtomicU64::new(0),
            queue_sequence: std::sync::atomic::AtomicU32::new(0),
            handles: HandleTable::new(),
            referenced: ReferencedSet::new(),
            pending: RwLock::new(BTreeMap::new()),
            resources: RwLock::new(HashMap::new()),
            descriptor_sets: RwLock::new(BTreeMap::new()),
            descriptor_writes: RwLock::new(DescriptorWriteTable {
                writes: BTreeMap::new(),
                opaque: BTreeMap::new(),
                molested: BTreeMap::new(),
                descriptor_memories: BTreeSet::new(),
                generation: 0,
            }),
            framebuffer_images: RwLock::new(HashMap::new()),
            render_pass_final_layouts: RwLock::new(HashMap::new()),
            command_buffers: RwLock::new(HashMap::new()),
            recordings: RwLock::new(BTreeMap::new()),
            addresses: RwLock::new(AddressTable::default()),
            memory_maps: RwLock::new(MemoryMapTable::default()),
            sparse_binds: RwLock::new(BTreeMap::new()),
            sparse_images: RwLock::new(HashMap::new()),
            sparse_buffers: RwLock::new(HashMap::new()),
            memory_objects: RwLock::new(HashMap::new()),
            memory_owners: RwLock::new(HashMap::new()),
            host_write_ranges: RwLock::new(HostWriteRanges::default()),
            acceleration_builds: RwLock::new(BTreeMap::new()),
            update_templates: RwLock::new(HashMap::new()),
            warnings: Mutex::new((HashSet::new(), Vec::new())),
            blockers: Mutex::new((HashSet::new(), Vec::new())),
            object_spools,
            swapchains: RwLock::new(HashMap::new()),
            linear_memory: RwLock::new(HashMap::new()),
            format_caches: RwLock::new(FormatCaches::default()),
            descriptor_sequences: RwLock::new(HashMap::new()),
            registry: RwLock::new(Registry::default()),
            blockpipe: crate::blockpipe::BlockPipe::new(),
        }
    }

    pub fn registry_read(&self) -> std::sync::RwLockReadGuard<'_, Registry> {
        self.registry
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn registry_write(&self) -> std::sync::RwLockWriteGuard<'_, Registry> {
        self.registry
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn push_object_record_for(&self, object: ObjectId, record: Record) {
        let payload = record
            .encode()
            .expect("lampas capture record encoding must succeed");
        let encoded =
            lampas_format::ChunkSpool::encode(record.chunk_id(), record.category(), &payload)
                .expect("lampas object record encoding must succeed");
        let shard = &self.object_spools[object.raw() as usize % OBJECT_SPOOL_SHARDS];
        let mut spool = shard
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for unit in encoded {
            spool
                .append_encoded(unit)
                .expect("lampas object stream append must succeed");
        }
    }

    pub fn push_meta_record(&self, record: Record) {
        let payload = record
            .encode()
            .expect("lampas capture record encoding must succeed");
        let encoded =
            lampas_format::ChunkSpool::encode(record.chunk_id(), record.category(), &payload)
                .expect("lampas object record encoding must succeed");
        let mut spool = self.object_spools[0]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        for unit in encoded {
            spool
                .append_encoded(unit)
                .expect("lampas object stream append must succeed");
        }
    }

    pub fn merge_object_spools(&self) -> lampas_format::ChunkSpool {
        let mut merged = lampas_format::ChunkSpool::new(&self.spool);
        for shard in &self.object_spools {
            let mut spool = shard
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if spool.is_empty() {
                continue;
            }
            let source =
                std::mem::replace(&mut *spool, lampas_format::ChunkSpool::new(&self.spool));
            drop(spool);
            merged
                .merge(source)
                .expect("lampas object stream merge must succeed");
        }
        merged
    }

    pub fn push_warning(&self, message: String) {
        let mut guard = self
            .warnings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.0.insert(message.clone()) {
            eprintln!("w {message}");
            guard.1.push(message);
        }
    }

    pub fn push_blocker(&self, message: String) {
        if !self.capturing() {
            return;
        }
        {
            let mut guard = self
                .blockers
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if guard.0.insert(message.clone()) {
                eprintln!("w {message}");
                guard.1.push(message.clone());
            }
        }
        self.push_warning(message);
    }

    pub fn warnings_since(&self, mark: usize) -> Vec<String> {
        let guard = self
            .warnings
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.1.get(mark..).unwrap_or(&[]).to_vec()
    }

    pub fn blockers_since(&self, mark: usize) -> Vec<String> {
        let guard = self
            .blockers
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.1.get(mark..).unwrap_or(&[]).to_vec()
    }

    pub fn capturing(&self) -> bool {
        self.capture_phase
            .load(std::sync::atomic::Ordering::Acquire)
            == CAPTURE_ACTIVE
    }

    pub fn finish_capture(&self) {
        self.capture_phase
            .store(CAPTURE_FINISHED, std::sync::atomic::Ordering::Release);
    }

    pub fn pending_read(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, BTreeMap<ObjectId, PendingObject>> {
        self.pending
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn pending_write(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, BTreeMap<ObjectId, PendingObject>> {
        self.pending
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn resources_read(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, HashMap<ObjectId, ResourceEntry>> {
        self.resources
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn resources_write(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, HashMap<ObjectId, ResourceEntry>> {
        self.resources
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn handles(&self) -> &HandleTable {
        &self.handles
    }

    pub fn command_buffers_read(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, HashMap<usize, CommandBufferData>> {
        self.command_buffers
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn command_buffers_write(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, HashMap<usize, CommandBufferData>> {
        self.command_buffers
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn recordings_read(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, BTreeMap<u32, Arc<Mutex<RecordingBuffer>>>> {
        self.recordings
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn recordings_write(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, BTreeMap<u32, Arc<Mutex<RecordingBuffer>>>> {
        self.recordings
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn addresses_read(&self) -> std::sync::RwLockReadGuard<'_, AddressTable> {
        self.addresses
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn addresses_write(&self) -> std::sync::RwLockWriteGuard<'_, AddressTable> {
        self.addresses
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn memory_maps_read(&self) -> std::sync::RwLockReadGuard<'_, MemoryMapTable> {
        self.memory_maps
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn memory_maps_write(&self) -> std::sync::RwLockWriteGuard<'_, MemoryMapTable> {
        self.memory_maps
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn host_write_ranges_read(&self) -> std::sync::RwLockReadGuard<'_, HostWriteRanges> {
        self.host_write_ranges
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn host_write_ranges_write(&self) -> std::sync::RwLockWriteGuard<'_, HostWriteRanges> {
        self.host_write_ranges
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn memory_owners_read(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, HashMap<ObjectId, Vec<MemoryOwner>>> {
        self.memory_owners
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn memory_owners_write(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, HashMap<ObjectId, Vec<MemoryOwner>>> {
        self.memory_owners
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn acceleration_builds_read(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, BTreeMap<ObjectId, Vec<AccelerationStructureBuild>>> {
        self.acceleration_builds
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn acceleration_builds_write(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, BTreeMap<ObjectId, Vec<AccelerationStructureBuild>>> {
        self.acceleration_builds
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn update_templates_read(
        &self,
    ) -> std::sync::RwLockReadGuard<'_, HashMap<usize, UpdateTemplateData>> {
        self.update_templates
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub fn update_templates_write(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, HashMap<usize, UpdateTemplateData>> {
        self.update_templates
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

pub fn lock_recording(entry: &Arc<Mutex<RecordingBuffer>>) -> MutexGuard<'_, RecordingBuffer> {
    entry
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

pub fn supersede_recording(recording: u32) {
    if recording == 0 {
        return;
    }
    let Some(entry) = tables().recordings_read().get(&recording).cloned() else {
        return;
    };
    lock_recording(&entry).superseded = true;
}

pub fn reference_recordings(recordings: impl IntoIterator<Item = u32>) {
    for recording in recordings {
        if recording == 0 {
            continue;
        }
        let Some(entry) = tables().recordings_read().get(&recording).cloned() else {
            continue;
        };
        lock_recording(&entry).referenced = true;
    }
}

static TABLES: OnceLock<Tables> = OnceLock::new();

pub fn tables() -> &'static Tables {
    TABLES.get_or_init(|| {
        let request = CaptureRequest::from_environment().ok().flatten();
        let active = request.is_some();
        let spool = match request.as_ref() {
            Some(request) => SpoolTarget::beside(&request.path),
            None => SpoolTarget::temporary(),
        };
        Tables::new(spool, active)
    })
}

fn record_object_key(record: &Record) -> Option<ObjectId> {
    match record {
        Record::ObjectCreated { id, .. }
        | Record::ObjectNamed { id, .. }
        | Record::ObjectMemory { id, .. } => Some(*id),
        Record::ObjectDestroyed(id) => Some(*id),
        Record::DescriptorSetSnapshot { set, .. } => Some(*set),
        Record::DescriptorBufferSet { buffer, .. } => Some(*buffer),
        Record::ShaderGroupHandles { pipeline, .. } => Some(*pipeline),
        Record::AccelerationStructureBuilds { structure, .. } => Some(*structure),
        Record::LinearImageMemory(memory) => Some(memory.image),
        Record::ImageLayout(layout) => Some(layout.image),
        _ => None,
    }
}

pub fn write_object_shared(id: ObjectId) {
    let snapshot = {
        let mut pending = tables().pending_write();
        let Some(entry) = pending.get_mut(&id) else {
            return;
        };
        if entry.written {
            return;
        }
        entry.written = true;
        (entry.device, entry.name.clone(), entry.object.clone())
    };
    tables().push_object_record_for(
        id,
        Record::ObjectCreated {
            id,
            device: snapshot.0,
            name: snapshot.1,
            object: Box::new(snapshot.2),
        },
    );
}

pub fn device_index_of_handle(device: usize) -> Option<u32> {
    tables()
        .registry_read()
        .devices
        .get(&device)
        .map(|data| data.index)
}

pub fn register_object_shared(
    device: vk::Device,
    kind: ObjectKind,
    handle: usize,
    object: Object,
    entry: ResourceEntry,
) -> ObjectId {
    let id = allocate_object_id(kind, handle);
    let owner = device_index_of_handle(device.as_raw() as usize);
    if owner.is_none() {
        warning_now(format!(
            "vk object 0x{handle:x} was registered for a device the capture does not know, so its device ownership was not recorded"
        ));
    }
    tables().pending_write().insert(
        id,
        PendingObject {
            device: owner,
            name: String::new(),
            object,
            written: false,
        },
    );
    tables().resources_write().insert(id, entry);
    write_object_shared(id);
    id
}

pub fn update_object_shared(id: ObjectId, update: impl FnOnce(&mut Object)) {
    if let Some(entry) = tables().pending_write().get_mut(&id) {
        update(&mut entry.object);
        entry.written = false;
    }
    write_object_shared(id);
}

pub fn destroy_object_shared(kind: ObjectKind, handle: usize) {
    let Some(id) = tables().handles().unregister(kind, handle) else {
        return;
    };
    crate::dirty::forget_resource(id);
    if kind == ObjectKind::Buffer {
        let mut addresses = tables().addresses_write();
        if let Some(address) = addresses.buffer_address_of_handle.remove(&handle) {
            addresses.buffer_addresses.remove(&address);
        }
    }
    if kind == ObjectKind::AccelerationStructure {
        tables().acceleration_builds_write().remove(&id);
    }
    write_object_shared(id);
    tables().resources_write().remove(&id);
    tables()
        .descriptor_sets
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(&id);
    {
        let mut owners = tables().memory_owners_write();
        if kind == ObjectKind::Memory {
            owners.remove(&id);
            tables().host_write_ranges_write().remove(id);
        }
        if matches!(kind, ObjectKind::Buffer | ObjectKind::Image) {
            for list in owners.values_mut() {
                list.retain(|owner| owner.resource != id);
            }
            owners.retain(|_, list| !list.is_empty());
        }
    }
    tables().pending_write().remove(&id);
    tables().referenced.remove(id);
    if kind == ObjectKind::DescriptorSet {
        tables()
            .descriptor_sequences
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .retain(|(candidate, _), _| *candidate != id);
    }
    if tables().capturing() {
        tables().push_object_record_for(id, Record::ObjectDestroyed(id));
    }
}

pub fn object_known_shared(kind: ObjectKind, handle: usize) -> bool {
    tables().handles().contains(kind, handle)
}

pub fn apply_descriptor_write_shared(set: ObjectId, bindings: &[DescriptorBindingContent]) {
    let mut sets = tables()
        .descriptor_sets
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let state = sets.entry(set).or_default();
    let entries = Arc::make_mut(&mut state.bindings);
    for binding in bindings {
        match entries.iter_mut().find(|existing| {
            existing.binding == binding.binding && existing.array_index == binding.array_index
        }) {
            Some(existing) => existing.content = binding.content.clone(),
            None => entries.push(binding.clone()),
        }
    }
    state.generation = state.generation.saturating_add(1);
}

pub fn descriptor_bindings_shared(set: ObjectId) -> Option<Arc<Vec<DescriptorBindingContent>>> {
    tables()
        .descriptor_sets
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&set)
        .map(|state| Arc::clone(&state.bindings))
}

pub fn record_descriptor_write_shared(
    pointer: usize,
    size: u64,
    kind: DescriptorKind,
    content: DescriptorContent,
) {
    let Some((memory, offset)) = memory_at_pointer(pointer, size) else {
        return;
    };
    let bytes = crate::watch::read_shadow(memory, offset, size).unwrap_or_default();
    crate::descblob::observe_write(kind, &content, &bytes);
    let mut table = tables()
        .descriptor_writes
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    table.opaque_clip(memory, offset, offset.saturating_add(size));
    table.heal(memory, offset, offset.saturating_add(size));
    table.descriptor_memories.insert(memory);
    table.writes.insert(
        (memory, offset),
        DescriptorWrite {
            size,
            kind,
            content,
            bytes,
        },
    );
    table.generation = table.generation.saturating_add(1);
}

pub fn sweep_descriptor_writes_shared(memory: ObjectId, segments: &[(u64, u64)]) {
    let mut table = tables()
        .descriptor_writes
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    crate::descblob::apply_sweep(&mut table, memory, segments);
}

pub fn destroy_command_pool_shared(pool: usize) {
    let command_buffers: Vec<usize> = tables()
        .command_buffers_read()
        .iter()
        .filter(|(_, data)| data.pool == pool)
        .map(|(handle, _)| *handle)
        .collect();
    let victims: Vec<u32> = {
        let mut write = tables().command_buffers_write();
        let mut victims = Vec::new();
        for handle in &command_buffers {
            if let Some(data) = write.get(handle) {
                victims.push(data.recording);
                data.epoch.invalidate();
            }
            write.remove(handle);
        }
        victims
    };
    for victim in victims {
        supersede_recording(victim);
    }
    for handle in command_buffers {
        destroy_object_shared(ObjectKind::CommandBuffer, handle);
    }
    destroy_object_shared(ObjectKind::CommandPool, pool);
}

pub fn register_queue_shared(
    queue: vk::Queue,
    family: u32,
    index: u32,
    next: Arc<DeviceNext>,
    device: usize,
) -> QueueInfo {
    let mut registry = tables().registry_write();
    if let Some(data) = registry.queues.get(&(queue.as_raw() as usize)) {
        return data.info;
    }
    let id = tables()
        .queue_sequence
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let owner = registry
        .devices
        .get(&device)
        .expect("lampas capture only registers queues of registered devices")
        .index;
    let info = QueueInfo {
        id,
        device: owner,
        family,
        index,
    };
    let sync = registry.devices.get(&device).and_then(|device_data| {
        device_data
            .sync
            .timeline()
            .then(|| crate::timelines::attach(vk::Device::null(), &device_data.ash))
            .flatten()
    });
    registry.queues.insert(
        queue.as_raw() as usize,
        QueueData {
            next,
            info,
            device,
            sync,
        },
    );
    drop(registry);
    if tables().capturing() {
        tables().push_meta_record(Record::Queue(info));
    }
    info
}

pub fn surface_supported_usage_shared(
    physical: vk::PhysicalDevice,
    surface: vk::SurfaceKHR,
) -> Option<vk::ImageUsageFlags> {
    if surface.as_raw() == 0 {
        return None;
    }
    let instance = {
        let registry = tables().registry_read();
        if let Some(instance) = registry
            .physical_device_instances
            .get(&(physical.as_raw() as usize))
        {
            *instance
        } else if registry.instances.len() == 1 {
            vk::Instance::from_raw(*registry.instances.keys().next()? as u64)
        } else {
            return None;
        }
    };
    let next = instance_next(instance)?;
    let query = next.get_physical_device_surface_capabilities?;
    let mut capabilities = vk::SurfaceCapabilitiesKHR::default();
    let result = unsafe { query(physical, surface, &mut capabilities) };
    (result == vk::Result::SUCCESS).then_some(capabilities.supported_usage_flags)
}

pub fn name_object_shared(kind: ObjectKind, handle: usize, name: String) {
    if let Some(id) = tables().handles().id(kind, handle) {
        write_object_shared(id);
        if let Some(entry) = tables().pending_write().get_mut(&id) {
            entry.name = name.clone();
        }
        if tables().capturing() {
            tables().push_object_record_for(id, Record::ObjectNamed { id, name });
        }
    }
}

pub fn bind_memory_shared(id: ObjectId, memory: ObjectId, offset: u64, size: u64) {
    let previously_bound = tables()
        .pending_read()
        .get(&id)
        .map(|entry| &entry.object)
        .and_then(|object| match object {
            Object::Buffer(buffer) => buffer.memory.memory,
            Object::Image(image) => image.memory.memory,
            _ => None,
        })
        .is_some_and(|memory| !memory.is_none());
    if tables().capturing() && previously_bound {
        crate::dirty::break_proof(id);
    }
    let binding = MemoryBinding {
        memory: Some(memory),
        offset,
        size,
    };
    update_object_shared(id, |object| object.set_memory(binding));
    write_object_shared(id);
    register_memory_owner(id, memory, offset);
    if tables().capturing() {
        tables().push_object_record_for(id, Record::ObjectMemory { id, binding });
    }
}

fn register_memory_owner(id: ObjectId, memory: ObjectId, offset: u64) {
    let _ = offset;
    if !matches!(
        tables().resources_read().get(&id),
        Some(ResourceEntry::Buffer { .. } | ResourceEntry::Image { .. })
    ) {
        return;
    }
    let mut owners = tables().memory_owners_write();
    let list = owners.entry(memory).or_default();
    if !list.iter().any(|owner| owner.resource == id) {
        list.push(MemoryOwner { resource: id });
    }
}

pub fn probe_buffer_address_shared(device: vk::Device, buffer: vk::Buffer) {
    let Some(next) = device_next(device) else {
        return;
    };
    let Some(address_of) = next.get_buffer_device_address else {
        return;
    };
    let handle = buffer.as_raw() as usize;
    let id = object_id_of(ObjectKind::Buffer, handle);
    let Some(Object::Buffer(object)) = object_clone_of(id) else {
        return;
    };
    let flags = vk::BufferCreateFlags::from_raw(object.flags);
    if object.usage & vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS.as_raw() == 0
        || flags.contains(vk::BufferCreateFlags::SPARSE_BINDING)
    {
        return;
    }
    let query = vk::BufferDeviceAddressInfo::default().buffer(buffer);
    let address = unsafe { address_of(device, &query) };
    register_buffer_address_shared(handle, address);
}

pub fn register_buffer_address_shared(handle: usize, address: u64) {
    if address == 0 {
        return;
    }
    {
        let mut addresses = tables().addresses_write();
        if let Some(previous) = addresses.buffer_address_of_handle.insert(handle, address) {
            if previous == address {
                return;
            }
            addresses.buffer_addresses.remove(&previous);
        }
        addresses.buffer_addresses.insert(address, handle);
    }
    if !tables().capturing() {
        return;
    }
    let Some(id) = tables().handles().id(ObjectKind::Buffer, handle) else {
        return;
    };
    tables().push_object_record_for(
        id,
        lampas_model::record::Record::BufferAddress {
            buffer: id,
            address,
        },
    );
}

pub fn register_descriptor_set_shared(set: ObjectId, pool: usize) {
    tables()
        .descriptor_sets
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(
            set,
            DescriptorSetState {
                bindings: Arc::new(Vec::new()),
                generation: 0,
                pool,
            },
        );
}

pub fn forget_memory_writes_shared(memory: ObjectId) {
    let mut table = tables()
        .descriptor_writes
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let stale: Vec<(ObjectId, u64)> = table
        .writes
        .range((memory, 0)..=(memory, u64::MAX))
        .map(|(key, _)| *key)
        .collect();
    for key in stale {
        table.writes.remove(&key);
    }
    table.opaque.remove(&memory);
    table.molested.remove(&memory);
    table.descriptor_memories.remove(&memory);
}

pub fn object_id_of(kind: ObjectKind, handle: usize) -> ObjectId {
    if handle == 0 {
        return ObjectId::NONE;
    }
    match tables().handles().id(kind, handle) {
        Some(id) => {
            tables().referenced.insert(id);
            id
        }
        None => {
            unknown_object(kind.name(), handle);
            ObjectId::NONE
        }
    }
}

fn unknown_object(kind: &str, handle: usize) {
    blocker_now(format!(
        "the capture used {kind} handle vk:0x{handle:x} that the layer never saw created, so replay cannot resolve it"
    ));
}

pub fn allocate_object_id(kind: ObjectKind, handle: usize) -> ObjectId {
    tables().handles().register(kind, handle)
}

pub fn object_clone_of(id: ObjectId) -> Option<Object> {
    tables()
        .pending_read()
        .get(&id)
        .map(|entry| entry.object.clone())
}

pub fn pixel_format_of_view(view: ObjectId) -> Option<PixelFormat> {
    match tables()
        .resources_read()
        .get(&crate::frame::image_of_view_shared(view)?)
    {
        Some(ResourceEntry::Image { pixel_format, .. }) => *pixel_format,
        _ => None,
    }
}

pub fn pipeline_layout_sets(layout: ObjectId) -> Vec<ObjectId> {
    match tables()
        .pending_read()
        .get(&layout)
        .map(|entry| entry.object.clone())
    {
        Some(Object::PipelineLayout(layout)) => layout.set_layouts.clone(),
        _ => Vec::new(),
    }
}

pub fn render_pass_of(id: ObjectId) -> Option<lampas_model::vulkan::RenderPass> {
    match tables()
        .pending_read()
        .get(&id)
        .map(|entry| entry.object.clone())
    {
        Some(Object::RenderPass(render_pass)) => Some(render_pass),
        _ => None,
    }
}

pub fn render_pass_clear(render_pass: ObjectId, index: u32, value: &vk::ClearValue) -> ClearValue {
    let pass = render_pass_of(render_pass);
    let depth_stencil = match pass.as_ref() {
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
        let format = pass.and_then(|pass| {
            pass.attachments
                .get(index as usize)
                .and_then(|attachment| PixelFormat::from_vulkan_raw(attachment.format))
        });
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

pub fn buffer_at_address(address: u64) -> Option<(ObjectId, u64)> {
    let (&base, &handle) = tables()
        .addresses_read()
        .buffer_addresses
        .range(..=address)
        .next_back()?;
    let offset = address.saturating_sub(base);
    let id = tables().handles().id(ObjectKind::Buffer, handle)?;
    let size = match tables().resources_read().get(&id) {
        Some(ResourceEntry::Buffer { size, .. }) => *size,
        _ => 0,
    };
    if offset >= size && size != 0 {
        return None;
    }
    tables().referenced.insert(id);
    Some((id, offset))
}

pub fn buffer_span_at_address(address: u64, size: u64) -> Option<(ObjectId, u64)> {
    let (id, offset) = buffer_at_address(address)?;
    let bound = match tables().resources_read().get(&id) {
        Some(ResourceEntry::Buffer { size: total, .. }) => *total,
        _ => 0,
    };
    if offset.saturating_add(size) > bound {
        return None;
    }
    Some((id, offset))
}

pub fn buffer_of_view(view: ObjectId) -> Option<ObjectId> {
    match tables()
        .pending_read()
        .get(&view)
        .map(|entry| &entry.object)
    {
        Some(Object::BufferView(object)) => Some(object.buffer),
        _ => None,
    }
}

pub fn acceleration_structure_at_address(address: u64) -> Option<ObjectId> {
    let id = tables()
        .addresses_read()
        .acceleration_structures
        .get(&address)
        .copied()?;
    tables().referenced.insert(id);
    Some(id)
}

pub fn note_acceleration_build(build: &AccelerationStructureBuild) {
    let update = build.mode == vk::BuildAccelerationStructureModeKHR::UPDATE.as_raw() as u32;
    let mut builds = tables().acceleration_builds_write();
    let chain = builds.entry(build.destination).or_default();
    if !update {
        chain.clear();
    }
    chain.push(build.clone());
}

pub fn note_acceleration_clone(source: ObjectId, destination: ObjectId) {
    let mut builds = tables().acceleration_builds_write();
    let Some(chain) = builds.get(&source).cloned() else {
        builds.remove(&destination);
        return;
    };
    let chain = chain
        .into_iter()
        .map(|mut build| {
            build.destination = destination;
            build
        })
        .collect();
    builds.insert(destination, chain);
}

pub fn acceleration_backing(structure: ObjectId) -> Option<(ObjectId, u64)> {
    let entry = tables().pending_read();
    let object = entry.get(&structure)?;
    let Object::AccelerationStructure(structure) = &object.object else {
        return None;
    };
    structure
        .backing
        .filter(|backing| !backing.is_none())
        .map(|backing| (backing, structure.backing_offset))
}

pub fn acceleration_inputs(targets: &mut BTreeSet<ObjectId>) {
    let chains: Vec<(ObjectId, Vec<AccelerationStructureBuild>)> = tables()
        .acceleration_builds_read()
        .iter()
        .map(|(structure, chain)| (*structure, chain.clone()))
        .collect();
    let mut collected = Vec::new();
    for (structure, chain) in chains {
        if !tables().pending_read().contains_key(&structure) {
            continue;
        }
        for build in &chain {
            for geometry in &build.geometries {
                crate::frame::collect_geometry_resources(geometry, &mut collected);
            }
        }
    }
    targets.extend(collected);
}

pub fn memory_at_pointer(pointer: usize, len: u64) -> Option<(ObjectId, u64)> {
    let resolved = {
        let table = tables().memory_maps_read();
        let (start, memory) = table.mapping_starts.range(..=pointer).next_back()?;
        let mapping = table.memory_maps.get(memory)?;
        let offset = pointer - start;
        if u64::try_from(offset).ok()? + len > mapping.size {
            return None;
        }
        (*memory, mapping.offset + offset as u64)
    };
    let id = tables().handles().id(ObjectKind::Memory, resolved.0)?;
    Some((id, resolved.1))
}

fn allocation_size(memory: vk::DeviceMemory) -> Option<u64> {
    let id = tables()
        .handles()
        .id(ObjectKind::Memory, memory.as_raw() as usize)?;
    match tables()
        .pending_read()
        .get(&id)
        .map(|entry| &entry.object)?
    {
        Object::Memory(allocation) => Some(allocation.allocation_size),
        _ => None,
    }
}

pub fn record_memory_map(
    memory: vk::DeviceMemory,
    offset: u64,
    size: u64,
    pointer: *mut std::ffi::c_void,
) -> *mut std::ffi::c_void {
    if pointer.is_null() {
        return pointer;
    }
    let clamped = allocation_size(vk::DeviceMemory::from_raw(memory.as_raw()))
        .map(|total| size.min(total.saturating_sub(offset)))
        .unwrap_or(size);
    let shadow = (|| {
        let id = tables()
            .handles()
            .id(ObjectKind::Memory, memory.as_raw() as usize)?;
        let allocation = allocation_size(memory)?;
        crate::watch::map(id, allocation, offset, clamped, pointer as usize)
    })();
    if shadow.is_none() {
        warning_now(format!(
            "memory object 0x{:x} could not be shadowed, so host writes to it are untracked",
            memory.as_raw()
        ));
    }
    let effective = shadow
        .map(|address| address as *mut std::ffi::c_void)
        .unwrap_or(pointer);
    let mut table = tables().memory_maps_write();
    if let Some(count) = table.memory_map_counts.get_mut(&(memory.as_raw() as usize)) {
        *count = count.saturating_add(1);
        return effective;
    }
    table.memory_maps.insert(
        memory.as_raw() as usize,
        crate::memory::Mapping {
            memory,
            offset,
            size: clamped,
            pointer: effective as usize,
            real: pointer as usize,
        },
    );
    table
        .mapping_starts
        .insert(effective as usize, memory.as_raw() as usize);
    table.memory_map_counts.insert(memory.as_raw() as usize, 1);
    effective
}

fn forget_memory_map_in(table: &mut MemoryMapTable, key: usize) {
    let Some(count) = table.memory_map_counts.get_mut(&key) else {
        if let Some(mapping) = table.memory_maps.remove(&key) {
            table.mapping_starts.remove(&mapping.pointer);
        }
        return;
    };
    if *count > 1 {
        *count -= 1;
        return;
    }
    table.memory_map_counts.remove(&key);
    if let Some(mapping) = table.memory_maps.remove(&key) {
        table.mapping_starts.remove(&mapping.pointer);
    }
}

pub fn forget_memory_map_locked(table: &mut MemoryMapTable, memory: vk::DeviceMemory) {
    forget_memory_map_in(table, memory.as_raw() as usize);
}

pub fn update_template_of(template: usize) -> Option<UpdateTemplateData> {
    tables().update_templates_read().get(&template).cloned()
}

pub fn layout_binding_counts(layout: ObjectId, variable: Option<u32>) -> Option<DescriptorCounts> {
    let object = tables().pending_read().get(&layout)?.object.clone();
    let Object::DescriptorSetLayout(layout) = object else {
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
    layout: ObjectId,
    counts: Option<&DescriptorCounts>,
) -> Option<Vec<BindingCapacity>> {
    let object = tables().pending_read().get(&layout)?.object.clone();
    let Object::DescriptorSetLayout(layout) = object else {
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
    set: ObjectId,
    binding: u32,
    array_element: u32,
    count: usize,
) -> Option<Vec<(u32, u32)>> {
    let object = tables().pending_read().get(&set)?.object.clone();
    let Object::DescriptorSet(descriptor_set) = object else {
        return None;
    };
    let capacity = layout_binding_capacities(descriptor_set.layout, Some(&descriptor_set.counts))?;
    Some(consecutive_targets(
        &capacity,
        binding,
        array_element,
        count,
    ))
}

pub fn push_descriptor_targets(
    layout: ObjectId,
    set: u32,
    binding: u32,
    array_element: u32,
    count: usize,
) -> Option<Vec<(u32, u32)>> {
    let object = tables().pending_read().get(&layout)?.object.clone();
    let Object::PipelineLayout(pipeline_layout) = object else {
        return None;
    };
    let set_layout = pipeline_layout.set_layouts.get(set as usize).copied()?;
    let capacity = layout_binding_capacities(set_layout, None)?;
    Some(consecutive_targets(
        &capacity,
        binding,
        array_element,
        count,
    ))
}

pub fn resolve_descriptor_buffer_set_shared(
    buffer: ObjectId,
    offset: u64,
    layout: ObjectId,
) -> Result<DescriptorBufferSetResolve, String> {
    let buffer_object = tables()
        .pending_read()
        .get(&buffer)
        .map(|entry| entry.object.clone());
    let Some(Object::Buffer(buffer_object)) = buffer_object else {
        return Err(format!("buffer #{buffer} is not part of the capture"));
    };
    let Some(memory) = buffer_object.memory.memory else {
        return Err(format!("buffer #{buffer} has no memory binding"));
    };
    let layout_object = tables()
        .pending_read()
        .get(&layout)
        .map(|entry| entry.object.clone());
    let Some(Object::DescriptorSetLayout(layout_object)) = layout_object else {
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
    {
        let mut table = tables()
            .descriptor_writes
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        crate::descblob::probe_region(
            &mut table,
            memory,
            base,
            base.saturating_add(descriptor_buffer.size),
        );
    }
    let (writes, molested) = {
        let table = tables()
            .descriptor_writes
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let writes: Vec<WriteEntry> = table
            .writes
            .range((memory, 0)..=(memory, u64::MAX))
            .map(|(key, write)| (*key, write.clone()))
            .collect();
        let molested = table.molested.get(&memory).cloned().unwrap_or_default();
        (writes, molested)
    };
    let span_stride = |lower: u64, upper: u64| {
        writes
            .iter()
            .filter(|(key, _)| key.1 >= lower && key.1 < upper)
            .map(|(_, write)| write.size)
            .max()
            .unwrap_or(0)
    };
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
        let stride = span_stride(lower, upper);
        let variable =
            binding.flags & vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT.as_raw() != 0;
        let count = if variable {
            let span = end.saturating_sub(*start);
            match span.checked_div(stride) {
                None => binding.count,
                Some(0) => {
                    return Err(format!(
                        "set layout #{layout} variable binding {} spans {span} bytes, less than one {stride} byte descriptor",
                        binding.binding
                    ));
                }
                Some(quotient) => u32::try_from(quotient).unwrap_or(u32::MAX),
            }
        } else {
            binding.count
        };
        counts.push(lampas_model::vulkan::DescriptorCount {
            binding: binding.binding,
            count,
        });
        let corrupted = molested.iter().any(|&(span_start, span_end)| {
            if span_end <= lower || span_start >= upper {
                return false;
            }
            !writes.iter().any(|(key, write)| {
                key.1 <= span_start && key.1.saturating_add(write.size) >= span_end
            })
        });
        if corrupted {
            return Err(format!(
                "host memory writes overwrote descriptor bytes of binding {} in set layout #{layout} outside the descriptor write API, so the descriptors there cannot be reconstructed",
                binding.binding
            ));
        }
        let mut written = 0u32;
        for (key, write) in writes
            .iter()
            .filter(|(key, _)| key.1 >= lower && key.1 < upper)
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

pub struct Layer {
    pub request: Option<CaptureRequest>,
    pub spool: SpoolTarget,
    pub frames: ChunkSpool,
    pub last_frames: ChunkSpool,
    pub frame_open: bool,
    pub frame_index: u32,
    pub present_count: u32,
    pub presented_image: Option<ObjectId>,
    pub sequence: u64,
    pub boundary_taken: bool,
    pub warning_mark: usize,
    pub blocker_mark: usize,
    pub frame_recordings: BTreeSet<u32>,
    pub last_frame_recordings: BTreeSet<u32>,
    pub submitted_recordings: BTreeSet<u32>,
    pub last_submitted_recordings: BTreeSet<u32>,
    pub descriptor_sequence: u64,
    pub descriptor_buffer_sequences: HashMap<(ObjectId, u64, ObjectId), (u64, u64)>,
    pub last_referenced: HashSet<ObjectId>,
    pub frame: FrameResources,
    pub frame_queries: BTreeMap<ObjectId, BTreeSet<u32>>,
    pub clock_devices: HashSet<usize>,
    pub session_start: std::time::Instant,
    pub overhead: lampas_model::vulkan::CaptureOverhead,
    pub gate: Arc<crate::gate::Gate>,
    pub sparse_seed_done: bool,
    pub indirect2_declared: BTreeSet<(u32, u32)>,
    pub indirect_blocked: BTreeSet<u32>,
    pub host_written: BTreeSet<ObjectId>,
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
            frames: ChunkSpool::new(&spool),
            last_frames: ChunkSpool::new(&spool),
            spool,
            frame_open: false,
            frame_index: 1,
            present_count: 0,
            presented_image: None,
            sequence: 0,
            boundary_taken: false,
            warning_mark: 0,
            blocker_mark: 0,
            frame_recordings: BTreeSet::new(),
            last_frame_recordings: BTreeSet::new(),
            submitted_recordings: BTreeSet::new(),
            last_submitted_recordings: BTreeSet::new(),
            descriptor_sequence: 0,
            descriptor_buffer_sequences: HashMap::new(),
            last_referenced: HashSet::new(),
            frame: FrameResources::default(),
            frame_queries: BTreeMap::new(),
            clock_devices: HashSet::new(),
            session_start: std::time::Instant::now(),
            overhead: lampas_model::vulkan::CaptureOverhead::default(),
            gate: Arc::new(crate::gate::Gate::default()),
            sparse_seed_done: false,
            indirect2_declared: BTreeSet::new(),
            host_written: BTreeSet::new(),
            indirect_blocked: BTreeSet::new(),
        }
    }

    pub fn capturing(&self) -> bool {
        tables().capturing()
    }

    pub fn begin_submission(&mut self) -> Option<crate::gate::Ticket> {
        if !self.capturing() {
            return None;
        }
        self.gate.enter()
    }

    pub fn session_nanos(&self) -> u64 {
        self.session_start
            .elapsed()
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64
    }

    pub fn instance_next(&self, instance: vk::Instance) -> Option<InstanceNext> {
        instance_next(instance)
    }

    pub fn instance_for_physical_device(
        &self,
        physical_device: vk::PhysicalDevice,
    ) -> Option<vk::Instance> {
        let registry = tables().registry_read();
        if let Some(instance) = registry
            .physical_device_instances
            .get(&(physical_device.as_raw() as usize))
        {
            return Some(*instance);
        }
        if registry.instances.len() != 1 {
            return None;
        }
        registry
            .instances
            .keys()
            .next()
            .map(|key| vk::Instance::from_raw(*key as u64))
    }

    pub fn physical_device_index(&mut self, physical_device: vk::PhysicalDevice) -> u32 {
        let key = physical_device.as_raw() as usize;
        let mut registry = tables().registry_write();
        if let Some(data) = registry.physical_devices.get(&key) {
            return data.index;
        }
        let index = registry.physical_devices.len() as u32;
        registry
            .physical_devices
            .insert(key, PhysicalDeviceData::new(index));
        index
    }

    pub fn swapchain_image(
        &self,
        swapchain: vk::SwapchainKHR,
        image_index: u32,
    ) -> Option<ObjectId> {
        tables()
            .swapchains
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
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
            self.frame.insert_host(image);
        }
        self.record(Record::Acquire(Acquire {
            sequence,
            queue: queue.map(|queue| self.queue_id_or_none(queue)).unwrap_or(0),
            swapchain: swapchain_id,
            image: image.unwrap_or(ObjectId::NONE),
            image_index,
            semaphore,
            device_group,
            frame_index: self.present_count + 1,
        }));
    }

    pub fn queue_info(&self, queue: vk::Queue) -> Option<QueueInfo> {
        tables()
            .registry_read()
            .queues
            .get(&(queue.as_raw() as usize))
            .map(|data| data.info)
    }

    pub fn queue_id_or_none(&self, queue: vk::Queue) -> u32 {
        match self.queue_info(queue) {
            Some(info) => info.id,
            None => {
                warning_now(format!(
                    "queue 0x{:x} was never retrieved through vkGetDeviceQueue, so its activity is attributed to the host queue",
                    queue.as_raw()
                ));
                0
            }
        }
    }

    pub fn record(&mut self, record: Record) {
        if !self.capturing() {
            return;
        }
        self.push(record);
    }

    pub fn warning(&mut self, message: String) {
        warning_now(message);
    }

    pub fn object_id(&mut self, kind: ObjectKind, handle: usize) -> ObjectId {
        object_id_of(kind, handle)
    }

    pub fn blocker(&mut self, message: String) {
        if !self.capturing() {
            return;
        }
        blocker_now(message);
    }

    pub fn register_object(
        &mut self,
        device: vk::Device,
        kind: ObjectKind,
        handle: usize,
        object: Object,
        entry: ResourceEntry,
    ) -> ObjectId {
        register_object_shared(device, kind, handle, object, entry)
    }

    pub fn update_object(&mut self, id: ObjectId, update: impl FnOnce(&mut Object)) {
        update_object_shared(id, update);
    }

    pub fn refresh_object(&mut self, id: ObjectId) {
        if let Some(entry) = tables().pending_write().get_mut(&id) {
            entry.written = false;
        }
        write_object_shared(id);
    }

    fn write_object(&mut self, id: ObjectId) {
        write_object_shared(id);
    }

    pub fn destroy_object(&mut self, kind: ObjectKind, handle: usize) {
        destroy_object_shared(kind, handle);
    }

    pub fn reset_command_pool(&mut self, pool: usize) {
        let victims: Vec<u32> = {
            let mut write = tables().command_buffers_write();
            let mut victims = Vec::new();
            for data in write.values_mut() {
                if data.pool == pool {
                    victims.push(data.recording);
                    data.recording = 0;
                    data.entry = None;
                    data.epoch.invalidate();
                }
            }
            victims
        };
        for victim in victims {
            supersede_recording(victim);
        }
        self.retain_recordings();
    }

    pub fn references_recording(&self, recording: u32) -> bool {
        recording != 0
            && (self.frame_recordings.contains(&recording)
                || self.last_frame_recordings.contains(&recording)
                || self.submitted_recordings.contains(&recording)
                || self.last_submitted_recordings.contains(&recording))
    }

    pub fn retain_recordings(&mut self) {
        tables().recordings_write().retain(|_, entry| {
            let buffer = crate::state::lock_recording(entry);
            !(buffer.superseded && !buffer.referenced)
        });
    }

    pub fn destroy_command_pool(&mut self, pool: usize) {
        let command_buffers: Vec<usize> = tables()
            .command_buffers_read()
            .iter()
            .filter(|(_, data)| data.pool == pool)
            .map(|(handle, _)| *handle)
            .collect();
        let victims: Vec<u32> = {
            let mut write = tables().command_buffers_write();
            let mut victims = Vec::new();
            for handle in &command_buffers {
                if let Some(data) = write.get(handle) {
                    victims.push(data.recording);
                    data.epoch.invalidate();
                }
                write.remove(handle);
            }
            victims
        };
        for victim in victims {
            supersede_recording(victim);
        }
        for handle in command_buffers {
            self.destroy_object(ObjectKind::CommandBuffer, handle);
        }
        self.destroy_object(ObjectKind::CommandPool, pool);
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
        let snapshot = tables()
            .pending_read()
            .get(&pool)
            .map(|entry| entry.object.clone());
        let Some(Object::QueryPool(query_pool)) = snapshot else {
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
        let index = {
            let registry = tables().registry_read();
            registry
                .devices
                .get(&device)
                .and_then(|data| {
                    registry
                        .physical_devices
                        .get(&(data.physical_device.as_raw() as usize))
                })
                .map(|data| data.index)
                .unwrap_or(0)
        };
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
            self.frame_index,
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
        tables()
            .registry_read()
            .physical_devices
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
        let (calibrate, physical_device, index) = {
            let registry = tables().registry_read();
            let Some(device_data) = registry.devices.get(&handle) else {
                return;
            };
            let physical_device = device_data.physical_device;
            (
                device_data.next.get_calibrated_timestamps,
                physical_device,
                registry
                    .physical_devices
                    .get(&(physical_device.as_raw() as usize))
                    .map(|data| data.index),
            )
        };
        let instance = self.instance_for_physical_device(physical_device);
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
        tables()
            .registry_read()
            .physical_devices
            .values()
            .find(|data| data.index == device)
            .map(|data| data.query_valid_bits)
            .unwrap_or(64)
    }

    pub fn set_image_layouts(&mut self, image: ObjectId, range: &SubresourceRange, layout: u32) {
        set_image_layouts_shared(image, range, layout);
    }

    pub fn record_host_image(&mut self, mut event: lampas_model::vulkan::HostImageEvent) {
        if !self.capturing() || self.boundary_taken {
            return;
        }
        self.ensure_frame_open();
        for image in event.images() {
            self.frame.insert_host(image);
        }
        event.sequence = self.next_frame_sequence();
        event.frame_index = self.frame_index;
        self.extend_frame_stream(Record::HostImage(event));
    }

    fn next_frame_sequence(&mut self) -> u64 {
        self.sequence = self.sequence.saturating_add(1);
        self.sequence
    }

    pub fn reserve_sequence(&mut self) -> u64 {
        self.sequence = self.sequence.saturating_add(1);
        self.sequence
    }

    pub fn physical_device_of(&self, device: vk::Device) -> Option<vk::PhysicalDevice> {
        tables()
            .registry_read()
            .devices
            .get(&(device.as_raw() as usize))
            .map(|data| data.physical_device)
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
        {
            let caches = tables()
                .format_caches
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(properties) = caches.format_properties.get(&key) {
                return Some(*properties);
            }
        }
        let instance = self.instance_for_physical_device(physical)?;
        let next = self.instance_next(instance)?;
        let mut properties = vk::FormatProperties::default();
        unsafe { (next.get_physical_device_format_properties)(physical, format, &mut properties) };
        tables()
            .format_caches
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .format_properties
            .insert(key, properties);
        Some(properties)
    }

    pub fn host_memory_of_image(&self, id: ObjectId) -> Option<crate::memory::HostMemory> {
        let pending = tables().pending_read();
        let device = match tables().resources_read().get(&id) {
            Some(ResourceEntry::Image {
                device,
                linear: true,
                ..
            }) => *device,
            _ => return None,
        };
        let Object::Image(image) = &pending.get(&id)?.object else {
            return None;
        };
        let memory_id = image.memory.memory?;
        let memory_offset = image.memory.offset;
        let Object::Memory(allocation) = &pending.get(&memory_id)?.object else {
            return None;
        };
        let allocation_size = allocation.allocation_size;
        let memory_type_index = allocation.memory_type_index;
        drop(pending);
        let registry = tables().registry_read();
        let physical = registry.devices.get(&device)?.physical_device;
        let type_index = usize::try_from(memory_type_index).ok()?;
        let type_flags = registry
            .physical_devices
            .get(&(physical.as_raw() as usize))?
            .memory_types
            .get(type_index)?
            .flags;
        drop(registry);
        let flags = vk::MemoryPropertyFlags::from_raw(type_flags);
        if !flags.contains(vk::MemoryPropertyFlags::HOST_VISIBLE) {
            return None;
        }
        let handle = tables().handles().handle(memory_id)?;
        Some(crate::memory::HostMemory {
            memory: vk::DeviceMemory::from_raw(handle as u64),
            offset: memory_offset,
            size: allocation_size,
        })
    }

    pub fn forget_descriptor_set(&mut self, set: ObjectId) {
        tables()
            .descriptor_sets
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(&set);
        tables()
            .descriptor_sequences
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .retain(|(candidate, _), _| *candidate != set);
        if let Some(handle) = tables().handles().handle(set) {
            self.destroy_object(ObjectKind::DescriptorSet, handle);
        }
    }

    pub fn forget_descriptor_sets(&mut self, sets: &[ObjectId]) {
        for set in sets {
            self.forget_descriptor_set(*set);
        }
    }

    pub fn flush_objects(&mut self) {
        let ids: Vec<ObjectId> = tables().pending_read().keys().copied().collect();
        for id in ids {
            self.write_object(id);
        }
        tables().pending_write().clear();
    }

    fn push(&mut self, record: Record) {
        match record_object_key(&record) {
            Some(id) => tables().push_object_record_for(id, record),
            None => tables().push_meta_record(record),
        }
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

pub fn object_of(kind: ObjectKind, handle: usize) -> Option<ObjectId> {
    tables().handles().id(kind, handle)
}

pub fn descriptor_bindings(set: ObjectId) -> Option<Arc<Vec<DescriptorBindingContent>>> {
    tables()
        .descriptor_sets
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&set)
        .map(|state| Arc::clone(&state.bindings))
}

pub fn descriptor_write_generation() -> u64 {
    tables()
        .descriptor_writes
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .generation
}

pub fn render_pass_attachments(handle: vk::RenderPass) -> Vec<(u32, u32)> {
    let id = object_of(ObjectKind::RenderPass, handle.as_raw() as usize);
    let Some(id) = id else {
        return Vec::new();
    };
    render_pass_of(id)
        .map(|pass| {
            pass.attachments
                .iter()
                .map(|attachment| (attachment.format, attachment.samples))
                .collect()
        })
        .unwrap_or_default()
}

pub fn set_image_layouts_shared(image: ObjectId, range: &SubresourceRange, layout: u32) {
    let touched = {
        let mut resources = tables().resources_write();
        match resources.get_mut(&image) {
            Some(ResourceEntry::Image { layouts, .. }) => {
                layouts.set(range, layout);
                true
            }
            _ => false,
        }
    };
    if touched {
        tables().referenced.insert(image);
    }
}

pub fn record_host_image(event: lampas_model::vulkan::HostImageEvent) {
    layer().record_host_image(event);
}

type DeviceDispatch = RwLock<HashMap<usize, Arc<DeviceNext>>>;

fn device_dispatch() -> &'static DeviceDispatch {
    static TABLE: OnceLock<DeviceDispatch> = OnceLock::new();
    TABLE.get_or_init(|| RwLock::new(HashMap::new()))
}

pub fn attach_device(device: vk::Device, next: Arc<DeviceNext>) {
    device_dispatch()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(device.as_raw() as usize, next);
}

pub fn detach_device(device: vk::Device) {
    device_dispatch()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(&(device.as_raw() as usize));
}

pub fn next_function<F>(function: Option<F>, name: &'static str) -> Option<F> {
    if function.is_none() {
        blocker_now(format!(
            "the capture called {name} but the driver below the layer exposes no such entry point, so the call could be neither forwarded nor recorded and the frame it belongs to is incomplete"
        ));
    }
    function
}

pub fn warning_now(message: String) {
    tables().push_warning(message);
}

pub fn blocker_now(message: String) {
    tables().push_blocker(message);
}

pub fn instance_next(instance: vk::Instance) -> Option<InstanceNext> {
    tables()
        .registry_read()
        .instances
        .get(&(instance.as_raw() as usize))
        .map(|data| data.next)
}

pub fn instance_api_version_shared(instance: vk::Instance) -> Option<u32> {
    tables()
        .registry_read()
        .instances
        .get(&(instance.as_raw() as usize))
        .map(|data| data.api_version)
}

pub fn device_next(device: vk::Device) -> Option<Arc<DeviceNext>> {
    tables()
        .registry_read()
        .devices
        .get(&(device.as_raw() as usize))
        .map(|data| Arc::clone(&data.next))
}

pub fn physical_device_data(physical_device: vk::PhysicalDevice) -> Option<PhysicalDeviceData> {
    tables()
        .registry_read()
        .physical_devices
        .get(&(physical_device.as_raw() as usize))
        .cloned()
}

pub fn physical_device_of_shared(device: vk::Device) -> Option<vk::PhysicalDevice> {
    tables()
        .registry_read()
        .devices
        .get(&(device.as_raw() as usize))
        .map(|data| data.physical_device)
}

pub fn register_swapchain_shared(swapchain: vk::SwapchainKHR, template: SwapchainTemplate) {
    tables()
        .swapchains
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(swapchain.as_raw() as usize, (template, Vec::new()));
}

pub fn swapchain_template_shared(swapchain: vk::SwapchainKHR) -> Option<SwapchainTemplate> {
    tables()
        .swapchains
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&(swapchain.as_raw() as usize))
        .map(|entry| entry.0)
}

pub fn unregister_swapchain_shared(swapchain: vk::SwapchainKHR) -> Vec<ObjectId> {
    tables()
        .swapchains
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .remove(&(swapchain.as_raw() as usize))
        .map(|entry| entry.1)
        .unwrap_or_default()
}

pub fn register_swapchain_image_shared(swapchain: vk::SwapchainKHR, image: ObjectId) {
    if image.raw() == 0 && !tables().resources_read().contains_key(&image) {
        return;
    }
    let mut table = tables()
        .swapchains
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(entry) = table.get_mut(&(swapchain.as_raw() as usize))
        && !entry.1.contains(&image)
    {
        entry.1.push(image);
    }
}

pub fn set_acceleration_structure_address_shared(id: ObjectId, address: u64) {
    let mut previous = 0;
    update_object_shared(id, |object| {
        if let Object::AccelerationStructure(structure) = object {
            previous = structure.device_address;
            structure.device_address = address;
        }
    });
    if previous == address {
        return;
    }
    {
        let mut addresses = tables().addresses_write();
        if previous != 0 {
            addresses.acceleration_structures.remove(&previous);
        }
        if address != 0 {
            addresses.acceleration_structures.insert(address, id);
        }
    }
}

pub fn forget_descriptor_sets_shared(sets: &[ObjectId]) {
    for set in sets {
        tables()
            .descriptor_sets
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(set);
        tables()
            .descriptor_sequences
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .retain(|(candidate, _), _| candidate != set);
        if let Some(handle) = tables().handles().handle(*set) {
            destroy_object_shared(ObjectKind::DescriptorSet, handle);
        }
    }
}

pub fn forget_descriptor_pool_shared(pool: usize) {
    let sets: Vec<ObjectId> = tables()
        .descriptor_sets
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .iter()
        .filter(|(_, state)| state.pool == pool)
        .map(|(set, _)| *set)
        .collect();
    forget_descriptor_sets_shared(&sets);
}

pub fn device_features_shared(device: vk::Device) -> Option<DeviceFeatures> {
    tables()
        .registry_read()
        .devices
        .get(&(device.as_raw() as usize))
        .map(|data| data.features)
}

pub fn image_format_supports_shared(
    device: vk::Device,
    info: &vk::ImageCreateInfo<'_>,
    usage: vk::ImageUsageFlags,
) -> bool {
    let Some(physical) = physical_device_of_shared(device) else {
        return false;
    };
    let Some(instance) = instance_for_physical_device(physical) else {
        return false;
    };
    let Some(next) = instance_next(instance) else {
        return false;
    };
    let key = FormatQuery {
        physical: physical.as_raw() as usize,
        format: info.format.as_raw(),
        image_type: info.image_type.as_raw(),
        tiling: info.tiling.as_raw(),
        usage: usage.as_raw(),
        flags: info.flags.as_raw(),
    };
    {
        let caches = tables()
            .format_caches
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(answer) = caches.image_format.get(&key) {
            return *answer;
        }
    }
    let answer = match next.get_physical_device_image_format_properties2 {
        Some(query) => {
            let mut properties = vk::ImageFormatProperties2::default();
            let query_info = vk::PhysicalDeviceImageFormatInfo2::default()
                .format(info.format)
                .ty(info.image_type)
                .tiling(info.tiling)
                .usage(usage)
                .flags(info.flags);
            let result = unsafe {
                query(
                    physical,
                    (&raw const query_info).cast(),
                    (&raw mut properties).cast(),
                )
            };
            result == vk::Result::SUCCESS
        }
        None => {
            let mut properties = vk::ImageFormatProperties::default();
            let result = unsafe {
                (next.get_physical_device_image_format_properties)(
                    physical,
                    info.format,
                    info.image_type,
                    info.tiling,
                    usage,
                    info.flags,
                    &mut properties,
                )
            };
            result == vk::Result::SUCCESS
        }
    };
    tables()
        .format_caches
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .image_format
        .insert(key, answer);
    answer
}

pub fn record_shader_group_handles_shared(
    pipeline: ObjectId,
    first: u32,
    groups: u32,
    data: Vec<u8>,
) {
    if !tables().capturing() {
        return;
    }
    tables().push_object_record_for(
        pipeline,
        Record::ShaderGroupHandles {
            pipeline,
            first,
            groups,
            data,
        },
    );
}

pub fn destroy_resource_shared(kind: ObjectKind, id: ObjectId) {
    if let Some(handle) = tables().handles().handle(id) {
        destroy_object_shared(kind, handle);
    }
}

pub fn register_instance_shared(instance: vk::Instance, next: InstanceNext, api_version: u32) {
    tables().registry_write().instances.insert(
        instance.as_raw() as usize,
        InstanceData { next, api_version },
    );
}

pub fn unregister_instance_shared(instance: vk::Instance) {
    tables()
        .registry_write()
        .instances
        .remove(&(instance.as_raw() as usize));
}

pub fn physical_device_index_shared(physical_device: vk::PhysicalDevice) -> u32 {
    let key = physical_device.as_raw() as usize;
    let mut registry = tables().registry_write();
    if let Some(data) = registry.physical_devices.get(&key) {
        return data.index;
    }
    let index = registry.physical_devices.len() as u32;
    registry
        .physical_devices
        .insert(key, PhysicalDeviceData::new(index));
    index
}

pub fn register_physical_devices_shared(
    instance: vk::Instance,
    devices: impl Iterator<Item = vk::PhysicalDevice>,
) {
    for device in devices {
        tables()
            .registry_write()
            .physical_device_instances
            .insert(device.as_raw() as usize, instance);
        physical_device_index_shared(device);
    }
}

pub fn update_physical_device_shared(
    physical_device: vk::PhysicalDevice,
    update: impl FnOnce(&mut PhysicalDeviceData) -> bool,
) {
    let key = physical_device.as_raw() as usize;
    let index = physical_device_index_shared(physical_device);
    let mut registry = tables().registry_write();
    let data = registry
        .physical_devices
        .entry(key)
        .or_insert_with(|| PhysicalDeviceData::new(index));
    let changed = update(data);
    let snapshot = changed.then(|| data.snapshot());
    drop(registry);
    if let Some(snapshot) = snapshot {
        tables().push_meta_record(Record::PhysicalDevice(snapshot));
    }
}

pub fn register_device_shared(device: vk::Device, data: DeviceData, info: DeviceInfo) {
    {
        let mut registry = tables().registry_write();
        let index = registry.device_sequence;
        registry.device_sequence = registry.device_sequence.saturating_add(1);
        let mut data = data;
        data.index = index;
        registry.devices.insert(device.as_raw() as usize, data);
        tables().push_meta_record(Record::Device(info));
    }
}

pub fn unregister_device_shared(device: vk::Device) {
    let handle = device.as_raw() as usize;
    let mut registry = tables().registry_write();
    let device_data = registry.devices.remove(&handle);
    let queues: Vec<Option<Arc<crate::timelines::QueueSync>>> = registry
        .queues
        .values()
        .filter(|data| data.device == handle)
        .map(|data| data.sync.clone())
        .collect();
    registry.queues.retain(|_, data| data.device != handle);
    drop(registry);
    if let Some(data) = device_data {
        for sync in queues.into_iter().flatten() {
            crate::timelines::detach(&data.ash, &sync);
        }
    }
}

pub fn device_queue_syncs(device: usize) -> Vec<(usize, Arc<crate::timelines::QueueSync>)> {
    tables()
        .registry_read()
        .queues
        .iter()
        .filter(|(_, data)| data.device == device)
        .filter_map(|(queue, data)| data.sync.as_ref().map(|sync| (*queue, Arc::clone(sync))))
        .collect()
}

pub fn instance_for_physical_device_shared(
    physical_device: vk::PhysicalDevice,
) -> Option<vk::Instance> {
    let registry = tables().registry_read();
    if let Some(instance) = registry
        .physical_device_instances
        .get(&(physical_device.as_raw() as usize))
    {
        return Some(*instance);
    }
    if registry.instances.len() != 1 {
        return None;
    }
    registry
        .instances
        .keys()
        .next()
        .map(|key| vk::Instance::from_raw(*key as u64))
}

pub fn pipeline_kind_shared(handle: usize) -> Option<ObjectKind> {
    let handles = tables().handles();
    if handles.contains(ObjectKind::GraphicsPipeline, handle) {
        return Some(ObjectKind::GraphicsPipeline);
    }
    if handles.contains(ObjectKind::ComputePipeline, handle) {
        return Some(ObjectKind::ComputePipeline);
    }
    if handles.contains(ObjectKind::RayTracingPipeline, handle) {
        return Some(ObjectKind::RayTracingPipeline);
    }
    None
}

pub fn probe_linear_image_shared(device: vk::Device, id: ObjectId) {
    let (linear, mip_levels, array_layers) = {
        let resources = tables().resources_read();
        match resources.get(&id) {
            Some(ResourceEntry::Image {
                linear,
                mip_levels,
                array_layers,
                ..
            }) => (*linear, *mip_levels, *array_layers),
            _ => return,
        }
    };
    if !linear {
        return;
    }
    let Some(handle) = tables().handles().handle(id) else {
        return;
    };
    probe_image_subresource_layout_shared(
        device,
        vk::Image::from_raw(handle as u64),
        mip_levels,
        array_layers,
    );
}

pub fn probe_image_subresource_layout_shared(
    device: vk::Device,
    image: vk::Image,
    mip_levels: u32,
    array_layers: u32,
) {
    let Some(id) = tables()
        .handles()
        .id(ObjectKind::Image, image.as_raw() as usize)
    else {
        return;
    };
    let Some(next) = device_next(device) else {
        return;
    };
    let Some(query) = next_function(
        next.get_image_subresource_layout,
        "vkGetImageSubresourceLayout",
    ) else {
        return;
    };
    let format = match tables().resources_read().get(&id) {
        Some(ResourceEntry::Image { pixel_format, .. }) => *pixel_format,
        _ => None,
    };
    let Some(format) = format else {
        return;
    };
    let aspects = ImageAspectSet::of(format);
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
    let aspect_flags = [
        (
            lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Color),
            aspects.color,
        ),
        (
            lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Depth),
            aspects.depth,
        ),
        (
            lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Stencil),
            aspects.stencil,
        ),
        (
            lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Plane0),
            aspects.planes[0],
        ),
        (
            lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Plane1),
            aspects.planes[1],
        ),
        (
            lampas_model::vulkan::layout::aspect_flag(lampas_image::ImageAspect::Plane2),
            aspects.planes[2],
        ),
    ];
    for (aspect, present) in aspect_flags {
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
    tables()
        .linear_memory
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(id, Arc::new(memory.clone()));
    if tables().capturing() {
        tables().push_object_record_for(id, Record::LinearImageMemory(memory));
    }
}

pub fn probe_sparse_image_shared(device: vk::Device, image: vk::Image) {
    let Some(id) = tables()
        .handles()
        .id(ObjectKind::Image, image.as_raw() as usize)
    else {
        return;
    };
    let Some(next) = device_next(device) else {
        return;
    };
    let (Some(requirements_of), Some(sparse_of)) = (
        next.get_image_memory_requirements,
        next.get_image_sparse_memory_requirements,
    ) else {
        warning_now(format!(
            "vk image #{id} is sparse but the driver below the layer exposes no sparse memory requirement entry point, so the capture cannot describe its blocks"
        ));
        return;
    };
    let mut requirements = vk::MemoryRequirements::default();
    unsafe { requirements_of(device, image, &mut requirements) };
    let mut count = 0u32;
    unsafe { sparse_of(device, image, &mut count, std::ptr::null_mut()) };
    if count == 0 {
        return;
    }
    let mut sparse = vec![vk::SparseImageMemoryRequirements::default(); count as usize];
    unsafe { sparse_of(device, image, &mut count, sparse.as_mut_ptr()) };
    sparse.truncate(count as usize);
    let mut aspects = Vec::with_capacity(sparse.len());
    for requirement in &sparse {
        let granularity = [
            requirement.format_properties.image_granularity.width,
            requirement.format_properties.image_granularity.height,
            requirement.format_properties.image_granularity.depth,
        ];
        if granularity.contains(&0) {
            warning_now(format!(
                "vk image #{id} reports a sparse granularity of {granularity:?}, which cannot describe a block grid"
            ));
            return;
        }
        aspects.push(lampas_model::vulkan::SparseImageAspect {
            aspect: requirement.format_properties.aspect_mask.as_raw(),
            granularity,
            flags: requirement.format_properties.flags.as_raw(),
            mip_tail_first_lod: requirement.image_mip_tail_first_lod,
            mip_tail_size: requirement.image_mip_tail_size,
            mip_tail_offset: requirement.image_mip_tail_offset,
            mip_tail_stride: requirement.image_mip_tail_stride,
        });
    }
    let block_bytes = requirements.alignment;
    if block_bytes == 0
        || aspects
            .iter()
            .any(|aspect| aspect.mip_tail_size % block_bytes != 0)
    {
        warning_now(format!(
            "vk image #{id} reports a sparse block of {block_bytes} bytes, which disagrees with its mip tail sizes"
        ));
        return;
    }
    let memory = lampas_model::vulkan::SparseImageMemory {
        image: id,
        block_bytes,
        aspects,
    };
    tables()
        .sparse_images
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(id, memory.clone());
    if tables().capturing() {
        tables().push_object_record_for(id, Record::SparseImageMemory(memory));
    }
}

pub fn probe_sparse_buffer_shared(device: vk::Device, buffer: vk::Buffer) {
    let Some(id) = tables()
        .handles()
        .id(ObjectKind::Buffer, buffer.as_raw() as usize)
    else {
        return;
    };
    let Some(next) = device_next(device) else {
        return;
    };
    let Some(query) = next.get_buffer_memory_requirements else {
        warning_now(format!(
            "vk buffer #{id} is sparse but the driver below the layer exposes no memory requirement entry point, so the capture cannot describe its pages"
        ));
        return;
    };
    let mut requirements = vk::MemoryRequirements::default();
    unsafe { query(device, buffer, &mut requirements) };
    let memory = lampas_model::vulkan::SparseBufferMemory {
        buffer: id,
        block_bytes: requirements.alignment,
    };
    tables()
        .sparse_buffers
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(id, memory);
    if tables().capturing() {
        tables().push_object_record_for(id, Record::SparseBufferMemory(memory));
    }
}

pub fn queue_data_of(queue: vk::Queue) -> Option<QueueData> {
    tables()
        .registry_read()
        .queues
        .get(&(queue.as_raw() as usize))
        .map(|data| QueueData {
            next: Arc::clone(&data.next),
            info: data.info,
            device: data.device,
            sync: data.sync.clone(),
        })
}

pub struct CommandBufferEpoch(std::sync::atomic::AtomicU64);

impl CommandBufferEpoch {
    pub fn new() -> Self {
        Self(std::sync::atomic::AtomicU64::new(0))
    }

    fn load(&self) -> u64 {
        self.0.load(std::sync::atomic::Ordering::Acquire)
    }

    pub fn invalidate(&self) {
        self.0.fetch_add(1, std::sync::atomic::Ordering::Release);
    }
}

struct CommandBufferCacheSlot {
    handle: usize,
    epoch: u64,
    cell: Option<Arc<CommandBufferEpoch>>,
    next: Option<Arc<DeviceNext>>,
    entry: Option<Option<Arc<Mutex<RecordingBuffer>>>>,
}

impl CommandBufferCacheSlot {
    const EMPTY: Self = Self {
        handle: usize::MAX,
        epoch: 0,
        cell: None,
        next: None,
        entry: None,
    };

    fn valid(&self, handle: usize) -> bool {
        self.handle == handle
            && self
                .cell
                .as_ref()
                .is_some_and(|cell| cell.load() == self.epoch)
    }
}

const COMMAND_BUFFER_CACHE_SLOTS: usize = 4;

thread_local! {
    static COMMAND_BUFFER_CACHE: std::cell::RefCell<
        [CommandBufferCacheSlot; COMMAND_BUFFER_CACHE_SLOTS],
    > = const {
        std::cell::RefCell::new([
            CommandBufferCacheSlot::EMPTY,
            CommandBufferCacheSlot::EMPTY,
            CommandBufferCacheSlot::EMPTY,
            CommandBufferCacheSlot::EMPTY,
        ])
    };
    static COMMAND_BUFFER_CACHE_CURSOR: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

type CommandBufferTableValue = (
    Arc<CommandBufferEpoch>,
    Arc<DeviceNext>,
    Option<Arc<Mutex<RecordingBuffer>>>,
);

fn command_buffer_table_value(handle: usize) -> Option<CommandBufferTableValue> {
    tables().command_buffers_read().get(&handle).map(|data| {
        (
            Arc::clone(&data.epoch),
            Arc::clone(&data.next),
            data.entry.clone(),
        )
    })
}

pub type RecordingEntry = Option<Arc<Mutex<RecordingBuffer>>>;

pub fn with_command_buffer<R>(
    command_buffer: vk::CommandBuffer,
    present: impl FnOnce(&Arc<DeviceNext>, &RecordingEntry) -> R,
    missing: impl FnOnce() -> R,
) -> R {
    enum Outcome<R> {
        Value(R),
        Missing,
    }
    let handle = command_buffer.as_raw() as usize;
    let outcome = COMMAND_BUFFER_CACHE.with(|cache| {
        let mut slots = cache.borrow_mut();
        for index in 0..COMMAND_BUFFER_CACHE_SLOTS {
            if slots[index].valid(handle) {
                let slot = &slots[index];
                if let (Some(next), Some(entry)) = (slot.next.as_ref(), slot.entry.as_ref()) {
                    return Outcome::Value(present(next, entry));
                }
            }
        }
        let Some((cell, next, entry)) = command_buffer_table_value(handle) else {
            return Outcome::Missing;
        };
        let index = match slots.iter().position(|slot| slot.handle == handle) {
            Some(index) => index,
            None => COMMAND_BUFFER_CACHE_CURSOR.with(|cursor| {
                let index = cursor.get();
                cursor.set((index + 1) % COMMAND_BUFFER_CACHE_SLOTS);
                index
            }),
        };
        {
            let slot = &mut slots[index];
            slot.handle = handle;
            slot.epoch = cell.load();
            slot.cell = Some(cell);
            slot.next = Some(next);
            slot.entry = Some(entry);
        }
        let slot = &slots[index];
        let (Some(next), Some(entry)) = (slot.next.as_ref(), slot.entry.as_ref()) else {
            return Outcome::Missing;
        };
        Outcome::Value(present(next, entry))
    });
    match outcome {
        Outcome::Value(value) => value,
        Outcome::Missing => missing(),
    }
}

pub fn command_buffer_next(command_buffer: vk::CommandBuffer) -> Option<Arc<DeviceNext>> {
    command_buffer_table_value(command_buffer.as_raw() as usize).map(|(_, next, _)| next)
}

pub fn queue_next(queue: vk::Queue) -> Option<Arc<DeviceNext>> {
    queue_data_of(queue).map(|data| data.next)
}

pub fn instance_for_physical_device(physical_device: vk::PhysicalDevice) -> Option<vk::Instance> {
    let layer = layer();
    let instance = layer.instance_for_physical_device(physical_device);
    drop(layer);
    instance
}

pub fn queue_timeline_sync(queue: vk::Queue) -> Option<(usize, Arc<crate::timelines::QueueSync>)> {
    let registry = tables().registry_read();
    let data = registry.queues.get(&(queue.as_raw() as usize))?;
    let sync = data.sync.as_ref().map(Arc::clone)?;
    let device = registry.devices.get(&data.device)?;
    device.sync.timeline().then_some((data.device, sync))
}

pub fn queue_timeline_active(queue: vk::Queue) -> bool {
    queue_timeline_sync(queue).is_some()
}

pub fn downgrade_device_sync(device: usize) {
    let registry = tables().registry_read();
    if let Some(data) = registry.devices.get(&device) {
        data.sync.downgrade();
    }
    warning_now(
        "content capture could not rewrite a submission for timeline ordering, so that device fell back to host-side drain synchronization".to_owned(),
    );
}

pub fn drain_activation(triggers: &BTreeSet<usize>) -> Vec<String> {
    let mut warnings = Vec::new();
    let devices: BTreeSet<usize> = {
        let registry = tables().registry_read();
        triggers
            .iter()
            .filter_map(|handle| registry.queues.get(handle).map(|data| data.device))
            .collect()
    };
    for device in devices {
        let entry = {
            let registry = tables().registry_read();
            let queue = registry
                .queues
                .iter()
                .find(|(_, data)| data.device == device)
                .map(|(handle, _)| vk::Queue::from_raw(*handle as u64));
            registry.devices.get(&device).and_then(|data| {
                queue.map(|queue| (Arc::clone(&data.ash), Arc::clone(&data.sync), queue))
            })
        };
        let Some((ash, sync, queue)) = entry else {
            continue;
        };
        if !sync.needs_drain() {
            continue;
        }
        let result = unsafe {
            let _call = crate::gate::driver().enter(queue);
            ash.device_wait_idle()
        };
        if result.is_err() {
            warnings.push(format!(
                "content capture could not drain vk device 0x{device:x} before its first snapshot: {result:?}"
            ));
        }
        sync.mark_drained();
    }
    warnings
}

pub fn note_dirty_queue(queue: vk::Queue) {
    dirty_queues()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(queue.as_raw() as usize);
}

fn dirty_queues() -> &'static Mutex<BTreeSet<usize>> {
    static DIRTY: OnceLock<Mutex<BTreeSet<usize>>> = OnceLock::new();
    DIRTY.get_or_init(|| Mutex::new(BTreeSet::new()))
}

pub fn clear_dirty_queues() {
    dirty_queues()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .clear();
}

pub fn take_drain_waits(
    triggers: &BTreeSet<usize>,
) -> Vec<(vk::Queue, crate::ffi::FnQueueWaitIdle)> {
    let mut pending = Vec::new();
    let registry = tables().registry_read();
    let mut dirty = dirty_queues()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    for handle in std::mem::take(&mut *dirty) {
        if triggers.contains(&handle) {
            dirty.insert(handle);
            continue;
        }
        let Some(data) = registry.queues.get(&handle) else {
            continue;
        };
        if let Some(wait) = data.next.queue_wait_idle {
            pending.push((vk::Queue::from_raw(handle as u64), wait));
        }
    }
    drop(dirty);
    if let Some(device) = triggers
        .iter()
        .filter_map(|handle| registry.queues.get(handle))
        .map(|data| data.device)
        .next()
    {
        for (handle, data) in registry.queues.iter() {
            if data.device != device || triggers.contains(handle) {
                continue;
            }
            let Some(wait) = data.next.queue_wait_idle else {
                continue;
            };
            pending.push((vk::Queue::from_raw(*handle as u64), wait));
        }
    }
    pending
}

pub fn settle_resources(ids: impl IntoIterator<Item = ObjectId>) {
    let targets: BTreeSet<ObjectId> = ids.into_iter().collect();
    if targets.is_empty() {
        return;
    }
    let controls = {
        let domain = crate::readback::readback();
        domain.read_controls(|flight| {
            flight
                .device_resources
                .iter()
                .any(|id| targets.contains(id))
        })
    };
    if controls.is_empty() {
        return;
    }
    for id in &targets {
        warning_now(format!(
            "object #{id} was destroyed while a content snapshot still referenced it, so the capture waited for those copies before releasing it"
        ));
    }
    let started = std::time::Instant::now();
    for control in controls {
        control.wait_signaled();
    }
    account_join(started.elapsed());
}

pub fn settle_handle(kind: ObjectKind, handle: usize) {
    if let Some(id) = object_of(kind, handle) {
        settle_resources([id]);
    }
}

fn bound_memory(id: ObjectId) -> Option<ObjectId> {
    match tables()
        .pending_read()
        .get(&id)
        .map(|entry| &entry.object)?
    {
        Object::Buffer(buffer) => buffer.memory.memory,
        Object::Image(image) => image.memory.memory,
        _ => None,
    }
}

pub fn binding_of(id: ObjectId) -> Option<(ObjectId, u64, u64)> {
    match tables()
        .pending_read()
        .get(&id)
        .map(|entry| &entry.object)?
    {
        Object::Buffer(buffer) => Some((
            buffer.memory.memory?,
            buffer.memory.offset,
            buffer.memory.size,
        )),
        Object::Image(image) => {
            Some((image.memory.memory?, image.memory.offset, image.memory.size))
        }
        _ => None,
    }
}

pub fn memory_flags(memory: ObjectId) -> Option<u32> {
    let object = {
        tables()
            .memory_objects
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&memory)
            .copied()?
    };
    let registry = tables().registry_read();
    let device = registry.devices.get(&object.device)?;
    let physical = registry
        .physical_devices
        .get(&(device.physical_device.as_raw() as usize))?;
    physical
        .memory_types
        .get(object.memory_type_index as usize)
        .map(|memory_type| memory_type.flags)
}

pub fn memory_cached(memory: ObjectId) -> Option<bool> {
    memory_flags(memory).map(|flags| {
        let properties = vk::MemoryPropertyFlags::from_raw(flags);
        properties.contains(vk::MemoryPropertyFlags::HOST_CACHED)
    })
}

pub fn reads_referencing_memory(memory: ObjectId) -> Vec<Arc<crate::executor::ReadControl>> {
    let domain = crate::readback::readback();
    domain.read_controls(|flight| {
        flight.memories.contains(&memory)
            || flight
                .device_resources
                .iter()
                .any(|id| bound_memory(*id) == Some(memory))
    })
}

pub fn settle_memory(handle: usize) {
    let memory = tables()
        .handles()
        .id(ObjectKind::Memory, handle)
        .or_else(|| {
            tables()
                .memory_objects
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .iter()
                .find(|(_, object)| object.handle == handle)
                .map(|(id, _)| *id)
        });
    let Some(memory) = memory else {
        return;
    };
    let controls = reads_referencing_memory(memory);
    if controls.is_empty() {
        return;
    }
    warning_now(format!(
        "memory 0x{handle:x} was freed while a content snapshot still referenced resources it backs, so the capture waited for those copies before releasing it"
    ));
    let started = std::time::Instant::now();
    for control in controls {
        control.wait_signaled();
    }
    account_join(started.elapsed());
}

pub fn object_id_or_none(kind: ObjectKind, handle: usize) -> ObjectId {
    object_id_of(kind, handle)
}

pub fn swapchain_image_of(swapchain: vk::SwapchainKHR, image_index: u32) -> Option<ObjectId> {
    tables()
        .swapchains
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&(swapchain.as_raw() as usize))
        .and_then(|entry| entry.1.get(image_index as usize).copied())
}

pub fn begin_submission() -> Option<crate::gate::Ticket> {
    let layer = layer();
    let gate = Arc::clone(&layer.gate);
    drop(layer);
    if !tables().capturing() {
        return None;
    }
    gate.enter()
}

pub fn complete_capture() {
    let gate = Arc::clone(&layer().gate);
    gate.close();
    gate.wait_idle();
    let (counters, contents) = {
        let started = std::time::Instant::now();
        let mut domain = crate::readback::readback();
        domain.join_content();
        account_join(started.elapsed());
        domain.release();
        (domain.counters(), domain.take_contents())
    };
    layer().complete(counters, contents);
    if std::env::var_os("LAMPAS_WRITER_STATS").is_some() {
        for memory in crate::writerproof::memories() {
            eprintln!("{}", crate::writerproof::memory_summary(memory));
        }
        eprintln!("{}", crate::writerproof::report());
    }
    crate::dirty::reset();
    crate::dedup::reset();
    crate::writerproof::reset();
    for data in tables().registry_read().devices.values() {
        data.sync.reset();
    }
}

pub fn detach_capture(
    layer: &mut Layer,
    contents: ChunkSpool,
) -> Result<Option<crate::io::CapturePayload>, lampas_format::Error> {
    let Some(path) = layer.request.as_ref().map(|request| request.path.clone()) else {
        layer.release_capture_state();
        return Ok(None);
    };
    let recordings: Vec<RecordingBuffer> = {
        let entries: Vec<Arc<Mutex<RecordingBuffer>>> =
            tables().recordings_write().values().cloned().collect();
        entries
            .iter()
            .map(|entry| {
                let mut buffer = crate::state::lock_recording(entry);
                let recording = buffer.recording;
                let stream =
                    std::mem::replace(&mut buffer.stream, ChunkSpool::new(&tables().spool));
                let block = std::mem::replace(
                    &mut buffer.block,
                    lampas_model::CommandBlockEncoder::new(recording),
                );
                RecordingBuffer {
                    recording,
                    id: buffer.id,
                    level: buffer.level,
                    begin: buffer.begin.clone(),
                    stream,
                    block,
                    sink: buffer.sink.clone(),
                    commands: buffer.commands,
                    state: RecordingState::new(ColorState::Absent),
                    submitted: buffer.submitted,
                    superseded: buffer.superseded,
                    referenced: buffer.referenced,
                    scan_cache: None,
                    query_mirror: BTreeMap::new(),
                }
            })
            .collect()
    };
    let objects = tables().merge_object_spools();
    let payload = crate::io::CapturePayload {
        path,
        spool: layer.spool.clone(),
        objects,
        contents,
        recordings,
        frames: std::mem::replace(&mut layer.frames, ChunkSpool::new(&layer.spool)),
    };
    layer.release_capture_state();
    Ok(Some(payload))
}

pub fn account_copy(bytes: u64, full: u64) {
    tables()
        .copy_bytes
        .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    tables()
        .copy_bytes_full
        .fetch_add(full, std::sync::atomic::Ordering::Relaxed);
}

pub fn account_stitch(bytes: u64) {
    tables()
        .stitch_bytes
        .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
}

pub fn copy_metering() -> (u64, u64) {
    let table = tables();
    (
        table.copy_bytes.load(std::sync::atomic::Ordering::Relaxed),
        table
            .copy_bytes_full
            .load(std::sync::atomic::Ordering::Relaxed),
    )
}

pub fn stitch_metering() -> u64 {
    tables()
        .stitch_bytes
        .load(std::sync::atomic::Ordering::Relaxed)
}

pub fn account_drain(elapsed: std::time::Duration) {
    tables().overhead_drain_nanos.fetch_add(
        elapsed.as_nanos().min(u128::from(u64::MAX)) as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

pub fn account_gate(elapsed: std::time::Duration) {
    tables().overhead_gate_nanos.fetch_add(
        elapsed.as_nanos().min(u128::from(u64::MAX)) as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

pub fn account_join(elapsed: std::time::Duration) {
    tables().overhead_join_nanos.fetch_add(
        elapsed.as_nanos().min(u128::from(u64::MAX)) as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

pub fn account_finalize(elapsed: std::time::Duration) {
    tables().overhead_finalize_nanos.fetch_add(
        elapsed.as_nanos().min(u128::from(u64::MAX)) as u64,
        std::sync::atomic::Ordering::Relaxed,
    );
}

pub fn overhead_segments() -> (u64, u64, u64, u64) {
    use std::sync::atomic::Ordering;
    let table = tables();
    (
        table.overhead_drain_nanos.load(Ordering::Relaxed),
        table.overhead_gate_nanos.load(Ordering::Relaxed),
        table.overhead_join_nanos.load(Ordering::Relaxed),
        table.overhead_finalize_nanos.load(Ordering::Relaxed),
    )
}

#[cfg(test)]
mod journal_tests {
    use super::JournalVec;

    #[test]
    fn sealed_snapshot_is_isolated_from_later_appends() {
        let mut journal: JournalVec<u32> = JournalVec::new();
        journal.push(1);
        journal.insert(2);
        let first = journal.seal();
        journal.push(3);
        let second = journal.seal();
        assert_eq!(first.iter().copied().collect::<Vec<_>>(), vec![1, 2]);
        assert_eq!(second.iter().copied().collect::<Vec<_>>(), vec![1, 2, 3]);
        assert_eq!(first.len(), 2);
        assert!(!first.is_empty());
        assert!(JournalVec::<u32>::new().seal().is_empty());
    }

    #[test]
    fn seal_compacts_many_chunks_without_changing_order() {
        let mut journal: JournalVec<u32> = JournalVec::new();
        for value in 0..200u32 {
            journal.push(value);
            journal.seal();
        }
        let snapshot = journal.seal();
        assert_eq!(snapshot.len(), 200);
        assert_eq!(
            snapshot.iter().copied().collect::<Vec<_>>(),
            (0..200u32).collect::<Vec<_>>()
        );
    }
}
