use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock, RwLock};

use ash::vk::{self, Handle};
use lampas_core::{ObjectAllocator, ObjectId, ObjectKind};
use lampas_format::{ChunkSpool, SpoolTarget};
use lampas_image::{ClearValue, PixelFormat};
use lampas_model::Record;
use lampas_model::vulkan::{
    AccelerationStructureBuild, Acquire, DescriptorBindingContent, DescriptorContent,
    DescriptorCounts, DescriptorKind, LinearImageMemory, MemoryBinding, MemoryHeap, MemoryType,
    Object, PhysicalDeviceInfo, QueryCalibration, QueryClock, QueryOrigin, QueryResult,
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
    pub entry: Option<Arc<Mutex<RecordingBuffer>>>,
    pub next: Arc<DeviceNext>,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryOwnerKind {
    Buffer,
    Image,
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryOwner {
    pub resource: ObjectId,
    pub kind: MemoryOwnerKind,
    pub offset: u64,
    pub size: Option<u64>,
}

impl MemoryOwner {
    pub fn end(&self, allocation: u64) -> u64 {
        self.size
            .map(|size| self.offset.saturating_add(size))
            .unwrap_or(allocation)
    }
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

pub struct RecordingBuffer {
    pub recording: u32,
    pub id: ObjectId,
    pub level: u32,
    pub begin: RecordingBegin,
    pub stream: ChunkSpool,
    pub block: lampas_model::CommandBlockEncoder,
    pub sink: crate::blockpipe::BlockSink,
    pub commands: u32,
    pub updates: Vec<RecordingUpdate>,
    pub resources: Vec<ObjectId>,
    pub passes: Vec<(ObjectId, ObjectId, Vec<ObjectId>)>,
    pub colors: ColorState,
    pub children: BTreeSet<u32>,
    pub descriptor_sets: BTreeSet<ObjectId>,
    pub descriptor_buffers: BTreeSet<(ObjectId, u64, ObjectId)>,
    pub queries: BTreeMap<ObjectId, BTreeSet<u32>>,
    pub indirect2: Vec<(u32, lampas_model::vulkan::BufferSlice)>,
    pub range_arrays: Vec<(lampas_core::ObjectId, u64, u64)>,
    pub transfer_writes: Vec<(ObjectId, u64, u64)>,
    pub shader_writes: bool,
    pub submitted: bool,
}

impl RecordingBuffer {
    pub fn push_command(
        &mut self,
        command: &lampas_model::vulkan::Command,
    ) -> Result<(), lampas_format::Error> {
        if self.block.commands() > 0 && self.block.bytes() >= crate::io::BLOCK_TARGET_BYTES {
            self.seal()?;
        }
        self.block
            .push(command)
            .expect("lampas command encoding must succeed");
        self.commands = self.commands.saturating_add(1);
        Ok(())
    }

    pub fn seal(&mut self) -> Result<(), lampas_format::Error> {
        self.sink.drain(&mut self.stream);
        if self.block.commands() == 0 {
            return Ok(());
        }
        let block = std::mem::replace(
            &mut self.block,
            lampas_model::CommandBlockEncoder::new(self.recording),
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

pub struct DescriptorWriteTable {
    pub writes: BTreeMap<(ObjectId, u64), DescriptorWrite>,
    pub generation: u64,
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
    pub active: std::sync::atomic::AtomicBool,
    pub finished: std::sync::atomic::AtomicBool,
    pub recording_sequence: std::sync::atomic::AtomicU32,
    pub overhead_record_commands: std::sync::atomic::AtomicU64,
    pub overhead_record_nanos: std::sync::atomic::AtomicU64,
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
}

impl Tables {
    fn new(spool: SpoolTarget, active: bool) -> Self {
        let object_spools =
            std::array::from_fn(|_| Mutex::new(lampas_format::ChunkSpool::new(&spool)));
        Self {
            spool,
            active: std::sync::atomic::AtomicBool::new(active),
            finished: std::sync::atomic::AtomicBool::new(false),
            recording_sequence: std::sync::atomic::AtomicU32::new(0),
            overhead_record_commands: std::sync::atomic::AtomicU64::new(0),
            overhead_record_nanos: std::sync::atomic::AtomicU64::new(0),
            queue_sequence: std::sync::atomic::AtomicU32::new(0),
            handles: HandleTable::new(),
            referenced: ReferencedSet::new(),
            pending: RwLock::new(BTreeMap::new()),
            resources: RwLock::new(HashMap::new()),
            descriptor_sets: RwLock::new(BTreeMap::new()),
            descriptor_writes: RwLock::new(DescriptorWriteTable {
                writes: BTreeMap::new(),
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
        self.active.load(std::sync::atomic::Ordering::Acquire)
            && !self.finished.load(std::sync::atomic::Ordering::Acquire)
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
        (entry.name.clone(), entry.object.clone())
    };
    tables().push_object_record_for(
        id,
        Record::ObjectCreated {
            id,
            name: snapshot.0,
            object: Box::new(snapshot.1),
        },
    );
}

pub fn register_object_shared(
    kind: ObjectKind,
    handle: usize,
    object: Object,
    entry: ResourceEntry,
) -> ObjectId {
    let id = allocate_object_id(kind, handle);
    tables().pending_write().insert(
        id,
        PendingObject {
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

pub fn descriptor_bindings_shared(set: ObjectId) -> Option<Vec<DescriptorBindingContent>> {
    tables()
        .descriptor_sets
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&set)
        .map(|state| state.bindings.clone())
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
    let mut table = tables()
        .descriptor_writes
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    table.writes.insert(
        (memory, offset),
        DescriptorWrite {
            size,
            kind,
            content,
        },
    );
    table.generation = table.generation.saturating_add(1);
}

pub fn destroy_command_pool_shared(pool: usize) {
    let command_buffers: Vec<usize> = tables()
        .command_buffers_read()
        .iter()
        .filter(|(_, data)| data.pool == pool)
        .map(|(handle, _)| *handle)
        .collect();
    for handle in command_buffers {
        {
            let mut write = tables().command_buffers_write();
            write.remove(&handle);
            invalidate_command_buffer(handle);
        }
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
    let info = QueueInfo { id, family, index };
    registry
        .queues
        .insert(queue.as_raw() as usize, QueueData { next, info, device });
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

pub fn bind_memory_shared(id: ObjectId, memory: ObjectId, offset: u64) {
    let binding = MemoryBinding {
        memory: Some(memory),
        offset,
    };
    update_object_shared(id, |object| object.set_memory(binding));
    write_object_shared(id);
    register_memory_owner(id, memory, offset);
    if tables().capturing() {
        tables().push_object_record_for(id, Record::ObjectMemory { id, binding });
    }
}

fn register_memory_owner(id: ObjectId, memory: ObjectId, offset: u64) {
    let (kind, size) = match tables().resources_read().get(&id) {
        Some(ResourceEntry::Buffer { size, .. }) => (MemoryOwnerKind::Buffer, Some(*size)),
        Some(ResourceEntry::Image { .. }) => (MemoryOwnerKind::Image, None),
        _ => return,
    };
    tables()
        .memory_owners_write()
        .entry(memory)
        .or_default()
        .push(MemoryOwner {
            resource: id,
            kind,
            offset,
            size,
        });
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
                bindings: Vec::new(),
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
) {
    if pointer.is_null() {
        return;
    }
    let clamped = allocation_size(vk::DeviceMemory::from_raw(memory.as_raw()))
        .map(|total| size.min(total.saturating_sub(offset)))
        .unwrap_or(size);
    let mut table = tables().memory_maps_write();
    if let Some(count) = table.memory_map_counts.get_mut(&(memory.as_raw() as usize)) {
        *count = count.saturating_add(1);
        return;
    }
    table.memory_maps.insert(
        memory.as_raw() as usize,
        crate::memory::Mapping {
            memory,
            offset,
            size: clamped,
            pointer: pointer as usize,
        },
    );
    table
        .mapping_starts
        .insert(pointer as usize, memory.as_raw() as usize);
    table.memory_map_counts.insert(memory.as_raw() as usize, 1);
}

pub fn forget_memory_map(memory: vk::DeviceMemory) {
    let key = memory.as_raw() as usize;
    let mut table = tables().memory_maps_write();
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
    let writes: Vec<((ObjectId, u64), DescriptorWrite)> = {
        let table = tables()
            .descriptor_writes
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        table
            .writes
            .range((memory, 0)..=(memory, u64::MAX))
            .map(|(key, write)| (*key, write.clone()))
            .collect()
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
    pub contents: ChunkSpool,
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
    pub readback: HashMap<(usize, u32), crate::readback::Pool>,
    pub executor: Option<crate::executor::Executor>,
    pub gate: Arc<crate::gate::Gate>,
    pub content_sequence: u64,
    pub discarded: BTreeSet<u64>,
    pub dirty_queues: BTreeSet<usize>,
    pub sparse_seed_done: bool,
    pub host_versions: HashMap<ObjectId, Vec<u8>>,
    pub indirect2_declared: BTreeSet<(u32, u32)>,
    pub indirect_blocked: BTreeSet<u32>,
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
            contents: ChunkSpool::new(&spool),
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
            readback: HashMap::new(),
            executor: None,
            gate: Arc::new(crate::gate::Gate::default()),
            content_sequence: 0,
            discarded: BTreeSet::new(),
            dirty_queues: BTreeSet::new(),
            sparse_seed_done: false,
            host_versions: HashMap::new(),
            indirect2_declared: BTreeSet::new(),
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
        for request in &job.queries {
            let device = tables()
                .registry_read()
                .devices
                .get(&request.device())
                .map(|data| Arc::clone(&data.ash));
            let Some(device) = device else {
                self.warning(format!(
                    "query pool #{} belongs to a vk device that is gone, so its results were not read at the frame boundary",
                    request.pool().raw()
                ));
                continue;
            };
            let sequence = self.reserve_sequence();
            match crate::query::read(&device, request, job.frame_index, sequence) {
                Ok(result) => self.record(Record::QueryResult(result)),
                Err(message) => self.warning(message),
            }
        }
        let stage = job.stage;
        let mut pending = crate::readback::Pending::new(stage, job.frame_index, &self.spool);
        let mut messages = job.warnings;
        messages.extend(warnings);
        let memory_maps = tables().memory_maps_read().memory_maps.clone();
        for snapshot in &job.snapshots {
            let key = (snapshot.device.as_raw() as usize, snapshot.family);
            loop {
                let busy = self
                    .readback
                    .values()
                    .map(crate::readback::Pool::busy_bytes)
                    .fold(0u64, u64::saturating_add);
                let Self { readback, .. } = self;
                let pool = readback.entry(key).or_default();
                match snapshot.stage(
                    pool,
                    &memory_maps,
                    stage,
                    job.frame_index,
                    &mut messages,
                    busy,
                ) {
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
                            let Self { readback, .. } = self;
                            let pool = readback.entry(key).or_default();
                            let crate::readback::Staged::Ready(staged) = snapshot.stage(
                                pool,
                                &memory_maps,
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

    pub fn drain_queues(
        &mut self,
        triggers: &BTreeSet<usize>,
    ) -> Vec<(vk::Queue, crate::ffi::FnQueueWaitIdle)> {
        let mut pending = Vec::new();
        let registry = tables().registry_read();
        for handle in std::mem::take(&mut self.dirty_queues) {
            if triggers.contains(&handle) {
                self.dirty_queues.insert(handle);
                continue;
            }
            let Some(data) = registry.queues.get(&handle) else {
                continue;
            };
            if let Some(wait) = data.next.queue_wait_idle {
                pending.push((vk::Queue::from_raw(handle as u64), wait));
            }
        }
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
        let id = object_of(kind, handle);
        if let Some(id) = id {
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
        let Some(memory) = tables().handles().id(ObjectKind::Memory, handle) else {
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
        let registry = tables().registry_read();
        for ((device, _), pool) in std::mem::take(&mut self.readback) {
            if let Some(data) = registry.devices.get(&device) {
                pool.destroy(&data.ash);
            }
        }
        drop(registry);
        self.executor = None;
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

    pub fn queue_info(&self, queue: vk::Queue) -> Option<QueueInfo> {
        tables()
            .registry_read()
            .queues
            .get(&(queue.as_raw() as usize))
            .map(|data| data.info)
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
        kind: ObjectKind,
        handle: usize,
        object: Object,
        entry: ResourceEntry,
    ) -> ObjectId {
        register_object_shared(kind, handle, object, entry)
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
        {
            let mut write = tables().command_buffers_write();
            let mut invalidated = Vec::new();
            for (handle, data) in write.iter_mut() {
                if data.pool == pool {
                    data.recording = 0;
                    data.entry = None;
                    invalidated.push(*handle);
                }
            }
            for handle in invalidated {
                invalidate_command_buffer(handle);
            }
        }
        self.retain_recordings();
    }

    pub fn retain_recordings(&mut self) {
        let mut keep: BTreeSet<u32> = BTreeSet::new();
        for data in tables().command_buffers_read().values() {
            if data.recording != 0 {
                keep.insert(data.recording);
            }
        }
        keep.extend(self.frame_recordings.iter().copied());
        keep.extend(self.last_frame_recordings.iter().copied());
        keep.extend(self.submitted_recordings.iter().copied());
        keep.extend(self.last_submitted_recordings.iter().copied());
        let mut pending: Vec<u32> = keep.iter().copied().collect();
        {
            let recordings = tables().recordings_read();
            while let Some(recording) = pending.pop() {
                let children: Vec<u32> = recordings
                    .get(&recording)
                    .map(|entry| {
                        crate::state::lock_recording(entry)
                            .children
                            .iter()
                            .copied()
                            .collect()
                    })
                    .unwrap_or_default();
                for child in children {
                    if keep.insert(child) {
                        pending.push(child);
                    }
                }
            }
        }
        tables()
            .recordings_write()
            .retain(|recording, _| keep.contains(recording));
        self.submitted_recordings
            .retain(|recording| keep.contains(recording));
    }

    pub fn destroy_command_pool(&mut self, pool: usize) {
        let command_buffers: Vec<usize> = tables()
            .command_buffers_read()
            .iter()
            .filter(|(_, data)| data.pool == pool)
            .map(|(handle, _)| *handle)
            .collect();
        for handle in command_buffers {
            {
                let mut write = tables().command_buffers_write();
                write.remove(&handle);
                invalidate_command_buffer(handle);
            }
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

    pub fn descriptor_bindings(&self, set: ObjectId) -> Option<Vec<DescriptorBindingContent>> {
        tables()
            .descriptor_sets
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(&set)
            .map(|state| state.bindings.clone())
    }

    pub fn snapshot_descriptor_sets(&mut self, sets: &BTreeSet<ObjectId>) -> u64 {
        if !self.capturing() {
            return self.descriptor_sequence;
        }
        for set in sets {
            if set.is_none() {
                continue;
            }
            let snapshot = {
                let descriptor_sets = tables()
                    .descriptor_sets
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                let Some(state) = descriptor_sets.get(set) else {
                    continue;
                };
                (state.generation, state.bindings.clone())
            };
            let generation = snapshot.0;
            {
                let sequences = tables()
                    .descriptor_sequences
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if sequences.contains_key(&(*set, generation)) {
                    continue;
                }
            }
            self.descriptor_sequence = self
                .descriptor_sequence
                .checked_add(1)
                .expect("lampas descriptor snapshot ids exhausted");
            let sequence = self.descriptor_sequence;
            tables()
                .descriptor_sequences
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert((*set, generation), sequence);
            self.record(Record::DescriptorSetSnapshot {
                set: *set,
                sequence,
                bindings: snapshot.1,
            });
        }
        self.descriptor_sequence
    }

    pub fn snapshot_descriptors_for(&mut self, recordings: &BTreeSet<u32>) -> u64 {
        if !self.capturing() {
            return self.descriptor_sequence;
        }
        let sets: BTreeSet<ObjectId> = referenced_sets(recordings);
        self.snapshot_descriptor_sets(&sets)
    }

    pub fn reachable_recordings(&self, root: u32) -> BTreeSet<u32> {
        let mut reachable = BTreeSet::new();
        let mut pending = vec![root];
        let table = tables().recordings_read();
        while let Some(recording) = pending.pop() {
            if !reachable.insert(recording) {
                continue;
            }
            if let Some(entry) = table.get(&recording) {
                let children: Vec<u32> = crate::state::lock_recording(entry)
                    .children
                    .iter()
                    .copied()
                    .collect();
                pending.extend(children);
            }
        }
        reachable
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

    pub fn resolve_descriptor_buffer_set(
        &self,
        buffer: ObjectId,
        offset: u64,
        layout: ObjectId,
    ) -> Result<DescriptorBufferSetResolve, String> {
        resolve_descriptor_buffer_set_shared(buffer, offset, layout)
    }

    pub fn descriptor_write_generation(&self) -> u64 {
        tables()
            .descriptor_writes
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .generation
    }

    pub fn snapshot_descriptor_buffers_for(&mut self, recordings: &BTreeSet<u32>) -> u64 {
        if !self.capturing() {
            return self.descriptor_sequence;
        }
        for (buffer, offset, layout) in referenced_descriptor_buffers(recordings) {
            if let Some((generation, _)) = self
                .descriptor_buffer_sequences
                .get(&(buffer, offset, layout))
                && *generation == descriptor_write_generation()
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
                (descriptor_write_generation(), sequence),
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

pub fn object_of(kind: ObjectKind, handle: usize) -> Option<ObjectId> {
    tables().handles().id(kind, handle)
}

pub fn reachable_recordings(root: u32) -> BTreeSet<u32> {
    let mut reachable = BTreeSet::new();
    let mut pending = vec![root];
    let table = tables().recordings_read();
    while let Some(recording) = pending.pop() {
        if !reachable.insert(recording) {
            continue;
        }
        if let Some(entry) = table.get(&recording) {
            let children: Vec<u32> = lock_recording(entry).children.iter().copied().collect();
            pending.extend(children);
        }
    }
    reachable
}

pub fn referenced_sets(recordings: &BTreeSet<u32>) -> BTreeSet<ObjectId> {
    let mut sets = BTreeSet::new();
    let table = tables().recordings_read();
    for recording in recordings {
        if let Some(entry) = table.get(recording) {
            let referenced: Vec<ObjectId> = lock_recording(entry)
                .descriptor_sets
                .iter()
                .copied()
                .collect();
            sets.extend(referenced);
        }
    }
    sets
}

pub fn referenced_descriptor_buffers(
    recordings: &BTreeSet<u32>,
) -> BTreeSet<(ObjectId, u64, ObjectId)> {
    let mut entries = BTreeSet::new();
    let table = tables().recordings_read();
    for recording in recordings {
        if let Some(entry) = table.get(recording) {
            let referenced: Vec<(ObjectId, u64, ObjectId)> = lock_recording(entry)
                .descriptor_buffers
                .iter()
                .copied()
                .collect();
            entries.extend(referenced);
        }
    }
    entries
}

pub fn descriptor_bindings(set: ObjectId) -> Option<Vec<DescriptorBindingContent>> {
    tables()
        .descriptor_sets
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(&set)
        .map(|state| state.bindings.clone())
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

pub fn register_device_shared(device: vk::Device, data: DeviceData) {
    tables()
        .registry_write()
        .devices
        .insert(device.as_raw() as usize, data);
}

pub fn unregister_device_shared(device: vk::Device) {
    let handle = device.as_raw() as usize;
    let mut registry = tables().registry_write();
    registry.devices.remove(&handle);
    registry.queues.retain(|_, data| data.device != handle);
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
        })
}

pub fn command_buffer_next(command_buffer: vk::CommandBuffer) -> Option<Arc<DeviceNext>> {
    let handle = command_buffer.as_raw() as usize;
    let hit = COMMAND_BUFFER_CACHE.with(|cache| {
        let slot = cache.borrow();
        if slot.1 == handle && slot.0 == command_buffer_epoch(handle) {
            slot.2.as_ref().map(|(next, _)| Arc::clone(next))
        } else {
            None
        }
    });
    if hit.is_some() {
        return hit;
    }
    command_buffer_fill(command_buffer).map(|(next, _)| next)
}

type CommandBufferCacheValue = (Arc<DeviceNext>, Option<Arc<Mutex<RecordingBuffer>>>);

thread_local! {
    static COMMAND_BUFFER_CACHE: std::cell::RefCell<(u64, usize, Option<CommandBufferCacheValue>)> =
        const { std::cell::RefCell::new((u64::MAX, 0, None)) };
}

const COMMAND_BUFFER_EPOCH_SHARDS: usize = 256;

#[repr(align(64))]
struct EpochShard(std::sync::atomic::AtomicU64);

fn epoch_shards() -> &'static [EpochShard; COMMAND_BUFFER_EPOCH_SHARDS] {
    static SHARDS: [EpochShard; COMMAND_BUFFER_EPOCH_SHARDS] =
        [const { EpochShard(std::sync::atomic::AtomicU64::new(0)) }; COMMAND_BUFFER_EPOCH_SHARDS];
    &SHARDS
}

fn epoch_shard_of(handle: usize) -> &'static EpochShard {
    &epoch_shards()[(handle >> 4) % COMMAND_BUFFER_EPOCH_SHARDS]
}

fn command_buffer_epoch(handle: usize) -> u64 {
    epoch_shard_of(handle)
        .0
        .load(std::sync::atomic::Ordering::Acquire)
}

pub fn invalidate_command_buffer(handle: usize) {
    epoch_shard_of(handle)
        .0
        .fetch_add(1, std::sync::atomic::Ordering::Release);
}

pub fn command_buffer_entry(
    command_buffer: vk::CommandBuffer,
) -> Option<Option<Arc<Mutex<RecordingBuffer>>>> {
    let handle = command_buffer.as_raw() as usize;
    let hit = COMMAND_BUFFER_CACHE.with(|cache| {
        let slot = cache.borrow();
        if slot.1 == handle && slot.0 == command_buffer_epoch(handle) {
            slot.2.as_ref().map(|(_, entry)| entry.clone())
        } else {
            None
        }
    });
    if hit.is_some() {
        return hit;
    }
    command_buffer_fill(command_buffer).map(|(_, entry)| entry)
}

fn command_buffer_fill(command_buffer: vk::CommandBuffer) -> Option<CommandBufferCacheValue> {
    let handle = command_buffer.as_raw() as usize;
    let epoch = command_buffer_epoch(handle);
    let value = tables()
        .command_buffers_read()
        .get(&handle)
        .map(|data| (Arc::clone(&data.next), data.entry.clone()));
    COMMAND_BUFFER_CACHE.with(|cache| {
        let mut slot = cache.borrow_mut();
        slot.0 = epoch;
        slot.1 = handle;
        slot.2 = value.clone();
    });
    value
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

pub fn complete_capture() {
    let gate = Arc::clone(&layer().gate);
    gate.close();
    gate.wait_idle();
    layer().complete();
}

pub fn detach_capture(
    layer: &mut Layer,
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
                    updates: Vec::new(),
                    resources: Vec::new(),
                    passes: Vec::new(),
                    colors: ColorState::Absent,
                    children: BTreeSet::new(),
                    descriptor_sets: BTreeSet::new(),
                    descriptor_buffers: BTreeSet::new(),
                    queries: BTreeMap::new(),
                    indirect2: Vec::new(),
                    range_arrays: Vec::new(),
                    transfer_writes: Vec::new(),
                    shader_writes: false,
                    submitted: buffer.submitted,
                }
            })
            .collect()
    };
    let objects = tables().merge_object_spools();
    let payload = crate::io::CapturePayload {
        path,
        spool: layer.spool.clone(),
        objects,
        contents: std::mem::replace(&mut layer.contents, ChunkSpool::new(&layer.spool)),
        recordings,
        frames: std::mem::replace(&mut layer.frames, ChunkSpool::new(&layer.spool)),
    };
    layer.release_capture_state();
    Ok(Some(payload))
}
