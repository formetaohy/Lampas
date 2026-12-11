use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use lampas_core::{GraphicsApi, ObjectId};
use lampas_format::{CaptureReader, Verification};
use lampas_model::Record;
use lampas_model::vulkan::{
    AccelerationStructureBuild, Acquire, CaptureInfo, Content, ContentSnapshot, ContentStage,
    DescriptorBinding, DescriptorBindingContent, DescriptorContent, DescriptorSetContent,
    DeviceInfo, HostEvent, InstanceInfo, LayoutRange, MemoryBinding, Object, PhysicalDeviceInfo,
    Present, QueueInfo, Recording, RecordingBegin, Submission,
};
use thiserror::Error;

use crate::stream::CommandRunEntry;

#[derive(Debug, Error)]
pub enum Error {
    #[error("capture: {0}")]
    Capture(#[from] lampas_format::Error),
    #[error("record: {0}")]
    Model(#[from] lampas_model::Error),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("record {chunk}: {source}")]
    Record {
        chunk: lampas_format::ChunkId,
        source: lampas_model::Error,
    },
    #[error("binary: {0}")]
    Binary(#[from] lampas_core::binary::Error),
    #[error("record type {chunk} is not part of this build's capture model")]
    UnknownRecord { chunk: lampas_format::ChunkId },
    #[error(
        "the frame expands past {limit} executed commands; recording {recording} stopped at command {ordinal}, so the frame was not built"
    )]
    CommandBudget {
        recording: u32,
        ordinal: u32,
        limit: u32,
    },
    #[error("recording {recording} command stream ended before its indexed command count")]
    StreamTruncated { recording: u32 },
    #[error("recording {recording} command stream carries unexpected chunk {chunk}")]
    StreamOrder {
        recording: u32,
        chunk: lampas_format::ChunkId,
    },
    #[error("command stream for recording {expected} carries commands of recording {found}")]
    StreamRecording { expected: u32, found: u32 },
    #[error("recording {recording} command block count exceeds the indexed commands")]
    StreamCount { recording: u32 },
    #[error("recording {recording} has no command index entry")]
    MissingRun { recording: u32 },
    #[error(
        "buffer {buffer} span at offset {offset} plus {size} bytes exceeds its {capacity} captured bytes"
    )]
    BufferSpanOutOfRange {
        buffer: ObjectId,
        offset: u64,
        size: u64,
        capacity: u64,
    },
    #[error("recording {recording} was executed but the capture holds no command stream for it")]
    MissingRecording { recording: u32 },
    #[error("recording {recording} executes itself recursively")]
    RecursiveRecording { recording: u32 },
    #[error("execution nesting reached {depth} recordings, past the supported depth")]
    ExecutionDepth { depth: u32 },
    #[error("descriptor set {set} layout is missing from the capture")]
    MissingDescriptorLayout { set: ObjectId },
    #[error("descriptor set {set} binding {binding} is not a declared dynamic binding")]
    UndeclaredDynamicBinding { set: ObjectId, binding: u32 },
    #[error(
        "descriptor set {set} binding {binding} array index {array_index} exceeds its declared count {count}"
    )]
    DynamicOffsetOutOfRange {
        set: ObjectId,
        binding: u32,
        array_index: u32,
        count: u32,
    },
    #[error(
        "descriptor binding carries {actual} dynamic offsets for {expected} declared dynamic descriptors"
    )]
    DynamicCountMismatch { expected: usize, actual: usize },
    #[error("descriptor offset {offset} plus dynamic offset {addition} overflows")]
    OffsetOverflow { offset: u64, addition: u64 },
    #[error("descriptor set slot {first_set} plus position {position} overflows")]
    DescriptorSlotOutOfRange { first_set: u32, position: u32 },
}

#[derive(Clone, Debug, Default)]
pub struct ResourceContent {
    pub start: Option<ContentSnapshot>,
    pub end: Option<ContentSnapshot>,
}

pub struct LossyContent {
    pub resource: ObjectId,
    pub stage: ContentStage,
    pub source_samples: u32,
    pub samples: lampas_model::vulkan::ContentSamples,
}

#[derive(Clone, Copy, Debug)]
pub struct ContentSummary {
    pub bytes: u64,
    pub source_samples: u32,
    pub samples: lampas_model::vulkan::ContentSamples,
}

impl ContentSummary {
    pub fn lossy(&self) -> bool {
        self.samples.stored_samples() < self.source_samples
    }
}

impl ResourceContent {
    pub fn at(&self, stage: ContentStage) -> Option<&ContentSnapshot> {
        match stage {
            ContentStage::Start => self.start.as_ref(),
            ContentStage::End => self.end.as_ref(),
        }
    }

    pub fn preferred(&self) -> Option<&ContentSnapshot> {
        self.end.as_ref().or(self.start.as_ref())
    }

    pub fn insert(&mut self, snapshot: ContentSnapshot) {
        match snapshot.stage {
            ContentStage::Start => self.start = Some(snapshot),
            ContentStage::End => self.end = Some(snapshot),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ObjectEntry {
    pub id: ObjectId,
    pub device: Option<u32>,
    pub name: String,
    pub object: Object,
    pub bindings: Vec<DescriptorBindingContent>,
    pub binding_sequence: u64,
    pub destroyed: bool,
}

#[derive(Clone, Debug)]
pub struct RecordingInfo {
    pub buffer: ObjectId,
    pub level: u32,
    pub begin: RecordingBegin,
}

#[derive(Clone, Debug, Default)]
pub struct ObjectTable {
    entries: BTreeMap<ObjectId, ObjectEntry>,
}

impl ObjectTable {
    pub fn get(&self, id: ObjectId) -> Option<&ObjectEntry> {
        self.entries.get(&id)
    }

    pub fn name_of(&self, id: ObjectId) -> Option<&str> {
        self.entries
            .get(&id)
            .map(|entry| entry.name.as_str())
            .filter(|name| !name.is_empty())
    }

    pub fn insert(&mut self, id: ObjectId, device: Option<u32>, name: String, object: Object) {
        self.entries.insert(
            id,
            ObjectEntry {
                id,
                device,
                name,
                object,
                bindings: Vec::new(),
                binding_sequence: 0,
                destroyed: false,
            },
        );
    }

    pub fn mark_destroyed(&mut self, id: ObjectId) {
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.destroyed = true;
        }
    }

    pub fn rename(&mut self, id: ObjectId, name: String) {
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.name = name;
        }
    }

    pub fn set_memory(&mut self, id: ObjectId, binding: MemoryBinding) {
        if let Some(entry) = self.entries.get_mut(&id) {
            entry.object.set_memory(binding);
        }
    }

    pub fn apply_descriptor_snapshot(
        &mut self,
        id: ObjectId,
        sequence: u64,
        bindings: &[DescriptorBindingContent],
    ) {
        let Some(entry) = self.entries.get_mut(&id) else {
            return;
        };
        if entry.binding_sequence > sequence {
            return;
        }
        entry.binding_sequence = sequence;
        entry.bindings = bindings.to_vec();
    }

    pub fn iter(&self) -> impl Iterator<Item = &ObjectEntry> {
        self.entries.values()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn descriptor_content(&self, id: ObjectId) -> Option<&[DescriptorBindingContent]> {
        self.entries.get(&id).map(|entry| entry.bindings.as_slice())
    }

    pub fn count_of(&self, kind: lampas_core::ObjectKind) -> usize {
        self.entries
            .values()
            .filter(|entry| entry.object.kind() == kind)
            .count()
    }
}

#[derive(Clone, Debug)]
pub enum FrameOp {
    Submit(Submission),
    Acquire(Acquire),
    Present(Present),
    HostEvent(HostEvent),
    EventStates(lampas_model::vulkan::EventStates),
    HostImage(lampas_model::vulkan::HostImageEvent),
    HostWrite(lampas_model::vulkan::HostWrite),
    QueryPoolReset(lampas_model::vulkan::QueryPoolReset),
    SparseBind(lampas_model::vulkan::SparseBind),
}

impl FrameOp {
    pub fn sequence(&self) -> u64 {
        match self {
            Self::Submit(submission) => submission.sequence,
            Self::Acquire(acquire) => acquire.sequence,
            Self::Present(present) => present.sequence,
            Self::HostEvent(event) => event.sequence,
            Self::EventStates(states) => states.sequence,
            Self::HostImage(event) => event.sequence,
            Self::HostWrite(write) => write.sequence,
            Self::QueryPoolReset(reset) => reset.sequence,
            Self::SparseBind(bind) => bind.sequence,
        }
    }

    pub fn frame_index(&self) -> u32 {
        match self {
            Self::Submit(submission) => submission.frame_index,
            Self::Acquire(acquire) => acquire.frame_index,
            Self::Present(present) => present.frame_index,
            Self::HostEvent(event) => event.frame_index,
            Self::EventStates(states) => states.frame_index,
            Self::HostImage(event) => event.frame_index,
            Self::HostWrite(write) => write.frame_index,
            Self::QueryPoolReset(reset) => reset.frame_index,
            Self::SparseBind(bind) => bind.frame_index,
        }
    }
}
#[derive(Clone, Debug)]
pub struct Capture {
    pub api: GraphicsApi,
    pub info: Option<CaptureInfo>,
    pub instance: Option<InstanceInfo>,
    pub physical_devices: Vec<PhysicalDeviceInfo>,
    pub devices: Vec<DeviceInfo>,
    pub queues: BTreeMap<u32, QueueInfo>,
    pub objects: ObjectTable,
    pub recordings: BTreeMap<u32, RecordingInfo>,
    pub descriptor_snapshots: BTreeMap<(ObjectId, u64), Vec<DescriptorBindingContent>>,
    pub descriptor_buffer_sets: BTreeMap<(ObjectId, u64, ObjectId, u64), DescriptorSetContent>,
    pub descriptor_sequences: BTreeMap<u64, u64>,
    pub command_runs: BTreeMap<u32, CommandRunEntry>,
    pub contents: BTreeMap<(u32, ObjectId), ResourceContent>,
    pub content_summaries: BTreeMap<(u32, ObjectId, ContentStage), ContentSummary>,
    pub content_resources: BTreeSet<ObjectId>,
    pub image_layouts: BTreeMap<ObjectId, Vec<LayoutRange>>,
    pub linear_images: BTreeMap<ObjectId, lampas_model::vulkan::LinearImageMemory>,
    pub sparse_images: BTreeMap<ObjectId, lampas_model::vulkan::SparseImageMemory>,
    pub sparse_buffers: BTreeMap<ObjectId, lampas_model::vulkan::SparseBufferMemory>,
    pub query_results: Vec<crate::QueryResult>,
    pub query_clocks: Vec<crate::QueryClock>,
    pub query_index: BTreeMap<(ObjectId, u32), Vec<usize>>,
    pub query_origin: BTreeMap<u32, f64>,
    pub frame_ops: Vec<FrameOp>,
    pub warnings: Vec<String>,
    pub frames: Vec<u32>,
    pub path: PathBuf,
    pub stored_bytes: u64,
    pub file_bytes: u64,
    pub chunks: u64,
    pub stats: lampas_format::CaptureStats,
    pub overhead: Option<lampas_model::vulkan::CaptureOverhead>,
    pub shader_group_handles: BTreeMap<ObjectId, BTreeMap<u32, (u32, Vec<u8>)>>,
    pub acceleration_builds: BTreeMap<ObjectId, Vec<AccelerationStructureBuild>>,
    pub buffer_addresses: BTreeMap<ObjectId, u64>,
    pub indirect2_layouts: BTreeMap<(u32, u32), lampas_model::vulkan::Indirect2Dispatch>,
    pub blockers: Vec<String>,
    command_cache: CommandCache,
    dynamic_layouts: DynamicLayoutCache,
    frame_op_index: FrameOpIndexCache,
    frontier_cache: FrontierCache,
}

type FrontierStamp = (usize, usize, usize, usize);
type FrontierCacheEntry = Option<(FrontierStamp, crate::frontier::FrontierState)>;

#[derive(Clone, Default)]
struct FrontierCache {
    entries: std::sync::Arc<std::sync::RwLock<FrontierCacheEntry>>,
}

impl std::fmt::Debug for FrontierCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let built = self
            .entries
            .read()
            .map(|entries| entries.is_some())
            .unwrap_or(false);
        write!(formatter, "FrontierCache({built})")
    }
}

pub const COMMAND_CACHE_BYTES: u64 = 64 * 1024 * 1024;

struct CommandCacheEntry {
    commands: std::sync::Arc<Vec<lampas_model::vulkan::Command>>,
    weighted_bytes: u64,
    last_use: u64,
}

#[derive(Default)]
struct CommandCacheInner {
    entries: BTreeMap<u32, CommandCacheEntry>,
    total_weighted_bytes: u64,
    tick: u64,
}

#[derive(Clone)]
pub struct CommandCache {
    inner: std::sync::Arc<std::sync::RwLock<CommandCacheInner>>,
    budget: u64,
}

impl Default for CommandCache {
    fn default() -> Self {
        Self::with_budget(COMMAND_CACHE_BYTES)
    }
}

impl std::fmt::Debug for CommandCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let count = self
            .inner
            .read()
            .map(|inner| inner.entries.len())
            .unwrap_or(0);
        write!(formatter, "CommandCache({count})")
    }
}

impl CommandCache {
    fn with_budget(budget: u64) -> Self {
        Self {
            inner: std::sync::Arc::new(std::sync::RwLock::new(CommandCacheInner::default())),
            budget,
        }
    }

    fn get(&self, recording: u32) -> Option<std::sync::Arc<Vec<lampas_model::vulkan::Command>>> {
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        inner.tick = inner.tick.saturating_add(1);
        let tick = inner.tick;
        let entry = inner.entries.get_mut(&recording)?;
        entry.last_use = tick;
        Some(std::sync::Arc::clone(&entry.commands))
    }

    fn insert(&self, recording: u32, commands: std::sync::Arc<Vec<lampas_model::vulkan::Command>>) {
        let weighted_bytes = commands.iter().fold(0u64, |total, command| {
            total.saturating_add(command.deep_bytes())
        });
        if weighted_bytes > self.budget {
            return;
        }
        let mut inner = self
            .inner
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(previous) = inner.entries.remove(&recording) {
            inner.total_weighted_bytes = inner
                .total_weighted_bytes
                .saturating_sub(previous.weighted_bytes);
        }
        while inner.total_weighted_bytes.saturating_add(weighted_bytes) > self.budget {
            let Some(oldest) = inner
                .entries
                .iter()
                .min_by_key(|(_, entry)| entry.last_use)
                .map(|(id, _)| *id)
            else {
                break;
            };
            if let Some(evicted) = inner.entries.remove(&oldest) {
                inner.total_weighted_bytes = inner
                    .total_weighted_bytes
                    .saturating_sub(evicted.weighted_bytes);
            }
        }
        inner.tick = inner.tick.saturating_add(1);
        let tick = inner.tick;
        inner.total_weighted_bytes = inner.total_weighted_bytes.saturating_add(weighted_bytes);
        inner.entries.insert(
            recording,
            CommandCacheEntry {
                commands,
                weighted_bytes,
                last_use: tick,
            },
        );
    }
}

#[derive(Clone, Debug)]
pub struct DynamicLayout {
    pub by_binding: BTreeMap<u32, (u32, u32)>,
    pub total: u32,
}

type DynamicLayoutEntry = Option<(
    usize,
    std::sync::Arc<BTreeMap<ObjectId, std::sync::Arc<DynamicLayout>>>,
)>;

#[derive(Clone, Default)]
struct DynamicLayoutCache {
    entries: std::sync::Arc<std::sync::RwLock<DynamicLayoutEntry>>,
}

impl std::fmt::Debug for DynamicLayoutCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let built = self
            .entries
            .read()
            .map(|entries| entries.is_some())
            .unwrap_or(false);
        write!(formatter, "DynamicLayoutCache({built})")
    }
}

impl DynamicLayoutCache {
    fn layout(
        &self,
        objects: &ObjectTable,
        layout: ObjectId,
    ) -> Option<std::sync::Arc<DynamicLayout>> {
        let stamp = objects.len();
        {
            let entries = self
                .entries
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some((cached_stamp, layouts)) = entries.as_ref()
                && *cached_stamp == stamp
            {
                return layouts.get(&layout).cloned();
            }
        }
        let mut layouts: BTreeMap<ObjectId, std::sync::Arc<DynamicLayout>> = BTreeMap::new();
        for entry in objects.iter() {
            let Object::DescriptorSetLayout(descriptor_layout) = &entry.object else {
                continue;
            };
            let mut dynamic: Vec<&DescriptorBinding> = descriptor_layout
                .bindings
                .iter()
                .filter(|candidate| is_dynamic(candidate.descriptor_type))
                .collect();
            dynamic.sort_by_key(|candidate| candidate.binding);
            let mut by_binding: BTreeMap<u32, (u32, u32)> = BTreeMap::new();
            let mut ordinal = 0u32;
            for candidate in dynamic {
                by_binding.insert(candidate.binding, (ordinal, candidate.count));
                ordinal = ordinal.saturating_add(candidate.count);
            }
            layouts.insert(
                entry.id,
                std::sync::Arc::new(DynamicLayout {
                    by_binding,
                    total: ordinal,
                }),
            );
        }
        let layouts = std::sync::Arc::new(layouts);
        let found = layouts.get(&layout).cloned();
        let mut entries = self
            .entries
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *entries = Some((stamp, layouts));
        found
    }
}

#[derive(Default)]
struct FrameOpBucket {
    positions: Vec<usize>,
    waited: BTreeSet<ObjectId>,
    current: BTreeSet<ObjectId>,
    acquires: Vec<(usize, Option<ObjectId>)>,
}

struct FrameOpIndex {
    buckets: BTreeMap<u32, FrameOpBucket>,
    sparse: Vec<usize>,
}

type FrameOpIndexEntry = Option<(usize, std::sync::Arc<FrameOpIndex>)>;

#[derive(Clone, Default)]
struct FrameOpIndexCache {
    entries: std::sync::Arc<std::sync::RwLock<FrameOpIndexEntry>>,
}

impl std::fmt::Debug for FrameOpIndexCache {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let built = self
            .entries
            .read()
            .map(|entries| entries.is_some())
            .unwrap_or(false);
        write!(formatter, "FrameOpIndexCache({built})")
    }
}

impl FrameOpIndexCache {
    fn build(&self, ops: &[FrameOp]) -> std::sync::Arc<FrameOpIndex> {
        let stamp = ops.len();
        {
            let entries = self
                .entries
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some((cached_stamp, index)) = entries.as_ref()
                && *cached_stamp == stamp
            {
                return index.clone();
            }
        }
        let mut buckets: BTreeMap<u32, FrameOpBucket> = BTreeMap::new();
        let mut sparse = Vec::new();
        for (position, operation) in ops.iter().enumerate() {
            let bucket = buckets.entry(operation.frame_index()).or_default();
            bucket.positions.push(position);
            match operation {
                FrameOp::Submit(submission) => {
                    for wait in &submission.waits {
                        bucket.waited.insert(wait.semaphore);
                    }
                }
                FrameOp::Acquire(acquire) => {
                    bucket.acquires.push((position, acquire.semaphore));
                    if let Some(semaphore) = acquire.semaphore {
                        bucket.current.insert(semaphore);
                    }
                }
                FrameOp::SparseBind(_) => sparse.push(position),
                FrameOp::Present(_)
                | FrameOp::HostEvent(_)
                | FrameOp::EventStates(_)
                | FrameOp::HostImage(_)
                | FrameOp::HostWrite(_)
                | FrameOp::QueryPoolReset(_) => {}
            }
        }
        let index = std::sync::Arc::new(FrameOpIndex { buckets, sparse });
        let mut entries = self
            .entries
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *entries = Some((stamp, index.clone()));
        index
    }
}

impl Capture {
    pub fn blank(api: GraphicsApi) -> Self {
        Self {
            api,
            info: None,
            instance: None,
            physical_devices: Vec::new(),
            devices: Vec::new(),
            queues: BTreeMap::new(),
            objects: ObjectTable::default(),
            recordings: BTreeMap::new(),
            descriptor_snapshots: BTreeMap::new(),
            descriptor_buffer_sets: BTreeMap::new(),
            descriptor_sequences: BTreeMap::new(),
            command_runs: BTreeMap::new(),
            contents: BTreeMap::new(),
            content_summaries: BTreeMap::new(),
            content_resources: BTreeSet::new(),
            image_layouts: BTreeMap::new(),
            linear_images: BTreeMap::new(),
            sparse_images: BTreeMap::new(),
            sparse_buffers: BTreeMap::new(),
            query_results: Vec::new(),
            query_clocks: Vec::new(),
            query_index: BTreeMap::new(),
            query_origin: BTreeMap::new(),
            frame_ops: Vec::new(),
            warnings: Vec::new(),
            frames: Vec::new(),
            path: PathBuf::new(),
            stored_bytes: 0,
            file_bytes: 0,
            chunks: 0,
            stats: lampas_format::CaptureStats {
                api,
                chunks: 0,
                stream: lampas_format::StreamStats::default(),
            },
            overhead: None,
            shader_group_handles: BTreeMap::new(),
            acceleration_builds: BTreeMap::new(),
            buffer_addresses: BTreeMap::new(),
            indirect2_layouts: BTreeMap::new(),
            blockers: Vec::new(),
            command_cache: CommandCache::default(),
            dynamic_layouts: DynamicLayoutCache::default(),
            frame_op_index: FrameOpIndexCache::default(),
            frontier_cache: FrontierCache::default(),
        }
    }

    pub fn load_metadata(path: &Path) -> Result<Self, Error> {
        Self::load_with(path, Verification::Structural, &[])
    }

    pub fn load_verified(path: &Path) -> Result<Self, Error> {
        Self::load_with_sink(
            path,
            Verification::Complete,
            &[],
            Some(Box::new(ContentCheck::new())),
        )
    }

    pub fn load_catalog(path: &Path) -> Result<Self, Error> {
        Self::load_with(
            path,
            Verification::Structural,
            &[lampas_format::SectionKind::Recordings],
        )
    }

    pub fn load_content(path: &Path, resources: &BTreeSet<ObjectId>) -> Result<Self, Error> {
        let mut capture = Self::load_catalog(path)?;
        capture.attach_content(path, |_, resource, _stage| resources.contains(&resource))?;
        Ok(capture)
    }

    pub fn load_content_of(
        path: &Path,
        choose: impl FnOnce(&Self) -> ObjectId,
    ) -> Result<Self, Error> {
        let mut capture = Self::load_catalog(path)?;
        let resource = choose(&capture);
        capture.attach_content(path, |_, candidate, _stage| candidate == resource)?;
        Ok(capture)
    }

    pub fn attach_content(
        &mut self,
        path: &Path,
        filter: impl Fn(u32, ObjectId, ContentStage) -> bool,
    ) -> Result<(), Error> {
        let mut reader = CaptureReader::open(path, Verification::Content)?;
        let locations = reader.collect_content()?.to_vec();
        for location in locations {
            let resource = ObjectId::from_raw(location.resource);
            let Some(stage) = ContentStage::from_code(location.stage) else {
                continue;
            };
            if !filter(location.frame, resource, stage) {
                continue;
            }
            let chunk = reader.read_record_at(location.offset)?;
            if chunk.id != lampas_format::ids::CONTENT {
                continue;
            }
            let flat = lampas_model::vulkan::manifest::expand_manifest(&chunk.data, |key| {
                reader.read_block(key)
            })
            .map_err(|failure| match failure {
                lampas_model::vulkan::manifest::ExpandFailure::Manifest(error) => {
                    Error::Model(error)
                }
                lampas_model::vulkan::manifest::ExpandFailure::Resolve(error) => {
                    Error::Capture(error)
                }
            })?;
            let chunk = lampas_format::Chunk {
                id: chunk.id,
                data: flat,
                offset: chunk.offset,
            };
            let Some(Record::Content(content)) = decode_record(&chunk)? else {
                continue;
            };
            self.content_resources.insert(content.resource());
            self.contents
                .entry((location.frame, content.resource()))
                .or_default()
                .insert(content);
        }
        Ok(())
    }

    fn load_with(
        path: &Path,
        verification: Verification,
        skipped: &[lampas_format::SectionKind],
    ) -> Result<Self, Error> {
        Self::load_with_sink(path, verification, skipped, None)
    }

    fn load_with_sink(
        path: &Path,
        verification: Verification,
        skipped: &[lampas_format::SectionKind],
        sink: Option<Box<dyn lampas_format::ContentSink>>,
    ) -> Result<Self, Error> {
        let mut reader = CaptureReader::open_with_sink(path, verification, sink)?;
        for kind in skipped {
            reader.skip_section(*kind)?;
        }
        reader.skip_command_payloads();
        let api = reader.api();
        let recordings_section = reader
            .directory()
            .find(lampas_format::SectionKind::Recordings);
        let recordings_base = recordings_section.map(|section| section.offset);
        let recordings_end = recordings_section.map(|section| section.end());
        let mut capture = Self::blank(api);
        capture.path = path.to_owned();
        let mut physical_device_index: BTreeMap<u32, usize> = BTreeMap::new();
        while let Some(chunk) = reader.next_metadata_chunk()? {
            let Some(record) = decode_record(&chunk)? else {
                continue;
            };
            match record {
                Record::CaptureInfo(info) => capture.info = Some(info),
                Record::Instance(info) => capture.instance = Some(info),
                Record::PhysicalDevice(info) => match physical_device_index.get(&info.index) {
                    Some(position) => {
                        merge_physical_device(&mut capture.physical_devices[*position], info)
                    }
                    None => {
                        physical_device_index.insert(info.index, capture.physical_devices.len());
                        capture.physical_devices.push(info);
                    }
                },
                Record::Device(info) => capture.devices.push(info),
                Record::Queue(info) => {
                    capture.queues.insert(info.id, info);
                }
                Record::ObjectCreated {
                    id,
                    device,
                    name,
                    object,
                } => {
                    capture.objects.insert(id, device, name, *object);
                }
                Record::ObjectDestroyed(id) => capture.objects.mark_destroyed(id),
                Record::ObjectNamed { id, name } => capture.objects.rename(id, name),
                Record::ObjectMemory { id, binding } => {
                    capture.objects.set_memory(id, binding);
                }
                Record::DescriptorSetSnapshot {
                    set,
                    sequence,
                    bindings,
                } => {
                    capture
                        .descriptor_snapshots
                        .insert((set, sequence), bindings);
                }
                Record::DescriptorBufferSet {
                    buffer,
                    offset,
                    layout,
                    sequence,
                    set,
                } => {
                    capture
                        .descriptor_buffer_sets
                        .insert((buffer, offset, layout, sequence), set);
                }
                Record::ImageLayout(layout) => {
                    capture.image_layouts.insert(layout.image, layout.ranges);
                }
                Record::LinearImageMemory(memory) => {
                    capture.linear_images.insert(memory.image, memory);
                }
                Record::SparseImageMemory(memory) => {
                    capture.sparse_images.insert(memory.image, memory);
                }
                Record::SparseBufferMemory(memory) => {
                    capture.sparse_buffers.insert(memory.buffer, memory);
                }
                Record::CaptureOverhead(overhead) => {
                    capture.overhead = Some(overhead);
                }
                Record::ContentSummary {
                    resource,
                    stage,
                    frame,
                    bytes,
                    source_samples,
                    samples,
                } => {
                    capture.record_content_summary(
                        frame,
                        resource,
                        stage,
                        bytes,
                        source_samples,
                        samples,
                    );
                    capture.content_resources.insert(resource);
                }
                Record::Content(_) | Record::ContentHeader { .. } => {}
                Record::CommandBuffer {
                    id,
                    recording,
                    level,
                    begin,
                } => {
                    capture.recordings.insert(
                        recording,
                        RecordingInfo {
                            buffer: id,
                            level,
                            begin,
                        },
                    );
                }
                Record::CommandIndex { runs } => {
                    let base = recordings_base.unwrap_or(0);
                    let end = recordings_end.unwrap_or(0);
                    for run in runs {
                        let offset = base.checked_add(run.offset).ok_or(
                            lampas_format::Error::OffsetBeyondSection {
                                section: "recordings",
                                offset: run.offset,
                                end,
                            },
                        )?;
                        if offset >= end {
                            return Err(lampas_format::Error::OffsetBeyondSection {
                                section: "recordings",
                                offset,
                                end,
                            }
                            .into());
                        }
                        capture.command_runs.insert(
                            run.recording,
                            CommandRunEntry {
                                offset,
                                commands: run.commands,
                            },
                        );
                    }
                }
                Record::Submit(submission) => {
                    capture
                        .descriptor_sequences
                        .insert(submission.sequence, submission.descriptor_sequence);
                    capture.frame_ops.push(FrameOp::Submit(submission));
                }
                Record::Acquire(acquire) => {
                    capture.frame_ops.push(FrameOp::Acquire(acquire));
                }
                Record::Present(present) => {
                    capture.frame_ops.push(FrameOp::Present(present));
                }
                Record::HostEvent(event) => {
                    capture.frame_ops.push(FrameOp::HostEvent(event));
                }
                Record::EventStates(states) => {
                    capture.frame_ops.push(FrameOp::EventStates(states));
                }
                Record::QueryPoolReset(reset) => {
                    capture.frame_ops.push(FrameOp::QueryPoolReset(reset));
                }
                Record::SparseBind(bind) => {
                    capture.frame_ops.push(FrameOp::SparseBind(bind));
                }
                Record::HostImage(event) => capture.frame_ops.push(FrameOp::HostImage(event)),
                Record::HostWrite(write) => capture.frame_ops.push(FrameOp::HostWrite(write)),
                Record::QueryResult(result) => capture.query_results.push(result),
                Record::QueryClock(clock) => capture.query_clocks.push(clock),
                Record::ShaderGroupHandles {
                    pipeline,
                    first,
                    groups,
                    data,
                } => {
                    capture
                        .shader_group_handles
                        .entry(pipeline)
                        .or_default()
                        .insert(first, (groups, data));
                }
                Record::AccelerationStructureBuilds { structure, builds } => {
                    capture.acceleration_builds.insert(structure, builds);
                }
                Record::BufferAddress { buffer, address } => {
                    capture.buffer_addresses.insert(buffer, address);
                }
                Record::Indirect2Layout {
                    recording,
                    command,
                    dispatch,
                } => {
                    capture
                        .indirect2_layouts
                        .insert((recording, command), dispatch);
                }
                Record::ReplayBlocker(reason) => {
                    capture.warnings.push(reason.clone());
                    capture.blockers.push(reason);
                }
                Record::FrameBegin(index) => capture.frames.push(index),
                Record::FrameEnd(_) => {}
                Record::Warning(message) => capture.warnings.push(message),
            }
        }
        let stats = reader.stats();
        capture.file_bytes = reader.file_len();
        capture.stored_bytes = stats.stream.stored_bytes;
        capture.chunks = stats.chunks;
        capture.stats = stats;
        let mut latest: BTreeMap<ObjectId, u64> = BTreeMap::new();
        for (set, sequence) in capture.descriptor_snapshots.keys() {
            let entry = latest.entry(*set).or_insert(*sequence);
            if *sequence > *entry {
                *entry = *sequence;
            }
        }
        for (set, sequence) in latest {
            if let Some(bindings) = capture.descriptor_snapshots.get(&(set, sequence)) {
                capture
                    .objects
                    .apply_descriptor_snapshot(set, sequence, bindings);
            }
        }
        if capture.frame_ops.is_empty() && capture.frames.is_empty() {
            capture.warnings.push(
                "the capture records no queue activity, so it carries no replayable frame"
                    .to_owned(),
            );
        }
        capture.frame_ops.sort_by_key(FrameOp::sequence);
        capture.build_query_index();
        Ok(capture)
    }

    fn build_query_index(&mut self) {
        let timestamps: BTreeSet<ObjectId> = self
            .objects
            .iter()
            .filter(|entry| {
                matches!(&entry.object, Object::QueryPool(pool) if pool.kind == crate::QueryKind::Timestamp)
            })
            .map(|entry| entry.id)
            .collect();
        for (index, result) in self.query_results.iter().enumerate() {
            for query in result.first..result.end() {
                self.query_index
                    .entry((result.pool, query))
                    .or_default()
                    .push(index);
            }
        }
        let mut origin: BTreeMap<u32, f64> = BTreeMap::new();
        for result in &self.query_results {
            if !timestamps.contains(&result.pool) {
                continue;
            }
            for query in result.first..result.end() {
                let Some(ticks) = result.ticks(query) else {
                    continue;
                };
                if ticks == 0 {
                    continue;
                }
                let nanoseconds = ticks as f64 * f64::from(result.period);
                let entry = origin.entry(result.device).or_insert(nanoseconds);
                if nanoseconds < *entry {
                    *entry = nanoseconds;
                }
            }
        }
        self.query_origin = origin;
    }

    pub fn frame_index(&self) -> Option<u32> {
        self.frames.last().copied()
    }

    pub fn unknown_features(&self) -> &[u32] {
        self.devices
            .first()
            .map_or(&[], |device| device.unknown_features.as_slice())
    }

    pub fn selected_frame(&self, frame: Option<u32>) -> Option<u32> {
        match frame {
            Some(frame) if self.frames.contains(&frame) => Some(frame),
            Some(_) => None,
            None => self.frames.last().copied(),
        }
    }

    pub(crate) fn frontier_cache_lock(
        &self,
    ) -> std::sync::RwLockWriteGuard<'_, FrontierCacheEntry> {
        self.frontier_cache
            .entries
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    pub(crate) fn ops_of_frame(&self, frame: u32) -> Vec<&FrameOp> {
        let index = self.frame_op_index.build(&self.frame_ops);
        match index.buckets.get(&frame) {
            Some(bucket) => bucket
                .positions
                .iter()
                .map(|&position| &self.frame_ops[position])
                .collect(),
            None => Vec::new(),
        }
    }

    pub fn frame_ops_for(&self, frame: u32) -> impl Iterator<Item = &FrameOp> {
        let index = self.frame_op_index.build(&self.frame_ops);
        let ops = &self.frame_ops;
        let mut positions: Vec<usize> = Vec::new();
        let bucket = index.buckets.get(&frame);
        if let Some(bucket) = bucket {
            positions.extend(bucket.positions.iter().copied());
        }
        positions.extend(
            index
                .sparse
                .iter()
                .copied()
                .filter(|&position| ops[position].frame_index() < frame),
        );
        if let Some(bucket) = bucket
            && !bucket.waited.is_empty()
        {
            for prior in index.buckets.range(..frame).map(|(_, bucket)| bucket) {
                for &(position, semaphore) in &prior.acquires {
                    if semaphore.is_some_and(|semaphore| {
                        bucket.waited.contains(&semaphore) && !bucket.current.contains(&semaphore)
                    }) {
                        positions.push(position);
                    }
                }
            }
        }
        positions.sort_unstable();
        positions.into_iter().map(move |position| &ops[position])
    }

    pub fn presented_image(&self, frame: u32) -> Option<ObjectId> {
        self.frame_ops
            .iter()
            .filter_map(|operation| match operation {
                FrameOp::Present(present) if present.frame_index == frame => Some(present),
                FrameOp::Submit(_)
                | FrameOp::Acquire(_)
                | FrameOp::Present(_)
                | FrameOp::HostEvent(_)
                | FrameOp::EventStates(_)
                | FrameOp::HostImage(_)
                | FrameOp::HostWrite(_)
                | FrameOp::QueryPoolReset(_)
                | FrameOp::SparseBind(_) => None,
            })
            .next_back()
            .and_then(|present| present.presented())
    }

    pub fn shader_group_handles(&self, pipeline: ObjectId) -> Option<Vec<u8>> {
        let ranges = self.shader_group_handles.get(&pipeline)?;
        let mut data = Vec::new();
        let mut expected = 0u32;
        for (first, (groups, bytes)) in ranges {
            if *first != expected || *groups == 0 {
                return None;
            }
            data.extend_from_slice(bytes);
            expected = expected.checked_add(*groups)?;
        }
        Some(data)
    }

    pub fn seed_commands(
        &mut self,
        recording: u32,
        buffer: ObjectId,
        commands: Vec<lampas_model::vulkan::Command>,
    ) {
        let count = u32::try_from(commands.len()).unwrap_or(u32::MAX);
        self.recordings.insert(
            recording,
            RecordingInfo {
                buffer,
                level: 0,
                begin: RecordingBegin::default(),
            },
        );
        self.command_runs.insert(
            recording,
            CommandRunEntry {
                offset: 0,
                commands: count,
            },
        );
        self.command_cache
            .insert(recording, std::sync::Arc::new(commands));
    }

    pub fn command_stream(&self, recording: u32) -> Result<crate::stream::CommandStream, Error> {
        let entry = self
            .command_runs
            .get(&recording)
            .copied()
            .ok_or(Error::MissingRun { recording })?;
        if let Some(commands) = self.command_cache.get(recording) {
            return Ok(crate::stream::CommandStream::cached(recording, commands));
        }
        let mut stream = crate::stream::CommandStream::open(&self.path, recording, entry)?;
        let mut decoded: Vec<lampas_model::vulkan::Command> =
            Vec::with_capacity(stream.len() as usize);
        while let Some(command) = stream.next_command() {
            decoded.push(command?.into_owned());
        }
        let commands = std::sync::Arc::new(decoded);
        self.command_cache
            .insert(recording, std::sync::Arc::clone(&commands));
        Ok(crate::stream::CommandStream::cached(recording, commands))
    }

    pub fn command_count(&self, recording: u32) -> u32 {
        self.command_runs
            .get(&recording)
            .map(|entry| entry.commands)
            .unwrap_or(0)
    }

    pub fn recording_buffer(&self, recording: u32) -> Option<ObjectId> {
        self.recordings.get(&recording).map(|info| info.buffer)
    }

    pub fn recording_level(&self, recording: u32) -> Option<u32> {
        self.recordings.get(&recording).map(|info| info.level)
    }

    pub fn recording_begin(&self, recording: u32) -> Option<RecordingBegin> {
        self.recordings
            .get(&recording)
            .map(|info| info.begin.clone())
    }

    pub fn content(&self, frame: u32, id: ObjectId) -> Option<&Content> {
        self.contents
            .get(&(frame, id))
            .and_then(ResourceContent::preferred)
            .map(|snapshot| &snapshot.content)
    }

    pub fn lossy_content(&self, frame: u32) -> Vec<LossyContent> {
        let mut lossy = Vec::new();
        for ((content_frame, resource, stage), summary) in &self.content_summaries {
            if *content_frame != frame || !summary.lossy() {
                continue;
            }
            lossy.push(LossyContent {
                resource: *resource,
                stage: *stage,
                source_samples: summary.source_samples,
                samples: summary.samples,
            });
        }
        lossy
    }

    pub fn content_at(
        &self,
        frame: u32,
        id: ObjectId,
        stage: ContentStage,
    ) -> Option<&ContentSnapshot> {
        self.contents
            .get(&(frame, id))
            .and_then(|content| content.at(stage))
    }

    pub fn resource_content(&self, frame: u32, id: ObjectId) -> Option<&ResourceContent> {
        self.contents.get(&(frame, id))
    }

    pub fn content_size(&self, frame: u32, id: ObjectId, stage: ContentStage) -> Option<u64> {
        self.content_summaries
            .get(&(frame, id, stage))
            .map(|summary| summary.bytes)
    }

    pub fn content_summary(
        &self,
        frame: u32,
        id: ObjectId,
        stage: ContentStage,
    ) -> Option<&ContentSummary> {
        self.content_summaries.get(&(frame, id, stage))
    }

    pub fn preferred_content_summary(&self, frame: u32, id: ObjectId) -> Option<&ContentSummary> {
        self.content_summary(frame, id, ContentStage::End)
            .or_else(|| self.content_summary(frame, id, ContentStage::Start))
    }

    pub fn preferred_content_size(&self, frame: u32, id: ObjectId) -> Option<u64> {
        self.preferred_content_summary(frame, id)
            .map(|summary| summary.bytes)
    }

    pub fn content_bytes(&self) -> u64 {
        self.content_summaries
            .values()
            .map(|summary| summary.bytes)
            .sum()
    }

    pub fn content_count(&self) -> usize {
        self.content_resources.len()
    }

    pub fn content_stage_count(&self, stage: ContentStage) -> usize {
        self.content_summaries
            .keys()
            .filter(|(_, _, candidate)| *candidate == stage)
            .count()
    }

    fn record_content_summary(
        &mut self,
        frame: u32,
        resource: ObjectId,
        stage: ContentStage,
        bytes: u64,
        source_samples: u32,
        samples: lampas_model::vulkan::ContentSamples,
    ) {
        self.content_summaries
            .entry((frame, resource, stage))
            .or_insert(ContentSummary {
                bytes,
                source_samples,
                samples,
            });
    }

    pub fn image_layouts(&self, id: ObjectId) -> &[LayoutRange] {
        self.image_layouts
            .get(&id)
            .map(Vec::as_slice)
            .unwrap_or_default()
    }

    pub fn linear_image(&self, id: ObjectId) -> Option<&lampas_model::vulkan::LinearImageMemory> {
        self.linear_images.get(&id)
    }

    pub fn object_label(&self, id: ObjectId) -> String {
        if id.is_none() {
            return "<unknown>".to_owned();
        }
        match self.objects.get(id) {
            Some(entry) if !entry.name.is_empty() => entry.name.clone(),
            Some(entry) => format!("#{} {}", entry.id, entry.object.kind().name()),
            None => format!("#{id}"),
        }
    }

    pub fn render_pass(&self, id: ObjectId) -> Option<&lampas_model::vulkan::RenderPass> {
        match self.objects.get(id).map(|entry| &entry.object) {
            Some(Object::RenderPass(render_pass)) => Some(render_pass),
            _ => None,
        }
    }

    pub fn framebuffer(&self, id: ObjectId) -> Option<&lampas_model::vulkan::Framebuffer> {
        match self.objects.get(id).map(|entry| &entry.object) {
            Some(Object::Framebuffer(framebuffer)) => Some(framebuffer),
            _ => None,
        }
    }

    pub fn image_of_view(&self, view: ObjectId) -> Option<ObjectId> {
        match self.objects.get(view).map(|entry| &entry.object) {
            Some(Object::ImageView(image_view)) if !image_view.image.is_none() => {
                Some(image_view.image)
            }
            _ => None,
        }
    }

    pub fn buffer_of_view(&self, view: ObjectId) -> Option<ObjectId> {
        match self.objects.get(view).map(|entry| &entry.object) {
            Some(Object::BufferView(buffer_view)) if !buffer_view.buffer.is_none() => {
                Some(buffer_view.buffer)
            }
            _ => None,
        }
    }

    pub fn image_view(&self, view: ObjectId) -> Option<&lampas_model::vulkan::ImageView> {
        match self.objects.get(view).map(|entry| &entry.object) {
            Some(Object::ImageView(image_view)) => Some(image_view),
            _ => None,
        }
    }

    pub fn image_levels(&self, id: ObjectId) -> Option<(u32, u32)> {
        match self.objects.get(id).map(|entry| &entry.object) {
            Some(Object::Image(image)) => Some((image.mip_levels, image.array_layers)),
            _ => None,
        }
    }

    pub fn image(&self, id: ObjectId) -> Option<&lampas_model::vulkan::Image> {
        match self.objects.get(id).map(|entry| &entry.object) {
            Some(Object::Image(image)) => Some(image),
            _ => None,
        }
    }

    pub fn buffer_span(&self, id: ObjectId) -> Option<u64> {
        match self.objects.get(id).map(|entry| &entry.object) {
            Some(Object::Buffer(buffer)) => Some(buffer.size),
            _ => None,
        }
    }

    pub fn descriptor_bindings(
        &self,
        set: ObjectId,
        sequence: u64,
    ) -> Option<&[DescriptorBindingContent]> {
        self.descriptor_snapshots
            .range((set, 0)..=(set, sequence))
            .next_back()
            .map(|(_, bindings)| bindings.as_slice())
    }

    pub fn descriptor_buffer_bindings(
        &self,
        buffer: ObjectId,
        offset: u64,
        layout: ObjectId,
        sequence: u64,
    ) -> Option<&DescriptorSetContent> {
        self.descriptor_buffer_sets
            .range((buffer, offset, layout, 0)..=(buffer, offset, layout, sequence))
            .next_back()
            .map(|(_, set)| set)
    }

    pub fn descriptor_sequence(&self, submission: u64) -> u64 {
        self.descriptor_sequences
            .get(&submission)
            .copied()
            .unwrap_or(0)
    }

    pub fn descriptor_content(
        &self,
        set: ObjectId,
        sequence: u64,
        binding: u32,
        array_index: u32,
    ) -> Option<&DescriptorContent> {
        self.descriptor_bindings(set, sequence)?
            .iter()
            .find(|entry| entry.binding == binding && entry.array_index == array_index)
            .map(|entry| &entry.content)
    }

    fn dynamic_layout_of(&self, set: ObjectId) -> Option<std::sync::Arc<DynamicLayout>> {
        let layout = self.descriptor_layout_of(set)?;
        self.dynamic_layouts.layout(&self.objects, layout)
    }

    fn descriptor_layout_of(&self, set: ObjectId) -> Option<ObjectId> {
        let Some(Object::DescriptorSet(descriptor_set)) =
            self.objects.get(set).map(|entry| &entry.object)
        else {
            return None;
        };
        Some(descriptor_set.layout)
    }

    pub fn dynamic_index(&self, set: ObjectId, binding: u32, array_index: u32) -> Option<u32> {
        let layout = self.dynamic_layout_of(set)?;
        let (ordinal, count) = layout.by_binding.get(&binding).copied()?;
        if array_index >= count {
            return None;
        }
        Some(ordinal + array_index)
    }

    pub fn dynamic_count(&self, set: ObjectId) -> Option<u32> {
        self.dynamic_layout_of(set).map(|layout| layout.total)
    }

    pub fn dynamic_ordinal(
        &self,
        set: ObjectId,
        binding: u32,
        array_index: u32,
    ) -> Result<u32, Error> {
        let Some(layout) = self.dynamic_layout_of(set) else {
            return Err(Error::MissingDescriptorLayout { set });
        };
        let Some(&(ordinal, count)) = layout.by_binding.get(&binding) else {
            return Err(Error::UndeclaredDynamicBinding { set, binding });
        };
        if array_index >= count {
            return Err(Error::DynamicOffsetOutOfRange {
                set,
                binding,
                array_index,
                count,
            });
        }
        Ok(ordinal + array_index)
    }

    pub fn dynamic_total(&self, set: ObjectId) -> Result<u32, Error> {
        self.dynamic_layout_of(set)
            .map(|layout| layout.total)
            .ok_or(Error::MissingDescriptorLayout { set })
    }

    pub fn descriptor_content_label(
        &self,
        content: &DescriptorContent,
        dynamic: Option<u32>,
    ) -> String {
        match content {
            DescriptorContent::Unused => String::new(),
            DescriptorContent::Buffer {
                buffer,
                offset,
                size,
            } => {
                let range = if *size == u64::MAX || *size == 0 {
                    "whole".to_owned()
                } else {
                    format!("{size} B")
                };
                let offset = offset + u64::from(dynamic.unwrap_or(0));
                format!("{} +{offset} ({range})", self.object_label(*buffer))
            }
            DescriptorContent::Image { view, sampler, .. } => {
                let sampler = sampler
                    .map(|sampler| format!(", {}", self.object_label(sampler)))
                    .unwrap_or_default();
                format!("{}{sampler}", self.object_label(*view))
            }
            DescriptorContent::TexelBuffer { view } => self.object_label(*view),
            DescriptorContent::TexelBufferRange {
                buffer,
                offset,
                size,
                format,
            } => {
                let range = if *size == u64::MAX || *size == 0 {
                    "whole".to_owned()
                } else {
                    format!("{size} B")
                };
                format!(
                    "{} +{offset} ({range}, format {format})",
                    self.object_label(*buffer)
                )
            }
            DescriptorContent::AccelerationStructure {
                acceleration_structure,
            } => self.object_label(*acceleration_structure),
            DescriptorContent::InlineUniform { bytes } => format!("{} B inline", bytes.len()),
        }
    }

    pub fn descriptor_label(
        &self,
        set: ObjectId,
        sequence: u64,
        binding: u32,
        array_index: u32,
        dynamic: Option<u32>,
    ) -> String {
        self.descriptor_content(set, sequence, binding, array_index)
            .map(|content| self.descriptor_content_label(content, dynamic))
            .unwrap_or_default()
    }

    pub fn query_kind(&self, pool: ObjectId) -> Option<crate::QueryKind> {
        match self.objects.get(pool).map(|entry| &entry.object) {
            Some(Object::QueryPool(query)) => Some(query.kind),
            _ => None,
        }
    }

    pub fn query_result_at(
        &self,
        frame: u32,
        pool: ObjectId,
        query: u32,
    ) -> Option<&crate::QueryResult> {
        let candidates = self.query_index.get(&(pool, query))?;
        let index = candidates
            .iter()
            .copied()
            .filter(|index| self.query_results[*index].frame_index <= frame)
            .max_by_key(|index| self.query_results[*index].sequence)?;
        self.query_results.get(index)
    }

    pub fn query_ticks(&self, frame: u32, pool: ObjectId, query: u32) -> Option<u64> {
        self.query_result_at(frame, pool, query)?.ticks(query)
    }

    pub fn query_span(&self, frame: u32, pool: ObjectId, first: u32, last: u32) -> Option<f64> {
        let result = self.query_result_at(frame, pool, last)?;
        let period = f64::from(result.period);
        let mask = result.mask();
        let start = self.query_ticks(frame, pool, first)?;
        let end = result.ticks(last)?;
        let delta = if end >= start {
            end - start
        } else {
            mask.wrapping_sub(start).wrapping_add(end).wrapping_add(1)
        };
        Some(delta as f64 * period)
    }

    pub fn query_elapsed(&self, frame: u32, pool: ObjectId, query: u32) -> Option<f64> {
        let result = self.query_result_at(frame, pool, query)?;
        let ticks = result.ticks(query)?;
        let absolute = ticks as f64 * f64::from(result.period);
        let origin = *self.query_origin.get(&result.device)?;
        Some(absolute - origin)
    }

    pub fn query_clock(&self, device: u32) -> Option<&crate::QueryClock> {
        self.query_clocks
            .iter()
            .find(|clock| clock.device == device)
    }

    pub fn recording_label(&self, recording: Recording) -> String {
        match self.recording_buffer(recording.recording) {
            Some(buffer) => self.object_label(buffer),
            None => format!("#{}", recording.buffer),
        }
    }
}

fn is_dynamic(descriptor_type: u32) -> bool {
    const UNIFORM_BUFFER_DYNAMIC: u32 = 8;
    const STORAGE_BUFFER_DYNAMIC: u32 = 9;
    descriptor_type == UNIFORM_BUFFER_DYNAMIC || descriptor_type == STORAGE_BUFFER_DYNAMIC
}

#[derive(Default)]
struct ContentCheck {
    verifier: Option<lampas_model::vulkan::ContentVerifier>,
}

impl ContentCheck {
    fn new() -> Self {
        Self {
            verifier: Some(lampas_model::vulkan::ContentVerifier::manifest()),
        }
    }
}

impl lampas_format::ContentSink for ContentCheck {
    fn begin(&mut self) {
        self.verifier = Some(lampas_model::vulkan::ContentVerifier::manifest());
    }

    fn fragment(&mut self, payload: &[u8]) {
        if let Some(verifier) = self.verifier.as_mut() {
            verifier.feed(payload);
        }
    }

    fn end(&mut self, resource: u32, _frame: u32, stage: u8) -> std::result::Result<(), String> {
        let Some(verifier) = self.verifier.take() else {
            return Err("content record carries no payload".to_owned());
        };
        let (recorded_stage, recorded_resource) =
            verifier.finish().map_err(|error| error.to_string())?;
        if recorded_resource.raw() != resource || recorded_stage.code() != stage {
            return Err(format!(
                "the record decodes resource {} of stage {}, but its header announces resource {resource} of stage {stage}",
                recorded_resource.raw(),
                recorded_stage.code()
            ));
        }
        Ok(())
    }
}

fn decode_record(chunk: &lampas_format::Chunk) -> Result<Option<Record>, Error> {
    match Record::decode(chunk.id, &chunk.data) {
        Ok(record) => Ok(Some(record)),
        Err(lampas_model::Error::UnknownChunk(id)) => Err(Error::UnknownRecord { chunk: id }),
        Err(source) => Err(Error::Record {
            chunk: chunk.id,
            source,
        }),
    }
}

fn merge_physical_device(target: &mut PhysicalDeviceInfo, incoming: PhysicalDeviceInfo) {
    if !incoming.name.is_empty() {
        target.name = incoming.name;
    }
    if incoming.vendor_id != 0 {
        target.vendor_id = incoming.vendor_id;
    }
    if incoming.device_id != 0 {
        target.device_id = incoming.device_id;
    }
    if incoming.driver_version != 0 {
        target.driver_version = incoming.driver_version;
    }
    if incoming.device_type != 0 {
        target.device_type = incoming.device_type;
    }
    if incoming.api_version != 0 {
        target.api_version = incoming.api_version;
    }
    if !incoming.driver_name.is_empty() {
        target.driver_name = incoming.driver_name;
    }
    if !incoming.driver_info.is_empty() {
        target.driver_info = incoming.driver_info;
    }
    if !incoming.memory_heaps.is_empty() {
        target.memory_heaps = incoming.memory_heaps;
    }
    if !incoming.memory_types.is_empty() {
        target.memory_types = incoming.memory_types;
    }
    if !incoming.queue_families.is_empty() {
        target.queue_families = incoming.queue_families;
    }
    if incoming.noncoherent_atom != 0 {
        target.noncoherent_atom = incoming.noncoherent_atom;
    }
    if incoming.timestamp_period != 0.0 {
        target.timestamp_period = incoming.timestamp_period;
    }
    if incoming.device_uuid != [0; 16] {
        target.device_uuid = incoming.device_uuid;
    }
    if incoming.driver_uuid != [0; 16] {
        target.driver_uuid = incoming.driver_uuid;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn commands(data_len: usize) -> std::sync::Arc<Vec<lampas_model::vulkan::Command>> {
        std::sync::Arc::new(vec![lampas_model::vulkan::Command::PushConstants {
            layout: ObjectId::NONE,
            stages: 0,
            offset: 0,
            data: vec![0; data_len],
        }])
    }

    fn weight(data_len: usize) -> u64 {
        commands(data_len)
            .iter()
            .map(|command| command.deep_bytes())
            .sum()
    }

    #[test]
    fn cache_evicts_oldest_entry_over_budget() {
        let cache = CommandCache::with_budget(weight(100));
        cache.insert(1, commands(100));
        cache.insert(2, commands(100));
        assert!(cache.get(1).is_none());
        assert!(cache.get(2).is_some());
    }

    #[test]
    fn cache_touch_protects_entry_from_eviction() {
        let cache = CommandCache::with_budget(weight(100) * 2);
        cache.insert(1, commands(100));
        cache.insert(2, commands(100));
        assert!(cache.get(1).is_some());
        cache.insert(3, commands(100));
        assert!(cache.get(1).is_some());
        assert!(cache.get(2).is_none());
        assert!(cache.get(3).is_some());
    }

    #[test]
    fn cache_bypasses_entry_larger_than_budget() {
        let cache = CommandCache::with_budget(weight(100) - 1);
        cache.insert(1, commands(100));
        assert!(cache.get(1).is_none());
    }
}
