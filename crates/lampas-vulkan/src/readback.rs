use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::c_void;
use std::sync::Arc;

use ash::vk::{self, Handle};
use lampas_capture::{ChunkSpool, SpoolTarget, ids};
use lampas_core::ObjectId;
use lampas_core::binary::PayloadSink;
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::Record;
use lampas_model::vulkan::layout::{
    LayoutRange, REMAINING_ARRAY_LAYERS, REMAINING_MIP_LEVELS, UNDEFINED_LAYOUT,
};
use lampas_model::vulkan::{
    Content, ContentLayer, ContentSamples, ContentSnapshot, ContentStage, LayerData, ResolveMode,
    SubresourceRange,
};

use crate::ffi::{DeviceNext, InstanceNext};
use crate::memory::HostMemory;
use crate::state::DeviceFeatures;

const SUBRESOURCE_ALIGNMENT: u64 = 16;
const STAGING_BLOCK_BYTES: u64 = 256 * 1024 * 1024;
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
    pub acquire_from: Option<u32>,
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
    pub extent: [u32; 3],
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub device: Vec<LayoutRange>,
    pub host: Vec<LayoutRange>,
    pub memory: Option<HostMemory>,
    pub subresources: Option<Arc<lampas_model::vulkan::LinearImageMemory>>,
    pub acquire_from: Option<u32>,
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
}

pub struct Captured {
    pub content: Content,
    pub layouts: Vec<LayoutRange>,
    pub complete: bool,
}

pub struct CaptureJob {
    pub snapshots: Vec<Snapshot>,
    pub warnings: Vec<String>,
    pub stage: ContentStage,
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
    offset: u64,
    size: u64,
    block: usize,
    block_offset: u64,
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
}

struct Slot {
    stagings: Vec<Staging>,
    commands: Option<CommandSlot>,
    busy: bool,
    poisoned: bool,
}

impl Slot {
    fn suits(&self, sizes: &[u64]) -> bool {
        !self.busy
            && !self.poisoned
            && self.stagings.len() == sizes.len()
            && self
                .stagings
                .iter()
                .zip(sizes)
                .all(|(staging, size)| staging.size >= *size)
    }
}

#[derive(Default)]
pub struct Pool {
    slots: Vec<Slot>,
}

impl Pool {
    pub fn release(&mut self, index: usize) {
        if let Some(slot) = self.slots.get_mut(index) {
            slot.busy = false;
        }
    }

    pub fn poison(&mut self, index: usize) {
        if let Some(slot) = self.slots.get_mut(index) {
            slot.busy = false;
            slot.poisoned = true;
        }
    }

    pub fn busy_bytes(&self) -> u64 {
        self.slots
            .iter()
            .filter(|slot| slot.busy && !slot.poisoned)
            .flat_map(|slot| &slot.stagings)
            .map(|staging| staging.size)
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
            if slot.busy || slot.poisoned || slot.stagings.is_empty() {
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
                    busy: false,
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
        self.slots[index].busy = true;
        Some(index)
    }

    pub fn destroy(self, device: &ash::Device) {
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
            if let Some(commands) = slot.commands {
                unsafe {
                    device.destroy_fence(commands.fence, None);
                    device.destroy_command_pool(commands.pool, None);
                }
            }
        }
    }
}

struct ResolveTarget {
    image: vk::Image,
    memory: vk::DeviceMemory,
    views: BTreeMap<(u32, u32), (vk::ImageView, vk::ImageView)>,
    depth: bool,
}

struct Item {
    read: usize,
    captured: Captured,
    layers: Vec<Option<LayerFeed>>,
    buffer: Option<Feed>,
}

impl Item {
    fn complete(&self) -> bool {
        match &self.captured.content {
            Content::Buffer { .. } => self.buffer.is_some(),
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
        }
    }

    fn byte_len(&self) -> u64 {
        match &self.captured.content {
            Content::Buffer { .. } => self.buffer.map(|feed| feed.size).unwrap_or(0),
            Content::Image { layers, .. } => layers
                .iter()
                .zip(&self.layers)
                .map(|(layer, feed)| match feed {
                    Some(LayerFeed::Device(feed)) => feed.size,
                    Some(LayerFeed::Host { .. }) | None => layer.data.len() as u64,
                })
                .sum(),
        }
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
    items: Vec<usize>,
    slot: SlotId,
    retained: Vec<Retained>,
}

struct MappedBlock {
    memory: vk::DeviceMemory,
    pointer: *mut u8,
    size: u64,
}

struct PreparedRead {
    ash: Arc<ash::Device>,
    blocks: Vec<MappedBlock>,
    retained: Vec<Retained>,
}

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
    spool: SpoolTarget,
    pub warnings: Vec<String>,
    pub resources: BTreeSet<ObjectId>,
    items: Vec<Option<Item>>,
    reads: Vec<DeviceRead>,
}

struct Failure {
    message: String,
    abandoned: bool,
    slot: SlotId,
    retained: Vec<Retained>,
    items: Vec<usize>,
}

struct ItemData<'a> {
    item: &'a Item,
    reads: &'a [Option<PreparedRead>],
}

impl ItemData<'_> {
    fn feed(&self, layer: usize) -> Option<LayerFeed> {
        match &self.item.captured.content {
            Content::Buffer { .. } => self.item.buffer.map(LayerFeed::Device),
            Content::Image { .. } => self.item.layers.get(layer).copied().flatten(),
        }
    }

    fn host_layer(&self, layer: usize) -> Option<&[u8]> {
        match &self.item.captured.content {
            Content::Image { layers, .. } => layers.get(layer).map(|layer| layer.data.as_slice()),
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
                let read = self.item.read;
                let prepared = self.reads[read]
                    .as_ref()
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

pub struct Retained {
    ash: Arc<ash::Device>,
    image: vk::Image,
    memory: vk::DeviceMemory,
    views: Vec<vk::ImageView>,
}

impl Retained {
    pub fn destroy(self) {
        unsafe {
            for view in self.views {
                self.ash.destroy_image_view(view, None);
            }
            self.ash.destroy_image(self.image, None);
            self.ash.free_memory(self.memory, None);
        }
    }
}

pub struct Resolved {
    pub stage: ContentStage,
    pub sequence: u64,
    pub stream: ChunkSpool,
    pub warnings: Vec<String>,
    pub slots: Vec<SlotId>,
    pub poisoned: Vec<SlotId>,
    pub retained: Vec<Retained>,
    pub resources: BTreeSet<ObjectId>,
    pub bytes: u64,
}

impl Pending {
    pub fn resolve(mut self) -> Resolved {
        let stage = self.stage;
        let mut warnings = std::mem::take(&mut self.warnings);
        let mut slots = Vec::with_capacity(self.reads.len());
        let mut poisoned = Vec::new();
        let mut retained = Vec::new();
        let mut reads: Vec<Option<PreparedRead>> = Vec::with_capacity(self.reads.len());
        for read in std::mem::take(&mut self.reads) {
            slots.push(read.slot);
            match read.prepare(&mut warnings) {
                Ok(prepared) => reads.push(Some(prepared)),
                Err(failure) => {
                    warnings.push(failure.message);
                    if failure.abandoned {
                        poisoned.push(failure.slot);
                        warnings.push(format!(
                            "content snapshot on vk device 0x{:x} was abandoned, so {} resolve target(s) stay allocated instead of racing the driver",
                            failure.slot.device,
                            failure.retained.len()
                        ));
                    } else {
                        retained.extend(failure.retained);
                    }
                    for item in failure.items {
                        self.items[item] = None;
                    }
                    reads.push(None);
                }
            }
        }
        let mut stream = ChunkSpool::new(&self.spool);
        let mut bytes = 0u64;
        for item in self.items.into_iter().flatten() {
            let mut item = item;
            item.captured.complete = item.complete();
            let resource = item.captured.content.resource();
            bytes = bytes.saturating_add(item.byte_len());
            push_record(&mut stream, Record::ContentHeader { resource, stage });
            push_record(
                &mut stream,
                Record::ContentSummary {
                    resource,
                    stage,
                    bytes: item.byte_len(),
                    source_samples: item.captured.content.source_samples(),
                    samples: item.captured.content.samples(),
                },
            );
            let mut record = stream.stream(ids::CONTENT, item.captured.content.category());
            ContentSnapshot::encode_parts(
                &mut record,
                stage,
                &item.captured.layouts,
                item.captured.complete,
                &item.captured.content,
                &ItemData {
                    item: &item,
                    reads: &reads,
                },
            )
            .expect("lampas content encoding must succeed");
            record.finish();
        }
        for read in reads.into_iter().flatten() {
            retained.extend(read.into_retained());
        }
        Resolved {
            stage,
            sequence: self.sequence,
            stream,
            warnings,
            slots,
            poisoned,
            retained,
            resources: std::mem::take(&mut self.resources),
            bytes,
        }
    }
}

fn push_record(stream: &mut ChunkSpool, record: Record) {
    let payload = record
        .encode()
        .expect("lampas content record encoding must succeed");
    stream
        .push(record.chunk_id(), record.category(), &payload)
        .expect("lampas content stream append must succeed");
}

impl PreparedRead {
    fn into_retained(mut self) -> Vec<Retained> {
        std::mem::take(&mut self.retained)
    }
}

impl DeviceRead {
    fn prepare(self, warnings: &mut Vec<String>) -> Result<PreparedRead, Failure> {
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
                        retained: self.retained,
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
                        retained: self.retained,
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
            retained: self.retained,
        })
    }
}

impl Snapshot {
    pub fn stage(
        &self,
        pool: &mut Pool,
        mappings: &HashMap<usize, crate::memory::Mapping>,
        stage: ContentStage,
        warnings: &mut Vec<String>,
        busy: u64,
    ) -> Staged {
        let (mut buffers, mut images, total) = self.plan();
        if total == 0 {
            return Staged::Ready(Pending::new(stage, &self.spool));
        }
        let mut items: Vec<Option<Item>> = Vec::with_capacity(buffers.len() + images.len());
        let mut buffer_items = Vec::with_capacity(buffers.len());
        for placement in &buffers {
            buffer_items.push(items.len());
            items.push(Some(Item {
                read: 0,
                captured: Captured {
                    complete: false,
                    content: Content::Buffer {
                        buffer: placement.request.id,
                        data: Vec::new(),
                    },
                    layouts: Vec::new(),
                },
                layers: Vec::new(),
                buffer: None,
            }));
        }
        let device = &*self.ash;
        let mut packer = Packer::default();
        packer.assign(buffers.iter_mut());
        packer.assign(
            images
                .iter_mut()
                .filter(|placement| placement.route == Route::Device),
        );
        let blocks = packer.blocks.clone();
        let sizes: Vec<u64> = blocks.iter().map(|block| block.size.max(1)).collect();
        let required = sizes
            .iter()
            .fold(0u64, |total, size| total.saturating_add(*size));
        if !pool.has_suitable(&sizes) {
            if busy > 0 && busy.saturating_add(required) > STAGING_BUDGET_BYTES {
                return Staged::Deferred;
            }
            self.trim_pool(pool, required);
        }
        let index = match pool.claim(&sizes) {
            Some(index) => index,
            None => match self.create_slot(pool, &sizes, warnings) {
                Some(index) => index,
                None => return Staged::Ready(Pending::new(stage, &self.spool)),
            },
        };
        let groups = group_images(&images);
        let mut targets = BTreeMap::new();
        let mut graphics_reported = false;
        for (id, group) in &groups {
            if group.request.samples <= 1 || !group.has_device() {
                continue;
            }
            if !self.graphics {
                if !graphics_reported {
                    graphics_reported = true;
                    warnings.push(format!(
                        "queue family {} cannot resolve multisampled images, so lampas did not resolve the multisampled content on vk device 0x{:x}",
                        self.family, self.device.as_raw()
                    ));
                }
                continue;
            }
            match self.create_resolve_target(device, group, warnings) {
                Some(target) => {
                    targets.insert(*id, target);
                }
                None => {
                    warnings.push(format!(
                        "image #{id} is multisampled with {samples} samples and lampas could not create a resolve target for it",
                        samples = group.request.samples
                    ));
                }
            }
        }
        let mut group_items: BTreeMap<ObjectId, (usize, &ImageGroup<'_>)> = BTreeMap::new();
        for (id, group) in &groups {
            let first = items.len();
            let mut layers = Vec::with_capacity(group.placements.len());
            for placement in &group.placements {
                let aspect = placement.request.aspect;
                let full = mip_extent(group.request.extent, placement.mip_level);
                let row_pitch = group
                    .request
                    .format
                    .plane_row_pitch(full[0], aspect)
                    .expect("lampas image request uses a supported aspect");
                layers.push(ContentLayer {
                    mip_level: placement.mip_level,
                    array_layer: placement.array_layer,
                    aspect: placement.request.aspect,
                    row_pitch,
                    data: Vec::new(),
                });
            }
            let samples = if targets.contains_key(id) {
                ContentSamples::Resolved(resolve_mode_for(
                    group.request.format,
                    group.request.aspect,
                    group.request.samples,
                    ResolveModes::of(self.features, &group.aspects),
                ))
            } else if group.request.samples <= 1 {
                ContentSamples::Single
            } else {
                ContentSamples::Sampled {
                    samples: group.request.samples,
                }
            };
            items.push(Some(Item {
                read: 0,
                captured: Captured {
                    complete: false,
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
            }));
            group_items.insert(*id, (first, group));
        }
        for (id, group) in &groups {
            if group.request.samples > 1 && group.has_device() && !targets.contains_key(id) {
                warnings.push(format!(
                    "image #{id} is multisampled and its content was not captured because lampas could not build a resolve target for it"
                ));
            }
        }
        let recorded = self.record_device(
            device,
            &mut pool.slots[index],
            &buffers,
            &group_items,
            &targets,
            warnings,
        );
        let mut reads = Vec::new();
        let mut retained = Vec::new();
        for target in std::mem::take(&mut targets).into_values() {
            if recorded.is_some() {
                retained.push(Retained {
                    ash: Arc::clone(&self.ash),
                    image: target.image,
                    memory: target.memory,
                    views: target
                        .views
                        .into_values()
                        .flat_map(|(source, resolved)| [source, resolved])
                        .collect(),
                });
            } else {
                self.destroy_resolve_target(device, target);
            }
        }
        if let Some(recorded) = &recorded {
            for (position, placement) in buffers.iter().enumerate() {
                if let Some(Some(item)) = items.get_mut(buffer_items[position]) {
                    item.buffer = Some(Feed {
                        block: placement.block,
                        offset: placement.block_offset,
                        size: placement.size,
                    });
                }
            }
            for (id, (first, group)) in &group_items {
                let positions = recorded.get(id);
                for (position, placement) in group.placements.iter().enumerate() {
                    let Some(Some(item)) = items.get_mut(*first) else {
                        continue;
                    };
                    let Some(feed) = item.layers.get_mut(position) else {
                        continue;
                    };
                    if placement.route == Route::Host {
                        *feed = Some(LayerFeed::Host {
                            size: placement.size,
                        });
                        continue;
                    }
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
        let slot = SlotId {
            device: self.device.as_raw() as usize,
            family: self.family,
            index,
        };
        if recorded.is_some() {
            let commands = pool.slots[index]
                .commands
                .as_ref()
                .expect("lampas readback slot keeps its command resources");
            let items_by_read: Vec<usize> = group_items
                .values()
                .map(|(first, _)| *first)
                .chain(buffer_items.iter().copied())
                .collect();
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
                items: items_by_read,
                slot,
                retained: std::mem::take(&mut retained),
            });
        } else {
            for item in &buffer_items {
                items[*item] = None;
            }
            for (first, _) in group_items.values() {
                items[*first] = None;
            }
            pool.release(index);
        }
        self.host_content(device, mappings, &group_items, &mut items, warnings);
        let mut resources: BTreeSet<ObjectId> =
            buffers.iter().map(|buffer| buffer.request.id).collect();
        resources.extend(group_items.keys().copied());
        Staged::Ready(Pending {
            sequence: 0,
            stage,
            spool: self.spool.clone(),
            warnings: Vec::new(),
            resources,
            items,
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
        if let Some(commands) = slot.commands {
            unsafe {
                self.ash.destroy_fence(commands.fence, None);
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
            busy: true,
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
        Some(CommandSlot {
            pool,
            buffer: buffers[0],
            fence,
        })
    }

    fn plan(
        &self,
    ) -> (
        Vec<Placement<BufferRequest>>,
        Vec<Placement<ImageRequest>>,
        u64,
    ) {
        let mut offset = 0u64;
        let mut buffers = Vec::with_capacity(self.buffers.len());
        for request in &self.buffers {
            let size = request.size;
            buffers.push(Placement {
                request: *request,
                route: Route::Device,
                mip_level: 0,
                array_layer: 0,
                offset,
                size,
                block: 0,
                block_offset: 0,
            });
            offset = align(offset + size);
        }
        let mut images = Vec::new();
        for request in &self.images {
            let routes = [
                (Route::Device, request.device.as_slice()),
                (Route::Host, request.host.as_slice()),
            ];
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
                        let size = request
                            .format
                            .aspect_size_of_extent(
                                mip_extent(request.extent, mip_level),
                                1,
                                1,
                                request.aspect,
                            )
                            .expect("lampas image request uses a supported aspect");
                        for array_layer in layout.range.base_array_layer..layer_end {
                            images.push(Placement {
                                request: request.clone(),
                                route,
                                mip_level,
                                array_layer,
                                offset,
                                size,
                                block: 0,
                                block_offset: 0,
                            });
                            offset = align(offset + size);
                        }
                    }
                }
            }
        }
        (buffers, images, offset)
    }

    fn record_device(
        &self,
        device: &ash::Device,
        slot: &mut Slot,
        buffers: &[Placement<BufferRequest>],
        groups: &BTreeMap<ObjectId, (usize, &ImageGroup<'_>)>,
        targets: &BTreeMap<ObjectId, ResolveTarget>,
        warnings: &mut Vec<String>,
    ) -> Option<BTreeMap<ObjectId, BTreeSet<usize>>> {
        let commands = slot
            .commands
            .as_ref()
            .expect("lampas readback slot keeps its command resources");
        let pool = commands.pool;
        let command_buffer = commands.buffer;
        let fence = commands.fence;
        if unsafe { device.reset_command_pool(pool, vk::CommandPoolResetFlags::empty()) }.is_err() {
            warnings.push("content snapshot command pool could not be reset".to_owned());
            return None;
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
        self.record_ownership_acquires(device, command_buffer, buffers, groups);
        for placement in buffers {
            let region = vk::BufferCopy::default()
                .src_offset(0)
                .dst_offset(placement.block_offset)
                .size(placement.size);
            unsafe {
                device.cmd_copy_buffer(
                    command_buffer,
                    placement.request.buffer,
                    slot.stagings[placement.block].buffer,
                    &[region],
                )
            };
        }
        let mut recorded: BTreeMap<ObjectId, BTreeSet<usize>> = BTreeMap::new();
        for (id, (_, group)) in groups {
            if !group.has_device() {
                continue;
            }
            let positions = if group.request.samples <= 1 {
                self.record_single_sample(device, command_buffer, slot, group);
                Self::device_positions(group).collect()
            } else if let Some(target) = targets.get(id) {
                self.record_resolve(device, command_buffer, slot, group, target, warnings)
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
        let submits = [vk::SubmitInfo::default().command_buffers(&command_buffers)];
        if unsafe { device.reset_fences(&[fence]) }.is_err() {
            warnings.push("content snapshot fence could not be reset".to_owned());
            return None;
        }
        if unsafe {
            let _call = crate::gate::driver().enter();
            device.queue_submit(self.queue, &submits, fence)
        }
        .is_err()
        {
            warnings.push("content snapshot could not be submitted".to_owned());
            return None;
        }
        Some(recorded)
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
            .filter(|(_, placement)| placement.route == Route::Device)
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
    fn record_resolve(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        slot: &Slot,
        group: &ImageGroup<'_>,
        target: &ResolveTarget,
        warnings: &mut Vec<String>,
    ) -> BTreeSet<usize> {
        let request = group.request;
        let source_layout = if target.depth {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        let source_access = if target.depth {
            vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ
        } else {
            vk::AccessFlags::TRANSFER_READ
        };
        self.record_group_layouts(
            device,
            command_buffer,
            group,
            source_layout,
            source_access,
            true,
        );
        let target_layout = if target.depth {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL
        };
        barrier(
            device,
            command_buffer,
            target.image,
            vk::ImageLayout::UNDEFINED,
            target_layout,
            full_range(
                aspect_bits(&group.aspects),
                request.mip_levels,
                request.array_layers,
            ),
            vk::AccessFlags::empty(),
            vk::AccessFlags::MEMORY_WRITE,
        );
        let mut recorded = BTreeSet::new();
        if target.depth {
            for position in Self::device_positions(group) {
                let placement = group.placements[position];
                if self.record_depth_resolve(command_buffer, group, target, placement, warnings) {
                    recorded.insert(position);
                }
            }
        } else {
            for placement in group.route(Route::Device) {
                let extent = mip_extent(request.extent, placement.mip_level);
                let region = vk::ImageResolve::default()
                    .src_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(placement.mip_level)
                            .base_array_layer(placement.array_layer)
                            .layer_count(1),
                    )
                    .src_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                    .dst_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(placement.mip_level)
                            .base_array_layer(placement.array_layer)
                            .layer_count(1),
                    )
                    .dst_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                    .extent(vk::Extent3D {
                        width: extent[0],
                        height: extent[1],
                        depth: extent[2],
                    });
                unsafe {
                    device.cmd_resolve_image(
                        command_buffer,
                        request.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        target.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                }
            }
            recorded.extend(Self::device_positions(group));
        }
        barrier(
            device,
            command_buffer,
            target.image,
            target_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            full_range(
                aspect_bits(&group.aspects),
                request.mip_levels,
                request.array_layers,
            ),
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        for position in &recorded {
            let mut resolved = (*group.placements[*position]).clone();
            resolved.request.image = target.image;
            self.record_image_copy(device, command_buffer, slot, &resolved);
        }
        self.record_group_layouts(
            device,
            command_buffer,
            group,
            source_layout,
            source_access,
            false,
        );
        recorded
    }

    fn record_depth_resolve(
        &self,
        command_buffer: vk::CommandBuffer,
        group: &ImageGroup<'_>,
        target: &ResolveTarget,
        placement: &Placement<ImageRequest>,
        warnings: &mut Vec<String>,
    ) -> bool {
        let (Some(begin_rendering), Some(end_rendering)) =
            (self.next.cmd_begin_rendering, self.next.cmd_end_rendering)
        else {
            warnings.push(
                "depth stencil resolve needs vkCmdBeginRendering, which this device does not provide"
                    .to_owned(),
            );
            return false;
        };
        let needs_depth = group.aspects.contains(&ImageAspect::Depth);
        let needs_stencil = group.aspects.contains(&ImageAspect::Stencil);
        let Some(resolve_mode) = common_resolve_mode(
            target_modes(self, &group.aspects),
            needs_depth,
            needs_stencil,
        ) else {
            warnings.push(format!(
                "image #{} has depth or stencil resolve modes that do not overlap, so mip {} layer {} was not resolved",
                group.request.id, placement.mip_level, placement.array_layer
            ));
            return false;
        };
        let request = group.request;
        let extent = aspect_mip_extent(request, placement.mip_level, placement.request.aspect);
        let Some((source_view, target_view)) = target
            .views
            .get(&(placement.mip_level, placement.array_layer))
        else {
            warnings.push(format!(
                "image #{} has no resolve views for mip {} layer {}, so it was not resolved",
                request.id, placement.mip_level, placement.array_layer
            ));
            return false;
        };
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(*source_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .resolve_image_view(*target_view)
            .resolve_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .resolve_mode(vk::ResolveModeFlags::from_raw(resolve_mode.code().into()))
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: extent[0],
                    height: extent[1],
                },
            })
            .layer_count(1);
        if needs_depth {
            info = info.depth_attachment(&attachment);
        }
        if needs_stencil {
            info = info.stencil_attachment(&attachment);
        }
        unsafe {
            begin_rendering(command_buffer, &info);
            end_rendering(command_buffer);
        }
        true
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
        let extent = aspect_mip_extent(&request, placement.mip_level, request.aspect);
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

    fn create_resolve_target(
        &self,
        device: &ash::Device,
        group: &ImageGroup<'_>,
        warnings: &mut Vec<String>,
    ) -> Option<ResolveTarget> {
        let request = group.request;
        let depth = group
            .aspects
            .iter()
            .any(|aspect| *aspect != ImageAspect::Color);
        if depth {
            if !self.features.supports_depth_resolve() {
                warnings.push(format!(
                    "image #{} is a multisampled depth or stencil attachment and the device reports no depth stencil resolve support",
                    request.id
                ));
                return None;
            }
            let needs_depth = group.aspects.contains(&ImageAspect::Depth);
            let needs_stencil = group.aspects.contains(&ImageAspect::Stencil);
            if common_resolve_mode(
                target_modes(self, &group.aspects),
                needs_depth,
                needs_stencil,
            )
            .is_none()
            {
                warnings.push(format!(
                    "image #{} is a multisampled depth or stencil attachment and the device reports no resolve mode that both aspects support",
                    request.id
                ));
                return None;
            }
            if self.next.cmd_begin_rendering.is_none() || self.next.cmd_end_rendering.is_none() {
                warnings.push(format!(
                    "image #{} is a multisampled depth or stencil attachment and this device provides no dynamic rendering, so it cannot be resolved",
                    request.id
                ));
                return None;
            }
        }
        let usage = if depth {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC
        } else {
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC
        };
        let create = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(request.vk_format)
            .extent(vk::Extent3D {
                width: request.extent[0],
                height: request.extent[1],
                depth: request.extent[2],
            })
            .mip_levels(request.mip_levels)
            .array_layers(request.array_layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = match unsafe { device.create_image(&create, None) } {
            Ok(image) => image,
            Err(error) => {
                warnings.push(format!(
                    "image #{} resolve target creation failed: {error}",
                    request.id
                ));
                return None;
            }
        };
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let properties = self.memory_properties();
        let memory_type = properties.memory_types[..properties.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(index, _)| requirements.memory_type_bits & (1 << index) != 0)
            .find(|(_, memory_type)| {
                memory_type
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .map(|(index, _)| index as u32);
        let Some(memory_type) = memory_type else {
            warnings.push(format!(
                "image #{} resolve target found no device local memory",
                request.id
            ));
            unsafe { device.destroy_image(image, None) };
            return None;
        };
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size.max(1))
            .memory_type_index(memory_type);
        let memory = match unsafe { device.allocate_memory(&allocate, None) } {
            Ok(memory) => memory,
            Err(error) => {
                warnings.push(format!(
                    "image #{} resolve target memory failed: {error}",
                    request.id
                ));
                unsafe { device.destroy_image(image, None) };
                return None;
            }
        };
        if let Err(error) = unsafe { device.bind_image_memory(image, memory, 0) } {
            warnings.push(format!(
                "image #{} resolve target bind failed: {error}",
                request.id
            ));
            unsafe {
                device.free_memory(memory, None);
                device.destroy_image(image, None);
            }
            return None;
        }
        let mut views = BTreeMap::new();
        if depth {
            let aspect_mask = vk::ImageAspectFlags::from_raw(aspect_bits(&group.aspects));
            for placement in &group.placements {
                let key = (placement.mip_level, placement.array_layer);
                if views.contains_key(&key) {
                    continue;
                }
                let source = create_view(
                    device,
                    request.image,
                    request.vk_format,
                    aspect_mask,
                    placement.mip_level,
                    placement.array_layer,
                );
                let target = create_view(
                    device,
                    image,
                    request.vk_format,
                    aspect_mask,
                    placement.mip_level,
                    placement.array_layer,
                );
                match (source, target) {
                    (Ok(source), Ok(target)) => {
                        views.insert(key, (source, target));
                    }
                    _ => {
                        warnings.push(format!(
                            "image #{} resolve views could not be created",
                            request.id
                        ));
                        for (source, target) in views.into_values() {
                            unsafe {
                                device.destroy_image_view(source, None);
                                device.destroy_image_view(target, None);
                            }
                        }
                        unsafe {
                            device.free_memory(memory, None);
                            device.destroy_image(image, None);
                        }
                        return None;
                    }
                }
            }
        }
        Some(ResolveTarget {
            image,
            memory,
            views,
            depth,
        })
    }

    fn destroy_resolve_target(&self, device: &ash::Device, target: ResolveTarget) {
        unsafe {
            for (source, resolved) in target.views.into_values() {
                device.destroy_image_view(source, None);
                device.destroy_image_view(resolved, None);
            }
            device.destroy_image(target.image, None);
            device.free_memory(target.memory, None);
        }
    }

    fn record_ownership_acquires(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        buffers: &[Placement<BufferRequest>],
        groups: &BTreeMap<ObjectId, (usize, &ImageGroup<'_>)>,
    ) {
        let buffer_barriers: Vec<vk::BufferMemoryBarrier<'_>> = buffers
            .iter()
            .filter_map(|placement| {
                let from = placement.request.acquire_from?;
                Some(
                    vk::BufferMemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .src_queue_family_index(from)
                        .dst_queue_family_index(self.family)
                        .buffer(placement.request.buffer)
                        .offset(0)
                        .size(vk::WHOLE_SIZE),
                )
            })
            .collect();
        let mut image_barriers: Vec<vk::ImageMemoryBarrier<'_>> = Vec::new();
        for (_, group) in groups.values() {
            let Some(from) = group.request.acquire_from else {
                continue;
            };
            for entry in &group.device {
                let layout = image_layout(entry.layout);
                image_barriers.push(
                    vk::ImageMemoryBarrier::default()
                        .old_layout(layout)
                        .new_layout(layout)
                        .src_access_mask(vk::AccessFlags::empty())
                        .dst_access_mask(vk::AccessFlags::TRANSFER_READ)
                        .src_queue_family_index(from)
                        .dst_queue_family_index(self.family)
                        .image(group.request.image)
                        .subresource_range(concrete_range(
                            &entry.range,
                            group.request.mip_levels,
                            group.request.array_layers,
                        )),
                );
            }
        }
        if buffer_barriers.is_empty() && image_barriers.is_empty() {
            return;
        }
        unsafe {
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &buffer_barriers,
                &image_barriers,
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
                continue;
            };
            let Some((view, owned)) = self.map_host(device, mappings, &host, group, warnings, *id)
            else {
                continue;
            };
            for (index, placement) in group.placements.iter().enumerate() {
                if placement.route != Route::Host {
                    continue;
                }
                match read_host_placement(&view, &host, placement) {
                    Some(data) => {
                        if let Some(Some(item)) = items.get_mut(*first)
                            && let Content::Image { layers, .. } = &mut item.captured.content
                            && let Some(layer) = layers.get_mut(index)
                        {
                            layer.data = data;
                        }
                    }
                    None => warnings.push(format!(
                        "image #{id} subresource mip {} layer {} could not be read from host memory",
                        placement.mip_level, placement.array_layer
                    )),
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
                    pointer: mapping.pointer_at(start),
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
        Some((view, owned))
    }
}

impl Pending {
    pub fn new(stage: ContentStage, spool: &SpoolTarget) -> Self {
        Self {
            sequence: 0,
            stage,
            spool: spool.clone(),
            warnings: Vec::new(),
            resources: BTreeSet::new(),
            items: Vec::new(),
            reads: Vec::new(),
        }
    }

    pub fn merge(&mut self, mut other: Self) {
        let item_base = self.items.len();
        let read_base = self.reads.len();
        for item in other.items.iter_mut().flatten() {
            item.read += read_base;
        }
        for item in &mut other.reads {
            for index in &mut item.items {
                *index += item_base;
            }
        }
        self.items.append(&mut other.items);
        self.reads.append(&mut other.reads);
        self.resources.append(&mut other.resources);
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
    let extent = aspect_mip_extent(request, placement.mip_level, request.aspect);
    let block = request.format.block();
    let full = mip_extent(request.extent, placement.mip_level);
    let pitch = u64::from(
        request
            .format
            .plane_row_pitch(full[0], request.aspect)
            .unwrap_or_else(|| {
                request
                    .format
                    .aspect_row_pitch(full[0], request.aspect)
                    .expect("lampas image request uses a supported aspect")
            }),
    );
    let rows = u64::from(extent[1].div_ceil(block.height));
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

#[derive(Default)]
struct Packer {
    blocks: Vec<Block>,
}

impl Packer {
    fn assign<'a, T: 'a>(&mut self, placements: impl Iterator<Item = &'a mut Placement<T>>) {
        for placement in placements {
            let overflow = self
                .blocks
                .last()
                .is_some_and(|block| block.size + placement.size > STAGING_BLOCK_BYTES);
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

fn create_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    aspects: vk::ImageAspectFlags,
    mip_level: u32,
    array_layer: u32,
) -> Result<vk::ImageView, vk::Result> {
    unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspects)
                        .base_mip_level(mip_level)
                        .level_count(1)
                        .base_array_layer(array_layer)
                        .layer_count(1),
                ),
            None,
        )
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
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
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
            .find(|(_, memory_type)| {
                memory_type
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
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
    let shift = |value: u32| (value >> mip_level).max(1);
    [shift(extent[0]), shift(extent[1]), shift(extent[2])]
}

fn aspect_mip_extent(request: &ImageRequest, mip_level: u32, aspect: ImageAspect) -> [u32; 3] {
    mip_extent(
        request.format.aspect_extent(request.extent, aspect),
        mip_level,
    )
}
fn target_modes(snapshot: &Snapshot, aspects: &[ImageAspect]) -> ResolveModes {
    ResolveModes::of(snapshot.features, aspects)
}

struct ResolveModes {
    depth: Option<u32>,
    stencil: Option<u32>,
}

impl ResolveModes {
    fn of(features: DeviceFeatures, aspects: &[ImageAspect]) -> Self {
        Self {
            depth: aspects
                .contains(&ImageAspect::Depth)
                .then_some(features.depth_resolve_modes),
            stencil: aspects
                .contains(&ImageAspect::Stencil)
                .then_some(features.stencil_resolve_modes),
        }
    }
}

fn resolve_mode_for(
    format: PixelFormat,
    aspect: ImageAspect,
    samples: u32,
    modes: ResolveModes,
) -> ResolveMode {
    match aspect {
        ImageAspect::Color => {
            if samples > 1 && format.is_integer() {
                ResolveMode::AnySample
            } else if samples > 1 {
                ResolveMode::Average
            } else {
                ResolveMode::SampleZero
            }
        }
        ImageAspect::Depth => {
            common_resolve_mode(modes, true, false).unwrap_or(ResolveMode::SampleZero)
        }
        ImageAspect::Stencil => {
            common_resolve_mode(modes, false, true).unwrap_or(ResolveMode::SampleZero)
        }
        ImageAspect::Plane0 | ImageAspect::Plane1 | ImageAspect::Plane2 => ResolveMode::Average,
    }
}

fn common_resolve_mode(
    modes: ResolveModes,
    needs_depth: bool,
    needs_stencil: bool,
) -> Option<ResolveMode> {
    let mut available = u32::MAX;
    if needs_depth {
        available &= modes.depth.unwrap_or(0);
    }
    if needs_stencil {
        available &= modes.stencil.unwrap_or(0);
    }
    for (flag, mode) in [
        (vk::ResolveModeFlags::MIN, ResolveMode::Minimum),
        (vk::ResolveModeFlags::MAX, ResolveMode::Maximum),
        (vk::ResolveModeFlags::SAMPLE_ZERO, ResolveMode::SampleZero),
        (vk::ResolveModeFlags::AVERAGE, ResolveMode::Average),
    ] {
        if available & flag.as_raw() != 0 {
            return Some(mode);
        }
    }
    None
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

fn full_range(aspects: u32, mip_levels: u32, array_layers: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::from_raw(aspects))
        .base_mip_level(0)
        .level_count(mip_levels)
        .base_array_layer(0)
        .layer_count(array_layers)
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
