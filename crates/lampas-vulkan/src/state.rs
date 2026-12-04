use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use crate::host::CaptureRequest;
use ash::vk::{self, Handle};
use lampas_capture::{CaptureWriter, ChunkStream, Mark};
use lampas_core::{GraphicsApi, ObjectAllocator, ObjectId, ObjectKind};
use lampas_model::Record;
use lampas_model::vulkan::{
    CaptureInfo, Command, DeviceInfo, InstanceInfo, MemoryHeap, Object, PhysicalDeviceInfo,
    Present, Submission,
};

use crate::ffi::{DeviceNext, InstanceNext};

#[derive(Clone, Copy)]
pub struct InstanceData {
    pub next: InstanceNext,
}

pub struct DeviceData {
    pub next: Arc<DeviceNext>,
}

pub struct CommandBufferData {
    pub id: ObjectId,
    pub next: Arc<DeviceNext>,
    pub stream: ChunkStream,
}

#[derive(Clone, Copy)]
pub struct SwapchainTemplate {
    pub format: u32,
    pub extent: [u32; 2],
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
        }
    }
}

pub struct Layer {
    request: Option<CaptureRequest>,
    objects: ChunkStream,
    frames: ChunkStream,
    frame_mark: Mark,
    frame_open: bool,
    present_count: u32,
    finished: bool,
    instances: HashMap<usize, InstanceData>,
    devices: HashMap<usize, DeviceData>,
    command_buffers: HashMap<usize, CommandBufferData>,
    queues: HashMap<usize, Arc<DeviceNext>>,
    physical_devices: HashMap<usize, PhysicalDeviceData>,
    physical_device_instances: HashMap<usize, vk::Instance>,
    swapchains: HashMap<usize, SwapchainTemplate>,
    object_ids: HashMap<(ObjectKind, usize), ObjectId>,
    allocator: ObjectAllocator,
    warnings: HashSet<String>,
}

impl Layer {
    fn new() -> Self {
        let request = match CaptureRequest::from_environment() {
            Ok(request) => request,
            Err(error) => {
                eprintln!("lampas: layer configuration rejected: {error}");
                None
            }
        };
        Self {
            request,
            objects: ChunkStream::new(),
            frames: ChunkStream::new(),
            frame_mark: ChunkStream::new().mark(),
            frame_open: false,
            present_count: 0,
            finished: false,
            instances: HashMap::new(),
            devices: HashMap::new(),
            command_buffers: HashMap::new(),
            queues: HashMap::new(),
            physical_devices: HashMap::new(),
            physical_device_instances: HashMap::new(),
            swapchains: HashMap::new(),
            object_ids: HashMap::new(),
            allocator: ObjectAllocator::default(),
            warnings: HashSet::new(),
        }
    }

    pub fn capturing(&self) -> bool {
        self.request.is_some() && !self.finished
    }

    pub fn register_instance(&mut self, instance: vk::Instance, next: InstanceNext) {
        self.instances
            .insert(instance.as_raw() as usize, InstanceData { next });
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
        if self.instances.len() == 1 {
            return self
                .instances
                .keys()
                .next()
                .map(|key| vk::Instance::from_raw(*key as u64));
        }
        None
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

    pub fn register_device(&mut self, device: vk::Device, data: DeviceData) {
        self.devices.insert(device.as_raw() as usize, data);
    }

    pub fn device_next(&self, device: vk::Device) -> Option<Arc<DeviceNext>> {
        self.devices
            .get(&(device.as_raw() as usize))
            .map(|data| Arc::clone(&data.next))
    }

    pub fn command_buffer_next(
        &self,
        command_buffer: vk::CommandBuffer,
    ) -> Option<Arc<DeviceNext>> {
        self.command_buffers
            .get(&(command_buffer.as_raw() as usize))
            .map(|data| Arc::clone(&data.next))
    }

    pub fn register_swapchain_template(
        &mut self,
        swapchain: vk::SwapchainKHR,
        template: SwapchainTemplate,
    ) {
        self.swapchains
            .insert(swapchain.as_raw() as usize, template);
    }

    pub fn swapchain_template(&self, swapchain: vk::SwapchainKHR) -> Option<SwapchainTemplate> {
        self.swapchains.get(&(swapchain.as_raw() as usize)).copied()
    }

    pub fn register_queue(&mut self, queue: vk::Queue, next: Arc<DeviceNext>) {
        self.queues.insert(queue.as_raw() as usize, next);
    }

    pub fn queue_next(&self, queue: vk::Queue) -> Option<Arc<DeviceNext>> {
        self.queues.get(&(queue.as_raw() as usize)).map(Arc::clone)
    }

    pub fn record(&mut self, record: Record) {
        if !self.capturing() {
            return;
        }
        let payload = record
            .encode()
            .expect("lampas capture record encoding must succeed");
        self.objects
            .push(record.chunk_id(), &payload)
            .expect("lampas capture stream append must succeed");
    }

    pub fn warning(&mut self, message: String) {
        if self.warnings.insert(message.clone()) {
            eprintln!("lampas: {message}");
            self.record(Record::Warning(message));
        }
    }

    pub fn allocate_object(&mut self, kind: ObjectKind, handle: usize) -> ObjectId {
        let id = self.allocator.allocate();
        self.object_ids.insert((kind, handle), id);
        id
    }

    pub fn object_id(&mut self, kind: ObjectKind, handle: usize) -> ObjectId {
        if let Some(id) = self.object_ids.get(&(kind, handle)) {
            return *id;
        }
        self.warning(format!(
            "capture referenced an unknown {} handle (vk:0x{handle:x})",
            kind.name()
        ));
        self.allocate_object(kind, handle)
    }

    pub fn object_known(&self, kind: ObjectKind, handle: usize) -> bool {
        self.object_ids.contains_key(&(kind, handle))
    }

    pub fn register_object(
        &mut self,
        kind: ObjectKind,
        handle: usize,
        name: String,
        object: Object,
    ) -> ObjectId {
        let id = self.allocate_object(kind, handle);
        self.record(Record::ObjectCreated { id, name, object });
        id
    }

    pub fn destroy_object(&mut self, kind: ObjectKind, handle: usize) {
        if let Some(id) = self.object_ids.remove(&(kind, handle)) {
            self.record(Record::ObjectDestroyed(id));
        }
    }

    pub fn name_object(&mut self, kind: ObjectKind, handle: usize, name: String) {
        if let Some(id) = self.object_ids.get(&(kind, handle)).copied() {
            self.record(Record::ObjectNamed { id, name });
        }
    }

    pub fn record_instance_info(&mut self, info: InstanceInfo) {
        self.record(Record::Instance(info));
    }

    pub fn record_capture_info(&mut self, info: CaptureInfo) {
        self.record(Record::CaptureInfo(info));
    }

    pub fn record_device_info(&mut self, info: DeviceInfo) {
        self.record(Record::Device(info));
    }

    pub fn register_command_buffer(
        &mut self,
        command_buffer: vk::CommandBuffer,
        id: ObjectId,
        next: Arc<DeviceNext>,
    ) {
        self.command_buffers.insert(
            command_buffer.as_raw() as usize,
            CommandBufferData {
                id,
                next,
                stream: ChunkStream::new(),
            },
        );
    }

    pub fn begin_command_buffer_record(&mut self, command_buffer: vk::CommandBuffer, name: String) {
        if !self.capturing() {
            return;
        }
        let Some(data) = self
            .command_buffers
            .get_mut(&(command_buffer.as_raw() as usize))
        else {
            self.warning("capture began an unknown command buffer".to_owned());
            return;
        };
        data.stream = ChunkStream::new();
        let record = Record::CommandBuffer { id: data.id, name };
        let payload = record
            .encode()
            .expect("lampas command buffer record encoding must succeed");
        data.stream
            .push(record.chunk_id(), &payload)
            .expect("lampas command buffer stream append must succeed");
    }

    pub fn free_command_buffer(&mut self, command_buffer: vk::CommandBuffer) {
        self.command_buffers
            .remove(&(command_buffer.as_raw() as usize));
    }

    pub fn record_command(&mut self, command_buffer: vk::CommandBuffer, command: Command) {
        if !self.capturing() {
            return;
        }
        let Some(data) = self
            .command_buffers
            .get_mut(&(command_buffer.as_raw() as usize))
        else {
            self.warning("capture recorded a command on an unknown command buffer".to_owned());
            return;
        };
        let record = Record::Command {
            command_buffer: data.id,
            command,
        };
        let payload = record
            .encode()
            .expect("lampas command encoding must succeed");
        data.stream
            .push(record.chunk_id(), &payload)
            .expect("lampas command stream append must succeed");
    }

    pub fn record_submit(&mut self, submission: Submission) {
        if !self.capturing() {
            return;
        }
        self.ensure_frame_open();
        self.push_frame_record(Record::Submit(submission));
    }

    pub fn record_present(&mut self, swapchain: ObjectId, image_index: u32) {
        if !self.capturing() {
            return;
        }
        self.ensure_frame_open();
        let present = Present {
            swapchain,
            image_index,
            frame_index: self.present_count + 1,
        };
        self.push_frame_record(Record::Present(present));
        self.present_count += 1;
        if self.present_count
            == self
                .request
                .as_ref()
                .map(|request| request.frame)
                .unwrap_or(1)
        {
            self.finish();
        } else {
            self.frames.truncate(self.frame_mark);
            self.frame_open = false;
        }
    }

    fn ensure_frame_open(&mut self) {
        if self.frame_open {
            return;
        }
        self.frame_mark = self.frames.mark();
        self.extend_frame_stream(Record::FrameBegin(self.present_count + 1));
        self.frame_open = true;
    }

    fn push_frame_record(&mut self, record: Record) {
        self.extend_frame_stream(record);
    }

    fn extend_frame_stream(&mut self, record: Record) {
        let payload = record
            .encode()
            .expect("lampas frame record encoding must succeed");
        self.frames
            .push(record.chunk_id(), &payload)
            .expect("lampas frame stream append must succeed");
    }

    fn finish(&mut self) {
        self.finished = true;
        let Some(path) = self.request.as_ref().map(|request| request.path.clone()) else {
            return;
        };
        match self.write_capture(&path) {
            Ok(path) => eprintln!("lampas: capture written to {}", path.display()),
            Err(error) => eprintln!("lampas: capture failed: {error}"),
        }
        self.objects = ChunkStream::new();
        self.frames = ChunkStream::new();
    }

    fn write_capture(
        &self,
        path: &std::path::Path,
    ) -> Result<std::path::PathBuf, lampas_capture::Error> {
        let mut writer = CaptureWriter::create(path, GraphicsApi::Vulkan)?;
        writer.append(&self.objects)?;
        let mut buffers: Vec<(u32, &ChunkStream)> = self
            .command_buffers
            .values()
            .map(|data| (data.id.raw(), &data.stream))
            .collect();
        buffers.sort_by_key(|(id, _)| *id);
        for (_, stream) in buffers {
            writer.append(stream)?;
        }
        writer.append(&self.frames)?;
        writer.finish()
    }
}

static LAYER: OnceLock<Mutex<Layer>> = OnceLock::new();

pub fn layer() -> MutexGuard<'static, Layer> {
    LAYER
        .get_or_init(|| Mutex::new(Layer::new()))
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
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
    let layer = layer();
    let next = layer.command_buffer_next(command_buffer);
    drop(layer);
    next
}

pub fn queue_next(queue: vk::Queue) -> Option<Arc<DeviceNext>> {
    let layer = layer();
    let next = layer.queue_next(queue);
    drop(layer);
    next
}

pub fn instance_for_physical_device(physical_device: vk::PhysicalDevice) -> Option<vk::Instance> {
    let layer = layer();
    let instance = layer.instance_for_physical_device(physical_device);
    drop(layer);
    instance
}
