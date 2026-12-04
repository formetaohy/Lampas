use std::collections::BTreeMap;
use std::path::Path;

use lampas_capture::CaptureReader;
use lampas_core::{GraphicsApi, ObjectId};
use lampas_model::Record;
use lampas_model::vulkan::{
    CaptureInfo, Command, Content, DescriptorBindingContent, DescriptorContent, DeviceInfo,
    InstanceInfo, Object, PhysicalDeviceInfo, Present, QueueInfo, Recording, Submission,
};
use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("capture failure: {0}")]
    Capture(#[from] lampas_capture::Error),
    #[error("capture record failure: {0}")]
    Model(#[from] lampas_model::Error),
    #[error("io failure: {0}")]
    Io(#[from] std::io::Error),
    #[error("the capture contains no frame")]
    NoFrame,
    #[error("record {chunk} failed to decode: {source}")]
    Record {
        chunk: lampas_capture::ChunkId,
        source: lampas_model::Error,
    },
}

#[derive(Clone, Debug)]
pub struct ObjectEntry {
    pub id: ObjectId,
    pub name: String,
    pub object: Object,
    pub bindings: Vec<DescriptorBindingContent>,
    pub destroyed: bool,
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

    pub fn insert(&mut self, id: ObjectId, name: String, object: Object) {
        self.entries.insert(
            id,
            ObjectEntry {
                id,
                name,
                object,
                bindings: Vec::new(),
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

    pub fn apply_descriptor_write(&mut self, id: ObjectId, bindings: &[DescriptorBindingContent]) {
        let Some(entry) = self.entries.get_mut(&id) else {
            return;
        };
        for binding in bindings {
            match entry.bindings.iter_mut().find(|existing| {
                existing.binding == binding.binding && existing.array_index == binding.array_index
            }) {
                Some(existing) => existing.content = binding.content.clone(),
                None => entry.bindings.push(binding.clone()),
            }
        }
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
    Present(Present),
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
    pub recordings: BTreeMap<u32, ObjectId>,
    pub commands: BTreeMap<u32, Vec<Command>>,
    pub contents: BTreeMap<ObjectId, Content>,
    pub image_layouts: BTreeMap<ObjectId, u32>,
    pub frame_ops: Vec<FrameOp>,
    pub warnings: Vec<String>,
    pub frame_begin: Option<u32>,
    pub frame_end: Option<u32>,
    pub stored_bytes: u64,
    pub chunks: u64,
}

impl Capture {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let mut reader = CaptureReader::open(path)?;
        let api = reader.api();
        let mut capture = Self {
            api,
            info: None,
            instance: None,
            physical_devices: Vec::new(),
            devices: Vec::new(),
            queues: BTreeMap::new(),
            objects: ObjectTable::default(),
            recordings: BTreeMap::new(),
            commands: BTreeMap::new(),
            contents: BTreeMap::new(),
            image_layouts: BTreeMap::new(),
            frame_ops: Vec::new(),
            warnings: Vec::new(),
            frame_begin: None,
            frame_end: None,
            stored_bytes: 0,
            chunks: 0,
        };
        let mut physical_device_index: BTreeMap<u32, usize> = BTreeMap::new();
        while let Some(chunk) = reader.next_chunk()? {
            let record = Record::decode(chunk.id, &chunk.data).map_err(|source| Error::Record {
                chunk: chunk.id,
                source,
            })?;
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
                Record::ObjectCreated { id, name, object } => {
                    capture.objects.insert(id, name, object);
                }
                Record::ObjectDestroyed(id) => capture.objects.mark_destroyed(id),
                Record::ObjectNamed { id, name } => capture.objects.rename(id, name),
                Record::DescriptorSetUpdated { set, bindings } => {
                    capture.objects.apply_descriptor_write(set, &bindings);
                }
                Record::ImageState(state) => {
                    capture.image_layouts.insert(state.image, state.layout);
                }
                Record::Content(content) => {
                    capture.contents.insert(content.resource(), content);
                }
                Record::CommandBuffer { id, recording } => {
                    capture.recordings.insert(recording, id);
                    capture.commands.entry(recording).or_default();
                }
                Record::Command { recording, command } => {
                    capture.commands.entry(recording).or_default().push(command);
                }
                Record::Submit(submission) => {
                    capture.frame_ops.push(FrameOp::Submit(submission));
                }
                Record::Present(present) => {
                    capture.frame_ops.push(FrameOp::Present(present));
                }
                Record::FrameBegin(index) => capture.frame_begin = Some(index),
                Record::FrameEnd(index) => capture.frame_end = Some(index),
                Record::Warning(message) => capture.warnings.push(message),
            }
        }
        let stats = reader.stats();
        capture.stored_bytes = stats.stored_bytes;
        capture.chunks = stats.chunks;
        if capture.frame_ops.is_empty() {
            return Err(Error::NoFrame);
        }
        Ok(capture)
    }

    pub fn frame_index(&self) -> Option<u32> {
        self.frame_end.or(self.frame_begin)
    }

    pub fn submissions(&self) -> impl Iterator<Item = &Submission> {
        self.frame_ops
            .iter()
            .filter_map(|operation| match operation {
                FrameOp::Submit(submission) => Some(submission),
                FrameOp::Present(_) => None,
            })
    }

    pub fn presents(&self) -> impl Iterator<Item = &Present> {
        self.frame_ops
            .iter()
            .filter_map(|operation| match operation {
                FrameOp::Present(present) => Some(present),
                FrameOp::Submit(_) => None,
            })
    }

    pub fn presented_image(&self) -> Option<ObjectId> {
        self.presents().last().map(|present| present.image)
    }

    pub fn commands(&self, recording: u32) -> Option<&[Command]> {
        self.commands
            .get(&recording)
            .map(|commands| commands.as_slice())
    }

    pub fn recording_buffer(&self, recording: u32) -> Option<ObjectId> {
        self.recordings.get(&recording).copied()
    }

    pub fn content(&self, id: ObjectId) -> Option<&Content> {
        self.contents.get(&id)
    }

    pub fn image_layout(&self, id: ObjectId) -> Option<u32> {
        self.image_layouts.get(&id).copied()
    }

    pub fn object_label(&self, id: ObjectId) -> String {
        match self.objects.get(id) {
            Some(entry) if !entry.name.is_empty() => entry.name.clone(),
            Some(entry) => format!("#{} {}", entry.id, entry.object.kind().name()),
            None => format!("#{id}"),
        }
    }

    pub fn buffer_span(&self, id: ObjectId) -> Option<u64> {
        match self.objects.get(id).map(|entry| &entry.object) {
            Some(Object::Buffer(buffer)) => Some(buffer.size),
            _ => None,
        }
    }

    pub fn descriptor_content(
        &self,
        set: ObjectId,
        binding: u32,
        array_index: u32,
    ) -> Option<&DescriptorContent> {
        self.objects
            .descriptor_content(set)?
            .iter()
            .find(|entry| entry.binding == binding && entry.array_index == array_index)
            .map(|entry| &entry.content)
    }

    pub fn dynamic_index(&self, set: ObjectId, binding: u32) -> Option<u32> {
        let Some(Object::DescriptorSet(descriptor_set)) =
            self.objects.get(set).map(|entry| &entry.object)
        else {
            return None;
        };
        let Some(Object::DescriptorSetLayout(layout)) = self
            .objects
            .get(descriptor_set.layout)
            .map(|entry| &entry.object)
        else {
            return None;
        };
        layout
            .bindings
            .iter()
            .filter(|candidate| is_dynamic(candidate.descriptor_type))
            .position(|candidate| candidate.binding == binding)
            .map(|position| position as u32)
    }

    pub fn descriptor_label(
        &self,
        set: ObjectId,
        binding: u32,
        array_index: u32,
        dynamic: u32,
    ) -> String {
        let Some(content) = self.descriptor_content(set, binding, array_index) else {
            return String::new();
        };
        match content {
            DescriptorContent::Unused => String::new(),
            DescriptorContent::Buffer {
                buffer,
                offset,
                size,
            } => format!(
                "{} +{} ({size} B)",
                self.object_label(*buffer),
                offset + u64::from(dynamic)
            ),
            DescriptorContent::Image { view, sampler, .. } => {
                let sampler = sampler
                    .map(|sampler| format!(", {}", self.object_label(sampler)))
                    .unwrap_or_default();
                format!("{}{sampler}", self.object_label(*view))
            }
            DescriptorContent::TexelBuffer { view } => self.object_label(*view),
        }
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
}
