use std::collections::BTreeMap;
use std::path::Path;

use lampas_capture::CaptureReader;
use lampas_core::{GraphicsApi, ObjectId};
use lampas_model::Record;
use lampas_model::vulkan::{
    CaptureInfo, Command, DescriptorBindingContent, DescriptorContent, DeviceInfo, InstanceInfo,
    Object, PhysicalDeviceInfo, Present, Submission,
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
    #[error("the capture contains no graphics api marker")]
    NoApi,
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
}

#[derive(Clone, Debug)]
pub struct Capture {
    pub api: GraphicsApi,
    pub info: Option<CaptureInfo>,
    pub instance: Option<InstanceInfo>,
    pub physical_devices: Vec<PhysicalDeviceInfo>,
    pub devices: Vec<DeviceInfo>,
    pub objects: ObjectTable,
    pub command_buffers: BTreeMap<ObjectId, Vec<Command>>,
    pub command_buffer_names: BTreeMap<ObjectId, String>,
    pub submissions: Vec<Submission>,
    pub presents: Vec<Present>,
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
            objects: ObjectTable::default(),
            command_buffers: BTreeMap::new(),
            command_buffer_names: BTreeMap::new(),
            submissions: Vec::new(),
            presents: Vec::new(),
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
                Record::ObjectCreated { id, name, object } => {
                    capture.objects.insert(id, name, object);
                }
                Record::ObjectDestroyed(id) => capture.objects.mark_destroyed(id),
                Record::ObjectNamed { id, name } => capture.objects.rename(id, name),
                Record::DescriptorSetUpdated { set, bindings } => {
                    capture.objects.apply_descriptor_write(set, &bindings);
                }
                Record::CommandBuffer { id, name } => {
                    capture.command_buffers.insert(id, Vec::new());
                    capture.command_buffer_names.insert(id, name);
                }
                Record::Command {
                    command_buffer,
                    command,
                } => {
                    capture
                        .command_buffers
                        .entry(command_buffer)
                        .or_default()
                        .push(command);
                }
                Record::Submit(submission) => capture.submissions.push(submission),
                Record::Present(present) => capture.presents.push(present),
                Record::FrameBegin(index) => capture.frame_begin = Some(index),
                Record::FrameEnd(index) => capture.frame_end = Some(index),
                Record::Warning(message) => capture.warnings.push(message),
            }
        }
        let stats = reader.stats();
        capture.stored_bytes = stats.stored_bytes;
        capture.chunks = stats.chunks;
        if capture.submissions.is_empty() && capture.presents.is_empty() {
            return Err(Error::NoFrame);
        }
        Ok(capture)
    }

    pub fn frame_index(&self) -> Option<u32> {
        self.frame_end.or(self.frame_begin)
    }

    pub fn commands(&self, command_buffer: ObjectId) -> Option<&[Command]> {
        self.command_buffers
            .get(&command_buffer)
            .map(|commands| commands.as_slice())
    }

    pub fn object_label(&self, id: ObjectId) -> String {
        match self.objects.get(id) {
            Some(entry) if !entry.name.is_empty() => entry.name.clone(),
            Some(entry) => format!("#{} {}", entry.id, entry.object.kind().name()),
            None => format!("#{id}"),
        }
    }

    pub fn descriptor_label(&self, id: ObjectId, binding: u32, array_index: u32) -> String {
        let Some(bindings) = self.objects.descriptor_content(id) else {
            return String::new();
        };
        let Some(binding) = bindings
            .iter()
            .find(|entry| entry.binding == binding && entry.array_index == array_index)
        else {
            return String::new();
        };
        match &binding.content {
            DescriptorContent::Unused => String::new(),
            DescriptorContent::Buffer {
                buffer,
                offset,
                size,
            } => {
                format!("{} +{offset} ({size} B)", self.object_label(*buffer))
            }
            DescriptorContent::Image { view, sampler, .. } => {
                let sampler = sampler
                    .map(|sampler| format!(", {}", self.object_label(sampler)))
                    .unwrap_or_default();
                format!("{}{sampler}", self.object_label(*view))
            }
            DescriptorContent::TexelBuffer { view } => self.object_label(*view),
        }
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
}
