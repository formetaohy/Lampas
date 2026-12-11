use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};
use lampas_format::Category;
use lampas_format::ChunkId;
use lampas_format::ids;

use crate::codec::{get_vec, put_vec};
use crate::error::Result;
use crate::vulkan::Command;
use crate::vulkan::content::{ContentSamples, ContentSnapshot, ContentStage};
use crate::vulkan::layout::ImageLayout;
use crate::vulkan::{
    Acquire, CaptureInfo, DescriptorBindingContent, DescriptorSetContent, DeviceInfo, HostEvent,
    InstanceInfo, MemoryBinding, Object, PhysicalDeviceInfo, Present, QueueInfo, RecordingBegin,
    Submission,
};

#[derive(Clone, Copy, Debug)]
pub struct CommandRun {
    pub recording: u32,
    pub offset: u64,
    pub commands: u32,
}

impl CommandRun {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.recording);
        writer.u64(self.offset);
        writer.u32(self.commands);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            recording: reader.u32()?,
            offset: reader.u64()?,
            commands: reader.u32()?,
        })
    }
}

pub const COMMAND_BLOCK_TARGET_BYTES: usize = 256 << 10;

pub struct CommandBlockEncoder {
    writer: Writer,
    commands: usize,
    bytes: usize,
}

impl CommandBlockEncoder {
    pub const HEADER_BYTES: usize = 8;

    pub fn new(recording: u32) -> Self {
        Self::with_capacity(recording, 0)
    }

    pub fn with_capacity(recording: u32, capacity: usize) -> Self {
        let mut writer = Writer::with_capacity(capacity.max(Self::HEADER_BYTES));
        writer.u32(recording);
        writer.u32(0);
        Self {
            writer,
            commands: 0,
            bytes: 0,
        }
    }

    pub fn commands(&self) -> usize {
        self.commands
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn emit<R>(&mut self, write: impl FnOnce(&mut Writer) -> R) -> R {
        let marker = self.writer.len();
        self.writer.u32(0);
        let result = write(&mut self.writer);
        let length = self.writer.len() - marker - 4;
        let length = u32::try_from(length).expect("lampas command fits the capture format");
        self.writer
            .patch_u32(marker, length)
            .expect("lampas command length patch must succeed");
        self.bytes += length as usize;
        self.commands += 1;
        result
    }

    pub fn finish(mut self) -> Vec<u8> {
        let commands =
            u32::try_from(self.commands).expect("lampas command count fits the capture format");
        self.writer
            .patch_u32(4, commands)
            .expect("lampas command count patch must succeed");
        self.writer.finish()
    }
}

pub struct CommandBlockDecoder {
    data: Vec<u8>,
    position: usize,
    remaining: usize,
    recording: u32,
}

impl CommandBlockDecoder {
    pub fn new(data: Vec<u8>) -> Result<Self> {
        let mut reader = Reader::new(&data);
        let recording = reader.u32()?;
        let remaining = reader.count()?;
        let position = reader.position();
        Ok(Self {
            data,
            position,
            remaining,
            recording,
        })
    }

    pub fn recording(&self) -> u32 {
        self.recording
    }

    pub fn remaining(&self) -> usize {
        self.remaining
    }
}

impl Iterator for CommandBlockDecoder {
    type Item = Result<Command>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let mut reader = Reader::new(&self.data[self.position..]);
        let result = (|| {
            let length = reader.count()?;
            let body = reader.slice(length)?;
            Command::decode(&mut Reader::new(body))
        })();
        self.position += reader.position();
        Some(result)
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl ExactSizeIterator for CommandBlockDecoder {}

pub struct CommandBlockScanner<'a> {
    data: &'a [u8],
    position: usize,
    remaining: usize,
}

impl<'a> CommandBlockScanner<'a> {
    pub fn new(data: &'a [u8]) -> Result<(Self, u32)> {
        let mut reader = Reader::new(data);
        let recording = reader.u32()?;
        let commands = reader.count()?;
        let position = reader.position();
        Ok((
            Self {
                data,
                position,
                remaining: commands,
            },
            recording,
        ))
    }

    pub fn entries(&self) -> usize {
        self.remaining
    }
}

impl<'a> Iterator for CommandBlockScanner<'a> {
    type Item = Result<&'a [u8]>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        self.remaining -= 1;
        let start = self.position;
        let mut reader = Reader::new(&self.data[start..]);
        let result: Result<&'a [u8]> = (|| {
            let length = reader.count()?;
            reader.slice(length)?;
            Ok(&self.data[start..start + reader.position()])
        })();
        match result {
            Ok(bytes) => {
                self.position += reader.position();
                Some(Ok(bytes))
            }
            Err(error) => {
                self.remaining = 0;
                Some(Err(error))
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining, Some(self.remaining))
    }
}

impl<'a> ExactSizeIterator for CommandBlockScanner<'a> {}

#[derive(Clone, Debug)]
pub enum Record {
    CaptureInfo(CaptureInfo),
    Instance(InstanceInfo),
    PhysicalDevice(PhysicalDeviceInfo),
    Device(DeviceInfo),
    Queue(QueueInfo),
    ObjectCreated {
        id: ObjectId,
        device: Option<u32>,
        name: String,
        object: Box<Object>,
    },
    ObjectDestroyed(ObjectId),
    ObjectNamed {
        id: ObjectId,
        name: String,
    },
    ObjectMemory {
        id: ObjectId,
        binding: MemoryBinding,
    },
    BufferAddress {
        buffer: ObjectId,
        address: u64,
    },
    DescriptorSetSnapshot {
        set: ObjectId,
        sequence: u64,
        bindings: Vec<DescriptorBindingContent>,
    },
    DescriptorBufferSet {
        buffer: ObjectId,
        offset: u64,
        layout: ObjectId,
        sequence: u64,
        set: DescriptorSetContent,
    },
    ImageLayout(ImageLayout),
    LinearImageMemory(crate::vulkan::layout::LinearImageMemory),
    SparseImageMemory(crate::vulkan::SparseImageMemory),
    SparseBufferMemory(crate::vulkan::SparseBufferMemory),
    Content(ContentSnapshot),
    ContentHeader {
        resource: ObjectId,
        stage: ContentStage,
        frame: u32,
    },
    ContentSummary {
        resource: ObjectId,
        stage: ContentStage,
        frame: u32,
        bytes: u64,
        source_samples: u32,
        samples: ContentSamples,
    },
    CommandBuffer {
        id: ObjectId,
        recording: u32,
        level: u32,
        begin: RecordingBegin,
    },
    CommandIndex {
        runs: Vec<CommandRun>,
    },
    Submit(Submission),
    Acquire(Acquire),
    Present(Present),
    HostEvent(HostEvent),
    EventStates(crate::vulkan::EventStates),
    QueryPoolReset(crate::vulkan::QueryPoolReset),
    FrameBegin(u32),
    FrameEnd(u32),
    QueryResult(crate::vulkan::query::QueryResult),
    QueryClock(crate::vulkan::query::QueryClock),
    ShaderGroupHandles {
        pipeline: ObjectId,
        first: u32,
        groups: u32,
        data: Vec<u8>,
    },
    AccelerationStructureBuilds {
        structure: ObjectId,
        builds: Vec<crate::vulkan::AccelerationStructureBuild>,
    },
    SparseBind(crate::vulkan::SparseBind),
    HostImage(crate::vulkan::HostImageEvent),
    HostWrite(crate::vulkan::HostWrite),
    Indirect2Layout {
        recording: u32,
        command: u32,
        dispatch: crate::vulkan::Indirect2Dispatch,
    },
    ReplayBlocker(String),
    CaptureOverhead(crate::vulkan::CaptureOverhead),
    Warning(String),
}

impl Record {
    pub fn chunk_id(&self) -> ChunkId {
        match self {
            Self::CaptureInfo(_) => ids::CAPTURE_INFO,
            Self::Instance(_) => ids::INSTANCE,
            Self::PhysicalDevice(_) => ids::PHYSICAL_DEVICE,
            Self::Device(_) => ids::DEVICE,
            Self::Queue(_) => ids::QUEUE,
            Self::ObjectCreated { .. } => ids::OBJECT_CREATED,
            Self::ObjectDestroyed(_) => ids::OBJECT_DESTROYED,
            Self::ObjectNamed { .. } => ids::OBJECT_NAMED,
            Self::ObjectMemory { .. } => ids::OBJECT_MEMORY,
            Self::BufferAddress { .. } => ids::BUFFER_ADDRESS,
            Self::DescriptorSetSnapshot { .. } => ids::DESCRIPTOR_WRITE,
            Self::DescriptorBufferSet { .. } => ids::DESCRIPTOR_BUFFER_SET,
            Self::ImageLayout(_) => ids::IMAGE_STATE,
            Self::LinearImageMemory(_) => ids::IMAGE_MEMORY,
            Self::SparseImageMemory(_) => ids::SPARSE_IMAGE_MEMORY,
            Self::SparseBufferMemory(_) => ids::SPARSE_BUFFER_MEMORY,
            Self::Content(_) => ids::CONTENT,
            Self::ContentHeader { .. } => ids::CONTENT_HEADER,
            Self::ContentSummary { .. } => ids::CONTENT_SUMMARY,
            Self::CommandBuffer { .. } => ids::COMMAND_BUFFER,
            Self::CommandIndex { .. } => ids::COMMAND_INDEX,
            Self::Submit(_) => ids::SUBMIT,
            Self::Acquire(_) => ids::ACQUIRE,
            Self::Present(_) => ids::PRESENT,
            Self::HostEvent(_) => ids::HOST_EVENT,
            Self::EventStates(_) => ids::EVENT_STATES,
            Self::QueryPoolReset(_) => ids::QUERY_POOL_RESET,
            Self::FrameBegin(_) => ids::FRAME_BEGIN,
            Self::FrameEnd(_) => ids::FRAME_END,
            Self::QueryResult(_) => ids::QUERY_RESULT,
            Self::QueryClock(_) => ids::QUERY_CLOCK,
            Self::ShaderGroupHandles { .. } => ids::SHADER_GROUP_HANDLES,
            Self::AccelerationStructureBuilds { .. } => ids::ACCELERATION_STRUCTURE_BUILDS,
            Self::SparseBind(_) => ids::SPARSE_BIND,
            Self::HostImage(_) => ids::HOST_IMAGE,
            Self::HostWrite(_) => ids::HOST_WRITE,
            Self::Indirect2Layout { .. } => ids::INDIRECT2_LAYOUT,
            Self::ReplayBlocker(_) => ids::REPLAY_BLOCKER,
            Self::CaptureOverhead(_) => ids::CAPTURE_OVERHEAD,
            Self::Warning(_) => ids::WARNING,
        }
    }

    pub fn category(&self) -> Category {
        match self {
            Self::CommandBuffer { .. } | Self::CommandIndex { .. } => Category::Command,
            Self::Content(snapshot) => snapshot.content.category(),
            _ => Category::Metadata,
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut writer = Writer::new();
        match self {
            Self::CaptureInfo(info) => info.encode(&mut writer)?,
            Self::Instance(info) => info.encode(&mut writer)?,
            Self::PhysicalDevice(info) => info.encode(&mut writer)?,
            Self::Device(info) => info.encode(&mut writer)?,
            Self::Queue(info) => info.encode(&mut writer)?,
            Self::ObjectCreated {
                id,
                device,
                name,
                object,
            } => {
                writer.u32(id.raw());
                crate::codec::put_option_u32(&mut writer, *device);
                writer.string(name)?;
                object.encode(&mut writer)?;
            }
            Self::ObjectDestroyed(id) => writer.u32(id.raw()),
            Self::ObjectNamed { id, name } => {
                writer.u32(id.raw());
                writer.string(name)?;
            }
            Self::ObjectMemory { id, binding } => {
                writer.u32(id.raw());
                binding.encode(&mut writer);
            }
            Self::BufferAddress { buffer, address } => {
                writer.u32(buffer.raw());
                writer.u64(*address);
            }
            Self::DescriptorSetSnapshot {
                set,
                sequence,
                bindings,
            } => {
                writer.u32(set.raw());
                writer.u64(*sequence);
                put_vec(&mut writer, bindings, |writer, binding| {
                    binding.encode(writer)
                })?;
            }
            Self::DescriptorBufferSet {
                buffer,
                offset,
                layout,
                sequence,
                set,
            } => {
                writer.u32(buffer.raw());
                writer.u64(*offset);
                writer.u32(layout.raw());
                writer.u64(*sequence);
                set.encode(&mut writer)?;
            }
            Self::ImageLayout(layout) => layout.encode(&mut writer)?,
            Self::LinearImageMemory(memory) => memory.encode(&mut writer)?,
            Self::SparseImageMemory(memory) => memory.encode(&mut writer)?,
            Self::SparseBufferMemory(memory) => memory.encode(&mut writer),
            Self::Content(content) => content.encode_into(&mut writer)?,
            Self::ContentHeader {
                resource,
                stage,
                frame,
            } => {
                writer.u32(resource.raw());
                writer.u32(*frame);
                stage.encode(&mut writer);
            }
            Self::ContentSummary {
                resource,
                stage,
                frame,
                bytes,
                source_samples,
                samples,
            } => {
                writer.u32(resource.raw());
                writer.u32(*frame);
                stage.encode(&mut writer);
                writer.u64(*bytes);
                writer.u32(*source_samples);
                samples.encode(&mut writer);
            }
            Self::CommandBuffer {
                id,
                recording,
                level,
                begin,
            } => {
                writer.u32(id.raw());
                writer.u32(*recording);
                writer.u32(*level);
                begin.encode(&mut writer)?;
            }
            Self::CommandIndex { runs } => {
                put_vec(&mut writer, runs, |writer, run| {
                    run.encode(writer);
                    Ok(())
                })?;
            }
            Self::Submit(submission) => submission.encode(&mut writer)?,
            Self::Acquire(acquire) => acquire.encode(&mut writer)?,
            Self::Present(present) => present.encode(&mut writer)?,
            Self::HostEvent(event) => event.encode(&mut writer)?,
            Self::EventStates(states) => states.encode(&mut writer)?,
            Self::QueryPoolReset(reset) => reset.encode(&mut writer),
            Self::FrameBegin(index) | Self::FrameEnd(index) => writer.u32(*index),
            Self::QueryResult(result) => result.encode(&mut writer)?,
            Self::QueryClock(clock) => clock.encode(&mut writer)?,
            Self::ShaderGroupHandles {
                pipeline,
                first,
                groups,
                data,
            } => {
                writer.u32(pipeline.raw());
                writer.u32(*first);
                writer.u32(*groups);
                writer.count(data.len())?;
                writer.bytes(data);
            }
            Self::AccelerationStructureBuilds { structure, builds } => {
                writer.u32(structure.raw());
                put_vec(&mut writer, builds, crate::vulkan::command::put_build)?;
            }
            Self::SparseBind(bind) => bind.encode(&mut writer)?,
            Self::HostImage(event) => event.encode(&mut writer)?,
            Self::HostWrite(write) => write.encode(&mut writer)?,
            Self::Indirect2Layout {
                recording,
                command,
                dispatch,
            } => {
                writer.u32(*recording);
                writer.u32(*command);
                crate::vulkan::command::put_indirect2(&mut writer, dispatch);
            }
            Self::ReplayBlocker(reason) => writer.string(reason)?,
            Self::CaptureOverhead(overhead) => overhead.encode(&mut writer),
            Self::Warning(message) => writer.string(message)?,
        }
        Ok(writer.finish())
    }

    pub fn decode(id: ChunkId, data: &[u8]) -> Result<Self> {
        let mut reader = Reader::new(data);
        let record = if id == ids::CAPTURE_INFO {
            Self::CaptureInfo(CaptureInfo::decode(&mut reader)?)
        } else if id == ids::INSTANCE {
            Self::Instance(InstanceInfo::decode(&mut reader)?)
        } else if id == ids::PHYSICAL_DEVICE {
            Self::PhysicalDevice(PhysicalDeviceInfo::decode(&mut reader)?)
        } else if id == ids::DEVICE {
            Self::Device(DeviceInfo::decode(&mut reader)?)
        } else if id == ids::QUEUE {
            Self::Queue(QueueInfo::decode(&mut reader)?)
        } else if id == ids::OBJECT_CREATED {
            Self::ObjectCreated {
                id: ObjectId::from_raw(reader.u32()?),
                device: crate::codec::get_option_u32(&mut reader)?,
                name: reader.string()?,
                object: Box::new(Object::decode(&mut reader)?),
            }
        } else if id == ids::OBJECT_DESTROYED {
            Self::ObjectDestroyed(ObjectId::from_raw(reader.u32()?))
        } else if id == ids::OBJECT_NAMED {
            Self::ObjectNamed {
                id: ObjectId::from_raw(reader.u32()?),
                name: reader.string()?,
            }
        } else if id == ids::OBJECT_MEMORY {
            Self::ObjectMemory {
                id: ObjectId::from_raw(reader.u32()?),
                binding: MemoryBinding::decode(&mut reader)?,
            }
        } else if id == ids::BUFFER_ADDRESS {
            Self::BufferAddress {
                buffer: ObjectId::from_raw(reader.u32()?),
                address: reader.u64()?,
            }
        } else if id == ids::DESCRIPTOR_WRITE {
            Self::DescriptorSetSnapshot {
                set: ObjectId::from_raw(reader.u32()?),
                sequence: reader.u64()?,
                bindings: get_vec(&mut reader, DescriptorBindingContent::decode)?,
            }
        } else if id == ids::DESCRIPTOR_BUFFER_SET {
            Self::DescriptorBufferSet {
                buffer: ObjectId::from_raw(reader.u32()?),
                offset: reader.u64()?,
                layout: ObjectId::from_raw(reader.u32()?),
                sequence: reader.u64()?,
                set: DescriptorSetContent::decode(&mut reader)?,
            }
        } else if id == ids::IMAGE_STATE {
            Self::ImageLayout(ImageLayout::decode(&mut reader)?)
        } else if id == ids::IMAGE_MEMORY {
            Self::LinearImageMemory(crate::vulkan::layout::LinearImageMemory::decode(
                &mut reader,
            )?)
        } else if id == ids::SPARSE_IMAGE_MEMORY {
            Self::SparseImageMemory(crate::vulkan::SparseImageMemory::decode(&mut reader)?)
        } else if id == ids::SPARSE_BUFFER_MEMORY {
            Self::SparseBufferMemory(crate::vulkan::SparseBufferMemory::decode(&mut reader)?)
        } else if id == ids::CONTENT {
            Self::Content(ContentSnapshot::decode(&mut reader)?)
        } else if id == ids::CONTENT_HEADER {
            Self::ContentHeader {
                resource: ObjectId::from_raw(reader.u32()?),
                frame: reader.u32()?,
                stage: ContentStage::decode(&mut reader)?,
            }
        } else if id == ids::CONTENT_SUMMARY {
            let resource = ObjectId::from_raw(reader.u32()?);
            let frame = reader.u32()?;
            let stage = ContentStage::decode(&mut reader)?;
            let bytes = reader.u64()?;
            let source_samples = reader.u32()?;
            Self::ContentSummary {
                resource,
                stage,
                frame,
                bytes,
                source_samples,
                samples: ContentSamples::decode(&mut reader, source_samples)?,
            }
        } else if id == ids::COMMAND_BUFFER {
            Self::CommandBuffer {
                id: ObjectId::from_raw(reader.u32()?),
                recording: reader.u32()?,
                level: reader.u32()?,
                begin: RecordingBegin::decode(&mut reader)?,
            }
        } else if id == ids::COMMAND_INDEX {
            Self::CommandIndex {
                runs: get_vec(&mut reader, CommandRun::decode)?,
            }
        } else if id == ids::SUBMIT {
            Self::Submit(Submission::decode(&mut reader)?)
        } else if id == ids::ACQUIRE {
            Self::Acquire(Acquire::decode(&mut reader)?)
        } else if id == ids::PRESENT {
            Self::Present(Present::decode(&mut reader)?)
        } else if id == ids::HOST_EVENT {
            Self::HostEvent(HostEvent::decode(&mut reader)?)
        } else if id == ids::EVENT_STATES {
            Self::EventStates(crate::vulkan::EventStates::decode(&mut reader)?)
        } else if id == ids::QUERY_POOL_RESET {
            Self::QueryPoolReset(crate::vulkan::QueryPoolReset::decode(&mut reader)?)
        } else if id == ids::FRAME_BEGIN {
            Self::FrameBegin(reader.u32()?)
        } else if id == ids::FRAME_END {
            Self::FrameEnd(reader.u32()?)
        } else if id == ids::QUERY_RESULT {
            Self::QueryResult(crate::vulkan::query::QueryResult::decode(&mut reader)?)
        } else if id == ids::QUERY_CLOCK {
            Self::QueryClock(crate::vulkan::query::QueryClock::decode(&mut reader)?)
        } else if id == ids::SHADER_GROUP_HANDLES {
            Self::ShaderGroupHandles {
                pipeline: ObjectId::from_raw(reader.u32()?),
                first: reader.u32()?,
                groups: reader.u32()?,
                data: reader.bytes()?,
            }
        } else if id == ids::ACCELERATION_STRUCTURE_BUILDS {
            Self::AccelerationStructureBuilds {
                structure: ObjectId::from_raw(reader.u32()?),
                builds: get_vec(&mut reader, crate::vulkan::command::get_build)?,
            }
        } else if id == ids::SPARSE_BIND {
            Self::SparseBind(crate::vulkan::SparseBind::decode(&mut reader)?)
        } else if id == ids::HOST_IMAGE {
            Self::HostImage(crate::vulkan::HostImageEvent::decode(&mut reader)?)
        } else if id == ids::HOST_WRITE {
            Self::HostWrite(crate::vulkan::HostWrite::decode(&mut reader)?)
        } else if id == ids::INDIRECT2_LAYOUT {
            Self::Indirect2Layout {
                recording: reader.u32()?,
                command: reader.u32()?,
                dispatch: crate::vulkan::command::get_indirect2(&mut reader)?,
            }
        } else if id == ids::REPLAY_BLOCKER {
            Self::ReplayBlocker(reader.string()?)
        } else if id == ids::CAPTURE_OVERHEAD {
            Self::CaptureOverhead(crate::vulkan::CaptureOverhead::decode(&mut reader)?)
        } else if id == ids::WARNING {
            Self::Warning(reader.string()?)
        } else {
            return Err(crate::error::Error::UnknownChunk(id));
        };
        reader.finish()?;
        Ok(record)
    }
}
