use lampas_capture::Category;
use lampas_capture::ChunkId;
use lampas_capture::ids;
use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};

use crate::codec::{get_vec, put_vec};
use crate::error::Result;
use crate::vulkan::content::{ContentSamples, ContentSnapshot, ContentStage};
use crate::vulkan::layout::ImageLayout;
use crate::vulkan::{
    Acquire, CaptureInfo, Command, DescriptorBindingContent, DeviceInfo, HostEvent, InstanceInfo,
    MemoryBinding, Object, PhysicalDeviceInfo, Present, QueueInfo, RecordingBegin, Submission,
};

#[derive(Clone, Debug)]
pub enum Record {
    CaptureInfo(CaptureInfo),
    Instance(InstanceInfo),
    PhysicalDevice(PhysicalDeviceInfo),
    Device(DeviceInfo),
    Queue(QueueInfo),
    ObjectCreated {
        id: ObjectId,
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
        bindings: Vec<DescriptorBindingContent>,
    },
    ImageLayout(ImageLayout),
    LinearImageMemory(crate::vulkan::layout::LinearImageMemory),
    Content(ContentSnapshot),
    ContentHeader {
        resource: ObjectId,
        stage: ContentStage,
    },
    ContentSummary {
        resource: ObjectId,
        stage: ContentStage,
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
    Command {
        recording: u32,
        command: Command,
    },
    Submit(Submission),
    Acquire(Acquire),
    Present(Present),
    HostEvent(HostEvent),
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
            Self::DescriptorSetSnapshot { .. } => ids::DESCRIPTOR_WRITE,
            Self::DescriptorBufferSet { .. } => ids::DESCRIPTOR_BUFFER_SET,
            Self::ImageLayout(_) => ids::IMAGE_STATE,
            Self::LinearImageMemory(_) => ids::IMAGE_MEMORY,
            Self::Content(_) => ids::CONTENT,
            Self::ContentHeader { .. } => ids::CONTENT_HEADER,
            Self::ContentSummary { .. } => ids::CONTENT_SUMMARY,
            Self::CommandBuffer { .. } => ids::COMMAND_BUFFER,
            Self::Command { .. } => ids::COMMAND,
            Self::Submit(_) => ids::SUBMIT,
            Self::Acquire(_) => ids::ACQUIRE,
            Self::Present(_) => ids::PRESENT,
            Self::HostEvent(_) => ids::HOST_EVENT,
            Self::FrameBegin(_) => ids::FRAME_BEGIN,
            Self::FrameEnd(_) => ids::FRAME_END,
            Self::QueryResult(_) => ids::QUERY_RESULT,
            Self::QueryClock(_) => ids::QUERY_CLOCK,
            Self::ShaderGroupHandles { .. } => ids::SHADER_GROUP_HANDLES,
            Self::AccelerationStructureBuilds { .. } => ids::ACCELERATION_STRUCTURE_BUILDS,
            Self::ReplayBlocker(_) => ids::REPLAY_BLOCKER,
            Self::CaptureOverhead(_) => ids::CAPTURE_OVERHEAD,
            Self::Warning(_) => ids::WARNING,
        }
    }

    pub fn category(&self) -> Category {
        match self {
            Self::Command { .. } | Self::CommandBuffer { .. } => Category::Command,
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
            Self::ObjectCreated { id, name, object } => {
                writer.u32(id.raw());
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
                bindings,
            } => {
                writer.u32(buffer.raw());
                writer.u64(*offset);
                writer.u32(layout.raw());
                writer.u64(*sequence);
                put_vec(&mut writer, bindings, |writer, binding| {
                    binding.encode(writer)
                })?;
            }
            Self::ImageLayout(layout) => layout.encode(&mut writer)?,
            Self::LinearImageMemory(memory) => memory.encode(&mut writer)?,
            Self::Content(content) => content.encode_into(&mut writer)?,
            Self::ContentHeader { resource, stage } => {
                writer.u32(resource.raw());
                stage.encode(&mut writer);
            }
            Self::ContentSummary {
                resource,
                stage,
                bytes,
                source_samples,
                samples,
            } => {
                writer.u32(resource.raw());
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
            Self::Command { recording, command } => {
                writer.u32(*recording);
                command.encode(&mut writer)?;
            }
            Self::Submit(submission) => submission.encode(&mut writer)?,
            Self::Acquire(acquire) => acquire.encode(&mut writer)?,
            Self::Present(present) => present.encode(&mut writer)?,
            Self::HostEvent(event) => event.encode(&mut writer),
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
                bindings: get_vec(&mut reader, DescriptorBindingContent::decode)?,
            }
        } else if id == ids::IMAGE_STATE {
            Self::ImageLayout(ImageLayout::decode(&mut reader)?)
        } else if id == ids::IMAGE_MEMORY {
            Self::LinearImageMemory(crate::vulkan::layout::LinearImageMemory::decode(
                &mut reader,
            )?)
        } else if id == ids::CONTENT {
            Self::Content(ContentSnapshot::decode(&mut reader)?)
        } else if id == ids::CONTENT_HEADER {
            Self::ContentHeader {
                resource: ObjectId::from_raw(reader.u32()?),
                stage: ContentStage::decode(&mut reader)?,
            }
        } else if id == ids::CONTENT_SUMMARY {
            let resource = ObjectId::from_raw(reader.u32()?);
            let stage = ContentStage::decode(&mut reader)?;
            let bytes = reader.u64()?;
            let source_samples = reader.u32()?;
            Self::ContentSummary {
                resource,
                stage,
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
        } else if id == ids::COMMAND {
            Self::Command {
                recording: reader.u32()?,
                command: Command::decode(&mut reader)?,
            }
        } else if id == ids::SUBMIT {
            Self::Submit(Submission::decode(&mut reader)?)
        } else if id == ids::ACQUIRE {
            Self::Acquire(Acquire::decode(&mut reader)?)
        } else if id == ids::PRESENT {
            Self::Present(Present::decode(&mut reader)?)
        } else if id == ids::HOST_EVENT {
            Self::HostEvent(HostEvent::decode(&mut reader)?)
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
