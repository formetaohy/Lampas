use lampas_capture::ChunkId;
use lampas_capture::ids;
use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};

use crate::codec::get_vec;
use crate::error::Result;
use crate::vulkan::{
    CaptureInfo, Command, DescriptorBindingContent, DeviceInfo, InstanceInfo, Object,
    PhysicalDeviceInfo, Present, Submission,
};

#[derive(Clone, Debug)]
pub enum Record {
    CaptureInfo(CaptureInfo),
    Instance(InstanceInfo),
    PhysicalDevice(PhysicalDeviceInfo),
    Device(DeviceInfo),
    ObjectCreated {
        id: ObjectId,
        name: String,
        object: Object,
    },
    ObjectDestroyed(ObjectId),
    ObjectNamed {
        id: ObjectId,
        name: String,
    },
    DescriptorSetUpdated {
        set: ObjectId,
        bindings: Vec<DescriptorBindingContent>,
    },
    CommandBuffer {
        id: ObjectId,
        name: String,
    },
    Command {
        command_buffer: ObjectId,
        command: Command,
    },
    Submit(Submission),
    Present(Present),
    FrameBegin(u32),
    FrameEnd(u32),
    Warning(String),
}

impl Record {
    pub fn chunk_id(&self) -> ChunkId {
        match self {
            Self::CaptureInfo(_) => ids::CAPTURE_INFO,
            Self::Instance(_) => ids::INSTANCE,
            Self::PhysicalDevice(_) => ids::PHYSICAL_DEVICE,
            Self::Device(_) => ids::DEVICE,
            Self::ObjectCreated { .. } => ids::OBJECT_CREATED,
            Self::ObjectDestroyed(_) => ids::OBJECT_DESTROYED,
            Self::ObjectNamed { .. } => ids::OBJECT_NAMED,
            Self::DescriptorSetUpdated { .. } => ids::DESCRIPTOR_WRITE,
            Self::CommandBuffer { .. } => ids::COMMAND_BUFFER,
            Self::Command { .. } => ids::COMMAND,
            Self::Submit(_) => ids::SUBMIT,
            Self::Present(_) => ids::PRESENT,
            Self::FrameBegin(_) => ids::FRAME_BEGIN,
            Self::FrameEnd(_) => ids::FRAME_END,
            Self::Warning(_) => ids::WARNING,
        }
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut writer = Writer::new();
        match self {
            Self::CaptureInfo(info) => info.encode(&mut writer)?,
            Self::Instance(info) => info.encode(&mut writer)?,
            Self::PhysicalDevice(info) => info.encode(&mut writer)?,
            Self::Device(info) => info.encode(&mut writer)?,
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
            Self::DescriptorSetUpdated { set, bindings } => {
                writer.u32(set.raw());
                crate::codec::put_vec(&mut writer, bindings, |writer, binding| {
                    binding.encode(writer)
                })?;
            }
            Self::CommandBuffer { id, name } => {
                writer.u32(id.raw());
                writer.string(name)?;
            }
            Self::Command {
                command_buffer,
                command,
            } => {
                writer.u32(command_buffer.raw());
                command.encode(&mut writer)?;
            }
            Self::Submit(submission) => submission.encode(&mut writer)?,
            Self::Present(present) => present.encode(&mut writer)?,
            Self::FrameBegin(index) | Self::FrameEnd(index) => writer.u32(*index),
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
        } else if id == ids::OBJECT_CREATED {
            Self::ObjectCreated {
                id: ObjectId::from_raw(reader.u32()?),
                name: reader.string()?,
                object: Object::decode(&mut reader)?,
            }
        } else if id == ids::OBJECT_DESTROYED {
            Self::ObjectDestroyed(ObjectId::from_raw(reader.u32()?))
        } else if id == ids::OBJECT_NAMED {
            Self::ObjectNamed {
                id: ObjectId::from_raw(reader.u32()?),
                name: reader.string()?,
            }
        } else if id == ids::DESCRIPTOR_WRITE {
            Self::DescriptorSetUpdated {
                set: ObjectId::from_raw(reader.u32()?),
                bindings: get_vec(&mut reader, DescriptorBindingContent::decode)?,
            }
        } else if id == ids::COMMAND_BUFFER {
            Self::CommandBuffer {
                id: ObjectId::from_raw(reader.u32()?),
                name: reader.string()?,
            }
        } else if id == ids::COMMAND {
            Self::Command {
                command_buffer: ObjectId::from_raw(reader.u32()?),
                command: Command::decode(&mut reader)?,
            }
        } else if id == ids::SUBMIT {
            Self::Submit(Submission::decode(&mut reader)?)
        } else if id == ids::PRESENT {
            Self::Present(Present::decode(&mut reader)?)
        } else if id == ids::FRAME_BEGIN {
            Self::FrameBegin(reader.u32()?)
        } else if id == ids::FRAME_END {
            Self::FrameEnd(reader.u32()?)
        } else if id == ids::WARNING {
            Self::Warning(reader.string()?)
        } else {
            return Err(crate::error::Error::UnknownChunk(id));
        };
        reader.finish()?;
        Ok(record)
    }
}
