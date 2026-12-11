use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};

use crate::codec::{get_option_u32, get_vec, put_option_u32, put_vec};
use crate::error::Result;

fn put_option_object(writer: &mut Writer, value: Option<ObjectId>) {
    put_option_u32(writer, value.map(|id| id.raw()));
}

fn get_option_object(reader: &mut Reader<'_>) -> Result<Option<ObjectId>> {
    Ok(get_option_u32(reader)?.map(ObjectId::from_raw))
}

#[derive(Clone, Debug, Default)]
pub struct RenderingInheritance {
    pub flags: u32,
    pub view_mask: u32,
    pub color_formats: Vec<u32>,
    pub depth_format: u32,
    pub stencil_format: u32,
    pub rasterization_samples: u32,
}

impl RenderingInheritance {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.flags);
        writer.u32(self.view_mask);
        writer.u32(self.depth_format);
        writer.u32(self.stencil_format);
        writer.u32(self.rasterization_samples);
        put_vec(writer, &self.color_formats, |writer, format| {
            writer.u32(*format);
            Ok(())
        })
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            flags: reader.u32()?,
            view_mask: reader.u32()?,
            depth_format: reader.u32()?,
            stencil_format: reader.u32()?,
            rasterization_samples: reader.u32()?,
            color_formats: get_vec(reader, |reader| Ok(reader.u32()?))?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct RecordingInheritance {
    pub render_pass: ObjectId,
    pub subpass: u32,
    pub framebuffer: ObjectId,
    pub occlusion_query: bool,
    pub query_flags: u32,
    pub pipeline_statistics: u32,
    pub rendering: Option<RenderingInheritance>,
}

impl RecordingInheritance {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.render_pass.raw());
        writer.u32(self.subpass);
        writer.u32(self.framebuffer.raw());
        writer.bool(self.occlusion_query);
        writer.u32(self.query_flags);
        writer.u32(self.pipeline_statistics);
        match &self.rendering {
            Some(rendering) => {
                writer.bool(true);
                rendering.encode(writer)?;
            }
            None => writer.bool(false),
        }
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            render_pass: ObjectId::from_raw(reader.u32()?),
            subpass: reader.u32()?,
            framebuffer: ObjectId::from_raw(reader.u32()?),
            occlusion_query: reader.bool()?,
            query_flags: reader.u32()?,
            pipeline_statistics: reader.u32()?,
            rendering: if reader.bool()? {
                Some(RenderingInheritance::decode(reader)?)
            } else {
                None
            },
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct RecordingBegin {
    pub usage: u32,
    pub inheritance: Option<RecordingInheritance>,
}

impl RecordingBegin {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.usage);
        match &self.inheritance {
            Some(inheritance) => {
                writer.bool(true);
                inheritance.encode(writer)?;
            }
            None => writer.bool(false),
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            usage: reader.u32()?,
            inheritance: if reader.bool()? {
                Some(RecordingInheritance::decode(reader)?)
            } else {
                None
            },
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Recording {
    pub buffer: ObjectId,
    pub recording: u32,
}

impl Recording {
    fn encode(&self, writer: &mut Writer) {
        writer.u32(self.buffer.raw());
        writer.u32(self.recording);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            buffer: ObjectId::from_raw(reader.u32()?),
            recording: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SparseMemoryBind {
    pub resource_offset: u64,
    pub size: u64,
    pub memory: Option<ObjectId>,
    pub memory_offset: u64,
}

impl SparseMemoryBind {
    fn encode(&self, writer: &mut Writer) {
        writer.u64(self.resource_offset);
        writer.u64(self.size);
        put_option_object(writer, self.memory);
        writer.u64(self.memory_offset);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            resource_offset: reader.u64()?,
            size: reader.u64()?,
            memory: get_option_object(reader)?,
            memory_offset: reader.u64()?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SparseImageBind {
    pub aspect: u32,
    pub mip_level: u32,
    pub array_layer: u32,
    pub offset: [i32; 3],
    pub extent: [u32; 3],
    pub memory: Option<ObjectId>,
    pub memory_offset: u64,
    pub metadata: bool,
}

impl SparseImageBind {
    fn encode(&self, writer: &mut Writer) {
        writer.u32(self.aspect);
        writer.u32(self.mip_level);
        writer.u32(self.array_layer);
        for value in self.offset {
            writer.i32(value);
        }
        for value in self.extent {
            writer.u32(value);
        }
        put_option_object(writer, self.memory);
        writer.u64(self.memory_offset);
        writer.bool(self.metadata);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            aspect: reader.u32()?,
            mip_level: reader.u32()?,
            array_layer: reader.u32()?,
            offset: [reader.i32()?, reader.i32()?, reader.i32()?],
            extent: [reader.u32()?, reader.u32()?, reader.u32()?],
            memory: get_option_object(reader)?,
            memory_offset: reader.u64()?,
            metadata: reader.bool()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SparseBindBatch {
    pub resource: ObjectId,
    pub binds: Vec<SparseMemoryBind>,
}

impl SparseBindBatch {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.resource.raw());
        put_vec(writer, &self.binds, |writer, bind| {
            bind.encode(writer);
            Ok(())
        })
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            resource: ObjectId::from_raw(reader.u32()?),
            binds: get_vec(reader, SparseMemoryBind::decode)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SparseImageBatch {
    pub resource: ObjectId,
    pub binds: Vec<SparseImageBind>,
}

impl SparseImageBatch {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.resource.raw());
        put_vec(writer, &self.binds, |writer, bind| {
            bind.encode(writer);
            Ok(())
        })
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            resource: ObjectId::from_raw(reader.u32()?),
            binds: get_vec(reader, SparseImageBind::decode)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SparseBind {
    pub sequence: u64,
    pub queue: u32,
    pub frame_index: u32,
    pub buffers: Vec<SparseBindBatch>,
    pub opaque_images: Vec<SparseBindBatch>,
    pub images: Vec<SparseImageBatch>,
    pub waits: Vec<SemaphoreSignal>,
    pub signals: Vec<SemaphoreSignal>,
}

impl SparseBind {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.sequence);
        writer.u32(self.queue);
        writer.u32(self.frame_index);
        put_vec(writer, &self.buffers, |writer, batch| batch.encode(writer))?;
        put_vec(writer, &self.opaque_images, |writer, batch| {
            batch.encode(writer)
        })?;
        put_vec(writer, &self.images, |writer, batch| batch.encode(writer))?;
        put_vec(writer, &self.waits, |writer, wait| {
            wait.encode(writer);
            Ok(())
        })?;
        put_vec(writer, &self.signals, |writer, signal| {
            signal.encode(writer);
            Ok(())
        })
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            sequence: reader.u64()?,
            queue: reader.u32()?,
            frame_index: reader.u32()?,
            buffers: get_vec(reader, SparseBindBatch::decode)?,
            opaque_images: get_vec(reader, SparseBindBatch::decode)?,
            images: get_vec(reader, SparseImageBatch::decode)?,
            waits: get_vec(reader, SemaphoreSignal::decode)?,
            signals: get_vec(reader, SemaphoreSignal::decode)?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SemaphoreSignal {
    pub semaphore: ObjectId,
    pub value: u64,
    pub stage_mask: u64,
}

impl SemaphoreSignal {
    fn encode(&self, writer: &mut Writer) {
        writer.u32(self.semaphore.raw());
        writer.u64(self.value);
        writer.u64(self.stage_mask);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            semaphore: ObjectId::from_raw(reader.u32()?),
            value: reader.u64()?,
            stage_mask: reader.u64()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmissionKind {
    Submit,
    Submit2,
}

impl SubmissionKind {
    pub fn encode(self, writer: &mut Writer) {
        writer.u8(match self {
            Self::Submit => 0,
            Self::Submit2 => 1,
        });
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        match reader.u8()? {
            0 => Ok(Self::Submit),
            1 => Ok(Self::Submit2),
            tag => Err(crate::error::Error::UnknownTag {
                kind: "queue submission call",
                value: u32::from(tag),
            }),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Submission {
    pub sequence: u64,
    pub queue: u32,
    pub frame_index: u32,
    pub descriptor_sequence: u64,
    pub kind: SubmissionKind,
    pub command_buffers: Vec<Recording>,
    pub waits: Vec<SemaphoreSignal>,
    pub signals: Vec<SemaphoreSignal>,
    pub fence: ObjectId,
}

impl Submission {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.sequence);
        writer.u32(self.queue);
        writer.u32(self.frame_index);
        writer.u64(self.descriptor_sequence);
        self.kind.encode(writer);
        put_vec(writer, &self.command_buffers, |writer, recording| {
            recording.encode(writer);
            Ok(())
        })?;
        put_vec(writer, &self.waits, |writer, wait| {
            wait.encode(writer);
            Ok(())
        })?;
        put_vec(writer, &self.signals, |writer, signal| {
            signal.encode(writer);
            Ok(())
        })?;
        writer.u32(self.fence.raw());
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            sequence: reader.u64()?,
            queue: reader.u32()?,
            frame_index: reader.u32()?,
            descriptor_sequence: reader.u64()?,
            kind: SubmissionKind::decode(reader)?,
            command_buffers: get_vec(reader, Recording::decode)?,
            waits: get_vec(reader, SemaphoreSignal::decode)?,
            signals: get_vec(reader, SemaphoreSignal::decode)?,
            fence: ObjectId::from_raw(reader.u32()?),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PresentSwapchain {
    pub swapchain: ObjectId,
    pub image: ObjectId,
    pub image_index: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Acquire {
    pub sequence: u64,
    pub queue: u32,
    pub swapchain: ObjectId,
    pub image: ObjectId,
    pub image_index: u32,
    pub semaphore: Option<ObjectId>,
    pub device_group: bool,
    pub frame_index: u32,
}

impl Acquire {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.sequence);
        writer.u32(self.queue);
        writer.u32(self.swapchain.raw());
        writer.u32(self.image.raw());
        writer.u32(self.image_index);
        put_option_object(writer, self.semaphore);
        writer.bool(self.device_group);
        writer.u32(self.frame_index);
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            sequence: reader.u64()?,
            queue: reader.u32()?,
            swapchain: ObjectId::from_raw(reader.u32()?),
            image: ObjectId::from_raw(reader.u32()?),
            image_index: reader.u32()?,
            semaphore: get_option_object(reader)?,
            device_group: reader.bool()?,
            frame_index: reader.u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Present {
    pub sequence: u64,
    pub queue: u32,
    pub frame_index: u32,
    pub present_id: u64,
    pub swapchains: Vec<PresentSwapchain>,
    pub waits: Vec<SemaphoreSignal>,
}

impl Present {
    pub fn presented(&self) -> Option<ObjectId> {
        self.swapchains.iter().rev().map(|entry| entry.image).next()
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.sequence);
        writer.u32(self.queue);
        writer.u32(self.frame_index);
        writer.u64(self.present_id);
        put_vec(writer, &self.swapchains, |writer, entry| {
            writer.u32(entry.swapchain.raw());
            writer.u32(entry.image.raw());
            writer.u32(entry.image_index);
            Ok(())
        })?;
        put_vec(writer, &self.waits, |writer, wait| {
            wait.encode(writer);
            Ok(())
        })
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            sequence: reader.u64()?,
            queue: reader.u32()?,
            frame_index: reader.u32()?,
            present_id: reader.u64()?,
            swapchains: get_vec(reader, |reader| {
                Ok(PresentSwapchain {
                    swapchain: ObjectId::from_raw(reader.u32()?),
                    image: ObjectId::from_raw(reader.u32()?),
                    image_index: reader.u32()?,
                })
            })?,
            waits: get_vec(reader, SemaphoreSignal::decode)?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostEventKind {
    Event { event: ObjectId, set: bool },
    FenceWait { fences: Vec<ObjectId>, all: bool },
    SemaphoreWait { semaphores: Vec<(ObjectId, u64)> },
    QueueIdle { queue: u32 },
    SemaphoreSignal { semaphore: ObjectId, value: u64 },
    FenceReset { fences: Vec<ObjectId> },
    EventWait { event: ObjectId },
}

impl HostEventKind {
    const EVENT: u8 = 0;
    const FENCE_WAIT: u8 = 1;
    const SEMAPHORE_WAIT: u8 = 2;
    const QUEUE_IDLE: u8 = 3;
    const SEMAPHORE_SIGNAL: u8 = 4;
    const FENCE_RESET: u8 = 5;
    const EVENT_WAIT: u8 = 6;

    fn encode(&self, writer: &mut Writer) -> Result<()> {
        match self {
            Self::Event { event, set } => {
                writer.u8(Self::EVENT);
                writer.u32(event.raw());
                writer.bool(*set);
            }
            Self::FenceWait { fences, all } => {
                writer.u8(Self::FENCE_WAIT);
                writer.bool(*all);
                put_vec(writer, fences, |writer, fence| {
                    writer.u32(fence.raw());
                    Ok(())
                })?;
            }
            Self::SemaphoreWait { semaphores } => {
                writer.u8(Self::SEMAPHORE_WAIT);
                put_vec(writer, semaphores, |writer, (semaphore, value)| {
                    writer.u32(semaphore.raw());
                    writer.u64(*value);
                    Ok(())
                })?;
            }
            Self::QueueIdle { queue } => {
                writer.u8(Self::QUEUE_IDLE);
                writer.u32(*queue);
            }
            Self::SemaphoreSignal { semaphore, value } => {
                writer.u8(Self::SEMAPHORE_SIGNAL);
                writer.u32(semaphore.raw());
                writer.u64(*value);
            }
            Self::FenceReset { fences } => {
                writer.u8(Self::FENCE_RESET);
                put_vec(writer, fences, |writer, fence| {
                    writer.u32(fence.raw());
                    Ok(())
                })?;
            }
            Self::EventWait { event } => {
                writer.u8(Self::EVENT_WAIT);
                writer.u32(event.raw());
            }
        }
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(match reader.u8()? {
            Self::EVENT => Self::Event {
                event: ObjectId::from_raw(reader.u32()?),
                set: reader.bool()?,
            },
            Self::FENCE_WAIT => Self::FenceWait {
                all: reader.bool()?,
                fences: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            },
            Self::SEMAPHORE_WAIT => Self::SemaphoreWait {
                semaphores: get_vec(reader, |reader| {
                    Ok((ObjectId::from_raw(reader.u32()?), reader.u64()?))
                })?,
            },
            Self::QUEUE_IDLE => Self::QueueIdle {
                queue: reader.u32()?,
            },
            Self::SEMAPHORE_SIGNAL => Self::SemaphoreSignal {
                semaphore: ObjectId::from_raw(reader.u32()?),
                value: reader.u64()?,
            },
            Self::FENCE_RESET => Self::FenceReset {
                fences: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            },
            Self::EVENT_WAIT => Self::EventWait {
                event: ObjectId::from_raw(reader.u32()?),
            },
            kind => {
                return Err(crate::error::Error::UnknownTag {
                    kind: "host event",
                    value: u32::from(kind),
                });
            }
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EventStates {
    pub sequence: u64,
    pub frame_index: u32,
    pub states: Vec<(ObjectId, bool)>,
}

impl EventStates {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.sequence);
        writer.u32(self.frame_index);
        put_vec(writer, &self.states, |writer, (event, signaled)| {
            writer.u32(event.raw());
            writer.bool(*signaled);
            Ok(())
        })?;
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            sequence: reader.u64()?,
            frame_index: reader.u32()?,
            states: get_vec(reader, |reader| {
                Ok((ObjectId::from_raw(reader.u32()?), reader.bool()?))
            })?,
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostEvent {
    pub sequence: u64,
    pub frame_index: u32,
    pub kind: HostEventKind,
}

impl HostEvent {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.sequence);
        writer.u32(self.frame_index);
        self.kind.encode(writer)
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            sequence: reader.u64()?,
            frame_index: reader.u32()?,
            kind: HostEventKind::decode(reader)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryPoolReset {
    pub sequence: u64,
    pub pool: ObjectId,
    pub frame_index: u32,
    pub first: u32,
    pub count: u32,
}

impl QueryPoolReset {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u64(self.sequence);
        writer.u32(self.pool.raw());
        writer.u32(self.frame_index);
        writer.u32(self.first);
        writer.u32(self.count);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            sequence: reader.u64()?,
            pool: ObjectId::from_raw(reader.u32()?),
            frame_index: reader.u32()?,
            first: reader.u32()?,
            count: reader.u32()?,
        })
    }
}
