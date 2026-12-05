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

#[derive(Clone, Copy, Debug)]
pub struct RecordingInheritance {
    pub render_pass: ObjectId,
    pub subpass: u32,
    pub framebuffer: ObjectId,
    pub occlusion_query: bool,
}

impl RecordingInheritance {
    fn encode(&self, writer: &mut Writer) {
        writer.u32(self.render_pass.raw());
        writer.u32(self.subpass);
        writer.u32(self.framebuffer.raw());
        writer.bool(self.occlusion_query);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            render_pass: ObjectId::from_raw(reader.u32()?),
            subpass: reader.u32()?,
            framebuffer: ObjectId::from_raw(reader.u32()?),
            occlusion_query: reader.bool()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct RecordingBegin {
    pub usage: u32,
    pub inheritance: Option<RecordingInheritance>,
}

impl RecordingBegin {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.usage);
        match self.inheritance {
            Some(inheritance) => {
                writer.bool(true);
                inheritance.encode(writer);
            }
            None => writer.bool(false),
        }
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

#[derive(Clone, Debug)]
pub struct Submission {
    pub sequence: u64,
    pub queue: u32,
    pub descriptor_sequence: u64,
    pub command_buffers: Vec<Recording>,
    pub waits: Vec<SemaphoreSignal>,
    pub signals: Vec<SemaphoreSignal>,
}

impl Submission {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.sequence);
        writer.u32(self.queue);
        writer.u64(self.descriptor_sequence);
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
        })
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            sequence: reader.u64()?,
            queue: reader.u32()?,
            descriptor_sequence: reader.u64()?,
            command_buffers: get_vec(reader, Recording::decode)?,
            waits: get_vec(reader, SemaphoreSignal::decode)?,
            signals: get_vec(reader, SemaphoreSignal::decode)?,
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
