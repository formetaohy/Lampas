use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};

use crate::codec::{get_vec, put_vec};
use crate::error::Result;

#[derive(Clone, Debug)]
pub struct Submission {
    pub queue: u32,
    pub command_buffers: Vec<ObjectId>,
    pub wait_semaphores: u32,
    pub signal_semaphores: u32,
}

impl Submission {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.queue);
        put_vec(writer, &self.command_buffers, |writer, id| {
            writer.u32(id.raw());
            Ok(())
        })?;
        writer.u32(self.wait_semaphores);
        writer.u32(self.signal_semaphores);
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            queue: reader.u32()?,
            command_buffers: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            wait_semaphores: reader.u32()?,
            signal_semaphores: reader.u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Present {
    pub swapchain: ObjectId,
    pub image_index: u32,
    pub frame_index: u32,
}

impl Present {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.swapchain.raw());
        writer.u32(self.image_index);
        writer.u32(self.frame_index);
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            swapchain: ObjectId::from_raw(reader.u32()?),
            image_index: reader.u32()?,
            frame_index: reader.u32()?,
        })
    }
}
