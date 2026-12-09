use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};

use crate::codec::{get_bytes, get_vec, put_bytes, put_vec};
use crate::error::Result;
use crate::vulkan::command::{SubresourceLayers, SubresourceRange};

#[derive(Clone, Copy, Debug)]
pub struct LayoutTransition {
    pub image: ObjectId,
    pub old_layout: u32,
    pub new_layout: u32,
    pub range: SubresourceRange,
}

impl LayoutTransition {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.image.raw());
        writer.u32(self.old_layout);
        writer.u32(self.new_layout);
        writer.u32(self.range.aspect);
        writer.u32(self.range.base_mip_level);
        writer.u32(self.range.level_count);
        writer.u32(self.range.base_array_layer);
        writer.u32(self.range.layer_count);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            image: ObjectId::from_raw(reader.u32()?),
            old_layout: reader.u32()?,
            new_layout: reader.u32()?,
            range: SubresourceRange {
                aspect: reader.u32()?,
                base_mip_level: reader.u32()?,
                level_count: reader.u32()?,
                base_array_layer: reader.u32()?,
                layer_count: reader.u32()?,
            },
        })
    }
}

#[derive(Clone, Debug)]
pub struct ImageWrite {
    pub image: ObjectId,
    pub layout: u32,
    pub row_length: u32,
    pub image_height: u32,
    pub subresource: SubresourceLayers,
    pub offset: [i32; 3],
    pub extent: [u32; 3],
    pub data: Vec<u8>,
}

impl ImageWrite {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.image.raw());
        writer.u32(self.layout);
        writer.u32(self.row_length);
        writer.u32(self.image_height);
        encode_layers(writer, &self.subresource);
        writer.i32(self.offset[0]);
        writer.i32(self.offset[1]);
        writer.i32(self.offset[2]);
        writer.u32(self.extent[0]);
        writer.u32(self.extent[1]);
        writer.u32(self.extent[2]);
        put_bytes(writer, &self.data)?;
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            image: ObjectId::from_raw(reader.u32()?),
            layout: reader.u32()?,
            row_length: reader.u32()?,
            image_height: reader.u32()?,
            subresource: decode_layers(reader)?,
            offset: [reader.i32()?, reader.i32()?, reader.i32()?],
            extent: [reader.u32()?, reader.u32()?, reader.u32()?],
            data: get_bytes(reader)?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImageCopyRegion {
    pub source: ObjectId,
    pub destination: ObjectId,
    pub source_layout: u32,
    pub destination_layout: u32,
    pub source_subresource: SubresourceLayers,
    pub source_offset: [i32; 3],
    pub destination_subresource: SubresourceLayers,
    pub destination_offset: [i32; 3],
    pub extent: [u32; 3],
}

impl ImageCopyRegion {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.source.raw());
        writer.u32(self.destination.raw());
        writer.u32(self.source_layout);
        writer.u32(self.destination_layout);
        encode_layers(writer, &self.source_subresource);
        writer.i32(self.source_offset[0]);
        writer.i32(self.source_offset[1]);
        writer.i32(self.source_offset[2]);
        encode_layers(writer, &self.destination_subresource);
        writer.i32(self.destination_offset[0]);
        writer.i32(self.destination_offset[1]);
        writer.i32(self.destination_offset[2]);
        writer.u32(self.extent[0]);
        writer.u32(self.extent[1]);
        writer.u32(self.extent[2]);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            source: ObjectId::from_raw(reader.u32()?),
            destination: ObjectId::from_raw(reader.u32()?),
            source_layout: reader.u32()?,
            destination_layout: reader.u32()?,
            source_subresource: decode_layers(reader)?,
            source_offset: [reader.i32()?, reader.i32()?, reader.i32()?],
            destination_subresource: decode_layers(reader)?,
            destination_offset: [reader.i32()?, reader.i32()?, reader.i32()?],
            extent: [reader.u32()?, reader.u32()?, reader.u32()?],
        })
    }
}

fn encode_layers(writer: &mut Writer, layers: &SubresourceLayers) {
    writer.u32(layers.aspect);
    writer.u32(layers.mip_level);
    writer.u32(layers.base_array_layer);
    writer.u32(layers.layer_count);
}

fn decode_layers(reader: &mut Reader<'_>) -> Result<SubresourceLayers> {
    Ok(SubresourceLayers {
        aspect: reader.u32()?,
        mip_level: reader.u32()?,
        base_array_layer: reader.u32()?,
        layer_count: reader.u32()?,
    })
}

#[derive(Clone, Debug)]
pub enum HostImageOp {
    Transition(Vec<LayoutTransition>),
    Upload(Vec<ImageWrite>),
    Download(Vec<DownloadRange>),
    Copy(Vec<ImageCopyRegion>),
}

#[derive(Clone, Copy, Debug)]
pub struct DownloadRange {
    pub image: ObjectId,
    pub layout: u32,
    pub subresource: SubresourceLayers,
    pub offset: [i32; 3],
    pub extent: [u32; 3],
}

impl DownloadRange {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.image.raw());
        writer.u32(self.layout);
        encode_layers(writer, &self.subresource);
        writer.i32(self.offset[0]);
        writer.i32(self.offset[1]);
        writer.i32(self.offset[2]);
        writer.u32(self.extent[0]);
        writer.u32(self.extent[1]);
        writer.u32(self.extent[2]);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            image: ObjectId::from_raw(reader.u32()?),
            layout: reader.u32()?,
            subresource: decode_layers(reader)?,
            offset: [reader.i32()?, reader.i32()?, reader.i32()?],
            extent: [reader.u32()?, reader.u32()?, reader.u32()?],
        })
    }
}

#[derive(Clone, Debug)]
pub struct HostImageEvent {
    pub sequence: u64,
    pub frame_index: u32,
    pub op: HostImageOp,
}

impl HostImageEvent {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.sequence);
        writer.u32(self.frame_index);
        match &self.op {
            HostImageOp::Transition(transitions) => {
                writer.u8(0);
                put_vec(writer, transitions, |writer, transition| {
                    transition.encode(writer)
                })?;
            }
            HostImageOp::Upload(writes) => {
                writer.u8(1);
                put_vec(writer, writes, |writer, write| write.encode(writer))?;
            }
            HostImageOp::Copy(regions) => {
                writer.u8(2);
                put_vec(writer, regions, |writer, region| region.encode(writer))?;
            }
            HostImageOp::Download(ranges) => {
                writer.u8(3);
                put_vec(writer, ranges, |writer, range| range.encode(writer))?;
            }
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let sequence = reader.u64()?;
        let frame_index = reader.u32()?;
        let op = match reader.u8()? {
            0 => HostImageOp::Transition(get_vec(reader, LayoutTransition::decode)?),
            1 => HostImageOp::Upload(get_vec(reader, ImageWrite::decode)?),
            2 => HostImageOp::Copy(get_vec(reader, ImageCopyRegion::decode)?),
            3 => HostImageOp::Download(get_vec(reader, DownloadRange::decode)?),
            value => {
                return Err(crate::Error::UnknownTag {
                    kind: "host image operation",
                    value: u32::from(value),
                });
            }
        };
        Ok(Self {
            sequence,
            frame_index,
            op,
        })
    }

    pub fn images(&self) -> Vec<ObjectId> {
        match &self.op {
            HostImageOp::Transition(transitions) => transitions
                .iter()
                .map(|transition| transition.image)
                .collect(),
            HostImageOp::Upload(writes) => writes.iter().map(|write| write.image).collect(),
            HostImageOp::Download(ranges) => ranges.iter().map(|range| range.image).collect(),
            HostImageOp::Copy(regions) => regions
                .iter()
                .flat_map(|region| [region.source, region.destination])
                .collect(),
        }
    }
}

#[derive(Clone, Debug)]
pub struct HostWrite {
    pub sequence: u64,
    pub frame_index: u32,
    pub resource: ObjectId,
    pub offset: u64,
    pub memory: ObjectId,
    pub memory_offset: u64,
    pub data: Vec<u8>,
}

impl HostWrite {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.sequence);
        writer.u32(self.frame_index);
        writer.u32(self.resource.raw());
        writer.u64(self.offset);
        writer.u32(self.memory.raw());
        writer.u64(self.memory_offset);
        put_bytes(writer, &self.data)?;
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            sequence: reader.u64()?,
            frame_index: reader.u32()?,
            resource: ObjectId::from_raw(reader.u32()?),
            offset: reader.u64()?,
            memory: ObjectId::from_raw(reader.u32()?),
            memory_offset: reader.u64()?,
            data: get_bytes(reader)?,
        })
    }
}
