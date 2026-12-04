use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};
use lampas_image::PixelFormat;

use crate::codec::{get_bytes, get_uints, get_vec, put_bytes, put_uints, put_vec};
use crate::error::{Error, Result};

#[derive(Clone, Debug)]
pub struct ContentLayer {
    pub mip_level: u32,
    pub array_layer: u32,
    pub row_pitch: u32,
    pub data: Vec<u8>,
}

impl ContentLayer {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.mip_level);
        writer.u32(self.array_layer);
        writer.u32(self.row_pitch);
        put_bytes(writer, &self.data)
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            mip_level: reader.u32()?,
            array_layer: reader.u32()?,
            row_pitch: reader.u32()?,
            data: get_bytes(reader)?,
        })
    }
}

#[derive(Clone, Debug)]
pub enum Content {
    Buffer {
        buffer: ObjectId,
        data: Vec<u8>,
    },
    Image {
        image: ObjectId,
        format: PixelFormat,
        extent: [u32; 3],
        layers: Vec<ContentLayer>,
    },
}

impl Content {
    pub fn resource(&self) -> ObjectId {
        match self {
            Self::Buffer { buffer, .. } => *buffer,
            Self::Image { image, .. } => *image,
        }
    }

    pub fn byte_len(&self) -> u64 {
        match self {
            Self::Buffer { data, .. } => data.len() as u64,
            Self::Image { layers, .. } => layers.iter().map(|layer| layer.data.len() as u64).sum(),
        }
    }

    pub fn layer(&self, mip_level: u32, array_layer: u32) -> Option<&ContentLayer> {
        match self {
            Self::Buffer { .. } => None,
            Self::Image { layers, .. } => layers
                .iter()
                .find(|layer| layer.mip_level == mip_level && layer.array_layer == array_layer),
        }
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        match self {
            Self::Buffer { buffer, data } => {
                writer.u8(0);
                writer.u32(buffer.raw());
                put_bytes(writer, data)?;
            }
            Self::Image {
                image,
                format,
                extent,
                layers,
            } => {
                writer.u8(1);
                writer.u32(image.raw());
                writer.u16(format.code());
                put_uints(writer, extent);
                put_vec(writer, layers, |writer, layer| layer.encode(writer))?;
            }
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(match reader.u8()? {
            0 => Self::Buffer {
                buffer: ObjectId::from_raw(reader.u32()?),
                data: get_bytes(reader)?,
            },
            1 => {
                let image = ObjectId::from_raw(reader.u32()?);
                let code = reader.u16()?;
                let format =
                    PixelFormat::from_code(code).ok_or(Error::UnknownPixelFormat { code })?;
                let extent = get_uints(reader)?;
                let layers = get_vec(reader, ContentLayer::decode)?;
                Self::Image {
                    image,
                    format,
                    extent,
                    layers,
                }
            }
            value => {
                return Err(Error::UnknownTag {
                    kind: "content",
                    value: u32::from(value),
                });
            }
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImageState {
    pub image: ObjectId,
    pub layout: u32,
}

impl ImageState {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.image.raw());
        writer.u32(self.layout);
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            image: ObjectId::from_raw(reader.u32()?),
            layout: reader.u32()?,
        })
    }
}
