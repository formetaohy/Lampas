use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};
use lampas_image::{ImageAspect, PixelFormat};

use crate::codec::{get_bytes, get_uints, get_vec, put_bytes, put_uints, put_vec};
use crate::error::{Error, Result};
use crate::vulkan::layout::LayoutRange;

#[derive(Clone, Debug)]
pub struct ContentLayer {
    pub mip_level: u32,
    pub array_layer: u32,
    pub aspect: ImageAspect,
    pub row_pitch: u32,
    pub data: Vec<u8>,
}

impl ContentLayer {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.mip_level);
        writer.u32(self.array_layer);
        writer.u8(self.aspect.code());
        writer.u32(self.row_pitch);
        put_bytes(writer, &self.data)
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let mip_level = reader.u32()?;
        let array_layer = reader.u32()?;
        let code = reader.u8()?;
        let aspect = ImageAspect::from_code(code).ok_or(Error::UnknownTag {
            kind: "image aspect",
            value: u32::from(code),
        })?;
        Ok(Self {
            mip_level,
            array_layer,
            aspect,
            row_pitch: reader.u32()?,
            data: get_bytes(reader)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ContentStage {
    Start,
    End,
}

impl ContentStage {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Start => "start",
            Self::End => "end",
        }
    }

    pub const fn code(self) -> u8 {
        match self {
            Self::Start => 0,
            Self::End => 1,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Start),
            1 => Some(Self::End),
            _ => None,
        }
    }

    pub fn encode(self, writer: &mut Writer) {
        writer.u8(self.code());
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let code = reader.u8()?;
        Self::from_code(code).ok_or(Error::UnknownTag {
            kind: "content stage",
            value: u32::from(code),
        })
    }
}

impl std::fmt::Display for ContentStage {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

#[derive(Clone, Debug)]
pub struct ContentSnapshot {
    pub stage: ContentStage,
    pub layouts: Vec<LayoutRange>,
    pub content: Content,
}

impl ContentSnapshot {
    pub fn resource(&self) -> ObjectId {
        self.content.resource()
    }

    pub fn byte_len(&self) -> u64 {
        self.content.byte_len()
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        self.stage.encode(writer);
        put_vec(writer, &self.layouts, |writer, layout| {
            layout.encode(writer);
            Ok(())
        })?;
        self.content.encode(writer)
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let stage = ContentStage::decode(reader)?;
        let layouts = get_vec(reader, LayoutRange::decode)?;
        Ok(Self {
            stage,
            layouts,
            content: Content::decode(reader)?,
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
        samples: u32,
        resolve: u32,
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

    pub fn layer_with_aspect(
        &self,
        mip_level: u32,
        array_layer: u32,
        aspect: ImageAspect,
    ) -> Option<&ContentLayer> {
        match self {
            Self::Buffer { .. } => None,
            Self::Image { layers, .. } => layers.iter().find(|layer| {
                layer.mip_level == mip_level
                    && layer.array_layer == array_layer
                    && layer.aspect == aspect
            }),
        }
    }

    pub fn aspects(&self, mip_level: u32, array_layer: u32) -> Vec<ImageAspect> {
        match self {
            Self::Buffer { .. } => Vec::new(),
            Self::Image { layers, .. } => layers
                .iter()
                .filter(|layer| layer.mip_level == mip_level && layer.array_layer == array_layer)
                .map(|layer| layer.aspect)
                .collect(),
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
                samples,
                resolve,
                layers,
            } => {
                writer.u8(1);
                writer.u32(image.raw());
                writer.u32(format.vulkan_code());
                put_uints(writer, extent);
                writer.u32(*samples);
                writer.u32(*resolve);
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
                let code = reader.u32()?;
                let format = PixelFormat::from_vulkan_code(code)
                    .ok_or(Error::UnknownPixelFormat { code })?;
                let extent = get_uints(reader)?;
                let samples = reader.u32()?;
                let resolve = reader.u32()?;
                let layers = get_vec(reader, ContentLayer::decode)?;
                Self::Image {
                    image,
                    format,
                    extent,
                    samples,
                    resolve,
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

impl Content {
    pub fn multi(&self) -> Option<(u32, u32)> {
        match self {
            Self::Image {
                samples, resolve, ..
            } if *samples > 1 => Some((*samples, *resolve)),
            _ => None,
        }
    }
}
