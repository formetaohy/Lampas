use lampas_core::ObjectId;
use lampas_core::binary::{PayloadSink, Reader, Writer};
use lampas_image::{ImageAspect, PixelFormat};

use crate::codec::{get_bytes, get_uints, get_vec, put_uints, put_vec};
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
    fn encode_header(&self, writer: &mut Writer, data_len: u32) {
        writer.u32(self.mip_level);
        writer.u32(self.array_layer);
        writer.u8(self.aspect.code());
        writer.u32(self.row_pitch);
        writer.u32(data_len);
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

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum ContentSamples {
    Single,
    Resolved(ResolveMode),
    Sampled { samples: u32 },
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum ResolveMode {
    SampleZero,
    Average,
    Minimum,
    Maximum,
    External,
    AnySample,
}

impl ResolveMode {
    pub const fn code(self) -> u8 {
        match self {
            Self::SampleZero => 1,
            Self::Average => 2,
            Self::Minimum => 4,
            Self::Maximum => 8,
            Self::External => 16,
            Self::AnySample => 32,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            1 => Some(Self::SampleZero),
            2 => Some(Self::Average),
            4 => Some(Self::Minimum),
            8 => Some(Self::Maximum),
            16 => Some(Self::External),
            32 => Some(Self::AnySample),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::SampleZero => "sample zero",
            Self::Average => "average",
            Self::Minimum => "minimum",
            Self::Maximum => "maximum",
            Self::External => "external",
            Self::AnySample => "an implementation chosen sample",
        }
    }
}

impl ContentSamples {
    pub const fn stored_samples(self) -> u32 {
        match self {
            Self::Single => 1,
            Self::Resolved(_) => 1,
            Self::Sampled { samples } => samples,
        }
    }

    pub const fn resolve_mode(self) -> Option<ResolveMode> {
        match self {
            Self::Resolved(mode) => Some(mode),
            Self::Single | Self::Sampled { .. } => None,
        }
    }

    pub fn encode(self, writer: &mut Writer) {
        match self {
            Self::Single => writer.u8(0),
            Self::Sampled { samples } => {
                writer.u8(1);
                writer.u32(samples);
            }
            Self::Resolved(mode) => {
                writer.u8(2);
                writer.u8(mode.code());
            }
        }
    }

    pub fn decode(reader: &mut Reader<'_>, source_samples: u32) -> Result<Self> {
        let tag = reader.u8()?;
        let samples = match tag {
            0 => Self::Single,
            1 => {
                let samples = reader.u32()?;
                if samples == 0 || samples > source_samples {
                    return Err(Error::OutOfRange {
                        kind: "stored sample count",
                        value: u64::from(samples),
                        limit: u64::from(source_samples.max(1)),
                    });
                }
                Self::Sampled { samples }
            }
            2 => {
                let code = reader.u8()?;
                let mode = ResolveMode::from_code(code).ok_or(Error::UnknownTag {
                    kind: "resolve mode",
                    value: u32::from(code),
                })?;
                Self::Resolved(mode)
            }
            value => {
                return Err(Error::UnknownTag {
                    kind: "content samples",
                    value: u32::from(value),
                });
            }
        };
        Ok(samples)
    }

    pub fn describe(self, source_samples: u32) -> String {
        match self {
            Self::Single => format!("{source_samples} sample image"),
            Self::Resolved(mode) => format!(
                "{source_samples} samples resolved with {} into one sample",
                mode.name()
            ),
            Self::Sampled { samples } => format!("{samples} of {source_samples} samples"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct ContentSnapshot {
    pub stage: ContentStage,
    pub layouts: Vec<LayoutRange>,
    pub content: Content,
    pub complete: bool,
}

pub trait LayerData {
    fn layer_len(&self, layer: usize) -> usize;
    fn layer_bytes(&self, layer: usize, sink: &mut dyn PayloadSink);
}

impl LayerData for Content {
    fn layer_len(&self, layer: usize) -> usize {
        match self {
            Self::Buffer { data, .. } => data.len(),
            Self::Image { layers, .. } => {
                layers.get(layer).map(|layer| layer.data.len()).unwrap_or(0)
            }
        }
    }

    fn layer_bytes(&self, layer: usize, sink: &mut dyn PayloadSink) {
        match self {
            Self::Buffer { data, .. } => sink.bytes(data),
            Self::Image { layers, .. } => {
                if let Some(layer) = layers.get(layer) {
                    sink.bytes(&layer.data);
                }
            }
        }
    }
}

impl ContentSnapshot {
    pub fn resource(&self) -> ObjectId {
        self.content.resource()
    }

    pub fn byte_len(&self) -> u64 {
        self.content.byte_len()
    }

    pub fn encode(&self) -> Result<Vec<u8>> {
        let mut payload = Vec::new();
        self.encode_to(&mut payload, &self.content)?;
        Ok(payload)
    }

    pub fn encode_into(&self, sink: &mut dyn PayloadSink) -> Result<()> {
        self.encode_to(sink, &self.content)
    }

    pub fn encode_to(&self, sink: &mut dyn PayloadSink, data: &dyn LayerData) -> Result<()> {
        Self::encode_parts(
            sink,
            self.stage,
            &self.layouts,
            self.complete,
            &self.content,
            data,
        )
    }

    pub fn encode_parts(
        sink: &mut dyn PayloadSink,
        stage: ContentStage,
        layouts: &[LayoutRange],
        complete: bool,
        content: &Content,
        data: &dyn LayerData,
    ) -> Result<()> {
        let mut header = Writer::new();
        stage.encode(&mut header);
        put_vec(&mut header, layouts, |writer, layout| {
            layout.encode(writer);
            Ok(())
        })?;
        header.u8(u8::from(complete));
        sink.bytes(&header.finish());
        match content {
            Content::Buffer { buffer, .. } => {
                let mut header = Writer::new();
                header.u8(0);
                header.u32(buffer.raw());
                header.u32(layer_len(data, 0)?);
                sink.bytes(&header.finish());
                data.layer_bytes(0, sink);
            }
            Content::Image {
                image,
                format,
                extent,
                source_samples,
                samples,
                layers,
            } => {
                let mut header = Writer::new();
                header.u8(1);
                header.u32(image.raw());
                header.u32(format.vulkan_code());
                put_uints(&mut header, extent);
                header.u32(*source_samples);
                samples.encode(&mut header);
                header.count(layers.len())?;
                sink.bytes(&header.finish());
                for (index, layer) in layers.iter().enumerate() {
                    let mut header = Writer::new();
                    layer.encode_header(&mut header, layer_len(data, index)?);
                    sink.bytes(&header.finish());
                    data.layer_bytes(index, sink);
                }
            }
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let stage = ContentStage::decode(reader)?;
        let layouts = get_vec(reader, LayoutRange::decode)?;
        let complete = reader.u8()? != 0;
        Ok(Self {
            stage,
            layouts,
            content: Content::decode(reader)?,
            complete,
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
        source_samples: u32,
        samples: ContentSamples,
        layers: Vec<ContentLayer>,
    },
}

fn layer_len(data: &dyn LayerData, layer: usize) -> Result<u32> {
    let len = data.layer_len(layer);
    u32::try_from(len).map_err(|_| Error::OutOfRange {
        kind: "content layer bytes",
        value: len as u64,
        limit: u64::from(u32::MAX),
    })
}

impl Content {
    pub fn resource(&self) -> ObjectId {
        match self {
            Self::Buffer { buffer, .. } => *buffer,
            Self::Image { image, .. } => *image,
        }
    }

    pub fn source_samples(&self) -> u32 {
        match self {
            Self::Buffer { .. } => 1,
            Self::Image { source_samples, .. } => *source_samples,
        }
    }

    pub fn samples(&self) -> ContentSamples {
        match self {
            Self::Buffer { .. } => ContentSamples::Single,
            Self::Image { samples, .. } => *samples,
        }
    }

    pub fn lossy(&self) -> bool {
        self.samples().stored_samples() < self.source_samples()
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
                let source_samples = reader.u32()?;
                let samples = ContentSamples::decode(reader, source_samples)?;
                let layers = get_vec(reader, ContentLayer::decode)?;
                Self::Image {
                    image,
                    format,
                    extent,
                    source_samples,
                    samples,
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
    pub const fn category(&self) -> lampas_capture::Category {
        match self {
            Self::Buffer { .. } => lampas_capture::Category::Geometry,
            Self::Image { .. } => lampas_capture::Category::Texture,
        }
    }

    pub fn multi(&self) -> Option<(u32, ContentSamples)> {
        match self {
            Self::Image {
                source_samples,
                samples,
                ..
            } if *source_samples > 1 => Some((*source_samples, *samples)),
            _ => None,
        }
    }
}
