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
    pub sample: u32,
    pub aspect: ImageAspect,
    pub row_pitch: u32,
    pub data: Vec<u8>,
}

impl ContentLayer {
    pub fn encode_header(&self, writer: &mut Writer, data_len: u32) {
        writer.u32(self.mip_level);
        writer.u32(self.array_layer);
        writer.u32(self.sample);
        writer.u8(self.aspect.code());
        writer.u32(self.row_pitch);
        writer.u32(data_len);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let mip_level = reader.u32()?;
        let array_layer = reader.u32()?;
        let sample = reader.u32()?;
        let code = reader.u8()?;
        let aspect = ImageAspect::from_code(code).ok_or(Error::UnknownTag {
            kind: "image aspect",
            value: u32::from(code),
        })?;
        Ok(Self {
            mip_level,
            array_layer,
            sample,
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
    Sampled { samples: u32 },
}

impl ContentSamples {
    pub const fn stored_samples(self) -> u32 {
        match self {
            Self::Single => 1,
            Self::Sampled { samples } => samples,
        }
    }

    pub fn encode(self, writer: &mut Writer) {
        match self {
            Self::Single => writer.u8(0),
            Self::Sampled { samples } => {
                writer.u8(1);
                writer.u32(samples);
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
            Self::Sampled { samples } => format!("{samples} of {source_samples} samples"),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
pub enum ContentGap {
    UnpackableSamples,
    UnsampledMsaa,
    UnmutableMsaa,
    ExtractorUnavailable,
    ExtractionViewFormat,
    ExtractionViewFailed,
    DescriptorExhausted,
    AliasFailed,
    HostUnreachable,
    Unexplained,
}

impl ContentGap {
    pub const ALL: [Self; 10] = [
        Self::UnpackableSamples,
        Self::UnsampledMsaa,
        Self::UnmutableMsaa,
        Self::ExtractorUnavailable,
        Self::ExtractionViewFormat,
        Self::ExtractionViewFailed,
        Self::DescriptorExhausted,
        Self::AliasFailed,
        Self::HostUnreachable,
        Self::Unexplained,
    ];

    pub const fn code(self) -> u8 {
        match self {
            Self::UnpackableSamples => 0,
            Self::UnsampledMsaa => 1,
            Self::UnmutableMsaa => 2,
            Self::ExtractorUnavailable => 3,
            Self::ExtractionViewFormat => 4,
            Self::ExtractionViewFailed => 5,
            Self::DescriptorExhausted => 6,
            Self::AliasFailed => 7,
            Self::HostUnreachable => 8,
            Self::Unexplained => 9,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::UnpackableSamples),
            1 => Some(Self::UnsampledMsaa),
            2 => Some(Self::UnmutableMsaa),
            3 => Some(Self::ExtractorUnavailable),
            4 => Some(Self::ExtractionViewFormat),
            5 => Some(Self::ExtractionViewFailed),
            6 => Some(Self::DescriptorExhausted),
            7 => Some(Self::AliasFailed),
            8 => Some(Self::HostUnreachable),
            9 => Some(Self::Unexplained),
            _ => None,
        }
    }

    pub const fn describe(self) -> &'static str {
        match self {
            Self::UnpackableSamples => {
                "its multisampled format is not extractable sample by sample"
            }
            Self::UnsampledMsaa => {
                "it was created before capture without sampled usage, so its multisampled content could not be extracted"
            }
            Self::UnmutableMsaa => {
                "it was created before capture without mutable format, so its multisampled color content could not be extracted"
            }
            Self::ExtractorUnavailable => {
                "the multisample extraction pipelines could not be created on the capture device"
            }
            Self::ExtractionViewFormat => "an aspect has no per-sample extraction view format",
            Self::ExtractionViewFailed => "a multisample extraction view could not be created",
            Self::DescriptorExhausted => {
                "the capture ran out of multisample extraction descriptors"
            }
            Self::AliasFailed => "a sparse memory range could not be aliased for readback",
            Self::HostUnreachable => {
                "host written content could not be read from the memory the application mapped"
            }
            Self::Unexplained => {
                "its content misses bytes the capture cannot attribute to a known cause"
            }
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Completeness {
    pub gaps: Vec<ContentGap>,
}

impl Completeness {
    pub const fn complete() -> Self {
        Self { gaps: Vec::new() }
    }

    pub fn is_complete(&self) -> bool {
        self.gaps.is_empty()
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        put_vec(writer, &self.gaps, |writer, gap| {
            writer.u8(gap.code());
            Ok(())
        })
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let gaps = get_vec(reader, |reader| {
            let code = reader.u8()?;
            ContentGap::from_code(code).ok_or(Error::UnknownTag {
                kind: "content gap",
                value: u32::from(code),
            })
        })?;
        Ok(Self { gaps })
    }
}

#[derive(Clone, Debug)]
pub struct ContentSnapshot {
    pub stage: ContentStage,
    pub layouts: Vec<LayoutRange>,
    pub content: Content,
    pub completeness: Completeness,
}

impl ContentSnapshot {
    pub fn is_complete(&self) -> bool {
        self.completeness.is_complete()
    }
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
            Self::Memory { ranges, .. } => {
                ranges.get(layer).map(|range| range.data.len()).unwrap_or(0)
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
            Self::Memory { ranges, .. } => {
                if let Some(range) = ranges.get(layer) {
                    sink.bytes(&range.data);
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
            &self.completeness,
            &self.content,
            data,
        )
    }

    pub fn encode_parts(
        sink: &mut dyn PayloadSink,
        stage: ContentStage,
        layouts: &[LayoutRange],
        completeness: &Completeness,
        content: &Content,
        data: &dyn LayerData,
    ) -> Result<()> {
        let mut header = Writer::new();
        stage.encode(&mut header);
        put_vec(&mut header, layouts, |writer, layout| {
            layout.encode(writer);
            Ok(())
        })?;
        completeness.encode(&mut header)?;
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
            Content::Memory { memory, ranges } => {
                let mut header = Writer::new();
                header.u8(2);
                header.u32(memory.raw());
                header.count(ranges.len())?;
                sink.bytes(&header.finish());
                for (index, range) in ranges.iter().enumerate() {
                    let mut header = Writer::new();
                    header.u64(range.offset);
                    header.u32(layer_len(data, index)?);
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
        let completeness = Completeness::decode(reader)?;
        Ok(Self {
            stage,
            layouts,
            content: Content::decode(reader)?,
            completeness,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum VerifyPhase {
    Stage,
    LayoutCount,
    Layouts,
    Complete,
    Gap,
    Tag,
    BufferId,
    BufferLength,
    ImageId,
    Format,
    Extent,
    SourceSamples,
    SampleKind,
    SampleCount,
    LayerCount,
    LayerMip,
    LayerArray,
    LayerSample,
    LayerAspect,
    LayerPitch,
    LayerLength,
    MemoryId,
    MemoryRangeCount,
    MemoryRangeOffset,
    MemoryRangeLength,
    KeyCount,
    Done,
}

impl VerifyPhase {
    const fn name(self) -> &'static str {
        match self {
            Self::Stage => "the content stage",
            Self::LayoutCount => "the content layout count",
            Self::Layouts => "the content layouts",
            Self::Complete => "the content completeness flag",
            Self::Tag => "the content kind",
            Self::BufferId | Self::BufferLength => "the captured buffer header",
            Self::ImageId | Self::Format => "the captured image header",
            Self::Extent => "the image extent",
            Self::SourceSamples => "the image sample count",
            Self::SampleKind | Self::SampleCount => "the stored sample layout",
            Self::LayerCount => "the captured layer count",
            Self::LayerMip
            | Self::LayerArray
            | Self::LayerSample
            | Self::LayerAspect
            | Self::LayerPitch => "a captured layer header",
            Self::LayerLength => "a captured layer length",
            Self::MemoryId | Self::MemoryRangeCount => "the captured memory header",
            Self::MemoryRangeOffset | Self::MemoryRangeLength => "a captured memory range header",
            Self::Gap => "a content gap",
            Self::KeyCount => "a dedup block count",
            Self::Done => "the content payload",
        }
    }
}

pub struct ContentVerifier {
    data: Vec<u8>,
    start: usize,
    skip: u64,
    phase: VerifyPhase,
    stage: ContentStage,
    resource: ObjectId,
    layouts_left: u32,
    extent_left: u32,
    source_samples: u32,
    samples: Option<ContentSamples>,
    layers_left: u32,
    ranges_left: u32,
    gaps_left: u32,
    failure: Option<Error>,
    manifest: bool,
    pending_len: u32,
    pending_phase: VerifyPhase,
}

impl Default for ContentVerifier {
    fn default() -> Self {
        Self::new()
    }
}

impl ContentVerifier {
    pub fn new() -> Self {
        Self::with_manifest(false)
    }

    pub fn manifest() -> Self {
        Self::with_manifest(true)
    }

    fn with_manifest(manifest: bool) -> Self {
        Self {
            data: Vec::new(),
            start: 0,
            skip: 0,
            phase: VerifyPhase::Stage,
            stage: ContentStage::Start,
            resource: ObjectId::NONE,
            layouts_left: 0,
            extent_left: 0,
            source_samples: 1,
            samples: None,
            layers_left: 0,
            ranges_left: 0,
            gaps_left: 0,
            failure: None,
            manifest,
            pending_len: 0,
            pending_phase: VerifyPhase::Done,
        }
    }

    fn verify_key_count(&mut self, length: u32) -> Result<bool> {
        let Some(count) = self.u32() else {
            return Ok(false);
        };
        let expected = u64::from(length).div_ceil(crate::vulkan::manifest::DEDUP_BLOCK_BYTES);
        if u64::from(count) != expected {
            return Err(Error::OutOfRange {
                kind: "dedup block count",
                value: u64::from(count),
                limit: expected,
            });
        }
        self.skip = u64::from(count) * crate::vulkan::manifest::DEDUP_KEY_BYTES as u64;
        Ok(true)
    }

    pub fn feed(&mut self, bytes: &[u8]) {
        if self.failure.is_some() {
            return;
        }
        self.data.extend_from_slice(bytes);
        if let Err(error) = self.advance() {
            self.failure = Some(error);
        }
    }

    pub fn finish(mut self) -> Result<(ContentStage, ObjectId)> {
        if let Some(error) = self.failure.take() {
            return Err(error);
        }
        self.advance()?;
        if self.skip != 0 {
            return Err(Error::TruncatedContent { part: "layer data" });
        }
        if self.phase != VerifyPhase::Done {
            return Err(Error::TruncatedContent {
                part: self.phase.name(),
            });
        }
        if self.start != self.data.len() {
            return Err(Error::Binary(lampas_core::binary::Error::Trailing(
                self.data.len() - self.start,
            )));
        }
        Ok((self.stage, self.resource))
    }

    fn ready(&self, bytes: usize) -> bool {
        self.data.len() - self.start >= bytes
    }

    fn take(&mut self, bytes: usize) -> Option<&[u8]> {
        if !self.ready(bytes) {
            return None;
        }
        let slice = &self.data[self.start..self.start + bytes];
        self.start += bytes;
        Some(slice)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|bytes| bytes[0])
    }

    fn u32(&mut self) -> Option<u32> {
        self.take(4)
            .map(|bytes| u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    fn u64(&mut self) -> Option<u64> {
        self.take(8).map(|bytes| {
            u64::from_le_bytes([
                bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
            ])
        })
    }

    fn advance(&mut self) -> Result<()> {
        loop {
            if self.skip > 0 {
                let available = (self.data.len() - self.start) as u64;
                let consumed = self.skip.min(available);
                self.start += consumed as usize;
                self.skip -= consumed;
                if self.skip > 0 {
                    self.compact();
                    return Ok(());
                }
                continue;
            }
            if self.phase == VerifyPhase::Done {
                self.compact();
                return Ok(());
            }
            if !self.step()? {
                self.compact();
                return Ok(());
            }
        }
    }

    fn compact(&mut self) {
        if self.start > 0 {
            self.data.drain(..self.start);
            self.start = 0;
        }
    }

    fn step(&mut self) -> Result<bool> {
        match self.phase {
            VerifyPhase::Stage => {
                let Some(code) = self.u8() else {
                    return Ok(false);
                };
                self.stage = ContentStage::from_code(code).ok_or(Error::UnknownTag {
                    kind: "content stage",
                    value: u32::from(code),
                })?;
                self.phase = VerifyPhase::LayoutCount;
            }
            VerifyPhase::LayoutCount => {
                let Some(count) = self.u32() else {
                    return Ok(false);
                };
                self.layouts_left = count;
                self.phase = if count == 0 {
                    VerifyPhase::Complete
                } else {
                    VerifyPhase::Layouts
                };
            }
            VerifyPhase::Layouts => {
                if self.layouts_left == 0 {
                    self.phase = VerifyPhase::Complete;
                    return Ok(true);
                }
                if self.take(24).is_none() {
                    return Ok(false);
                }
                self.layouts_left -= 1;
            }
            VerifyPhase::Complete => {
                let Some(count) = self.u32() else {
                    return Ok(false);
                };
                self.gaps_left = count;
                self.phase = if count == 0 {
                    VerifyPhase::Tag
                } else {
                    VerifyPhase::Gap
                };
            }
            VerifyPhase::Gap => {
                if self.gaps_left == 0 {
                    self.phase = VerifyPhase::Tag;
                    return Ok(true);
                }
                let Some(value) = self.u8() else {
                    return Ok(false);
                };
                if ContentGap::from_code(value).is_none() {
                    return Err(Error::UnknownTag {
                        kind: "content gap",
                        value: u32::from(value),
                    });
                }
                self.gaps_left -= 1;
            }
            VerifyPhase::Tag => {
                let Some(tag) = self.u8() else {
                    return Ok(false);
                };
                self.phase = match tag {
                    0 => VerifyPhase::BufferId,
                    1 => VerifyPhase::ImageId,
                    2 => VerifyPhase::MemoryId,
                    value => {
                        return Err(Error::UnknownTag {
                            kind: "content",
                            value: u32::from(value),
                        });
                    }
                };
            }
            VerifyPhase::MemoryId => {
                let Some(id) = self.u32() else {
                    return Ok(false);
                };
                self.resource = ObjectId::from_raw(id);
                self.phase = VerifyPhase::MemoryRangeCount;
            }
            VerifyPhase::MemoryRangeCount => {
                let Some(count) = self.u32() else {
                    return Ok(false);
                };
                self.ranges_left = count;
                self.phase = if count == 0 {
                    VerifyPhase::Done
                } else {
                    VerifyPhase::MemoryRangeOffset
                };
            }
            VerifyPhase::MemoryRangeOffset => {
                if self.u64().is_none() {
                    return Ok(false);
                }
                self.phase = VerifyPhase::MemoryRangeLength;
            }
            VerifyPhase::MemoryRangeLength => {
                let Some(length) = self.u32() else {
                    return Ok(false);
                };
                self.ranges_left -= 1;
                let next = if self.ranges_left == 0 {
                    VerifyPhase::Done
                } else {
                    VerifyPhase::MemoryRangeOffset
                };
                if self.manifest {
                    self.pending_len = length;
                    self.pending_phase = next;
                    self.phase = VerifyPhase::KeyCount;
                } else {
                    self.skip = u64::from(length);
                    self.phase = next;
                }
            }
            VerifyPhase::BufferId => {
                let Some(id) = self.u32() else {
                    return Ok(false);
                };
                self.resource = ObjectId::from_raw(id);
                self.phase = VerifyPhase::BufferLength;
            }
            VerifyPhase::BufferLength => {
                let Some(length) = self.u32() else {
                    return Ok(false);
                };
                if self.manifest {
                    self.pending_len = length;
                    self.pending_phase = VerifyPhase::Done;
                    self.phase = VerifyPhase::KeyCount;
                } else {
                    self.skip = u64::from(length);
                    self.phase = VerifyPhase::Done;
                }
            }
            VerifyPhase::ImageId => {
                let Some(id) = self.u32() else {
                    return Ok(false);
                };
                self.resource = ObjectId::from_raw(id);
                self.phase = VerifyPhase::Format;
            }
            VerifyPhase::Format => {
                let Some(code) = self.u32() else {
                    return Ok(false);
                };
                if PixelFormat::from_vulkan_code(code).is_none() {
                    return Err(Error::UnknownPixelFormat { code });
                }
                self.extent_left = 3;
                self.phase = VerifyPhase::Extent;
            }
            VerifyPhase::Extent => {
                if self.extent_left == 0 {
                    self.phase = VerifyPhase::SourceSamples;
                    return Ok(true);
                }
                if self.u32().is_none() {
                    return Ok(false);
                }
                self.extent_left -= 1;
            }
            VerifyPhase::SourceSamples => {
                let Some(samples) = self.u32() else {
                    return Ok(false);
                };
                if samples == 0 {
                    return Err(Error::OutOfRange {
                        kind: "source sample count",
                        value: 0,
                        limit: u64::from(u32::MAX),
                    });
                }
                self.source_samples = samples;
                self.phase = VerifyPhase::SampleKind;
            }
            VerifyPhase::SampleKind => {
                let Some(tag) = self.u8() else {
                    return Ok(false);
                };
                self.phase = match tag {
                    0 => {
                        self.samples = Some(ContentSamples::Single);
                        VerifyPhase::LayerCount
                    }
                    1 => VerifyPhase::SampleCount,
                    value => {
                        return Err(Error::UnknownTag {
                            kind: "content samples",
                            value: u32::from(value),
                        });
                    }
                };
            }
            VerifyPhase::SampleCount => {
                let Some(samples) = self.u32() else {
                    return Ok(false);
                };
                if samples == 0 || samples > self.source_samples {
                    return Err(Error::OutOfRange {
                        kind: "stored sample count",
                        value: u64::from(samples),
                        limit: u64::from(self.source_samples),
                    });
                }
                self.samples = Some(ContentSamples::Sampled { samples });
                self.phase = VerifyPhase::LayerCount;
            }
            VerifyPhase::LayerCount => {
                let Some(count) = self.u32() else {
                    return Ok(false);
                };
                self.layers_left = count;
                self.phase = if count == 0 {
                    VerifyPhase::Done
                } else {
                    VerifyPhase::LayerMip
                };
            }
            VerifyPhase::LayerMip => {
                if self.u32().is_none() {
                    return Ok(false);
                }
                self.phase = VerifyPhase::LayerArray;
            }
            VerifyPhase::LayerArray => {
                if self.u32().is_none() {
                    return Ok(false);
                }
                self.phase = VerifyPhase::LayerSample;
            }
            VerifyPhase::LayerSample => {
                let Some(sample) = self.u32() else {
                    return Ok(false);
                };
                let stored = self
                    .samples
                    .unwrap_or(ContentSamples::Single)
                    .stored_samples();
                if sample >= stored.max(1) {
                    return Err(Error::OutOfRange {
                        kind: "stored sample index",
                        value: u64::from(sample),
                        limit: u64::from(stored.max(1)),
                    });
                }
                self.phase = VerifyPhase::LayerAspect;
            }
            VerifyPhase::LayerAspect => {
                let Some(code) = self.u8() else {
                    return Ok(false);
                };
                if ImageAspect::from_code(code).is_none() {
                    return Err(Error::UnknownTag {
                        kind: "image aspect",
                        value: u32::from(code),
                    });
                }
                self.phase = VerifyPhase::LayerPitch;
            }
            VerifyPhase::LayerPitch => {
                if self.u32().is_none() {
                    return Ok(false);
                }
                self.phase = VerifyPhase::LayerLength;
            }
            VerifyPhase::LayerLength => {
                let Some(length) = self.u32() else {
                    return Ok(false);
                };
                self.layers_left -= 1;
                let next = if self.layers_left == 0 {
                    VerifyPhase::Done
                } else {
                    VerifyPhase::LayerMip
                };
                if self.manifest {
                    self.pending_len = length;
                    self.pending_phase = next;
                    self.phase = VerifyPhase::KeyCount;
                } else {
                    self.skip = u64::from(length);
                    self.phase = next;
                }
            }
            VerifyPhase::KeyCount => {
                if !self.verify_key_count(self.pending_len)? {
                    return Ok(false);
                }
                self.phase = self.pending_phase;
            }
            VerifyPhase::Done => return Ok(false),
        }
        Ok(true)
    }
}

#[derive(Clone, Debug)]
pub struct MemoryContentRange {
    pub offset: u64,
    pub data: Vec<u8>,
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
    Memory {
        memory: ObjectId,
        ranges: Vec<MemoryContentRange>,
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
            Self::Memory { memory, .. } => *memory,
        }
    }

    pub fn source_samples(&self) -> u32 {
        match self {
            Self::Buffer { .. } | Self::Memory { .. } => 1,
            Self::Image { source_samples, .. } => *source_samples,
        }
    }

    pub fn samples(&self) -> ContentSamples {
        match self {
            Self::Buffer { .. } | Self::Memory { .. } => ContentSamples::Single,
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
            Self::Memory { ranges, .. } => ranges.iter().map(|range| range.data.len() as u64).sum(),
        }
    }

    pub fn layer(&self, mip_level: u32, array_layer: u32) -> Option<&ContentLayer> {
        match self {
            Self::Buffer { .. } | Self::Memory { .. } => None,
            Self::Image { layers, .. } => layers.iter().find(|layer| {
                layer.mip_level == mip_level
                    && layer.array_layer == array_layer
                    && layer.sample == 0
            }),
        }
    }

    pub fn layer_with_aspect(
        &self,
        mip_level: u32,
        array_layer: u32,
        sample: u32,
        aspect: ImageAspect,
    ) -> Option<&ContentLayer> {
        match self {
            Self::Buffer { .. } | Self::Memory { .. } => None,
            Self::Image { layers, .. } => layers.iter().find(|layer| {
                layer.mip_level == mip_level
                    && layer.array_layer == array_layer
                    && layer.sample == sample
                    && layer.aspect == aspect
            }),
        }
    }

    pub fn aspects(&self, mip_level: u32, array_layer: u32) -> Vec<ImageAspect> {
        match self {
            Self::Buffer { .. } | Self::Memory { .. } => Vec::new(),
            Self::Image { layers, .. } => layers
                .iter()
                .filter(|layer| {
                    layer.mip_level == mip_level
                        && layer.array_layer == array_layer
                        && layer.sample == 0
                })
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
            2 => {
                let memory = ObjectId::from_raw(reader.u32()?);
                let ranges = get_vec(reader, |reader| {
                    Ok(MemoryContentRange {
                        offset: reader.u64()?,
                        data: get_bytes(reader)?,
                    })
                })?;
                Self::Memory { memory, ranges }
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
    pub const fn category(&self) -> lampas_format::Category {
        match self {
            Self::Buffer { .. } | Self::Memory { .. } => lampas_format::Category::Geometry,
            Self::Image { .. } => lampas_format::Category::Texture,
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
