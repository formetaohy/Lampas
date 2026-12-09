use lampas_core::ObjectId;
use lampas_core::ObjectKind;
use lampas_core::binary::{Reader, Writer};

use crate::codec::{
    get_bytes, get_option_u32, get_option_u64, get_vec, put_bytes, put_option_u32, put_option_u64,
    put_vec,
};
use crate::error::{Error, Result};
use crate::vulkan::command::{Rect, Viewport};
use crate::vulkan::query::EventObject;
use crate::vulkan::state::{ColorBlendAttachment, StencilOpState};

pub const MAX_SUBRESOURCES: u64 = 1 << 16;
pub const MAX_IMAGE_SUBRESOURCES: u64 = 1 << 20;

pub const SPARSE_BINDING_FLAG: u32 = 1;

fn dimension(value: u32, kind: &'static str) -> Result<u32> {
    if value == 0 {
        return Err(Error::MissingDimension { kind });
    }
    if u64::from(value) > MAX_SUBRESOURCES {
        return Err(Error::OutOfRange {
            kind,
            value: u64::from(value),
            limit: MAX_SUBRESOURCES,
        });
    }
    Ok(value)
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryBinding {
    pub memory: Option<ObjectId>,
    pub offset: u64,
    pub size: u64,
}

impl MemoryBinding {
    pub fn encode(&self, writer: &mut Writer) {
        put_option_u32(writer, self.memory.map(|id| id.raw()));
        writer.u64(self.offset);
        writer.u64(self.size);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            memory: get_option_u32(reader)?.map(ObjectId::from_raw),
            offset: reader.u64()?,
            size: reader.u64()?,
        })
    }
}

#[derive(Clone, Debug)]
pub enum Object {
    Buffer(Buffer),
    BufferView(BufferView),
    Image(Image),
    ImageView(ImageView),
    Sampler(Sampler),
    Shader(Shader),
    GraphicsPipeline(Box<GraphicsPipeline>),
    ComputePipeline(ComputePipeline),
    RenderPass(RenderPass),
    Framebuffer(Framebuffer),
    DescriptorSetLayout(DescriptorSetLayout),
    PipelineLayout(PipelineLayout),
    DescriptorSet(DescriptorSet),
    Memory(Memory),
    Semaphore(Semaphore),
    Swapchain(Swapchain),
    CommandBuffer(CommandBuffer),
    CommandPool(CommandPool),
    QueryPool(crate::vulkan::query::QueryPool),
    Event(EventObject),
    Fence(crate::vulkan::query::FenceObject),
    SamplerYcbcrConversion(SamplerYcbcrConversion),
    AccelerationStructure(AccelerationStructure),
    RayTracingPipeline(RayTracingPipeline),
    ShaderObject(ShaderObject),
}

impl Object {
    pub fn set_memory(&mut self, binding: MemoryBinding) {
        match self {
            Self::Buffer(buffer) => buffer.memory = binding,
            Self::Image(image) => image.memory = binding,
            _ => {}
        }
    }

    pub fn memory(&self) -> Option<MemoryBinding> {
        match self {
            Self::Buffer(buffer) => Some(buffer.memory),
            Self::Image(image) => Some(image.memory),
            _ => None,
        }
    }

    pub fn kind(&self) -> ObjectKind {
        match self {
            Self::Buffer(_) => ObjectKind::Buffer,
            Self::BufferView(_) => ObjectKind::BufferView,
            Self::Image(_) => ObjectKind::Image,
            Self::ImageView(_) => ObjectKind::ImageView,
            Self::Sampler(_) => ObjectKind::Sampler,
            Self::Shader(_) => ObjectKind::Shader,
            Self::GraphicsPipeline(_) => ObjectKind::GraphicsPipeline,
            Self::ComputePipeline(_) => ObjectKind::ComputePipeline,
            Self::RenderPass(_) => ObjectKind::RenderPass,
            Self::Framebuffer(_) => ObjectKind::Framebuffer,
            Self::DescriptorSetLayout(_) => ObjectKind::DescriptorSetLayout,
            Self::PipelineLayout(_) => ObjectKind::PipelineLayout,
            Self::DescriptorSet(_) => ObjectKind::DescriptorSet,
            Self::Memory(_) => ObjectKind::Memory,
            Self::Semaphore(_) => ObjectKind::Semaphore,
            Self::Swapchain(_) => ObjectKind::Swapchain,
            Self::CommandBuffer(_) => ObjectKind::CommandBuffer,
            Self::CommandPool(_) => ObjectKind::CommandPool,
            Self::QueryPool(_) => ObjectKind::QueryPool,
            Self::SamplerYcbcrConversion(_) => ObjectKind::SamplerYcbcrConversion,
            Self::Event(_) => ObjectKind::Event,
            Self::Fence(_) => ObjectKind::Fence,
            Self::AccelerationStructure(_) => ObjectKind::AccelerationStructure,
            Self::RayTracingPipeline(_) => ObjectKind::RayTracingPipeline,
            Self::ShaderObject(_) => ObjectKind::ShaderObject,
        }
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        match self {
            Self::Buffer(value) => {
                writer.u8(0);
                value.encode(writer)
            }
            Self::Image(value) => {
                writer.u8(1);
                value.encode(writer)
            }
            Self::ImageView(value) => {
                writer.u8(2);
                value.encode(writer)
            }
            Self::Sampler(value) => {
                writer.u8(3);
                value.encode(writer)
            }
            Self::Shader(value) => {
                writer.u8(4);
                value.encode(writer)
            }
            Self::GraphicsPipeline(value) => {
                writer.u8(5);
                value.encode(writer)
            }
            Self::ComputePipeline(value) => {
                writer.u8(6);
                value.encode(writer)
            }
            Self::RenderPass(value) => {
                writer.u8(7);
                value.encode(writer)
            }
            Self::Framebuffer(value) => {
                writer.u8(8);
                value.encode(writer)
            }
            Self::DescriptorSetLayout(value) => {
                writer.u8(9);
                value.encode(writer)
            }
            Self::PipelineLayout(value) => {
                writer.u8(10);
                value.encode(writer)
            }
            Self::DescriptorSet(value) => {
                writer.u8(11);
                value.encode(writer)
            }
            Self::Swapchain(value) => {
                writer.u8(12);
                value.encode(writer)
            }
            Self::Memory(value) => {
                writer.u8(13);
                value.encode(writer)
            }
            Self::Semaphore(value) => {
                writer.u8(14);
                value.encode(writer)
            }
            Self::CommandBuffer(value) => {
                writer.u8(15);
                value.encode(writer)
            }
            Self::CommandPool(value) => {
                writer.u8(16);
                value.encode(writer)
            }
            Self::BufferView(value) => {
                writer.u8(17);
                value.encode(writer)
            }
            Self::QueryPool(value) => {
                writer.u8(18);
                value.encode(writer);
                Ok(())
            }
            Self::Event(value) => {
                writer.u8(19);
                value.encode(writer);
                Ok(())
            }
            Self::SamplerYcbcrConversion(value) => {
                writer.u8(20);
                value.encode(writer)
            }
            Self::AccelerationStructure(value) => {
                writer.u8(21);
                value.encode(writer);
                Ok(())
            }
            Self::RayTracingPipeline(value) => {
                writer.u8(22);
                value.encode(writer)
            }
            Self::ShaderObject(value) => {
                writer.u8(23);
                value.encode(writer)
            }
            Self::Fence(value) => {
                writer.u8(24);
                value.encode(writer);
                Ok(())
            }
        }
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(match reader.u8()? {
            0 => Self::Buffer(Buffer::decode(reader)?),
            1 => Self::Image(Image::decode(reader)?),
            2 => Self::ImageView(ImageView::decode(reader)?),
            3 => Self::Sampler(Sampler::decode(reader)?),
            4 => Self::Shader(Shader::decode(reader)?),
            5 => Self::GraphicsPipeline(Box::new(GraphicsPipeline::decode(reader)?)),
            6 => Self::ComputePipeline(ComputePipeline::decode(reader)?),
            7 => Self::RenderPass(RenderPass::decode(reader)?),
            8 => Self::Framebuffer(Framebuffer::decode(reader)?),
            9 => Self::DescriptorSetLayout(DescriptorSetLayout::decode(reader)?),
            10 => Self::PipelineLayout(PipelineLayout::decode(reader)?),
            11 => Self::DescriptorSet(DescriptorSet::decode(reader)?),
            12 => Self::Swapchain(Swapchain::decode(reader)?),
            13 => Self::Memory(Memory::decode(reader)?),
            14 => Self::Semaphore(Semaphore::decode(reader)?),
            15 => Self::CommandBuffer(CommandBuffer::decode(reader)?),
            16 => Self::CommandPool(CommandPool::decode(reader)?),
            17 => Self::BufferView(BufferView::decode(reader)?),
            18 => Self::QueryPool(crate::vulkan::query::QueryPool::decode(reader)?),
            19 => Self::Event(EventObject::decode(reader)?),
            20 => Self::SamplerYcbcrConversion(SamplerYcbcrConversion::decode(reader)?),
            21 => Self::AccelerationStructure(AccelerationStructure::decode(reader)?),
            22 => Self::RayTracingPipeline(RayTracingPipeline::decode(reader)?),
            23 => Self::ShaderObject(ShaderObject::decode(reader)?),
            24 => Self::Fence(crate::vulkan::query::FenceObject::decode(reader)?),
            value => {
                return Err(Error::UnknownTag {
                    kind: "object",
                    value: u32::from(value),
                });
            }
        })
    }
}

#[derive(Clone, Debug)]
pub struct Buffer {
    pub size: u64,
    pub usage: u32,
    pub flags: u32,
    pub sharing_mode: u32,
    pub queue_families: Vec<u32>,
    pub memory: MemoryBinding,
}

impl Buffer {
    pub fn sparse(&self) -> bool {
        self.flags & SPARSE_BINDING_FLAG != 0
    }

    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.size);
        writer.u32(self.usage);
        writer.u32(self.flags);
        writer.u32(self.sharing_mode);
        put_vec(writer, &self.queue_families, |writer, value| {
            writer.u32(*value);
            Ok(())
        })?;
        self.memory.encode(writer);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            size: reader.u64()?,
            usage: reader.u32()?,
            flags: reader.u32()?,
            sharing_mode: reader.u32()?,
            queue_families: get_vec(reader, |reader| Ok(reader.u32()?))?,
            memory: MemoryBinding::decode(reader)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Image {
    pub extent: [u32; 3],
    pub format: u32,
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub usage: u32,
    pub flags: u32,
    pub tiling: u32,
    pub image_type: u32,
    pub sharing_mode: u32,
    pub queue_families: Vec<u32>,
    pub view_formats: Vec<u32>,
    pub stencil_usage: Option<u32>,
    pub external_handle_types: u32,
    pub initial_layout: u32,
    pub memory: MemoryBinding,
}

impl Image {
    pub fn sparse(&self) -> bool {
        self.flags & SPARSE_BINDING_FLAG != 0
    }

    pub fn mutable_format(&self) -> bool {
        !self.view_formats.is_empty()
    }

    fn encode(&self, writer: &mut Writer) -> Result<()> {
        for value in self.extent {
            writer.u32(value);
        }
        writer.u32(self.format);
        writer.u32(self.mip_levels);
        writer.u32(self.array_layers);
        writer.u32(self.samples);
        writer.u32(self.usage);
        writer.u32(self.flags);
        writer.u32(self.tiling);
        writer.u32(self.image_type);
        writer.u32(self.sharing_mode);
        put_vec(writer, &self.queue_families, |writer, value| {
            writer.u32(*value);
            Ok(())
        })?;
        put_vec(writer, &self.view_formats, |writer, value| {
            writer.u32(*value);
            Ok(())
        })?;
        match self.stencil_usage {
            Some(usage) => {
                writer.u8(1);
                writer.u32(usage);
            }
            None => writer.u8(0),
        }
        writer.u32(self.external_handle_types);
        writer.u32(self.initial_layout);
        self.memory.encode(writer);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let extent = [reader.u32()?, reader.u32()?, reader.u32()?];
        let format = reader.u32()?;
        let mip_levels = dimension(reader.u32()?, "mip level count")?;
        let array_layers = dimension(reader.u32()?, "array layer count")?;
        let subresources = u64::from(mip_levels) * u64::from(array_layers);
        if subresources > MAX_IMAGE_SUBRESOURCES {
            return Err(Error::OutOfRange {
                kind: "image subresource count",
                value: subresources,
                limit: MAX_IMAGE_SUBRESOURCES,
            });
        }
        Ok(Self {
            extent,
            format,
            mip_levels,
            array_layers,
            samples: reader.u32()?,
            usage: reader.u32()?,
            flags: reader.u32()?,
            tiling: reader.u32()?,
            image_type: reader.u32()?,
            sharing_mode: reader.u32()?,
            queue_families: get_vec(reader, |reader| Ok(reader.u32()?))?,
            view_formats: get_vec(reader, |reader| Ok(reader.u32()?))?,
            stencil_usage: match reader.u8()? {
                0 => None,
                1 => Some(reader.u32()?),
                tag => {
                    return Err(Error::OutOfRange {
                        kind: "image stencil usage tag",
                        value: u64::from(tag),
                        limit: 1,
                    });
                }
            },
            external_handle_types: reader.u32()?,
            initial_layout: reader.u32()?,
            memory: MemoryBinding::decode(reader)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct BufferView {
    pub buffer: ObjectId,
    pub format: u32,
    pub offset: u64,
    pub size: u64,
}

impl BufferView {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.buffer.raw());
        writer.u32(self.format);
        writer.u64(self.offset);
        writer.u64(self.size);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            buffer: ObjectId::from_raw(reader.u32()?),
            format: reader.u32()?,
            offset: reader.u64()?,
            size: reader.u64()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ImageView {
    pub image: ObjectId,
    pub format: u32,
    pub view_type: u32,
    pub aspects: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
    pub components: [u32; 4],
    pub flags: u32,
    pub usage: Option<u32>,
    pub min_lod: Option<f32>,
    pub slice: Option<[u32; 2]>,
    pub ycbcr_conversion: Option<ObjectId>,
}

impl ImageView {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.image.raw());
        writer.u32(self.format);
        writer.u32(self.view_type);
        writer.u32(self.aspects);
        writer.u32(self.base_mip_level);
        writer.u32(self.level_count);
        writer.u32(self.base_array_layer);
        writer.u32(self.layer_count);
        for component in self.components {
            writer.u32(component);
        }
        writer.u32(self.flags);
        put_option_u32(writer, self.usage);
        match self.min_lod {
            Some(min_lod) => {
                writer.bool(true);
                writer.f32(min_lod);
            }
            None => writer.bool(false),
        }
        match self.slice {
            Some(slice) => {
                writer.bool(true);
                writer.u32(slice[0]);
                writer.u32(slice[1]);
            }
            None => writer.bool(false),
        }
        put_option_u32(writer, self.ycbcr_conversion.map(ObjectId::raw));
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            image: ObjectId::from_raw(reader.u32()?),
            format: reader.u32()?,
            view_type: reader.u32()?,
            aspects: reader.u32()?,
            base_mip_level: reader.u32()?,
            level_count: reader.u32()?,
            base_array_layer: reader.u32()?,
            layer_count: reader.u32()?,
            components: [reader.u32()?, reader.u32()?, reader.u32()?, reader.u32()?],
            flags: reader.u32()?,
            usage: get_option_u32(reader)?,
            min_lod: if reader.bool()? {
                Some(reader.f32()?)
            } else {
                None
            },
            slice: if reader.bool()? {
                Some([reader.u32()?, reader.u32()?])
            } else {
                None
            },
            ycbcr_conversion: get_option_u32(reader)?.map(ObjectId::from_raw),
        })
    }
}

#[derive(Clone, Debug)]
pub struct SamplerYcbcrConversion {
    pub format: u32,
    pub model: u32,
    pub range: u32,
    pub components: [u32; 4],
    pub x_chroma_offset: u32,
    pub y_chroma_offset: u32,
    pub chroma_filter: u32,
    pub force_explicit_reconstruction: bool,
    pub external_format: Option<u64>,
}

impl SamplerYcbcrConversion {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.format);
        writer.u32(self.model);
        writer.u32(self.range);
        for component in self.components {
            writer.u32(component);
        }
        writer.u32(self.x_chroma_offset);
        writer.u32(self.y_chroma_offset);
        writer.u32(self.chroma_filter);
        writer.bool(self.force_explicit_reconstruction);
        put_option_u64(writer, self.external_format);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            format: reader.u32()?,
            model: reader.u32()?,
            range: reader.u32()?,
            components: [reader.u32()?, reader.u32()?, reader.u32()?, reader.u32()?],
            x_chroma_offset: reader.u32()?,
            y_chroma_offset: reader.u32()?,
            chroma_filter: reader.u32()?,
            force_explicit_reconstruction: reader.bool()?,
            external_format: get_option_u64(reader)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SamplerCustomBorderColor {
    pub color: [u32; 4],
    pub format: u32,
}

#[derive(Clone, Debug)]
pub struct Sampler {
    pub mag_filter: u32,
    pub min_filter: u32,
    pub mipmap_mode: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub anisotropy_enable: bool,
    pub anisotropy: f32,
    pub compare_enable: bool,
    pub compare: u32,
    pub mip_lod_bias: f32,
    pub min_lod: f32,
    pub max_lod: f32,
    pub border_color: u32,
    pub unnormalized: bool,
    pub custom_border_color: Option<SamplerCustomBorderColor>,
    pub reduction_mode: Option<u32>,
    pub ycbcr_conversion: Option<ObjectId>,
}

impl Sampler {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.mag_filter);
        writer.u32(self.min_filter);
        writer.u32(self.mipmap_mode);
        writer.u32(self.address_u);
        writer.u32(self.address_v);
        writer.u32(self.address_w);
        writer.bool(self.anisotropy_enable);
        writer.f32(self.anisotropy);
        writer.bool(self.compare_enable);
        writer.u32(self.compare);
        writer.f32(self.mip_lod_bias);
        writer.f32(self.min_lod);
        writer.f32(self.max_lod);
        writer.u32(self.border_color);
        writer.bool(self.unnormalized);
        match &self.custom_border_color {
            Some(custom) => {
                writer.bool(true);
                for component in custom.color {
                    writer.u32(component);
                }
                writer.u32(custom.format);
            }
            None => writer.bool(false),
        }
        put_option_u32(writer, self.reduction_mode);
        put_option_u32(writer, self.ycbcr_conversion.map(ObjectId::raw));
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let mag_filter = reader.u32()?;
        let min_filter = reader.u32()?;
        let mipmap_mode = reader.u32()?;
        let address_u = reader.u32()?;
        let address_v = reader.u32()?;
        let address_w = reader.u32()?;
        let anisotropy_enable = reader.bool()?;
        let anisotropy = reader.f32()?;
        let compare_enable = reader.bool()?;
        let compare = reader.u32()?;
        let mip_lod_bias = reader.f32()?;
        let min_lod = reader.f32()?;
        let max_lod = reader.f32()?;
        let border_color = reader.u32()?;
        let unnormalized = reader.bool()?;
        let custom_border_color = if reader.bool()? {
            Some(SamplerCustomBorderColor {
                color: [reader.u32()?, reader.u32()?, reader.u32()?, reader.u32()?],
                format: reader.u32()?,
            })
        } else {
            None
        };
        Ok(Self {
            mag_filter,
            min_filter,
            mipmap_mode,
            address_u,
            address_v,
            address_w,
            anisotropy_enable,
            anisotropy,
            compare_enable,
            compare,
            mip_lod_bias,
            min_lod,
            max_lod,
            border_color,
            unnormalized,
            custom_border_color,
            reduction_mode: get_option_u32(reader)?,
            ycbcr_conversion: get_option_u32(reader)?.map(ObjectId::from_raw),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Shader {
    pub code: Vec<u32>,
}

impl Shader {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.count(self.code.len())?;
        for word in &self.code {
            writer.u32(*word);
        }
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let count = reader.count()?;
        let mut code = Vec::with_capacity(count.min(1 << 20));
        for _ in 0..count {
            code.push(reader.u32()?);
        }
        Ok(Self { code })
    }
}

#[derive(Clone, Debug)]
pub struct SpecializationConstant {
    pub id: u32,
    pub offset: u32,
    pub size: u32,
}

#[derive(Clone, Debug, Default)]
pub struct Specialization {
    pub constants: Vec<SpecializationConstant>,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct PipelineStage {
    pub stage: u32,
    pub module: ObjectId,
    pub entry_point: String,
    pub specialization: Specialization,
}

impl PipelineStage {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.stage);
        writer.u32(self.module.raw());
        writer.string(&self.entry_point)?;
        put_vec(
            writer,
            &self.specialization.constants,
            |writer, constant| {
                writer.u32(constant.id);
                writer.u32(constant.offset);
                writer.u32(constant.size);
                Ok(())
            },
        )?;
        put_bytes(writer, &self.specialization.data)
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            stage: reader.u32()?,
            module: ObjectId::from_raw(reader.u32()?),
            entry_point: reader.string()?,
            specialization: Specialization {
                constants: get_vec(reader, |reader| {
                    Ok(SpecializationConstant {
                        id: reader.u32()?,
                        offset: reader.u32()?,
                        size: reader.u32()?,
                    })
                })?,
                data: get_bytes(reader)?,
            },
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexBinding {
    pub binding: u32,
    pub stride: u32,
    pub input_rate: u32,
    pub divisor: u32,
}

impl VertexBinding {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.binding);
        writer.u32(self.stride);
        writer.u32(self.input_rate);
        writer.u32(self.divisor);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            binding: reader.u32()?,
            stride: reader.u32()?,
            input_rate: reader.u32()?,
            divisor: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: u32,
    pub offset: u32,
}

impl VertexAttribute {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.location);
        writer.u32(self.binding);
        writer.u32(self.format);
        writer.u32(self.offset);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            location: reader.u32()?,
            binding: reader.u32()?,
            format: reader.u32()?,
            offset: reader.u32()?,
        })
    }
}

pub const LIBRARY_FLAG: u32 = 0x0000_0800;

#[derive(Clone, Copy, Debug)]
pub struct ConservativeRasterization {
    pub mode: u32,
    pub overestimation: f32,
}

#[derive(Clone, Copy, Debug)]
pub struct FragmentShadingRate {
    pub extent: [u32; 2],
    pub combiner_ops: [u32; 2],
}

#[derive(Clone, Debug)]
pub struct PipelineSampleLocations {
    pub enable: bool,
    pub samples: u32,
    pub grid: [u32; 2],
    pub locations: Vec<crate::vulkan::state::SampleLocation>,
}

#[derive(Clone, Debug)]
pub struct PipelineDiscardRectangles {
    pub mode: u32,
    pub rectangles: Vec<Rect>,
}

#[derive(Clone, Debug)]
pub struct PipelineViewportWScaling {
    pub enable: bool,
    pub scalings: Vec<crate::vulkan::state::ViewportWScaling>,
}

#[derive(Clone, Debug)]
pub struct PipelineCoarseSampleOrder {
    pub order_type: u32,
    pub customs: Vec<crate::vulkan::state::CoarseSampleOrder>,
}

#[derive(Clone, Debug)]
pub struct PipelineCoverage {
    pub modulation_mode: u32,
    pub modulation_table_enable: bool,
    pub modulation_table: Vec<f32>,
    pub reduction_mode: u32,
}

fn put_rects(writer: &mut Writer, rectangles: &[Rect]) -> Result<()> {
    writer.count(rectangles.len())?;
    for rectangle in rectangles {
        writer.i32(rectangle.offset[0]);
        writer.i32(rectangle.offset[1]);
        writer.u32(rectangle.extent[0]);
        writer.u32(rectangle.extent[1]);
    }
    Ok(())
}

fn get_rects(reader: &mut Reader<'_>) -> Result<Vec<Rect>> {
    let count = reader.count()?;
    let mut rectangles = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        rectangles.push(Rect {
            offset: [reader.i32()?, reader.i32()?],
            extent: [reader.u32()?, reader.u32()?],
        });
    }
    Ok(rectangles)
}

#[derive(Clone, Debug)]
pub struct GraphicsPipeline {
    pub layout: ObjectId,
    pub stages: Vec<PipelineStage>,
    pub render_pass: Option<ObjectId>,
    pub subpass: u32,
    pub rendering_color_formats: Vec<u32>,
    pub rendering_depth_format: u32,
    pub rendering_stencil_format: u32,
    pub topology: u32,
    pub primitive_restart: bool,
    pub patch_control_points: u32,
    pub viewports: Vec<Viewport>,
    pub scissors: Vec<Rect>,
    pub polygon_mode: u32,
    pub cull_mode: u32,
    pub front_face: u32,
    pub line_width: f32,
    pub depth_bias: [f32; 3],
    pub depth_bias_enable: bool,
    pub rasterizer_discard: bool,
    pub depth_clamp: bool,
    pub samples: u32,
    pub sample_shading: bool,
    pub min_sample_shading: f32,
    pub sample_mask: [u32; 2],
    pub alpha_to_coverage: bool,
    pub alpha_to_one: bool,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: u32,
    pub depth_bounds_test: bool,
    pub depth_bounds: [f32; 2],
    pub stencil_test: bool,
    pub stencil_front: StencilOpState,
    pub stencil_back: StencilOpState,
    pub logic_op: u32,
    pub logic_op_enable: bool,
    pub blend_constants: [f32; 4],
    pub color_attachments: Vec<ColorBlendAttachment>,
    pub dynamic_states: Vec<u32>,
    pub vertex_bindings: Vec<VertexBinding>,
    pub vertex_attributes: Vec<VertexAttribute>,
    pub rendering_view_mask: u32,
    pub provoking_vertex_mode: u32,
    pub line_rasterization_mode: u32,
    pub line_stipple_enable: bool,
    pub line_stipple_factor: u32,
    pub line_stipple_pattern: u32,
    pub flags: u32,
    pub library_flags: u32,
    pub states: u32,
    pub libraries: Vec<ObjectId>,
    pub depth_clip_enable: Option<bool>,
    pub conservative: Option<ConservativeRasterization>,
    pub fragment_shading_rate: Option<FragmentShadingRate>,
    pub sample_locations: Option<PipelineSampleLocations>,
    pub discard_rectangles: Option<PipelineDiscardRectangles>,
    pub viewport_w_scaling: Option<PipelineViewportWScaling>,
    pub coarse_sample_order: Option<PipelineCoarseSampleOrder>,
    pub coverage: Option<PipelineCoverage>,
}

pub mod pipeline_state {
    pub const VERTEX_INPUT: u32 = 1 << 0;
    pub const INPUT_ASSEMBLY: u32 = 1 << 1;
    pub const TESSELLATION: u32 = 1 << 2;
    pub const VIEWPORT: u32 = 1 << 3;
    pub const RASTERIZATION: u32 = 1 << 4;
    pub const MULTISAMPLE: u32 = 1 << 5;
    pub const DEPTH_STENCIL: u32 = 1 << 6;
    pub const COLOR_BLEND: u32 = 1 << 7;
    pub const DYNAMIC: u32 = 1 << 8;
    pub const RENDERING: u32 = 1 << 9;
    pub const ALL: u32 = VERTEX_INPUT
        | INPUT_ASSEMBLY
        | TESSELLATION
        | VIEWPORT
        | RASTERIZATION
        | MULTISAMPLE
        | DEPTH_STENCIL
        | COLOR_BLEND
        | DYNAMIC
        | RENDERING;
}

impl GraphicsPipeline {
    pub fn has_state(&self, state: u32) -> bool {
        self.states & state != 0
    }

    pub fn links_libraries(&self) -> bool {
        !self.libraries.is_empty()
    }

    pub fn is_library(&self) -> bool {
        self.flags & LIBRARY_FLAG != 0
    }

    pub fn blend_attachment_mask(&self) -> u32 {
        let mut mask = 0u32;
        for (index, attachment) in self.color_attachments.iter().enumerate() {
            if attachment.blend_enable && index < 32 {
                mask |= 1 << index;
            }
        }
        mask
    }

    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.layout.raw());
        put_vec(writer, &self.stages, |writer, stage| stage.encode(writer))?;
        put_option_u32(writer, self.render_pass.map(|id| id.raw()));
        writer.u32(self.subpass);
        put_vec(writer, &self.rendering_color_formats, |writer, value| {
            writer.u32(*value);
            Ok(())
        })?;
        writer.u32(self.rendering_depth_format);
        writer.u32(self.rendering_stencil_format);
        writer.u32(self.topology);
        writer.bool(self.primitive_restart);
        writer.u32(self.patch_control_points);
        put_vec(writer, &self.viewports, |writer, viewport| {
            for value in [
                viewport.x,
                viewport.y,
                viewport.width,
                viewport.height,
                viewport.min_depth,
                viewport.max_depth,
            ] {
                writer.f32(value);
            }
            Ok(())
        })?;
        put_vec(writer, &self.scissors, |writer, rect| {
            writer.i32(rect.offset[0]);
            writer.i32(rect.offset[1]);
            writer.u32(rect.extent[0]);
            writer.u32(rect.extent[1]);
            Ok(())
        })?;
        writer.u32(self.polygon_mode);
        writer.u32(self.cull_mode);
        writer.u32(self.front_face);
        writer.f32(self.line_width);
        for value in self.depth_bias {
            writer.f32(value);
        }
        writer.bool(self.depth_bias_enable);
        writer.bool(self.rasterizer_discard);
        writer.bool(self.depth_clamp);
        writer.u32(self.samples);
        writer.bool(self.sample_shading);
        writer.f32(self.min_sample_shading);
        writer.u32(self.sample_mask[0]);
        writer.u32(self.sample_mask[1]);
        writer.bool(self.alpha_to_coverage);
        writer.bool(self.alpha_to_one);
        writer.bool(self.depth_test);
        writer.bool(self.depth_write);
        writer.u32(self.depth_compare);
        writer.bool(self.depth_bounds_test);
        writer.f32(self.depth_bounds[0]);
        writer.f32(self.depth_bounds[1]);
        writer.bool(self.stencil_test);
        self.stencil_front.encode(writer);
        self.stencil_back.encode(writer);
        writer.u32(self.logic_op);
        writer.bool(self.logic_op_enable);
        for value in self.blend_constants {
            writer.f32(value);
        }
        put_vec(writer, &self.color_attachments, |writer, attachment| {
            attachment.encode(writer);
            Ok(())
        })?;
        put_vec(writer, &self.dynamic_states, |writer, value| {
            writer.u32(*value);
            Ok(())
        })?;
        put_vec(writer, &self.vertex_bindings, |writer, binding| {
            binding.encode(writer);
            Ok(())
        })?;
        put_vec(writer, &self.vertex_attributes, |writer, attribute| {
            attribute.encode(writer);
            Ok(())
        })?;
        writer.u32(self.rendering_view_mask);
        writer.u32(self.provoking_vertex_mode);
        writer.u32(self.line_rasterization_mode);
        writer.bool(self.line_stipple_enable);
        writer.u32(self.line_stipple_factor);
        writer.u32(self.line_stipple_pattern);
        writer.u32(self.flags);
        writer.u32(self.library_flags);
        writer.u32(self.states);
        put_vec(writer, &self.libraries, |writer, library| {
            writer.u32(library.raw());
            Ok(())
        })?;
        match self.depth_clip_enable {
            Some(enabled) => {
                writer.bool(true);
                writer.bool(enabled);
            }
            None => writer.bool(false),
        }
        match self.conservative {
            Some(conservative) => {
                writer.bool(true);
                writer.u32(conservative.mode);
                writer.f32(conservative.overestimation);
            }
            None => writer.bool(false),
        }
        match self.fragment_shading_rate {
            Some(rate) => {
                writer.bool(true);
                writer.u32(rate.extent[0]);
                writer.u32(rate.extent[1]);
                writer.u32(rate.combiner_ops[0]);
                writer.u32(rate.combiner_ops[1]);
            }
            None => writer.bool(false),
        }
        match &self.sample_locations {
            Some(sample_locations) => {
                writer.bool(true);
                writer.bool(sample_locations.enable);
                writer.u32(sample_locations.samples);
                writer.u32(sample_locations.grid[0]);
                writer.u32(sample_locations.grid[1]);
                put_vec(writer, &sample_locations.locations, |writer, location| {
                    writer.f32(location.x);
                    writer.f32(location.y);
                    Ok(())
                })?;
            }
            None => writer.bool(false),
        }
        match &self.discard_rectangles {
            Some(discard) => {
                writer.bool(true);
                writer.u32(discard.mode);
                put_rects(writer, &discard.rectangles)?;
            }
            None => writer.bool(false),
        }
        match &self.viewport_w_scaling {
            Some(scaling) => {
                writer.bool(true);
                writer.bool(scaling.enable);
                put_vec(writer, &scaling.scalings, |writer, entry| {
                    writer.f32(entry.xcoeff);
                    writer.f32(entry.ycoeff);
                    Ok(())
                })?;
            }
            None => writer.bool(false),
        }
        match &self.coarse_sample_order {
            Some(order) => {
                writer.bool(true);
                writer.u32(order.order_type);
                writer.count(order.customs.len())?;
                for custom in &order.customs {
                    writer.u32(custom.shading_rate);
                    writer.u32(custom.sample_count);
                    writer.count(custom.locations.len())?;
                    for location in &custom.locations {
                        writer.u32(location.pixel_x);
                        writer.u32(location.pixel_y);
                        writer.u32(location.sample);
                    }
                }
            }
            None => writer.bool(false),
        }
        match &self.coverage {
            Some(coverage) => {
                writer.bool(true);
                writer.u32(coverage.modulation_mode);
                writer.bool(coverage.modulation_table_enable);
                writer.count(coverage.modulation_table.len())?;
                for value in &coverage.modulation_table {
                    writer.f32(*value);
                }
                writer.u32(coverage.reduction_mode);
            }
            None => writer.bool(false),
        }
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let layout = ObjectId::from_raw(reader.u32()?);
        let stages = get_vec(reader, PipelineStage::decode)?;
        let render_pass = get_option_u32(reader)?.map(ObjectId::from_raw);
        let subpass = reader.u32()?;
        let rendering_color_formats = get_vec(reader, |reader| Ok(reader.u32()?))?;
        let rendering_depth_format = reader.u32()?;
        let rendering_stencil_format = reader.u32()?;
        let topology = reader.u32()?;
        let primitive_restart = reader.bool()?;
        let patch_control_points = reader.u32()?;
        let viewports = get_vec(reader, |reader| {
            Ok(Viewport {
                x: reader.f32()?,
                y: reader.f32()?,
                width: reader.f32()?,
                height: reader.f32()?,
                min_depth: reader.f32()?,
                max_depth: reader.f32()?,
            })
        })?;
        let scissors = get_vec(reader, |reader| {
            Ok(Rect {
                offset: [reader.i32()?, reader.i32()?],
                extent: [reader.u32()?, reader.u32()?],
            })
        })?;
        let polygon_mode = reader.u32()?;
        let cull_mode = reader.u32()?;
        let front_face = reader.u32()?;
        let line_width = reader.f32()?;
        let depth_bias = [reader.f32()?, reader.f32()?, reader.f32()?];
        let depth_bias_enable = reader.bool()?;
        let rasterizer_discard = reader.bool()?;
        let depth_clamp = reader.bool()?;
        let samples = reader.u32()?;
        let sample_shading = reader.bool()?;
        let min_sample_shading = reader.f32()?;
        let sample_mask = [reader.u32()?, reader.u32()?];
        let alpha_to_coverage = reader.bool()?;
        let alpha_to_one = reader.bool()?;
        let depth_test = reader.bool()?;
        let depth_write = reader.bool()?;
        let depth_compare = reader.u32()?;
        let depth_bounds_test = reader.bool()?;
        let depth_bounds = [reader.f32()?, reader.f32()?];
        let stencil_test = reader.bool()?;
        let stencil_front = StencilOpState::decode(reader)?;
        let stencil_back = StencilOpState::decode(reader)?;
        let logic_op = reader.u32()?;
        let logic_op_enable = reader.bool()?;
        let blend_constants = [reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?];
        let color_attachments = get_vec(reader, |reader| {
            Ok(ColorBlendAttachment {
                blend_enable: reader.bool()?,
                source_color: reader.u32()?,
                destination_color: reader.u32()?,
                color_op: reader.u32()?,
                source_alpha: reader.u32()?,
                destination_alpha: reader.u32()?,
                alpha_op: reader.u32()?,
                write_mask: reader.u32()?,
            })
        })?;
        let dynamic_states = get_vec(reader, |reader| Ok(reader.u32()?))?;
        let vertex_bindings = get_vec(reader, VertexBinding::decode)?;
        let vertex_attributes = get_vec(reader, VertexAttribute::decode)?;
        let rendering_view_mask = reader.u32()?;
        let provoking_vertex_mode = reader.u32()?;
        let line_rasterization_mode = reader.u32()?;
        let line_stipple_enable = reader.bool()?;
        let line_stipple_factor = reader.u32()?;
        let line_stipple_pattern = reader.u32()?;
        let flags = reader.u32()?;
        let library_flags = reader.u32()?;
        let states = reader.u32()?;
        let libraries = get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?;
        let depth_clip_enable = if reader.bool()? {
            Some(reader.bool()?)
        } else {
            None
        };
        let conservative = if reader.bool()? {
            Some(ConservativeRasterization {
                mode: reader.u32()?,
                overestimation: reader.f32()?,
            })
        } else {
            None
        };
        let fragment_shading_rate = if reader.bool()? {
            Some(FragmentShadingRate {
                extent: [reader.u32()?, reader.u32()?],
                combiner_ops: [reader.u32()?, reader.u32()?],
            })
        } else {
            None
        };
        let sample_locations = if reader.bool()? {
            let enable = reader.bool()?;
            let samples = reader.u32()?;
            let grid = [reader.u32()?, reader.u32()?];
            let locations = get_vec(reader, |reader| {
                Ok(crate::vulkan::state::SampleLocation {
                    x: reader.f32()?,
                    y: reader.f32()?,
                })
            })?;
            Some(PipelineSampleLocations {
                enable,
                samples,
                grid,
                locations,
            })
        } else {
            None
        };
        let discard_rectangles = if reader.bool()? {
            Some(PipelineDiscardRectangles {
                mode: reader.u32()?,
                rectangles: get_rects(reader)?,
            })
        } else {
            None
        };
        let viewport_w_scaling = if reader.bool()? {
            Some(PipelineViewportWScaling {
                enable: reader.bool()?,
                scalings: get_vec(reader, |reader| {
                    Ok(crate::vulkan::state::ViewportWScaling {
                        xcoeff: reader.f32()?,
                        ycoeff: reader.f32()?,
                    })
                })?,
            })
        } else {
            None
        };
        let coarse_sample_order = if reader.bool()? {
            let order_type = reader.u32()?;
            let count = reader.count()?;
            let mut customs = Vec::with_capacity(count.min(64));
            for _ in 0..count {
                let shading_rate = reader.u32()?;
                let sample_count = reader.u32()?;
                let location_count = reader.count()?;
                let mut locations = Vec::with_capacity(location_count.min(64));
                for _ in 0..location_count {
                    locations.push(crate::vulkan::state::CoarseSampleLocation {
                        pixel_x: reader.u32()?,
                        pixel_y: reader.u32()?,
                        sample: reader.u32()?,
                    });
                }
                customs.push(crate::vulkan::state::CoarseSampleOrder {
                    shading_rate,
                    sample_count,
                    locations,
                });
            }
            Some(PipelineCoarseSampleOrder {
                order_type,
                customs,
            })
        } else {
            None
        };
        let coverage = if reader.bool()? {
            let modulation_mode = reader.u32()?;
            let modulation_table_enable = reader.bool()?;
            let count = reader.count()?;
            let mut modulation_table = Vec::with_capacity(count.min(256));
            for _ in 0..count {
                modulation_table.push(reader.f32()?);
            }
            Some(PipelineCoverage {
                modulation_mode,
                modulation_table_enable,
                modulation_table,
                reduction_mode: reader.u32()?,
            })
        } else {
            None
        };
        Ok(Self {
            layout,
            stages,
            render_pass,
            subpass,
            rendering_color_formats,
            rendering_depth_format,
            rendering_stencil_format,
            topology,
            primitive_restart,
            patch_control_points,
            viewports,
            scissors,
            polygon_mode,
            cull_mode,
            front_face,
            line_width,
            depth_bias,
            depth_bias_enable,
            rasterizer_discard,
            depth_clamp,
            samples,
            sample_shading,
            min_sample_shading,
            sample_mask,
            alpha_to_coverage,
            alpha_to_one,
            depth_test,
            depth_write,
            depth_compare,
            depth_bounds_test,
            depth_bounds,
            stencil_test,
            stencil_front,
            stencil_back,
            logic_op,
            logic_op_enable,
            blend_constants,
            color_attachments,
            dynamic_states,
            vertex_bindings,
            vertex_attributes,
            rendering_view_mask,
            provoking_vertex_mode,
            line_rasterization_mode,
            line_stipple_enable,
            line_stipple_factor,
            line_stipple_pattern,
            flags,
            library_flags,
            states,
            libraries,
            depth_clip_enable,
            conservative,
            fragment_shading_rate,
            sample_locations,
            discard_rectangles,
            viewport_w_scaling,
            coarse_sample_order,
            coverage,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ComputePipeline {
    pub layout: ObjectId,
    pub stage: PipelineStage,
    pub flags: u32,
}

impl ComputePipeline {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.layout.raw());
        self.stage.encode(writer)?;
        writer.u32(self.flags);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            layout: ObjectId::from_raw(reader.u32()?),
            stage: PipelineStage::decode(reader)?,
            flags: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AccelerationStructure {
    pub kind: u32,
    pub flags: u32,
    pub size: u64,
    pub device_address: u64,
    pub backing: Option<ObjectId>,
    pub backing_offset: u64,
}

impl AccelerationStructure {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.kind);
        writer.u32(self.flags);
        writer.u64(self.size);
        writer.u64(self.device_address);
        put_option_u32(writer, self.backing.map(|id| id.raw()));
        writer.u64(self.backing_offset);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            kind: reader.u32()?,
            flags: reader.u32()?,
            size: reader.u64()?,
            device_address: reader.u64()?,
            backing: get_option_u32(reader)?.map(ObjectId::from_raw),
            backing_offset: reader.u64()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ShaderGroup {
    pub kind: u32,
    pub general: u32,
    pub closest_hit: u32,
    pub any_hit: u32,
    pub intersection: u32,
}

impl ShaderGroup {
    fn encode(&self, writer: &mut Writer) {
        writer.u32(self.kind);
        writer.u32(self.general);
        writer.u32(self.closest_hit);
        writer.u32(self.any_hit);
        writer.u32(self.intersection);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            kind: reader.u32()?,
            general: reader.u32()?,
            closest_hit: reader.u32()?,
            any_hit: reader.u32()?,
            intersection: reader.u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct RayTracingPipeline {
    pub layout: ObjectId,
    pub stages: Vec<PipelineStage>,
    pub groups: Vec<ShaderGroup>,
    pub flags: u32,
    pub max_recursion_depth: u32,
    pub dynamic_states: Vec<u32>,
    pub libraries: Vec<ObjectId>,
}

impl RayTracingPipeline {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.layout.raw());
        put_vec(writer, &self.stages, |writer, stage| stage.encode(writer))?;
        put_vec(writer, &self.groups, |writer, group| {
            group.encode(writer);
            Ok(())
        })?;
        writer.u32(self.flags);
        writer.u32(self.max_recursion_depth);
        put_vec(writer, &self.dynamic_states, |writer, state| {
            writer.u32(*state);
            Ok(())
        })?;
        put_vec(writer, &self.libraries, |writer, library| {
            writer.u32(library.raw());
            Ok(())
        })?;
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            layout: ObjectId::from_raw(reader.u32()?),
            stages: get_vec(reader, PipelineStage::decode)?,
            groups: get_vec(reader, ShaderGroup::decode)?,
            flags: reader.u32()?,
            max_recursion_depth: reader.u32()?,
            dynamic_states: get_vec(reader, |reader| Ok(reader.u32()?))?,
            libraries: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct RenderPassAttachment {
    pub flags: u32,
    pub format: u32,
    pub samples: u32,
    pub load_op: u32,
    pub store_op: u32,
    pub stencil_load_op: u32,
    pub stencil_store_op: u32,
    pub initial_layout: u32,
    pub final_layout: u32,
    pub stencil_initial_layout: Option<u32>,
    pub stencil_final_layout: Option<u32>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct AttachmentReference {
    pub attachment: u32,
    pub layout: u32,
    pub aspect: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct DepthStencilResolve {
    pub reference: AttachmentReference,
    pub depth_mode: u32,
    pub stencil_mode: u32,
}

#[derive(Clone, Debug, Default)]
pub struct RenderPassSubpass {
    pub view_mask: u32,
    pub input: Vec<AttachmentReference>,
    pub colors: Vec<AttachmentReference>,
    pub depth_stencil: Option<AttachmentReference>,
    pub depth_stencil_resolve: Option<DepthStencilResolve>,
    pub resolves: Vec<AttachmentReference>,
    pub preserve: Vec<u32>,
    pub shading_rate: Option<ShadingRateReference>,
}

#[derive(Clone, Copy, Debug)]
pub struct ShadingRateReference {
    pub reference: AttachmentReference,
    pub texel_size: [u32; 2],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SubpassDependency {
    pub source_subpass: u32,
    pub destination_subpass: u32,
    pub source_stage: u64,
    pub destination_stage: u64,
    pub source_access: u64,
    pub destination_access: u64,
    pub dependency_flags: u32,
    pub view_offset: i32,
}

#[derive(Clone, Debug)]
pub struct RenderPass {
    pub flags: u32,
    pub attachments: Vec<RenderPassAttachment>,
    pub subpasses: Vec<RenderPassSubpass>,
    pub dependencies: Vec<SubpassDependency>,
    pub correlation_masks: Vec<u32>,
    pub density_map: Option<AttachmentReference>,
}

impl RenderPass {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.flags);
        put_vec(writer, &self.attachments, |writer, attachment| {
            writer.u32(attachment.flags);
            writer.u32(attachment.format);
            writer.u32(attachment.samples);
            writer.u32(attachment.load_op);
            writer.u32(attachment.store_op);
            writer.u32(attachment.stencil_load_op);
            writer.u32(attachment.stencil_store_op);
            writer.u32(attachment.initial_layout);
            writer.u32(attachment.final_layout);
            put_option_u32(writer, attachment.stencil_initial_layout);
            put_option_u32(writer, attachment.stencil_final_layout);
            Ok(())
        })?;
        put_vec(writer, &self.subpasses, |writer, subpass| {
            writer.u32(subpass.view_mask);
            put_references(writer, &subpass.input)?;
            put_references(writer, &subpass.colors)?;
            put_optional_reference(writer, subpass.depth_stencil);
            put_optional_resolve(writer, subpass.depth_stencil_resolve);
            put_references(writer, &subpass.resolves)?;
            put_vec(writer, &subpass.preserve, |writer, value| {
                writer.u32(*value);
                Ok(())
            })?;
            match subpass.shading_rate {
                Some(rate) => {
                    writer.bool(true);
                    put_reference(writer, &rate.reference);
                    writer.u32(rate.texel_size[0]);
                    writer.u32(rate.texel_size[1]);
                }
                None => writer.bool(false),
            }
            Ok(())
        })?;
        put_vec(writer, &self.dependencies, |writer, dependency| {
            writer.u32(dependency.source_subpass);
            writer.u32(dependency.destination_subpass);
            writer.u64(dependency.source_stage);
            writer.u64(dependency.destination_stage);
            writer.u64(dependency.source_access);
            writer.u64(dependency.destination_access);
            writer.u32(dependency.dependency_flags);
            writer.i32(dependency.view_offset);
            Ok(())
        })?;
        put_vec(writer, &self.correlation_masks, |writer, value| {
            writer.u32(*value);
            Ok(())
        })?;
        put_optional_reference(writer, self.density_map);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            flags: reader.u32()?,
            attachments: get_vec(reader, |reader| {
                Ok(RenderPassAttachment {
                    flags: reader.u32()?,
                    format: reader.u32()?,
                    samples: reader.u32()?,
                    load_op: reader.u32()?,
                    store_op: reader.u32()?,
                    stencil_load_op: reader.u32()?,
                    stencil_store_op: reader.u32()?,
                    initial_layout: reader.u32()?,
                    final_layout: reader.u32()?,
                    stencil_initial_layout: get_option_u32(reader)?,
                    stencil_final_layout: get_option_u32(reader)?,
                })
            })?,
            subpasses: get_vec(reader, |reader| {
                Ok(RenderPassSubpass {
                    view_mask: reader.u32()?,
                    input: get_references(reader)?,
                    colors: get_references(reader)?,
                    depth_stencil: get_optional_reference(reader)?,
                    depth_stencil_resolve: get_optional_resolve(reader)?,
                    resolves: get_references(reader)?,
                    preserve: get_vec(reader, |reader| Ok(reader.u32()?))?,
                    shading_rate: if reader.bool()? {
                        Some(ShadingRateReference {
                            reference: get_reference(reader)?,
                            texel_size: [reader.u32()?, reader.u32()?],
                        })
                    } else {
                        None
                    },
                })
            })?,
            dependencies: get_vec(reader, |reader| {
                Ok(SubpassDependency {
                    source_subpass: reader.u32()?,
                    destination_subpass: reader.u32()?,
                    source_stage: reader.u64()?,
                    destination_stage: reader.u64()?,
                    source_access: reader.u64()?,
                    destination_access: reader.u64()?,
                    dependency_flags: reader.u32()?,
                    view_offset: reader.i32()?,
                })
            })?,
            correlation_masks: get_vec(reader, |reader| Ok(reader.u32()?))?,
            density_map: get_optional_reference(reader)?,
        })
    }
}

fn put_reference(writer: &mut Writer, reference: &AttachmentReference) {
    writer.u32(reference.attachment);
    writer.u32(reference.layout);
    writer.u32(reference.aspect);
}

fn get_reference(reader: &mut Reader<'_>) -> Result<AttachmentReference> {
    Ok(AttachmentReference {
        attachment: reader.u32()?,
        layout: reader.u32()?,
        aspect: reader.u32()?,
    })
}

fn put_references(writer: &mut Writer, references: &[AttachmentReference]) -> Result<()> {
    put_vec(writer, references, |writer, reference| {
        put_reference(writer, reference);
        Ok(())
    })
}

fn get_references(reader: &mut Reader<'_>) -> Result<Vec<AttachmentReference>> {
    get_vec(reader, get_reference)
}

fn put_optional_reference(writer: &mut Writer, reference: Option<AttachmentReference>) {
    match reference {
        Some(reference) => {
            writer.bool(true);
            put_reference(writer, &reference);
        }
        None => writer.bool(false),
    }
}

fn get_optional_reference(reader: &mut Reader<'_>) -> Result<Option<AttachmentReference>> {
    if reader.bool()? {
        Ok(Some(get_reference(reader)?))
    } else {
        Ok(None)
    }
}

fn put_optional_resolve(writer: &mut Writer, resolve: Option<DepthStencilResolve>) {
    match resolve {
        Some(resolve) => {
            writer.bool(true);
            put_reference(writer, &resolve.reference);
            writer.u32(resolve.depth_mode);
            writer.u32(resolve.stencil_mode);
        }
        None => writer.bool(false),
    }
}

fn get_optional_resolve(reader: &mut Reader<'_>) -> Result<Option<DepthStencilResolve>> {
    if reader.bool()? {
        Ok(Some(DepthStencilResolve {
            reference: get_reference(reader)?,
            depth_mode: reader.u32()?,
            stencil_mode: reader.u32()?,
        }))
    } else {
        Ok(None)
    }
}

#[derive(Clone, Debug)]
pub struct FramebufferAttachmentImage {
    pub usage: u32,
    pub extent: [u32; 2],
    pub layers: u32,
    pub view_formats: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct Framebuffer {
    pub flags: u32,
    pub render_pass: ObjectId,
    pub attachments: Vec<ObjectId>,
    pub attachment_images: Vec<FramebufferAttachmentImage>,
    pub extent: [u32; 2],
    pub layers: u32,
}

impl Framebuffer {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.flags);
        writer.u32(self.render_pass.raw());
        put_vec(writer, &self.attachments, |writer, id| {
            writer.u32(id.raw());
            Ok(())
        })?;
        put_vec(writer, &self.attachment_images, |writer, image| {
            writer.u32(image.usage);
            writer.u32(image.extent[0]);
            writer.u32(image.extent[1]);
            writer.u32(image.layers);
            put_vec(writer, &image.view_formats, |writer, format| {
                writer.u32(*format);
                Ok(())
            })
        })?;
        writer.u32(self.extent[0]);
        writer.u32(self.extent[1]);
        writer.u32(self.layers);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            flags: reader.u32()?,
            render_pass: ObjectId::from_raw(reader.u32()?),
            attachments: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            attachment_images: get_vec(reader, |reader| {
                Ok(FramebufferAttachmentImage {
                    usage: reader.u32()?,
                    extent: [reader.u32()?, reader.u32()?],
                    layers: reader.u32()?,
                    view_formats: get_vec(reader, |reader| Ok(reader.u32()?))?,
                })
            })?,
            extent: [reader.u32()?, reader.u32()?],
            layers: reader.u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct DescriptorBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub count: u32,
    pub stages: u32,
    pub flags: u32,
    pub immutable_samplers: Vec<ObjectId>,
    pub mutable_types: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct DescriptorSetLayout {
    pub flags: u32,
    pub bindings: Vec<DescriptorBinding>,
    pub descriptor_buffer: Option<DescriptorBufferLayout>,
}

#[derive(Clone, Debug)]
pub struct DescriptorBufferLayout {
    pub size: u64,
    pub binding_offsets: Vec<u64>,
}

impl DescriptorSetLayout {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.flags);
        put_vec(writer, &self.bindings, |writer, binding| {
            writer.u32(binding.binding);
            writer.u32(binding.descriptor_type);
            writer.u32(binding.count);
            writer.u32(binding.stages);
            writer.u32(binding.flags);
            put_vec(writer, &binding.immutable_samplers, |writer, sampler| {
                writer.u32(sampler.raw());
                Ok(())
            })?;
            put_vec(writer, &binding.mutable_types, |writer, value| {
                writer.u32(*value);
                Ok(())
            })
        })?;
        match &self.descriptor_buffer {
            Some(layout) => {
                writer.bool(true);
                writer.u64(layout.size);
                put_vec(writer, &layout.binding_offsets, |writer, offset| {
                    writer.u64(*offset);
                    Ok(())
                })
            }
            None => {
                writer.bool(false);
                Ok(())
            }
        }
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            flags: reader.u32()?,
            bindings: get_vec(reader, |reader| {
                Ok(DescriptorBinding {
                    binding: reader.u32()?,
                    descriptor_type: reader.u32()?,
                    count: reader.u32()?,
                    stages: reader.u32()?,
                    flags: reader.u32()?,
                    immutable_samplers: get_vec(reader, |reader| {
                        Ok(ObjectId::from_raw(reader.u32()?))
                    })?,
                    mutable_types: get_vec(reader, |reader| Ok(reader.u32()?))?,
                })
            })?,
            descriptor_buffer: if reader.bool()? {
                Some(DescriptorBufferLayout {
                    size: reader.u64()?,
                    binding_offsets: get_vec(reader, |reader| Ok(reader.u64()?))?,
                })
            } else {
                None
            },
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PushConstantRange {
    pub stages: u32,
    pub offset: u32,
    pub size: u32,
}

impl PushConstantRange {
    fn encode(&self, writer: &mut Writer) {
        writer.u32(self.stages);
        writer.u32(self.offset);
        writer.u32(self.size);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            stages: reader.u32()?,
            offset: reader.u32()?,
            size: reader.u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct PipelineLayout {
    pub set_layouts: Vec<ObjectId>,
    pub push_constants: Vec<PushConstantRange>,
}

#[derive(Clone, Debug)]
pub struct ShaderObject {
    pub flags: u32,
    pub stage: u32,
    pub next_stage: u32,
    pub code_type: u32,
    pub code: Vec<u8>,
    pub entry_point: String,
    pub set_layouts: Vec<ObjectId>,
    pub push_constants: Vec<PushConstantRange>,
    pub specialization: Specialization,
    pub required_subgroup_size: Option<u32>,
}

pub const SHADER_LINK_STAGE_FLAG: u32 = 0x0000_0001;
pub const SHADER_DESCRIPTOR_HEAP_FLAG: u32 = 0x0000_0400;

impl ShaderObject {
    pub fn linked(&self) -> bool {
        self.flags & SHADER_LINK_STAGE_FLAG != 0
    }

    pub fn descriptor_heap(&self) -> bool {
        self.flags & SHADER_DESCRIPTOR_HEAP_FLAG != 0
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.flags);
        writer.u32(self.stage);
        writer.u32(self.next_stage);
        writer.u32(self.code_type);
        put_bytes(writer, &self.code)?;
        writer.string(&self.entry_point)?;
        put_vec(writer, &self.set_layouts, |writer, id| {
            writer.u32(id.raw());
            Ok(())
        })?;
        put_vec(writer, &self.push_constants, |writer, range| {
            range.encode(writer);
            Ok(())
        })?;
        put_vec(
            writer,
            &self.specialization.constants,
            |writer, constant| {
                writer.u32(constant.id);
                writer.u32(constant.offset);
                writer.u32(constant.size);
                Ok(())
            },
        )?;
        put_bytes(writer, &self.specialization.data)?;
        put_option_u32(writer, self.required_subgroup_size);
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            flags: reader.u32()?,
            stage: reader.u32()?,
            next_stage: reader.u32()?,
            code_type: reader.u32()?,
            code: get_bytes(reader)?,
            entry_point: reader.string()?,
            set_layouts: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            push_constants: get_vec(reader, PushConstantRange::decode)?,
            specialization: Specialization {
                constants: get_vec(reader, |reader| {
                    Ok(SpecializationConstant {
                        id: reader.u32()?,
                        offset: reader.u32()?,
                        size: reader.u32()?,
                    })
                })?,
                data: get_bytes(reader)?,
            },
            required_subgroup_size: get_option_u32(reader)?,
        })
    }
}

impl PipelineLayout {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        put_vec(writer, &self.set_layouts, |writer, id| {
            writer.u32(id.raw());
            Ok(())
        })?;
        put_vec(writer, &self.push_constants, |writer, range| {
            range.encode(writer);
            Ok(())
        })
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            set_layouts: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            push_constants: get_vec(reader, PushConstantRange::decode)?,
        })
    }
}

#[derive(Clone, Debug)]
pub enum DescriptorContent {
    Unused,
    Buffer {
        buffer: ObjectId,
        offset: u64,
        size: u64,
    },
    Image {
        view: ObjectId,
        sampler: Option<ObjectId>,
        layout: u32,
    },
    TexelBuffer {
        view: ObjectId,
    },
    TexelBufferRange {
        buffer: ObjectId,
        offset: u64,
        size: u64,
        format: u32,
    },
    AccelerationStructure {
        acceleration_structure: ObjectId,
    },
    InlineUniform {
        bytes: Vec<u8>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DescriptorKind {
    Sampler,
    CombinedImageSampler,
    SampledImage,
    StorageImage,
    UniformTexelBuffer,
    StorageTexelBuffer,
    UniformBuffer,
    StorageBuffer,
    UniformBufferDynamic,
    StorageBufferDynamic,
    InputAttachment,
    InlineUniformBlock,
    AccelerationStructure,
    Mutable,
}

impl DescriptorKind {
    pub const fn code(self) -> u8 {
        match self {
            Self::Sampler => 0,
            Self::CombinedImageSampler => 1,
            Self::SampledImage => 2,
            Self::StorageImage => 3,
            Self::UniformTexelBuffer => 4,
            Self::StorageTexelBuffer => 5,
            Self::UniformBuffer => 6,
            Self::StorageBuffer => 7,
            Self::UniformBufferDynamic => 8,
            Self::StorageBufferDynamic => 9,
            Self::InputAttachment => 10,
            Self::InlineUniformBlock => 11,
            Self::AccelerationStructure => 12,
            Self::Mutable => 13,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Sampler),
            1 => Some(Self::CombinedImageSampler),
            2 => Some(Self::SampledImage),
            3 => Some(Self::StorageImage),
            4 => Some(Self::UniformTexelBuffer),
            5 => Some(Self::StorageTexelBuffer),
            6 => Some(Self::UniformBuffer),
            7 => Some(Self::StorageBuffer),
            8 => Some(Self::UniformBufferDynamic),
            9 => Some(Self::StorageBufferDynamic),
            10 => Some(Self::InputAttachment),
            11 => Some(Self::InlineUniformBlock),
            12 => Some(Self::AccelerationStructure),
            13 => Some(Self::Mutable),
            _ => None,
        }
    }

    pub const fn from_vulkan(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Sampler),
            1 => Some(Self::CombinedImageSampler),
            2 => Some(Self::SampledImage),
            3 => Some(Self::StorageImage),
            4 => Some(Self::UniformTexelBuffer),
            5 => Some(Self::StorageTexelBuffer),
            6 => Some(Self::UniformBuffer),
            7 => Some(Self::StorageBuffer),
            8 => Some(Self::UniformBufferDynamic),
            9 => Some(Self::StorageBufferDynamic),
            10 => Some(Self::InputAttachment),
            1_000_138_000 => Some(Self::InlineUniformBlock),
            1_000_150_000 => Some(Self::AccelerationStructure),
            1_000_351_000 => Some(Self::Mutable),
            _ => None,
        }
    }

    pub const fn from_raw(raw: u32) -> Option<Self> {
        if raw > u8::MAX as u32 {
            return None;
        }
        Self::from_code(raw as u8)
    }

    pub const fn writable(self) -> bool {
        matches!(
            self,
            Self::StorageImage
                | Self::StorageTexelBuffer
                | Self::StorageBuffer
                | Self::StorageBufferDynamic
        )
    }
}

#[derive(Clone, Debug)]
pub struct DescriptorBindingContent {
    pub binding: u32,
    pub array_index: u32,
    pub descriptor_type: DescriptorKind,
    pub content: DescriptorContent,
}

impl DescriptorBindingContent {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.binding);
        writer.u32(self.array_index);
        writer.u8(self.descriptor_type.code());
        match &self.content {
            DescriptorContent::Unused => writer.u8(0),
            DescriptorContent::Buffer {
                buffer,
                offset,
                size,
            } => {
                writer.u8(1);
                writer.u32(buffer.raw());
                writer.u64(*offset);
                writer.u64(*size);
            }
            DescriptorContent::Image {
                view,
                sampler,
                layout,
            } => {
                writer.u8(2);
                writer.u32(view.raw());
                put_option_u32(writer, sampler.map(|id| id.raw()));
                writer.u32(*layout);
            }
            DescriptorContent::TexelBuffer { view } => {
                writer.u8(3);
                writer.u32(view.raw());
            }
            DescriptorContent::TexelBufferRange {
                buffer,
                offset,
                size,
                format,
            } => {
                writer.u8(6);
                writer.u32(buffer.raw());
                writer.u64(*offset);
                writer.u64(*size);
                writer.u32(*format);
            }
            DescriptorContent::AccelerationStructure {
                acceleration_structure,
            } => {
                writer.u8(4);
                writer.u32(acceleration_structure.raw());
            }
            DescriptorContent::InlineUniform { bytes } => {
                writer.u8(5);
                crate::codec::put_bytes(writer, bytes)?;
            }
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let binding = reader.u32()?;
        let array_index = reader.u32()?;
        let type_code = reader.u8()?;
        let descriptor_type = DescriptorKind::from_code(type_code).ok_or(Error::UnknownTag {
            kind: "descriptor type",
            value: u32::from(type_code),
        })?;
        let content = match reader.u8()? {
            0 => DescriptorContent::Unused,
            1 => DescriptorContent::Buffer {
                buffer: ObjectId::from_raw(reader.u32()?),
                offset: reader.u64()?,
                size: reader.u64()?,
            },
            2 => DescriptorContent::Image {
                view: ObjectId::from_raw(reader.u32()?),
                sampler: get_option_u32(reader)?.map(ObjectId::from_raw),
                layout: reader.u32()?,
            },
            3 => DescriptorContent::TexelBuffer {
                view: ObjectId::from_raw(reader.u32()?),
            },
            6 => DescriptorContent::TexelBufferRange {
                buffer: ObjectId::from_raw(reader.u32()?),
                offset: reader.u64()?,
                size: reader.u64()?,
                format: reader.u32()?,
            },
            4 => DescriptorContent::AccelerationStructure {
                acceleration_structure: ObjectId::from_raw(reader.u32()?),
            },
            5 => DescriptorContent::InlineUniform {
                bytes: get_bytes(reader)?,
            },
            value => {
                return Err(Error::UnknownTag {
                    kind: "descriptor content",
                    value: u32::from(value),
                });
            }
        };
        Ok(Self {
            binding,
            array_index,
            descriptor_type,
            content,
        })
    }
}

#[derive(Clone, Debug)]
pub struct DescriptorSet {
    pub layout: ObjectId,
    pub counts: DescriptorCounts,
}

#[derive(Clone, Debug, Default)]
pub struct DescriptorCounts {
    entries: Vec<DescriptorCount>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DescriptorCount {
    pub binding: u32,
    pub count: u32,
}

impl DescriptorCounts {
    pub fn new(mut entries: Vec<DescriptorCount>) -> Self {
        entries.sort_by_key(|entry| entry.binding);
        Self { entries }
    }

    pub fn of(counts: &[(u32, u32)]) -> Self {
        Self::new(
            counts
                .iter()
                .map(|(binding, count)| DescriptorCount {
                    binding: *binding,
                    count: *count,
                })
                .collect(),
        )
    }

    pub fn get(&self, binding: u32) -> Option<u32> {
        self.entries
            .iter()
            .find(|entry| entry.binding == binding)
            .map(|entry| entry.count)
    }

    pub fn entries(&self) -> &[DescriptorCount] {
        &self.entries
    }

    pub fn total(&self) -> u64 {
        self.entries
            .iter()
            .map(|entry| u64::from(entry.count))
            .sum()
    }
}

#[derive(Clone, Debug, Default)]
pub struct DescriptorSetContent {
    pub counts: DescriptorCounts,
    pub bindings: Vec<DescriptorBindingContent>,
}

impl DescriptorSetContent {
    pub fn new(counts: DescriptorCounts, bindings: Vec<DescriptorBindingContent>) -> Self {
        Self { counts, bindings }
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        self.counts.encode(writer)?;
        put_vec(writer, &self.bindings, |writer, binding| {
            binding.encode(writer)
        })
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            counts: DescriptorCounts::decode(reader)?,
            bindings: get_vec(reader, DescriptorBindingContent::decode)?,
        })
    }
}

impl DescriptorCounts {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.count(self.entries.len())?;
        for entry in &self.entries {
            writer.u32(entry.binding);
            writer.u32(entry.count);
        }
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let count = reader.count()?;
        let mut entries = Vec::with_capacity(count.min(1 << 10));
        for _ in 0..count {
            entries.push(DescriptorCount {
                binding: reader.u32()?,
                count: reader.u32()?,
            });
        }
        Ok(Self::new(entries))
    }
}

impl DescriptorSet {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.layout.raw());
        self.counts.encode(writer)
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            layout: ObjectId::from_raw(reader.u32()?),
            counts: DescriptorCounts::decode(reader)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DedicatedMemory {
    Buffer(ObjectId),
    Image(ObjectId),
}

impl DedicatedMemory {
    pub const fn resource(self) -> ObjectId {
        match self {
            Self::Buffer(id) | Self::Image(id) => id,
        }
    }

    fn encode(self, writer: &mut Writer) {
        match self {
            Self::Buffer(id) => {
                writer.u8(1);
                writer.u32(id.raw());
            }
            Self::Image(id) => {
                writer.u8(2);
                writer.u32(id.raw());
            }
        }
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Option<Self>> {
        Ok(match reader.u8()? {
            0 => None,
            tag @ (1 | 2) => {
                let id = ObjectId::from_raw(reader.u32()?);
                Some(if tag == 1 {
                    Self::Buffer(id)
                } else {
                    Self::Image(id)
                })
            }
            value => {
                return Err(Error::UnknownTag {
                    kind: "dedicated memory resource",
                    value: u32::from(value),
                });
            }
        })
    }
}

#[derive(Clone, Debug)]
pub struct Memory {
    pub allocation_size: u64,
    pub memory_type_index: u32,
    pub dedicated: Option<DedicatedMemory>,
}

impl Memory {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.allocation_size);
        writer.u32(self.memory_type_index);
        match self.dedicated {
            Some(dedicated) => dedicated.encode(writer),
            None => writer.u8(0),
        }
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            allocation_size: reader.u64()?,
            memory_type_index: reader.u32()?,
            dedicated: DedicatedMemory::decode(reader)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Semaphore {
    pub timeline: bool,
    pub initial_value: u64,
}

impl Semaphore {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.bool(self.timeline);
        writer.u64(self.initial_value);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            timeline: reader.bool()?,
            initial_value: reader.u64()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Swapchain {
    pub format: u32,
    pub extent: [u32; 2],
    pub image_count: u32,
    pub present_mode: u32,
}

impl Swapchain {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.format);
        writer.u32(self.extent[0]);
        writer.u32(self.extent[1]);
        writer.u32(self.image_count);
        writer.u32(self.present_mode);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            format: reader.u32()?,
            extent: [reader.u32()?, reader.u32()?],
            image_count: reader.u32()?,
            present_mode: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CommandBuffer {
    pub level: u32,
}

impl CommandBuffer {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.level);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            level: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CommandPool {
    pub flags: u32,
    pub queue_family: u32,
}

impl CommandPool {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.flags);
        writer.u32(self.queue_family);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            flags: reader.u32()?,
            queue_family: reader.u32()?,
        })
    }
}
