use lampas_core::ObjectId;
use lampas_core::ObjectKind;
use lampas_core::binary::{Reader, Writer};

use crate::codec::{get_option_u32, get_vec, put_option_u32, put_vec};
use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryBinding {
    pub memory: Option<ObjectId>,
    pub offset: u64,
}

impl MemoryBinding {
    fn encode(&self, writer: &mut Writer) {
        put_option_u32(writer, self.memory.map(|id| id.raw()));
        writer.u64(self.offset);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            memory: get_option_u32(reader)?.map(ObjectId::from_raw),
            offset: reader.u64()?,
        })
    }
}

#[derive(Clone, Debug)]
pub enum Object {
    Buffer(Buffer),
    Image(Image),
    ImageView(ImageView),
    Sampler(Sampler),
    Shader(Shader),
    GraphicsPipeline(GraphicsPipeline),
    ComputePipeline(ComputePipeline),
    RenderPass(RenderPass),
    Framebuffer(Framebuffer),
    DescriptorSetLayout(DescriptorSetLayout),
    PipelineLayout(PipelineLayout),
    DescriptorSet(DescriptorSet),
    Memory(Memory),
    Semaphore(Semaphore),
    Swapchain(Swapchain),
}

impl Object {
    pub fn kind(&self) -> ObjectKind {
        match self {
            Self::Buffer(_) => ObjectKind::Buffer,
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
        }
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(match reader.u8()? {
            0 => Self::Buffer(Buffer::decode(reader)?),
            1 => Self::Image(Image::decode(reader)?),
            2 => Self::ImageView(ImageView::decode(reader)?),
            3 => Self::Sampler(Sampler::decode(reader)?),
            4 => Self::Shader(Shader::decode(reader)?),
            5 => Self::GraphicsPipeline(GraphicsPipeline::decode(reader)?),
            6 => Self::ComputePipeline(ComputePipeline::decode(reader)?),
            7 => Self::RenderPass(RenderPass::decode(reader)?),
            8 => Self::Framebuffer(Framebuffer::decode(reader)?),
            9 => Self::DescriptorSetLayout(DescriptorSetLayout::decode(reader)?),
            10 => Self::PipelineLayout(PipelineLayout::decode(reader)?),
            11 => Self::DescriptorSet(DescriptorSet::decode(reader)?),
            12 => Self::Swapchain(Swapchain::decode(reader)?),
            13 => Self::Memory(Memory::decode(reader)?),
            14 => Self::Semaphore(Semaphore::decode(reader)?),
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
    pub memory: MemoryBinding,
}

impl Buffer {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.size);
        writer.u32(self.usage);
        self.memory.encode(writer);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            size: reader.u64()?,
            usage: reader.u32()?,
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
    pub tiling: u32,
    pub image_type: u32,
    pub memory: MemoryBinding,
}

impl Image {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        for value in self.extent {
            writer.u32(value);
        }
        writer.u32(self.format);
        writer.u32(self.mip_levels);
        writer.u32(self.array_layers);
        writer.u32(self.samples);
        writer.u32(self.usage);
        writer.u32(self.tiling);
        writer.u32(self.image_type);
        self.memory.encode(writer);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            extent: [reader.u32()?, reader.u32()?, reader.u32()?],
            format: reader.u32()?,
            mip_levels: reader.u32()?,
            array_layers: reader.u32()?,
            samples: reader.u32()?,
            usage: reader.u32()?,
            tiling: reader.u32()?,
            image_type: reader.u32()?,
            memory: MemoryBinding::decode(reader)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ImageView {
    pub image: ObjectId,
    pub format: u32,
    pub view_type: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

impl ImageView {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.image.raw());
        writer.u32(self.format);
        writer.u32(self.view_type);
        writer.u32(self.base_mip_level);
        writer.u32(self.level_count);
        writer.u32(self.base_array_layer);
        writer.u32(self.layer_count);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            image: ObjectId::from_raw(reader.u32()?),
            format: reader.u32()?,
            view_type: reader.u32()?,
            base_mip_level: reader.u32()?,
            level_count: reader.u32()?,
            base_array_layer: reader.u32()?,
            layer_count: reader.u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Sampler {
    pub mag_filter: u32,
    pub min_filter: u32,
    pub mipmap_mode: u32,
    pub address_u: u32,
    pub address_v: u32,
    pub address_w: u32,
    pub anisotropy: f32,
    pub compare: u32,
}

impl Sampler {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.mag_filter);
        writer.u32(self.min_filter);
        writer.u32(self.mipmap_mode);
        writer.u32(self.address_u);
        writer.u32(self.address_v);
        writer.u32(self.address_w);
        writer.f32(self.anisotropy);
        writer.u32(self.compare);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            mag_filter: reader.u32()?,
            min_filter: reader.u32()?,
            mipmap_mode: reader.u32()?,
            address_u: reader.u32()?,
            address_v: reader.u32()?,
            address_w: reader.u32()?,
            anisotropy: reader.f32()?,
            compare: reader.u32()?,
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
pub struct PipelineStage {
    pub stage: u32,
    pub module: ObjectId,
    pub entry_point: String,
}

#[derive(Clone, Debug)]
pub struct VertexBinding {
    pub binding: u32,
    pub stride: u32,
    pub input_rate: u32,
}

#[derive(Clone, Debug)]
pub struct VertexAttribute {
    pub location: u32,
    pub binding: u32,
    pub format: u32,
    pub offset: u32,
}

#[derive(Clone, Debug)]
pub struct GraphicsPipeline {
    pub layout: ObjectId,
    pub stages: Vec<PipelineStage>,
    pub render_pass: Option<ObjectId>,
    pub subpass: u32,
    pub topology: u32,
    pub polygon_mode: u32,
    pub cull_mode: u32,
    pub front_face: u32,
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: u32,
    pub samples: u32,
    pub dynamic_states: Vec<u32>,
    pub vertex_bindings: Vec<VertexBinding>,
    pub vertex_attributes: Vec<VertexAttribute>,
    pub color_attachment_count: u32,
    pub blend_enabled: u32,
}

impl GraphicsPipeline {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.layout.raw());
        put_vec(writer, &self.stages, |writer, stage| {
            writer.u32(stage.stage);
            writer.u32(stage.module.raw());
            writer.string(&stage.entry_point)?;
            Ok(())
        })?;
        put_option_u32(writer, self.render_pass.map(|id| id.raw()));
        writer.u32(self.subpass);
        writer.u32(self.topology);
        writer.u32(self.polygon_mode);
        writer.u32(self.cull_mode);
        writer.u32(self.front_face);
        writer.bool(self.depth_test);
        writer.bool(self.depth_write);
        writer.u32(self.depth_compare);
        writer.u32(self.samples);
        put_vec(writer, &self.dynamic_states, |writer, value| {
            writer.u32(*value);
            Ok(())
        })?;
        put_vec(writer, &self.vertex_bindings, |writer, binding| {
            writer.u32(binding.binding);
            writer.u32(binding.stride);
            writer.u32(binding.input_rate);
            Ok(())
        })?;
        put_vec(writer, &self.vertex_attributes, |writer, attribute| {
            writer.u32(attribute.location);
            writer.u32(attribute.binding);
            writer.u32(attribute.format);
            writer.u32(attribute.offset);
            Ok(())
        })?;
        writer.u32(self.color_attachment_count);
        writer.u32(self.blend_enabled);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            layout: ObjectId::from_raw(reader.u32()?),
            stages: get_vec(reader, |reader| {
                Ok(PipelineStage {
                    stage: reader.u32()?,
                    module: ObjectId::from_raw(reader.u32()?),
                    entry_point: reader.string()?,
                })
            })?,
            render_pass: get_option_u32(reader)?.map(ObjectId::from_raw),
            subpass: reader.u32()?,
            topology: reader.u32()?,
            polygon_mode: reader.u32()?,
            cull_mode: reader.u32()?,
            front_face: reader.u32()?,
            depth_test: reader.bool()?,
            depth_write: reader.bool()?,
            depth_compare: reader.u32()?,
            samples: reader.u32()?,
            dynamic_states: get_vec(reader, |reader| Ok(reader.u32()?))?,
            vertex_bindings: get_vec(reader, |reader| {
                Ok(VertexBinding {
                    binding: reader.u32()?,
                    stride: reader.u32()?,
                    input_rate: reader.u32()?,
                })
            })?,
            vertex_attributes: get_vec(reader, |reader| {
                Ok(VertexAttribute {
                    location: reader.u32()?,
                    binding: reader.u32()?,
                    format: reader.u32()?,
                    offset: reader.u32()?,
                })
            })?,
            color_attachment_count: reader.u32()?,
            blend_enabled: reader.u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ComputePipeline {
    pub layout: ObjectId,
    pub stage: PipelineStage,
}

impl ComputePipeline {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.layout.raw());
        writer.u32(self.stage.stage);
        writer.u32(self.stage.module.raw());
        writer.string(&self.stage.entry_point)?;
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            layout: ObjectId::from_raw(reader.u32()?),
            stage: PipelineStage {
                stage: reader.u32()?,
                module: ObjectId::from_raw(reader.u32()?),
                entry_point: reader.string()?,
            },
        })
    }
}

#[derive(Clone, Debug)]
pub struct RenderPassAttachment {
    pub format: u32,
    pub samples: u32,
    pub load_op: u32,
    pub store_op: u32,
    pub initial_layout: u32,
    pub final_layout: u32,
}

#[derive(Clone, Debug)]
pub struct RenderPass {
    pub attachments: Vec<RenderPassAttachment>,
    pub subpass_count: u32,
}

impl RenderPass {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        put_vec(writer, &self.attachments, |writer, attachment| {
            writer.u32(attachment.format);
            writer.u32(attachment.samples);
            writer.u32(attachment.load_op);
            writer.u32(attachment.store_op);
            writer.u32(attachment.initial_layout);
            writer.u32(attachment.final_layout);
            Ok(())
        })?;
        writer.u32(self.subpass_count);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            attachments: get_vec(reader, |reader| {
                Ok(RenderPassAttachment {
                    format: reader.u32()?,
                    samples: reader.u32()?,
                    load_op: reader.u32()?,
                    store_op: reader.u32()?,
                    initial_layout: reader.u32()?,
                    final_layout: reader.u32()?,
                })
            })?,
            subpass_count: reader.u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct Framebuffer {
    pub render_pass: ObjectId,
    pub attachments: Vec<ObjectId>,
    pub extent: [u32; 2],
}

impl Framebuffer {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.render_pass.raw());
        put_vec(writer, &self.attachments, |writer, id| {
            writer.u32(id.raw());
            Ok(())
        })?;
        writer.u32(self.extent[0]);
        writer.u32(self.extent[1]);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            render_pass: ObjectId::from_raw(reader.u32()?),
            attachments: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            extent: [reader.u32()?, reader.u32()?],
        })
    }
}

#[derive(Clone, Debug)]
pub struct DescriptorBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub count: u32,
    pub stages: u32,
}

#[derive(Clone, Debug)]
pub struct DescriptorSetLayout {
    pub bindings: Vec<DescriptorBinding>,
}

impl DescriptorSetLayout {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        put_vec(writer, &self.bindings, |writer, binding| {
            writer.u32(binding.binding);
            writer.u32(binding.descriptor_type);
            writer.u32(binding.count);
            writer.u32(binding.stages);
            Ok(())
        })
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            bindings: get_vec(reader, |reader| {
                Ok(DescriptorBinding {
                    binding: reader.u32()?,
                    descriptor_type: reader.u32()?,
                    count: reader.u32()?,
                    stages: reader.u32()?,
                })
            })?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct PipelineLayout {
    pub set_layouts: Vec<ObjectId>,
    pub push_constant_size: u32,
}

impl PipelineLayout {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        put_vec(writer, &self.set_layouts, |writer, id| {
            writer.u32(id.raw());
            Ok(())
        })?;
        writer.u32(self.push_constant_size);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            set_layouts: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            push_constant_size: reader.u32()?,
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
}

#[derive(Clone, Debug)]
pub struct DescriptorBindingContent {
    pub binding: u32,
    pub array_index: u32,
    pub content: DescriptorContent,
}

impl DescriptorBindingContent {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.binding);
        writer.u32(self.array_index);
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
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let binding = reader.u32()?;
        let array_index = reader.u32()?;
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
            content,
        })
    }
}

#[derive(Clone, Debug)]
pub struct DescriptorSet {
    pub layout: ObjectId,
}

impl DescriptorSet {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.layout.raw());
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            layout: ObjectId::from_raw(reader.u32()?),
        })
    }
}

#[derive(Clone, Debug)]
pub struct Memory {
    pub allocation_size: u64,
    pub memory_type_index: u32,
}

impl Memory {
    fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u64(self.allocation_size);
        writer.u32(self.memory_type_index);
        Ok(())
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            allocation_size: reader.u64()?,
            memory_type_index: reader.u32()?,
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
