use std::fmt;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct ObjectId(u32);

impl ObjectId {
    pub const NONE: Self = Self(0);

    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }

    pub const fn is_none(self) -> bool {
        self.0 == 0
    }
}

impl fmt::Display for ObjectId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct EventId(u32);

impl EventId {
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn index(self) -> usize {
        self.0 as usize
    }
}

impl fmt::Display for EventId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.0)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ObjectKind {
    Buffer,
    BufferView,
    Image,
    ImageView,
    Sampler,
    Shader,
    GraphicsPipeline,
    ComputePipeline,
    RenderPass,
    Framebuffer,
    DescriptorSetLayout,
    PipelineLayout,
    DescriptorSet,
    Memory,
    Semaphore,
    Fence,
    Event,
    CommandPool,
    CommandBuffer,
    Swapchain,
    QueryPool,
    SamplerYcbcrConversion,
    AccelerationStructure,
    RayTracingPipeline,
    ShaderObject,
}

impl ObjectKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Buffer => "buffer",
            Self::BufferView => "buffer view",
            Self::Image => "image",
            Self::ImageView => "image view",
            Self::Sampler => "sampler",
            Self::Shader => "shader",
            Self::GraphicsPipeline => "graphics pipeline",
            Self::ComputePipeline => "compute pipeline",
            Self::RenderPass => "render pass",
            Self::Framebuffer => "framebuffer",
            Self::DescriptorSetLayout => "descriptor set layout",
            Self::PipelineLayout => "pipeline layout",
            Self::DescriptorSet => "descriptor set",
            Self::Memory => "memory",
            Self::Semaphore => "semaphore",
            Self::Fence => "fence",
            Self::Event => "event",
            Self::CommandPool => "command pool",
            Self::CommandBuffer => "command buffer",
            Self::Swapchain => "swapchain",
            Self::QueryPool => "query pool",
            Self::SamplerYcbcrConversion => "sampler ycbcr conversion",
            Self::AccelerationStructure => "acceleration structure",
            Self::RayTracingPipeline => "ray tracing pipeline",
            Self::ShaderObject => "shader object",
        }
    }
}

pub struct ObjectAllocator {
    next: u32,
}

impl Default for ObjectAllocator {
    fn default() -> Self {
        Self { next: 1 }
    }
}

impl ObjectAllocator {
    pub fn allocate(&mut self) -> ObjectId {
        let id = ObjectId::from_raw(self.next);
        self.next = self
            .next
            .checked_add(1)
            .filter(|next| *next != 0)
            .expect("lampas object ids exhausted");
        id
    }
}
