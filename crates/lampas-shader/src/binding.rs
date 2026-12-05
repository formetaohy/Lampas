#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BindingKind {
    UniformBuffer,
    StorageBuffer {
        read_only: bool,
    },
    SampledImage {
        depth: bool,
        arrayed: bool,
        multisampled: bool,
    },
    StorageImage,
    Sampler {
        comparison: bool,
    },
}

impl BindingKind {
    pub fn name(self) -> &'static str {
        match self {
            BindingKind::UniformBuffer => "uniform buffer",
            BindingKind::StorageBuffer { read_only: true } => "readonly storage buffer",
            BindingKind::StorageBuffer { read_only: false } => "storage buffer",
            BindingKind::SampledImage { depth: true, .. } => "depth image",
            BindingKind::SampledImage { depth: false, .. } => "sampled image",
            BindingKind::StorageImage => "storage image",
            BindingKind::Sampler { comparison: true } => "comparison sampler",
            BindingKind::Sampler { comparison: false } => "sampler",
        }
    }

    pub fn buffered(self) -> bool {
        matches!(
            self,
            BindingKind::UniformBuffer | BindingKind::StorageBuffer { .. }
        )
    }
}

pub type BufferSize = u32;

#[derive(Clone, Debug)]
pub struct Binding {
    pub group: u32,
    pub binding: u32,
    pub variable: u32,
    pub kind: BindingKind,
    pub name: String,
    pub buffer_size: Option<BufferSize>,
}
