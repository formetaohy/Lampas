use lampas_image::{ImageAspect, NumericKind, PixelFormat};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SamplePacking {
    Color { texel_bytes: u32 },
    Depth16,
    Depth24,
    Depth32Float,
    Stencil8,
}

impl SamplePacking {
    pub fn of(format: PixelFormat, aspect: ImageAspect) -> Option<Self> {
        if format.is_compressed() || format.is_multiplanar() {
            return None;
        }
        match aspect {
            ImageAspect::Color => Some(Self::Color {
                texel_bytes: format.aspect_bytes(ImageAspect::Color)?,
            }),
            ImageAspect::Depth => {
                let channel = *format.aspect_channels(ImageAspect::Depth)?.first()?;
                match (channel.kind, channel.bits) {
                    (NumericKind::Unorm, 16) => Some(Self::Depth16),
                    (NumericKind::Unorm, 24) => Some(Self::Depth24),
                    (NumericKind::Float, 32) => Some(Self::Depth32Float),
                    _ => None,
                }
            }
            ImageAspect::Stencil => {
                format.aspect_bytes(ImageAspect::Stencil)?;
                Some(Self::Stencil8)
            }
            ImageAspect::Plane0 | ImageAspect::Plane1 | ImageAspect::Plane2 => None,
        }
    }

    pub const fn texel_bytes(self) -> u32 {
        match self {
            Self::Color { texel_bytes } => texel_bytes,
            Self::Depth16 => 2,
            Self::Depth24 => 4,
            Self::Depth32Float => 4,
            Self::Stencil8 => 1,
        }
    }

    pub const fn texels_per_invocation(self) -> u32 {
        match self {
            Self::Color { texel_bytes } => {
                if texel_bytes >= 4 {
                    1
                } else {
                    4 / texel_bytes
                }
            }
            Self::Depth16 => 2,
            Self::Depth24 | Self::Depth32Float => 1,
            Self::Stencil8 => 4,
        }
    }

    pub fn plane_bytes(self, width: u32, height: u32) -> u64 {
        u64::from(width)
            .saturating_mul(u64::from(height))
            .saturating_mul(u64::from(self.texel_bytes()))
    }

    pub fn invocations(self, width: u32, height: u32) -> u32 {
        let texels = width as u64 * u64::from(height);
        texels.div_ceil(u64::from(self.texels_per_invocation())) as u32
    }

    pub fn padded_plane_bytes(self, width: u32, height: u32) -> u64 {
        let bytes = self.plane_bytes(width, height);
        bytes.div_ceil(4) * 4
    }
}

pub const fn color_view_format(texel_bytes: u32) -> Option<u32> {
    match texel_bytes {
        1 => Some(ash::vk::Format::R8_UINT.as_raw() as u32),
        2 => Some(ash::vk::Format::R16_UINT.as_raw() as u32),
        4 => Some(ash::vk::Format::R32_UINT.as_raw() as u32),
        8 => Some(ash::vk::Format::R32G32_UINT.as_raw() as u32),
        16 => Some(ash::vk::Format::R32G32B32A32_UINT.as_raw() as u32),
        _ => None,
    }
}

pub fn sample_view_format(format: PixelFormat, aspect: ImageAspect, native: u32) -> Option<u32> {
    match SamplePacking::of(format, aspect)? {
        SamplePacking::Color { texel_bytes } => color_view_format(texel_bytes),
        _ => Some(native),
    }
}

pub const DEPTH_KIND16: u32 = 0;
pub const DEPTH_KIND24: u32 = 1;
pub const DEPTH_KIND32F: u32 = 2;
pub const NO_STENCIL_BIT: u32 = u32::MAX;

pub fn depth_kind(packing: SamplePacking) -> u32 {
    match packing {
        SamplePacking::Depth16 => DEPTH_KIND16,
        SamplePacking::Depth24 => DEPTH_KIND24,
        SamplePacking::Depth32Float => DEPTH_KIND32F,
        SamplePacking::Stencil8 => unreachable!("lampas stencil packing has no depth shader kind"),
        SamplePacking::Color { .. } => {
            unreachable!("lampas color packing has no depth shader kind")
        }
    }
}

pub const WORKGROUP_SIZE: u32 = 256;

pub fn dispatch_groups(invocations: u32) -> u32 {
    invocations.div_ceil(WORKGROUP_SIZE).max(1)
}
