use crate::block::{self, BlockCodec};
use crate::error::{Error, Result};

type Sampler<T> = fn(&[u8]) -> [T; 4];

macro_rules! pixel_formats {
    ($($vulkan:literal => $variant:ident),+ $(,)?) => {
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        pub enum PixelFormat {
            $($variant),+
        }

        impl PixelFormat {
            pub const ALL: &'static [PixelFormat] = &[$(PixelFormat::$variant),+];

            pub const fn vulkan_code(self) -> u32 {
                match self {
                    $(PixelFormat::$variant => $vulkan),+
                }
            }

            pub const fn from_vulkan_code(code: u32) -> Option<Self> {
                match code {
                    $($vulkan => Some(PixelFormat::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

pixel_formats! {
    9 => R8Unorm,
    10 => R8Snorm,
    13 => R8Uint,
    14 => R8Sint,
    16 => Rg8Unorm,
    17 => Rg8Snorm,
    20 => Rg8Uint,
    21 => Rg8Sint,
    37 => Rgba8Unorm,
    38 => Rgba8Snorm,
    41 => Rgba8Uint,
    42 => Rgba8Sint,
    43 => Rgba8Srgb,
    44 => Bgra8Unorm,
    50 => Bgra8Srgb,
    70 => R16Unorm,
    76 => R16Float,
    74 => R16Uint,
    77 => Rg16Unorm,
    83 => Rg16Float,
    91 => Rgba16Unorm,
    97 => Rgba16Float,
    95 => Rgba16Uint,
    98 => R32Uint,
    99 => R32Sint,
    100 => R32Float,
    103 => Rg32Float,
    109 => Rgba32Float,
    107 => Rgba32Uint,
    64 => Rgb10a2Unorm,
    122 => R11g11b10Float,
    124 => Depth16Unorm,
    126 => Depth32Float,
    129 => Depth24UnormStencil8,
    130 => Depth32FloatStencil8,
    131 => Bc1RgbUnorm,
    132 => Bc1RgbSrgb,
    133 => Bc1RgbaUnorm,
    134 => Bc1RgbaSrgb,
    135 => Bc2Unorm,
    136 => Bc2Srgb,
    137 => Bc3RgbaUnorm,
    138 => Bc3RgbaSrgb,
    139 => Bc4Unorm,
    140 => Bc4Snorm,
    141 => Bc5Unorm,
    142 => Bc5Snorm,
    143 => Bc6hUfloat,
    144 => Bc6hSfloat,
    145 => Bc7RgbaUnorm,
    146 => Bc7RgbaSrgb,
    125 => X8D24UnormPack32,
    128 => Depth16UnormStencil8,
    127 => S8Uint,
    1000156002 => G8B8R8Plane3_420,
    1000156003 => G8B8R8Plane2_420,
    1000156004 => G8B8R8Plane3_422,
    1000156005 => G8B8R8Plane2_422,
    1000156006 => G8B8R8Plane3_444,
    1000156012 => G10X6B10X6R10X6Plane3_420,
    1000156013 => G10X6B10X6R10X6Plane2_420,
    1000156014 => G10X6B10X6R10X6Plane3_422,
    1000156015 => G10X6B10X6R10X6Plane2_422,
    1000156016 => G10X6B10X6R10X6Plane3_444,
    1000156022 => G12X4B12X4R12X4Plane3_420,
    1000156023 => G12X4B12X4R12X4Plane2_420,
    1000156024 => G12X4B12X4R12X4Plane3_422,
    1000156025 => G12X4B12X4R12X4Plane2_422,
    1000156026 => G12X4B12X4R12X4Plane3_444,
    1000156029 => G16B16R16Plane3_420,
    1000156030 => G16B16R16Plane2_420,
    1000156031 => G16B16R16Plane3_422,
    1000156032 => G16B16R16Plane2_422,
    1000156033 => G16B16R16Plane3_444,
    1000330000 => G8B8R8Plane2_444,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ImageAspect {
    Color,
    Depth,
    Stencil,
    Plane0,
    Plane1,
    Plane2,
}

impl ImageAspect {
    pub const ALL: [ImageAspect; 6] = [
        Self::Color,
        Self::Depth,
        Self::Stencil,
        Self::Plane0,
        Self::Plane1,
        Self::Plane2,
    ];

    pub const fn code(self) -> u8 {
        match self {
            Self::Color => 0,
            Self::Depth => 1,
            Self::Stencil => 2,
            Self::Plane0 => 3,
            Self::Plane1 => 4,
            Self::Plane2 => 5,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Color),
            1 => Some(Self::Depth),
            2 => Some(Self::Stencil),
            3 => Some(Self::Plane0),
            4 => Some(Self::Plane1),
            5 => Some(Self::Plane2),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Color => "color",
            Self::Depth => "depth",
            Self::Stencil => "stencil",
            Self::Plane0 => "plane 0",
            Self::Plane1 => "plane 1",
            Self::Plane2 => "plane 2",
        }
    }

    pub const fn plane(self) -> Option<u32> {
        match self {
            Self::Plane0 => Some(0),
            Self::Plane1 => Some(1),
            Self::Plane2 => Some(2),
            Self::Color | Self::Depth | Self::Stencil => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct BlockSize {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
    pub bytes: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct PlaneLayout {
    pub element_bytes: u32,
    pub channel_bytes: u32,
    pub channels: u32,
    pub subsample_width: u32,
    pub subsample_height: u32,
    pub channel_bits: u32,
    pub channel_shift: u32,
}

impl PlaneLayout {
    pub fn extent(self, extent: [u32; 3]) -> [u32; 3] {
        [
            extent[0].div_ceil(self.subsample_width).max(1),
            extent[1].div_ceil(self.subsample_height).max(1),
            extent[2],
        ]
    }

    pub fn row_pitch(self, width: u32) -> u32 {
        width
            .div_ceil(self.subsample_width)
            .max(1)
            .saturating_mul(self.element_bytes)
    }

    pub fn size_of_extent(self, extent: [u32; 3], mip_levels: u32, array_layers: u32) -> u64 {
        let extent = self.extent(extent);
        let mut level_bytes: u64 = 0;
        for mip in 0..mip_levels {
            let width = mip_dimension(extent[0], mip);
            let height = mip_dimension(extent[1], mip);
            let depth = mip_dimension(extent[2], mip);
            level_bytes = level_bytes.saturating_add(
                width
                    .saturating_mul(height)
                    .saturating_mul(depth)
                    .saturating_mul(u64::from(self.element_bytes)),
            );
        }
        level_bytes.saturating_mul(u64::from(array_layers))
    }

    pub fn channel(self, bytes: &[u8], offset: usize) -> f32 {
        let limit = offset.saturating_add(self.channel_bytes as usize);
        if limit > bytes.len() {
            return 0.0;
        }
        let raw = if self.channel_bytes >= 2 {
            u16::from_le_bytes([bytes[offset], bytes[offset + 1]])
        } else {
            u16::from(bytes[offset])
        };
        let shift = self.channel_shift;
        let mask = (1u32 << self.channel_bits) - 1;
        let value = (u32::from(raw) >> shift) & mask;
        value as f32 / mask as f32
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AspectLayout {
    pub subsample_width: u32,
    pub subsample_height: u32,
    pub element_bytes: u32,
    pub element_depth: u32,
    pub plane: Option<PlaneLayout>,
}

impl AspectLayout {
    pub fn of(format: PixelFormat, aspect: ImageAspect) -> Option<Self> {
        if let Some(plane) = format.plane_layout(aspect) {
            return Some(Self {
                subsample_width: plane.subsample_width,
                subsample_height: plane.subsample_height,
                element_bytes: plane.element_bytes,
                element_depth: 1,
                plane: Some(plane),
            });
        }
        let bytes = format.aspect_bytes(aspect)?;
        let block = format.block();
        let compressed = aspect == ImageAspect::Color && format.is_compressed();
        Some(Self {
            subsample_width: if compressed { block.width } else { 1 },
            subsample_height: if compressed { block.height } else { 1 },
            element_bytes: bytes,
            element_depth: block.depth,
            plane: None,
        })
    }

    pub fn extent(self, extent: [u32; 3]) -> [u32; 3] {
        [
            extent[0].div_ceil(self.subsample_width.max(1)).max(1),
            extent[1].div_ceil(self.subsample_height.max(1)).max(1),
            extent[2].div_ceil(self.element_depth.max(1)).max(1),
        ]
    }

    pub fn row_pitch(self, width: u32) -> u32 {
        width
            .div_ceil(self.subsample_width.max(1))
            .max(1)
            .saturating_mul(self.element_bytes)
    }

    pub fn rows(self, height: u32) -> u32 {
        height.div_ceil(self.subsample_height.max(1)).max(1)
    }

    pub fn size_of_extent(self, extent: [u32; 3], mip_levels: u32, array_layers: u32) -> u64 {
        let extent = self.extent(extent);
        let mut level_bytes: u64 = 0;
        for mip in 0..mip_levels {
            let width = mip_dimension(extent[0], mip);
            let height = mip_dimension(extent[1], mip);
            let depth = mip_dimension(extent[2], mip);
            level_bytes = level_bytes.saturating_add(
                width
                    .saturating_mul(height)
                    .saturating_mul(depth)
                    .saturating_mul(u64::from(self.element_bytes)),
            );
        }
        level_bytes.saturating_mul(u64::from(array_layers))
    }

    pub fn plane(self) -> Option<PlaneLayout> {
        self.plane
    }
}

impl BlockSize {
    const fn new(width: u32, height: u32, bytes: u32) -> Self {
        Self {
            width,
            height,
            depth: 1,
            bytes,
        }
    }
}

impl PixelFormat {
    pub fn from_vulkan_raw(format: u32) -> Option<Self> {
        Self::from_vulkan_code(format)
    }

    pub const fn as_vulkan_format(self) -> u32 {
        self.vulkan_code()
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::R8Unorm => "VK_FORMAT_R8_UNORM",
            Self::R8Snorm => "VK_FORMAT_R8_SNORM",
            Self::R8Uint => "VK_FORMAT_R8_UINT",
            Self::R8Sint => "VK_FORMAT_R8_SINT",
            Self::Rg8Unorm => "VK_FORMAT_R8G8_UNORM",
            Self::Rg8Snorm => "VK_FORMAT_R8G8_SNORM",
            Self::Rg8Uint => "VK_FORMAT_R8G8_UINT",
            Self::Rg8Sint => "VK_FORMAT_R8G8_SINT",
            Self::Rgba8Unorm => "VK_FORMAT_R8G8B8A8_UNORM",
            Self::Rgba8Snorm => "VK_FORMAT_R8G8B8A8_SNORM",
            Self::Rgba8Uint => "VK_FORMAT_R8G8B8A8_UINT",
            Self::Rgba8Sint => "VK_FORMAT_R8G8B8A8_SINT",
            Self::Rgba8Srgb => "VK_FORMAT_R8G8B8A8_SRGB",
            Self::Bgra8Unorm => "VK_FORMAT_B8G8R8A8_UNORM",
            Self::Bgra8Srgb => "VK_FORMAT_B8G8R8A8_SRGB",
            Self::R16Unorm => "VK_FORMAT_R16_UNORM",
            Self::R16Float => "VK_FORMAT_R16_SFLOAT",
            Self::R16Uint => "VK_FORMAT_R16_UINT",
            Self::Rg16Unorm => "VK_FORMAT_R16G16_UNORM",
            Self::Rg16Float => "VK_FORMAT_R16G16_SFLOAT",
            Self::Rgba16Unorm => "VK_FORMAT_R16G16B16A16_UNORM",
            Self::Rgba16Float => "VK_FORMAT_R16G16B16A16_SFLOAT",
            Self::Rgba16Uint => "VK_FORMAT_R16G16B16A16_UINT",
            Self::R32Uint => "VK_FORMAT_R32_UINT",
            Self::R32Sint => "VK_FORMAT_R32_SINT",
            Self::R32Float => "VK_FORMAT_R32_SFLOAT",
            Self::Rg32Float => "VK_FORMAT_R32G32_SFLOAT",
            Self::Rgba32Float => "VK_FORMAT_R32G32B32A32_SFLOAT",
            Self::Rgba32Uint => "VK_FORMAT_R32G32B32A32_UINT",
            Self::Rgb10a2Unorm => "VK_FORMAT_A2B10G10R10_UNORM_PACK32",
            Self::R11g11b10Float => "VK_FORMAT_B10G11R11_UFLOAT_PACK32",
            Self::Depth16Unorm => "VK_FORMAT_D16_UNORM",
            Self::Depth32Float => "VK_FORMAT_D32_SFLOAT",
            Self::Depth24UnormStencil8 => "VK_FORMAT_D24_UNORM_S8_UINT",
            Self::Depth32FloatStencil8 => "VK_FORMAT_D32_SFLOAT_S8_UINT",
            Self::Bc1RgbUnorm => "VK_FORMAT_BC1_RGB_UNORM_BLOCK",
            Self::Bc1RgbSrgb => "VK_FORMAT_BC1_RGB_SRGB_BLOCK",
            Self::Bc1RgbaUnorm => "VK_FORMAT_BC1_RGBA_UNORM_BLOCK",
            Self::Bc1RgbaSrgb => "VK_FORMAT_BC1_RGBA_SRGB_BLOCK",
            Self::Bc2Unorm => "VK_FORMAT_BC2_UNORM_BLOCK",
            Self::Bc2Srgb => "VK_FORMAT_BC2_SRGB_BLOCK",
            Self::Bc3RgbaUnorm => "VK_FORMAT_BC3_UNORM_BLOCK",
            Self::Bc3RgbaSrgb => "VK_FORMAT_BC3_SRGB_BLOCK",
            Self::Bc4Unorm => "VK_FORMAT_BC4_UNORM_BLOCK",
            Self::Bc4Snorm => "VK_FORMAT_BC4_SNORM_BLOCK",
            Self::Bc5Unorm => "VK_FORMAT_BC5_UNORM_BLOCK",
            Self::Bc5Snorm => "VK_FORMAT_BC5_SNORM_BLOCK",
            Self::Bc6hUfloat => "VK_FORMAT_BC6H_UFLOAT_BLOCK",
            Self::Bc6hSfloat => "VK_FORMAT_BC6H_SFLOAT_BLOCK",
            Self::Bc7RgbaUnorm => "VK_FORMAT_BC7_UNORM_BLOCK",
            Self::Bc7RgbaSrgb => "VK_FORMAT_BC7_SRGB_BLOCK",
            Self::X8D24UnormPack32 => "VK_FORMAT_X8_D24_UNORM_PACK32",
            Self::Depth16UnormStencil8 => "VK_FORMAT_D16_UNORM_S8_UINT",
            Self::S8Uint => "VK_FORMAT_S8_UINT",
            Self::G8B8R8Plane3_420 => "VK_FORMAT_G8_B8_R8_3PLANE_420_UNORM",
            Self::G8B8R8Plane2_420 => "VK_FORMAT_G8_B8R8_2PLANE_420_UNORM",
            Self::G8B8R8Plane3_422 => "VK_FORMAT_G8_B8_R8_3PLANE_422_UNORM",
            Self::G8B8R8Plane2_422 => "VK_FORMAT_G8_B8R8_2PLANE_422_UNORM",
            Self::G8B8R8Plane3_444 => "VK_FORMAT_G8_B8_R8_3PLANE_444_UNORM",
            Self::G8B8R8Plane2_444 => "VK_FORMAT_G8_B8R8_2PLANE_444_UNORM",
            Self::G10X6B10X6R10X6Plane3_420 => {
                "VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16"
            }
            Self::G10X6B10X6R10X6Plane2_420 => {
                "VK_FORMAT_G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16"
            }
            Self::G10X6B10X6R10X6Plane3_422 => {
                "VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16"
            }
            Self::G10X6B10X6R10X6Plane2_422 => {
                "VK_FORMAT_G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16"
            }
            Self::G10X6B10X6R10X6Plane3_444 => {
                "VK_FORMAT_G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16"
            }
            Self::G12X4B12X4R12X4Plane3_420 => {
                "VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16"
            }
            Self::G12X4B12X4R12X4Plane2_420 => {
                "VK_FORMAT_G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16"
            }
            Self::G12X4B12X4R12X4Plane3_422 => {
                "VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16"
            }
            Self::G12X4B12X4R12X4Plane2_422 => {
                "VK_FORMAT_G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16"
            }
            Self::G12X4B12X4R12X4Plane3_444 => {
                "VK_FORMAT_G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16"
            }
            Self::G16B16R16Plane3_420 => "VK_FORMAT_G16_B16_R16_3PLANE_420_UNORM",
            Self::G16B16R16Plane2_420 => "VK_FORMAT_G16_B16R16_2PLANE_420_UNORM",
            Self::G16B16R16Plane3_422 => "VK_FORMAT_G16_B16_R16_3PLANE_422_UNORM",
            Self::G16B16R16Plane2_422 => "VK_FORMAT_G16_B16R16_2PLANE_422_UNORM",
            Self::G16B16R16Plane3_444 => "VK_FORMAT_G16_B16_R16_3PLANE_444_UNORM",
        }
    }

    pub fn block(self) -> BlockSize {
        match self {
            Self::R8Unorm | Self::R8Snorm | Self::R8Uint | Self::R8Sint | Self::S8Uint => {
                BlockSize::new(1, 1, 1)
            }
            Self::Rg8Unorm
            | Self::Rg8Snorm
            | Self::Rg8Uint
            | Self::Rg8Sint
            | Self::R16Unorm
            | Self::R16Float
            | Self::R16Uint
            | Self::Depth16Unorm
            | Self::Depth16UnormStencil8 => BlockSize::new(1, 1, 2),
            Self::Rgba8Unorm
            | Self::Rgba8Snorm
            | Self::Rgba8Uint
            | Self::Rgba8Sint
            | Self::Rgba8Srgb
            | Self::Bgra8Unorm
            | Self::Bgra8Srgb
            | Self::Rg16Unorm
            | Self::Rg16Float
            | Self::R32Uint
            | Self::R32Sint
            | Self::R32Float
            | Self::Rgb10a2Unorm
            | Self::R11g11b10Float
            | Self::Depth32Float
            | Self::Depth24UnormStencil8
            | Self::X8D24UnormPack32 => BlockSize::new(1, 1, 4),
            Self::Rgba16Unorm
            | Self::Rgba16Float
            | Self::Rgba16Uint
            | Self::Rg32Float
            | Self::Depth32FloatStencil8 => BlockSize::new(1, 1, 8),
            Self::Rgba32Float | Self::Rgba32Uint => BlockSize::new(1, 1, 16),
            Self::Bc1RgbUnorm | Self::Bc1RgbSrgb | Self::Bc1RgbaUnorm | Self::Bc1RgbaSrgb => {
                BlockSize::new(4, 4, 8)
            }
            Self::Bc4Unorm | Self::Bc4Snorm => BlockSize::new(4, 4, 8),
            Self::Bc2Unorm
            | Self::Bc2Srgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaSrgb
            | Self::Bc5Unorm
            | Self::Bc5Snorm
            | Self::Bc6hUfloat
            | Self::Bc6hSfloat
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaSrgb => BlockSize::new(4, 4, 16),
            Self::G8B8R8Plane3_420
            | Self::G8B8R8Plane2_420
            | Self::G8B8R8Plane3_422
            | Self::G8B8R8Plane2_422
            | Self::G8B8R8Plane3_444
            | Self::G8B8R8Plane2_444 => BlockSize::new(1, 1, 1),
            Self::G10X6B10X6R10X6Plane3_420
            | Self::G10X6B10X6R10X6Plane2_420
            | Self::G10X6B10X6R10X6Plane3_422
            | Self::G10X6B10X6R10X6Plane2_422
            | Self::G10X6B10X6R10X6Plane3_444
            | Self::G12X4B12X4R12X4Plane3_420
            | Self::G12X4B12X4R12X4Plane2_420
            | Self::G12X4B12X4R12X4Plane3_422
            | Self::G12X4B12X4R12X4Plane2_422
            | Self::G12X4B12X4R12X4Plane3_444
            | Self::G16B16R16Plane3_420
            | Self::G16B16R16Plane2_420
            | Self::G16B16R16Plane3_422
            | Self::G16B16R16Plane2_422
            | Self::G16B16R16Plane3_444 => BlockSize::new(1, 1, 2),
        }
    }

    pub fn is_multiplanar(self) -> bool {
        self.plane_count().is_some()
    }

    pub fn plane_count(self) -> Option<u32> {
        match self {
            Self::G8B8R8Plane3_420
            | Self::G8B8R8Plane3_422
            | Self::G8B8R8Plane3_444
            | Self::G10X6B10X6R10X6Plane3_420
            | Self::G10X6B10X6R10X6Plane3_422
            | Self::G10X6B10X6R10X6Plane3_444
            | Self::G12X4B12X4R12X4Plane3_420
            | Self::G12X4B12X4R12X4Plane3_422
            | Self::G12X4B12X4R12X4Plane3_444
            | Self::G16B16R16Plane3_420
            | Self::G16B16R16Plane3_422
            | Self::G16B16R16Plane3_444 => Some(3),
            Self::G8B8R8Plane2_420
            | Self::G8B8R8Plane2_422
            | Self::G8B8R8Plane2_444
            | Self::G10X6B10X6R10X6Plane2_420
            | Self::G10X6B10X6R10X6Plane2_422
            | Self::G12X4B12X4R12X4Plane2_420
            | Self::G12X4B12X4R12X4Plane2_422
            | Self::G16B16R16Plane2_420
            | Self::G16B16R16Plane2_422 => Some(2),
            _ => None,
        }
    }

    fn subsampling(self) -> (u32, u32) {
        match self {
            Self::G8B8R8Plane3_420
            | Self::G8B8R8Plane2_420
            | Self::G10X6B10X6R10X6Plane3_420
            | Self::G10X6B10X6R10X6Plane2_420
            | Self::G12X4B12X4R12X4Plane3_420
            | Self::G12X4B12X4R12X4Plane2_420
            | Self::G16B16R16Plane3_420
            | Self::G16B16R16Plane2_420 => (2, 2),
            Self::G8B8R8Plane3_422
            | Self::G8B8R8Plane2_422
            | Self::G10X6B10X6R10X6Plane3_422
            | Self::G10X6B10X6R10X6Plane2_422
            | Self::G12X4B12X4R12X4Plane3_422
            | Self::G12X4B12X4R12X4Plane2_422
            | Self::G16B16R16Plane3_422
            | Self::G16B16R16Plane2_422 => (2, 1),
            _ => (1, 1),
        }
    }

    fn single_channel_bytes(self) -> u32 {
        match self {
            Self::G8B8R8Plane3_420
            | Self::G8B8R8Plane2_420
            | Self::G8B8R8Plane3_422
            | Self::G8B8R8Plane2_422
            | Self::G8B8R8Plane3_444
            | Self::G8B8R8Plane2_444 => 1,
            _ => 2,
        }
    }

    fn channel_bits(self) -> (u32, u32) {
        match self {
            Self::G10X6B10X6R10X6Plane3_420
            | Self::G10X6B10X6R10X6Plane2_420
            | Self::G10X6B10X6R10X6Plane3_422
            | Self::G10X6B10X6R10X6Plane2_422
            | Self::G10X6B10X6R10X6Plane3_444 => (10, 6),
            Self::G12X4B12X4R12X4Plane3_420
            | Self::G12X4B12X4R12X4Plane2_420
            | Self::G12X4B12X4R12X4Plane3_422
            | Self::G12X4B12X4R12X4Plane2_422
            | Self::G12X4B12X4R12X4Plane3_444 => (12, 4),
            _ if self.single_channel_bytes() == 1 => (8, 0),
            _ => (16, 0),
        }
    }

    pub fn plane_layout(self, aspect: ImageAspect) -> Option<PlaneLayout> {
        let plane = aspect.plane()?;
        let count = self.plane_count()?;
        if plane >= count {
            return None;
        }
        let single = self.single_channel_bytes();
        let channels = if plane != 0 && count == 2 { 2 } else { 1 };
        let (width, height) = if plane == 0 {
            (1, 1)
        } else {
            self.subsampling()
        };
        let (channel_bits, channel_shift) = self.channel_bits();
        Some(PlaneLayout {
            element_bytes: single * channels,
            channel_bytes: single,
            channels,
            subsample_width: width,
            subsample_height: height,
            channel_bits,
            channel_shift,
        })
    }

    pub fn is_compressed(self) -> bool {
        matches!(
            self,
            Self::Bc1RgbUnorm
                | Self::Bc1RgbSrgb
                | Self::Bc1RgbaUnorm
                | Self::Bc1RgbaSrgb
                | Self::Bc2Unorm
                | Self::Bc2Srgb
                | Self::Bc3RgbaUnorm
                | Self::Bc3RgbaSrgb
                | Self::Bc4Unorm
                | Self::Bc4Snorm
                | Self::Bc5Unorm
                | Self::Bc5Snorm
                | Self::Bc6hUfloat
                | Self::Bc6hSfloat
                | Self::Bc7RgbaUnorm
                | Self::Bc7RgbaSrgb
        )
    }

    pub fn is_srgb(self) -> bool {
        matches!(
            self,
            Self::Rgba8Srgb
                | Self::Bgra8Srgb
                | Self::Bc1RgbSrgb
                | Self::Bc1RgbaSrgb
                | Self::Bc2Srgb
                | Self::Bc3RgbaSrgb
                | Self::Bc7RgbaSrgb
        )
    }

    pub fn codec(self) -> Option<BlockCodec> {
        match self {
            Self::Bc1RgbUnorm | Self::Bc1RgbSrgb => Some(BlockCodec::Bc1Rgb),
            Self::Bc1RgbaUnorm | Self::Bc1RgbaSrgb => Some(BlockCodec::Bc1),
            Self::Bc2Unorm | Self::Bc2Srgb => Some(BlockCodec::Bc2),
            Self::Bc3RgbaUnorm | Self::Bc3RgbaSrgb => Some(BlockCodec::Bc3),
            Self::Bc4Unorm => Some(BlockCodec::Bc4),
            Self::Bc4Snorm => Some(BlockCodec::Bc4Snorm),
            Self::Bc5Unorm => Some(BlockCodec::Bc5),
            Self::Bc5Snorm => Some(BlockCodec::Bc5Snorm),
            Self::Bc7RgbaUnorm | Self::Bc7RgbaSrgb => Some(BlockCodec::Bc7),
            _ => None,
        }
    }

    pub fn is_depth(self) -> bool {
        matches!(
            self,
            Self::Depth16Unorm
                | Self::Depth32Float
                | Self::Depth24UnormStencil8
                | Self::Depth32FloatStencil8
                | Self::X8D24UnormPack32
                | Self::Depth16UnormStencil8
        )
    }

    pub fn is_integer(self) -> bool {
        matches!(
            self,
            Self::R8Uint
                | Self::R8Sint
                | Self::Rg8Uint
                | Self::Rg8Sint
                | Self::Rgba8Uint
                | Self::Rgba8Sint
                | Self::R16Uint
                | Self::Rgba16Uint
                | Self::R32Uint
                | Self::R32Sint
                | Self::Rgba32Uint
        )
    }

    pub fn row_pitch(self, width: u32) -> u32 {
        let block = self.block();
        width.div_ceil(block.width).saturating_mul(block.bytes)
    }

    pub fn size_of_extent(self, extent: [u32; 3], mip_levels: u32, array_layers: u32) -> u64 {
        let block = self.block();
        let block_width = u64::from(block.width);
        let block_height = u64::from(block.height);
        let block_depth = u64::from(block.depth);
        let block_bytes = u64::from(block.bytes);
        let mut level_bytes: u64 = 0;

        for mip in 0..mip_levels {
            let width = mip_dimension(extent[0], mip);
            let height = mip_dimension(extent[1], mip);
            let depth = mip_dimension(extent[2], mip);
            let mip_bytes = width
                .div_ceil(block_width)
                .saturating_mul(height.div_ceil(block_height))
                .saturating_mul(depth.div_ceil(block_depth))
                .saturating_mul(block_bytes);
            level_bytes = level_bytes.saturating_add(mip_bytes);
        }

        level_bytes.saturating_mul(u64::from(array_layers))
    }

    pub fn to_rgba8(self, data: &[u8], width: u32, height: u32, row_pitch: u32) -> Result<Vec<u8>> {
        validate_extent(width, height)?;
        if let Some(codec) = self.codec() {
            return block::decode(codec, data, width, height, row_pitch);
        }
        let sampler = self.rgba8_sampler()?;
        self.decode_pixels(data, width, height, row_pitch, sampler)
    }

    pub fn to_rgba32f(
        self,
        data: &[u8],
        width: u32,
        height: u32,
        row_pitch: u32,
    ) -> Result<Vec<f32>> {
        validate_extent(width, height)?;
        if let Some(codec) = self.codec() {
            let rgba = block::decode(codec, data, width, height, row_pitch)?;
            return Ok(block_to_float(&rgba, self.is_srgb()));
        }
        let sampler = self.rgba32f_sampler()?;
        self.decode_pixels(data, width, height, row_pitch, sampler)
    }

    fn rgba8_sampler(self) -> Result<Sampler<u8>> {
        match self {
            Self::R8Unorm => Ok(|pixel| [pixel[0], 0, 0, 255]),
            Self::R8Snorm => Ok(|pixel| [snorm8_to_unorm8(pixel[0] as i8), 0, 0, 255]),
            Self::R8Uint => Ok(|pixel| [pixel[0], 0, 0, 255]),
            Self::R8Sint => Ok(|pixel| [sint8_to_unorm8(pixel[0]), 0, 0, 255]),
            Self::Rg8Unorm => Ok(|pixel| [pixel[0], pixel[1], 0, 255]),
            Self::Rg8Snorm => Ok(|pixel| {
                [
                    snorm8_to_unorm8(pixel[0] as i8),
                    snorm8_to_unorm8(pixel[1] as i8),
                    0,
                    255,
                ]
            }),
            Self::Rg8Uint => Ok(|pixel| [pixel[0], pixel[1], 0, 255]),
            Self::Rg8Sint => {
                Ok(|pixel| [sint8_to_unorm8(pixel[0]), sint8_to_unorm8(pixel[1]), 0, 255])
            }
            Self::Rgba8Unorm => Ok(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]]),
            Self::Rgba8Snorm => Ok(|pixel| {
                [
                    snorm8_to_unorm8(pixel[0] as i8),
                    snorm8_to_unorm8(pixel[1] as i8),
                    snorm8_to_unorm8(pixel[2] as i8),
                    snorm8_to_unorm8(pixel[3] as i8),
                ]
            }),
            Self::Rgba8Uint => Ok(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]]),
            Self::Rgba8Sint => Ok(|pixel| {
                [
                    sint8_to_unorm8(pixel[0]),
                    sint8_to_unorm8(pixel[1]),
                    sint8_to_unorm8(pixel[2]),
                    sint8_to_unorm8(pixel[3]),
                ]
            }),
            Self::Rgba8Srgb => Ok(|pixel| [pixel[0], pixel[1], pixel[2], pixel[3]]),
            Self::Bgra8Unorm => Ok(|pixel| [pixel[2], pixel[1], pixel[0], pixel[3]]),
            Self::Bgra8Srgb => Ok(|pixel| [pixel[2], pixel[1], pixel[0], pixel[3]]),
            Self::R16Unorm => Ok(|pixel| [unorm16_to_unorm8(u16_at(pixel, 0)), 0, 0, 255]),
            Self::R16Float => Ok(|pixel| [float_to_unorm8(half_at(pixel, 0)), 0, 0, 255]),
            Self::R16Uint => Ok(|pixel| [uint16_to_unorm8(u16_at(pixel, 0)), 0, 0, 255]),
            Self::Rg16Unorm => Ok(|pixel| {
                [
                    unorm16_to_unorm8(u16_at(pixel, 0)),
                    unorm16_to_unorm8(u16_at(pixel, 1)),
                    0,
                    255,
                ]
            }),
            Self::Rg16Float => Ok(|pixel| {
                [
                    float_to_unorm8(half_at(pixel, 0)),
                    float_to_unorm8(half_at(pixel, 1)),
                    0,
                    255,
                ]
            }),
            Self::Rgba16Unorm => Ok(|pixel| {
                [
                    unorm16_to_unorm8(u16_at(pixel, 0)),
                    unorm16_to_unorm8(u16_at(pixel, 1)),
                    unorm16_to_unorm8(u16_at(pixel, 2)),
                    unorm16_to_unorm8(u16_at(pixel, 3)),
                ]
            }),
            Self::Rgba16Float => Ok(|pixel| {
                [
                    float_to_unorm8(half_at(pixel, 0)),
                    float_to_unorm8(half_at(pixel, 1)),
                    float_to_unorm8(half_at(pixel, 2)),
                    float_to_unorm8(half_at(pixel, 3)),
                ]
            }),
            Self::Rgba16Uint => Ok(|pixel| {
                [
                    uint16_to_unorm8(u16_at(pixel, 0)),
                    uint16_to_unorm8(u16_at(pixel, 1)),
                    uint16_to_unorm8(u16_at(pixel, 2)),
                    uint16_to_unorm8(u16_at(pixel, 3)),
                ]
            }),
            Self::R32Uint => Ok(|pixel| [uint32_to_unorm8(u32_at(pixel, 0)), 0, 0, 255]),
            Self::R32Sint => Ok(|pixel| [sint32_to_unorm8(u32_at(pixel, 0)), 0, 0, 255]),
            Self::R32Float => Ok(|pixel| [float_to_unorm8(f32_at(pixel, 0)), 0, 0, 255]),
            Self::Rg32Float => Ok(|pixel| {
                [
                    float_to_unorm8(f32_at(pixel, 0)),
                    float_to_unorm8(f32_at(pixel, 1)),
                    0,
                    255,
                ]
            }),
            Self::Rgba32Float => Ok(|pixel| {
                [
                    float_to_unorm8(f32_at(pixel, 0)),
                    float_to_unorm8(f32_at(pixel, 1)),
                    float_to_unorm8(f32_at(pixel, 2)),
                    float_to_unorm8(f32_at(pixel, 3)),
                ]
            }),
            Self::Rgba32Uint => Ok(|pixel| {
                [
                    uint32_to_unorm8(u32_at(pixel, 0)),
                    uint32_to_unorm8(u32_at(pixel, 1)),
                    uint32_to_unorm8(u32_at(pixel, 2)),
                    uint32_to_unorm8(u32_at(pixel, 3)),
                ]
            }),
            Self::Rgb10a2Unorm => Ok(|pixel| {
                let packed = u32_at(pixel, 0);
                [
                    unorm10_to_unorm8(packed & 0x03ff),
                    unorm10_to_unorm8((packed >> 10) & 0x03ff),
                    unorm10_to_unorm8((packed >> 20) & 0x03ff),
                    unorm2_to_unorm8(packed >> 30),
                ]
            }),
            Self::R11g11b10Float => Ok(|pixel| {
                let packed = u32_at(pixel, 0);
                [
                    float_to_unorm8(packed_ufloat(packed & 0x07ff, 6)),
                    float_to_unorm8(packed_ufloat((packed >> 11) & 0x07ff, 6)),
                    float_to_unorm8(packed_ufloat((packed >> 22) & 0x03ff, 5)),
                    255,
                ]
            }),
            Self::Depth16Unorm | Self::Depth16UnormStencil8 => Ok(|pixel| {
                let depth = unorm16_to_unorm8(u16_at(pixel, 0));
                [depth, depth, depth, 255]
            }),
            Self::X8D24UnormPack32 => Ok(|pixel| {
                let depth = unorm24_to_unorm8(u32_at(pixel, 0));
                [depth, depth, depth, 255]
            }),
            Self::Depth32Float => Ok(|pixel| {
                let depth = float_to_unorm8(f32_at(pixel, 0));
                [depth, depth, depth, 255]
            }),
            Self::Depth24UnormStencil8 => Err(Error::MissingAspect {
                format: self.name(),
                aspect: "packed depth",
            }),
            Self::Depth32FloatStencil8 => Ok(|pixel| {
                let depth = float_to_unorm8(f32_at(pixel, 0));
                [depth, depth, depth, 255]
            }),
            Self::Bc1RgbUnorm
            | Self::Bc1RgbSrgb
            | Self::Bc1RgbaUnorm
            | Self::Bc1RgbaSrgb
            | Self::Bc2Unorm
            | Self::Bc2Srgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaSrgb
            | Self::Bc4Unorm
            | Self::Bc4Snorm
            | Self::Bc5Unorm
            | Self::Bc5Snorm
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaSrgb => Err(Error::MissingAspect {
                format: self.name(),
                aspect: "color",
            }),
            Self::Bc6hUfloat | Self::Bc6hSfloat => Err(Error::MissingDecoder {
                format: self.name(),
            }),
            Self::S8Uint => Err(Error::MissingAspect {
                format: self.name(),
                aspect: "stencil",
            }),
            Self::G8B8R8Plane3_420
            | Self::G8B8R8Plane2_420
            | Self::G8B8R8Plane3_422
            | Self::G8B8R8Plane2_422
            | Self::G8B8R8Plane3_444
            | Self::G8B8R8Plane2_444
            | Self::G10X6B10X6R10X6Plane3_420
            | Self::G10X6B10X6R10X6Plane2_420
            | Self::G10X6B10X6R10X6Plane3_422
            | Self::G10X6B10X6R10X6Plane2_422
            | Self::G10X6B10X6R10X6Plane3_444
            | Self::G12X4B12X4R12X4Plane3_420
            | Self::G12X4B12X4R12X4Plane2_420
            | Self::G12X4B12X4R12X4Plane3_422
            | Self::G12X4B12X4R12X4Plane2_422
            | Self::G12X4B12X4R12X4Plane3_444
            | Self::G16B16R16Plane3_420
            | Self::G16B16R16Plane2_420
            | Self::G16B16R16Plane3_422
            | Self::G16B16R16Plane2_422
            | Self::G16B16R16Plane3_444 => Err(Error::MissingAspect {
                format: self.name(),
                aspect: "plane",
            }),
        }
    }

    fn rgba32f_sampler(self) -> Result<Sampler<f32>> {
        match self {
            Self::R8Unorm => Ok(|pixel| [unorm8_to_float(pixel[0]), 0.0, 0.0, 1.0]),
            Self::R8Snorm => Ok(|pixel| [snorm8_to_float(pixel[0] as i8), 0.0, 0.0, 1.0]),
            Self::R8Uint => Ok(|pixel| [f32::from(pixel[0]), 0.0, 0.0, 1.0]),
            Self::R8Sint => Ok(|pixel| [f32::from(pixel[0] as i8), 0.0, 0.0, 1.0]),
            Self::Rg8Unorm => Ok(|pixel| {
                [
                    unorm8_to_float(pixel[0]),
                    unorm8_to_float(pixel[1]),
                    0.0,
                    1.0,
                ]
            }),
            Self::Rg8Snorm => Ok(|pixel| {
                [
                    snorm8_to_float(pixel[0] as i8),
                    snorm8_to_float(pixel[1] as i8),
                    0.0,
                    1.0,
                ]
            }),
            Self::Rg8Uint => Ok(|pixel| [f32::from(pixel[0]), f32::from(pixel[1]), 0.0, 1.0]),
            Self::Rg8Sint => Ok(|pixel| {
                [
                    f32::from(pixel[0] as i8),
                    f32::from(pixel[1] as i8),
                    0.0,
                    1.0,
                ]
            }),
            Self::Rgba8Unorm => Ok(|pixel| {
                [
                    unorm8_to_float(pixel[0]),
                    unorm8_to_float(pixel[1]),
                    unorm8_to_float(pixel[2]),
                    unorm8_to_float(pixel[3]),
                ]
            }),
            Self::Rgba8Snorm => Ok(|pixel| {
                [
                    snorm8_to_float(pixel[0] as i8),
                    snorm8_to_float(pixel[1] as i8),
                    snorm8_to_float(pixel[2] as i8),
                    snorm8_to_float(pixel[3] as i8),
                ]
            }),
            Self::Rgba8Uint => Ok(|pixel| {
                [
                    f32::from(pixel[0]),
                    f32::from(pixel[1]),
                    f32::from(pixel[2]),
                    f32::from(pixel[3]),
                ]
            }),
            Self::Rgba8Sint => Ok(|pixel| {
                [
                    f32::from(pixel[0] as i8),
                    f32::from(pixel[1] as i8),
                    f32::from(pixel[2] as i8),
                    f32::from(pixel[3] as i8),
                ]
            }),
            Self::Rgba8Srgb => Ok(|pixel| {
                [
                    srgb8_to_float(pixel[0]),
                    srgb8_to_float(pixel[1]),
                    srgb8_to_float(pixel[2]),
                    unorm8_to_float(pixel[3]),
                ]
            }),
            Self::Bgra8Unorm => Ok(|pixel| {
                [
                    unorm8_to_float(pixel[2]),
                    unorm8_to_float(pixel[1]),
                    unorm8_to_float(pixel[0]),
                    unorm8_to_float(pixel[3]),
                ]
            }),
            Self::Bgra8Srgb => Ok(|pixel| {
                [
                    srgb8_to_float(pixel[2]),
                    srgb8_to_float(pixel[1]),
                    srgb8_to_float(pixel[0]),
                    unorm8_to_float(pixel[3]),
                ]
            }),
            Self::R16Unorm => Ok(|pixel| [unorm16_to_float(u16_at(pixel, 0)), 0.0, 0.0, 1.0]),
            Self::R16Float => Ok(|pixel| [half_at(pixel, 0), 0.0, 0.0, 1.0]),
            Self::R16Uint => Ok(|pixel| [f32::from(u16_at(pixel, 0)), 0.0, 0.0, 1.0]),
            Self::Rg16Unorm => Ok(|pixel| {
                [
                    unorm16_to_float(u16_at(pixel, 0)),
                    unorm16_to_float(u16_at(pixel, 1)),
                    0.0,
                    1.0,
                ]
            }),
            Self::Rg16Float => Ok(|pixel| [half_at(pixel, 0), half_at(pixel, 1), 0.0, 1.0]),
            Self::Rgba16Unorm => Ok(|pixel| {
                [
                    unorm16_to_float(u16_at(pixel, 0)),
                    unorm16_to_float(u16_at(pixel, 1)),
                    unorm16_to_float(u16_at(pixel, 2)),
                    unorm16_to_float(u16_at(pixel, 3)),
                ]
            }),
            Self::Rgba16Float => Ok(|pixel| {
                [
                    half_at(pixel, 0),
                    half_at(pixel, 1),
                    half_at(pixel, 2),
                    half_at(pixel, 3),
                ]
            }),
            Self::Rgba16Uint => Ok(|pixel| {
                [
                    f32::from(u16_at(pixel, 0)),
                    f32::from(u16_at(pixel, 1)),
                    f32::from(u16_at(pixel, 2)),
                    f32::from(u16_at(pixel, 3)),
                ]
            }),
            Self::R32Uint => Ok(|pixel| [u32_at(pixel, 0) as f32, 0.0, 0.0, 1.0]),
            Self::R32Sint => Ok(|pixel| [u32_at(pixel, 0) as i32 as f32, 0.0, 0.0, 1.0]),
            Self::R32Float => Ok(|pixel| [f32_at(pixel, 0), 0.0, 0.0, 1.0]),
            Self::Rg32Float => Ok(|pixel| [f32_at(pixel, 0), f32_at(pixel, 1), 0.0, 1.0]),
            Self::Rgba32Float => Ok(|pixel| {
                [
                    f32_at(pixel, 0),
                    f32_at(pixel, 1),
                    f32_at(pixel, 2),
                    f32_at(pixel, 3),
                ]
            }),
            Self::Rgba32Uint => Ok(|pixel| {
                [
                    u32_at(pixel, 0) as f32,
                    u32_at(pixel, 1) as f32,
                    u32_at(pixel, 2) as f32,
                    u32_at(pixel, 3) as f32,
                ]
            }),
            Self::Rgb10a2Unorm => Ok(|pixel| {
                let packed = u32_at(pixel, 0);
                [
                    unorm10_to_float(packed & 0x03ff),
                    unorm10_to_float((packed >> 10) & 0x03ff),
                    unorm10_to_float((packed >> 20) & 0x03ff),
                    unorm2_to_float(packed >> 30),
                ]
            }),
            Self::R11g11b10Float => Ok(|pixel| {
                let packed = u32_at(pixel, 0);
                [
                    packed_ufloat(packed & 0x07ff, 6),
                    packed_ufloat((packed >> 11) & 0x07ff, 6),
                    packed_ufloat((packed >> 22) & 0x03ff, 5),
                    1.0,
                ]
            }),
            Self::Depth16Unorm | Self::Depth16UnormStencil8 => Ok(|pixel| {
                let depth = unorm16_to_float(u16_at(pixel, 0));
                [depth, depth, depth, 1.0]
            }),
            Self::X8D24UnormPack32 => Ok(|pixel| {
                let depth = unorm24_to_float(u32_at(pixel, 0));
                [depth, depth, depth, 1.0]
            }),
            Self::Depth32Float => Ok(|pixel| {
                let depth = f32_at(pixel, 0);
                [depth, depth, depth, 1.0]
            }),
            Self::Depth24UnormStencil8 => Err(Error::MissingAspect {
                format: self.name(),
                aspect: "packed depth",
            }),
            Self::Depth32FloatStencil8 => Ok(|pixel| {
                let depth = f32_at(pixel, 0);
                [depth, depth, depth, 1.0]
            }),
            Self::Bc1RgbUnorm
            | Self::Bc1RgbSrgb
            | Self::Bc1RgbaUnorm
            | Self::Bc1RgbaSrgb
            | Self::Bc2Unorm
            | Self::Bc2Srgb
            | Self::Bc3RgbaUnorm
            | Self::Bc3RgbaSrgb
            | Self::Bc4Unorm
            | Self::Bc4Snorm
            | Self::Bc5Unorm
            | Self::Bc5Snorm
            | Self::Bc7RgbaUnorm
            | Self::Bc7RgbaSrgb => Err(Error::MissingAspect {
                format: self.name(),
                aspect: "color",
            }),
            Self::Bc6hUfloat | Self::Bc6hSfloat => Err(Error::MissingDecoder {
                format: self.name(),
            }),
            Self::S8Uint => Err(Error::MissingAspect {
                format: self.name(),
                aspect: "stencil",
            }),
            Self::G8B8R8Plane3_420
            | Self::G8B8R8Plane2_420
            | Self::G8B8R8Plane3_422
            | Self::G8B8R8Plane2_422
            | Self::G8B8R8Plane3_444
            | Self::G8B8R8Plane2_444
            | Self::G10X6B10X6R10X6Plane3_420
            | Self::G10X6B10X6R10X6Plane2_420
            | Self::G10X6B10X6R10X6Plane3_422
            | Self::G10X6B10X6R10X6Plane2_422
            | Self::G10X6B10X6R10X6Plane3_444
            | Self::G12X4B12X4R12X4Plane3_420
            | Self::G12X4B12X4R12X4Plane2_420
            | Self::G12X4B12X4R12X4Plane3_422
            | Self::G12X4B12X4R12X4Plane2_422
            | Self::G12X4B12X4R12X4Plane3_444
            | Self::G16B16R16Plane3_420
            | Self::G16B16R16Plane2_420
            | Self::G16B16R16Plane3_422
            | Self::G16B16R16Plane2_422
            | Self::G16B16R16Plane3_444 => Err(Error::MissingAspect {
                format: self.name(),
                aspect: "plane",
            }),
        }
    }

    fn decode_pixels<T: Copy>(
        self,
        data: &[u8],
        width: u32,
        height: u32,
        row_pitch: u32,
        sampler: Sampler<T>,
    ) -> Result<Vec<T>> {
        let layout = self
            .aspect_layout(ImageAspect::Color)
            .expect("lampas decodes color pixels only for formats with a color aspect");
        self.decode_blocks(data, width, height, row_pitch, layout, sampler)
    }

    fn decode_blocks<T: Copy>(
        self,
        data: &[u8],
        width: u32,
        height: u32,
        row_pitch: u32,
        layout: AspectLayout,
        sampler: Sampler<T>,
    ) -> Result<Vec<T>> {
        let columns = width.div_ceil(layout.subsample_width.max(1));
        let rows = height.div_ceil(layout.subsample_height.max(1));
        let block_bytes = layout.element_bytes;
        let tight_pitch = columns.checked_mul(block_bytes).ok_or(Error::RowPitch {
            format: self.name(),
            width,
            pitch: row_pitch,
            minimum: u32::MAX,
        })?;
        if row_pitch < tight_pitch {
            return Err(Error::RowPitch {
                format: self.name(),
                width,
                pitch: row_pitch,
                minimum: tight_pitch,
            });
        }

        let needed = u64::from(row_pitch)
            .saturating_mul(u64::from(rows.saturating_sub(1)))
            .saturating_add(u64::from(tight_pitch));
        let available = data.len() as u64;
        if available < needed {
            return Err(Error::Truncated {
                format: self.name(),
                width,
                height,
                pitch: row_pitch,
                needed,
                available,
            });
        }

        let stride = row_pitch as usize;
        let block_bytes = block_bytes as usize;
        let mut rgba = Vec::with_capacity(
            (width as usize)
                .saturating_mul(height as usize)
                .saturating_mul(4),
        );

        for row in data.chunks(stride).take(rows as usize) {
            for pixel in row.chunks_exact(block_bytes).take(columns as usize) {
                rgba.extend_from_slice(&sampler(pixel));
            }
        }

        Ok(rgba)
    }

    pub fn combines_depth_stencil(self) -> bool {
        self.aspect_bytes(ImageAspect::Depth).is_some()
            && self.aspect_bytes(ImageAspect::Stencil).is_some()
    }

    pub fn aspect_bytes(self, aspect: ImageAspect) -> Option<u32> {
        if self.is_multiplanar() {
            return self.plane_layout(aspect).map(|plane| plane.channel_bytes);
        }
        match aspect {
            ImageAspect::Color => {
                (!self.is_depth() && self != Self::S8Uint).then(|| self.block().bytes)
            }
            ImageAspect::Depth => match self {
                Self::Depth16Unorm | Self::Depth16UnormStencil8 => Some(2),
                Self::Depth32Float
                | Self::Depth24UnormStencil8
                | Self::Depth32FloatStencil8
                | Self::X8D24UnormPack32 => Some(4),
                _ => None,
            },
            ImageAspect::Stencil => matches!(
                self,
                Self::Depth24UnormStencil8
                    | Self::Depth32FloatStencil8
                    | Self::Depth16UnormStencil8
                    | Self::S8Uint
            )
            .then_some(1),
            ImageAspect::Plane0 | ImageAspect::Plane1 | ImageAspect::Plane2 => None,
        }
    }

    pub fn aspect_layout(self, aspect: ImageAspect) -> Option<AspectLayout> {
        AspectLayout::of(self, aspect)
    }

    pub fn aspect_row_pitch(self, width: u32, aspect: ImageAspect) -> Option<u32> {
        self.aspect_layout(aspect)
            .map(|layout| layout.row_pitch(width))
    }

    pub fn aspect_extent(self, extent: [u32; 3], aspect: ImageAspect) -> [u32; 3] {
        self.aspect_layout(aspect)
            .map_or(extent, |layout| layout.extent(extent))
    }

    pub fn to_rgba8_aspect(
        self,
        aspect: ImageAspect,
        data: &[u8],
        width: u32,
        height: u32,
        row_pitch: u32,
    ) -> Result<Vec<u8>> {
        validate_extent(width, height)?;
        if aspect == ImageAspect::Color
            && let Some(codec) = self.codec()
        {
            return block::decode(codec, data, width, height, row_pitch);
        }
        let sampler = self.aspect_rgba8_sampler(aspect)?;
        self.decode_aspect_blocks(data, width, height, row_pitch, aspect, sampler)
    }

    pub fn to_rgba32f_aspect(
        self,
        aspect: ImageAspect,
        data: &[u8],
        width: u32,
        height: u32,
        row_pitch: u32,
    ) -> Result<Vec<f32>> {
        validate_extent(width, height)?;
        if aspect == ImageAspect::Color
            && let Some(codec) = self.codec()
        {
            let rgba = block::decode(codec, data, width, height, row_pitch)?;
            return Ok(block_to_float(&rgba, self.is_srgb()));
        }
        let sampler = self.aspect_rgba32f_sampler(aspect)?;
        self.decode_aspect_blocks(data, width, height, row_pitch, aspect, sampler)
    }

    fn decode_aspect_blocks<T: Copy>(
        self,
        data: &[u8],
        width: u32,
        height: u32,
        row_pitch: u32,
        aspect: ImageAspect,
        sampler: Sampler<T>,
    ) -> Result<Vec<T>> {
        let layout = self.aspect_layout(aspect).ok_or(Error::MissingAspect {
            format: self.name(),
            aspect: aspect.name(),
        })?;
        self.decode_blocks(data, width, height, row_pitch, layout, sampler)
    }

    fn aspect_rgba8_sampler(self, aspect: ImageAspect) -> Result<Sampler<u8>> {
        match (self, aspect) {
            (format, ImageAspect::Color) => format.rgba8_sampler(),
            (Self::Depth16Unorm | Self::Depth16UnormStencil8, ImageAspect::Depth) => Ok(|pixel| {
                let depth = unorm16_to_unorm8(u16_at(pixel, 0));
                [depth, depth, depth, 255]
            }),
            (Self::Depth32Float | Self::Depth32FloatStencil8, ImageAspect::Depth) => Ok(|pixel| {
                let depth = float_to_unorm8(f32_at(pixel, 0));
                [depth, depth, depth, 255]
            }),
            (Self::Depth24UnormStencil8 | Self::X8D24UnormPack32, ImageAspect::Depth) => {
                Ok(|pixel| {
                    let depth = unorm24_to_unorm8(u32_at(pixel, 0));
                    [depth, depth, depth, 255]
                })
            }
            (
                Self::Depth24UnormStencil8
                | Self::Depth32FloatStencil8
                | Self::Depth16UnormStencil8
                | Self::S8Uint,
                ImageAspect::Stencil,
            ) => Ok(|pixel| [pixel[0], pixel[0], pixel[0], 255]),
            (format, aspect) if format.plane_layout(aspect).is_some() => {
                let plane = format
                    .plane_layout(aspect)
                    .expect("plane layout is present for a planar aspect");
                if plane.element_bytes == 1 {
                    Ok(|pixel| [pixel[0], pixel[0], pixel[0], 255])
                } else {
                    Ok(|pixel| {
                        let value = narrow_wide_channel(u16_at(pixel, 0));
                        [value, value, value, 255]
                    })
                }
            }
            _ => Err(Error::MissingAspect {
                format: self.name(),
                aspect: aspect.name(),
            }),
        }
    }

    fn aspect_rgba32f_sampler(self, aspect: ImageAspect) -> Result<Sampler<f32>> {
        match (self, aspect) {
            (format, ImageAspect::Color) => format.rgba32f_sampler(),
            (Self::Depth16Unorm | Self::Depth16UnormStencil8, ImageAspect::Depth) => Ok(|pixel| {
                let depth = unorm16_to_float(u16_at(pixel, 0));
                [depth, depth, depth, 1.0]
            }),
            (Self::Depth32Float | Self::Depth32FloatStencil8, ImageAspect::Depth) => Ok(|pixel| {
                let depth = f32_at(pixel, 0);
                [depth, depth, depth, 1.0]
            }),
            (Self::Depth24UnormStencil8 | Self::X8D24UnormPack32, ImageAspect::Depth) => {
                Ok(|pixel| {
                    let depth = unorm24_to_float(u32_at(pixel, 0));
                    [depth, depth, depth, 1.0]
                })
            }
            (
                Self::Depth24UnormStencil8
                | Self::Depth32FloatStencil8
                | Self::Depth16UnormStencil8
                | Self::S8Uint,
                ImageAspect::Stencil,
            ) => Ok(|pixel| {
                let value = f32::from(pixel[0]) / 255.0;
                [value, value, value, 1.0]
            }),
            (format, aspect) if format.plane_layout(aspect).is_some() => {
                let plane = format
                    .plane_layout(aspect)
                    .expect("plane layout is present for a planar aspect");
                if plane.element_bytes == 1 {
                    Ok(|pixel| {
                        let value = f32::from(pixel[0]) / 255.0;
                        [value, value, value, 1.0]
                    })
                } else {
                    Ok(|pixel| {
                        let value = u16_to_float(u16_at(pixel, 0));
                        [value, value, value, 1.0]
                    })
                }
            }
            _ => Err(Error::MissingAspect {
                format: self.name(),
                aspect: aspect.name(),
            }),
        }
    }
}

impl std::fmt::Display for PixelFormat {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

pub(crate) fn validate_extent(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Error::EmptyExtent(width, height));
    }
    Ok(())
}

fn mip_dimension(value: u32, mip: u32) -> u64 {
    u64::from(value.checked_shr(mip).unwrap_or(0).max(1))
}

fn block_to_float(rgba: &[u8], srgb: bool) -> Vec<f32> {
    let (pixels, _) = rgba.as_chunks::<4>();
    pixels
        .iter()
        .flat_map(|pixel| {
            let channel = |value: u8| {
                if srgb {
                    srgb8_to_float(value)
                } else {
                    unorm8_to_float(value)
                }
            };
            [
                channel(pixel[0]),
                channel(pixel[1]),
                channel(pixel[2]),
                unorm8_to_float(pixel[3]),
            ]
        })
        .collect()
}

fn srgb8_to_float(value: u8) -> f32 {
    let encoded = unorm8_to_float(value);
    if encoded <= 0.040_45 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

fn unorm8_to_float(value: u8) -> f32 {
    f32::from(value) / 255.0
}

fn unorm16_to_float(value: u16) -> f32 {
    f32::from(value) / 65535.0
}

fn u16_to_float(value: u16) -> f32 {
    let depth = value >> 6;
    f32::from(depth) / 1023.0
}

fn narrow_wide_channel(value: u16) -> u8 {
    let depth = value >> 6;
    ((u32::from(depth) * 255 + 511) / 1023) as u8
}

fn snorm8_to_float(value: i8) -> f32 {
    (f32::from(value) / 127.0).clamp(-1.0, 1.0)
}

fn float_to_unorm8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn snorm8_to_unorm8(value: i8) -> u8 {
    float_to_unorm8(snorm8_to_float(value) * 0.5 + 0.5)
}

fn unorm16_to_unorm8(value: u16) -> u8 {
    float_to_unorm8(unorm16_to_float(value))
}

fn uint16_to_unorm8(value: u16) -> u8 {
    (value >> 8) as u8
}

fn uint32_to_unorm8(value: u32) -> u8 {
    (value >> 24) as u8
}

fn sint32_to_unorm8(value: u32) -> u8 {
    ((value as i32 >> 24) + 128).clamp(0, 255) as u8
}

fn sint8_to_unorm8(value: u8) -> u8 {
    (i32::from(value as i8) + 128).clamp(0, 255) as u8
}

fn unorm24_to_float(value: u32) -> f32 {
    (value & 0x00ff_ffff) as f32 / 16_777_215.0
}

fn unorm24_to_unorm8(value: u32) -> u8 {
    float_to_unorm8(unorm24_to_float(value))
}

fn unorm10_to_float(value: u32) -> f32 {
    value as f32 / 1023.0
}

fn unorm2_to_float(value: u32) -> f32 {
    value as f32 / 3.0
}

fn unorm10_to_unorm8(value: u32) -> u8 {
    float_to_unorm8(unorm10_to_float(value))
}

fn unorm2_to_unorm8(value: u32) -> u8 {
    float_to_unorm8(unorm2_to_float(value))
}

fn u16_at(pixel: &[u8], channel: usize) -> u16 {
    let start = channel * 2;
    u16::from_le_bytes(
        pixel[start..start + 2]
            .try_into()
            .expect("channel bytes stay inside the pixel block"),
    )
}

fn u32_at(pixel: &[u8], channel: usize) -> u32 {
    let start = channel * 4;
    u32::from_le_bytes(
        pixel[start..start + 4]
            .try_into()
            .expect("channel bytes stay inside the pixel block"),
    )
}

fn f32_at(pixel: &[u8], channel: usize) -> f32 {
    f32::from_bits(u32_at(pixel, channel))
}

fn half_at(pixel: &[u8], channel: usize) -> f32 {
    half_to_f32(u16_at(pixel, channel))
}

fn half_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exponent = u32::from((bits >> 10) & 0x1f);
    let mantissa = u32::from(bits & 0x03ff);

    let pattern = match exponent {
        0 if mantissa == 0 => sign,
        0 => {
            let shift = mantissa.leading_zeros() - 21;
            let normalized = mantissa << shift;
            sign | ((113 - shift) << 23) | ((normalized & 0x03ff) << 13)
        }
        0x1f if mantissa == 0 => sign | 0x7f80_0000,
        0x1f => sign | 0x7fc0_0000 | (mantissa << 13),
        _ => sign | ((exponent + 112) << 23) | (mantissa << 13),
    };

    f32::from_bits(pattern)
}

fn packed_ufloat(bits: u32, mantissa_bits: u32) -> f32 {
    let exponent = bits >> mantissa_bits;
    let mantissa = bits & ((1 << mantissa_bits) - 1);
    let fraction = mantissa as f32 / (1u32 << mantissa_bits) as f32;

    match exponent {
        0 => fraction * 2.0f32.powi(-14),
        0x1f if mantissa == 0 => f32::INFINITY,
        0x1f => f32::NAN,
        _ => (1.0 + fraction) * 2.0f32.powi(exponent as i32 - 15),
    }
}
