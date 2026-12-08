use crate::block::{BlockCodec, GridCodec, SurfaceCodec, VolumeCodec};
use crate::pixel::{BlockSize, ImageAspect, PlaneLayout};

use NumericKind::{Float, Sint, Snorm, Sscaled, Ufloat, Uint, Unorm, Uscaled};
use Role::{Alpha, Blue, Depth, Green, Red, Stencil, X};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Role {
    Red,
    Green,
    Blue,
    Alpha,
    X,
    Depth,
    Stencil,
}

impl Role {
    pub const fn write_slots(self) -> &'static [usize] {
        match self {
            Self::Red => &[0],
            Self::Green => &[1],
            Self::Blue => &[2],
            Self::Alpha => &[3],
            Self::X => &[],
            Self::Depth | Self::Stencil => &[0, 1, 2],
        }
    }

    pub const fn is_color(self) -> bool {
        matches!(self, Self::Red | Self::Green | Self::Blue)
    }

    pub const fn is_padding(self) -> bool {
        matches!(self, Self::X)
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NumericKind {
    Unorm,
    Snorm,
    Uscaled,
    Sscaled,
    Uint,
    Sint,
    Float,
    Ufloat,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NumericClass {
    Float,
    Uint,
    Sint,
}

impl NumericKind {
    pub const fn class(self) -> NumericClass {
        match self {
            Self::Uint => NumericClass::Uint,
            Self::Sint => NumericClass::Sint,
            Self::Unorm
            | Self::Snorm
            | Self::Uscaled
            | Self::Sscaled
            | Self::Float
            | Self::Ufloat => NumericClass::Float,
        }
    }

    fn value(self, raw: u64, bits: u8) -> f64 {
        match self {
            Self::Unorm => raw as f64 / unorm_scale(bits),
            Self::Snorm => (sign_extend(raw, bits) as f64 / signed_scale(bits)).clamp(-1.0, 1.0),
            Self::Uscaled | Self::Uint => raw as f64,
            Self::Sscaled | Self::Sint => sign_extend(raw, bits) as f64,
            Self::Float => float_value(raw, bits),
            Self::Ufloat => ufloat_value(raw, bits),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Channel {
    pub role: Role,
    pub kind: NumericKind,
    pub bits: u8,
    pub offset: u16,
}

impl Channel {
    pub fn value(self, pixel: &[u8]) -> f64 {
        self.kind.value(self.raw(pixel), self.bits)
    }

    fn raw(self, pixel: &[u8]) -> u64 {
        let start = usize::from(self.offset / 8);
        let shift = u32::from(self.offset % 8);
        let span = (shift + u32::from(self.bits)).div_ceil(8) as usize;
        let mut word = 0u128;
        for index in 0..span {
            word |= u128::from(pixel[start + index]) << (8 * index as u32);
        }
        ((word >> shift) as u64) & self.mask()
    }

    fn mask(self) -> u64 {
        u64::MAX >> (64 - self.bits)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct AspectChannels {
    pub element_bytes: u32,
    pub channels: &'static [Channel],
}

#[derive(Clone, Copy)]
pub(crate) struct ColorFormat {
    pub element_bytes: u32,
    pub srgb: bool,
    pub channels: &'static [Channel],
}

#[derive(Clone, Copy)]
pub(crate) struct DepthStencilFormat {
    pub element_bytes: u32,
    pub depth: Option<AspectChannels>,
    pub stencil: Option<AspectChannels>,
}

#[derive(Clone, Copy)]
pub(crate) struct BlockFormat {
    pub block: BlockSize,
    pub srgb: bool,
    pub codec: Option<BlockCodec>,
}

#[derive(Clone, Copy)]
pub(crate) struct PlanarFormat {
    pub plane_count: u8,
    pub subsample_width: u8,
    pub subsample_height: u8,
    pub channel_bits: u8,
    pub channel_shift: u8,
    pub channel_bytes: u8,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum PackedKind {
    Ufloat9E5,
}

#[derive(Clone, Copy)]
pub(crate) struct PackedFormat {
    pub element_bytes: u32,
    pub kind: PackedKind,
}

#[derive(Clone, Copy)]
pub(crate) enum FormatKind {
    Color(ColorFormat),
    DepthStencil(DepthStencilFormat),
    Block(BlockFormat),
    Planar(PlanarFormat),
    Packed(PackedFormat),
}

#[derive(Clone, Copy)]
pub(crate) struct FormatEntry {
    pub code: u32,
    pub name: &'static str,
    pub bare_name: &'static str,
    pub kind: FormatKind,
}

const fn ch(role: Role, kind: NumericKind, bits: u8, offset: u16) -> Channel {
    Channel {
        role,
        kind,
        bits,
        offset,
    }
}

const fn color(element_bytes: u32, srgb: bool, channels: &'static [Channel]) -> FormatKind {
    FormatKind::Color(ColorFormat {
        element_bytes,
        srgb,
        channels,
    })
}

const fn aspect(element_bytes: u32, channels: &'static [Channel]) -> AspectChannels {
    AspectChannels {
        element_bytes,
        channels,
    }
}

const fn depth_stencil(
    element_bytes: u32,
    depth: Option<AspectChannels>,
    stencil: Option<AspectChannels>,
) -> FormatKind {
    FormatKind::DepthStencil(DepthStencilFormat {
        element_bytes,
        depth,
        stencil,
    })
}

const fn block_format(
    width: u32,
    height: u32,
    depth: u32,
    bytes: u32,
    srgb: bool,
    codec: Option<BlockCodec>,
) -> FormatKind {
    FormatKind::Block(BlockFormat {
        block: BlockSize {
            width,
            height,
            depth,
            bytes,
        },
        srgb,
        codec,
    })
}

const fn block(
    width: u32,
    height: u32,
    bytes: u32,
    srgb: bool,
    codec: Option<GridCodec>,
) -> FormatKind {
    block_format(
        width,
        height,
        1,
        bytes,
        srgb,
        match codec {
            Some(codec) => Some(BlockCodec::Grid(codec)),
            None => None,
        },
    )
}

const fn block3(
    width: u32,
    height: u32,
    depth: u32,
    bytes: u32,
    srgb: bool,
    codec: Option<VolumeCodec>,
) -> FormatKind {
    block_format(
        width,
        height,
        depth,
        bytes,
        srgb,
        match codec {
            Some(codec) => Some(BlockCodec::Volume(codec)),
            None => None,
        },
    )
}

const fn surface(
    width: u32,
    height: u32,
    bytes: u32,
    srgb: bool,
    codec: SurfaceCodec,
) -> FormatKind {
    block_format(
        width,
        height,
        1,
        bytes,
        srgb,
        Some(BlockCodec::Surface(codec)),
    )
}

const fn planar(
    plane_count: u8,
    subsample_width: u8,
    subsample_height: u8,
    channel_bits: u8,
    channel_shift: u8,
    channel_bytes: u8,
) -> FormatKind {
    FormatKind::Planar(PlanarFormat {
        plane_count,
        subsample_width,
        subsample_height,
        channel_bits,
        channel_shift,
        channel_bytes,
    })
}

const fn packed(element_bytes: u32, kind: PackedKind) -> FormatKind {
    FormatKind::Packed(PackedFormat {
        element_bytes,
        kind,
    })
}

const fn check_float(bits: u8) {
    if bits != 16 && bits != 32 && bits != 64 {
        panic!("float channels hold 16, 32 or 64 bits");
    }
}

const fn check_ufloat(bits: u8) {
    if bits != 10 && bits != 11 {
        panic!("unsigned float channels hold 10 or 11 bits");
    }
}

const fn check_channels(channels: &[Channel], element_bytes: u32) {
    let mut index = 0;
    while index < channels.len() {
        let channel = channels[index];
        if channel.bits == 0 || channel.bits > 64 {
            panic!("format channel bit width leaves 1 through 64 bits");
        }
        if channel.offset as u32 + channel.bits as u32 > element_bytes * 8 {
            panic!("format channel reaches past its element");
        }
        match channel.kind {
            NumericKind::Float => check_float(channel.bits),
            NumericKind::Ufloat => check_ufloat(channel.bits),
            _ => {}
        }
        index += 1;
    }
}

const fn validate(kind: FormatKind) -> FormatKind {
    match kind {
        FormatKind::Color(format) => check_channels(format.channels, format.element_bytes),
        FormatKind::DepthStencil(format) => {
            if let Some(depth) = format.depth {
                check_channels(depth.channels, depth.element_bytes);
            }
            if let Some(stencil) = format.stencil {
                check_channels(stencil.channels, stencil.element_bytes);
            }
        }
        FormatKind::Block(format) => {
            if format.block.width == 0
                || format.block.height == 0
                || format.block.depth == 0
                || format.block.bytes == 0
            {
                panic!("block formats carry a non empty block grid and byte count");
            }
            match format.codec {
                Some(BlockCodec::Volume(_)) => {
                    if format.block.depth == 1 {
                        panic!("volume codecs need a three dimensional block grid");
                    }
                }
                Some(BlockCodec::Grid(_)) | Some(BlockCodec::Surface(_)) => {
                    if format.block.depth != 1 {
                        panic!("three dimensional blocks need a volume decoder");
                    }
                }
                None => {
                    if format.block.depth != 1 {
                        panic!("three dimensional blocks need a decoder");
                    }
                }
            }
        }
        FormatKind::Planar(format) => {
            if format.plane_count != 2 && format.plane_count != 3 {
                panic!("planar formats carry two or three planes");
            }
        }
        FormatKind::Packed(format) => {
            if format.element_bytes == 0 {
                panic!("packed formats carry a non empty element");
            }
        }
    }
    kind
}

macro_rules! formats {
    ($($variant:ident = $code:literal, $bare:literal, $kind:expr;)+) => {
        #[derive(Clone, Copy, PartialEq, Eq, Hash)]
        pub enum PixelFormat {
            $($variant),+
        }

        const FORMATS: &[FormatEntry] = &[
            $(FormatEntry {
                code: $code,
                name: concat!("VK_FORMAT_", $bare),
                bare_name: $bare,
                kind: validate($kind),
            }),+
        ];

        const _: () = {
            let mut index = 1;
            while index < FORMATS.len() {
                if FORMATS[index - 1].code >= FORMATS[index].code {
                    panic!("format table is not sorted by code");
                }
                index += 1;
            }
        };

        impl PixelFormat {
            pub const fn from_vulkan_code(code: u32) -> Option<Self> {
                match code {
                    $($code => Some(Self::$variant),)+
                    _ => None,
                }
            }

            pub const fn vulkan_code(self) -> u32 {
                FORMATS[self as usize].code
            }

            pub const fn name(self) -> &'static str {
                FORMATS[self as usize].name
            }

            pub const fn bare_name(self) -> &'static str {
                FORMATS[self as usize].bare_name
            }

            pub(crate) const fn kind(self) -> &'static FormatKind {
                &FORMATS[self as usize].kind
            }

            pub(crate) fn element_bytes(self, aspect: ImageAspect) -> Option<u32> {
                match *self.kind() {
                    FormatKind::Color(format) => {
                        (aspect == ImageAspect::Color).then_some(format.element_bytes)
                    }
                    FormatKind::Packed(format) => {
                        (aspect == ImageAspect::Color).then_some(format.element_bytes)
                    }

                    FormatKind::Block(format) => {
                        (aspect == ImageAspect::Color).then_some(format.block.bytes)
                    }
                    FormatKind::DepthStencil(format) => match aspect {
                        ImageAspect::Depth => format.depth.map(|depth| depth.element_bytes),
                        ImageAspect::Stencil => format.stencil.map(|stencil| stencil.element_bytes),
                        _ => None,
                    },
                    FormatKind::Planar(_) => {
                        self.plane_layout(aspect).map(|plane| plane.element_bytes)
                    }
                }
            }

            pub fn aspect_channels(self, aspect: ImageAspect) -> Option<&'static [Channel]> {
                match *self.kind() {
                    FormatKind::Color(format) => {
                        (aspect == ImageAspect::Color).then_some(format.channels)
                    }
                    FormatKind::DepthStencil(format) => match aspect {
                        ImageAspect::Depth => format.depth.map(|depth| depth.channels),
                        ImageAspect::Stencil => format.stencil.map(|stencil| stencil.channels),
                        _ => None,
                    },
                    _ => None,
                }
            }
        }
    };
}

formats! {
    R4G4UnormPack8 = 1, "R4G4_UNORM_PACK8", color(1, false, &[ch(Red, Unorm, 4, 4), ch(Green, Unorm, 4, 0)]);
    R4G4B4A4UnormPack16 = 2, "R4G4B4A4_UNORM_PACK16", color(2, false, &[ch(Red, Unorm, 4, 12), ch(Green, Unorm, 4, 8), ch(Blue, Unorm, 4, 4), ch(Alpha, Unorm, 4, 0)]);
    B4G4R4A4UnormPack16 = 3, "B4G4R4A4_UNORM_PACK16", color(2, false, &[ch(Blue, Unorm, 4, 12), ch(Green, Unorm, 4, 8), ch(Red, Unorm, 4, 4), ch(Alpha, Unorm, 4, 0)]);
    R5G6B5UnormPack16 = 4, "R5G6B5_UNORM_PACK16", color(2, false, &[ch(Red, Unorm, 5, 11), ch(Green, Unorm, 6, 5), ch(Blue, Unorm, 5, 0)]);
    B5G6R5UnormPack16 = 5, "B5G6R5_UNORM_PACK16", color(2, false, &[ch(Blue, Unorm, 5, 11), ch(Green, Unorm, 6, 5), ch(Red, Unorm, 5, 0)]);
    R5G5B5A1UnormPack16 = 6, "R5G5B5A1_UNORM_PACK16", color(2, false, &[ch(Red, Unorm, 5, 11), ch(Green, Unorm, 5, 6), ch(Blue, Unorm, 5, 1), ch(Alpha, Unorm, 1, 0)]);
    B5G5R5A1UnormPack16 = 7, "B5G5R5A1_UNORM_PACK16", color(2, false, &[ch(Blue, Unorm, 5, 11), ch(Green, Unorm, 5, 6), ch(Red, Unorm, 5, 1), ch(Alpha, Unorm, 1, 0)]);
    A1R5G5B5UnormPack16 = 8, "A1R5G5B5_UNORM_PACK16", color(2, false, &[ch(Red, Unorm, 5, 10), ch(Green, Unorm, 5, 5), ch(Blue, Unorm, 5, 0), ch(Alpha, Unorm, 1, 15)]);
    R8Unorm = 9, "R8_UNORM", color(1, false, &[ch(Red, Unorm, 8, 0)]);
    R8Snorm = 10, "R8_SNORM", color(1, false, &[ch(Red, Snorm, 8, 0)]);
    R8Uscaled = 11, "R8_USCALED", color(1, false, &[ch(Red, Uscaled, 8, 0)]);
    R8Sscaled = 12, "R8_SSCALED", color(1, false, &[ch(Red, Sscaled, 8, 0)]);
    R8Uint = 13, "R8_UINT", color(1, false, &[ch(Red, Uint, 8, 0)]);
    R8Sint = 14, "R8_SINT", color(1, false, &[ch(Red, Sint, 8, 0)]);
    R8Srgb = 15, "R8_SRGB", color(1, true, &[ch(Red, Unorm, 8, 0)]);
    R8G8Unorm = 16, "R8G8_UNORM", color(2, false, &[ch(Red, Unorm, 8, 0), ch(Green, Unorm, 8, 8)]);
    R8G8Snorm = 17, "R8G8_SNORM", color(2, false, &[ch(Red, Snorm, 8, 0), ch(Green, Snorm, 8, 8)]);
    R8G8Uscaled = 18, "R8G8_USCALED", color(2, false, &[ch(Red, Uscaled, 8, 0), ch(Green, Uscaled, 8, 8)]);
    R8G8Sscaled = 19, "R8G8_SSCALED", color(2, false, &[ch(Red, Sscaled, 8, 0), ch(Green, Sscaled, 8, 8)]);
    R8G8Uint = 20, "R8G8_UINT", color(2, false, &[ch(Red, Uint, 8, 0), ch(Green, Uint, 8, 8)]);
    R8G8Sint = 21, "R8G8_SINT", color(2, false, &[ch(Red, Sint, 8, 0), ch(Green, Sint, 8, 8)]);
    R8G8Srgb = 22, "R8G8_SRGB", color(2, true, &[ch(Red, Unorm, 8, 0), ch(Green, Unorm, 8, 8)]);
    R8G8B8Unorm = 23, "R8G8B8_UNORM", color(3, false, &[ch(Red, Unorm, 8, 0), ch(Green, Unorm, 8, 8), ch(Blue, Unorm, 8, 16)]);
    R8G8B8Snorm = 24, "R8G8B8_SNORM", color(3, false, &[ch(Red, Snorm, 8, 0), ch(Green, Snorm, 8, 8), ch(Blue, Snorm, 8, 16)]);
    R8G8B8Uscaled = 25, "R8G8B8_USCALED", color(3, false, &[ch(Red, Uscaled, 8, 0), ch(Green, Uscaled, 8, 8), ch(Blue, Uscaled, 8, 16)]);
    R8G8B8Sscaled = 26, "R8G8B8_SSCALED", color(3, false, &[ch(Red, Sscaled, 8, 0), ch(Green, Sscaled, 8, 8), ch(Blue, Sscaled, 8, 16)]);
    R8G8B8Uint = 27, "R8G8B8_UINT", color(3, false, &[ch(Red, Uint, 8, 0), ch(Green, Uint, 8, 8), ch(Blue, Uint, 8, 16)]);
    R8G8B8Sint = 28, "R8G8B8_SINT", color(3, false, &[ch(Red, Sint, 8, 0), ch(Green, Sint, 8, 8), ch(Blue, Sint, 8, 16)]);
    R8G8B8Srgb = 29, "R8G8B8_SRGB", color(3, true, &[ch(Red, Unorm, 8, 0), ch(Green, Unorm, 8, 8), ch(Blue, Unorm, 8, 16)]);
    B8G8R8Unorm = 30, "B8G8R8_UNORM", color(3, false, &[ch(Blue, Unorm, 8, 0), ch(Green, Unorm, 8, 8), ch(Red, Unorm, 8, 16)]);
    B8G8R8Snorm = 31, "B8G8R8_SNORM", color(3, false, &[ch(Blue, Snorm, 8, 0), ch(Green, Snorm, 8, 8), ch(Red, Snorm, 8, 16)]);
    B8G8R8Uscaled = 32, "B8G8R8_USCALED", color(3, false, &[ch(Blue, Uscaled, 8, 0), ch(Green, Uscaled, 8, 8), ch(Red, Uscaled, 8, 16)]);
    B8G8R8Sscaled = 33, "B8G8R8_SSCALED", color(3, false, &[ch(Blue, Sscaled, 8, 0), ch(Green, Sscaled, 8, 8), ch(Red, Sscaled, 8, 16)]);
    B8G8R8Uint = 34, "B8G8R8_UINT", color(3, false, &[ch(Blue, Uint, 8, 0), ch(Green, Uint, 8, 8), ch(Red, Uint, 8, 16)]);
    B8G8R8Sint = 35, "B8G8R8_SINT", color(3, false, &[ch(Blue, Sint, 8, 0), ch(Green, Sint, 8, 8), ch(Red, Sint, 8, 16)]);
    B8G8R8Srgb = 36, "B8G8R8_SRGB", color(3, true, &[ch(Blue, Unorm, 8, 0), ch(Green, Unorm, 8, 8), ch(Red, Unorm, 8, 16)]);
    R8G8B8A8Unorm = 37, "R8G8B8A8_UNORM", color(4, false, &[ch(Red, Unorm, 8, 0), ch(Green, Unorm, 8, 8), ch(Blue, Unorm, 8, 16), ch(Alpha, Unorm, 8, 24)]);
    R8G8B8A8Snorm = 38, "R8G8B8A8_SNORM", color(4, false, &[ch(Red, Snorm, 8, 0), ch(Green, Snorm, 8, 8), ch(Blue, Snorm, 8, 16), ch(Alpha, Snorm, 8, 24)]);
    R8G8B8A8Uscaled = 39, "R8G8B8A8_USCALED", color(4, false, &[ch(Red, Uscaled, 8, 0), ch(Green, Uscaled, 8, 8), ch(Blue, Uscaled, 8, 16), ch(Alpha, Uscaled, 8, 24)]);
    R8G8B8A8Sscaled = 40, "R8G8B8A8_SSCALED", color(4, false, &[ch(Red, Sscaled, 8, 0), ch(Green, Sscaled, 8, 8), ch(Blue, Sscaled, 8, 16), ch(Alpha, Sscaled, 8, 24)]);
    R8G8B8A8Uint = 41, "R8G8B8A8_UINT", color(4, false, &[ch(Red, Uint, 8, 0), ch(Green, Uint, 8, 8), ch(Blue, Uint, 8, 16), ch(Alpha, Uint, 8, 24)]);
    R8G8B8A8Sint = 42, "R8G8B8A8_SINT", color(4, false, &[ch(Red, Sint, 8, 0), ch(Green, Sint, 8, 8), ch(Blue, Sint, 8, 16), ch(Alpha, Sint, 8, 24)]);
    R8G8B8A8Srgb = 43, "R8G8B8A8_SRGB", color(4, true, &[ch(Red, Unorm, 8, 0), ch(Green, Unorm, 8, 8), ch(Blue, Unorm, 8, 16), ch(Alpha, Unorm, 8, 24)]);
    B8G8R8A8Unorm = 44, "B8G8R8A8_UNORM", color(4, false, &[ch(Blue, Unorm, 8, 0), ch(Green, Unorm, 8, 8), ch(Red, Unorm, 8, 16), ch(Alpha, Unorm, 8, 24)]);
    B8G8R8A8Snorm = 45, "B8G8R8A8_SNORM", color(4, false, &[ch(Blue, Snorm, 8, 0), ch(Green, Snorm, 8, 8), ch(Red, Snorm, 8, 16), ch(Alpha, Snorm, 8, 24)]);
    B8G8R8A8Uscaled = 46, "B8G8R8A8_USCALED", color(4, false, &[ch(Blue, Uscaled, 8, 0), ch(Green, Uscaled, 8, 8), ch(Red, Uscaled, 8, 16), ch(Alpha, Uscaled, 8, 24)]);
    B8G8R8A8Sscaled = 47, "B8G8R8A8_SSCALED", color(4, false, &[ch(Blue, Sscaled, 8, 0), ch(Green, Sscaled, 8, 8), ch(Red, Sscaled, 8, 16), ch(Alpha, Sscaled, 8, 24)]);
    B8G8R8A8Uint = 48, "B8G8R8A8_UINT", color(4, false, &[ch(Blue, Uint, 8, 0), ch(Green, Uint, 8, 8), ch(Red, Uint, 8, 16), ch(Alpha, Uint, 8, 24)]);
    B8G8R8A8Sint = 49, "B8G8R8A8_SINT", color(4, false, &[ch(Blue, Sint, 8, 0), ch(Green, Sint, 8, 8), ch(Red, Sint, 8, 16), ch(Alpha, Sint, 8, 24)]);
    B8G8R8A8Srgb = 50, "B8G8R8A8_SRGB", color(4, true, &[ch(Blue, Unorm, 8, 0), ch(Green, Unorm, 8, 8), ch(Red, Unorm, 8, 16), ch(Alpha, Unorm, 8, 24)]);
    A8B8G8R8UnormPack32 = 51, "A8B8G8R8_UNORM_PACK32", color(4, false, &[ch(Red, Unorm, 8, 0), ch(Green, Unorm, 8, 8), ch(Blue, Unorm, 8, 16), ch(Alpha, Unorm, 8, 24)]);
    A8B8G8R8SnormPack32 = 52, "A8B8G8R8_SNORM_PACK32", color(4, false, &[ch(Red, Snorm, 8, 0), ch(Green, Snorm, 8, 8), ch(Blue, Snorm, 8, 16), ch(Alpha, Snorm, 8, 24)]);
    A8B8G8R8UscaledPack32 = 53, "A8B8G8R8_USCALED_PACK32", color(4, false, &[ch(Red, Uscaled, 8, 0), ch(Green, Uscaled, 8, 8), ch(Blue, Uscaled, 8, 16), ch(Alpha, Uscaled, 8, 24)]);
    A8B8G8R8SscaledPack32 = 54, "A8B8G8R8_SSCALED_PACK32", color(4, false, &[ch(Red, Sscaled, 8, 0), ch(Green, Sscaled, 8, 8), ch(Blue, Sscaled, 8, 16), ch(Alpha, Sscaled, 8, 24)]);
    A8B8G8R8UintPack32 = 55, "A8B8G8R8_UINT_PACK32", color(4, false, &[ch(Red, Uint, 8, 0), ch(Green, Uint, 8, 8), ch(Blue, Uint, 8, 16), ch(Alpha, Uint, 8, 24)]);
    A8B8G8R8SintPack32 = 56, "A8B8G8R8_SINT_PACK32", color(4, false, &[ch(Red, Sint, 8, 0), ch(Green, Sint, 8, 8), ch(Blue, Sint, 8, 16), ch(Alpha, Sint, 8, 24)]);
    A8B8G8R8SrgbPack32 = 57, "A8B8G8R8_SRGB_PACK32", color(4, true, &[ch(Red, Unorm, 8, 0), ch(Green, Unorm, 8, 8), ch(Blue, Unorm, 8, 16), ch(Alpha, Unorm, 8, 24)]);
    A2R10G10B10UnormPack32 = 58, "A2R10G10B10_UNORM_PACK32", color(4, false, &[ch(Blue, Unorm, 10, 0), ch(Green, Unorm, 10, 10), ch(Red, Unorm, 10, 20), ch(Alpha, Unorm, 2, 30)]);
    A2R10G10B10SnormPack32 = 59, "A2R10G10B10_SNORM_PACK32", color(4, false, &[ch(Blue, Snorm, 10, 0), ch(Green, Snorm, 10, 10), ch(Red, Snorm, 10, 20), ch(Alpha, Snorm, 2, 30)]);
    A2R10G10B10UscaledPack32 = 60, "A2R10G10B10_USCALED_PACK32", color(4, false, &[ch(Blue, Uscaled, 10, 0), ch(Green, Uscaled, 10, 10), ch(Red, Uscaled, 10, 20), ch(Alpha, Uscaled, 2, 30)]);
    A2R10G10B10SscaledPack32 = 61, "A2R10G10B10_SSCALED_PACK32", color(4, false, &[ch(Blue, Sscaled, 10, 0), ch(Green, Sscaled, 10, 10), ch(Red, Sscaled, 10, 20), ch(Alpha, Sscaled, 2, 30)]);
    A2R10G10B10UintPack32 = 62, "A2R10G10B10_UINT_PACK32", color(4, false, &[ch(Blue, Uint, 10, 0), ch(Green, Uint, 10, 10), ch(Red, Uint, 10, 20), ch(Alpha, Uint, 2, 30)]);
    A2R10G10B10SintPack32 = 63, "A2R10G10B10_SINT_PACK32", color(4, false, &[ch(Blue, Sint, 10, 0), ch(Green, Sint, 10, 10), ch(Red, Sint, 10, 20), ch(Alpha, Sint, 2, 30)]);
    A2B10G10R10UnormPack32 = 64, "A2B10G10R10_UNORM_PACK32", color(4, false, &[ch(Red, Unorm, 10, 0), ch(Green, Unorm, 10, 10), ch(Blue, Unorm, 10, 20), ch(Alpha, Unorm, 2, 30)]);
    A2B10G10R10SnormPack32 = 65, "A2B10G10R10_SNORM_PACK32", color(4, false, &[ch(Red, Snorm, 10, 0), ch(Green, Snorm, 10, 10), ch(Blue, Snorm, 10, 20), ch(Alpha, Snorm, 2, 30)]);
    A2B10G10R10UscaledPack32 = 66, "A2B10G10R10_USCALED_PACK32", color(4, false, &[ch(Red, Uscaled, 10, 0), ch(Green, Uscaled, 10, 10), ch(Blue, Uscaled, 10, 20), ch(Alpha, Uscaled, 2, 30)]);
    A2B10G10R10SscaledPack32 = 67, "A2B10G10R10_SSCALED_PACK32", color(4, false, &[ch(Red, Sscaled, 10, 0), ch(Green, Sscaled, 10, 10), ch(Blue, Sscaled, 10, 20), ch(Alpha, Sscaled, 2, 30)]);
    A2B10G10R10UintPack32 = 68, "A2B10G10R10_UINT_PACK32", color(4, false, &[ch(Red, Uint, 10, 0), ch(Green, Uint, 10, 10), ch(Blue, Uint, 10, 20), ch(Alpha, Uint, 2, 30)]);
    A2B10G10R10SintPack32 = 69, "A2B10G10R10_SINT_PACK32", color(4, false, &[ch(Red, Sint, 10, 0), ch(Green, Sint, 10, 10), ch(Blue, Sint, 10, 20), ch(Alpha, Sint, 2, 30)]);
    R16Unorm = 70, "R16_UNORM", color(2, false, &[ch(Red, Unorm, 16, 0)]);
    R16Snorm = 71, "R16_SNORM", color(2, false, &[ch(Red, Snorm, 16, 0)]);
    R16Uscaled = 72, "R16_USCALED", color(2, false, &[ch(Red, Uscaled, 16, 0)]);
    R16Sscaled = 73, "R16_SSCALED", color(2, false, &[ch(Red, Sscaled, 16, 0)]);
    R16Uint = 74, "R16_UINT", color(2, false, &[ch(Red, Uint, 16, 0)]);
    R16Sint = 75, "R16_SINT", color(2, false, &[ch(Red, Sint, 16, 0)]);
    R16Sfloat = 76, "R16_SFLOAT", color(2, false, &[ch(Red, Float, 16, 0)]);
    R16G16Unorm = 77, "R16G16_UNORM", color(4, false, &[ch(Red, Unorm, 16, 0), ch(Green, Unorm, 16, 16)]);
    R16G16Snorm = 78, "R16G16_SNORM", color(4, false, &[ch(Red, Snorm, 16, 0), ch(Green, Snorm, 16, 16)]);
    R16G16Uscaled = 79, "R16G16_USCALED", color(4, false, &[ch(Red, Uscaled, 16, 0), ch(Green, Uscaled, 16, 16)]);
    R16G16Sscaled = 80, "R16G16_SSCALED", color(4, false, &[ch(Red, Sscaled, 16, 0), ch(Green, Sscaled, 16, 16)]);
    R16G16Uint = 81, "R16G16_UINT", color(4, false, &[ch(Red, Uint, 16, 0), ch(Green, Uint, 16, 16)]);
    R16G16Sint = 82, "R16G16_SINT", color(4, false, &[ch(Red, Sint, 16, 0), ch(Green, Sint, 16, 16)]);
    R16G16Sfloat = 83, "R16G16_SFLOAT", color(4, false, &[ch(Red, Float, 16, 0), ch(Green, Float, 16, 16)]);
    R16G16B16Unorm = 84, "R16G16B16_UNORM", color(6, false, &[ch(Red, Unorm, 16, 0), ch(Green, Unorm, 16, 16), ch(Blue, Unorm, 16, 32)]);
    R16G16B16Snorm = 85, "R16G16B16_SNORM", color(6, false, &[ch(Red, Snorm, 16, 0), ch(Green, Snorm, 16, 16), ch(Blue, Snorm, 16, 32)]);
    R16G16B16Uscaled = 86, "R16G16B16_USCALED", color(6, false, &[ch(Red, Uscaled, 16, 0), ch(Green, Uscaled, 16, 16), ch(Blue, Uscaled, 16, 32)]);
    R16G16B16Sscaled = 87, "R16G16B16_SSCALED", color(6, false, &[ch(Red, Sscaled, 16, 0), ch(Green, Sscaled, 16, 16), ch(Blue, Sscaled, 16, 32)]);
    R16G16B16Uint = 88, "R16G16B16_UINT", color(6, false, &[ch(Red, Uint, 16, 0), ch(Green, Uint, 16, 16), ch(Blue, Uint, 16, 32)]);
    R16G16B16Sint = 89, "R16G16B16_SINT", color(6, false, &[ch(Red, Sint, 16, 0), ch(Green, Sint, 16, 16), ch(Blue, Sint, 16, 32)]);
    R16G16B16Sfloat = 90, "R16G16B16_SFLOAT", color(6, false, &[ch(Red, Float, 16, 0), ch(Green, Float, 16, 16), ch(Blue, Float, 16, 32)]);
    R16G16B16A16Unorm = 91, "R16G16B16A16_UNORM", color(8, false, &[ch(Red, Unorm, 16, 0), ch(Green, Unorm, 16, 16), ch(Blue, Unorm, 16, 32), ch(Alpha, Unorm, 16, 48)]);
    R16G16B16A16Snorm = 92, "R16G16B16A16_SNORM", color(8, false, &[ch(Red, Snorm, 16, 0), ch(Green, Snorm, 16, 16), ch(Blue, Snorm, 16, 32), ch(Alpha, Snorm, 16, 48)]);
    R16G16B16A16Uscaled = 93, "R16G16B16A16_USCALED", color(8, false, &[ch(Red, Uscaled, 16, 0), ch(Green, Uscaled, 16, 16), ch(Blue, Uscaled, 16, 32), ch(Alpha, Uscaled, 16, 48)]);
    R16G16B16A16Sscaled = 94, "R16G16B16A16_SSCALED", color(8, false, &[ch(Red, Sscaled, 16, 0), ch(Green, Sscaled, 16, 16), ch(Blue, Sscaled, 16, 32), ch(Alpha, Sscaled, 16, 48)]);
    R16G16B16A16Uint = 95, "R16G16B16A16_UINT", color(8, false, &[ch(Red, Uint, 16, 0), ch(Green, Uint, 16, 16), ch(Blue, Uint, 16, 32), ch(Alpha, Uint, 16, 48)]);
    R16G16B16A16Sint = 96, "R16G16B16A16_SINT", color(8, false, &[ch(Red, Sint, 16, 0), ch(Green, Sint, 16, 16), ch(Blue, Sint, 16, 32), ch(Alpha, Sint, 16, 48)]);
    R16G16B16A16Sfloat = 97, "R16G16B16A16_SFLOAT", color(8, false, &[ch(Red, Float, 16, 0), ch(Green, Float, 16, 16), ch(Blue, Float, 16, 32), ch(Alpha, Float, 16, 48)]);
    R32Uint = 98, "R32_UINT", color(4, false, &[ch(Red, Uint, 32, 0)]);
    R32Sint = 99, "R32_SINT", color(4, false, &[ch(Red, Sint, 32, 0)]);
    R32Sfloat = 100, "R32_SFLOAT", color(4, false, &[ch(Red, Float, 32, 0)]);
    R32G32Uint = 101, "R32G32_UINT", color(8, false, &[ch(Red, Uint, 32, 0), ch(Green, Uint, 32, 32)]);
    R32G32Sint = 102, "R32G32_SINT", color(8, false, &[ch(Red, Sint, 32, 0), ch(Green, Sint, 32, 32)]);
    R32G32Sfloat = 103, "R32G32_SFLOAT", color(8, false, &[ch(Red, Float, 32, 0), ch(Green, Float, 32, 32)]);
    R32G32B32Uint = 104, "R32G32B32_UINT", color(12, false, &[ch(Red, Uint, 32, 0), ch(Green, Uint, 32, 32), ch(Blue, Uint, 32, 64)]);
    R32G32B32Sint = 105, "R32G32B32_SINT", color(12, false, &[ch(Red, Sint, 32, 0), ch(Green, Sint, 32, 32), ch(Blue, Sint, 32, 64)]);
    R32G32B32Sfloat = 106, "R32G32B32_SFLOAT", color(12, false, &[ch(Red, Float, 32, 0), ch(Green, Float, 32, 32), ch(Blue, Float, 32, 64)]);
    R32G32B32A32Uint = 107, "R32G32B32A32_UINT", color(16, false, &[ch(Red, Uint, 32, 0), ch(Green, Uint, 32, 32), ch(Blue, Uint, 32, 64), ch(Alpha, Uint, 32, 96)]);
    R32G32B32A32Sint = 108, "R32G32B32A32_SINT", color(16, false, &[ch(Red, Sint, 32, 0), ch(Green, Sint, 32, 32), ch(Blue, Sint, 32, 64), ch(Alpha, Sint, 32, 96)]);
    R32G32B32A32Sfloat = 109, "R32G32B32A32_SFLOAT", color(16, false, &[ch(Red, Float, 32, 0), ch(Green, Float, 32, 32), ch(Blue, Float, 32, 64), ch(Alpha, Float, 32, 96)]);
    R64Uint = 110, "R64_UINT", color(8, false, &[ch(Red, Uint, 64, 0)]);
    R64Sint = 111, "R64_SINT", color(8, false, &[ch(Red, Sint, 64, 0)]);
    R64Sfloat = 112, "R64_SFLOAT", color(8, false, &[ch(Red, Float, 64, 0)]);
    R64G64Uint = 113, "R64G64_UINT", color(16, false, &[ch(Red, Uint, 64, 0), ch(Green, Uint, 64, 64)]);
    R64G64Sint = 114, "R64G64_SINT", color(16, false, &[ch(Red, Sint, 64, 0), ch(Green, Sint, 64, 64)]);
    R64G64Sfloat = 115, "R64G64_SFLOAT", color(16, false, &[ch(Red, Float, 64, 0), ch(Green, Float, 64, 64)]);
    R64G64B64Uint = 116, "R64G64B64_UINT", color(24, false, &[ch(Red, Uint, 64, 0), ch(Green, Uint, 64, 64), ch(Blue, Uint, 64, 128)]);
    R64G64B64Sint = 117, "R64G64B64_SINT", color(24, false, &[ch(Red, Sint, 64, 0), ch(Green, Sint, 64, 64), ch(Blue, Sint, 64, 128)]);
    R64G64B64Sfloat = 118, "R64G64B64_SFLOAT", color(24, false, &[ch(Red, Float, 64, 0), ch(Green, Float, 64, 64), ch(Blue, Float, 64, 128)]);
    R64G64B64A64Uint = 119, "R64G64B64A64_UINT", color(32, false, &[ch(Red, Uint, 64, 0), ch(Green, Uint, 64, 64), ch(Blue, Uint, 64, 128), ch(Alpha, Uint, 64, 192)]);
    R64G64B64A64Sint = 120, "R64G64B64A64_SINT", color(32, false, &[ch(Red, Sint, 64, 0), ch(Green, Sint, 64, 64), ch(Blue, Sint, 64, 128), ch(Alpha, Sint, 64, 192)]);
    R64G64B64A64Sfloat = 121, "R64G64B64A64_SFLOAT", color(32, false, &[ch(Red, Float, 64, 0), ch(Green, Float, 64, 64), ch(Blue, Float, 64, 128), ch(Alpha, Float, 64, 192)]);
    B10G11R11UfloatPack32 = 122, "B10G11R11_UFLOAT_PACK32", color(4, false, &[ch(Red, Ufloat, 11, 0), ch(Green, Ufloat, 11, 11), ch(Blue, Ufloat, 10, 22)]);
    E5B9G9R9UfloatPack32 = 123, "E5B9G9R9_UFLOAT_PACK32", packed(4, PackedKind::Ufloat9E5);
    D16Unorm = 124, "D16_UNORM", depth_stencil(2, Some(aspect(2, &[ch(Depth, Unorm, 16, 0)])), None);
    X8D24UnormPack32 = 125, "X8_D24_UNORM_PACK32", depth_stencil(4, Some(aspect(4, &[ch(Depth, Unorm, 24, 0), ch(X, Unorm, 8, 24)])), None);
    D32Sfloat = 126, "D32_SFLOAT", depth_stencil(4, Some(aspect(4, &[ch(Depth, Float, 32, 0)])), None);
    S8Uint = 127, "S8_UINT", depth_stencil(1, None, Some(aspect(1, &[ch(Stencil, Uint, 8, 0)])));
    D16UnormS8Uint = 128, "D16_UNORM_S8_UINT", depth_stencil(3, Some(aspect(2, &[ch(Depth, Unorm, 16, 0)])), Some(aspect(1, &[ch(Stencil, Uint, 8, 0)])));
    D24UnormS8Uint = 129, "D24_UNORM_S8_UINT", depth_stencil(4, Some(aspect(4, &[ch(Depth, Unorm, 24, 0)])), Some(aspect(1, &[ch(Stencil, Uint, 8, 0)])));
    D32SfloatS8Uint = 130, "D32_SFLOAT_S8_UINT", depth_stencil(8, Some(aspect(4, &[ch(Depth, Float, 32, 0)])), Some(aspect(1, &[ch(Stencil, Uint, 8, 0)])));
    BC1RgbUnormBlock = 131, "BC1_RGB_UNORM_BLOCK", block(4, 4, 8, false, Some(GridCodec::Bc1Rgb));
    BC1RgbSrgbBlock = 132, "BC1_RGB_SRGB_BLOCK", block(4, 4, 8, true, Some(GridCodec::Bc1Rgb));
    BC1RgbaUnormBlock = 133, "BC1_RGBA_UNORM_BLOCK", block(4, 4, 8, false, Some(GridCodec::Bc1));
    BC1RgbaSrgbBlock = 134, "BC1_RGBA_SRGB_BLOCK", block(4, 4, 8, true, Some(GridCodec::Bc1));
    BC2UnormBlock = 135, "BC2_UNORM_BLOCK", block(4, 4, 16, false, Some(GridCodec::Bc2));
    BC2SrgbBlock = 136, "BC2_SRGB_BLOCK", block(4, 4, 16, true, Some(GridCodec::Bc2));
    BC3UnormBlock = 137, "BC3_UNORM_BLOCK", block(4, 4, 16, false, Some(GridCodec::Bc3));
    BC3SrgbBlock = 138, "BC3_SRGB_BLOCK", block(4, 4, 16, true, Some(GridCodec::Bc3));
    BC4UnormBlock = 139, "BC4_UNORM_BLOCK", block(4, 4, 8, false, Some(GridCodec::Bc4));
    BC4SnormBlock = 140, "BC4_SNORM_BLOCK", block(4, 4, 8, false, Some(GridCodec::Bc4Snorm));
    BC5UnormBlock = 141, "BC5_UNORM_BLOCK", block(4, 4, 16, false, Some(GridCodec::Bc5));
    BC5SnormBlock = 142, "BC5_SNORM_BLOCK", block(4, 4, 16, false, Some(GridCodec::Bc5Snorm));
    BC6HUfloatBlock = 143, "BC6H_UFLOAT_BLOCK", block(4, 4, 16, false, Some(GridCodec::Bc6hUfloat));
    BC6HSfloatBlock = 144, "BC6H_SFLOAT_BLOCK", block(4, 4, 16, false, Some(GridCodec::Bc6hSfloat));
    BC7UnormBlock = 145, "BC7_UNORM_BLOCK", block(4, 4, 16, false, Some(GridCodec::Bc7));
    BC7SrgbBlock = 146, "BC7_SRGB_BLOCK", block(4, 4, 16, true, Some(GridCodec::Bc7));
    ETC2R8G8B8UnormBlock = 147, "ETC2_R8G8B8_UNORM_BLOCK", block(4, 4, 8, false, Some(GridCodec::Etc2Rgb));
    ETC2R8G8B8SrgbBlock = 148, "ETC2_R8G8B8_SRGB_BLOCK", block(4, 4, 8, true, Some(GridCodec::Etc2Rgb));
    ETC2R8G8B8A1UnormBlock = 149, "ETC2_R8G8B8A1_UNORM_BLOCK", block(4, 4, 8, false, Some(GridCodec::Etc2RgbA1));
    ETC2R8G8B8A1SrgbBlock = 150, "ETC2_R8G8B8A1_SRGB_BLOCK", block(4, 4, 8, true, Some(GridCodec::Etc2RgbA1));
    ETC2R8G8B8A8UnormBlock = 151, "ETC2_R8G8B8A8_UNORM_BLOCK", block(4, 4, 16, false, Some(GridCodec::Etc2Rgba8));
    ETC2R8G8B8A8SrgbBlock = 152, "ETC2_R8G8B8A8_SRGB_BLOCK", block(4, 4, 16, true, Some(GridCodec::Etc2Rgba8));
    EACR11UnormBlock = 153, "EAC_R11_UNORM_BLOCK", block(4, 4, 8, false, Some(GridCodec::EacR11));
    EACR11SnormBlock = 154, "EAC_R11_SNORM_BLOCK", block(4, 4, 8, false, Some(GridCodec::EacR11Snorm));
    EACR11G11UnormBlock = 155, "EAC_R11G11_UNORM_BLOCK", block(4, 4, 16, false, Some(GridCodec::EacRg11));
    EACR11G11SnormBlock = 156, "EAC_R11G11_SNORM_BLOCK", block(4, 4, 16, false, Some(GridCodec::EacRg11Snorm));
    ASTC4X4UnormBlock = 157, "ASTC_4x4_UNORM_BLOCK", block(4, 4, 16, false, Some(GridCodec::Astc));
    ASTC4X4SrgbBlock = 158, "ASTC_4x4_SRGB_BLOCK", block(4, 4, 16, true, Some(GridCodec::Astc));
    ASTC5X4UnormBlock = 159, "ASTC_5x4_UNORM_BLOCK", block(5, 4, 16, false, Some(GridCodec::Astc));
    ASTC5X4SrgbBlock = 160, "ASTC_5x4_SRGB_BLOCK", block(5, 4, 16, true, Some(GridCodec::Astc));
    ASTC5X5UnormBlock = 161, "ASTC_5x5_UNORM_BLOCK", block(5, 5, 16, false, Some(GridCodec::Astc));
    ASTC5X5SrgbBlock = 162, "ASTC_5x5_SRGB_BLOCK", block(5, 5, 16, true, Some(GridCodec::Astc));
    ASTC6X5UnormBlock = 163, "ASTC_6x5_UNORM_BLOCK", block(6, 5, 16, false, Some(GridCodec::Astc));
    ASTC6X5SrgbBlock = 164, "ASTC_6x5_SRGB_BLOCK", block(6, 5, 16, true, Some(GridCodec::Astc));
    ASTC6X6UnormBlock = 165, "ASTC_6x6_UNORM_BLOCK", block(6, 6, 16, false, Some(GridCodec::Astc));
    ASTC6X6SrgbBlock = 166, "ASTC_6x6_SRGB_BLOCK", block(6, 6, 16, true, Some(GridCodec::Astc));
    ASTC8X5UnormBlock = 167, "ASTC_8x5_UNORM_BLOCK", block(8, 5, 16, false, Some(GridCodec::Astc));
    ASTC8X5SrgbBlock = 168, "ASTC_8x5_SRGB_BLOCK", block(8, 5, 16, true, Some(GridCodec::Astc));
    ASTC8X6UnormBlock = 169, "ASTC_8x6_UNORM_BLOCK", block(8, 6, 16, false, Some(GridCodec::Astc));
    ASTC8X6SrgbBlock = 170, "ASTC_8x6_SRGB_BLOCK", block(8, 6, 16, true, Some(GridCodec::Astc));
    ASTC8X8UnormBlock = 171, "ASTC_8x8_UNORM_BLOCK", block(8, 8, 16, false, Some(GridCodec::Astc));
    ASTC8X8SrgbBlock = 172, "ASTC_8x8_SRGB_BLOCK", block(8, 8, 16, true, Some(GridCodec::Astc));
    ASTC10X5UnormBlock = 173, "ASTC_10x5_UNORM_BLOCK", block(10, 5, 16, false, Some(GridCodec::Astc));
    ASTC10X5SrgbBlock = 174, "ASTC_10x5_SRGB_BLOCK", block(10, 5, 16, true, Some(GridCodec::Astc));
    ASTC10X6UnormBlock = 175, "ASTC_10x6_UNORM_BLOCK", block(10, 6, 16, false, Some(GridCodec::Astc));
    ASTC10X6SrgbBlock = 176, "ASTC_10x6_SRGB_BLOCK", block(10, 6, 16, true, Some(GridCodec::Astc));
    ASTC10X8UnormBlock = 177, "ASTC_10x8_UNORM_BLOCK", block(10, 8, 16, false, Some(GridCodec::Astc));
    ASTC10X8SrgbBlock = 178, "ASTC_10x8_SRGB_BLOCK", block(10, 8, 16, true, Some(GridCodec::Astc));
    ASTC10X10UnormBlock = 179, "ASTC_10x10_UNORM_BLOCK", block(10, 10, 16, false, Some(GridCodec::Astc));
    ASTC10X10SrgbBlock = 180, "ASTC_10x10_SRGB_BLOCK", block(10, 10, 16, true, Some(GridCodec::Astc));
    ASTC12X10UnormBlock = 181, "ASTC_12x10_UNORM_BLOCK", block(12, 10, 16, false, Some(GridCodec::Astc));
    ASTC12X10SrgbBlock = 182, "ASTC_12x10_SRGB_BLOCK", block(12, 10, 16, true, Some(GridCodec::Astc));
    ASTC12X12UnormBlock = 183, "ASTC_12x12_UNORM_BLOCK", block(12, 12, 16, false, Some(GridCodec::Astc));
    ASTC12X12SrgbBlock = 184, "ASTC_12x12_SRGB_BLOCK", block(12, 12, 16, true, Some(GridCodec::Astc));
    PVRTC12BppUnormBlockImg = 1000054000, "PVRTC1_2BPP_UNORM_BLOCK_IMG", surface(8, 4, 8, false, SurfaceCodec::Pvrtc12Bpp);
    PVRTC14BppUnormBlockImg = 1000054001, "PVRTC1_4BPP_UNORM_BLOCK_IMG", surface(4, 4, 8, false, SurfaceCodec::Pvrtc14Bpp);
    PVRTC22BppUnormBlockImg = 1000054002, "PVRTC2_2BPP_UNORM_BLOCK_IMG", block(8, 4, 8, false, None);
    PVRTC24BppUnormBlockImg = 1000054003, "PVRTC2_4BPP_UNORM_BLOCK_IMG", block(4, 4, 8, false, None);
    PVRTC12BppSrgbBlockImg = 1000054004, "PVRTC1_2BPP_SRGB_BLOCK_IMG", surface(8, 4, 8, true, SurfaceCodec::Pvrtc12Bpp);
    PVRTC14BppSrgbBlockImg = 1000054005, "PVRTC1_4BPP_SRGB_BLOCK_IMG", surface(4, 4, 8, true, SurfaceCodec::Pvrtc14Bpp);
    PVRTC22BppSrgbBlockImg = 1000054006, "PVRTC2_2BPP_SRGB_BLOCK_IMG", block(8, 4, 8, true, None);
    PVRTC24BppSrgbBlockImg = 1000054007, "PVRTC2_4BPP_SRGB_BLOCK_IMG", block(4, 4, 8, true, None);
    ASTC4X4SfloatBlock = 1000066000, "ASTC_4x4_SFLOAT_BLOCK", block(4, 4, 16, false, Some(GridCodec::AstcSfloat));
    ASTC5X4SfloatBlock = 1000066001, "ASTC_5x4_SFLOAT_BLOCK", block(5, 4, 16, false, Some(GridCodec::AstcSfloat));
    ASTC5X5SfloatBlock = 1000066002, "ASTC_5x5_SFLOAT_BLOCK", block(5, 5, 16, false, Some(GridCodec::AstcSfloat));
    ASTC6X5SfloatBlock = 1000066003, "ASTC_6x5_SFLOAT_BLOCK", block(6, 5, 16, false, Some(GridCodec::AstcSfloat));
    ASTC6X6SfloatBlock = 1000066004, "ASTC_6x6_SFLOAT_BLOCK", block(6, 6, 16, false, Some(GridCodec::AstcSfloat));
    ASTC8X5SfloatBlock = 1000066005, "ASTC_8x5_SFLOAT_BLOCK", block(8, 5, 16, false, Some(GridCodec::AstcSfloat));
    ASTC8X6SfloatBlock = 1000066006, "ASTC_8x6_SFLOAT_BLOCK", block(8, 6, 16, false, Some(GridCodec::AstcSfloat));
    ASTC8X8SfloatBlock = 1000066007, "ASTC_8x8_SFLOAT_BLOCK", block(8, 8, 16, false, Some(GridCodec::AstcSfloat));
    ASTC10X5SfloatBlock = 1000066008, "ASTC_10x5_SFLOAT_BLOCK", block(10, 5, 16, false, Some(GridCodec::AstcSfloat));
    ASTC10X6SfloatBlock = 1000066009, "ASTC_10x6_SFLOAT_BLOCK", block(10, 6, 16, false, Some(GridCodec::AstcSfloat));
    ASTC10X8SfloatBlock = 1000066010, "ASTC_10x8_SFLOAT_BLOCK", block(10, 8, 16, false, Some(GridCodec::AstcSfloat));
    ASTC10X10SfloatBlock = 1000066011, "ASTC_10x10_SFLOAT_BLOCK", block(10, 10, 16, false, Some(GridCodec::AstcSfloat));
    ASTC12X10SfloatBlock = 1000066012, "ASTC_12x10_SFLOAT_BLOCK", block(12, 10, 16, false, Some(GridCodec::AstcSfloat));
    ASTC12X12SfloatBlock = 1000066013, "ASTC_12x12_SFLOAT_BLOCK", block(12, 12, 16, false, Some(GridCodec::AstcSfloat));
    G8B8G8R8422Unorm = 1000156000, "G8B8G8R8_422_UNORM", block(2, 1, 4, false, Some(GridCodec::Deinterleave422 { blue_first: false, bits: 8 }));
    B8G8R8G8422Unorm = 1000156001, "B8G8R8G8_422_UNORM", block(2, 1, 4, false, Some(GridCodec::Deinterleave422 { blue_first: true, bits: 8 }));
    G8B8R83Plane420Unorm = 1000156002, "G8_B8_R8_3PLANE_420_UNORM", planar(3, 2, 2, 8, 0, 1);
    G8B8R82Plane420Unorm = 1000156003, "G8_B8R8_2PLANE_420_UNORM", planar(2, 2, 2, 8, 0, 1);
    G8B8R83Plane422Unorm = 1000156004, "G8_B8_R8_3PLANE_422_UNORM", planar(3, 2, 1, 8, 0, 1);
    G8B8R82Plane422Unorm = 1000156005, "G8_B8R8_2PLANE_422_UNORM", planar(2, 2, 1, 8, 0, 1);
    G8B8R83Plane444Unorm = 1000156006, "G8_B8_R8_3PLANE_444_UNORM", planar(3, 1, 1, 8, 0, 1);
    R10X6UnormPack16 = 1000156007, "R10X6_UNORM_PACK16", color(2, false, &[ch(Red, Unorm, 10, 6), ch(X, Unorm, 6, 0)]);
    R10X6G10X6Unorm2Pack16 = 1000156008, "R10X6G10X6_UNORM_2PACK16", color(4, false, &[ch(Red, Unorm, 10, 6), ch(X, Unorm, 6, 0), ch(Green, Unorm, 10, 22), ch(X, Unorm, 6, 16)]);
    R10X6G10X6B10X6A10X6Unorm4Pack16 = 1000156009, "R10X6G10X6B10X6A10X6_UNORM_4PACK16", color(8, false, &[ch(Red, Unorm, 10, 6), ch(X, Unorm, 6, 0), ch(Green, Unorm, 10, 22), ch(X, Unorm, 6, 16), ch(Blue, Unorm, 10, 38), ch(X, Unorm, 6, 32), ch(Alpha, Unorm, 10, 54), ch(X, Unorm, 6, 48)]);
    G10X6B10X6G10X6R10X6422Unorm4Pack16 = 1000156010, "G10X6B10X6G10X6R10X6_422_UNORM_4PACK16", block(2, 1, 8, false, Some(GridCodec::Deinterleave422 { blue_first: false, bits: 10 }));
    B10X6G10X6R10X6G10X6422Unorm4Pack16 = 1000156011, "B10X6G10X6R10X6G10X6_422_UNORM_4PACK16", block(2, 1, 8, false, Some(GridCodec::Deinterleave422 { blue_first: true, bits: 10 }));
    G10X6B10X6R10X63Plane420Unorm3Pack16 = 1000156012, "G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16", planar(3, 2, 2, 10, 6, 2);
    G10X6B10X6R10X62Plane420Unorm3Pack16 = 1000156013, "G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16", planar(2, 2, 2, 10, 6, 2);
    G10X6B10X6R10X63Plane422Unorm3Pack16 = 1000156014, "G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16", planar(3, 2, 1, 10, 6, 2);
    G10X6B10X6R10X62Plane422Unorm3Pack16 = 1000156015, "G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16", planar(2, 2, 1, 10, 6, 2);
    G10X6B10X6R10X63Plane444Unorm3Pack16 = 1000156016, "G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16", planar(3, 1, 1, 10, 6, 2);
    R12X4UnormPack16 = 1000156017, "R12X4_UNORM_PACK16", color(2, false, &[ch(Red, Unorm, 12, 4), ch(X, Unorm, 4, 0)]);
    R12X4G12X4Unorm2Pack16 = 1000156018, "R12X4G12X4_UNORM_2PACK16", color(4, false, &[ch(Red, Unorm, 12, 4), ch(X, Unorm, 4, 0), ch(Green, Unorm, 12, 20), ch(X, Unorm, 4, 16)]);
    R12X4G12X4B12X4A12X4Unorm4Pack16 = 1000156019, "R12X4G12X4B12X4A12X4_UNORM_4PACK16", color(8, false, &[ch(Red, Unorm, 12, 4), ch(X, Unorm, 4, 0), ch(Green, Unorm, 12, 20), ch(X, Unorm, 4, 16), ch(Blue, Unorm, 12, 36), ch(X, Unorm, 4, 32), ch(Alpha, Unorm, 12, 52), ch(X, Unorm, 4, 48)]);
    G12X4B12X4G12X4R12X4422Unorm4Pack16 = 1000156020, "G12X4B12X4G12X4R12X4_422_UNORM_4PACK16", block(2, 1, 8, false, Some(GridCodec::Deinterleave422 { blue_first: false, bits: 12 }));
    B12X4G12X4R12X4G12X4422Unorm4Pack16 = 1000156021, "B12X4G12X4R12X4G12X4_422_UNORM_4PACK16", block(2, 1, 8, false, Some(GridCodec::Deinterleave422 { blue_first: true, bits: 12 }));
    G12X4B12X4R12X43Plane420Unorm3Pack16 = 1000156022, "G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16", planar(3, 2, 2, 12, 4, 2);
    G12X4B12X4R12X42Plane420Unorm3Pack16 = 1000156023, "G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16", planar(2, 2, 2, 12, 4, 2);
    G12X4B12X4R12X43Plane422Unorm3Pack16 = 1000156024, "G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16", planar(3, 2, 1, 12, 4, 2);
    G12X4B12X4R12X42Plane422Unorm3Pack16 = 1000156025, "G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16", planar(2, 2, 1, 12, 4, 2);
    G12X4B12X4R12X43Plane444Unorm3Pack16 = 1000156026, "G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16", planar(3, 1, 1, 12, 4, 2);
    G16B16G16R16422Unorm = 1000156027, "G16B16G16R16_422_UNORM", block(2, 1, 8, false, Some(GridCodec::Deinterleave422 { blue_first: false, bits: 16 }));
    B16G16R16G16422Unorm = 1000156028, "B16G16R16G16_422_UNORM", block(2, 1, 8, false, Some(GridCodec::Deinterleave422 { blue_first: true, bits: 16 }));
    G16B16R163Plane420Unorm = 1000156029, "G16_B16_R16_3PLANE_420_UNORM", planar(3, 2, 2, 16, 0, 2);
    G16B16R162Plane420Unorm = 1000156030, "G16_B16R16_2PLANE_420_UNORM", planar(2, 2, 2, 16, 0, 2);
    G16B16R163Plane422Unorm = 1000156031, "G16_B16_R16_3PLANE_422_UNORM", planar(3, 2, 1, 16, 0, 2);
    G16B16R162Plane422Unorm = 1000156032, "G16_B16R16_2PLANE_422_UNORM", planar(2, 2, 1, 16, 0, 2);
    G16B16R163Plane444Unorm = 1000156033, "G16_B16_R16_3PLANE_444_UNORM", planar(3, 1, 1, 16, 0, 2);
    ASTC4X4X4UnormBlockExt = 1000288000, "ASTC_4x4x4_UNORM_BLOCK_EXT", block3(4, 4, 4, 16, false, Some(VolumeCodec::Astc));
    ASTC4X4X4SrgbBlockExt = 1000288001, "ASTC_4x4x4_SRGB_BLOCK_EXT", block3(4, 4, 4, 16, true, Some(VolumeCodec::Astc));
    ASTC4X3X3UnormBlockExt = 1000288002, "ASTC_4x3x3_UNORM_BLOCK_EXT", block3(4, 3, 3, 16, false, Some(VolumeCodec::Astc));
    ASTC4X3X3SrgbBlockExt = 1000288003, "ASTC_4x3x3_SRGB_BLOCK_EXT", block3(4, 3, 3, 16, true, Some(VolumeCodec::Astc));
    ASTC4X4X3UnormBlockExt = 1000288004, "ASTC_4x4x3_UNORM_BLOCK_EXT", block3(4, 4, 3, 16, false, Some(VolumeCodec::Astc));
    ASTC4X4X3SrgbBlockExt = 1000288005, "ASTC_4x4x3_SRGB_BLOCK_EXT", block3(4, 4, 3, 16, true, Some(VolumeCodec::Astc));
    ASTC5X4X4UnormBlockExt = 1000288006, "ASTC_5x4x4_UNORM_BLOCK_EXT", block3(5, 4, 4, 16, false, Some(VolumeCodec::Astc));
    ASTC5X4X4SrgbBlockExt = 1000288007, "ASTC_5x4x4_SRGB_BLOCK_EXT", block3(5, 4, 4, 16, true, Some(VolumeCodec::Astc));
    ASTC5X5X4UnormBlockExt = 1000288008, "ASTC_5x5x4_UNORM_BLOCK_EXT", block3(5, 5, 4, 16, false, Some(VolumeCodec::Astc));
    ASTC5X5X4SrgbBlockExt = 1000288009, "ASTC_5x5x4_SRGB_BLOCK_EXT", block3(5, 5, 4, 16, true, Some(VolumeCodec::Astc));
    ASTC5X5X5UnormBlockExt = 1000288010, "ASTC_5x5x5_UNORM_BLOCK_EXT", block3(5, 5, 5, 16, false, Some(VolumeCodec::Astc));
    ASTC5X5X5SrgbBlockExt = 1000288011, "ASTC_5x5x5_SRGB_BLOCK_EXT", block3(5, 5, 5, 16, true, Some(VolumeCodec::Astc));
    ASTC6X5X5UnormBlockExt = 1000288012, "ASTC_6x5x5_UNORM_BLOCK_EXT", block3(6, 5, 5, 16, false, Some(VolumeCodec::Astc));
    ASTC6X5X5SrgbBlockExt = 1000288013, "ASTC_6x5x5_SRGB_BLOCK_EXT", block3(6, 5, 5, 16, true, Some(VolumeCodec::Astc));
    ASTC6X6X5UnormBlockExt = 1000288014, "ASTC_6x6x5_UNORM_BLOCK_EXT", block3(6, 6, 5, 16, false, Some(VolumeCodec::Astc));
    ASTC6X6X5SrgbBlockExt = 1000288015, "ASTC_6x6x5_SRGB_BLOCK_EXT", block3(6, 6, 5, 16, true, Some(VolumeCodec::Astc));
    ASTC6X6X6UnormBlockExt = 1000288016, "ASTC_6x6x6_UNORM_BLOCK_EXT", block3(6, 6, 6, 16, false, Some(VolumeCodec::Astc));
    ASTC6X6X6SrgbBlockExt = 1000288017, "ASTC_6x6x6_SRGB_BLOCK_EXT", block3(6, 6, 6, 16, true, Some(VolumeCodec::Astc));
    ASTC3X3X3UnormBlockExt = 1000288018, "ASTC_3x3x3_UNORM_BLOCK_EXT", block3(3, 3, 3, 16, false, Some(VolumeCodec::Astc));
    ASTC3X3X3SrgbBlockExt = 1000288019, "ASTC_3x3x3_SRGB_BLOCK_EXT", block3(3, 3, 3, 16, true, Some(VolumeCodec::Astc));
    ASTC4X4X4SfloatBlockExt = 1000288020, "ASTC_4x4x4_SFLOAT_BLOCK_EXT", block3(4, 4, 4, 16, false, Some(VolumeCodec::AstcSfloat));
    ASTC4X3X3SfloatBlockExt = 1000288021, "ASTC_4x3x3_SFLOAT_BLOCK_EXT", block3(4, 3, 3, 16, false, Some(VolumeCodec::AstcSfloat));
    ASTC4X4X3SfloatBlockExt = 1000288022, "ASTC_4x4x3_SFLOAT_BLOCK_EXT", block3(4, 4, 3, 16, false, Some(VolumeCodec::AstcSfloat));
    ASTC5X4X4SfloatBlockExt = 1000288023, "ASTC_5x4x4_SFLOAT_BLOCK_EXT", block3(5, 4, 4, 16, false, Some(VolumeCodec::AstcSfloat));
    ASTC5X5X4SfloatBlockExt = 1000288024, "ASTC_5x5x4_SFLOAT_BLOCK_EXT", block3(5, 5, 4, 16, false, Some(VolumeCodec::AstcSfloat));
    ASTC5X5X5SfloatBlockExt = 1000288025, "ASTC_5x5x5_SFLOAT_BLOCK_EXT", block3(5, 5, 5, 16, false, Some(VolumeCodec::AstcSfloat));
    ASTC6X5X5SfloatBlockExt = 1000288026, "ASTC_6x5x5_SFLOAT_BLOCK_EXT", block3(6, 5, 5, 16, false, Some(VolumeCodec::AstcSfloat));
    ASTC6X6X5SfloatBlockExt = 1000288027, "ASTC_6x6x5_SFLOAT_BLOCK_EXT", block3(6, 6, 5, 16, false, Some(VolumeCodec::AstcSfloat));
    ASTC6X6X6SfloatBlockExt = 1000288028, "ASTC_6x6x6_SFLOAT_BLOCK_EXT", block3(6, 6, 6, 16, false, Some(VolumeCodec::AstcSfloat));
    ASTC3X3X3SfloatBlockExt = 1000288029, "ASTC_3x3x3_SFLOAT_BLOCK_EXT", block3(3, 3, 3, 16, false, Some(VolumeCodec::AstcSfloat));
    G8B8R82Plane444Unorm = 1000330000, "G8_B8R8_2PLANE_444_UNORM", planar(2, 1, 1, 8, 0, 1);
    G10X6B10X6R10X62Plane444Unorm3Pack16 = 1000330001, "G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16", planar(2, 1, 1, 10, 6, 2);
    G12X4B12X4R12X42Plane444Unorm3Pack16 = 1000330002, "G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16", planar(2, 1, 1, 12, 4, 2);
    G16B16R162Plane444Unorm = 1000330003, "G16_B16R16_2PLANE_444_UNORM", planar(2, 1, 1, 16, 0, 2);
    A4R4G4B4UnormPack16 = 1000340000, "A4R4G4B4_UNORM_PACK16", color(2, false, &[ch(Alpha, Unorm, 4, 12), ch(Red, Unorm, 4, 8), ch(Green, Unorm, 4, 4), ch(Blue, Unorm, 4, 0)]);
    A4B4G4R4UnormPack16 = 1000340001, "A4B4G4R4_UNORM_PACK16", color(2, false, &[ch(Alpha, Unorm, 4, 12), ch(Blue, Unorm, 4, 8), ch(Green, Unorm, 4, 4), ch(Red, Unorm, 4, 0)]);
    A1B5G5R5UnormPack16Khr = 1000470000, "A1B5G5R5_UNORM_PACK16_KHR", color(2, false, &[ch(Alpha, Unorm, 1, 15), ch(Blue, Unorm, 5, 10), ch(Green, Unorm, 5, 5), ch(Red, Unorm, 5, 0)]);
    A8UnormKhr = 1000470001, "A8_UNORM_KHR", color(1, false, &[ch(Alpha, Unorm, 8, 0)]);
}

impl PixelFormat {
    pub fn block(self) -> BlockSize {
        match *self.kind() {
            FormatKind::Color(format) => BlockSize::pixel(format.element_bytes),
            FormatKind::DepthStencil(format) => BlockSize::pixel(format.element_bytes),
            FormatKind::Block(format) => format.block,
            FormatKind::Planar(format) => BlockSize::pixel(u32::from(format.channel_bytes)),
            FormatKind::Packed(format) => BlockSize::pixel(format.element_bytes),
        }
    }

    pub fn is_compressed(self) -> bool {
        matches!(self.kind(), FormatKind::Block(_))
    }

    pub fn is_srgb(self) -> bool {
        match *self.kind() {
            FormatKind::Color(format) => format.srgb,
            FormatKind::Block(format) => format.srgb,
            _ => false,
        }
    }

    pub fn is_depth(self) -> bool {
        match *self.kind() {
            FormatKind::DepthStencil(format) => format.depth.is_some(),
            _ => false,
        }
    }

    pub fn is_multiplanar(self) -> bool {
        self.plane_count().is_some()
    }

    pub fn plane_count(self) -> Option<u32> {
        match *self.kind() {
            FormatKind::Planar(format) => Some(u32::from(format.plane_count)),
            _ => None,
        }
    }

    pub fn codec(self) -> Option<BlockCodec> {
        match *self.kind() {
            FormatKind::Block(format) => format.codec,
            _ => None,
        }
    }

    pub(crate) fn packed(self) -> Option<PackedKind> {
        match *self.kind() {
            FormatKind::Packed(format) => Some(format.kind),
            _ => None,
        }
    }

    pub fn numeric_class(self) -> Option<NumericClass> {
        match *self.kind() {
            FormatKind::Color(format) => {
                format.channels.first().map(|channel| channel.kind.class())
            }
            FormatKind::Block(_) | FormatKind::Packed(_) => Some(NumericClass::Float),
            _ => None,
        }
    }

    pub fn plane_layout(self, aspect: ImageAspect) -> Option<PlaneLayout> {
        let FormatKind::Planar(format) = *self.kind() else {
            return None;
        };
        let plane = aspect.plane()?;
        if plane >= u32::from(format.plane_count) {
            return None;
        }
        let channels = if plane != 0 && format.plane_count == 2 {
            2
        } else {
            1
        };
        let (subsample_width, subsample_height) = if plane == 0 {
            (1, 1)
        } else {
            (format.subsample_width, format.subsample_height)
        };
        Some(PlaneLayout {
            element_bytes: u32::from(format.channel_bytes) * channels,
            channel_bytes: u32::from(format.channel_bytes),
            channels,
            subsample_width: u32::from(subsample_width),
            subsample_height: u32::from(subsample_height),
            channel_bits: u32::from(format.channel_bits),
            channel_shift: u32::from(format.channel_shift),
        })
    }

    pub fn combines_depth_stencil(self) -> bool {
        self.aspect_bytes(ImageAspect::Depth).is_some()
            && self.aspect_bytes(ImageAspect::Stencil).is_some()
    }

    pub fn aspect_bytes(self, aspect: ImageAspect) -> Option<u32> {
        self.element_bytes(aspect)
    }
}

fn unorm_scale(bits: u8) -> f64 {
    ((1u128 << bits) - 1) as f64
}

fn signed_scale(bits: u8) -> f64 {
    ((1u128 << (bits - 1)) - 1) as f64
}

fn sign_extend(raw: u64, bits: u8) -> i64 {
    let shift = 64 - bits;
    ((raw << shift) as i64) >> shift
}

pub(crate) fn srgb_to_linear(encoded: f32) -> f32 {
    if encoded <= 0.040_45 {
        encoded / 12.92
    } else {
        ((encoded + 0.055) / 1.055).powf(2.4)
    }
}

fn float_value(raw: u64, bits: u8) -> f64 {
    match bits {
        16 => f64::from(half_to_f32(raw as u16)),
        32 => f64::from(f32::from_bits(raw as u32)),
        64 => f64::from_bits(raw),
        _ => unreachable!("float channels hold 16, 32 or 64 bits"),
    }
}

fn ufloat_value(raw: u64, bits: u8) -> f64 {
    let mantissa_bits = u32::from(bits) - 5;
    let exponent = raw >> mantissa_bits;
    let mantissa = raw & ((1 << mantissa_bits) - 1);
    let fraction = mantissa as f64 / (1u64 << mantissa_bits) as f64;
    match exponent {
        0 => fraction * 2f64.powi(-14),
        0x1f if mantissa == 0 => f64::INFINITY,
        0x1f => f64::NAN,
        _ => (1.0 + fraction) * 2f64.powi(exponent as i32 - 15),
    }
}

pub(crate) fn half_to_f32(bits: u16) -> f32 {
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
