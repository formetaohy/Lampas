use crate::pixel::PixelFormat;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum NumericClass {
    Float,
    Uint,
    Sint,
}

impl NumericClass {
    pub const fn code(self) -> u8 {
        match self {
            Self::Float => 0,
            Self::Uint => 1,
            Self::Sint => 2,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Float),
            1 => Some(Self::Uint),
            2 => Some(Self::Sint),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ClearValue {
    Float([f32; 4]),
    Uint([u32; 4]),
    Sint([i32; 4]),
    DepthStencil { depth: f32, stencil: u32 },
}

impl Default for ClearValue {
    fn default() -> Self {
        Self::ZERO
    }
}

const FLOAT_CLASS_FORMATS: &[PixelFormat] = &[
    PixelFormat::R8Unorm,
    PixelFormat::R8Snorm,
    PixelFormat::Rg8Unorm,
    PixelFormat::Rg8Snorm,
    PixelFormat::Rgba8Unorm,
    PixelFormat::Rgba8Snorm,
    PixelFormat::Rgba8Srgb,
    PixelFormat::Bgra8Unorm,
    PixelFormat::Bgra8Srgb,
    PixelFormat::R16Unorm,
    PixelFormat::R16Float,
    PixelFormat::Rg16Unorm,
    PixelFormat::Rg16Float,
    PixelFormat::Rgba16Unorm,
    PixelFormat::Rgba16Float,
    PixelFormat::R32Float,
    PixelFormat::Rg32Float,
    PixelFormat::Rgba32Float,
    PixelFormat::A2r10g10b10Unorm,
    PixelFormat::A2b10g10r10Unorm,
    PixelFormat::R11g11b10Float,
    PixelFormat::Bc1RgbaUnorm,
    PixelFormat::Bc1RgbaSrgb,
    PixelFormat::Bc3RgbaUnorm,
    PixelFormat::Bc3RgbaSrgb,
    PixelFormat::Bc7RgbaUnorm,
    PixelFormat::Bc7RgbaSrgb,
];

const UINT_CLASS_FORMATS: &[PixelFormat] = &[
    PixelFormat::R8Uint,
    PixelFormat::Rg8Uint,
    PixelFormat::Rgba8Uint,
    PixelFormat::R16Uint,
    PixelFormat::Rgba16Uint,
    PixelFormat::R32Uint,
    PixelFormat::Rgba32Uint,
];

const SINT_CLASS_FORMATS: &[PixelFormat] = &[
    PixelFormat::R8Sint,
    PixelFormat::Rg8Sint,
    PixelFormat::Rgba8Sint,
    PixelFormat::R32Sint,
];

impl PixelFormat {
    pub fn numeric_class(self) -> Option<NumericClass> {
        if FLOAT_CLASS_FORMATS.contains(&self) {
            return Some(NumericClass::Float);
        }
        if UINT_CLASS_FORMATS.contains(&self) {
            return Some(NumericClass::Uint);
        }
        if SINT_CLASS_FORMATS.contains(&self) {
            return Some(NumericClass::Sint);
        }
        None
    }
}

impl ClearValue {
    pub const ZERO: Self = Self::Float([0.0, 0.0, 0.0, 0.0]);

    pub fn color(self) -> Option<[f64; 4]> {
        match self {
            Self::Float(value) => Some([
                f64::from(value[0]),
                f64::from(value[1]),
                f64::from(value[2]),
                f64::from(value[3]),
            ]),
            Self::Uint(value) => Some([
                f64::from(value[0]),
                f64::from(value[1]),
                f64::from(value[2]),
                f64::from(value[3]),
            ]),
            Self::Sint(value) => Some([
                f64::from(value[0]),
                f64::from(value[1]),
                f64::from(value[2]),
                f64::from(value[3]),
            ]),
            Self::DepthStencil { .. } => None,
        }
    }

    pub fn depth(self) -> Option<f32> {
        match self {
            Self::DepthStencil { depth, .. } => Some(depth),
            _ => None,
        }
    }

    pub fn stencil(self) -> Option<u32> {
        match self {
            Self::DepthStencil { stencil, .. } => Some(stencil),
            _ => None,
        }
    }

    pub fn summary(self) -> String {
        match self {
            Self::Float(value) => format!(
                "({:.4}, {:.4}, {:.4}, {:.4})",
                value[0], value[1], value[2], value[3]
            ),
            Self::Uint(value) => {
                format!("({}, {}, {}, {})", value[0], value[1], value[2], value[3])
            }
            Self::Sint(value) => {
                format!("({}, {}, {}, {})", value[0], value[1], value[2], value[3])
            }
            Self::DepthStencil { depth, stencil } => format!("depth {depth:.4} stencil {stencil}"),
        }
    }
}
