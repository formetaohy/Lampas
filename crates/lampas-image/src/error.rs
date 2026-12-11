#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{format} has no {aspect} aspect to decode")]
    MissingAspect {
        format: &'static str,
        aspect: &'static str,
    },
    #[error("{format} is a compressed format that lampas has no block decoder for")]
    MissingDecoder { format: &'static str },
    #[error(
        "{format} data is too small: need {needed} bytes for {width}x{height} rows of {pitch} bytes, got {available}"
    )]
    Truncated {
        format: &'static str,
        width: u32,
        height: u32,
        pitch: u32,
        needed: u64,
        available: u64,
    },
    #[error(
        "image row pitch {pitch} is smaller than the {minimum} bytes of a {width} wide row of {format}"
    )]
    RowPitch {
        format: &'static str,
        width: u32,
        pitch: u32,
        minimum: u32,
    },
    #[error("image extent {0}x{1} is empty")]
    EmptyExtent(u32, u32),
    #[error("image extent {width}x{height}x{depth} exceeds the supported decoded size")]
    ExtentTooLarge { width: u32, height: u32, depth: u32 },
    #[error("{format} requires power of two dimensions, got {width}x{height}")]
    NonPowerOfTwo {
        format: &'static str,
        width: u32,
        height: u32,
    },
    #[error("image holds {depth} depth plane(s), so plane {index} does not exist")]
    OutOfDepth { index: u32, depth: u32 },
    #[error("texel {x},{y} lies outside the {width}x{height} decoded window")]
    OutsideWindow {
        x: u32,
        y: u32,
        width: u32,
        height: u32,
    },
    #[error("ycbcr conversion value {value} is not modeled")]
    UnsupportedYcbcr { value: u32 },
    #[error("png: {0}")]
    Png(String),
    #[error("exr: {0}")]
    Exr(String),
}

pub type Result<T> = std::result::Result<T, Error>;
