use crate::pixel::PixelFormat;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("pixel format {0} cannot be decoded")]
    Undecodable(PixelFormat),
    #[error(
        "{format} data is too small: need {needed} bytes for {width}x{height} rows of {pitch} bytes, got {available}"
    )]
    Truncated {
        format: PixelFormat,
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
        format: PixelFormat,
        width: u32,
        pitch: u32,
        minimum: u32,
    },
    #[error("image extent {0}x{1} is empty")]
    EmptyExtent(u32, u32),
    #[error("png encoding failure: {0}")]
    Png(String),
    #[error("exr encoding failure: {0}")]
    Exr(String),
}

pub type Result<T> = std::result::Result<T, Error>;
