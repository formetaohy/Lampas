use std::io::Cursor;

use exr::prelude::{Image, SpecificChannels, Vec2, WritableImage};

use crate::error::{Error, Result};
use crate::pixel::{PixelFormat, validate_extent};

pub fn encode_png(width: u32, height: u32, rgba8: &[u8]) -> Result<Vec<u8>> {
    validate_extent(width, height)?;
    let format = PixelFormat::Rgba8Unorm;
    let pitch = format.row_pitch(width);
    let needed = u64::from(pitch).saturating_mul(u64::from(height));
    let available = rgba8.len() as u64;
    if available < needed {
        return Err(Error::Truncated {
            format,
            width,
            height,
            pitch,
            needed,
            available,
        });
    }

    let required = usize::try_from(needed).expect("required bytes fit the provided buffer");
    let mut bytes = Vec::new();
    let mut encoder = png::Encoder::new(&mut bytes, width, height);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    let mut writer = encoder.write_header().map_err(png_error)?;
    writer
        .write_image_data(&rgba8[..required])
        .map_err(png_error)?;
    writer.finish().map_err(png_error)?;

    Ok(bytes)
}

pub fn encode_exr(width: u32, height: u32, rgba32f: &[f32]) -> Result<Vec<u8>> {
    validate_extent(width, height)?;
    let format = PixelFormat::Rgba32Float;
    let pitch = format.row_pitch(width);
    let needed = u64::from(pitch).saturating_mul(u64::from(height));
    let available = (rgba32f.len() as u64).saturating_mul(4);
    if available < needed {
        return Err(Error::Truncated {
            format,
            width,
            height,
            pitch,
            needed,
            available,
        });
    }

    let columns = width as usize;
    let row = columns * 4;
    let pixels = |Vec2(x, y): Vec2<usize>| {
        let start = y * row + x * 4;
        (
            rgba32f[start],
            rgba32f[start + 1],
            rgba32f[start + 2],
            rgba32f[start + 3],
        )
    };
    let channels = SpecificChannels::rgba(pixels);
    let image = Image::from_channels((columns, height as usize), channels);
    let mut bytes = Vec::new();
    image
        .write()
        .to_buffered(Cursor::new(&mut bytes))
        .map_err(exr_error)?;

    Ok(bytes)
}

fn png_error(error: png::EncodingError) -> Error {
    Error::Png(error.to_string())
}

fn exr_error(error: exr::error::Error) -> Error {
    Error::Exr(error.to_string())
}
