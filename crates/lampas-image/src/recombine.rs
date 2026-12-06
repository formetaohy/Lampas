use crate::error::{Error, Result};
use crate::pixel::{ImageAspect, PixelFormat};

const RED_LUMA: f32 = 0.2126;
const BLUE_LUMA: f32 = 0.0722;
const KR_KB_DENOMINATOR: f32 = 1.0 - RED_LUMA - BLUE_LUMA;

pub struct Planes<'a> {
    pub format: PixelFormat,
    pub luma: &'a [u8],
    pub luma_pitch: u32,
    pub chroma_blue: &'a [u8],
    pub chroma_red: &'a [u8],
    pub chroma_pitch: u32,
    pub width: u32,
    pub height: u32,
}

pub fn recombine(planes: &Planes<'_>) -> Result<Vec<u8>> {
    let Planes {
        format,
        luma,
        luma_pitch,
        chroma_blue,
        chroma_red,
        chroma_pitch,
        width,
        height,
    } = *planes;
    if width == 0 || height == 0 {
        return Err(Error::EmptyExtent(width, height));
    }
    let luma_layout = format
        .aspect_layout(ImageAspect::Plane0)
        .ok_or(Error::MissingAspect {
            format: format.name(),
            aspect: "plane 0",
        })?;
    let chroma_layout = format
        .aspect_layout(ImageAspect::Plane1)
        .ok_or(Error::MissingAspect {
            format: format.name(),
            aspect: "plane 1",
        })?;
    let interleaved = format.plane_count() == Some(2);
    let luma_extent = luma_layout.extent([width, height, 1]);
    let chroma_extent = chroma_layout.extent([width, height, 1]);
    let chroma_width = chroma_extent[0];
    let chroma_height = chroma_extent[1];
    let luma_row = luma_layout.row_pitch(luma_extent[0]);
    let chroma_row = chroma_layout.row_pitch(chroma_extent[0]);
    let luma_pitch = luma_pitch.max(luma_row);
    let chroma_pitch = chroma_pitch.max(chroma_row);
    if available_rows(luma, luma_pitch) < luma_extent[1] {
        return Err(Error::Truncated {
            format: format.name(),
            width,
            height,
            pitch: luma_pitch,
            needed: u64::from(luma_pitch).saturating_mul(u64::from(luma_extent[1])),
            available: luma.len() as u64,
        });
    }
    if available_rows(chroma_blue, chroma_pitch) < chroma_height {
        return Err(Error::Truncated {
            format: format.name(),
            width: chroma_width,
            height: chroma_height,
            pitch: chroma_pitch,
            needed: u64::from(chroma_pitch).saturating_mul(u64::from(chroma_height)),
            available: chroma_blue.len() as u64,
        });
    }
    if !interleaved && available_rows(chroma_red, chroma_pitch) < chroma_height {
        return Err(Error::Truncated {
            format: format.name(),
            width: chroma_width,
            height: chroma_height,
            pitch: chroma_pitch,
            needed: u64::from(chroma_pitch).saturating_mul(u64::from(chroma_height)),
            available: chroma_red.len() as u64,
        });
    }
    let luma_step = luma_layout.element_bytes as usize;
    let chroma_step = chroma_layout.element_bytes as usize;
    let component_step = chroma_layout
        .plane
        .map_or(chroma_layout.element_bytes, |plane| plane.channel_bytes)
        as usize;
    let mut rgba = vec![0u8; width as usize * height as usize * 4];
    for y in 0..height {
        let luma_base = y as usize * luma_pitch as usize;
        let chroma_y = (y / chroma_layout.subsample_height.max(1)) as usize;
        let chroma_base = chroma_y * chroma_pitch as usize;
        for x in 0..width {
            let chroma_x = (x / chroma_layout.subsample_width.max(1)) as usize;
            let luma_offset = luma_base + x as usize * luma_step;
            let chroma_offset = chroma_base + chroma_x * chroma_step;
            let luma_value = luma_layout
                .plane
                .map(|plane| plane.channel(luma, luma_offset))
                .unwrap_or(0.0);
            let blue = plane_channel(chroma_layout, chroma_blue, chroma_offset);
            let red = if interleaved {
                plane_channel(chroma_layout, chroma_blue, chroma_offset + component_step)
            } else {
                plane_channel(chroma_layout, chroma_red, chroma_offset)
            };
            let colour = to_rgb(luma_value, blue, red);
            let target = (y as usize * width as usize + x as usize) * 4;
            rgba[target] = colour[0];
            rgba[target + 1] = colour[1];
            rgba[target + 2] = colour[2];
            rgba[target + 3] = 255;
        }
    }
    Ok(rgba)
}

fn plane_channel(layout: crate::pixel::AspectLayout, bytes: &[u8], offset: usize) -> f32 {
    layout
        .plane
        .map(|plane| plane.channel(bytes, offset))
        .unwrap_or(0.0)
}

fn to_rgb(luma: f32, blue_difference: f32, red_difference: f32) -> [u8; 3] {
    let blue = blue_difference - 0.5;
    let red = red_difference - 0.5;
    let green = (luma - RED_LUMA * red - BLUE_LUMA * blue) / KR_KB_DENOMINATOR;
    [
        to_unorm8(luma + red),
        to_unorm8(green),
        to_unorm8(luma + blue),
    ]
}

fn to_unorm8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn available_rows(data: &[u8], pitch: u32) -> u32 {
    if pitch == 0 {
        return 0;
    }
    (data.len() as u64 / u64::from(pitch)) as u32
}
