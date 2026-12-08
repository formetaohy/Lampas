use crate::error::{Error, Result};
use crate::view::{FloatImage, ImageView};

pub const MODEL_RGB_IDENTITY: u32 = 0;
pub const MODEL_YCBCR_IDENTITY: u32 = 1;
pub const MODEL_709: u32 = 2;
pub const MODEL_601: u32 = 3;
pub const MODEL_2020: u32 = 4;
pub const RANGE_FULL: u32 = 0;
pub const RANGE_NARROW: u32 = 1;

const CHROMA_CENTER: f32 = 128.0 / 255.0;

#[derive(Clone, Copy, Debug)]
pub struct Ycbcr {
    pub model: u32,
    pub range: u32,
}

impl Default for Ycbcr {
    fn default() -> Self {
        Self {
            model: MODEL_709,
            range: RANGE_NARROW,
        }
    }
}

pub fn recombine(
    luma: &ImageView<'_>,
    chroma_blue: &ImageView<'_>,
    chroma_red: &ImageView<'_>,
    conversion: Ycbcr,
) -> Result<FloatImage> {
    let [width, height, _] = luma.extent();
    if width == 0 || height == 0 {
        return Err(Error::EmptyExtent(width, height));
    }
    let luma_layout = luma.layout();
    let chroma_layout = chroma_blue.layout();
    let luma_plane = luma_layout.plane.ok_or(Error::MissingAspect {
        format: luma.format().name(),
        aspect: "plane 0",
    })?;
    let chroma_plane = chroma_layout.plane.ok_or(Error::MissingAspect {
        format: chroma_blue.format().name(),
        aspect: "plane 1",
    })?;
    let interleaved = chroma_plane.channels == 2;
    let component = chroma_plane.channel_bytes as usize;
    let luma_step = luma_layout.element_bytes as usize;
    let chroma_step = chroma_layout.element_bytes as usize;
    let luma_stride = luma.row_pitch() as usize;
    let chroma_stride = chroma_blue.row_pitch() as usize;
    let subsample_width = chroma_layout.subsample_width.max(1);
    let subsample_height = chroma_layout.subsample_height.max(1);
    let [chroma_width, chroma_height, _] = chroma_blue.extent();
    let luma_data = luma.data();
    let blue_data = chroma_blue.data();
    let red_step = if interleaved { component } else { 0 };
    let red_data = if interleaved {
        chroma_blue.data()
    } else {
        chroma_red.data()
    };
    let red_stride = if interleaved {
        chroma_stride
    } else {
        chroma_red.row_pitch() as usize
    };
    let mut pixels = vec![0f32; width as usize * height as usize * 4];
    for y in 0..height {
        let chroma_y =
            ((y / subsample_height) as usize).min(chroma_height.saturating_sub(1) as usize);
        let luma_base = y as usize * luma_stride;
        let chroma_base = chroma_y * chroma_stride;
        let red_base = chroma_y * red_stride;
        for x in 0..width {
            let chroma_x =
                ((x / subsample_width) as usize).min(chroma_width.saturating_sub(1) as usize);
            let luma_offset = luma_base + x as usize * luma_step;
            let chroma_offset = chroma_base + chroma_x * chroma_step;
            let luma_value = luma_plane.channel(luma_data, luma_offset);
            let blue_value = chroma_plane.channel(blue_data, chroma_offset);
            let red_value =
                chroma_plane.channel(red_data, red_base + chroma_x * chroma_step + red_step);
            let colour = to_rgb(luma_value, blue_value, red_value, conversion)?;
            let target = (y as usize * width as usize + x as usize) * 4;
            pixels[target] = colour[0];
            pixels[target + 1] = colour[1];
            pixels[target + 2] = colour[2];
            pixels[target + 3] = 1.0;
        }
    }
    Ok(FloatImage {
        width,
        height,
        pixels,
    })
}

fn to_rgb(luma: f32, blue: f32, red: f32, conversion: Ycbcr) -> Result<[f32; 3]> {
    if matches!(conversion.model, MODEL_RGB_IDENTITY | MODEL_YCBCR_IDENTITY) {
        return Ok([red, luma, blue]);
    }
    let (luma_scale, luma_offset, chroma_scale) = match conversion.range {
        RANGE_FULL => (1.0, 0.0, 1.0),
        RANGE_NARROW => (255.0 / 219.0, 16.0 / 255.0, 255.0 / 224.0),
        range => {
            return Err(Error::UnsupportedYcbcr { value: range });
        }
    };
    let luma = (luma - luma_offset) * luma_scale;
    let blue = (blue - CHROMA_CENTER) * chroma_scale;
    let red = (red - CHROMA_CENTER) * chroma_scale;
    let (red_luma, blue_luma) = match conversion.model {
        MODEL_709 => (0.2126, 0.0722),
        MODEL_601 => (0.299, 0.114),
        MODEL_2020 => (0.2627, 0.0593),
        model => {
            return Err(Error::UnsupportedYcbcr { value: model });
        }
    };
    let green_luma = 1.0 - red_luma - blue_luma;
    let red = luma + 2.0 * (1.0 - red_luma) * red;
    let blue = luma + 2.0 * (1.0 - blue_luma) * blue;
    let green = (luma - red_luma * red - blue_luma * blue) / green_luma;
    Ok([red, green, blue])
}
