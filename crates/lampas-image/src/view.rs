use crate::error::{Error, Result};
use crate::format::PixelFormat;
use crate::pixel::{self, AspectLayout, ImageAspect};

#[derive(Clone, Debug)]
pub struct RgbaImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct FloatImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<f32>,
}

impl RgbaImage {
    pub fn to_rgba32f(&self) -> FloatImage {
        FloatImage {
            width: self.width,
            height: self.height,
            pixels: self
                .pixels
                .iter()
                .map(|value| f32::from(*value) / 255.0)
                .collect(),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct ImageView<'a> {
    format: PixelFormat,
    aspect: ImageAspect,
    extent: [u32; 3],
    layout: AspectLayout,
    row_pitch: u32,
    data: &'a [u8],
}

impl<'a> ImageView<'a> {
    pub fn new(
        format: PixelFormat,
        aspect: ImageAspect,
        extent: [u32; 3],
        row_pitch: u32,
        data: &'a [u8],
    ) -> Result<Self> {
        if extent[0] == 0 || extent[1] == 0 || extent[2] == 0 {
            return Err(Error::EmptyExtent(extent[0], extent[1]));
        }
        let layout = format.aspect_layout(aspect).ok_or(Error::MissingAspect {
            format: format.name(),
            aspect: aspect.name(),
        })?;
        let row_bytes = layout.row_bytes(extent);
        if row_pitch < row_bytes {
            return Err(Error::RowPitch {
                format: format.name(),
                width: extent[0],
                pitch: row_pitch,
                minimum: row_bytes,
            });
        }
        let rows = layout.element_rows(extent);
        let needed = u64::from(row_pitch)
            .saturating_mul(u64::from(rows.saturating_sub(1)))
            .saturating_add(u64::from(row_bytes));
        let available = data.len() as u64;
        if available < needed {
            return Err(Error::Truncated {
                format: format.name(),
                width: extent[0],
                height: extent[1],
                pitch: row_pitch,
                needed,
                available,
            });
        }
        Ok(Self {
            format,
            aspect,
            extent,
            layout,
            row_pitch,
            data,
        })
    }

    pub const fn format(&self) -> PixelFormat {
        self.format
    }

    pub const fn aspect(&self) -> ImageAspect {
        self.aspect
    }

    pub const fn extent(&self) -> [u32; 3] {
        self.extent
    }

    pub const fn row_pitch(&self) -> u32 {
        self.row_pitch
    }

    pub const fn layout(&self) -> AspectLayout {
        self.layout
    }

    pub fn row_bytes(&self) -> u32 {
        self.layout.row_bytes(self.extent)
    }

    pub fn planes(&self) -> u32 {
        self.extent[2]
    }

    pub fn plane_bytes(&self) -> u64 {
        u64::from(self.layout.element_rows(self.extent)).saturating_mul(u64::from(self.row_pitch))
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    pub fn plane(&self, index: u32) -> Result<Self> {
        let depth = self.extent[2];
        if index >= depth {
            return Err(Error::OutOfDepth { index, depth });
        }
        let stride = usize::try_from(self.plane_bytes()).unwrap_or(usize::MAX);
        let start = stride.saturating_mul(index as usize);
        let end = start.saturating_add(stride);
        let data = self.data.get(start..end).ok_or(Error::Truncated {
            format: self.format.name(),
            width: self.extent[0],
            height: self.extent[1],
            pitch: self.row_pitch,
            needed: end as u64,
            available: self.data.len() as u64,
        })?;
        Ok(Self {
            extent: [self.extent[0], self.extent[1], 1],
            data,
            ..*self
        })
    }

    pub fn tight_bytes(&self) -> Vec<u8> {
        let row_bytes = self.row_bytes() as usize;
        let rows = self.layout.element_rows(self.extent) as usize;
        let stride = self.row_pitch as usize;
        let mut bytes = Vec::with_capacity(row_bytes.saturating_mul(rows));
        for row in self.data.chunks(stride).take(rows) {
            bytes.extend_from_slice(row.get(..row_bytes).unwrap_or(row));
        }
        bytes
    }

    pub fn to_rgba8(&self) -> Result<RgbaImage> {
        pixel::decode_rgba8(
            self.format,
            self.aspect,
            self.data,
            self.extent,
            self.row_pitch,
        )
    }

    pub fn to_rgba32f(&self) -> Result<FloatImage> {
        pixel::decode_rgba32f(
            self.format,
            self.aspect,
            self.data,
            self.extent,
            self.row_pitch,
        )
    }

    pub fn texel_rgba8(&self, local: [u32; 2]) -> Result<[u8; 4]> {
        let image = self.to_rgba8()?;
        let offset = texel_offset(image.width, image.height, local)?;
        let mut pixel = [0u8; 4];
        pixel.copy_from_slice(&image.pixels[offset..offset + 4]);
        Ok(pixel)
    }

    pub fn texel_rgba32f(&self, local: [u32; 2]) -> Result<[f32; 4]> {
        let image = self.to_rgba32f()?;
        let offset = texel_offset(image.width, image.height, local)?;
        let mut pixel = [0.0f32; 4];
        pixel.copy_from_slice(&image.pixels[offset..offset + 4]);
        Ok(pixel)
    }
}

fn texel_offset(width: u32, height: u32, local: [u32; 2]) -> Result<usize> {
    if local[0] >= width || local[1] >= height {
        return Err(Error::OutsideWindow {
            x: local[0],
            y: local[1],
            width,
            height,
        });
    }
    Ok(((local[1] * width + local[0]) * 4) as usize)
}
