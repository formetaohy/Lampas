use lampas_image::{ImageAspect, PixelFormat};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("volume extent {0}x{1}x{2} is empty")]
    EmptyExtent(u32, u32, u32),
    #[error("{format} carries no {aspect} aspect to slice")]
    MissingAspect {
        format: &'static str,
        aspect: &'static str,
    },
    #[error(
        "{format} slices need a {block_width}x{block_height} block aligned extent but the volume is {width}x{height}"
    )]
    UnalignedBlock {
        format: &'static str,
        width: u32,
        height: u32,
        block_width: u32,
        block_height: u32,
    },
    #[error("{format} rows need {needed} bytes but the captured row pitch is {pitch}")]
    RowPitch {
        format: &'static str,
        needed: u32,
        pitch: u32,
    },
    #[error("{format} slice {slice} needs {needed} bytes but only {available} were captured")]
    Truncated {
        format: &'static str,
        slice: u32,
        needed: u64,
        available: u64,
    },
    #[error("slice {slice} is outside the {depth} slices of the volume")]
    OutOfDepth { slice: u32, depth: u32 },
    #[error("a depth slice was requested but the image holds {depth} of them")]
    NotVolumetric { depth: u32 },
    #[error("a depth slice was requested but the content is not an image")]
    NotImage,
}

pub struct Slice {
    pub bytes: Vec<u8>,
    pub width: u32,
    pub height: u32,
    pub row_pitch: u32,
}

pub struct Volume<'a> {
    format: PixelFormat,
    width: u32,
    height: u32,
    depth: u32,
    row_bytes: u32,
    rows: u32,
    stride: u32,
    data: &'a [u8],
}

impl<'a> Volume<'a> {
    pub fn new(
        format: PixelFormat,
        aspect: ImageAspect,
        extent: [u32; 3],
        row_pitch: u32,
        data: &'a [u8],
    ) -> Result<Self, Error> {
        let [width, height, depth] = extent;
        if width == 0 || height == 0 || depth == 0 {
            return Err(Error::EmptyExtent(width, height, depth));
        }
        let row_bytes = format
            .aspect_layout(aspect)
            .map(|layout| layout.metrics([width, height, 1]).row_bytes)
            .ok_or(Error::MissingAspect {
                format: format.name(),
                aspect: aspect.name(),
            })?;
        if row_pitch < row_bytes {
            return Err(Error::RowPitch {
                format: format.name(),
                needed: row_bytes,
                pitch: row_pitch,
            });
        }
        let block = format.block();
        let block_compressed = aspect == ImageAspect::Color && format.is_compressed();
        if block_compressed
            && !(width.is_multiple_of(block.width) && height.is_multiple_of(block.height))
        {
            return Err(Error::UnalignedBlock {
                format: format.name(),
                width,
                height,
                block_width: block.width,
                block_height: block.height,
            });
        }
        let rows = if block_compressed {
            height.div_ceil(block.height)
        } else {
            height
        };
        Ok(Self {
            format,
            width,
            height,
            depth,
            row_bytes,
            rows,
            stride: row_pitch,
            data,
        })
    }

    pub fn slice(&self, index: u32) -> Result<Slice, Error> {
        if index >= self.depth {
            return Err(Error::OutOfDepth {
                slice: index,
                depth: self.depth,
            });
        }
        let stride = u64::from(self.stride);
        let rows = u64::from(self.rows);
        let row_bytes = u64::from(self.row_bytes);
        let start = u64::from(index).saturating_mul(rows).saturating_mul(stride);
        let needed = start
            .saturating_add(rows.saturating_sub(1).saturating_mul(stride))
            .saturating_add(row_bytes);
        let available = self.data.len() as u64;
        if available < needed {
            return Err(Error::Truncated {
                format: self.format.name(),
                slice: index,
                needed,
                available,
            });
        }
        let mut bytes = Vec::with_capacity((rows * row_bytes) as usize);
        for row in 0..rows {
            let offset = (start + row * stride) as usize;
            bytes.extend_from_slice(&self.data[offset..offset + row_bytes as usize]);
        }
        Ok(Slice {
            bytes,
            width: self.width,
            height: self.height,
            row_pitch: self.row_bytes,
        })
    }
}
