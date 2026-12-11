use crate::block;
use crate::error::{Error, Result};
use crate::format::{Channel, PixelFormat};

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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct SubresourceGeometry {
    pub copy_extent: [u32; 3],
    pub row_bytes: u32,
    pub rows: u32,
    pub slices: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct AspectLayout {
    pub subsample_width: u32,
    pub subsample_height: u32,
    pub element_bytes: u32,
    pub element_depth: u32,
    pub grid_minimum: u32,
    pub plane: Option<PlaneLayout>,
}

impl SubresourceGeometry {
    pub fn bytes(self) -> u64 {
        u64::from(self.row_bytes)
            .saturating_mul(u64::from(self.rows))
            .saturating_mul(u64::from(self.slices))
    }
}

impl BlockSize {
    pub(crate) const fn pixel(bytes: u32) -> Self {
        Self {
            width: 1,
            height: 1,
            depth: 1,
            bytes,
        }
    }
}

impl PlaneLayout {
    pub fn extent(self, extent: [u32; 3]) -> [u32; 3] {
        [
            extent[0].div_ceil(self.subsample_width),
            extent[1].div_ceil(self.subsample_height),
            extent[2],
        ]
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
        let mask = (1u32 << self.channel_bits) - 1;
        let value = (u32::from(raw) >> self.channel_shift) & mask;
        value as f32 / mask as f32
    }
}

impl AspectLayout {
    pub fn of(format: PixelFormat, aspect: ImageAspect) -> Option<Self> {
        if let Some(plane) = format.plane_layout(aspect) {
            return Some(Self {
                subsample_width: plane.subsample_width,
                subsample_height: plane.subsample_height,
                element_bytes: plane.element_bytes,
                element_depth: 1,
                grid_minimum: 0,
                plane: Some(plane),
            });
        }
        let element_bytes = format.element_bytes(aspect)?;
        let block = format.block();
        let compressed = aspect == ImageAspect::Color && format.is_compressed();
        let surface = matches!(format.codec(), Some(crate::block::BlockCodec::Surface(_)));
        Some(Self {
            subsample_width: if compressed { block.width } else { 1 },
            subsample_height: if compressed { block.height } else { 1 },
            element_bytes,
            element_depth: block.depth,
            grid_minimum: if compressed && surface { 2 } else { 0 },
            plane: None,
        })
    }

    pub fn extent(self, extent: [u32; 3]) -> [u32; 3] {
        [
            extent[0]
                .div_ceil(self.subsample_width)
                .max(self.grid_minimum),
            extent[1]
                .div_ceil(self.subsample_height)
                .max(self.grid_minimum),
            extent[2].div_ceil(self.element_depth),
        ]
    }

    pub fn size_of_extent(self, pixel_extent: [u32; 3], mip_levels: u32, array_layers: u32) -> u64 {
        let mut level_bytes: u64 = 0;
        for mip in 0..mip_levels {
            let extent = self.extent(mip_extent(pixel_extent, mip));
            level_bytes = level_bytes.saturating_add(
                u64::from(extent[0])
                    .saturating_mul(u64::from(extent[1]))
                    .saturating_mul(u64::from(extent[2]))
                    .saturating_mul(u64::from(self.element_bytes)),
            );
        }
        level_bytes.saturating_mul(u64::from(array_layers))
    }

    pub fn row_bytes(self, pixel_extent: [u32; 3]) -> u32 {
        self.extent(pixel_extent)[0].saturating_mul(self.element_bytes)
    }

    pub fn element_rows(self, pixel_extent: [u32; 3]) -> u32 {
        self.extent(pixel_extent)[1]
    }

    pub fn surface_bytes(self, pixel_extent: [u32; 3], row_pitch: u32) -> u64 {
        let element = self.extent(pixel_extent);
        let row_bytes = u64::from(element[0].saturating_mul(self.element_bytes));
        let rows = u64::from(element[1]);
        let slices = u64::from(element[2]);
        u64::from(row_pitch)
            .saturating_mul(rows)
            .saturating_mul(slices.saturating_sub(1))
            .saturating_add(
                u64::from(row_pitch)
                    .saturating_mul(rows.saturating_sub(1))
                    .saturating_add(row_bytes),
            )
    }

    pub fn validate_surface(
        self,
        format: PixelFormat,
        pixel_extent: [u32; 3],
        row_pitch: u32,
        data: &[u8],
    ) -> Result<()> {
        if pixel_extent[0] == 0 || pixel_extent[1] == 0 || pixel_extent[2] == 0 {
            return Err(Error::EmptyExtent(pixel_extent[0], pixel_extent[1]));
        }
        let row_bytes = self.row_bytes(pixel_extent);
        if row_pitch < row_bytes {
            return Err(Error::RowPitch {
                format: format.name(),
                width: pixel_extent[0],
                pitch: row_pitch,
                minimum: row_bytes,
            });
        }
        let needed = self.surface_bytes(pixel_extent, row_pitch);
        let available = data.len() as u64;
        if available < needed {
            return Err(Error::Truncated {
                format: format.name(),
                width: pixel_extent[0],
                height: pixel_extent[1],
                pitch: row_pitch,
                needed,
                available,
            });
        }
        Ok(())
    }

    pub fn geometry(self, pixel_extent: [u32; 3], mip_level: u32) -> SubresourceGeometry {
        let extent = mip_extent(pixel_extent, mip_level);
        let element = self.extent(extent);
        let copy = if self.plane.is_some() {
            element
        } else {
            extent
        };
        SubresourceGeometry {
            copy_extent: copy,
            row_bytes: element[0].saturating_mul(self.element_bytes),
            rows: element[1],
            slices: element[2],
        }
    }

    pub fn plane(self) -> Option<PlaneLayout> {
        self.plane
    }
}

impl PixelFormat {
    pub fn from_vulkan_raw(format: u32) -> Option<Self> {
        Self::from_vulkan_code(format)
    }

    pub fn aspect_layout(self, aspect: ImageAspect) -> Option<AspectLayout> {
        AspectLayout::of(self, aspect)
    }
}

impl std::fmt::Display for PixelFormat {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.name())
    }
}

impl std::fmt::Debug for PixelFormat {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(self.bare_name())
    }
}

pub(crate) fn decode_rgba32f(
    format: PixelFormat,
    aspect: ImageAspect,
    data: &[u8],
    extent: [u32; 3],
    row_pitch: u32,
) -> Result<crate::view::FloatImage> {
    if aspect == ImageAspect::Color && format.is_compressed() {
        let pixels = match format.codec() {
            Some(crate::block::BlockCodec::Surface(_)) => {
                block::decode_surface(format, data, extent[0], extent[1])?
            }
            Some(crate::block::BlockCodec::Grid(_)) | Some(crate::block::BlockCodec::Volume(_)) => {
                block::decode_grid(format, data, extent, row_pitch)?
            }
            None => {
                return Err(Error::MissingDecoder {
                    format: format.name(),
                });
            }
        };
        return Ok(crate::view::FloatImage {
            width: extent[0],
            height: extent[1]
                .checked_mul(extent[2])
                .ok_or(Error::ExtentTooLarge {
                    width: extent[0],
                    height: extent[1],
                    depth: extent[2],
                })?,
            pixels,
        });
    }
    let layout = layout_of(format, aspect)?;
    let element = layout.extent(extent);
    let sampler = match layout.plane() {
        Some(plane) => Sampler::Plane(plane),
        None => {
            if aspect == ImageAspect::Color
                && let Some(kind) = format.packed()
            {
                Sampler::Packed(kind)
            } else {
                Sampler::Channel {
                    channels: channels_of(format, aspect)?,
                    srgb: format.is_srgb(),
                }
            }
        }
    };
    layout.validate_surface(format, extent, row_pitch, data)?;
    let pixels = decode_elements(data, element, layout.element_bytes, row_pitch, &sampler);
    Ok(crate::view::FloatImage {
        width: element[0],
        height: element[1]
            .checked_mul(element[2])
            .ok_or(Error::ExtentTooLarge {
                width: extent[0],
                height: extent[1],
                depth: extent[2],
            })?,
        pixels,
    })
}

enum Sampler<'a> {
    Plane(PlaneLayout),
    Packed(crate::format::PackedKind),
    Channel { channels: &'a [Channel], srgb: bool },
}

impl Sampler<'_> {
    fn rgba32f(&self, pixel: &[u8]) -> [f32; 4] {
        match self {
            Self::Plane(plane) => plane_rgba32f(*plane, pixel),
            Self::Packed(kind) => packed_value(*kind, pixel),
            Self::Channel { channels, srgb } => channel_rgba32f(channels, *srgb, pixel),
        }
    }
}

pub(crate) fn quantize_rgba8(image: &crate::view::FloatImage) -> crate::view::RgbaImage {
    crate::view::RgbaImage {
        width: image.width,
        height: image.height,
        pixels: image.pixels.iter().map(|value| unorm8(*value)).collect(),
    }
}

pub(crate) fn unorm8(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

fn layout_of(format: PixelFormat, aspect: ImageAspect) -> Result<AspectLayout> {
    format.aspect_layout(aspect).ok_or(Error::MissingAspect {
        format: format.name(),
        aspect: aspect.name(),
    })
}

fn channels_of(format: PixelFormat, aspect: ImageAspect) -> Result<&'static [Channel]> {
    format.aspect_channels(aspect).ok_or(Error::MissingDecoder {
        format: format.name(),
    })
}

fn decode_elements(
    data: &[u8],
    element: [u32; 3],
    element_bytes: u32,
    row_pitch: u32,
    sampler: &Sampler<'_>,
) -> Vec<f32> {
    let columns = element[0] as usize;
    let rows = element[1] as usize;
    let slices = element[2].max(1) as usize;
    let bytes = element_bytes as usize;
    let stride = row_pitch as usize;
    let mut pixels = Vec::with_capacity(
        columns
            .saturating_mul(rows)
            .saturating_mul(slices)
            .saturating_mul(4),
    );
    for slice in 0..slices {
        let base = slice * rows * stride;
        for row in 0..rows {
            let start = base + row * stride;
            let end = start + columns * bytes;
            for pixel in data[start..end].chunks_exact(bytes).take(columns) {
                pixels.extend_from_slice(&sampler.rgba32f(pixel));
            }
        }
    }
    pixels
}

fn channel_rgba32f(channels: &[Channel], srgb: bool, pixel: &[u8]) -> [f32; 4] {
    let mut out = [0.0f32, 0.0, 0.0, 1.0];
    for channel in channels {
        let value = channel.value(pixel) as f32;
        let linear = srgb && channel.role.is_color() && is_srgb8(channel);
        let value = if linear {
            crate::format::srgb_to_linear(value)
        } else {
            value
        };
        for slot in channel.role.write_slots() {
            out[*slot] = value;
        }
    }
    out
}

fn is_srgb8(channel: &Channel) -> bool {
    channel.kind == crate::format::NumericKind::Unorm && channel.bits == 8
}

fn packed_value(kind: crate::format::PackedKind, pixel: &[u8]) -> [f32; 4] {
    match kind {
        crate::format::PackedKind::Ufloat9E5 => {
            let mut word = [0u8; 4];
            word.copy_from_slice(&pixel[..4]);
            let raw = u32::from_le_bytes(word);
            let exponent = (raw >> 27) & 0x1f;
            let scale = if exponent == 0 {
                2f32.powi(-24)
            } else {
                2f32.powi(exponent as i32 - 24)
            };
            [
                (raw & 0x1ff) as f32 * scale,
                ((raw >> 9) & 0x1ff) as f32 * scale,
                ((raw >> 18) & 0x1ff) as f32 * scale,
                1.0,
            ]
        }
    }
}

fn plane_rgba32f(plane: PlaneLayout, pixel: &[u8]) -> [f32; 4] {
    let first = plane.channel(pixel, 0);
    match plane.channels {
        2 => [
            first,
            plane.channel(pixel, plane.channel_bytes as usize),
            0.0,
            1.0,
        ],
        _ => [first, first, first, 1.0],
    }
}

pub(crate) fn validate_extent(width: u32, height: u32) -> Result<()> {
    if width == 0 || height == 0 {
        return Err(Error::EmptyExtent(width, height));
    }
    Ok(())
}

pub fn mip_extent_dimension(value: u32, mip: u32) -> u32 {
    value.checked_shr(mip).unwrap_or(0).max(1)
}

pub fn mip_extent(extent: [u32; 3], mip: u32) -> [u32; 3] {
    [
        mip_extent_dimension(extent[0], mip),
        mip_extent_dimension(extent[1], mip),
        mip_extent_dimension(extent[2], mip),
    ]
}
