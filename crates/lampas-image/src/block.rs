use crate::error::{Error, Result};
use crate::format::PixelFormat;
use crate::pixel::BlockSize;

const MAX_BLOCK_PIXELS: usize = 6 * 6 * 6;
const ETC_BLOCK_PIXELS: usize = 4 * 4;
const EAC_SIGNED_CENTER: f32 = 127.875;
const ASTC_BLOCK_BYTES: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockCodec {
    Bc1,
    Bc1Rgb,
    Bc2,
    Bc3,
    Bc4,
    Bc4Snorm,
    Bc5,
    Bc5Snorm,
    Bc6hUfloat,
    Bc6hSfloat,
    Bc7,
    Astc,
    AstcSfloat,
    Etc2Rgb,
    Etc2RgbA1,
    Etc2Rgba8,
    EacR11,
    EacR11Snorm,
    EacRg11,
    EacRg11Snorm,
    Pvrtc12Bpp,
    Pvrtc14Bpp,
    Deinterleave422 { blue_first: bool, bits: u8 },
}

impl BlockCodec {
    const fn has_byte_decoder(self) -> bool {
        !matches!(
            self,
            Self::Bc6hUfloat
                | Self::Bc6hSfloat
                | Self::AstcSfloat
                | Self::Pvrtc12Bpp
                | Self::Pvrtc14Bpp
                | Self::Deinterleave422 { .. }
        )
    }

    const fn has_float_decoder(self) -> bool {
        matches!(
            self,
            Self::Bc4
                | Self::Bc4Snorm
                | Self::Bc5
                | Self::Bc5Snorm
                | Self::Bc6hUfloat
                | Self::Bc6hSfloat
                | Self::AstcSfloat
                | Self::EacR11
                | Self::EacR11Snorm
                | Self::EacRg11
                | Self::EacRg11Snorm
                | Self::Deinterleave422 { .. }
        )
    }
}

struct BlockGrid {
    block: BlockSize,
    codec: BlockCodec,
    columns: u32,
    rows: u32,
    slices: u32,
    row_pitch: u32,
    extent: [u32; 3],
}

impl BlockGrid {
    fn new(format: PixelFormat, data: &[u8], extent: [u32; 3], row_pitch: u32) -> Result<Self> {
        let [width, height, depth] = extent;
        if width == 0 || height == 0 || depth == 0 {
            return Err(Error::EmptyExtent(width, height));
        }
        let codec = format.codec().ok_or(Error::MissingDecoder {
            format: format.name(),
        })?;
        let block = format.block();
        let columns = width.div_ceil(block.width);
        let rows = height.div_ceil(block.height);
        let slices = depth.div_ceil(block.depth);
        let tight = columns.checked_mul(block.bytes).ok_or(Error::RowPitch {
            format: format.name(),
            width,
            pitch: row_pitch,
            minimum: u32::MAX,
        })?;
        if row_pitch < tight {
            return Err(Error::RowPitch {
                format: format.name(),
                width,
                pitch: row_pitch,
                minimum: tight,
            });
        }
        let row_span = u64::from(row_pitch)
            .saturating_mul(u64::from(rows.saturating_sub(1)))
            .saturating_add(u64::from(tight));
        let needed = row_span.saturating_mul(u64::from(slices));
        let available = data.len() as u64;
        if available < needed {
            return Err(Error::Truncated {
                format: format.name(),
                width,
                height,
                pitch: row_pitch,
                needed,
                available,
            });
        }
        Ok(Self {
            block,
            codec,
            columns,
            rows,
            slices,
            row_pitch,
            extent,
        })
    }

    fn source<'a>(&self, data: &'a [u8], column: u32, row: u32, slice: u32) -> &'a [u8] {
        let block_bytes = self.block.bytes as usize;
        let row_span = self.rows as usize * self.row_pitch as usize;
        let start = slice as usize * row_span
            + row as usize * self.row_pitch as usize
            + column as usize * block_bytes;
        &data[start..start + block_bytes]
    }

    fn output_len(&self) -> usize {
        self.extent[0] as usize * self.extent[1] as usize * self.extent[2] as usize * 4
    }
}

pub(crate) fn to_rgba8(
    format: PixelFormat,
    data: &[u8],
    extent: [u32; 3],
    row_pitch: u32,
) -> Result<Vec<u8>> {
    if matches!(
        format.codec(),
        Some(BlockCodec::Pvrtc12Bpp | BlockCodec::Pvrtc14Bpp)
    ) {
        let bpp2 = format.codec() == Some(BlockCodec::Pvrtc12Bpp);
        return crate::pvrtc::decode_pvrtc1_rgba8(format.name(), data, extent[0], extent[1], bpp2);
    }
    let grid = BlockGrid::new(format, data, extent, row_pitch)?;
    let mut image = vec![0u8; grid.output_len()];
    let pixels = grid.block.width as usize * grid.block.height as usize * grid.block.depth as usize;
    let mut rgba = vec![0u8; pixels * 4];
    let mut floats = vec![0f32; pixels * 4];
    for slice in 0..grid.slices {
        for row in 0..grid.rows {
            for column in 0..grid.columns {
                let source = grid.source(data, column, row, slice);
                if grid.codec.has_byte_decoder() {
                    decode_byte_block(grid.codec, format.is_srgb(), source, grid.block, &mut rgba);
                } else {
                    decode_float_block(grid.codec, source, grid.block, &mut floats);
                    for index in 0..pixels * 4 {
                        rgba[index] = crate::format::unorm8(f64::from(floats[index]));
                    }
                }
                blit(&rgba, &grid, column, row, slice, &mut image);
            }
        }
    }
    Ok(image)
}

pub(crate) fn to_rgba32f(
    format: PixelFormat,
    data: &[u8],
    extent: [u32; 3],
    row_pitch: u32,
) -> Result<Vec<f32>> {
    if matches!(
        format.codec(),
        Some(BlockCodec::Pvrtc12Bpp | BlockCodec::Pvrtc14Bpp)
    ) {
        let bpp2 = format.codec() == Some(BlockCodec::Pvrtc12Bpp);
        let bytes =
            crate::pvrtc::decode_pvrtc1_rgba8(format.name(), data, extent[0], extent[1], bpp2)?;
        let srgb = format.is_srgb();
        let mut image = vec![0f32; bytes.len()];
        for (index, byte) in bytes.iter().enumerate() {
            let encoded = f32::from(*byte) / 255.0;
            image[index] = if srgb && index % 4 < 3 {
                crate::format::srgb_to_linear(encoded)
            } else {
                encoded
            };
        }
        return Ok(image);
    }
    let grid = BlockGrid::new(format, data, extent, row_pitch)?;
    let srgb = format.is_srgb();
    let mut image = vec![0f32; grid.output_len()];
    let pixels = grid.block.width as usize * grid.block.height as usize * grid.block.depth as usize;
    let mut rgba = vec![0u8; pixels * 4];
    let mut floats = vec![0f32; pixels * 4];
    for slice in 0..grid.slices {
        for row in 0..grid.rows {
            for column in 0..grid.columns {
                let source = grid.source(data, column, row, slice);
                if grid.codec.has_float_decoder() {
                    decode_float_block(grid.codec, source, grid.block, &mut floats);
                } else {
                    decode_byte_block(grid.codec, format.is_srgb(), source, grid.block, &mut rgba);
                    for pixel in 0..pixels {
                        for slot in 0..4 {
                            let encoded = f32::from(rgba[pixel * 4 + slot]) / 255.0;
                            floats[pixel * 4 + slot] = if srgb && slot < 3 {
                                crate::format::srgb_to_linear(encoded)
                            } else {
                                encoded
                            };
                        }
                    }
                }
                blit(&floats, &grid, column, row, slice, &mut image);
            }
        }
    }
    Ok(image)
}

fn blit<T: Copy>(
    scratch: &[T],
    grid: &BlockGrid,
    column: u32,
    row: u32,
    slice: u32,
    image: &mut [T],
) {
    let [image_width, image_height, image_depth] = grid.extent;
    let block_width = grid.block.width;
    for z in 0..grid.block.depth {
        let target_z = slice * grid.block.depth + z;
        if target_z >= image_depth {
            break;
        }
        for y in 0..grid.block.height {
            let target_y = row * grid.block.height + y;
            if target_y >= image_height {
                break;
            }
            for x in 0..block_width {
                let target_x = column * block_width + x;
                if target_x >= image_width {
                    break;
                }
                let source = (((z * grid.block.height + y) * block_width + x) * 4) as usize;
                let target =
                    (((target_z * image_height + target_y) * image_width + target_x) * 4) as usize;
                image[target..target + 4].copy_from_slice(&scratch[source..source + 4]);
            }
        }
    }
}

fn astc_footprint(block: BlockSize) -> rusty_dds::astc::AstcFootprint {
    rusty_dds::astc::AstcFootprint::new_3d(block.width, block.height, block.depth)
        .expect("format table only registers legal ASTC footprints")
}

fn decode_byte_block(
    codec: BlockCodec,
    srgb: bool,
    source: &[u8],
    block: BlockSize,
    out: &mut [u8],
) {
    let block_width = block.width as usize;
    let pixels = block_width * block.height as usize * block.depth as usize;
    match codec {
        BlockCodec::Bc1 => bcdec_rs::bc1(source, &mut out[..pixels * 4], block_width * 4),
        BlockCodec::Bc1Rgb => {
            bcdec_rs::bc1(source, &mut out[..pixels * 4], block_width * 4);
            for pixel in 0..pixels {
                out[pixel * 4 + 3] = 255;
            }
        }
        BlockCodec::Bc2 => bcdec_rs::bc2(source, &mut out[..pixels * 4], block_width * 4),
        BlockCodec::Bc3 => bcdec_rs::bc3(source, &mut out[..pixels * 4], block_width * 4),
        BlockCodec::Bc7 => bcdec_rs::bc7(source, &mut out[..pixels * 4], block_width * 4),
        BlockCodec::Bc4 => single_channel(source, out, block, false),
        BlockCodec::Bc4Snorm => single_channel(source, out, block, true),
        BlockCodec::Bc5 => dual_channel(source, out, block, false),
        BlockCodec::Bc5Snorm => dual_channel(source, out, block, true),
        BlockCodec::Astc => {
            let profile = if srgb {
                rusty_dds::astc::AstcProfile::LdrSrgb
            } else {
                rusty_dds::astc::AstcProfile::Ldr
            };
            let mut texels = [[0u8; 4]; MAX_BLOCK_PIXELS];
            let mut fixed = [0u8; ASTC_BLOCK_BYTES];
            fixed.copy_from_slice(&source[..ASTC_BLOCK_BYTES]);
            rusty_dds::astc::reference::decode_block_rgba8(
                &fixed,
                astc_footprint(block),
                profile,
                &mut texels,
            );
            for pixel in 0..pixels {
                out[pixel * 4..pixel * 4 + 4].copy_from_slice(&texels[pixel]);
            }
        }
        BlockCodec::Etc2Rgb => four_by_four(source, out, texture2ddecoder::decode_etc2_rgb_block),
        BlockCodec::Etc2RgbA1 => {
            four_by_four(source, out, texture2ddecoder::decode_etc2_rgba1_block)
        }
        BlockCodec::Etc2Rgba8 => {
            four_by_four(source, out, texture2ddecoder::decode_etc2_rgba8_block)
        }
        BlockCodec::EacR11 => four_by_four(source, out, texture2ddecoder::decode_eacr_block),
        BlockCodec::EacR11Snorm => {
            four_by_four(source, out, texture2ddecoder::decode_eacr_signed_block)
        }
        BlockCodec::EacRg11 => four_by_four(source, out, texture2ddecoder::decode_eacrg_block),
        BlockCodec::EacRg11Snorm => {
            four_by_four(source, out, texture2ddecoder::decode_eacrg_signed_block)
        }
        BlockCodec::Bc6hUfloat
        | BlockCodec::Bc6hSfloat
        | BlockCodec::AstcSfloat
        | BlockCodec::Pvrtc12Bpp
        | BlockCodec::Pvrtc14Bpp
        | BlockCodec::Deinterleave422 { .. } => {
            unreachable!("these codecs have no byte decoder")
        }
    }
}

fn four_by_four(source: &[u8], out: &mut [u8], decode: impl Fn(&[u8], &mut [u32])) {
    let mut packed = [0u32; ETC_BLOCK_PIXELS];
    decode(source, &mut packed);
    packed_to_rgba(&packed, ETC_BLOCK_PIXELS, out);
}

fn decode_float_block(codec: BlockCodec, source: &[u8], block: BlockSize, out: &mut [f32]) {
    let pixels = block.width as usize * block.height as usize * block.depth as usize;
    match codec {
        BlockCodec::Bc4 | BlockCodec::Bc4Snorm => {
            let mut channel = [0f32; MAX_BLOCK_PIXELS];
            bcdec_rs::bc4_float(
                source,
                &mut channel[..pixels],
                block.width as usize,
                codec == BlockCodec::Bc4Snorm,
            );
            for pixel in 0..pixels {
                let value = channel[pixel];
                out[pixel * 4..pixel * 4 + 4].copy_from_slice(&[value, value, value, 1.0]);
            }
        }
        BlockCodec::Bc5 | BlockCodec::Bc5Snorm => {
            let mut channels = [0f32; MAX_BLOCK_PIXELS * 2];
            bcdec_rs::bc5_float(
                source,
                &mut channels[..pixels * 2],
                block.width as usize * 2,
                codec == BlockCodec::Bc5Snorm,
            );
            for pixel in 0..pixels {
                out[pixel * 4..pixel * 4 + 4].copy_from_slice(&[
                    channels[pixel * 2],
                    channels[pixel * 2 + 1],
                    0.0,
                    1.0,
                ]);
            }
        }
        BlockCodec::Bc6hUfloat | BlockCodec::Bc6hSfloat => {
            let mut channels = [0f32; MAX_BLOCK_PIXELS * 3];
            bcdec_rs::bc6h_float(
                source,
                &mut channels[..pixels * 3],
                block.width as usize * 3,
                codec == BlockCodec::Bc6hSfloat,
            );
            for pixel in 0..pixels {
                out[pixel * 4..pixel * 4 + 4].copy_from_slice(&[
                    channels[pixel * 3],
                    channels[pixel * 3 + 1],
                    channels[pixel * 3 + 2],
                    1.0,
                ]);
            }
        }
        BlockCodec::AstcSfloat => {
            let mut texels = [[0u16; 4]; MAX_BLOCK_PIXELS];
            let mut fixed = [0u8; ASTC_BLOCK_BYTES];
            fixed.copy_from_slice(&source[..ASTC_BLOCK_BYTES]);
            rusty_dds::astc::reference::decode_block_f16(
                &fixed,
                astc_footprint(block),
                rusty_dds::astc::AstcProfile::Hdr,
                &mut texels,
            );
            for pixel in 0..pixels {
                for slot in 0..4 {
                    out[pixel * 4 + slot] = crate::format::half_to_f32(texels[pixel][slot]);
                }
            }
        }
        BlockCodec::Deinterleave422 { blue_first, bits } => {
            let scale = ((1u32 << bits) - 1) as f32;
            let shift = 16 - u32::from(bits);
            let sample = |lane: u16| -> f32 {
                if bits == 8 {
                    f32::from(lane as u8) / scale
                } else {
                    (u32::from(lane) >> shift) as f32 / scale
                }
            };
            let lanes: Vec<u16> = if bits == 8 {
                source.iter().map(|byte| u16::from(*byte)).collect()
            } else {
                let (pairs, _remainder) = source.as_chunks::<2>();
                pairs.iter().map(|pair| u16::from_le_bytes(*pair)).collect()
            };
            let (first, second) = if blue_first {
                (lanes[1], lanes[3])
            } else {
                (lanes[0], lanes[2])
            };
            let chroma_b = if blue_first { lanes[0] } else { lanes[1] };
            let chroma_r = if blue_first { lanes[2] } else { lanes[3] };
            let b = sample(chroma_b);
            let r = sample(chroma_r);
            for (pixel, green) in [(0usize, first), (1, second)] {
                out[pixel * 4..pixel * 4 + 4].copy_from_slice(&[r, sample(green), b, 1.0]);
            }
        }
        BlockCodec::EacR11
        | BlockCodec::EacR11Snorm
        | BlockCodec::EacRg11
        | BlockCodec::EacRg11Snorm => {
            let mut packed = [0u32; ETC_BLOCK_PIXELS];
            match codec {
                BlockCodec::EacR11 => texture2ddecoder::decode_eacr_block(source, &mut packed),
                BlockCodec::EacR11Snorm => {
                    texture2ddecoder::decode_eacr_signed_block(source, &mut packed)
                }
                BlockCodec::EacRg11 => texture2ddecoder::decode_eacrg_block(source, &mut packed),
                _ => texture2ddecoder::decode_eacrg_signed_block(source, &mut packed),
            }
            let signed = matches!(codec, BlockCodec::EacR11Snorm | BlockCodec::EacRg11Snorm);
            let single = matches!(codec, BlockCodec::EacR11 | BlockCodec::EacR11Snorm);
            for pixel in 0..pixels {
                let value = packed[pixel];
                let red = eac_channel((value >> 16) as u8, signed);
                let green = if single {
                    red
                } else {
                    eac_channel((value >> 8) as u8, signed)
                };
                let blue = if single { red } else { 0.0 };
                out[pixel * 4..pixel * 4 + 4].copy_from_slice(&[red, green, blue, 1.0]);
            }
        }
        BlockCodec::Bc1
        | BlockCodec::Bc1Rgb
        | BlockCodec::Bc2
        | BlockCodec::Bc3
        | BlockCodec::Bc7
        | BlockCodec::Astc
        | BlockCodec::Etc2Rgb
        | BlockCodec::Etc2RgbA1
        | BlockCodec::Etc2Rgba8
        | BlockCodec::Pvrtc12Bpp
        | BlockCodec::Pvrtc14Bpp => {
            unreachable!("these codecs have no float decoder")
        }
    }
}

fn eac_channel(value: u8, signed: bool) -> f32 {
    match signed {
        true => (f32::from(value) - EAC_SIGNED_CENTER) / EAC_SIGNED_CENTER,
        false => f32::from(value) / 255.0,
    }
}

fn single_channel(source: &[u8], out: &mut [u8], block: BlockSize, signed: bool) {
    let pixels = block.width as usize * block.height as usize * block.depth as usize;
    let mut channel = [0u8; MAX_BLOCK_PIXELS];
    bcdec_rs::bc4(source, &mut channel[..pixels], block.width as usize, signed);
    for pixel in 0..pixels {
        let value = if signed {
            snorm8(channel[pixel])
        } else {
            channel[pixel]
        };
        out[pixel * 4..pixel * 4 + 4].copy_from_slice(&[value, value, value, 255]);
    }
}

fn dual_channel(source: &[u8], out: &mut [u8], block: BlockSize, signed: bool) {
    let pixels = block.width as usize * block.height as usize * block.depth as usize;
    let mut channels = [0u8; MAX_BLOCK_PIXELS * 2];
    bcdec_rs::bc5(
        source,
        &mut channels[..pixels * 2],
        block.width as usize * 2,
        signed,
    );
    for pixel in 0..pixels {
        let red = channels[pixel * 2];
        let green = channels[pixel * 2 + 1];
        let (red, green) = if signed {
            (snorm8(red), snorm8(green))
        } else {
            (red, green)
        };
        out[pixel * 4..pixel * 4 + 4].copy_from_slice(&[red, green, 0, 255]);
    }
}

fn snorm8(value: u8) -> u8 {
    let signed = i32::from(value as i8);
    (((signed + 127) * 255 + 127) / 254) as u8
}

fn packed_to_rgba(packed: &[u32], pixels: usize, out: &mut [u8]) {
    for (index, value) in packed.iter().take(pixels).enumerate() {
        out[index * 4] = (value >> 16) as u8;
        out[index * 4 + 1] = (value >> 8) as u8;
        out[index * 4 + 2] = *value as u8;
        out[index * 4 + 3] = (value >> 24) as u8;
    }
}
