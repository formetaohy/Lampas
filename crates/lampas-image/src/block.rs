use crate::error::Result;
use crate::format::PixelFormat;
use crate::pixel::BlockSize;

const MAX_BLOCK_PIXELS: usize = 6 * 6 * 6;
const ETC_BLOCK_PIXELS: usize = 4 * 4;
const EAC_SIGNED_CENTER: f32 = 127.875;
const ASTC_BLOCK_BYTES: usize = 16;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum GridCodec {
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
    Deinterleave422 { blue_first: bool, bits: u8 },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VolumeCodec {
    Astc,
    AstcSfloat,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SurfaceCodec {
    Pvrtc12Bpp,
    Pvrtc14Bpp,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BlockCodec {
    Grid(GridCodec),
    Volume(VolumeCodec),
    Surface(SurfaceCodec),
}

pub(crate) fn decode_grid(
    format: PixelFormat,
    data: &[u8],
    extent: [u32; 3],
    row_pitch: u32,
) -> Vec<f32> {
    let block = format.block();
    let columns = extent[0].div_ceil(block.width);
    let rows = extent[1].div_ceil(block.height);
    let slices = extent[2].div_ceil(block.depth);
    let mut image = vec![0f32; extent[0] as usize * extent[1] as usize * extent[2] as usize * 4];
    let mut scratch = [[0f32; 4]; MAX_BLOCK_PIXELS];
    for slice in 0..slices {
        for row in 0..rows {
            for column in 0..columns {
                let start = slice as usize * rows as usize * row_pitch as usize
                    + row as usize * row_pitch as usize
                    + column as usize * block.bytes as usize;
                let source = &data[start..start + block.bytes as usize];
                decode_block(format, source, block, &mut scratch);
                blit(&scratch, extent, block, column, row, slice, &mut image);
            }
        }
    }
    image
}

fn decode_block(format: PixelFormat, source: &[u8], block: BlockSize, scratch: &mut [[f32; 4]]) {
    let srgb = format.is_srgb();
    match format.codec().expect("block formats carry a decoder here") {
        BlockCodec::Grid(codec) => decode_grid_block(codec, srgb, source, block, scratch),
        BlockCodec::Volume(codec) => decode_volume_block(codec, srgb, source, block, scratch),
        BlockCodec::Surface(_) => unreachable!("surface codecs never decode per block"),
    }
    if srgb {
        let pixels = block.width as usize * block.height as usize * block.depth as usize;
        for texel in scratch[..pixels].iter_mut() {
            for channel in texel.iter_mut().take(3) {
                *channel = crate::format::srgb_to_linear(*channel);
            }
        }
    }
}

fn decode_grid_block(
    codec: GridCodec,
    srgb: bool,
    source: &[u8],
    block: BlockSize,
    scratch: &mut [[f32; 4]],
) {
    let pixels = block.width as usize * block.height as usize * block.depth as usize;
    match codec {
        GridCodec::Bc1 => byte_kernel(source, block, scratch, |source, bytes, pitch| {
            bcdec_rs::bc1(source, bytes, pitch);
        }),
        GridCodec::Bc1Rgb => byte_kernel(source, block, scratch, |source, bytes, pitch| {
            bcdec_rs::bc1(source, bytes, pitch);
            for pixel in 0..pixels {
                bytes[pixel * 4 + 3] = 255;
            }
        }),
        GridCodec::Bc2 => byte_kernel(source, block, scratch, |source, bytes, pitch| {
            bcdec_rs::bc2(source, bytes, pitch);
        }),
        GridCodec::Bc3 => byte_kernel(source, block, scratch, |source, bytes, pitch| {
            bcdec_rs::bc3(source, bytes, pitch);
        }),
        GridCodec::Bc7 => byte_kernel(source, block, scratch, |source, bytes, pitch| {
            bcdec_rs::bc7(source, bytes, pitch);
        }),
        GridCodec::Bc4 | GridCodec::Bc4Snorm => {
            let mut channel = [0f32; MAX_BLOCK_PIXELS];
            bcdec_rs::bc4_float(
                source,
                &mut channel[..pixels],
                block.width as usize,
                codec == GridCodec::Bc4Snorm,
            );
            for pixel in 0..pixels {
                let value = channel[pixel];
                scratch[pixel] = [value, value, value, 1.0];
            }
        }
        GridCodec::Bc5 | GridCodec::Bc5Snorm => {
            let mut channels = [0f32; MAX_BLOCK_PIXELS * 2];
            bcdec_rs::bc5_float(
                source,
                &mut channels[..pixels * 2],
                block.width as usize * 2,
                codec == GridCodec::Bc5Snorm,
            );
            for pixel in 0..pixels {
                scratch[pixel] = [channels[pixel * 2], channels[pixel * 2 + 1], 0.0, 1.0];
            }
        }
        GridCodec::Bc6hUfloat | GridCodec::Bc6hSfloat => {
            let mut channels = [0f32; MAX_BLOCK_PIXELS * 3];
            bcdec_rs::bc6h_float(
                source,
                &mut channels[..pixels * 3],
                block.width as usize * 3,
                codec == GridCodec::Bc6hSfloat,
            );
            for pixel in 0..pixels {
                scratch[pixel] = [
                    channels[pixel * 3],
                    channels[pixel * 3 + 1],
                    channels[pixel * 3 + 2],
                    1.0,
                ];
            }
        }
        GridCodec::Astc => astc_ldr(source, block, srgb, scratch),
        GridCodec::AstcSfloat => astc_hdr(source, block, scratch),
        GridCodec::Etc2Rgb => etc_kernel(source, scratch, texture2ddecoder::decode_etc2_rgb_block),
        GridCodec::Etc2RgbA1 => {
            etc_kernel(source, scratch, texture2ddecoder::decode_etc2_rgba1_block)
        }
        GridCodec::Etc2Rgba8 => {
            etc_kernel(source, scratch, texture2ddecoder::decode_etc2_rgba8_block)
        }
        GridCodec::EacR11
        | GridCodec::EacR11Snorm
        | GridCodec::EacRg11
        | GridCodec::EacRg11Snorm => eac_kernel(codec, source, scratch),
        GridCodec::Deinterleave422 { blue_first, bits } => {
            deinterleave_422(source, blue_first, bits, scratch);
        }
    }
}

fn decode_volume_block(
    codec: VolumeCodec,
    srgb: bool,
    source: &[u8],
    block: BlockSize,
    scratch: &mut [[f32; 4]],
) {
    match codec {
        VolumeCodec::Astc => astc_ldr(source, block, srgb, scratch),
        VolumeCodec::AstcSfloat => astc_hdr(source, block, scratch),
    }
}

fn byte_kernel(
    source: &[u8],
    block: BlockSize,
    scratch: &mut [[f32; 4]],
    decode: impl Fn(&[u8], &mut [u8], usize),
) {
    let width = block.width as usize;
    let pixels = width * block.height as usize * block.depth as usize;
    let mut bytes = [0u8; MAX_BLOCK_PIXELS * 4];
    decode(source, &mut bytes[..pixels * 4], width * 4);
    for (index, texel) in scratch[..pixels].iter_mut().enumerate() {
        for slot in 0..4 {
            texel[slot] = f32::from(bytes[index * 4 + slot]) / 255.0;
        }
    }
}

fn etc_kernel(source: &[u8], scratch: &mut [[f32; 4]], decode: impl Fn(&[u8], &mut [u32])) {
    let mut packed = [0u32; ETC_BLOCK_PIXELS];
    decode(source, &mut packed);
    for (index, value) in packed.iter().enumerate() {
        scratch[index] = [
            f32::from((value >> 16) as u8) / 255.0,
            f32::from((value >> 8) as u8) / 255.0,
            f32::from(*value as u8) / 255.0,
            f32::from((value >> 24) as u8) / 255.0,
        ];
    }
}

fn eac_kernel(codec: GridCodec, source: &[u8], scratch: &mut [[f32; 4]]) {
    let mut packed = [0u32; ETC_BLOCK_PIXELS];
    match codec {
        GridCodec::EacR11 => texture2ddecoder::decode_eacr_block(source, &mut packed),
        GridCodec::EacR11Snorm => texture2ddecoder::decode_eacr_signed_block(source, &mut packed),
        GridCodec::EacRg11 => texture2ddecoder::decode_eacrg_block(source, &mut packed),
        _ => texture2ddecoder::decode_eacrg_signed_block(source, &mut packed),
    }
    let signed = matches!(codec, GridCodec::EacR11Snorm | GridCodec::EacRg11Snorm);
    let single = matches!(codec, GridCodec::EacR11 | GridCodec::EacR11Snorm);
    for (pixel, value) in packed.iter().enumerate() {
        let red = eac_channel((value >> 16) as u8, signed);
        let green = if single {
            red
        } else {
            eac_channel((value >> 8) as u8, signed)
        };
        let blue = if single { red } else { 0.0 };
        scratch[pixel] = [red, green, blue, 1.0];
    }
}

fn eac_channel(value: u8, signed: bool) -> f32 {
    match signed {
        true => (f32::from(value) - EAC_SIGNED_CENTER) / EAC_SIGNED_CENTER,
        false => f32::from(value) / 255.0,
    }
}

fn astc_footprint(block: BlockSize) -> rusty_dds::astc::AstcFootprint {
    rusty_dds::astc::AstcFootprint::new_3d(block.width, block.height, block.depth)
        .expect("format table only registers legal ASTC footprints")
}

fn astc_fixed(source: &[u8]) -> [u8; ASTC_BLOCK_BYTES] {
    let mut fixed = [0u8; ASTC_BLOCK_BYTES];
    fixed.copy_from_slice(&source[..ASTC_BLOCK_BYTES]);
    fixed
}

fn astc_ldr(source: &[u8], block: BlockSize, srgb: bool, scratch: &mut [[f32; 4]]) {
    let pixels = block.width as usize * block.height as usize * block.depth as usize;
    let profile = match srgb {
        true => rusty_dds::astc::AstcProfile::LdrSrgb,
        false => rusty_dds::astc::AstcProfile::Ldr,
    };
    let mut texels = [[0u8; 4]; MAX_BLOCK_PIXELS];
    rusty_dds::astc::reference::decode_block_rgba8(
        &astc_fixed(source),
        astc_footprint(block),
        profile,
        &mut texels,
    );
    for (index, texel) in scratch[..pixels].iter_mut().enumerate() {
        for slot in 0..4 {
            texel[slot] = f32::from(texels[index][slot]) / 255.0;
        }
    }
}

fn astc_hdr(source: &[u8], block: BlockSize, scratch: &mut [[f32; 4]]) {
    let pixels = block.width as usize * block.height as usize * block.depth as usize;
    let mut texels = [[0u16; 4]; MAX_BLOCK_PIXELS];
    rusty_dds::astc::reference::decode_block_f16(
        &astc_fixed(source),
        astc_footprint(block),
        rusty_dds::astc::AstcProfile::Hdr,
        &mut texels,
    );
    for (index, texel) in scratch[..pixels].iter_mut().enumerate() {
        for slot in 0..4 {
            texel[slot] = crate::format::half_to_f32(texels[index][slot]);
        }
    }
}

fn deinterleave_422(source: &[u8], blue_first: bool, bits: u8, scratch: &mut [[f32; 4]]) {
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
        scratch[pixel] = [r, sample(green), b, 1.0];
    }
}

fn blit(
    scratch: &[[f32; 4]],
    extent: [u32; 3],
    block: BlockSize,
    column: u32,
    row: u32,
    slice: u32,
    image: &mut [f32],
) {
    let [image_width, image_height, image_depth] = extent;
    for z in 0..block.depth {
        let target_z = slice * block.depth + z;
        if target_z >= image_depth {
            break;
        }
        for y in 0..block.height {
            let target_y = row * block.height + y;
            if target_y >= image_height {
                break;
            }
            for x in 0..block.width {
                let target_x = column * block.width + x;
                if target_x >= image_width {
                    break;
                }
                let source = ((z * block.height + y) * block.width + x) as usize;
                let target =
                    (((target_z * image_height + target_y) * image_width + target_x) * 4) as usize;
                image[target..target + 4].copy_from_slice(&scratch[source]);
            }
        }
    }
}

pub(crate) fn decode_surface(
    format: PixelFormat,
    data: &[u8],
    width: u32,
    height: u32,
) -> Result<Vec<f32>> {
    let Some(BlockCodec::Surface(codec)) = format.codec() else {
        unreachable!("surface decode is only reached by surface codecs")
    };
    let bpp2 = codec == SurfaceCodec::Pvrtc12Bpp;
    let bytes = crate::pvrtc::decode_pvrtc1_rgba8(format.name(), data, width, height, bpp2)?;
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
    Ok(image)
}
