use crate::error::{Error, Result};

pub const BLOCK_WIDTH: u32 = 4;
pub const BLOCK_HEIGHT: u32 = 4;
pub const BLOCK_PIXELS: usize = 16;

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
    Bc7,
}

impl BlockCodec {
    pub const fn bytes(self) -> u32 {
        match self {
            Self::Bc1 | Self::Bc1Rgb | Self::Bc4 | Self::Bc4Snorm => 8,
            Self::Bc2 | Self::Bc3 | Self::Bc5 | Self::Bc5Snorm | Self::Bc7 => 16,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Bc1 => "BC1",
            Self::Bc1Rgb => "BC1 RGB",
            Self::Bc2 => "BC2",
            Self::Bc3 => "BC3",
            Self::Bc4 => "BC4",
            Self::Bc4Snorm => "BC4 SNORM",
            Self::Bc5 => "BC5",
            Self::Bc5Snorm => "BC5 SNORM",
            Self::Bc7 => "BC7",
        }
    }
}

pub fn decode(codec: BlockCodec, data: &[u8], extent: [u32; 2], row_pitch: u32) -> Result<Vec<u8>> {
    let [width, height] = extent;
    if width == 0 || height == 0 {
        return Err(Error::EmptyExtent(width, height));
    }
    let block_bytes = codec.bytes() as usize;
    let columns = width.div_ceil(BLOCK_WIDTH);
    let rows = height.div_ceil(BLOCK_HEIGHT);
    let tight_pitch = columns.checked_mul(codec.bytes()).ok_or(Error::RowPitch {
        format: codec.name(),
        width,
        pitch: row_pitch,
        minimum: u32::MAX,
    })?;
    if row_pitch < tight_pitch {
        return Err(Error::RowPitch {
            format: codec.name(),
            width,
            pitch: row_pitch,
            minimum: tight_pitch,
        });
    }
    let needed = u64::from(row_pitch)
        .saturating_mul(u64::from(rows.saturating_sub(1)))
        .saturating_add(u64::from(tight_pitch));
    let available = data.len() as u64;
    if available < needed {
        return Err(Error::Truncated {
            format: codec.name(),
            width,
            height,
            pitch: row_pitch,
            needed,
            available,
        });
    }
    let stride = row_pitch as usize;
    let mut rgba = vec![0u8; width as usize * height as usize * 4];
    let mut block = [[0u8; 4]; BLOCK_PIXELS];
    for row in 0..rows {
        let row_start = row as usize * stride;
        for column in 0..columns {
            let start = row_start + column as usize * block_bytes;
            let source = &data[start..start + block_bytes];
            match codec {
                BlockCodec::Bc1 => decode_bc1(source, &mut block),
                BlockCodec::Bc1Rgb => color_block(source, &mut block, true),
                BlockCodec::Bc2 => decode_bc2(source, &mut block),
                BlockCodec::Bc3 => decode_bc3(source, &mut block),
                BlockCodec::Bc4 => decode_bc4(source, &mut block),
                BlockCodec::Bc4Snorm => decode_bc4_snorm(source, &mut block),
                BlockCodec::Bc5 => decode_bc5(source, &mut block),
                BlockCodec::Bc5Snorm => decode_bc5_snorm(source, &mut block),
                BlockCodec::Bc7 => decode_bc7(source, &mut block),
            }
            let origin_x = column * BLOCK_WIDTH;
            let origin_y = row * BLOCK_HEIGHT;
            for y in 0..BLOCK_HEIGHT {
                let target_y = origin_y + y;
                if target_y >= height {
                    break;
                }
                for x in 0..BLOCK_WIDTH {
                    let target_x = origin_x + x;
                    if target_x >= width {
                        break;
                    }
                    let pixel = block[(y * BLOCK_WIDTH + x) as usize];
                    let target = (target_y as usize * width as usize + target_x as usize) * 4;
                    rgba[target..target + 4].copy_from_slice(&pixel);
                }
            }
        }
    }
    Ok(rgba)
}

fn u16_at(data: &[u8], offset: usize) -> u16 {
    u16::from_le_bytes([data[offset], data[offset + 1]])
}

fn u32_at(data: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
    ])
}

fn u64_at(data: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes([
        data[offset],
        data[offset + 1],
        data[offset + 2],
        data[offset + 3],
        data[offset + 4],
        data[offset + 5],
        data[offset + 6],
        data[offset + 7],
    ])
}

fn expand_565(value: u16) -> [u8; 3] {
    let red = u32::from((value >> 11) & 0x1f);
    let green = u32::from((value >> 5) & 0x3f);
    let blue = u32::from(value & 0x1f);
    [
        ((red * 527 + 23) >> 6) as u8,
        ((green * 259 + 33) >> 6) as u8,
        ((blue * 527 + 23) >> 6) as u8,
    ]
}

fn color_block(source: &[u8], block: &mut [[u8; 4]; BLOCK_PIXELS], opaque: bool) {
    let first = u16_at(source, 0);
    let second = u16_at(source, 2);
    let low = expand_565(first);
    let high = expand_565(second);
    let mut palette = [[0u8; 4]; 4];
    palette[0] = [low[0], low[1], low[2], 255];
    palette[1] = [high[0], high[1], high[2], 255];
    if first > second || opaque {
        palette[2] = [
            ((2 * u16::from(low[0]) + u16::from(high[0])) / 3) as u8,
            ((2 * u16::from(low[1]) + u16::from(high[1])) / 3) as u8,
            ((2 * u16::from(low[2]) + u16::from(high[2])) / 3) as u8,
            255,
        ];
        palette[3] = [
            ((u16::from(low[0]) + 2 * u16::from(high[0])) / 3) as u8,
            ((u16::from(low[1]) + 2 * u16::from(high[1])) / 3) as u8,
            ((u16::from(low[2]) + 2 * u16::from(high[2])) / 3) as u8,
            255,
        ];
    } else {
        palette[2] = [
            ((u16::from(low[0]) + u16::from(high[0])) / 2) as u8,
            ((u16::from(low[1]) + u16::from(high[1])) / 2) as u8,
            ((u16::from(low[2]) + u16::from(high[2])) / 2) as u8,
            255,
        ];
        palette[3] = [0, 0, 0, 0];
    }
    let mut indices = u32_at(source, 4);
    for pixel in block.iter_mut() {
        *pixel = palette[(indices & 0x03) as usize];
        indices >>= 2;
    }
}

fn decode_bc1(source: &[u8], block: &mut [[u8; 4]; BLOCK_PIXELS]) {
    color_block(source, block, false);
}

fn smooth_alpha_values(source: &[u8]) -> [u8; 8] {
    let packed = u64_at(source, 0);
    let mut alpha = [0u8; 8];
    alpha[0] = (packed & 0xff) as u8;
    alpha[1] = ((packed >> 8) & 0xff) as u8;
    if alpha[0] > alpha[1] {
        for index in 1..7u16 {
            let low = u16::from(alpha[0]) * (7 - index);
            let high = u16::from(alpha[1]) * index;
            alpha[index as usize + 1] = ((low + high) / 7) as u8;
        }
    } else {
        for index in 1..5u16 {
            let low = u16::from(alpha[0]) * (5 - index);
            let high = u16::from(alpha[1]) * index;
            alpha[index as usize + 1] = ((low + high) / 5) as u8;
        }
        alpha[6] = 0;
        alpha[7] = 255;
    }
    alpha
}

fn smooth_alpha(source: &[u8], block: &mut [[u8; 4]; BLOCK_PIXELS]) {
    let alpha = smooth_alpha_values(source);
    let mut indices = u64_at(source, 0) >> 16;
    for pixel in block.iter_mut() {
        pixel[3] = alpha[(indices & 0x07) as usize];
        indices >>= 3;
    }
}

fn decode_bc2(source: &[u8], block: &mut [[u8; 4]; BLOCK_PIXELS]) {
    color_block(&source[8..16], block, true);
    let mut alpha = u64_at(source, 0);
    for pixel in block.iter_mut() {
        pixel[3] = ((alpha & 0x0f) as u8) * 17;
        alpha >>= 4;
    }
}

fn decode_bc4(source: &[u8], block: &mut [[u8; 4]; BLOCK_PIXELS]) {
    let alpha = smooth_alpha_values(source);
    let mut indices = u64_at(source, 0) >> 16;
    for pixel in block.iter_mut() {
        let value = alpha[(indices & 0x07) as usize];
        *pixel = [value, value, value, 255];
        indices >>= 3;
    }
}

fn decode_bc5(source: &[u8], block: &mut [[u8; 4]; BLOCK_PIXELS]) {
    let red = smooth_alpha_values(&source[0..8]);
    let green = smooth_alpha_values(&source[8..16]);
    let mut red_indices = u64_at(source, 0) >> 16;
    let mut green_indices = u64_at(source, 8) >> 16;
    for pixel in block.iter_mut() {
        *pixel = [
            red[(red_indices & 0x07) as usize],
            green[(green_indices & 0x07) as usize],
            0,
            255,
        ];
        red_indices >>= 3;
        green_indices >>= 3;
    }
}

fn decode_bc3(source: &[u8], block: &mut [[u8; 4]; BLOCK_PIXELS]) {
    color_block(&source[8..16], block, true);
    smooth_alpha(&source[0..8], block);
}

fn snorm_bytes(value: i16) -> u8 {
    (((i32::from(value) + 127) * 255 + 127) / 254) as u8
}

fn signed_alpha_values(source: &[u8]) -> [i16; 8] {
    let packed = u64_at(source, 0);
    let first = i16::from((packed & 0xff) as u8 as i8);
    let second = i16::from(((packed >> 8) & 0xff) as u8 as i8);
    let mut alpha = [0i16; 8];
    alpha[0] = first;
    alpha[1] = second;
    if first > second {
        for index in 1..7i16 {
            alpha[index as usize + 1] = (first * (7 - index) + second * index) / 7;
        }
    } else {
        for index in 1..5i16 {
            alpha[index as usize + 1] = (first * (5 - index) + second * index) / 5;
        }
        alpha[6] = -127;
        alpha[7] = 127;
    }
    alpha
}

fn decode_bc4_snorm(source: &[u8], block: &mut [[u8; 4]; BLOCK_PIXELS]) {
    let alpha = signed_alpha_values(source);
    let mut indices = u64_at(source, 0) >> 16;
    for pixel in block.iter_mut() {
        let value = snorm_bytes(alpha[(indices & 0x07) as usize]);
        *pixel = [value, value, value, 255];
        indices >>= 3;
    }
}

fn decode_bc5_snorm(source: &[u8], block: &mut [[u8; 4]; BLOCK_PIXELS]) {
    let red = signed_alpha_values(&source[0..8]);
    let green = signed_alpha_values(&source[8..16]);
    let mut red_indices = u64_at(source, 0) >> 16;
    let mut green_indices = u64_at(source, 8) >> 16;
    for pixel in block.iter_mut() {
        *pixel = [
            snorm_bytes(red[(red_indices & 0x07) as usize]),
            snorm_bytes(green[(green_indices & 0x07) as usize]),
            0,
            255,
        ];
        red_indices >>= 3;
        green_indices >>= 3;
    }
}

struct Bitstream {
    low: u64,
    high: u64,
}

impl Bitstream {
    fn new(low: u64, high: u64) -> Self {
        Self { low, high }
    }

    fn read(&mut self, bits: u32) -> u32 {
        let mask = (1u64 << bits) - 1;
        let value = (self.low & mask) as u32;
        self.low >>= bits;
        self.low |= (self.high & mask) << (64 - bits);
        self.high >>= bits;
        value
    }

    fn bit(&mut self) -> u32 {
        self.read(1)
    }
}

const MODE_COLOR_BITS: [u32; 8] = [4, 6, 5, 7, 5, 7, 7, 5];
const MODE_ALPHA_BITS: [u32; 8] = [0, 0, 0, 0, 6, 8, 7, 5];
const MODE_HAS_P_BITS: u32 = 0b1100_1011;

const WEIGHT_2: [u32; 4] = [0, 21, 43, 64];
const WEIGHT_3: [u32; 8] = [0, 9, 18, 27, 37, 46, 55, 64];
const WEIGHT_4: [u32; 16] = [0, 4, 9, 13, 17, 21, 26, 30, 34, 38, 43, 47, 51, 55, 60, 64];

const PARTITION_2: [[u8; BLOCK_PIXELS]; 64] = [
    [128, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 129],
    [128, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 129],
    [128, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 129],
    [128, 0, 0, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 129],
    [128, 0, 1, 1, 0, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 129],
    [128, 0, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 1, 1, 129],
    [128, 0, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 129],
    [128, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 1, 129],
    [128, 1, 129, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [128, 0, 0, 0, 0, 0, 0, 0, 129, 0, 0, 0, 1, 1, 1, 0],
    [128, 1, 129, 1, 0, 0, 1, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [128, 0, 129, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0],
    [128, 0, 0, 0, 1, 0, 0, 0, 129, 1, 0, 0, 1, 1, 1, 0],
    [128, 0, 0, 0, 0, 0, 0, 0, 129, 0, 0, 0, 1, 1, 0, 0],
    [128, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0, 129],
    [128, 0, 129, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0],
    [128, 0, 0, 0, 1, 0, 0, 0, 129, 0, 0, 0, 1, 1, 0, 0],
    [128, 1, 129, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0],
    [128, 0, 129, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0],
    [128, 0, 0, 1, 0, 1, 1, 1, 129, 1, 1, 0, 1, 0, 0, 0],
    [128, 0, 0, 0, 1, 1, 1, 1, 129, 1, 1, 1, 0, 0, 0, 0],
    [128, 1, 129, 1, 0, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0],
    [128, 0, 129, 1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0],
    [128, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 129],
    [128, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 129],
    [128, 1, 0, 1, 1, 0, 129, 0, 0, 1, 0, 1, 1, 0, 1, 0],
    [128, 0, 1, 1, 0, 0, 1, 1, 129, 1, 0, 0, 1, 1, 0, 0],
    [128, 0, 129, 1, 1, 1, 0, 0, 0, 0, 1, 1, 1, 1, 0, 0],
    [128, 1, 0, 1, 0, 1, 0, 1, 129, 0, 1, 0, 1, 0, 1, 0],
    [128, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 129],
    [128, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 0, 1, 0, 129],
    [128, 1, 129, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 1, 0],
    [128, 0, 0, 1, 0, 0, 1, 1, 129, 1, 0, 0, 1, 0, 0, 0],
    [128, 0, 129, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 1, 0, 0],
    [128, 0, 129, 1, 1, 0, 1, 1, 1, 1, 0, 1, 1, 1, 0, 0],
    [128, 1, 129, 0, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0],
    [128, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 0, 0, 1, 129],
    [128, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 0, 129],
    [128, 0, 0, 0, 0, 1, 129, 0, 0, 1, 1, 0, 0, 0, 0, 0],
    [128, 1, 0, 0, 1, 1, 129, 0, 0, 1, 0, 0, 0, 0, 0, 0],
    [128, 0, 129, 0, 0, 1, 1, 1, 0, 0, 1, 0, 0, 0, 0, 0],
    [128, 0, 0, 0, 0, 0, 129, 0, 0, 1, 1, 1, 0, 0, 1, 0],
    [128, 0, 0, 0, 0, 1, 0, 0, 129, 1, 1, 0, 0, 1, 0, 0],
    [128, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 129],
    [128, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 0, 0, 129],
    [128, 1, 129, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1, 0, 0],
    [128, 0, 129, 1, 1, 0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0],
    [128, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 0, 129],
    [128, 1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1, 0, 0, 129],
    [128, 1, 1, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0, 0, 129],
    [128, 0, 0, 1, 1, 0, 0, 0, 1, 1, 1, 0, 0, 1, 1, 129],
    [128, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 1, 0, 0, 1, 129],
    [128, 0, 129, 1, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0],
    [128, 0, 129, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0],
    [128, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1, 1, 0, 1, 1, 129],
];

const PARTITION_3: [[u8; BLOCK_PIXELS]; 64] = [
    [128, 0, 1, 129, 0, 0, 1, 1, 0, 2, 2, 1, 2, 2, 2, 130],
    [128, 0, 0, 129, 0, 0, 1, 1, 130, 2, 1, 1, 2, 2, 2, 1],
    [128, 0, 0, 0, 2, 0, 0, 1, 130, 2, 1, 1, 2, 2, 1, 129],
    [128, 2, 2, 130, 0, 0, 2, 2, 0, 0, 1, 1, 0, 1, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 0, 129, 1, 2, 2, 1, 1, 2, 130],
    [128, 0, 1, 129, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 2, 130],
    [128, 0, 2, 130, 0, 0, 2, 2, 1, 1, 1, 1, 1, 1, 1, 129],
    [128, 0, 1, 1, 0, 0, 1, 1, 130, 2, 1, 1, 2, 2, 1, 129],
    [128, 0, 0, 0, 0, 0, 0, 0, 129, 1, 1, 1, 2, 2, 2, 130],
    [128, 0, 0, 0, 1, 1, 1, 1, 129, 1, 1, 1, 2, 2, 2, 130],
    [128, 0, 0, 0, 1, 1, 129, 1, 2, 2, 2, 2, 2, 2, 2, 130],
    [128, 0, 1, 2, 0, 0, 129, 2, 0, 0, 1, 2, 0, 0, 1, 130],
    [128, 1, 1, 2, 0, 1, 129, 2, 0, 1, 1, 2, 0, 1, 1, 130],
    [128, 1, 2, 2, 0, 129, 2, 2, 0, 1, 2, 2, 0, 1, 2, 130],
    [128, 0, 1, 129, 0, 1, 1, 2, 1, 1, 2, 2, 1, 2, 2, 130],
    [128, 0, 1, 129, 2, 0, 0, 1, 130, 2, 0, 0, 2, 2, 2, 0],
    [128, 0, 0, 129, 0, 0, 1, 1, 0, 1, 1, 2, 1, 1, 2, 130],
    [128, 1, 1, 129, 0, 0, 1, 1, 130, 0, 0, 1, 2, 2, 0, 0],
    [128, 0, 0, 0, 1, 1, 2, 2, 129, 1, 2, 2, 1, 1, 2, 130],
    [128, 0, 2, 130, 0, 0, 2, 2, 0, 0, 2, 2, 1, 1, 1, 129],
    [128, 1, 1, 129, 0, 1, 1, 1, 0, 2, 2, 2, 0, 2, 2, 130],
    [128, 0, 0, 129, 0, 0, 0, 1, 130, 2, 2, 1, 2, 2, 2, 1],
    [128, 0, 0, 0, 0, 0, 129, 1, 0, 1, 2, 2, 0, 1, 2, 130],
    [128, 0, 0, 0, 1, 1, 0, 0, 130, 2, 129, 0, 2, 2, 1, 0],
    [128, 1, 2, 130, 0, 129, 2, 2, 0, 0, 1, 1, 0, 0, 0, 0],
    [128, 0, 1, 2, 0, 0, 1, 2, 129, 1, 2, 2, 2, 2, 2, 130],
    [128, 1, 1, 0, 1, 2, 130, 1, 129, 2, 2, 1, 0, 1, 1, 0],
    [128, 0, 0, 0, 0, 1, 129, 0, 1, 2, 130, 1, 1, 2, 2, 1],
    [128, 0, 2, 2, 1, 1, 0, 2, 129, 1, 0, 2, 0, 0, 2, 130],
    [128, 1, 1, 0, 0, 129, 1, 0, 2, 0, 0, 2, 2, 2, 2, 130],
    [128, 0, 1, 1, 0, 1, 2, 2, 0, 1, 130, 2, 0, 0, 1, 129],
    [128, 0, 0, 0, 2, 0, 0, 0, 130, 2, 1, 1, 2, 2, 2, 129],
    [128, 0, 0, 0, 0, 0, 0, 2, 129, 1, 2, 2, 1, 2, 2, 130],
    [128, 2, 2, 130, 0, 0, 2, 2, 0, 0, 1, 2, 0, 0, 1, 129],
    [128, 0, 1, 129, 0, 0, 1, 2, 0, 0, 2, 2, 0, 2, 2, 130],
    [128, 1, 2, 0, 0, 129, 2, 0, 0, 1, 130, 0, 0, 1, 2, 0],
    [128, 0, 0, 0, 1, 1, 129, 1, 2, 2, 130, 2, 0, 0, 0, 0],
    [128, 1, 2, 0, 1, 2, 0, 1, 130, 0, 129, 2, 0, 1, 2, 0],
    [128, 1, 2, 0, 2, 0, 1, 2, 129, 130, 0, 1, 0, 1, 2, 0],
    [128, 0, 1, 1, 2, 2, 0, 0, 1, 1, 130, 2, 0, 0, 1, 129],
    [128, 0, 1, 1, 1, 1, 130, 2, 2, 2, 0, 0, 0, 0, 1, 129],
    [128, 1, 0, 129, 0, 1, 0, 1, 2, 2, 2, 2, 2, 2, 2, 130],
    [128, 0, 0, 0, 0, 0, 0, 0, 130, 1, 2, 1, 2, 1, 2, 129],
    [128, 0, 2, 2, 1, 129, 2, 2, 0, 0, 2, 2, 1, 1, 2, 130],
    [128, 0, 2, 130, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 1, 129],
    [128, 2, 2, 0, 1, 2, 130, 1, 0, 2, 2, 0, 1, 2, 2, 129],
    [128, 1, 0, 1, 2, 2, 130, 2, 2, 2, 2, 2, 0, 1, 0, 129],
    [128, 0, 0, 0, 2, 1, 2, 1, 130, 1, 2, 1, 2, 1, 2, 129],
    [128, 1, 0, 129, 0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 130],
    [128, 2, 2, 130, 0, 1, 1, 1, 0, 2, 2, 2, 0, 1, 1, 129],
    [128, 0, 0, 2, 1, 129, 1, 2, 0, 0, 0, 2, 1, 1, 1, 130],
    [128, 0, 0, 0, 2, 129, 1, 2, 2, 1, 1, 2, 2, 1, 1, 130],
    [128, 2, 2, 2, 0, 129, 1, 1, 0, 1, 1, 1, 0, 2, 2, 130],
    [128, 0, 0, 2, 1, 1, 1, 2, 129, 1, 1, 2, 0, 0, 0, 130],
    [128, 1, 1, 0, 0, 129, 1, 0, 0, 1, 1, 0, 2, 2, 2, 130],
    [128, 0, 0, 0, 0, 0, 0, 0, 2, 1, 129, 2, 2, 1, 1, 130],
    [128, 1, 1, 0, 0, 129, 1, 0, 2, 2, 2, 2, 2, 2, 2, 130],
    [128, 0, 2, 2, 0, 0, 1, 1, 0, 0, 129, 1, 0, 0, 2, 130],
    [128, 0, 2, 2, 1, 1, 2, 2, 129, 1, 2, 2, 0, 0, 2, 130],
    [128, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 129, 1, 130],
    [128, 0, 0, 130, 0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 129],
    [128, 2, 2, 2, 1, 2, 2, 2, 0, 2, 2, 2, 129, 2, 2, 130],
    [128, 1, 0, 129, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 130],
    [128, 1, 1, 129, 2, 0, 1, 1, 130, 2, 0, 1, 2, 2, 2, 0],
];

fn expand_endpoint(value: u32, bits: u32, p_bit: bool) -> u8 {
    let precision = bits + u32::from(p_bit);
    let shifted = value << (8 - precision);
    (shifted | (shifted >> precision)) as u8
}

fn interpolate(low: u8, high: u8, weights: &[u32], index: u32) -> u8 {
    let weight = weights[index as usize];
    ((u32::from(low) * (64 - weight) + u32::from(high) * weight + 32) >> 6) as u8
}

fn decode_bc7(source: &[u8], block: &mut [[u8; 4]; BLOCK_PIXELS]) {
    let mut stream = Bitstream::new(u64_at(source, 0), u64_at(source, 8));
    let mut mode = 0;
    while mode < 8 && stream.bit() == 0 {
        mode += 1;
    }
    if mode >= 8 {
        *block = [[0u8; 4]; BLOCK_PIXELS];
        return;
    }
    let mut partition = 0;
    let mut partitions = 1;
    if matches!(mode, 0 | 1 | 2 | 3 | 7) {
        partitions = if matches!(mode, 0 | 2) { 3 } else { 2 };
        partition = stream.read(if mode == 0 { 4 } else { 6 });
    }
    let endpoints = partitions * 2;
    let mut rotation = 0;
    let mut index_selection = 0;
    if matches!(mode, 4 | 5) {
        rotation = stream.read(2);
        if mode == 4 {
            index_selection = stream.bit();
        }
    }
    let color_bits = MODE_COLOR_BITS[mode as usize];
    let alpha_bits = MODE_ALPHA_BITS[mode as usize];
    let mut values = [[0u32; 4]; 6];
    for channel in 0..3 {
        for endpoint in values.iter_mut().take(endpoints as usize) {
            endpoint[channel] = stream.read(color_bits);
        }
    }
    if alpha_bits > 0 {
        for endpoint in values.iter_mut().take(endpoints as usize) {
            endpoint[3] = stream.read(alpha_bits);
        }
    }
    let has_p_bits = (MODE_HAS_P_BITS >> mode) & 1 != 0;
    if matches!(mode, 0 | 1 | 3 | 6 | 7) {
        for endpoint in values.iter_mut().take(endpoints as usize) {
            for component in endpoint.iter_mut() {
                *component <<= 1;
            }
        }
        if mode == 1 {
            let first = stream.bit();
            let second = stream.bit();
            for component in 0..3 {
                values[0][component] |= first;
                values[1][component] |= first;
                values[2][component] |= second;
                values[3][component] |= second;
            }
        } else if has_p_bits {
            for endpoint in values.iter_mut().take(endpoints as usize) {
                let bit = stream.bit();
                for component in endpoint.iter_mut() {
                    *component |= bit;
                }
            }
        }
    }
    let mut palette = [[0u8; 4]; 6];
    for (index, endpoint) in values.iter().enumerate().take(endpoints as usize) {
        for component in 0..3 {
            palette[index][component] =
                expand_endpoint(endpoint[component], color_bits, has_p_bits);
        }
        palette[index][3] = if alpha_bits == 0 {
            255
        } else {
            expand_endpoint(endpoint[3], alpha_bits, has_p_bits)
        };
    }
    let index_bits = match mode {
        0 | 1 => 3,
        6 => 4,
        _ => 2,
    };
    let secondary_bits = match mode {
        4 => 3,
        5 => 2,
        _ => 0,
    };
    let weights: &[u32] = match index_bits {
        2 => &WEIGHT_2,
        3 => &WEIGHT_3,
        _ => &WEIGHT_4,
    };
    let secondary_weights: &[u32] = if secondary_bits == 2 {
        &WEIGHT_2
    } else {
        &WEIGHT_3
    };
    let mut indices = [0u32; BLOCK_PIXELS];
    for (position, slot) in indices.iter_mut().enumerate() {
        let fixup = if partitions == 1 {
            position == 0
        } else {
            let entry = subset_table(partitions, partition)[position];
            entry & 0x80 != 0
        };
        let bits = if fixup { index_bits - 1 } else { index_bits };
        *slot = stream.read(bits);
    }
    for (position, pixel) in block.iter_mut().enumerate() {
        let subset = partition_of(partitions, partition, position) as usize;
        let primary = indices[position];
        let (mut red, mut green, mut blue, mut alpha);
        if secondary_bits == 0 {
            let low = &palette[subset * 2];
            let high = &palette[subset * 2 + 1];
            red = interpolate(low[0], high[0], weights, primary);
            green = interpolate(low[1], high[1], weights, primary);
            blue = interpolate(low[2], high[2], weights, primary);
            alpha = interpolate(low[3], high[3], weights, primary);
        } else {
            let bits = if position == 0 {
                secondary_bits - 1
            } else {
                secondary_bits
            };
            let secondary = stream.read(bits);
            let low = &palette[subset * 2];
            let high = &palette[subset * 2 + 1];
            if index_selection == 0 {
                red = interpolate(low[0], high[0], weights, primary);
                green = interpolate(low[1], high[1], weights, primary);
                blue = interpolate(low[2], high[2], weights, primary);
                alpha = interpolate(low[3], high[3], secondary_weights, secondary);
            } else {
                red = interpolate(low[0], high[0], secondary_weights, secondary);
                green = interpolate(low[1], high[1], secondary_weights, secondary);
                blue = interpolate(low[2], high[2], secondary_weights, secondary);
                alpha = interpolate(low[3], high[3], weights, primary);
            }
        }
        match rotation {
            1 => std::mem::swap(&mut alpha, &mut red),
            2 => std::mem::swap(&mut alpha, &mut green),
            3 => std::mem::swap(&mut alpha, &mut blue),
            _ => {}
        }
        *pixel = [red, green, blue, alpha];
    }
}

fn subset_table(partitions: u32, partition: u32) -> &'static [u8; BLOCK_PIXELS] {
    if partitions == 2 {
        &PARTITION_2[partition as usize]
    } else {
        &PARTITION_3[partition as usize]
    }
}

fn partition_of(partitions: u32, partition: u32, position: usize) -> u32 {
    if partitions == 1 {
        return 0;
    }
    u32::from(subset_table(partitions, partition)[position] & 0x03)
}
