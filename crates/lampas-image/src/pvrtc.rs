use crate::error::{Error, Result};

const WEIGHTS_STANDARD: [u32; 4] = [0, 3, 5, 8];

#[derive(Clone, Copy, Default)]
struct Endpoint {
    red: u32,
    green: u32,
    blue: u32,
    alpha: u32,
}

impl Endpoint {
    fn channel(self, index: usize) -> u32 {
        match index {
            0 => self.red,
            1 => self.green,
            2 => self.blue,
            _ => self.alpha,
        }
    }
}

fn expand4to5(value: u32) -> u32 {
    (value << 1) | (value >> 3)
}

fn color_a(half: u32) -> Endpoint {
    if half & 0x8000 != 0 {
        Endpoint {
            red: (half >> 10) & 0x1f,
            green: (half >> 5) & 0x1f,
            blue: expand4to5((half >> 1) & 0xf),
            alpha: 0xf,
        }
    } else {
        Endpoint {
            red: expand4to5((half >> 8) & 0xf),
            green: expand4to5((half >> 4) & 0xf),
            blue: ((half >> 1) & 0x7) << 2 | (((half >> 1) & 0x7) >> 1),
            alpha: ((half >> 12) & 0x7) << 1,
        }
    }
}

fn color_b(half: u32) -> Endpoint {
    if half & 0x8000 != 0 {
        Endpoint {
            red: (half >> 10) & 0x1f,
            green: (half >> 5) & 0x1f,
            blue: half & 0x1f,
            alpha: 0xf,
        }
    } else {
        Endpoint {
            red: expand4to5((half >> 8) & 0xf),
            green: expand4to5((half >> 4) & 0xf),
            blue: expand4to5(half & 0xf),
            alpha: ((half >> 12) & 0x7) << 1,
        }
    }
}

fn morton(x: u32, y: u32, width: u32, height: u32) -> u32 {
    let min_dimension = width.min(height);
    let mut offset = 0u32;
    let mut shift = 0u32;
    let mut mask = 1u32;
    while mask < min_dimension {
        offset |= ((y & mask) | ((x & mask) << 1)) << shift;
        shift += 1;
        mask <<= 1;
    }
    offset | (((x | y) >> shift) << (shift * 2))
}

struct Grid<T> {
    width: u32,
    cells: Vec<T>,
}

impl<T: Copy> Grid<T> {
    fn at(&self, x: u32, y: u32) -> T {
        self.cells[(y * self.width + x) as usize]
    }
}

fn interpolate(image: &Grid<Endpoint>, x: u32, y: u32, wide: bool, channel: usize) -> u32 {
    let period: i32 = if wide { 8 } else { 4 };
    let shift: i32 = if wide { 4 } else { 2 };
    let xm = x as i32 - shift;
    let ym = y as i32 - 2;
    let xl = xm.div_euclid(period);
    let xr = xm.rem_euclid(period) as u32;
    let yl = ym.div_euclid(4);
    let yr = ym.rem_euclid(4) as u32;
    let gw = image.width as i32;
    let gh = (image.cells.len() as u32 / image.width) as i32;
    let x0 = xl.rem_euclid(gw) as u32;
    let x1 = (xl + 1).rem_euclid(gw) as u32;
    let y0 = yl.rem_euclid(gh) as u32;
    let y1 = (yl + 1).rem_euclid(gh) as u32;
    let c00 = image.at(x0, y0).channel(channel);
    let c10 = image.at(x1, y0).channel(channel);
    let c01 = image.at(x0, y1).channel(channel);
    let c11 = image.at(x1, y1).channel(channel);
    let xs = period as u32;
    let ys = 4u32;
    let total =
        c00 * (xs - xr) * (ys - yr) + c10 * xr * (ys - yr) + c01 * (xs - xr) * yr + c11 * xr * yr;
    match (wide, channel == 3) {
        (false, false) => total / 2 + total / 64,
        (false, true) => total + total / 16,
        (true, false) => total / 4 + total / 128,
        (true, true) => total / 2 + total / 32,
    }
}

fn unpack4(word_mod: u32, punch_mode: bool, lattice: &mut [u8], stride: u32, ox: u32, oy: u32) {
    for yy in 0..4u32 {
        for xx in 0..4u32 {
            let value = (word_mod >> (2 * (yy * 4 + xx))) & 3;
            let (weight, punch) = if punch_mode {
                match value {
                    0 => (0u32, false),
                    1 => (4, false),
                    2 => (4, true),
                    _ => (8, false),
                }
            } else {
                (WEIGHTS_STANDARD[value as usize], false)
            };
            let index = ((oy + yy) * stride + ox + xx) as usize;
            lattice[index] = weight as u8 | ((punch as u8) << 4);
        }
    }
}

fn unpack2(word_mod: u32, color: u32, lattice: &mut [u8], stride: u32, ox: u32, oy: u32) -> u8 {
    if color & 1 == 0 {
        for yy in 0..4u32 {
            for xx in 0..8u32 {
                let bit = (word_mod >> (yy * 8 + xx)) & 1;
                lattice[((oy + yy) * stride + ox + xx) as usize] = (bit * 8) as u8;
            }
        }
        return 0;
    }
    let mut bits = word_mod;
    let mode = if bits & 1 != 0 {
        let mode = if bits & (1 << 20) != 0 { 3u8 } else { 2u8 };
        bits = (bits & !(1 << 20)) | (((bits >> 21) & 1) << 20);
        mode
    } else {
        1u8
    };
    bits = (bits & !1) | ((bits >> 1) & 1);
    let mut consumed = 0u32;
    for yy in 0..4u32 {
        for xx in 0..8u32 {
            if (xx ^ yy) & 1 == 0 {
                let value = (bits >> consumed) & 3;
                consumed += 2;
                lattice[((oy + yy) * stride + ox + xx) as usize] =
                    WEIGHTS_STANDARD[value as usize] as u8;
            }
        }
    }
    mode
}

struct WeightQuery<'a> {
    lattice: &'a [u8],
    lattice_width: u32,
    lattice_height: u32,
    wide: bool,
    modes: &'a [u8],
    word_columns: u32,
}

impl WeightQuery<'_> {
    fn stored(&self, gx: u32, gy: u32) -> u32 {
        let x = gx % self.lattice_width;
        let y = gy % self.lattice_height;
        u32::from(self.lattice[(y * self.lattice_width + x) as usize]) & 0xf
    }

    fn weight(&self, x: u32, y: u32) -> (u32, bool) {
        if !self.wide {
            let value = self.lattice[(y * self.lattice_width + x) as usize];
            return (u32::from(value & 0xf), value & 0x10 != 0);
        }
        let xo = x % 8;
        let yo = y % 4;
        if (xo ^ yo) & 1 == 0 {
            return (self.stored(x, y), false);
        }
        let word = (y / 4) * self.word_columns + x / 8;
        let mode = self.modes[word as usize];
        let left = self.stored(x.wrapping_sub(1).min(self.lattice_width - 1), y);
        let right = self.stored((x + 1) % self.lattice_width, y);
        let up = self.stored(x, y.wrapping_sub(1).min(self.lattice_height - 1));
        let down = self.stored(x, (y + 1) % self.lattice_height);
        let weight = match mode {
            1 => (left + right + up + down + 2) >> 2,
            2 => (left + right + 1) >> 1,
            3 => (up + down + 1) >> 1,
            _ => self.stored(x, y),
        };
        (weight, false)
    }
}

pub(crate) fn decode_pvrtc1_rgba8(
    format: &'static str,
    data: &[u8],
    width: u32,
    height: u32,
    bpp2: bool,
) -> Result<Vec<u8>> {
    if width == 0 || height == 0 || !width.is_power_of_two() || !height.is_power_of_two() {
        return Err(Error::NonPowerOfTwo {
            format,
            width,
            height,
        });
    }
    let block_width = if bpp2 { 8u32 } else { 4u32 };
    let logical_columns = width.div_ceil(block_width);
    let logical_rows = height.div_ceil(4);
    let physical_columns = logical_columns.max(2);
    let physical_rows = logical_rows.max(2);
    let needed = physical_columns as usize * physical_rows as usize * 8;
    if data.len() < needed {
        return Err(Error::Truncated {
            format,
            width,
            height,
            pitch: 0,
            needed: needed as u64,
            available: data.len() as u64,
        });
    }
    let word_count = (physical_columns * physical_rows) as usize;
    let mut endpoints_a = Grid {
        width: logical_columns,
        cells: vec![Endpoint::default(); (logical_columns * logical_rows) as usize],
    };
    let mut endpoints_b = Grid {
        width: logical_columns,
        cells: vec![Endpoint::default(); (logical_columns * logical_rows) as usize],
    };
    let mut words = vec![(0u32, 0u32); word_count];
    for x in 0..physical_columns {
        for y in 0..physical_rows {
            let index = morton(x, y, physical_columns, physical_rows) as usize;
            let base = index * 8;
            let modulation =
                u32::from_le_bytes([data[base], data[base + 1], data[base + 2], data[base + 3]]);
            let color = u32::from_le_bytes([
                data[base + 4],
                data[base + 5],
                data[base + 6],
                data[base + 7],
            ]);
            if x < logical_columns && y < logical_rows {
                let cell = (y * logical_columns + x) as usize;
                endpoints_a.cells[cell] = color_a(color & 0xffff);
                endpoints_b.cells[cell] = color_b((color >> 16) & 0xffff);
                words[(y * physical_columns + x) as usize] = (modulation, color);
            }
        }
    }
    let lattice_width = logical_columns * block_width;
    let lattice_height = logical_rows * 4;
    let mut lattice = vec![0u8; (lattice_width * lattice_height) as usize];
    let mut modes = vec![0u8; (logical_columns * logical_rows) as usize];
    for x in 0..logical_columns {
        for y in 0..logical_rows {
            let (modulation, color) = words[(y * physical_columns + x) as usize];
            if bpp2 {
                modes[(y * logical_columns + x) as usize] =
                    unpack2(modulation, color, &mut lattice, lattice_width, x * 8, y * 4);
            } else {
                unpack4(
                    modulation,
                    color & 1 != 0,
                    &mut lattice,
                    lattice_width,
                    x * 4,
                    y * 4,
                );
            }
        }
    }
    let query = WeightQuery {
        lattice: &lattice,
        lattice_width,
        lattice_height,
        wide: bpp2,
        modes: &modes,
        word_columns: logical_columns,
    };
    let mut image = vec![0u8; width as usize * height as usize * 4];
    for y in 0..height {
        for x in 0..width {
            let (weight, punch) = query.weight(x, y);
            let base = (y * width + x) as usize * 4;
            for channel in 0..4 {
                let a = interpolate(&endpoints_a, x, y, bpp2, channel);
                let b = interpolate(&endpoints_b, x, y, bpp2, channel);
                let blended = (a * (8 - weight) + b * weight) / 8;
                image[base + channel] = if channel == 3 && punch {
                    0
                } else {
                    blended as u8
                };
            }
        }
    }
    Ok(image)
}

pub fn decode_pvrtc1(
    surface: &[u8],
    width: u32,
    height: u32,
    bpp2: bool,
    srgb: bool,
) -> Result<Vec<f32>> {
    let bytes = decode_pvrtc1_rgba8("PVRTC1", surface, width, height, bpp2)?;
    let mut out = vec![0f32; bytes.len()];
    for (index, byte) in bytes.iter().enumerate() {
        let encoded = f32::from(*byte) / 255.0;
        out[index] = if srgb && index % 4 < 3 {
            crate::format::srgb_to_linear(encoded)
        } else {
            encoded
        };
    }
    Ok(out)
}
