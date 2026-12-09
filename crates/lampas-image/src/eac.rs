const MODIFIER_TABLES: [[i32; 8]; 16] = [
    [-3, -6, -9, -15, 2, 5, 8, 14],
    [-3, -7, -10, -13, 2, 6, 9, 12],
    [-2, -5, -8, -13, 1, 4, 7, 12],
    [-2, -4, -6, -13, 1, 3, 5, 12],
    [-3, -6, -8, -12, 2, 5, 7, 11],
    [-3, -7, -9, -11, 2, 6, 8, 10],
    [-4, -7, -8, -11, 3, 6, 7, 10],
    [-3, -5, -8, -11, 2, 4, 7, 10],
    [-2, -6, -8, -10, 1, 5, 7, 9],
    [-2, -5, -8, -10, 1, 4, 7, 9],
    [-2, -4, -8, -10, 1, 3, 7, 9],
    [-2, -5, -7, -10, 1, 4, 6, 9],
    [-3, -4, -7, -10, 2, 3, 6, 9],
    [-1, -2, -3, -10, 0, 1, 2, 9],
    [-4, -6, -8, -9, 3, 5, 7, 8],
    [-3, -5, -7, -9, 2, 4, 6, 8],
];

fn unsigned_word(block: u64, index: usize) -> i32 {
    let base = (block >> 56) as i32;
    let multiplier = ((block >> 52) & 0xf) as i32;
    let table = MODIFIER_TABLES[((block >> 48) & 0xf) as usize];
    let modifier = table[((block >> (45 - 3 * index)) & 7) as usize];
    let term = if multiplier == 0 {
        modifier
    } else {
        modifier * multiplier * 8
    };
    (base * 8 + 4 + term).clamp(0, 2047)
}

fn signed_word(block: u64, index: usize) -> i32 {
    let base = (block >> 56) as u8 as i8;
    let base = if base == i8::MIN { -127 } else { base } as i32;
    let multiplier = ((block >> 52) & 0xf) as i32;
    let table = MODIFIER_TABLES[((block >> 48) & 0xf) as usize];
    let modifier = table[((block >> (45 - 3 * index)) & 7) as usize];
    let term = if multiplier == 0 {
        modifier
    } else {
        modifier * multiplier * 8
    };
    (base * 8 + term).clamp(-1023, 1023)
}

fn index_of(x: usize, y: usize) -> usize {
    x * 4 + y
}

fn assemble(source: &[u8]) -> u64 {
    let mut word = 0u64;
    for byte in &source[..8] {
        word = (word << 8) | u64::from(*byte);
    }
    word
}

pub(crate) fn decode_r11(source: &[u8], signed: bool, scratch: &mut [[f32; 4]]) {
    let word = assemble(source);
    for x in 0..4usize {
        for y in 0..4usize {
            let value = match signed {
                true => signed_word(word, index_of(x, y)) as f32 / 1023.0,
                false => unsigned_word(word, index_of(x, y)) as f32 / 2047.0,
            };
            scratch[y * 4 + x] = [value, value, value, 1.0];
        }
    }
}

pub(crate) fn decode_rg11(source: &[u8], signed: bool, scratch: &mut [[f32; 4]]) {
    let red = assemble(source);
    let green = assemble(&source[8..]);
    for x in 0..4usize {
        for y in 0..4usize {
            let index = index_of(x, y);
            let (red_value, green_value) = match signed {
                true => (
                    signed_word(red, index) as f32 / 1023.0,
                    signed_word(green, index) as f32 / 1023.0,
                ),
                false => (
                    unsigned_word(red, index) as f32 / 2047.0,
                    unsigned_word(green, index) as f32 / 2047.0,
                ),
            };
            scratch[y * 4 + x] = [red_value, green_value, 0.0, 1.0];
        }
    }
}
