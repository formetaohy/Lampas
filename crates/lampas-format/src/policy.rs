use std::cell::RefCell;

pub const LONG_DISTANCE_MIN_BYTES: usize = 1 << 20;
pub const WINDOW_LOG: u32 = 27;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Policy {
    pub level: i32,
    pub threshold: usize,
    pub long_distance: bool,
}

const COMMAND: Policy = Policy {
    level: 3,
    threshold: 96,
    long_distance: false,
};
const GEOMETRY: Policy = Policy {
    level: 3,
    threshold: 512,
    long_distance: true,
};
const TEXTURE: Policy = Policy {
    level: 3,
    threshold: 4096,
    long_distance: false,
};
const METADATA: Policy = Policy {
    level: 6,
    threshold: 96,
    long_distance: false,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Category {
    Command,
    Geometry,
    Texture,
    Metadata,
}

impl Category {
    pub const fn policy(self) -> Policy {
        match self {
            Self::Command => COMMAND,
            Self::Geometry => GEOMETRY,
            Self::Texture => TEXTURE,
            Self::Metadata => METADATA,
        }
    }

    pub const fn code(self) -> u8 {
        match self {
            Self::Command => 0,
            Self::Geometry => 1,
            Self::Texture => 2,
            Self::Metadata => 3,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Command),
            1 => Some(Self::Geometry),
            2 => Some(Self::Texture),
            3 => Some(Self::Metadata),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Command => "command",
            Self::Geometry => "geometry",
            Self::Texture => "texture",
            Self::Metadata => "metadata",
        }
    }

    pub const ALL: [Category; 4] = [
        Category::Command,
        Category::Geometry,
        Category::Texture,
        Category::Metadata,
    ];
}

struct Compressor {
    category: Category,
    long_distance: bool,
    window_log: u32,
    inner: zstd::bulk::Compressor<'static>,
}

thread_local! {
    static COMPRESSORS: RefCell<Vec<Compressor>> = const { RefCell::new(Vec::new()) };
}

pub fn window_log_for(payload_len: usize) -> u32 {
    let mut log = 10u32;
    let mut capacity = 1usize << log;
    while capacity < payload_len && log < WINDOW_LOG {
        capacity <<= 1;
        log += 1;
    }
    log
}

fn with_compressor<T>(
    category: Category,
    long_distance: bool,
    window_log: u32,
    apply: impl FnOnce(&mut zstd::bulk::Compressor<'static>) -> std::io::Result<T>,
) -> std::io::Result<T> {
    COMPRESSORS.with(|slot| {
        let mut compressors = slot.borrow_mut();
        let position = compressors
            .iter()
            .position(|entry| entry.category == category && entry.long_distance == long_distance);
        let index = match position {
            Some(index) => {
                let entry = &mut compressors[index];
                if long_distance && entry.window_log != window_log {
                    entry.inner.window_log(window_log)?;
                    entry.window_log = window_log;
                }
                index
            }
            None => {
                let mut inner = zstd::bulk::Compressor::new(category.policy().level)?;
                inner.include_checksum(false)?;
                if long_distance {
                    inner.long_distance_matching(true)?;
                    inner.window_log(window_log)?;
                }
                compressors.push(Compressor {
                    category,
                    long_distance,
                    window_log,
                    inner,
                });
                compressors.len() - 1
            }
        };
        apply(&mut compressors[index].inner)
    })
}

pub fn compress(category: Category, payload: &[u8]) -> std::io::Result<Option<Vec<u8>>> {
    let policy = category.policy();
    if payload.len() < policy.threshold {
        return Ok(None);
    }
    let long_distance = policy.long_distance && payload.len() >= LONG_DISTANCE_MIN_BYTES;
    let window_log = window_log_for(payload.len());
    let compressed = with_compressor(category, long_distance, window_log, |inner| {
        inner.compress(payload)
    })?;
    Ok((compressed.len() < payload.len()).then_some(compressed))
}
