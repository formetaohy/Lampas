#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ClearValue {
    Float([f32; 4]),
    Uint([u32; 4]),
    Sint([i32; 4]),
    DepthStencil { depth: f32, stencil: u32 },
}

impl Default for ClearValue {
    fn default() -> Self {
        Self::ZERO
    }
}

impl ClearValue {
    pub const ZERO: Self = Self::Float([0.0, 0.0, 0.0, 0.0]);

    pub fn color(self) -> Option<[f64; 4]> {
        match self {
            Self::Float(value) => Some([
                f64::from(value[0]),
                f64::from(value[1]),
                f64::from(value[2]),
                f64::from(value[3]),
            ]),
            Self::Uint(value) => Some([
                f64::from(value[0]),
                f64::from(value[1]),
                f64::from(value[2]),
                f64::from(value[3]),
            ]),
            Self::Sint(value) => Some([
                f64::from(value[0]),
                f64::from(value[1]),
                f64::from(value[2]),
                f64::from(value[3]),
            ]),
            Self::DepthStencil { .. } => None,
        }
    }

    pub fn depth(self) -> Option<f32> {
        match self {
            Self::DepthStencil { depth, .. } => Some(depth),
            _ => None,
        }
    }

    pub fn stencil(self) -> Option<u32> {
        match self {
            Self::DepthStencil { stencil, .. } => Some(stencil),
            _ => None,
        }
    }

    pub fn summary(self) -> String {
        match self {
            Self::Float(value) => format!(
                "({:.4}, {:.4}, {:.4}, {:.4})",
                value[0], value[1], value[2], value[3]
            ),
            Self::Uint(value) => {
                format!("({}, {}, {}, {})", value[0], value[1], value[2], value[3])
            }
            Self::Sint(value) => {
                format!("({}, {}, {}, {})", value[0], value[1], value[2], value[3])
            }
            Self::DepthStencil { depth, stencil } => format!("depth {depth:.4} stencil {stencil}"),
        }
    }
}
