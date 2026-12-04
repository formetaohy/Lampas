use std::fmt;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum GraphicsApi {
    Vulkan,
    Direct3D12,
    Metal,
}

impl GraphicsApi {
    pub const fn code(self) -> u8 {
        match self {
            Self::Vulkan => 0,
            Self::Direct3D12 => 1,
            Self::Metal => 2,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Vulkan),
            1 => Some(Self::Direct3D12),
            2 => Some(Self::Metal),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Vulkan => "Vulkan",
            Self::Direct3D12 => "Direct3D 12",
            Self::Metal => "Metal",
        }
    }
}

impl fmt::Display for GraphicsApi {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.name())
    }
}
