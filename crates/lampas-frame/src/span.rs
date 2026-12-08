use lampas_model::vulkan::SubresourceRange;

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum ResourceSpan {
    Whole,
    Bytes { offset: u64, size: u64 },
    Subresource(SubresourceRange),
}

impl ResourceSpan {
    pub const fn bytes(offset: u64, size: u64) -> Self {
        match size {
            0 | u64::MAX => Self::Whole,
            size => Self::Bytes { offset, size },
        }
    }

    pub const fn subresource(range: SubresourceRange) -> Self {
        match range.aspect {
            0 => Self::Whole,
            _ => Self::Subresource(range),
        }
    }

    pub fn describe(self) -> String {
        match self {
            Self::Whole => "*".to_owned(),
            Self::Bytes { offset, size } => format!("{offset}+{size}"),
            Self::Subresource(range) => format!(
                "aspect{:#x}/mip{}+{}/layer{}+{}",
                range.aspect,
                range.base_mip_level,
                range.level_count,
                range.base_array_layer,
                range.layer_count
            ),
        }
    }
}
