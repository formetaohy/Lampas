use lampas_core::binary::{Reader, Writer};

use crate::error::{Error, Result};

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct StencilOpState {
    pub fail_op: u32,
    pub pass_op: u32,
    pub depth_fail_op: u32,
    pub compare_op: u32,
    pub compare_mask: u32,
    pub write_mask: u32,
    pub reference: u32,
}

impl StencilOpState {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.fail_op);
        writer.u32(self.pass_op);
        writer.u32(self.depth_fail_op);
        writer.u32(self.compare_op);
        writer.u32(self.compare_mask);
        writer.u32(self.write_mask);
        writer.u32(self.reference);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            fail_op: reader.u32()?,
            pass_op: reader.u32()?,
            depth_fail_op: reader.u32()?,
            compare_op: reader.u32()?,
            compare_mask: reader.u32()?,
            write_mask: reader.u32()?,
            reference: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ColorBlendAttachment {
    pub blend_enable: bool,
    pub source_color: u32,
    pub destination_color: u32,
    pub color_op: u32,
    pub source_alpha: u32,
    pub destination_alpha: u32,
    pub alpha_op: u32,
    pub write_mask: u32,
}

impl ColorBlendAttachment {
    pub fn encode(&self, writer: &mut Writer) {
        writer.bool(self.blend_enable);
        writer.u32(self.source_color);
        writer.u32(self.destination_color);
        writer.u32(self.color_op);
        writer.u32(self.source_alpha);
        writer.u32(self.destination_alpha);
        writer.u32(self.alpha_op);
        writer.u32(self.write_mask);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            blend_enable: reader.bool()?,
            source_color: reader.u32()?,
            destination_color: reader.u32()?,
            color_op: reader.u32()?,
            source_alpha: reader.u32()?,
            destination_alpha: reader.u32()?,
            alpha_op: reader.u32()?,
            write_mask: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DynamicKind {
    CullMode,
    FrontFace,
    PrimitiveTopology,
    PrimitiveRestartEnable,
    DepthTestEnable,
    DepthWriteEnable,
    DepthCompareOp,
    DepthBoundsTestEnable,
    DepthBias,
    DepthBiasEnable,
    StencilTestEnable,
    StencilOp,
    StencilCompareMask,
    StencilWriteMask,
    StencilReference,
    RasterizerDiscardEnable,
    BlendConstants,
    LogicOp,
    LineWidth,
    ColorWriteEnable,
    DepthBounds,
}

impl DynamicKind {
    pub const fn tag(self) -> u32 {
        match self {
            Self::CullMode => 0,
            Self::FrontFace => 1,
            Self::PrimitiveTopology => 2,
            Self::PrimitiveRestartEnable => 3,
            Self::DepthTestEnable => 4,
            Self::DepthWriteEnable => 5,
            Self::DepthCompareOp => 6,
            Self::DepthBoundsTestEnable => 7,
            Self::DepthBias => 8,
            Self::DepthBiasEnable => 9,
            Self::StencilTestEnable => 10,
            Self::StencilOp => 11,
            Self::StencilCompareMask => 12,
            Self::StencilWriteMask => 13,
            Self::StencilReference => 14,
            Self::RasterizerDiscardEnable => 15,
            Self::BlendConstants => 16,
            Self::LogicOp => 17,
            Self::LineWidth => 18,
            Self::ColorWriteEnable => 19,
            Self::DepthBounds => 20,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::CullMode => "cull mode",
            Self::FrontFace => "front face",
            Self::PrimitiveTopology => "primitive topology",
            Self::PrimitiveRestartEnable => "primitive restart",
            Self::DepthTestEnable => "depth test",
            Self::DepthWriteEnable => "depth write",
            Self::DepthCompareOp => "depth compare",
            Self::DepthBoundsTestEnable => "depth bounds test",
            Self::DepthBias => "depth bias",
            Self::DepthBiasEnable => "depth bias enable",
            Self::StencilTestEnable => "stencil test",
            Self::StencilOp => "stencil op",
            Self::StencilCompareMask => "stencil compare mask",
            Self::StencilWriteMask => "stencil write mask",
            Self::StencilReference => "stencil reference",
            Self::RasterizerDiscardEnable => "rasterizer discard",
            Self::BlendConstants => "blend constants",
            Self::LogicOp => "logic op",
            Self::LineWidth => "line width",
            Self::ColorWriteEnable => "color write enable",
            Self::DepthBounds => "depth bounds",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum DynamicState {
    CullMode(u32),
    FrontFace(u32),
    PrimitiveTopology(u32),
    PrimitiveRestartEnable(bool),
    DepthTestEnable(bool),
    DepthWriteEnable(bool),
    DepthCompareOp(u32),
    DepthBoundsTestEnable(bool),
    DepthBias {
        constant: f32,
        clamp: f32,
        slope: f32,
    },
    DepthBiasEnable(bool),
    StencilTestEnable(bool),
    StencilOp {
        faces: u32,
        fail_op: u32,
        pass_op: u32,
        depth_fail_op: u32,
        compare_op: u32,
    },
    StencilCompareMask {
        faces: u32,
        mask: u32,
    },
    StencilWriteMask {
        faces: u32,
        mask: u32,
    },
    StencilReference {
        faces: u32,
        reference: u32,
    },
    RasterizerDiscardEnable(bool),
    BlendConstants([f32; 4]),
    LogicOp(u32),
    LineWidth(f32),
    ColorWriteEnable {
        attachment_count: u32,
        mask: u32,
    },
    DepthBounds {
        min: f32,
        max: f32,
    },
}

impl DynamicState {
    pub const fn kind(self) -> DynamicKind {
        match self {
            Self::CullMode(_) => DynamicKind::CullMode,
            Self::FrontFace(_) => DynamicKind::FrontFace,
            Self::PrimitiveTopology(_) => DynamicKind::PrimitiveTopology,
            Self::PrimitiveRestartEnable(_) => DynamicKind::PrimitiveRestartEnable,
            Self::DepthTestEnable(_) => DynamicKind::DepthTestEnable,
            Self::DepthWriteEnable(_) => DynamicKind::DepthWriteEnable,
            Self::DepthCompareOp(_) => DynamicKind::DepthCompareOp,
            Self::DepthBoundsTestEnable(_) => DynamicKind::DepthBoundsTestEnable,
            Self::DepthBias { .. } => DynamicKind::DepthBias,
            Self::DepthBiasEnable(_) => DynamicKind::DepthBiasEnable,
            Self::StencilTestEnable(_) => DynamicKind::StencilTestEnable,
            Self::StencilOp { .. } => DynamicKind::StencilOp,
            Self::StencilCompareMask { .. } => DynamicKind::StencilCompareMask,
            Self::StencilWriteMask { .. } => DynamicKind::StencilWriteMask,
            Self::StencilReference { .. } => DynamicKind::StencilReference,
            Self::RasterizerDiscardEnable(_) => DynamicKind::RasterizerDiscardEnable,
            Self::BlendConstants(_) => DynamicKind::BlendConstants,
            Self::LogicOp(_) => DynamicKind::LogicOp,
            Self::LineWidth(_) => DynamicKind::LineWidth,
            Self::ColorWriteEnable { .. } => DynamicKind::ColorWriteEnable,
            Self::DepthBounds { .. } => DynamicKind::DepthBounds,
        }
    }

    pub fn encode(&self, writer: &mut Writer) {
        match self {
            Self::CullMode(value) | Self::FrontFace(value) | Self::PrimitiveTopology(value) => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*value);
            }
            Self::DepthCompareOp(value) | Self::LogicOp(value) => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*value);
            }
            Self::ColorWriteEnable {
                attachment_count,
                mask,
            } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*attachment_count);
                writer.u32(*mask);
            }
            Self::DepthBounds { min, max } => {
                writer.u8(state_tag(self.kind()));
                writer.f32(*min);
                writer.f32(*max);
            }
            Self::DepthTestEnable(value)
            | Self::DepthWriteEnable(value)
            | Self::DepthBoundsTestEnable(value)
            | Self::DepthBiasEnable(value)
            | Self::StencilTestEnable(value)
            | Self::RasterizerDiscardEnable(value)
            | Self::PrimitiveRestartEnable(value) => {
                writer.u8(state_tag(self.kind()));
                writer.bool(*value);
            }
            Self::DepthBias {
                constant,
                clamp,
                slope,
            } => {
                writer.u8(state_tag(self.kind()));
                writer.f32(*constant);
                writer.f32(*clamp);
                writer.f32(*slope);
            }
            Self::StencilOp {
                faces,
                fail_op,
                pass_op,
                depth_fail_op,
                compare_op,
            } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*faces);
                writer.u32(*fail_op);
                writer.u32(*pass_op);
                writer.u32(*depth_fail_op);
                writer.u32(*compare_op);
            }
            Self::StencilCompareMask { faces, mask } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*faces);
                writer.u32(*mask);
            }
            Self::StencilWriteMask { faces, mask } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*faces);
                writer.u32(*mask);
            }
            Self::StencilReference { faces, reference } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*faces);
                writer.u32(*reference);
            }
            Self::BlendConstants(values) => {
                writer.u8(state_tag(self.kind()));
                for value in values {
                    writer.f32(*value);
                }
            }
            Self::LineWidth(value) => {
                writer.u8(state_tag(self.kind()));
                writer.f32(*value);
            }
        }
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(match reader.u8()? {
            0 => Self::CullMode(reader.u32()?),
            1 => Self::FrontFace(reader.u32()?),
            2 => Self::PrimitiveTopology(reader.u32()?),
            3 => Self::PrimitiveRestartEnable(reader.bool()?),
            4 => Self::DepthTestEnable(reader.bool()?),
            5 => Self::DepthWriteEnable(reader.bool()?),
            6 => Self::DepthCompareOp(reader.u32()?),
            7 => Self::DepthBoundsTestEnable(reader.bool()?),
            8 => Self::DepthBias {
                constant: reader.f32()?,
                clamp: reader.f32()?,
                slope: reader.f32()?,
            },
            9 => Self::DepthBiasEnable(reader.bool()?),
            10 => Self::StencilTestEnable(reader.bool()?),
            11 => Self::StencilOp {
                faces: reader.u32()?,
                fail_op: reader.u32()?,
                pass_op: reader.u32()?,
                depth_fail_op: reader.u32()?,
                compare_op: reader.u32()?,
            },
            12 => Self::StencilCompareMask {
                faces: reader.u32()?,
                mask: reader.u32()?,
            },
            13 => Self::StencilWriteMask {
                faces: reader.u32()?,
                mask: reader.u32()?,
            },
            14 => Self::StencilReference {
                faces: reader.u32()?,
                reference: reader.u32()?,
            },
            15 => Self::RasterizerDiscardEnable(reader.bool()?),
            16 => {
                Self::BlendConstants([reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?])
            }
            17 => Self::LogicOp(reader.u32()?),
            18 => Self::LineWidth(reader.f32()?),
            19 => Self::ColorWriteEnable {
                attachment_count: reader.u32()?,
                mask: reader.u32()?,
            },
            20 => Self::DepthBounds {
                min: reader.f32()?,
                max: reader.f32()?,
            },
            value => {
                return Err(Error::UnknownTag {
                    kind: "dynamic state",
                    value: u32::from(value),
                });
            }
        })
    }
}

const fn state_tag(kind: DynamicKind) -> u8 {
    kind.tag() as u8
}
