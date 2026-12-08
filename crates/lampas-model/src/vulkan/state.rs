use lampas_core::binary::{Reader, Writer};

use crate::codec::{get_option_u32, put_option_u32};
use crate::error::{Error, Result};
use crate::vulkan::command::Rect;
use crate::vulkan::object::{VertexAttribute, VertexBinding};

pub mod dynamic_state {
    pub const VIEWPORT: u32 = 0;
    pub const SCISSOR: u32 = 1;
    pub const EXCLUSIVE_SCISSOR: u32 = 1_000_205_001;
    pub const VIEWPORT_WITH_COUNT: u32 = 1_000_267_003;
    pub const SCISSOR_WITH_COUNT: u32 = 1_000_267_004;
}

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
    DepthBias2,
    AlphaToCoverageEnable,
    ColorBlendEnable,
    ColorBlendEquation,
    LogicOpEnable,
    PatchControlPoints,
    TessellationDomainOrigin,
    DepthClipEnable,
    DepthClipNegativeOneToOne,
    LineStipple,
    SampleLocations,
    RenderingAttachmentLocations,
    PolygonMode,
    RasterizationSamples,
    SampleMask,
    ColorWriteMask,
    AlphaToOneEnable,
    VertexInput,
    ProvokingVertexMode,
    LineRasterizationMode,
    LineStippleEnable,
    RenderingInputAttachmentIndices,
    DepthClampEnable,
    RasterizationStream,
    ConservativeRasterizationMode,
    ExtraPrimitiveOverestimationSize,
    SampleLocationsEnable,
    ColorBlendAdvanced,
    FragmentShadingRate,
    DiscardRectangle,
    DiscardRectangleEnable,
    DiscardRectangleMode,
    ExclusiveScissor,
    ExclusiveScissorEnable,
    ViewportWScaling,
    ViewportWScalingEnable,
    CoarseSampleOrder,
    CoverageModulationTable,
    CoverageModulationMode,
    CoverageModulationTableEnable,
    CoverageReductionMode,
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
            Self::DepthBias2 => 21,
            Self::AlphaToCoverageEnable => 22,
            Self::ColorBlendEnable => 23,
            Self::ColorBlendEquation => 24,
            Self::LogicOpEnable => 25,
            Self::PatchControlPoints => 26,
            Self::TessellationDomainOrigin => 27,
            Self::DepthClipEnable => 28,
            Self::DepthClipNegativeOneToOne => 29,
            Self::LineStipple => 30,
            Self::SampleLocations => 31,
            Self::RenderingAttachmentLocations => 32,
            Self::PolygonMode => 33,
            Self::RasterizationSamples => 34,
            Self::SampleMask => 35,
            Self::ColorWriteMask => 36,
            Self::AlphaToOneEnable => 37,
            Self::VertexInput => 38,
            Self::ProvokingVertexMode => 39,
            Self::LineRasterizationMode => 40,
            Self::LineStippleEnable => 41,
            Self::RenderingInputAttachmentIndices => 42,
            Self::DepthClampEnable => 43,
            Self::RasterizationStream => 44,
            Self::ConservativeRasterizationMode => 45,
            Self::ExtraPrimitiveOverestimationSize => 46,
            Self::SampleLocationsEnable => 47,
            Self::ColorBlendAdvanced => 48,
            Self::FragmentShadingRate => 49,
            Self::DiscardRectangle => 50,
            Self::DiscardRectangleEnable => 51,
            Self::DiscardRectangleMode => 52,
            Self::ExclusiveScissor => 53,
            Self::ExclusiveScissorEnable => 54,
            Self::ViewportWScaling => 55,
            Self::ViewportWScalingEnable => 56,
            Self::CoarseSampleOrder => 57,
            Self::CoverageModulationTable => 58,
            Self::CoverageModulationMode => 59,
            Self::CoverageModulationTableEnable => 60,
            Self::CoverageReductionMode => 61,
        }
    }

    pub const fn vulkan(self) -> Option<u32> {
        match self {
            Self::CullMode => Some(1_000_267_000),
            Self::FrontFace => Some(1_000_267_001),
            Self::PrimitiveTopology => Some(1_000_267_002),
            Self::PrimitiveRestartEnable => Some(1_000_377_004),
            Self::DepthTestEnable => Some(1_000_267_006),
            Self::DepthWriteEnable => Some(1_000_267_007),
            Self::DepthCompareOp => Some(1_000_267_008),
            Self::DepthBoundsTestEnable => Some(1_000_267_009),
            Self::DepthBias | Self::DepthBias2 => Some(3),
            Self::DepthBiasEnable => Some(1_000_377_002),
            Self::StencilTestEnable => Some(1_000_267_010),
            Self::StencilOp => Some(1_000_267_011),
            Self::StencilCompareMask => Some(6),
            Self::StencilWriteMask => Some(7),
            Self::StencilReference => Some(8),
            Self::RasterizerDiscardEnable => Some(1_000_377_001),
            Self::BlendConstants => Some(4),
            Self::LogicOp => Some(1_000_377_003),
            Self::LineWidth => Some(2),
            Self::ColorWriteEnable => Some(1_000_381_000),
            Self::DepthBounds => Some(5),
            Self::AlphaToCoverageEnable => Some(1_000_455_007),
            Self::ColorBlendEnable => Some(1_000_455_010),
            Self::ColorBlendEquation => Some(1_000_455_011),
            Self::LogicOpEnable => Some(1_000_455_009),
            Self::PatchControlPoints => Some(1_000_377_000),
            Self::TessellationDomainOrigin => Some(1_000_455_002),
            Self::DepthClipEnable => Some(1_000_455_016),
            Self::DepthClipNegativeOneToOne => Some(1_000_455_022),
            Self::LineStipple => Some(1_000_259_000),
            Self::SampleLocations => Some(1_000_143_000),
            Self::PolygonMode => Some(1_000_455_004),
            Self::RasterizationSamples => Some(1_000_455_005),
            Self::SampleMask => Some(1_000_455_006),
            Self::ColorWriteMask => Some(1_000_455_012),
            Self::AlphaToOneEnable => Some(1_000_455_008),
            Self::VertexInput => Some(1_000_352_000),
            Self::ProvokingVertexMode => Some(1_000_455_019),
            Self::LineRasterizationMode => Some(1_000_455_020),
            Self::LineStippleEnable => Some(1_000_455_021),
            Self::RenderingAttachmentLocations | Self::RenderingInputAttachmentIndices => None,
            Self::DepthClampEnable => Some(1_000_455_003),
            Self::RasterizationStream => Some(1_000_455_013),
            Self::ConservativeRasterizationMode => Some(1_000_455_014),
            Self::ExtraPrimitiveOverestimationSize => Some(1_000_455_015),
            Self::SampleLocationsEnable => Some(1_000_455_017),
            Self::ColorBlendAdvanced => Some(1_000_455_018),
            Self::FragmentShadingRate => Some(1_000_226_000),
            Self::DiscardRectangle => Some(1_000_099_000),
            Self::DiscardRectangleEnable => Some(1_000_099_001),
            Self::DiscardRectangleMode => Some(1_000_099_002),
            Self::ExclusiveScissor => Some(1_000_205_001),
            Self::ExclusiveScissorEnable => Some(1_000_205_000),
            Self::ViewportWScaling => Some(1_000_087_000),
            Self::ViewportWScalingEnable => Some(1_000_455_023),
            Self::CoarseSampleOrder => Some(1_000_164_006),
            Self::CoverageModulationTable => Some(1_000_455_029),
            Self::CoverageModulationMode => Some(1_000_455_027),
            Self::CoverageModulationTableEnable => Some(1_000_455_028),
            Self::CoverageReductionMode => Some(1_000_455_032),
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
            Self::DepthBias2 => "depth bias 2",
            Self::AlphaToCoverageEnable => "alpha to coverage",
            Self::ColorBlendEnable => "color blend enable",
            Self::ColorBlendEquation => "color blend equation",
            Self::LogicOpEnable => "logic op enable",
            Self::PatchControlPoints => "patch control points",
            Self::TessellationDomainOrigin => "tessellation domain origin",
            Self::DepthClipEnable => "depth clip enable",
            Self::DepthClipNegativeOneToOne => "depth clip negative one to one",
            Self::LineStipple => "line stipple",
            Self::SampleLocations => "sample locations",
            Self::RenderingAttachmentLocations => "rendering attachment locations",
            Self::PolygonMode => "polygon mode",
            Self::RasterizationSamples => "rasterization samples",
            Self::SampleMask => "sample mask",
            Self::ColorWriteMask => "color write mask",
            Self::AlphaToOneEnable => "alpha to one",
            Self::VertexInput => "vertex input",
            Self::ProvokingVertexMode => "provoking vertex mode",
            Self::LineRasterizationMode => "line rasterization mode",
            Self::LineStippleEnable => "line stipple enable",
            Self::RenderingInputAttachmentIndices => "rendering input attachment indices",
            Self::DepthClampEnable => "depth clamp enable",
            Self::RasterizationStream => "rasterization stream",
            Self::ConservativeRasterizationMode => "conservative rasterization mode",
            Self::ExtraPrimitiveOverestimationSize => "extra primitive overestimation size",
            Self::SampleLocationsEnable => "sample locations enable",
            Self::ColorBlendAdvanced => "color blend advanced",
            Self::FragmentShadingRate => "fragment shading rate",
            Self::DiscardRectangle => "discard rectangle",
            Self::DiscardRectangleEnable => "discard rectangle enable",
            Self::DiscardRectangleMode => "discard rectangle mode",
            Self::ExclusiveScissor => "exclusive scissor",
            Self::ExclusiveScissorEnable => "exclusive scissor enable",
            Self::ViewportWScaling => "viewport w scaling",
            Self::ViewportWScalingEnable => "viewport w scaling enable",
            Self::CoarseSampleOrder => "coarse sample order",
            Self::CoverageModulationTable => "coverage modulation table",
            Self::CoverageModulationMode => "coverage modulation mode",
            Self::CoverageModulationTableEnable => "coverage modulation table enable",
            Self::CoverageReductionMode => "coverage reduction mode",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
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
        enables: Vec<u32>,
    },
    DepthBounds {
        min: f32,
        max: f32,
    },
    DepthBias2 {
        constant: f32,
        clamp: f32,
        slope: f32,
        representation: u32,
        exact: bool,
    },
    AlphaToCoverageEnable(bool),
    ColorBlendEnable {
        first: u32,
        masks: Vec<u32>,
    },
    ColorBlendEquation {
        first: u32,
        equations: Vec<ColorBlendEquation>,
    },
    LogicOpEnable(bool),
    PatchControlPoints(u32),
    TessellationDomainOrigin(u32),
    DepthClipEnable(bool),
    DepthClipNegativeOneToOne(bool),
    LineStipple {
        factor: u32,
        pattern: u16,
    },
    SampleLocations {
        samples: u32,
        grid: [u32; 2],
        locations: Vec<SampleLocation>,
    },
    RenderingAttachmentLocations(Vec<u32>),
    PolygonMode(u32),
    RasterizationSamples(u32),
    SampleMask {
        samples: u32,
        masks: Vec<u32>,
    },
    ColorWriteMask {
        first: u32,
        masks: Vec<u32>,
    },
    AlphaToOneEnable(bool),
    VertexInput {
        bindings: Vec<VertexBinding>,
        attributes: Vec<VertexAttribute>,
    },
    ProvokingVertexMode(u32),
    LineRasterizationMode(u32),
    LineStippleEnable(bool),
    RenderingInputAttachmentIndices {
        color: Vec<u32>,
        depth: Option<u32>,
        stencil: Option<u32>,
    },
    DepthClampEnable(bool),
    RasterizationStream(u32),
    ConservativeRasterizationMode(u32),
    ExtraPrimitiveOverestimationSize(f32),
    SampleLocationsEnable(bool),
    ColorBlendAdvanced {
        first: u32,
        states: Vec<ColorBlendAdvanced>,
    },
    FragmentShadingRate {
        extent: [u32; 2],
        combiner_ops: [u32; 2],
    },
    DiscardRectangle {
        first: u32,
        rectangles: Vec<Rect>,
    },
    DiscardRectangleEnable(bool),
    DiscardRectangleMode(u32),
    ExclusiveScissor {
        first: u32,
        rectangles: Vec<Rect>,
    },
    ExclusiveScissorEnable {
        first: u32,
        enables: Vec<u32>,
    },
    ViewportWScaling {
        first: u32,
        scalings: Vec<ViewportWScaling>,
    },
    ViewportWScalingEnable(bool),
    CoarseSampleOrder {
        order_type: u32,
        customs: Vec<CoarseSampleOrder>,
    },
    CoverageModulationTable(Vec<f32>),
    CoverageModulationMode(u32),
    CoverageModulationTableEnable(bool),
    CoverageReductionMode(u32),
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ColorBlendAdvanced {
    pub src_premultiplied: bool,
    pub dst_premultiplied: bool,
    pub advanced_blend_op: u32,
    pub blend_overlap: u32,
    pub clamp_results: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ColorBlendEquation {
    pub source_color: u32,
    pub destination_color: u32,
    pub color_op: u32,
    pub source_alpha: u32,
    pub destination_alpha: u32,
    pub alpha_op: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SampleLocation {
    pub x: f32,
    pub y: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ViewportWScaling {
    pub xcoeff: f32,
    pub ycoeff: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CoarseSampleLocation {
    pub pixel_x: u32,
    pub pixel_y: u32,
    pub sample: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CoarseSampleOrder {
    pub shading_rate: u32,
    pub sample_count: u32,
    pub locations: Vec<CoarseSampleLocation>,
}

impl DynamicState {
    pub const fn kind(&self) -> DynamicKind {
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
            Self::DepthBias2 { .. } => DynamicKind::DepthBias2,
            Self::AlphaToCoverageEnable(_) => DynamicKind::AlphaToCoverageEnable,
            Self::ColorBlendEnable { .. } => DynamicKind::ColorBlendEnable,
            Self::ColorBlendEquation { .. } => DynamicKind::ColorBlendEquation,
            Self::LogicOpEnable(_) => DynamicKind::LogicOpEnable,
            Self::PatchControlPoints(_) => DynamicKind::PatchControlPoints,
            Self::TessellationDomainOrigin(_) => DynamicKind::TessellationDomainOrigin,
            Self::DepthClipEnable(_) => DynamicKind::DepthClipEnable,
            Self::DepthClipNegativeOneToOne(_) => DynamicKind::DepthClipNegativeOneToOne,
            Self::LineStipple { .. } => DynamicKind::LineStipple,
            Self::SampleLocations { .. } => DynamicKind::SampleLocations,
            Self::RenderingAttachmentLocations(_) => DynamicKind::RenderingAttachmentLocations,
            Self::PolygonMode(_) => DynamicKind::PolygonMode,
            Self::RasterizationSamples(_) => DynamicKind::RasterizationSamples,
            Self::SampleMask { .. } => DynamicKind::SampleMask,
            Self::ColorWriteMask { .. } => DynamicKind::ColorWriteMask,
            Self::AlphaToOneEnable(_) => DynamicKind::AlphaToOneEnable,
            Self::VertexInput { .. } => DynamicKind::VertexInput,
            Self::ProvokingVertexMode(_) => DynamicKind::ProvokingVertexMode,
            Self::LineRasterizationMode(_) => DynamicKind::LineRasterizationMode,
            Self::LineStippleEnable(_) => DynamicKind::LineStippleEnable,
            Self::RenderingInputAttachmentIndices { .. } => {
                DynamicKind::RenderingInputAttachmentIndices
            }
            Self::DepthClampEnable(_) => DynamicKind::DepthClampEnable,
            Self::RasterizationStream(_) => DynamicKind::RasterizationStream,
            Self::ConservativeRasterizationMode(_) => DynamicKind::ConservativeRasterizationMode,
            Self::ExtraPrimitiveOverestimationSize(_) => {
                DynamicKind::ExtraPrimitiveOverestimationSize
            }
            Self::SampleLocationsEnable(_) => DynamicKind::SampleLocationsEnable,
            Self::ColorBlendAdvanced { .. } => DynamicKind::ColorBlendAdvanced,
            Self::FragmentShadingRate { .. } => DynamicKind::FragmentShadingRate,
            Self::DiscardRectangle { .. } => DynamicKind::DiscardRectangle,
            Self::DiscardRectangleEnable(_) => DynamicKind::DiscardRectangleEnable,
            Self::DiscardRectangleMode(_) => DynamicKind::DiscardRectangleMode,
            Self::ExclusiveScissor { .. } => DynamicKind::ExclusiveScissor,
            Self::ExclusiveScissorEnable { .. } => DynamicKind::ExclusiveScissorEnable,
            Self::ViewportWScaling { .. } => DynamicKind::ViewportWScaling,
            Self::ViewportWScalingEnable(_) => DynamicKind::ViewportWScalingEnable,
            Self::CoarseSampleOrder { .. } => DynamicKind::CoarseSampleOrder,
            Self::CoverageModulationTable(_) => DynamicKind::CoverageModulationTable,
            Self::CoverageModulationMode(_) => DynamicKind::CoverageModulationMode,
            Self::CoverageModulationTableEnable(_) => DynamicKind::CoverageModulationTableEnable,
            Self::CoverageReductionMode(_) => DynamicKind::CoverageReductionMode,
        }
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        match self {
            Self::CullMode(value) | Self::FrontFace(value) | Self::PrimitiveTopology(value) => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*value);
            }
            Self::DepthCompareOp(value) | Self::LogicOp(value) => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*value);
            }
            Self::ColorWriteEnable { enables } => {
                writer.u8(state_tag(self.kind()));
                writer.count(enables.len())?;
                for enable in enables {
                    writer.u32(*enable);
                }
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
            | Self::SampleLocationsEnable(value)
            | Self::DepthClampEnable(value)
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
            Self::DepthBias2 {
                constant,
                clamp,
                slope,
                representation,
                exact,
            } => {
                writer.u8(state_tag(self.kind()));
                writer.f32(*constant);
                writer.f32(*clamp);
                writer.f32(*slope);
                writer.u32(*representation);
                writer.bool(*exact);
            }
            Self::AlphaToCoverageEnable(value)
            | Self::LogicOpEnable(value)
            | Self::DepthClipEnable(value)
            | Self::DepthClipNegativeOneToOne(value)
            | Self::AlphaToOneEnable(value)
            | Self::LineStippleEnable(value) => {
                writer.u8(state_tag(self.kind()));
                writer.bool(*value);
            }
            Self::PatchControlPoints(value)
            | Self::TessellationDomainOrigin(value)
            | Self::PolygonMode(value)
            | Self::RasterizationSamples(value)
            | Self::ProvokingVertexMode(value)
            | Self::LineRasterizationMode(value) => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*value);
            }
            Self::ColorBlendEnable { first, masks } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*first);
                writer.count(masks.len())?;
                for mask in masks {
                    writer.u32(*mask);
                }
            }
            Self::ColorBlendEquation { first, equations } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*first);
                writer.count(equations.len())?;
                for equation in equations {
                    writer.u32(equation.source_color);
                    writer.u32(equation.destination_color);
                    writer.u32(equation.color_op);
                    writer.u32(equation.source_alpha);
                    writer.u32(equation.destination_alpha);
                    writer.u32(equation.alpha_op);
                }
            }
            Self::LineStipple { factor, pattern } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*factor);
                writer.u16(*pattern);
            }
            Self::SampleLocations {
                samples,
                grid,
                locations,
            } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*samples);
                writer.u32(grid[0]);
                writer.u32(grid[1]);
                writer.count(locations.len())?;
                for location in locations {
                    writer.f32(location.x);
                    writer.f32(location.y);
                }
            }
            Self::RenderingAttachmentLocations(values) => {
                writer.u8(state_tag(self.kind()));
                writer.count(values.len())?;
                for value in values {
                    writer.u32(*value);
                }
            }
            Self::SampleMask { samples, masks } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*samples);
                writer.count(masks.len())?;
                for mask in masks {
                    writer.u32(*mask);
                }
            }
            Self::ColorWriteMask { first, masks } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*first);
                writer.count(masks.len())?;
                for mask in masks {
                    writer.u32(*mask);
                }
            }
            Self::VertexInput {
                bindings,
                attributes,
            } => {
                writer.u8(state_tag(self.kind()));
                writer.count(bindings.len())?;
                for binding in bindings {
                    binding.encode(writer);
                }
                writer.count(attributes.len())?;
                for attribute in attributes {
                    attribute.encode(writer);
                }
            }
            Self::RenderingInputAttachmentIndices {
                color,
                depth,
                stencil,
            } => {
                writer.u8(state_tag(self.kind()));
                writer.count(color.len())?;
                for index in color {
                    writer.u32(*index);
                }
                put_option_u32(writer, *depth);
                put_option_u32(writer, *stencil);
            }
            Self::RasterizationStream(value) => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*value);
            }
            Self::ConservativeRasterizationMode(value) => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*value);
            }
            Self::ExtraPrimitiveOverestimationSize(value) => {
                writer.u8(state_tag(self.kind()));
                writer.f32(*value);
            }
            Self::ColorBlendAdvanced { first, states } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*first);
                writer.count(states.len())?;
                for state in states {
                    writer.bool(state.src_premultiplied);
                    writer.bool(state.dst_premultiplied);
                    writer.u32(state.advanced_blend_op);
                    writer.u32(state.blend_overlap);
                    writer.bool(state.clamp_results);
                }
            }
            Self::FragmentShadingRate {
                extent,
                combiner_ops,
            } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(extent[0]);
                writer.u32(extent[1]);
                writer.u32(combiner_ops[0]);
                writer.u32(combiner_ops[1]);
            }
            Self::DiscardRectangle { first, rectangles } => {
                put_rect_range(writer, self.kind(), *first, rectangles)?;
            }
            Self::ExclusiveScissor { first, rectangles } => {
                put_rect_range(writer, self.kind(), *first, rectangles)?;
            }
            Self::DiscardRectangleEnable(value)
            | Self::ViewportWScalingEnable(value)
            | Self::CoverageModulationTableEnable(value) => {
                writer.u8(state_tag(self.kind()));
                writer.bool(*value);
            }
            Self::DiscardRectangleMode(value)
            | Self::CoverageModulationMode(value)
            | Self::CoverageReductionMode(value) => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*value);
            }
            Self::ExclusiveScissorEnable { first, enables } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*first);
                writer.count(enables.len())?;
                for enable in enables {
                    writer.u32(*enable);
                }
            }
            Self::ViewportWScaling { first, scalings } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*first);
                writer.count(scalings.len())?;
                for scaling in scalings {
                    writer.f32(scaling.xcoeff);
                    writer.f32(scaling.ycoeff);
                }
            }
            Self::CoarseSampleOrder {
                order_type,
                customs,
            } => {
                writer.u8(state_tag(self.kind()));
                writer.u32(*order_type);
                writer.count(customs.len())?;
                for custom in customs {
                    writer.u32(custom.shading_rate);
                    writer.u32(custom.sample_count);
                    writer.count(custom.locations.len())?;
                    for location in &custom.locations {
                        writer.u32(location.pixel_x);
                        writer.u32(location.pixel_y);
                        writer.u32(location.sample);
                    }
                }
            }
            Self::CoverageModulationTable(table) => {
                writer.u8(state_tag(self.kind()));
                writer.count(table.len())?;
                for value in table {
                    writer.f32(*value);
                }
            }
        }
        Ok(())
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
            19 => {
                let count = color_attachment_count(reader.u32()?)?;
                let mut enables = Vec::with_capacity(count as usize);
                for _ in 0..count {
                    let enable = reader.u32()?;
                    if enable > 1 {
                        return Err(Error::OutOfRange {
                            kind: "color write enable",
                            value: u64::from(enable),
                            limit: 1,
                        });
                    }
                    enables.push(enable);
                }
                Self::ColorWriteEnable { enables }
            }
            20 => Self::DepthBounds {
                min: reader.f32()?,
                max: reader.f32()?,
            },
            21 => Self::DepthBias2 {
                constant: reader.f32()?,
                clamp: reader.f32()?,
                slope: reader.f32()?,
                representation: reader.u32()?,
                exact: reader.bool()?,
            },
            22 => Self::AlphaToCoverageEnable(reader.bool()?),
            23 => {
                let first = reader.u32()?;
                let count = reader.count()?;
                let mut masks = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    masks.push(reader.u32()?);
                }
                color_attachment_range(first, masks.len())?;
                Self::ColorBlendEnable { first, masks }
            }
            24 => {
                let first = reader.u32()?;
                let count = reader.count()?;
                let mut equations = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    equations.push(ColorBlendEquation {
                        source_color: reader.u32()?,
                        destination_color: reader.u32()?,
                        color_op: reader.u32()?,
                        source_alpha: reader.u32()?,
                        destination_alpha: reader.u32()?,
                        alpha_op: reader.u32()?,
                    });
                }
                color_attachment_range(first, equations.len())?;
                Self::ColorBlendEquation { first, equations }
            }
            25 => Self::LogicOpEnable(reader.bool()?),
            26 => Self::PatchControlPoints(reader.u32()?),
            27 => Self::TessellationDomainOrigin(reader.u32()?),
            28 => Self::DepthClipEnable(reader.bool()?),
            29 => Self::DepthClipNegativeOneToOne(reader.bool()?),
            30 => Self::LineStipple {
                factor: reader.u32()?,
                pattern: reader.u16()?,
            },
            31 => {
                let samples = reader.u32()?;
                let grid = [reader.u32()?, reader.u32()?];
                let count = reader.count()?;
                let mut locations = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    locations.push(SampleLocation {
                        x: reader.f32()?,
                        y: reader.f32()?,
                    });
                }
                Self::SampleLocations {
                    samples,
                    grid,
                    locations,
                }
            }
            32 => {
                let count = reader.count()?;
                let mut values = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    values.push(reader.u32()?);
                }
                Self::RenderingAttachmentLocations(values)
            }
            33 => Self::PolygonMode(reader.u32()?),
            34 => Self::RasterizationSamples(reader.u32()?),
            35 => {
                let samples = reader.u32()?;
                let count = reader.count()?;
                let mut masks = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    masks.push(reader.u32()?);
                }
                Self::SampleMask { samples, masks }
            }
            36 => {
                let first = reader.u32()?;
                let count = reader.count()?;
                let mut masks = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    masks.push(reader.u32()?);
                }
                color_attachment_range(first, masks.len())?;
                Self::ColorWriteMask { first, masks }
            }
            37 => Self::AlphaToOneEnable(reader.bool()?),
            38 => {
                let binding_count = reader.count()?;
                let mut bindings = Vec::with_capacity(binding_count.min(64));
                for _ in 0..binding_count {
                    bindings.push(VertexBinding::decode(reader)?);
                }
                let attribute_count = reader.count()?;
                let mut attributes = Vec::with_capacity(attribute_count.min(256));
                for _ in 0..attribute_count {
                    attributes.push(VertexAttribute::decode(reader)?);
                }
                Self::VertexInput {
                    bindings,
                    attributes,
                }
            }
            39 => Self::ProvokingVertexMode(reader.u32()?),
            40 => Self::LineRasterizationMode(reader.u32()?),
            41 => Self::LineStippleEnable(reader.bool()?),
            42 => {
                let count = reader.count()?;
                let mut color = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    color.push(reader.u32()?);
                }
                Self::RenderingInputAttachmentIndices {
                    color,
                    depth: get_option_u32(reader)?,
                    stencil: get_option_u32(reader)?,
                }
            }
            43 => Self::DepthClampEnable(reader.bool()?),
            44 => Self::RasterizationStream(reader.u32()?),
            45 => Self::ConservativeRasterizationMode(reader.u32()?),
            46 => Self::ExtraPrimitiveOverestimationSize(reader.f32()?),
            47 => Self::SampleLocationsEnable(reader.bool()?),
            48 => {
                let first = reader.u32()?;
                let count = reader.count()?;
                let mut states = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    states.push(ColorBlendAdvanced {
                        src_premultiplied: reader.bool()?,
                        dst_premultiplied: reader.bool()?,
                        advanced_blend_op: reader.u32()?,
                        blend_overlap: reader.u32()?,
                        clamp_results: reader.bool()?,
                    });
                }
                color_attachment_range(first, states.len())?;
                Self::ColorBlendAdvanced { first, states }
            }
            49 => Self::FragmentShadingRate {
                extent: [reader.u32()?, reader.u32()?],
                combiner_ops: [reader.u32()?, reader.u32()?],
            },
            50 => {
                let (first, rectangles) = get_rect_range(reader)?;
                Self::DiscardRectangle { first, rectangles }
            }
            51 => Self::DiscardRectangleEnable(reader.bool()?),
            52 => Self::DiscardRectangleMode(reader.u32()?),
            53 => {
                let (first, rectangles) = get_rect_range(reader)?;
                Self::ExclusiveScissor { first, rectangles }
            }
            54 => {
                let first = reader.u32()?;
                let count = reader.count()?;
                let mut enables = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    let enable = reader.u32()?;
                    if enable > 1 {
                        return Err(Error::OutOfRange {
                            kind: "exclusive scissor enable",
                            value: u64::from(enable),
                            limit: 1,
                        });
                    }
                    enables.push(enable);
                }
                Self::ExclusiveScissorEnable { first, enables }
            }
            55 => {
                let first = reader.u32()?;
                let count = reader.count()?;
                let mut scalings = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    scalings.push(ViewportWScaling {
                        xcoeff: reader.f32()?,
                        ycoeff: reader.f32()?,
                    });
                }
                Self::ViewportWScaling { first, scalings }
            }
            56 => Self::ViewportWScalingEnable(reader.bool()?),
            57 => {
                let order_type = reader.u32()?;
                let count = reader.count()?;
                let mut customs = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    let shading_rate = reader.u32()?;
                    let sample_count = reader.u32()?;
                    let location_count = reader.count()?;
                    let mut locations = Vec::with_capacity(location_count.min(64));
                    for _ in 0..location_count {
                        locations.push(CoarseSampleLocation {
                            pixel_x: reader.u32()?,
                            pixel_y: reader.u32()?,
                            sample: reader.u32()?,
                        });
                    }
                    customs.push(CoarseSampleOrder {
                        shading_rate,
                        sample_count,
                        locations,
                    });
                }
                Self::CoarseSampleOrder {
                    order_type,
                    customs,
                }
            }
            58 => {
                let count = reader.count()?;
                let mut table = Vec::with_capacity(count.min(256));
                for _ in 0..count {
                    table.push(reader.f32()?);
                }
                Self::CoverageModulationTable(table)
            }
            59 => Self::CoverageModulationMode(reader.u32()?),
            60 => Self::CoverageModulationTableEnable(reader.bool()?),
            61 => Self::CoverageReductionMode(reader.u32()?),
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

fn put_rect_range(
    writer: &mut Writer,
    kind: DynamicKind,
    first: u32,
    rectangles: &[Rect],
) -> Result<()> {
    writer.u8(state_tag(kind));
    writer.u32(first);
    writer.count(rectangles.len())?;
    for rectangle in rectangles {
        writer.i32(rectangle.offset[0]);
        writer.i32(rectangle.offset[1]);
        writer.u32(rectangle.extent[0]);
        writer.u32(rectangle.extent[1]);
    }
    Ok(())
}

fn get_rect_range(reader: &mut Reader<'_>) -> Result<(u32, Vec<Rect>)> {
    let first = reader.u32()?;
    let count = reader.count()?;
    let mut rectangles = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        rectangles.push(Rect {
            offset: [reader.i32()?, reader.i32()?],
            extent: [reader.u32()?, reader.u32()?],
        });
    }
    Ok((first, rectangles))
}

pub const MAX_COLOR_ATTACHMENT_SLOTS: u32 = 64;

fn color_attachment_count(count: u32) -> Result<u32> {
    if count > MAX_COLOR_ATTACHMENT_SLOTS {
        return Err(Error::OutOfRange {
            kind: "color attachment count",
            value: u64::from(count),
            limit: u64::from(MAX_COLOR_ATTACHMENT_SLOTS),
        });
    }
    Ok(count)
}

fn color_attachment_range(first: u32, count: usize) -> Result<()> {
    let end = u64::from(first).saturating_add(count as u64);
    if end > u64::from(MAX_COLOR_ATTACHMENT_SLOTS) {
        return Err(Error::OutOfRange {
            kind: "color attachment slot",
            value: end,
            limit: u64::from(MAX_COLOR_ATTACHMENT_SLOTS),
        });
    }
    Ok(())
}
