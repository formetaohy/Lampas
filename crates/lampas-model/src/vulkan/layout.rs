use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};
use lampas_image::ImageAspect;

use crate::codec::{get_vec, put_vec};
use crate::error::Result;
use crate::vulkan::command::SubresourceRange;

pub const UNDEFINED_LAYOUT: u32 = 0;
pub const REMAINING_MIP_LEVELS: u32 = u32::MAX;
pub const REMAINING_ARRAY_LAYERS: u32 = u32::MAX;

fn subresource_count(mip_levels: u32, array_layers: u32) -> usize {
    let mip = usize::try_from(mip_levels).expect("lampas mip level count fits usize");
    let layer = usize::try_from(array_layers).expect("lampas array layer count fits usize");
    mip.checked_mul(layer)
        .expect("lampas subresource count fits usize")
}

pub const ASPECT_COLOR: u32 = 1;
pub const ASPECT_DEPTH: u32 = 2;
pub const ASPECT_STENCIL: u32 = 4;
pub const ASPECT_PLANE_0: u32 = 16;
pub const ASPECT_PLANE_1: u32 = 32;
pub const ASPECT_PLANE_2: u32 = 64;
const ASPECTS: [u32; 6] = [
    ASPECT_COLOR,
    ASPECT_DEPTH,
    ASPECT_STENCIL,
    ASPECT_PLANE_0,
    ASPECT_PLANE_1,
    ASPECT_PLANE_2,
];
pub const ALL_ASPECTS: u32 =
    ASPECT_COLOR | ASPECT_DEPTH | ASPECT_STENCIL | ASPECT_PLANE_0 | ASPECT_PLANE_1 | ASPECT_PLANE_2;
pub const ASPECT_DEPTH_STENCIL: u32 = ASPECT_DEPTH | ASPECT_STENCIL;
pub const ASPECT_PLANES: u32 = ASPECT_PLANE_0 | ASPECT_PLANE_1 | ASPECT_PLANE_2;

const DEPTH_ATTACHMENT_OPTIMAL: u32 = 1_000_241_000;
const DEPTH_READ_ONLY_OPTIMAL: u32 = 1_000_241_001;
const STENCIL_ATTACHMENT_OPTIMAL: u32 = 1_000_241_002;
const STENCIL_READ_ONLY_OPTIMAL: u32 = 1_000_241_003;

pub const fn aspect_flag(aspect: ImageAspect) -> u32 {
    match aspect {
        ImageAspect::Color => ASPECT_COLOR,
        ImageAspect::Depth => ASPECT_DEPTH,
        ImageAspect::Stencil => ASPECT_STENCIL,
        ImageAspect::Plane0 => ASPECT_PLANE_0,
        ImageAspect::Plane1 => ASPECT_PLANE_1,
        ImageAspect::Plane2 => ASPECT_PLANE_2,
    }
}

pub fn single_aspect_layout(layout: u32) -> Option<u32> {
    match layout {
        DEPTH_ATTACHMENT_OPTIMAL | DEPTH_READ_ONLY_OPTIMAL => Some(ASPECT_DEPTH),
        STENCIL_ATTACHMENT_OPTIMAL | STENCIL_READ_ONLY_OPTIMAL => Some(ASPECT_STENCIL),
        _ => None,
    }
}

pub fn aspect_mask(format: lampas_image::PixelFormat) -> u32 {
    ImageAspect::ALL
        .into_iter()
        .filter(|aspect| format.aspect_bytes(*aspect).is_some())
        .fold(0, |mask, aspect| mask | aspect_flag(aspect))
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayoutRange {
    pub range: SubresourceRange,
    pub layout: u32,
}

impl LayoutRange {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.range.aspect);
        writer.u32(self.range.base_mip_level);
        writer.u32(self.range.level_count);
        writer.u32(self.range.base_array_layer);
        writer.u32(self.range.layer_count);
        writer.u32(self.layout);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            range: SubresourceRange {
                aspect: reader.u32()?,
                base_mip_level: reader.u32()?,
                level_count: reader.u32()?,
                base_array_layer: reader.u32()?,
                layer_count: reader.u32()?,
            },
            layout: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubresourceMemory {
    pub aspect: u32,
    pub mip_level: u32,
    pub array_layer: u32,
    pub offset: u64,
    pub size: u64,
    pub row_pitch: u64,
    pub array_pitch: u64,
    pub depth_pitch: u64,
}

impl SubresourceMemory {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.aspect);
        writer.u32(self.mip_level);
        writer.u32(self.array_layer);
        writer.u64(self.offset);
        writer.u64(self.size);
        writer.u64(self.row_pitch);
        writer.u64(self.array_pitch);
        writer.u64(self.depth_pitch);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            aspect: reader.u32()?,
            mip_level: reader.u32()?,
            array_layer: reader.u32()?,
            offset: reader.u64()?,
            size: reader.u64()?,
            row_pitch: reader.u64()?,
            array_pitch: reader.u64()?,
            depth_pitch: reader.u64()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct LinearImageMemory {
    pub image: ObjectId,
    pub subresources: Vec<SubresourceMemory>,
}

impl LinearImageMemory {
    pub fn find(
        &self,
        aspect: u32,
        mip_level: u32,
        array_layer: u32,
    ) -> Option<&SubresourceMemory> {
        self.subresources.iter().find(|entry| {
            entry.aspect == aspect
                && entry.mip_level == mip_level
                && entry.array_layer == array_layer
        })
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.image.raw());
        put_vec(writer, &self.subresources, |writer, entry| {
            entry.encode(writer);
            Ok(())
        })
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            image: ObjectId::from_raw(reader.u32()?),
            subresources: get_vec(reader, SubresourceMemory::decode)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct ImageLayout {
    pub image: ObjectId,
    pub ranges: Vec<LayoutRange>,
}

impl ImageLayout {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.image.raw());
        put_vec(writer, &self.ranges, |writer, range| {
            range.encode(writer);
            Ok(())
        })
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            image: ObjectId::from_raw(reader.u32()?),
            ranges: get_vec(reader, LayoutRange::decode)?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct SubresourceLayouts {
    aspects: u32,
    mip_levels: u32,
    array_layers: u32,
    unit_stride: usize,
    joint_depth_stencil: bool,
    slots: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutTransition {
    pub range: SubresourceRange,
    pub from: u32,
}

impl SubresourceLayouts {
    pub fn new(
        mip_levels: u32,
        array_layers: u32,
        aspects: u32,
        layout: u32,
        joint_depth_stencil: bool,
    ) -> Self {
        let mip_levels = mip_levels.max(1);
        let array_layers = array_layers.max(1);
        let aspects = aspects & ALL_ASPECTS;
        let joint_depth_stencil =
            joint_depth_stencil && aspects & ASPECT_DEPTH_STENCIL == ASPECT_DEPTH_STENCIL;
        let unit_stride = subresource_count(mip_levels, array_layers);
        Self {
            aspects,
            mip_levels,
            array_layers,
            unit_stride,
            joint_depth_stencil,
            slots: vec![
                layout;
                unit_stride
                    .checked_mul(6)
                    .expect("lampas layout count fits usize")
            ],
        }
    }

    pub fn aspects(&self) -> u32 {
        self.aspects
    }

    pub fn transitions(
        &self,
        scope: &SubresourceRange,
        layout: u32,
    ) -> Result<Vec<LayoutTransition>> {
        if self.joint_depth_stencil
            && scope.aspect & ASPECT_DEPTH_STENCIL != 0
            && single_aspect_layout(layout).is_some()
        {
            return Err(crate::error::Error::AspectSpecificLayout { layout });
        }
        let scope = self.widened(scope);
        let aspects = self.transition_aspects(&scope, layout);
        if aspects == 0 {
            return Ok(Vec::new());
        }
        if self.joint_depth_stencil && aspects & ASPECT_DEPTH_STENCIL == ASPECT_DEPTH_STENCIL {
            return Ok(self
                .runs(
                    ASPECT_DEPTH,
                    scope.base_mip_level,
                    scope.level_count,
                    scope.base_array_layer,
                    scope.layer_count,
                )
                .into_iter()
                .filter(|run| run.layout != layout)
                .map(|run| LayoutTransition {
                    range: SubresourceRange {
                        aspect: ASPECT_DEPTH_STENCIL,
                        ..run.range
                    },
                    from: run.layout,
                })
                .collect());
        }
        let mut transitions = Vec::new();
        for aspect in ASPECTS {
            if aspects & aspect == 0 {
                continue;
            }
            for run in self.runs(
                aspect,
                scope.base_mip_level,
                scope.level_count,
                scope.base_array_layer,
                scope.layer_count,
            ) {
                if run.layout != layout {
                    transitions.push(LayoutTransition {
                        range: run.range,
                        from: run.layout,
                    });
                }
            }
        }
        match single_aspect_layout(layout) {
            Some(_) => Ok(transitions),
            None => Ok(merge_depth_stencil(transitions)),
        }
    }

    fn widened(&self, scope: &SubresourceRange) -> SubresourceRange {
        let mut scope = *scope;
        if self.joint_depth_stencil && scope.aspect & ASPECT_DEPTH_STENCIL != 0 {
            scope.aspect |= ASPECT_DEPTH_STENCIL;
        }
        scope
    }

    fn transition_aspects(&self, scope: &SubresourceRange, layout: u32) -> u32 {
        let aspects = scope.aspect & self.aspects;
        match single_aspect_layout(layout) {
            Some(single) => aspects & single,
            None => aspects,
        }
    }

    fn layout(&self, aspect: u32, mip_level: u32, array_layer: u32) -> u32 {
        let Some(aspect) = aspect_index(aspect) else {
            return UNDEFINED_LAYOUT;
        };
        if mip_level >= self.mip_levels || array_layer >= self.array_layers {
            return UNDEFINED_LAYOUT;
        }
        self.slots[self.slot(aspect, mip_level, array_layer)]
    }

    pub fn set(&mut self, range: &SubresourceRange, layout: u32) {
        let range = self.widened(range);
        let aspects = range.aspect & self.aspects;
        if aspects == 0 {
            return;
        }
        let Some((base_mip_level, mip_end, base_array_layer, layer_end)) = self.window(
            range.base_mip_level,
            range.level_count,
            range.base_array_layer,
            range.layer_count,
        ) else {
            return;
        };
        for aspect in ASPECTS {
            if aspects & aspect == 0 {
                continue;
            }
            let index = aspect_index(aspect).expect("layout aspect is known");
            for mip_level in base_mip_level..mip_end {
                for array_layer in base_array_layer..layer_end {
                    let slot = self.slot(index, mip_level, array_layer);
                    self.slots[slot] = layout;
                }
            }
        }
    }

    fn window(
        &self,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
    ) -> Option<(u32, u32, u32, u32)> {
        let mip_end = resolve_end(
            base_mip_level,
            level_count,
            self.mip_levels,
            REMAINING_MIP_LEVELS,
        );
        let layer_end = resolve_end(
            base_array_layer,
            layer_count,
            self.array_layers,
            REMAINING_ARRAY_LAYERS,
        );
        if base_mip_level >= mip_end || base_array_layer >= layer_end {
            return None;
        }
        Some((base_mip_level, mip_end, base_array_layer, layer_end))
    }

    pub fn ranges(&self) -> Vec<LayoutRange> {
        self.ranges_in(
            ALL_ASPECTS,
            0,
            REMAINING_MIP_LEVELS,
            0,
            REMAINING_ARRAY_LAYERS,
            true,
        )
    }

    pub fn runs(
        &self,
        aspects: u32,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
    ) -> Vec<LayoutRange> {
        self.ranges_in(
            aspects,
            base_mip_level,
            level_count,
            base_array_layer,
            layer_count,
            false,
        )
    }

    fn ranges_in(
        &self,
        aspects: u32,
        base_mip_level: u32,
        level_count: u32,
        base_array_layer: u32,
        layer_count: u32,
        populated: bool,
    ) -> Vec<LayoutRange> {
        let aspects = aspects & self.aspects;
        if aspects == 0 {
            return Vec::new();
        }
        let Some((base_mip_level, mip_end, base_array_layer, layer_end)) =
            self.window(base_mip_level, level_count, base_array_layer, layer_count)
        else {
            return Vec::new();
        };
        let mut ranges = Vec::new();
        let mut uniform = None;
        let mut uniform_value = UNDEFINED_LAYOUT;
        let mut uniform_holds = true;
        for aspect in ASPECTS {
            if aspects & aspect == 0 {
                continue;
            }
            for mip_level in base_mip_level..mip_end {
                for array_layer in base_array_layer..layer_end {
                    let layout = self.layout(aspect, mip_level, array_layer);
                    if uniform_holds {
                        match uniform {
                            None => uniform_value = layout,
                            Some(()) if uniform_value != layout => uniform_holds = false,
                            Some(()) => {}
                        }
                        uniform = Some(());
                    }
                }
            }
            if !uniform_holds {
                break;
            }
        }
        if uniform_holds && (uniform_value != UNDEFINED_LAYOUT || !populated) {
            for aspect in ASPECTS {
                if aspects & aspect == 0 {
                    continue;
                }
                ranges.push(LayoutRange {
                    range: SubresourceRange {
                        aspect,
                        base_mip_level,
                        level_count: mip_end - base_mip_level,
                        base_array_layer,
                        layer_count: layer_end - base_array_layer,
                    },
                    layout: uniform_value,
                });
            }
            return ranges;
        }
        for aspect in ASPECTS {
            if aspects & aspect == 0 {
                continue;
            }
            self.push_runs(
                aspect,
                base_mip_level,
                mip_end,
                base_array_layer,
                layer_end,
                populated,
                &mut ranges,
            );
        }
        ranges
    }

    fn push_runs(
        &self,
        aspect: u32,
        base_mip_level: u32,
        mip_end: u32,
        base_array_layer: u32,
        layer_end: u32,
        populated: bool,
        ranges: &mut Vec<LayoutRange>,
    ) {
        for mip_level in base_mip_level..mip_end {
            let mut array_layer = base_array_layer;
            while array_layer < layer_end {
                let layout = self.layout(aspect, mip_level, array_layer);
                let mut next = array_layer + 1;
                while next < layer_end && self.layout(aspect, mip_level, next) == layout {
                    next += 1;
                }
                if layout != UNDEFINED_LAYOUT || !populated {
                    ranges.push(LayoutRange {
                        range: SubresourceRange {
                            aspect,
                            base_mip_level: mip_level,
                            level_count: 1,
                            base_array_layer: array_layer,
                            layer_count: next - array_layer,
                        },
                        layout,
                    });
                }
                array_layer = next;
            }
        }
    }

    fn slot(&self, aspect: usize, mip_level: u32, array_layer: u32) -> usize {
        aspect * self.unit_stride
            + mip_level as usize * self.array_layers as usize
            + array_layer as usize
    }
}

fn resolve_end(base: u32, count: u32, limit: u32, remaining: u32) -> u32 {
    if count == remaining {
        limit
    } else {
        base.saturating_add(count).min(limit)
    }
}

pub fn merge_depth_stencil(transitions: Vec<LayoutTransition>) -> Vec<LayoutTransition> {
    let mut merged: Vec<LayoutTransition> = Vec::with_capacity(transitions.len());
    let mut taken = vec![false; transitions.len()];
    for (index, transition) in transitions.iter().enumerate() {
        if taken[index] {
            continue;
        }
        if transition.range.aspect == ASPECT_DEPTH {
            let partner = transitions
                .iter()
                .enumerate()
                .position(|(other, candidate)| {
                    other != index
                        && !taken[other]
                        && candidate.range.aspect == ASPECT_STENCIL
                        && candidate.from == transition.from
                        && candidate.range.base_mip_level == transition.range.base_mip_level
                        && candidate.range.level_count == transition.range.level_count
                        && candidate.range.base_array_layer == transition.range.base_array_layer
                        && candidate.range.layer_count == transition.range.layer_count
                });
            if let Some(partner) = partner {
                taken[partner] = true;
                merged.push(LayoutTransition {
                    range: SubresourceRange {
                        aspect: ASPECT_DEPTH_STENCIL,
                        ..transition.range
                    },
                    from: transition.from,
                });
                continue;
            }
        }
        merged.push(*transition);
    }
    merged
}

fn aspect_index(aspect: u32) -> Option<usize> {
    match aspect {
        ASPECT_COLOR => Some(0),
        ASPECT_DEPTH => Some(1),
        ASPECT_STENCIL => Some(2),
        ASPECT_PLANE_0 => Some(3),
        ASPECT_PLANE_1 => Some(4),
        ASPECT_PLANE_2 => Some(5),
        _ => None,
    }
}
