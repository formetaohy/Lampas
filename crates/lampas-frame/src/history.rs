use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_image::ClearValue;
use lampas_image::{ImageAspect, PixelFormat, TexelWindow, mip_extent};
use lampas_model::vulkan::layout::aspect_flag;
use lampas_model::vulkan::{
    ClearAttachment, Command, ContentStage, DynamicState, Object, SubresourceRange,
};
use thiserror::Error;

use crate::capture::{Capture, FrameOp};
use crate::frame::{
    AttachmentUsage, DrawState, Event, EventAttachment, EventKind, Frame, MAX_EXECUTION_DEPTH,
    StateSource,
};

#[derive(Debug, Error)]
pub enum Error {
    #[error("the frame carries no resource {0}")]
    MissingImage(ObjectId),
    #[error("resource {0} is not an image")]
    NotImage(ObjectId),
    #[error("image {image} uses format {format}, which pixel history cannot read")]
    UnreadableFormat { image: ObjectId, format: u32 },
    #[error("image {image} cannot be read at this pixel: {source}")]
    Window {
        image: ObjectId,
        #[source]
        source: lampas_image::Error,
    },
    #[error(
        "image {image} stored {pitch} bytes per row at mip {mip_level}, but its geometry needs {expected}"
    )]
    ContentRowPitch {
        image: ObjectId,
        mip_level: u32,
        pitch: u32,
        expected: u32,
    },
    #[error(
        "image {image} has extent {extent:?} at mip {mip_level}, which leaves no pixel {x},{y}"
    )]
    PixelOutside {
        image: ObjectId,
        extent: [u32; 3],
        mip_level: u32,
        x: u32,
        y: u32,
    },
    #[error("image {image} has {layers} layer(s), so it has no layer {layer}")]
    MissingLayer {
        image: ObjectId,
        layers: u32,
        layer: u32,
    },
    #[error("image {image} uses format {format}, which carries no {aspect} aspect")]
    MissingAspect {
        image: ObjectId,
        format: &'static str,
        aspect: &'static str,
    },
    #[error("the frame cannot be walked: {0}")]
    Frame(#[from] crate::Error),
}

#[derive(Clone, Copy, Debug)]
pub struct Request {
    pub image: ObjectId,
    pub x: u32,
    pub y: u32,
    pub mip_level: u32,
    pub array_layer: u32,
    pub aspect: ImageAspect,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Resolution {
    Exact,
    Unknown,
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum WriterKind {
    Acquire,
    Load,
    Draw,
    Dispatch,
    Copy,
    Clear,
    Resolve,
    StoreDiscard,
    Host,
}

impl WriterKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Acquire => "acquire",
            Self::Load => "load",
            Self::Draw => "draw",
            Self::Dispatch => "dispatch",
            Self::Copy => "copy",
            Self::Clear => "clear",
            Self::Resolve => "resolve",
            Self::StoreDiscard => "discard",
            Self::Host => "host",
        }
    }

    pub const fn carries_value(self) -> bool {
        !matches!(self, Self::StoreDiscard | Self::Acquire)
    }

    pub const fn proves_write(self) -> bool {
        matches!(self, Self::Load | Self::Clear | Self::Copy | Self::Resolve)
    }
}

#[derive(Clone, Debug)]
pub struct DiscardRectangles {
    pub mode: u32,
    pub rectangles: Vec<lampas_model::vulkan::Rect>,
}

const DISCARD_RECTANGLE_MODE_INCLUSIVE: u32 = 0;

#[derive(Clone, Debug)]
pub struct Tests {
    pub depth_test: bool,
    pub depth_write: bool,
    pub depth_compare: u32,
    pub stencil_test: bool,
    pub cull_mode: u32,
    pub front_face: u32,
    pub topology: u32,
    pub color_write_mask: Option<u32>,
    pub color_write_enable: Option<bool>,
    pub blend: bool,
    pub logic_op_enable: bool,
    pub logic_op: u32,
    pub channels: u8,
    pub stencil_front_write_mask: u32,
    pub stencil_back_write_mask: u32,
    pub depth_read_only: bool,
    pub stencil_read_only: bool,
    pub rasterizer_discard: bool,
    pub sample_mask: [u32; 2],
    pub discard_rectangles: Option<DiscardRectangles>,
    pub exclusive_scissors: Vec<lampas_model::vulkan::Rect>,
    pub viewport_known: bool,
    pub scissor_known: bool,
}

impl Tests {
    pub fn analytic_blockers(&self, aspect: ImageAspect, x: u32, y: u32) -> Vec<&'static str> {
        let mut blockers = Vec::new();
        if self.rasterizer_discard {
            blockers.push("rasterization discard");
        }
        if self.sample_mask.iter().all(|mask| *mask == 0) {
            blockers.push("sample mask");
        }
        match aspect {
            ImageAspect::Color
            | ImageAspect::Plane0
            | ImageAspect::Plane1
            | ImageAspect::Plane2 => {
                if self.color_write_mask == Some(0) {
                    blockers.push("color write mask");
                }
                if self.color_write_enable == Some(false) {
                    blockers.push("color write enable");
                }
                if self.channels == 0 {
                    if self.logic_op_enable && self.logic_op == LOGIC_OP_NO_OP {
                        blockers.push("logic op keeps destination");
                    } else if self.blend {
                        blockers.push("blend keeps destination");
                    }
                }
            }
            ImageAspect::Depth => {
                if !self.depth_test {
                    blockers.push("depth test");
                }
                if !self.depth_write {
                    blockers.push("depth write");
                }
                if self.depth_read_only {
                    blockers.push("depth read-only layout");
                }
            }
            ImageAspect::Stencil => {
                if !self.stencil_test {
                    blockers.push("stencil test");
                }
                if self.stencil_front_write_mask == 0 && self.stencil_back_write_mask == 0 {
                    blockers.push("stencil write mask");
                }
                if self.stencil_read_only {
                    blockers.push("stencil read-only layout");
                }
            }
        }
        if self.discard_rectangles.as_ref().is_some_and(|discard| {
            let inside = discard
                .rectangles
                .iter()
                .any(|rectangle| rect_contains(x, y, rectangle.offset, rectangle.extent));
            match discard.mode == DISCARD_RECTANGLE_MODE_INCLUSIVE {
                true => !inside,
                false => inside,
            }
        }) {
            blockers.push("discard rectangle");
        }
        if self
            .exclusive_scissors
            .iter()
            .any(|scissor| rect_contains(x, y, scissor.offset, scissor.extent))
        {
            blockers.push("exclusive scissor");
        }
        blockers
    }

    pub fn sample_masked(&self, index: u32) -> bool {
        let word = self.sample_mask[(index / 32).min(1) as usize];
        index < 64 && word & (1 << (index % 32)) != 0
    }
}

const LOGIC_OP_NO_OP: u32 = 5;
const LOGIC_OP_CLEAR: u32 = 0;
const LOGIC_OP_COPY: u32 = 3;

const BLEND_FACTOR_ZERO: u32 = 0;
const BLEND_FACTOR_ONE: u32 = 1;

const BLEND_OP_ADD: u32 = 0;
const BLEND_OP_REVERSE_SUBTRACT: u32 = 2;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum BlendEffect {
    SourceIdentity,
    Composite,
    KeepsDestination,
}

fn blend_effect(op: u32, source: u32, destination: u32) -> BlendEffect {
    match op {
        BLEND_OP_ADD => {
            if source == BLEND_FACTOR_ZERO && destination == BLEND_FACTOR_ONE {
                BlendEffect::KeepsDestination
            } else if source == BLEND_FACTOR_ONE && destination == BLEND_FACTOR_ZERO {
                BlendEffect::SourceIdentity
            } else {
                BlendEffect::Composite
            }
        }
        BLEND_OP_REVERSE_SUBTRACT => {
            if source == BLEND_FACTOR_ZERO && destination == BLEND_FACTOR_ONE {
                BlendEffect::KeepsDestination
            } else {
                BlendEffect::Composite
            }
        }
        _ => BlendEffect::Composite,
    }
}

fn blend_channel_writable(color: BlendEffect, alpha: BlendEffect, write_mask: u32) -> u8 {
    let mut channels = 0u8;
    match color {
        BlendEffect::SourceIdentity | BlendEffect::Composite => {
            channels |= (write_mask & 0x7) as u8;
        }
        BlendEffect::KeepsDestination => {}
    }
    match alpha {
        BlendEffect::SourceIdentity | BlendEffect::Composite => {
            if write_mask & 0x8 != 0 {
                channels |= 0x8;
            }
        }
        BlendEffect::KeepsDestination => {}
    }
    channels
}

fn logic_op_identity(op: u32) -> bool {
    op == LOGIC_OP_COPY || op == LOGIC_OP_CLEAR
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum VariantKind {
    DepthTestDisabled,
    StencilTestDisabled,
    CullingDisabled,
    RasterizerDiscardDisabled,
    WriteMaskDisabled { slot: u32 },
    BlendDisabled { slot: u32 },
}

impl VariantKind {
    pub const fn name(self) -> &'static str {
        match self {
            Self::DepthTestDisabled => "depthTestDisabled",
            Self::StencilTestDisabled => "stencilTestDisabled",
            Self::CullingDisabled => "cullingDisabled",
            Self::RasterizerDiscardDisabled => "rasterizerDiscardDisabled",
            Self::WriteMaskDisabled { .. } => "writeMaskDisabled",
            Self::BlendDisabled { .. } => "blendDisabled",
        }
    }

    pub const fn blocker(self) -> &'static str {
        match self {
            Self::DepthTestDisabled => "depth test",
            Self::StencilTestDisabled => "stencil test",
            Self::CullingDisabled => "face culling",
            Self::RasterizerDiscardDisabled => "rasterization discard",
            Self::WriteMaskDisabled { .. } => "color write mask",
            Self::BlendDisabled { .. } => "blend",
        }
    }

    pub fn suppresses(self, state: &DynamicState) -> bool {
        match self {
            Self::DepthTestDisabled => matches!(
                state,
                DynamicState::DepthTestEnable(_)
                    | DynamicState::DepthBoundsTestEnable(_)
                    | DynamicState::DepthCompareOp(_)
            ),
            Self::StencilTestDisabled => matches!(state, DynamicState::StencilTestEnable(_)),
            Self::CullingDisabled => matches!(state, DynamicState::CullMode(_)),
            Self::RasterizerDiscardDisabled => {
                matches!(state, DynamicState::RasterizerDiscardEnable(_))
            }
            Self::WriteMaskDisabled { .. } | Self::BlendDisabled { .. } => false,
        }
    }

    pub fn rewrites(self, state: &DynamicState) -> Option<DynamicState> {
        match self {
            Self::WriteMaskDisabled { slot } => match state {
                DynamicState::ColorWriteMask { first, masks } => {
                    let index = slot.checked_sub(*first)? as usize;
                    let mut masks = masks.clone();
                    let current = masks.get_mut(index)?;
                    *current = 0xF;
                    Some(DynamicState::ColorWriteMask {
                        first: *first,
                        masks,
                    })
                }
                _ => None,
            },
            Self::BlendDisabled { slot } => match state {
                DynamicState::ColorBlendEnable { first, masks } => {
                    let index = slot.checked_sub(*first)? as usize;
                    let mut masks = masks.clone();
                    let current = masks.get_mut(index)?;
                    *current = 0;
                    Some(DynamicState::ColorBlendEnable {
                        first: *first,
                        masks,
                    })
                }
                _ => None,
            },
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VariantResult {
    pub kind: VariantKind,
    pub wrote: bool,
}

pub fn candidate_variants(writer: &Writer) -> Vec<VariantKind> {
    let Some(tests) = writer.tests.as_ref() else {
        return Vec::new();
    };
    let mut variants = Vec::new();
    if tests.depth_test {
        variants.push(VariantKind::DepthTestDisabled);
    }
    if tests.stencil_test {
        variants.push(VariantKind::StencilTestDisabled);
    }
    if tests.cull_mode != 0 {
        variants.push(VariantKind::CullingDisabled);
    }
    if tests.rasterizer_discard {
        variants.push(VariantKind::RasterizerDiscardDisabled);
    }
    if let Some(slot) = writer.color_slot {
        if tests.color_write_mask.is_some_and(|mask| mask != 0xF) {
            variants.push(VariantKind::WriteMaskDisabled { slot });
        }
        if tests.blend {
            variants.push(VariantKind::BlendDisabled { slot });
        }
    }
    variants
}

#[derive(Clone, Copy, Debug)]
pub struct Probe {
    pub image: ObjectId,
    pub aspect: ImageAspect,
    pub mip_level: u32,
    pub array_layer: u32,
}

#[derive(Clone, Debug)]
pub struct Writer {
    pub event: u32,
    pub index: usize,
    pub depth: u32,
    pub kind: WriterKind,
    pub label: String,
    pub pipeline: Option<ObjectId>,
    pub attachment: Option<usize>,
    pub color_slot: Option<u32>,
    pub probe: u32,
    pub resolution: Resolution,
    pub tests: Option<Tests>,
    pub blockers: Vec<&'static str>,
    pub clear: Option<ClearValue>,
    pub probes: Vec<Probe>,
}

#[derive(Clone, Copy, Debug)]
pub struct Reading {
    bytes: [u8; 16],
    len: usize,
    value: [f64; 4],
    channels: u8,
}

impl Reading {
    pub fn of(
        image: ObjectId,
        bytes: &[u8],
        format: PixelFormat,
        aspect: ImageAspect,
        window: TexelWindow,
    ) -> Result<Self, Error> {
        let decode = |source: lampas_image::Error| Error::Window { image, source };
        let view = lampas_image::ImageView::new(
            format,
            aspect,
            window.extent,
            window.element_bytes,
            bytes,
        )
        .map_err(decode)?;
        let texel = view.texel_rgba32f(window.local).map_err(decode)?;
        let mut value = [0.0f64; 4];
        for (slot, source) in value.iter_mut().zip(texel.iter()) {
            *slot = f64::from(*source);
        }
        let mut channels = 0u8;
        if let Some(plane) = format.plane_layout(aspect) {
            channels = plane.channels as u8;
            value = [0.0f64; 4];
            for channel in 0..plane.channels as usize {
                let source = plane.channel(bytes, channel * plane.channel_bytes as usize);
                if channel < value.len() {
                    value[channel] = f64::from(source);
                }
            }
        }
        let mut storage = [0u8; 16];
        let len = match window.is_block() {
            true => {
                let identity = view.texel_rgba8(window.local).map_err(decode)?;
                storage[..4].copy_from_slice(&identity);
                4
            }
            false => {
                let size = window.element_bytes as usize;
                let element = bytes.get(..size).ok_or_else(|| {
                    decode(lampas_image::Error::Truncated {
                        format: format.name(),
                        width: window.extent[0],
                        height: window.extent[1],
                        pitch: window.element_bytes,
                        needed: window.bytes(),
                        available: bytes.len() as u64,
                    })
                })?;
                storage[..size].copy_from_slice(element);
                size
            }
        };
        Ok(Self {
            bytes: storage,
            len,
            value,
            channels,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    pub fn value(&self) -> [f64; 4] {
        self.value
    }

    pub fn channels(&self) -> u8 {
        self.channels
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SampleChange {
    pub samples: u32,
    pub written: u64,
    pub complete: bool,
}

impl SampleChange {
    pub const fn changed(self) -> bool {
        self.written != 0
    }

    pub fn written_mask(self) -> Option<u64> {
        (self.samples > 0).then_some(self.written)
    }
}

#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub value: Option<Reading>,
    pub samples: Vec<Reading>,
    pub depth: Vec<Reading>,
    pub stencil: Vec<Reading>,
}

impl Snapshot {
    pub fn of(value: Option<Reading>, samples: Vec<Reading>) -> Self {
        Self {
            value,
            samples,
            depth: Vec::new(),
            stencil: Vec::new(),
        }
    }

    pub fn sample_values(&self) -> &[Reading] {
        if self.samples.is_empty() {
            self.value.as_slice()
        } else {
            &self.samples
        }
    }

    pub fn change(&self, other: &Self) -> SampleChange {
        self.masked_change(other, None)
    }

    pub fn masked_change(&self, other: &Self, mask: Option<&[bool]>) -> SampleChange {
        let before = self.sample_values();
        let after = other.sample_values();
        if before.is_empty() || after.is_empty() {
            return SampleChange::default();
        }
        let differs = |left: &[u8], right: &[u8]| match mask {
            None => left != right,
            Some(mask) => {
                left.iter()
                    .zip(right.iter())
                    .enumerate()
                    .any(|(index, (left, right))| {
                        mask.get(index).copied().unwrap_or(true) && left != right
                    })
            }
        };
        let samples = before.len().max(after.len()) as u32;
        let mut written = 0u64;
        if before.len() == 1 {
            for (index, candidate) in after.iter().enumerate() {
                if differs(before[0].bytes(), candidate.bytes()) {
                    written |= 1u64 << (index.min(63) as u32);
                }
            }
        } else if after.len() == 1 {
            for (index, candidate) in before.iter().enumerate() {
                if differs(candidate.bytes(), after[0].bytes()) {
                    written |= 1u64 << (index.min(63) as u32);
                }
            }
        } else {
            for (index, pair) in before.iter().zip(after.iter()).enumerate() {
                if differs(pair.0.bytes(), pair.1.bytes()) {
                    written |= 1u64 << (index.min(63) as u32);
                }
            }
        }
        SampleChange {
            samples,
            written,
            complete: before.len() == after.len(),
        }
    }

    pub fn informative(&self) -> bool {
        self.value.is_some()
            || !self.samples.is_empty()
            || !self.depth.is_empty()
            || !self.stencil.is_empty()
    }

    pub fn differs(&self, other: &Self) -> bool {
        self.change(other).changed()
    }

    pub fn depth_changed(&self, other: &Self) -> Option<bool> {
        changed(&self.depth, &other.depth)
    }

    pub fn stencil_changed(&self, other: &Self) -> Option<bool> {
        changed(&self.stencil, &other.stencil)
    }
}

fn changed(before: &[Reading], after: &[Reading]) -> Option<bool> {
    if before.is_empty() || after.is_empty() {
        return None;
    }
    Some(
        before
            .iter()
            .zip(after.iter())
            .any(|(left, right)| left.bytes() != right.bytes()),
    )
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub writer: Writer,
    pub before: Snapshot,
    pub after: Snapshot,
    pub change: SampleChange,
    pub changed: bool,
    pub probed: bool,
    pub variants: Vec<VariantResult>,
}

impl Entry {
    pub fn depth_changed(&self) -> Option<bool> {
        self.before.depth_changed(&self.after)
    }

    pub fn stencil_changed(&self) -> Option<bool> {
        self.before.stencil_changed(&self.after)
    }

    pub fn blocked_by(&self) -> Vec<&'static str> {
        let mut blockers: Vec<&'static str> = self.writer.blockers.clone();
        for variant in self.variants.iter().filter(|variant| variant.wrote) {
            if !blockers.contains(&variant.kind.blocker()) {
                blockers.push(variant.kind.blocker());
            }
        }
        blockers
    }
}

#[derive(Clone, Debug)]
pub struct Observation {
    pub writer: Writer,
    pub after: Snapshot,
    pub probed: bool,
    pub variants: Vec<VariantResult>,
}

#[derive(Clone, Debug)]
pub struct History {
    pub plan: Plan,
    pub initial: Snapshot,
    pub entries: Vec<Entry>,
    pub first_change: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct Plan {
    pub image: ObjectId,
    pub format: PixelFormat,
    pub extent: [u32; 3],
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub aspect: ImageAspect,
    pub window: TexelWindow,
    pub x: u32,
    pub y: u32,
    pub mip_level: u32,
    pub array_layer: u32,
    pub writers: Vec<Writer>,
    pub truncated: bool,
    pub notes: Vec<String>,
}

fn resolve_aspect(format: PixelFormat, aspect: ImageAspect) -> Option<ImageAspect> {
    match format.is_multiplanar() {
        true => match aspect {
            ImageAspect::Color => Some(ImageAspect::Plane0),
            ImageAspect::Plane0 | ImageAspect::Plane1 | ImageAspect::Plane2 => Some(aspect),
            ImageAspect::Depth | ImageAspect::Stencil => None,
        },
        false => match aspect {
            ImageAspect::Plane0 | ImageAspect::Plane1 | ImageAspect::Plane2 => None,
            other => Some(other),
        },
    }
}

pub fn plan(
    capture: &Capture,
    frame: &Frame,
    request: Request,
    limit: usize,
) -> Result<Plan, Error> {
    let Some(Object::Image(image)) = capture
        .objects
        .get(request.image)
        .map(|entry| &entry.object)
    else {
        return Err(Error::NotImage(request.image));
    };
    let format = PixelFormat::from_vulkan_code(image.format).ok_or(Error::UnreadableFormat {
        image: request.image,
        format: image.format,
    })?;
    if request.mip_level >= image.mip_levels {
        return Err(Error::PixelOutside {
            image: request.image,
            extent: image.extent,
            mip_level: request.mip_level,
            x: request.x,
            y: request.y,
        });
    }
    if request.array_layer >= image.array_layers {
        return Err(Error::MissingLayer {
            image: request.image,
            layers: image.array_layers,
            layer: request.array_layer,
        });
    }
    let aspect = resolve_aspect(format, request.aspect).ok_or(Error::MissingAspect {
        image: request.image,
        format: format.name(),
        aspect: request.aspect.name(),
    })?;
    let layout = format.aspect_layout(aspect).ok_or(Error::MissingAspect {
        image: request.image,
        format: format.name(),
        aspect: aspect.name(),
    })?;
    let extent = mip_extent(image.extent, request.mip_level);
    let window = layout
        .texel_window(aspect, extent, request.x, request.y)
        .ok_or(Error::PixelOutside {
            image: request.image,
            extent,
            mip_level: request.mip_level,
            x: request.x,
            y: request.y,
        })?;
    let request = Request { aspect, ..request };
    let traced = Probe {
        image: request.image,
        aspect: request.aspect,
        mip_level: request.mip_level,
        array_layer: request.array_layer,
    };
    let ordinals: BTreeSet<u32> = frame
        .events
        .iter()
        .filter(|event| matches!(event.kind, EventKind::Copy | EventKind::Clear))
        .filter(|event| writes_image(event, request.image))
        .map(|event| event.command_end.saturating_sub(1))
        .collect();
    let commands = commands_at(capture, frame, &ordinals)?;
    let host_images: BTreeMap<u64, &lampas_model::vulkan::HostImageEvent> = capture
        .frame_ops_for(frame.frame)
        .filter_map(|operation| match operation {
            FrameOp::HostImage(event) => Some((event.sequence, event)),
            _ => None,
        })
        .collect();
    let mut writers = Vec::new();
    let mut notes = Vec::new();
    let mut related: Vec<Probe> = Vec::new();
    let mut pass_depth: Option<u32> = None;
    for (index, event) in frame.events.iter().enumerate() {
        if let Some(depth) = pass_depth
            && event.depth <= depth
        {
            pass_depth = None;
            related.clear();
        }
        if let EventKind::Pass = event.kind {
            if let Some(depth_target) = event.depth_target
                && depth_target != request.image
            {
                related = aspect_probes(
                    capture,
                    depth_target,
                    request.array_layer,
                    request.mip_level,
                );
            }
            pass_depth = Some(event.depth);
        }
        match event.kind {
            EventKind::Pass => {
                if !inside_render_area(request, event) {
                    continue;
                }
                let subpasses: Vec<&Event> = frame
                    .events
                    .iter()
                    .filter(|candidate| {
                        candidate.parent == Some(index) && candidate.kind == EventKind::Subpass
                    })
                    .collect();
                let subpass_event =
                    |subpass: u32| -> Option<&Event> { subpasses.get(subpass as usize).copied() };
                let load_probe = |attachment: &EventAttachment| {
                    subpass_event(attachment.first_use)
                        .map(|subpass| subpass.command_end)
                        .unwrap_or(event.command_end)
                };
                let close_probe = |subpass: Option<u32>| {
                    subpass
                        .and_then(subpass_event)
                        .map(|subpass| subpass.close_command_end)
                        .unwrap_or(event.close_command_end)
                };
                let mut resolved = false;
                for (attachment_index, attachment) in event.attachments.iter().enumerate() {
                    if resolve_covers(attachment, request) {
                        if !resolved {
                            resolved = true;
                            writers.push(Writer {
                                event: event.id.raw(),
                                index,
                                depth: event.depth,
                                kind: WriterKind::Resolve,
                                label: event.label.clone(),
                                pipeline: None,
                                attachment: None,
                                color_slot: None,
                                probe: close_probe(attachment.resolve_use),
                                resolution: Resolution::Exact,
                                tests: None,
                                blockers: Vec::new(),
                                clear: None,
                                probes: probes_of(traced, &related),
                            });
                        }
                        continue;
                    }
                    if attachment.image != request.image
                        || !subresource_covers(attachment.subresource, request)
                        || attachment.first_use == u32::MAX
                    {
                        continue;
                    }
                    let (load_op, store_op) = match request.aspect {
                        ImageAspect::Stencil => {
                            (attachment.stencil_load_op, attachment.stencil_store_op)
                        }
                        _ => (attachment.load_op, attachment.store_op),
                    };
                    if load_op == ATTACHMENT_LOAD_CLEAR {
                        writers.push(Writer {
                            event: event.id.raw(),
                            index,
                            depth: event.depth,
                            kind: WriterKind::Load,
                            label: event.label.clone(),
                            pipeline: None,
                            attachment: Some(attachment_index),
                            color_slot: attachment.color_index,
                            probe: load_probe(attachment),
                            resolution: Resolution::Exact,
                            tests: None,
                            blockers: Vec::new(),
                            clear: Some(attachment.clear),
                            probes: probes_of(traced, &related),
                        });
                    }
                    if store_op == ATTACHMENT_STORE_DONT_CARE {
                        writers.push(Writer {
                            event: event.id.raw(),
                            index,
                            depth: event.depth,
                            kind: WriterKind::StoreDiscard,
                            label: event.label.clone(),
                            pipeline: None,
                            attachment: Some(attachment_index),
                            color_slot: attachment.color_index,
                            probe: close_probe(Some(attachment.last_use)),
                            resolution: Resolution::Exact,
                            tests: None,
                            blockers: Vec::new(),
                            clear: None,
                            probes: probes_of(traced, &related),
                        });
                    }
                }
            }
            EventKind::Draw => {
                let attached = attachment_of(event, request.image, request.aspect);
                let raster = attached.is_some_and(|index| {
                    let attachment = &event.attachments[index];
                    attachment_covers(attachment, request)
                        && multiview_covers(event, attachment, request)
                        && inside_render_area(request, event)
                        && event
                            .state
                            .as_ref()
                            .is_none_or(|state| covered_by_raster(state, request))
                });
                if !raster && !descriptor_writes(event, capture, request) {
                    continue;
                }
                let probes = probes_of(traced, &related);
                let tests = event.state.as_ref().and_then(|state| {
                    tests(
                        capture,
                        event.pipeline,
                        state,
                        attached.map(|index| &event.attachments[index]),
                    )
                });
                let blockers = tests
                    .as_ref()
                    .map(|tests| tests.analytic_blockers(request.aspect, request.x, request.y))
                    .unwrap_or_default();
                writers.push(Writer {
                    event: event.id.raw(),
                    index,
                    depth: event.depth,
                    kind: WriterKind::Draw,
                    label: event.label.clone(),
                    pipeline: event.pipeline,
                    attachment: attached,
                    color_slot: attached.and_then(|index| event.attachments[index].color_index),
                    probe: event.command_end,
                    resolution: Resolution::Unknown,
                    tests,
                    blockers,
                    clear: None,
                    probes,
                });
            }
            EventKind::Dispatch => {
                if !descriptor_writes(event, capture, request) {
                    continue;
                }
                writers.push(Writer {
                    event: event.id.raw(),
                    index,
                    depth: event.depth,
                    kind: WriterKind::Dispatch,
                    label: event.label.clone(),
                    pipeline: event.pipeline,
                    attachment: None,
                    color_slot: None,
                    probe: event.command_end,
                    resolution: Resolution::Unknown,
                    tests: None,
                    blockers: Vec::new(),
                    clear: None,
                    probes: probes_of(traced, &related),
                });
            }
            EventKind::Copy | EventKind::Clear => {
                if !writes_image(event, request.image) {
                    continue;
                }
                let ordinal = event.command_end.saturating_sub(1);
                let covered = commands
                    .get(&ordinal)
                    .map(|command| command_covers(command, event, request, window))
                    .unwrap_or(Resolution::Unknown);
                if covered == Resolution::Unknown {
                    continue;
                }
                let clear = commands.get(&ordinal).and_then(|command| match command {
                    Command::ClearColorImage { value, .. } => Some(*value),
                    Command::ClearDepthStencilImage { depth, stencil, .. } => {
                        Some(ClearValue::DepthStencil {
                            depth: *depth,
                            stencil: *stencil,
                        })
                    }
                    Command::ClearAttachments { attachments, .. } => {
                        attachments.iter().find_map(|attachment| {
                            clear_attachment_covers(attachment, event, request)
                                .then_some(attachment.value)
                        })
                    }
                    _ => None,
                });
                writers.push(Writer {
                    event: event.id.raw(),
                    index,
                    depth: event.depth,
                    kind: if event.kind == EventKind::Clear {
                        WriterKind::Clear
                    } else {
                        WriterKind::Copy
                    },
                    label: event.label.clone(),
                    pipeline: None,
                    attachment: attachment_of(event, request.image, request.aspect),
                    color_slot: attachment_of(event, request.image, request.aspect)
                        .and_then(|index| event.attachments[index].color_index),
                    probe: event.command_end,
                    resolution: covered,
                    tests: None,
                    blockers: Vec::new(),
                    clear,
                    probes: probes_of(traced, &related),
                });
            }
            EventKind::Acquire if writes_image(event, request.image) => {
                writers.push(Writer {
                    event: event.id.raw(),
                    index,
                    depth: event.depth,
                    kind: WriterKind::Acquire,
                    label: event.label.clone(),
                    pipeline: None,
                    attachment: None,
                    color_slot: None,
                    probe: event.command_end,
                    resolution: Resolution::Exact,
                    tests: None,
                    blockers: Vec::new(),
                    clear: None,
                    probes: Vec::new(),
                });
            }
            EventKind::HostImage => {
                let Some(host_image) = host_images.get(&event.submission) else {
                    continue;
                };
                if !host_image_writes(host_image, request, window) {
                    continue;
                }
                writers.push(Writer {
                    event: event.id.raw(),
                    index,
                    depth: event.depth,
                    kind: WriterKind::Host,
                    label: event.label.clone(),
                    pipeline: None,
                    attachment: None,
                    color_slot: None,
                    probe: event.command_end,
                    resolution: Resolution::Exact,
                    tests: None,
                    blockers: Vec::new(),
                    clear: None,
                    probes: Vec::new(),
                });
            }
            _ => {}
        }
    }
    writers.sort_by_key(|writer| writer.probe);
    if image.samples > 1 {
        notes.push(format!(
            "image #{} carries {} samples, so every writer reports one value per sample",
            request.image.raw(),
            image.samples
        ));
    }
    if window.is_block() {
        notes.push(format!(
            "the {}x{} block at {},{} holds this pixel, so every pixel in it reports the same value",
            format.block().width,
            format.block().height,
            window.offset[0],
            window.offset[1]
        ));
    }
    if let Some(plane) = layout.plane() {
        notes.push(format!(
            "aspect {} holds {} channel(s) of {} bit(s) per {}x{} pixels, so neighbouring pixels above the chroma rate share this element",
            aspect.name(),
            plane.channels,
            plane.channel_bits,
            plane.subsample_width,
            plane.subsample_height
        ));
    }
    let mut unique = BTreeSet::new();
    writers.retain(|writer| unique.insert((writer.probe, writer.kind, writer.attachment)));
    let truncated = writers.len() > limit;
    writers.truncate(limit);
    Ok(Plan {
        image: request.image,
        format,
        extent: image.extent,
        mip_levels: image.mip_levels,
        array_layers: image.array_layers,
        samples: image.samples,
        aspect,
        window,
        x: request.x,
        y: request.y,
        mip_level: request.mip_level,
        array_layer: request.array_layer,
        writers,
        truncated,
        notes,
    })
}

fn probes_of(traced: Probe, related: &[Probe]) -> Vec<Probe> {
    let mut probes = vec![traced];
    probes.extend(related.iter().copied());
    probes
}

fn aspect_probes(
    capture: &Capture,
    image: ObjectId,
    array_layer: u32,
    mip_level: u32,
) -> Vec<Probe> {
    let Some(Object::Image(target)) = capture.objects.get(image).map(|entry| &entry.object) else {
        return Vec::new();
    };
    let Some(format) = PixelFormat::from_vulkan_code(target.format) else {
        return Vec::new();
    };
    let layer = if array_layer < target.array_layers {
        array_layer
    } else {
        0
    };
    let mip_level = mip_level.min(target.mip_levels.saturating_sub(1));
    let mut probes = Vec::new();
    for aspect in [ImageAspect::Depth, ImageAspect::Stencil] {
        if format.aspect_layout(aspect).is_some() {
            probes.push(Probe {
                image,
                aspect,
                mip_level,
                array_layer: layer,
            });
        }
    }
    probes
}

pub fn content_readings(
    capture: &Capture,
    frame: u32,
    image: ObjectId,
    window: TexelWindow,
    mip_level: u32,
    array_layer: u32,
) -> Result<Option<Vec<Reading>>, Error> {
    let Some(snapshot) = capture.content_at(frame, image, ContentStage::Start) else {
        return Ok(None);
    };
    let lampas_model::vulkan::Content::Image {
        format,
        layers,
        extent,
        ..
    } = &snapshot.content
    else {
        return Ok(None);
    };
    let mut candidates: Vec<(&lampas_model::vulkan::ContentLayer, u32)> = layers
        .iter()
        .filter(|layer| {
            layer.aspect == window.aspect
                && layer.mip_level == mip_level
                && layer.array_layer == array_layer
        })
        .map(|layer| (layer, layer.sample))
        .collect();
    if candidates.is_empty() {
        return Ok(None);
    }
    candidates.sort_unstable_by_key(|(_, sample)| *sample);
    let layout = format
        .aspect_layout(window.aspect)
        .ok_or(Error::MissingAspect {
            image,
            format: format.name(),
            aspect: window.aspect.name(),
        })?;
    let geometry = layout.geometry(*extent, mip_level);
    let mut readings = Vec::with_capacity(candidates.len());
    for (layer, _) in candidates {
        if layer.row_pitch != geometry.row_bytes {
            return Err(Error::ContentRowPitch {
                image,
                mip_level,
                pitch: layer.row_pitch,
                expected: geometry.row_bytes,
            });
        }
        let offset = window
            .layer_offset(layer.row_pitch)
            .ok_or(Error::PixelOutside {
                image,
                extent: geometry.copy_extent,
                mip_level,
                x: window.pixel[0],
                y: window.pixel[1],
            })?;
        let start = usize::try_from(offset).unwrap_or(usize::MAX);
        let end = start
            .checked_add(window.element_bytes as usize)
            .ok_or(Error::PixelOutside {
                image,
                extent: geometry.copy_extent,
                mip_level,
                x: window.pixel[0],
                y: window.pixel[1],
            })?;
        let bytes = layer.data.get(start..end).ok_or_else(|| Error::Window {
            image,
            source: lampas_image::Error::Truncated {
                format: format.name(),
                width: window.extent[0],
                height: window.extent[1],
                pitch: layer.row_pitch,
                needed: end as u64,
                available: layer.data.len() as u64,
            },
        })?;
        readings.push(Reading::of(image, bytes, *format, window.aspect, window)?);
    }
    Ok(Some(readings))
}

impl Plan {
    pub fn initial(&self, capture: &Capture, frame: u32) -> Result<Snapshot, Error> {
        let Some(readings) = content_readings(
            capture,
            frame,
            self.image,
            self.window,
            self.mip_level,
            self.array_layer,
        )?
        else {
            return Ok(Snapshot::default());
        };
        Ok(Snapshot {
            value: readings.first().copied(),
            samples: readings,
            depth: Vec::new(),
            stencil: Vec::new(),
        })
    }

    pub fn traced_probe(&self) -> Probe {
        Probe {
            image: self.image,
            aspect: self.aspect,
            mip_level: self.mip_level,
            array_layer: self.array_layer,
        }
    }
}

fn byte_mask(format: PixelFormat, aspect: ImageAspect, channels: u8) -> Option<Vec<bool>> {
    if channels == 0xF {
        return None;
    }
    let channel_layout = format.aspect_channels(aspect)?;
    let len = usize::try_from(format.aspect_bytes(aspect)?).ok()?;
    let mut mask = vec![false; len];
    let mut covered = false;
    for channel in channel_layout {
        if channel.role.is_padding() {
            continue;
        }
        if !channel.role.is_color() && !matches!(channel.role, lampas_image::Role::Alpha) {
            return None;
        }
        let writable = match channel.role.write_slots().first() {
            Some(slot) if *slot < 4 => channels & (1 << slot) != 0,
            _ => return None,
        };
        if !writable {
            continue;
        }
        covered = true;
        let byte = usize::from(channel.offset / 8);
        let span = usize::from((channel.offset % 8 + u16::from(channel.bits)).div_ceil(8));
        for entry in mask
            .iter_mut()
            .take(byte.saturating_add(span).min(len))
            .skip(byte)
        {
            *entry = true;
        }
    }
    if !covered || mask.iter().all(|entry| *entry) {
        return None;
    }
    Some(mask)
}

impl History {
    pub fn build(plan: Plan, initial: Snapshot, observations: Vec<Observation>) -> Self {
        let mut entries = Vec::with_capacity(observations.len());
        let mut before = initial.clone();
        let mut first_change = None;
        for observation in observations {
            let Observation {
                writer,
                after,
                probed,
                variants,
            } = observation;
            if !writer.kind.carries_value() {
                entries.push(Entry {
                    writer,
                    before: before.clone(),
                    after: before.clone(),
                    change: SampleChange::default(),
                    changed: false,
                    probed,
                    variants,
                });
                continue;
            }
            let after = match writer.blockers.is_empty() && after.informative() {
                true => after,
                false => before.clone(),
            };
            let mask = writer
                .tests
                .as_ref()
                .filter(|_| writer.color_slot.is_some())
                .filter(|_| {
                    matches!(
                        plan.aspect,
                        ImageAspect::Color
                            | ImageAspect::Plane0
                            | ImageAspect::Plane1
                            | ImageAspect::Plane2
                    )
                })
                .and_then(|tests| byte_mask(plan.format, plan.aspect, tests.channels));
            let mut change = before.masked_change(&after, mask.as_deref());
            if change.samples == 0 {
                change.samples = plan.samples.max(1);
            }
            if writer.kind.proves_write() {
                let sample_count = change.samples.clamp(1, 64);
                change.written = u64::MAX >> (64 - sample_count);
            }
            let changed = probed && writer.blockers.is_empty() && change.changed();
            if changed && first_change.is_none() {
                first_change = Some(entries.len());
            }
            entries.push(Entry {
                writer,
                before: before.clone(),
                after: after.clone(),
                change,
                changed,
                probed,
                variants,
            });
            before = after;
        }
        Self {
            plan,
            initial,
            entries,
            first_change,
        }
    }
}

const ATTACHMENT_LOAD_CLEAR: u32 = 1;
const ATTACHMENT_STORE_DONT_CARE: u32 = 1;

fn attachment_aspect_covers(attachment: &EventAttachment, aspect: ImageAspect) -> bool {
    match aspect {
        ImageAspect::Color => attachment.usage.contains(AttachmentUsage::COLOR),
        ImageAspect::Depth | ImageAspect::Stencil => {
            attachment.usage.contains(AttachmentUsage::DEPTH_STENCIL)
        }
        ImageAspect::Plane0 | ImageAspect::Plane1 | ImageAspect::Plane2 => {
            attachment.usage.contains(AttachmentUsage::COLOR)
        }
    }
}

fn subresource_covers(range: Option<SubresourceRange>, request: Request) -> bool {
    range.is_none_or(|range| {
        range.covers(
            aspect_flag(request.aspect),
            request.mip_level,
            request.array_layer,
        )
    })
}

fn attachment_covers(attachment: &EventAttachment, request: Request) -> bool {
    attachment_aspect_covers(attachment, request.aspect)
        && subresource_covers(attachment.subresource, request)
}

fn resolve_covers(attachment: &EventAttachment, request: Request) -> bool {
    attachment.resolve == Some(request.image)
        && subresource_covers(attachment.resolve_subresource, request)
}

fn multiview_covers(event: &Event, attachment: &EventAttachment, request: Request) -> bool {
    let (base, layers) = attachment.subresource.map_or((0, u32::MAX), |range| {
        (range.base_array_layer, range.layer_count)
    });
    if layers <= 1 {
        return request.array_layer == base;
    }
    match event.view_mask {
        0 => true,
        mask => match request.array_layer.checked_sub(base) {
            Some(index) if index < u32::BITS => mask & (1 << index) != 0,
            _ => false,
        },
    }
}

fn writes_image(event: &Event, image: ObjectId) -> bool {
    event
        .edges
        .iter()
        .any(|edge| edge.resource == image && edge.access.writes())
}

fn host_image_writes(
    event: &lampas_model::vulkan::HostImageEvent,
    request: Request,
    window: TexelWindow,
) -> bool {
    use lampas_model::vulkan::{HostImageOp, ImageWrite};
    let point = window.request_point();
    let layers = |aspect: u32, mip: u32, base: u32, count: u32| {
        aspect & aspect_flag(request.aspect) != 0
            && mip == request.mip_level
            && request.array_layer >= base
            && request.array_layer < base.saturating_add(count.max(1))
    };
    match &event.op {
        HostImageOp::Transition(_) | HostImageOp::Download(_) => false,
        HostImageOp::Upload(writes) => writes.iter().any(|write: &ImageWrite| {
            write.image == request.image
                && layers(
                    write.subresource.aspect,
                    write.subresource.mip_level,
                    write.subresource.base_array_layer,
                    write.subresource.layer_count,
                )
                && offset_extent_contains(point, write.offset, write.extent)
        }),
        HostImageOp::Copy(regions) => regions.iter().any(|region| {
            region.destination == request.image
                && layers(
                    region.destination_subresource.aspect,
                    region.destination_subresource.mip_level,
                    region.destination_subresource.base_array_layer,
                    region.destination_subresource.layer_count,
                )
                && offset_extent_contains(point, region.destination_offset, region.extent)
        }),
    }
}

fn attachment_of(event: &Event, image: ObjectId, aspect: ImageAspect) -> Option<usize> {
    event.attachments.iter().position(|attachment| {
        attachment.image == image && attachment_aspect_covers(attachment, aspect)
    })
}

fn inside_render_area(request: Request, event: &Event) -> bool {
    let [x, y, width, height] = event.render_area;
    if width == 0 || height == 0 {
        return false;
    }
    let inside_x = request.x >= x && u64::from(request.x) < u64::from(x) + u64::from(width);
    let inside_y = request.y >= y && u64::from(request.y) < u64::from(y) + u64::from(height);
    inside_x && inside_y
}

fn descriptor_writes(event: &Event, capture: &Capture, request: Request) -> bool {
    let Some(state) = event.state.as_ref() else {
        return false;
    };
    let slots = state.slots_at(event.bind_point);
    event.descriptors(capture).iter().any(|binding| {
        if binding.resource != Some(request.image) {
            return false;
        }
        let storage = match binding.kind {
            lampas_model::vulkan::DescriptorKind::StorageImage => true,
            lampas_model::vulkan::DescriptorKind::Mutable => {
                let Some(slot) = slots.iter().find(|slot| slot.slot == binding.slot) else {
                    return false;
                };
                let Some(layout) = descriptor_layout(capture, slot) else {
                    return false;
                };
                layout.bindings.iter().any(|declared| {
                    declared.binding == binding.binding
                        && declared.mutable_types.contains(&STORAGE_IMAGE)
                })
            }
            _ => false,
        };
        if !storage {
            return false;
        }
        view_covers(capture, binding.view, request)
    })
}

fn view_covers(capture: &Capture, view: Option<ObjectId>, request: Request) -> bool {
    let Some(view) = view else {
        return true;
    };
    let Some(Object::ImageView(object)) = capture.objects.get(view).map(|entry| &entry.object)
    else {
        return true;
    };
    let range = SubresourceRange {
        aspect: object.aspects,
        base_mip_level: object.base_mip_level,
        level_count: object.level_count,
        base_array_layer: object.base_array_layer,
        layer_count: object.layer_count,
    };
    subresource_covers(Some(range), request)
}

fn descriptor_layout<'a>(
    capture: &'a Capture,
    slot: &crate::frame::DescriptorSlotState,
) -> Option<&'a lampas_model::vulkan::DescriptorSetLayout> {
    let layout = match slot.source {
        crate::frame::DescriptorSource::Set(set) => {
            let Some(Object::DescriptorSet(descriptor_set)) =
                capture.objects.get(set).map(|entry| &entry.object)
            else {
                return None;
            };
            descriptor_set.layout
        }
        crate::frame::DescriptorSource::Buffer { layout, .. } => layout,
    };
    match capture.objects.get(layout).map(|entry| &entry.object) {
        Some(Object::DescriptorSetLayout(layout)) => Some(layout),
        _ => None,
    }
}

const STORAGE_IMAGE: u32 = 3;

fn covered_by_raster(state: &DrawState, request: Request) -> bool {
    state.scissors.is_empty()
        || state
            .scissors
            .iter()
            .any(|scissor| rect_contains(request.x, request.y, scissor.offset, scissor.extent))
}

fn rect_contains(x: u32, y: u32, offset: [i32; 2], extent: [u32; 2]) -> bool {
    if extent[0] == 0 || extent[1] == 0 {
        return false;
    }
    let x = i64::from(x);
    let y = i64::from(y);
    let left = i64::from(offset[0]);
    let top = i64::from(offset[1]);
    x >= left && x < left + i64::from(extent[0]) && y >= top && y < top + i64::from(extent[1])
}

fn latest(state: &DrawState, wants: fn(&DynamicState) -> bool) -> Option<&DynamicState> {
    state
        .dynamic
        .iter()
        .rev()
        .find(|candidate| wants(candidate))
}

fn tests(
    capture: &Capture,
    id: Option<ObjectId>,
    state: &DrawState,
    attachment: Option<&EventAttachment>,
) -> Option<Tests> {
    use lampas_model::vulkan::DynamicKind;
    let id = id?;
    let Some(Object::GraphicsPipeline(pipeline)) =
        capture.objects.get(id).map(|entry| &entry.object)
    else {
        return None;
    };
    let color = attachment
        .and_then(|attachment| attachment.color_index)
        .unwrap_or(0) as usize;
    let dynamic = |kind: DynamicKind| state.dynamic_gated(pipeline, kind);
    let flag = |kind: DynamicKind| match dynamic(kind) {
        Some(
            DynamicState::DepthTestEnable(value)
            | DynamicState::DepthWriteEnable(value)
            | DynamicState::StencilTestEnable(value)
            | DynamicState::RasterizerDiscardEnable(value)
            | DynamicState::LogicOpEnable(value),
        ) => Some(*value),
        _ => None,
    };
    let has_depth_stencil = pipeline.has_state(lampas_model::vulkan::pipeline_state::DEPTH_STENCIL);
    let depth_test =
        has_depth_stencil && flag(DynamicKind::DepthTestEnable).unwrap_or(pipeline.depth_test);
    let depth_write =
        has_depth_stencil && flag(DynamicKind::DepthWriteEnable).unwrap_or(pipeline.depth_write);
    let depth_compare = match dynamic(DynamicKind::DepthCompareOp) {
        Some(DynamicState::DepthCompareOp(value)) => *value,
        _ => pipeline.depth_compare,
    };
    let stencil_test =
        has_depth_stencil && flag(DynamicKind::StencilTestEnable).unwrap_or(pipeline.stencil_test);
    let has_rasterization = pipeline.has_state(lampas_model::vulkan::pipeline_state::RASTERIZATION);
    let cull_mode = match dynamic(DynamicKind::CullMode) {
        Some(DynamicState::CullMode(value)) => *value,
        _ if has_rasterization => pipeline.cull_mode,
        _ => 0,
    };
    let topology = match dynamic(DynamicKind::PrimitiveTopology) {
        Some(DynamicState::PrimitiveTopology(value)) => *value,
        _ => pipeline.topology,
    };
    let rasterizer_discard = has_rasterization
        && flag(DynamicKind::RasterizerDiscardEnable).unwrap_or(pipeline.rasterizer_discard);
    let logic_op_enable = flag(DynamicKind::LogicOpEnable).unwrap_or(pipeline.logic_op_enable);
    let logic_op = match dynamic(DynamicKind::LogicOp) {
        Some(DynamicState::LogicOp(value)) => *value,
        _ => pipeline.logic_op,
    };
    let recorded = pipeline.color_attachments.get(color);
    let slot = |first: u32, masks: &[u32]| -> Option<u32> {
        (color as u32)
            .checked_sub(first)
            .and_then(|offset| masks.get(offset as usize))
            .copied()
    };
    let color_write_mask = match dynamic(DynamicKind::ColorWriteMask) {
        Some(DynamicState::ColorWriteMask { first, masks }) => {
            slot(*first, masks).or_else(|| recorded.map(|attachment| attachment.write_mask))
        }
        _ => recorded.map(|attachment| attachment.write_mask),
    };
    let color_write_enable = match dynamic(DynamicKind::ColorWriteEnable) {
        Some(DynamicState::ColorWriteEnable { enables }) => {
            enables.get(color).map(|enable| *enable != 0)
        }
        _ => None,
    };
    let blend = match dynamic(DynamicKind::ColorBlendEnable) {
        Some(DynamicState::ColorBlendEnable { first, masks }) => slot(*first, masks)
            .map(|mask| mask != 0)
            .unwrap_or_else(|| recorded.is_some_and(|attachment| attachment.blend_enable)),
        _ => recorded.is_some_and(|attachment| attachment.blend_enable),
    };
    let equation = match dynamic(DynamicKind::ColorBlendEquation) {
        Some(DynamicState::ColorBlendEquation { first, equations }) => (color as u32)
            .checked_sub(*first)
            .and_then(|offset| equations.get(offset as usize))
            .map(|equation| {
                (
                    equation.source_color,
                    equation.destination_color,
                    equation.color_op,
                    equation.source_alpha,
                    equation.destination_alpha,
                    equation.alpha_op,
                )
            }),
        _ => recorded.map(|attachment| {
            (
                attachment.source_color,
                attachment.destination_color,
                attachment.color_op,
                attachment.source_alpha,
                attachment.destination_alpha,
                attachment.alpha_op,
            )
        }),
    };
    let write_mask = color_write_mask.unwrap_or(0xF);
    let channels = match logic_op_enable {
        true => match logic_op_identity(logic_op) {
            true => (write_mask & 0xF) as u8,
            false if logic_op == LOGIC_OP_NO_OP => 0,
            false => (write_mask & 0xF) as u8,
        },
        false if blend => match equation {
            Some((sc, dc, cop, sa, da, aop)) => blend_channel_writable(
                blend_effect(cop, sc, dc),
                blend_effect(aop, sa, da),
                write_mask,
            ),
            None => (write_mask & 0xF) as u8,
        },
        false => (write_mask & 0xF) as u8,
    };
    let face_mask = |front: bool| -> u32 {
        const FACE_FRONT: u32 = 1;
        const FACE_BACK: u32 = 2;
        let face = if front { FACE_FRONT } else { FACE_BACK };
        let declared = DynamicKind::StencilWriteMask
            .vulkan()
            .is_some_and(|vulkan| pipeline.dynamic_states.contains(&vulkan));
        let mut dynamic_mask = None;
        if declared {
            for candidate in state.dynamic.iter().rev() {
                if let DynamicState::StencilWriteMask { faces, mask } = candidate
                    && faces & face != 0
                {
                    dynamic_mask = Some(*mask);
                    break;
                }
            }
        }
        let fallback = if front {
            pipeline.stencil_front.write_mask
        } else {
            pipeline.stencil_back.write_mask
        };
        dynamic_mask.unwrap_or(fallback)
    };
    let sample_mask = match dynamic(DynamicKind::SampleMask) {
        Some(DynamicState::SampleMask { masks, .. }) => {
            let mut pair = pipeline.sample_mask;
            for (slot, value) in pair.iter_mut().zip(masks.iter()) {
                *slot = *value;
            }
            pair
        }
        _ => pipeline.sample_mask,
    };
    let discard_rectangles = match latest(state, |candidate| {
        matches!(candidate, DynamicState::DiscardRectangle { .. })
    }) {
        Some(DynamicState::DiscardRectangle { rectangles, .. }) => rectangles.clone(),
        _ => pipeline
            .discard_rectangles
            .as_ref()
            .map(|discard| discard.rectangles.clone())
            .unwrap_or_default(),
    };
    let discard_mode = match latest(state, |candidate| {
        matches!(candidate, DynamicState::DiscardRectangleMode(_))
    }) {
        Some(DynamicState::DiscardRectangleMode(mode)) => *mode,
        _ => pipeline
            .discard_rectangles
            .as_ref()
            .map(|discard| discard.mode)
            .unwrap_or(1),
    };
    let discard_enabled = match latest(state, |candidate| {
        matches!(candidate, DynamicState::DiscardRectangleEnable(_))
    }) {
        Some(DynamicState::DiscardRectangleEnable(enabled)) => *enabled,
        _ => pipeline.discard_rectangles.is_some(),
    };
    let discard_rectangles = match discard_enabled {
        true => Some(DiscardRectangles {
            mode: discard_mode,
            rectangles: discard_rectangles,
        }),
        false => None,
    };
    let mut exclusive_scissors = Vec::new();
    let enables = latest(state, |candidate| {
        matches!(candidate, DynamicState::ExclusiveScissorEnable { .. })
    });
    let rectangles = latest(state, |candidate| {
        matches!(candidate, DynamicState::ExclusiveScissor { .. })
    });
    if let (
        Some(DynamicState::ExclusiveScissorEnable {
            first: enable_first,
            enables,
        }),
        Some(DynamicState::ExclusiveScissor {
            first: rect_first,
            rectangles,
        }),
    ) = (enables, rectangles)
    {
        for (index, enable) in enables.iter().enumerate() {
            if *enable == 0 {
                continue;
            }
            let viewport = enable_first.saturating_add(index as u32);
            let Some(rect) = viewport
                .checked_sub(*rect_first)
                .and_then(|offset| rectangles.get(offset as usize))
            else {
                continue;
            };
            exclusive_scissors.push(*rect);
        }
    }
    Some(Tests {
        depth_test,
        depth_write,
        depth_compare,
        stencil_test,
        cull_mode,
        front_face: pipeline.front_face,
        topology,
        color_write_mask,
        color_write_enable,
        blend,
        logic_op_enable,
        logic_op,
        channels,
        stencil_front_write_mask: face_mask(true),
        stencil_back_write_mask: face_mask(false),
        depth_read_only: attachment
            .is_some_and(|attachment| depth_read_only_layout(attachment.layout)),
        stencil_read_only: attachment
            .is_some_and(|attachment| stencil_read_only_layout(attachment.layout)),
        rasterizer_discard,
        sample_mask,
        discard_rectangles,
        exclusive_scissors,
        viewport_known: state.viewport_source != StateSource::Absent,
        scissor_known: state.scissor_source != StateSource::Absent,
    })
}

const LAYOUT_DEPTH_STENCIL_READ_ONLY: u32 = 4;
const LAYOUT_DEPTH_READ_ONLY: u32 = 1_000_241_001;
const LAYOUT_STENCIL_READ_ONLY: u32 = 1_000_241_003;
const LAYOUT_READ_ONLY: u32 = 1_000_314_000;

fn depth_read_only_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_DEPTH_STENCIL_READ_ONLY | LAYOUT_DEPTH_READ_ONLY | LAYOUT_READ_ONLY
    )
}

fn stencil_read_only_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_DEPTH_STENCIL_READ_ONLY | LAYOUT_STENCIL_READ_ONLY | LAYOUT_READ_ONLY
    )
}

fn commands_at(
    capture: &Capture,
    frame: &Frame,
    wanted: &BTreeSet<u32>,
) -> Result<BTreeMap<u32, Command>, Error> {
    let mut commands = BTreeMap::new();
    if wanted.is_empty() {
        return Ok(commands);
    }
    let mut ordinal = 0u32;
    for operation in capture.frame_ops_for(frame.frame) {
        let FrameOp::Submit(submission) = operation else {
            continue;
        };
        for recording in &submission.command_buffers {
            let mut visited = BTreeSet::new();
            walk(
                capture,
                recording.recording,
                &mut visited,
                &mut ordinal,
                wanted,
                &mut commands,
            )?;
        }
    }
    Ok(commands)
}

fn walk(
    capture: &Capture,
    recording: u32,
    visited: &mut BTreeSet<u32>,
    ordinal: &mut u32,
    wanted: &BTreeSet<u32>,
    commands: &mut BTreeMap<u32, Command>,
) -> Result<(), Error> {
    if visited.contains(&recording) {
        return Ok(());
    }
    if !capture.recordings.contains_key(&recording) {
        return Err(crate::Error::MissingRecording { recording }.into());
    }
    if visited.len() >= MAX_EXECUTION_DEPTH {
        return Err(crate::Error::ExecutionDepth {
            depth: visited.len() as u32,
        }
        .into());
    }
    visited.insert(recording);
    let mut stream = capture.command_stream(recording)?;
    while let Some(command) = stream.next_command() {
        let command = command?;
        let current = *ordinal;
        *ordinal = ordinal.saturating_add(1);
        if wanted.contains(&current) {
            commands.insert(current, command.into_owned());
            continue;
        }
        if let Command::ExecuteCommands { command_buffers } = &*command {
            for child in command_buffers {
                walk(capture, child.recording, visited, ordinal, wanted, commands)?;
            }
        }
    }
    visited.remove(&recording);
    Ok(())
}

fn command_covers(
    command: &Command,
    event: &Event,
    request: Request,
    window: TexelWindow,
) -> Resolution {
    let point = window.request_point();
    let layers_match = |aspect: u32, mip: u32, base: u32, count: u32| {
        SubresourceRange {
            aspect,
            base_mip_level: mip,
            level_count: 1,
            base_array_layer: base,
            layer_count: count,
        }
        .covers(
            aspect_flag(request.aspect),
            request.mip_level,
            request.array_layer,
        )
    };
    let exact = match command {
        Command::CopyBufferImage {
            image,
            to_image,
            regions,
            ..
        } if *image == request.image && *to_image => regions.iter().any(|region| {
            layers_match(
                region.image_subresource.aspect,
                region.image_subresource.mip_level,
                region.image_subresource.base_array_layer,
                region.image_subresource.layer_count,
            ) && offset_extent_contains(point, region.image_offset, region.image_extent)
        }),
        Command::CopyMemoryImage {
            image,
            to_image,
            regions,
        } if *image == request.image && *to_image => regions.iter().any(|region| {
            layers_match(
                region.image_subresource.aspect,
                region.image_subresource.mip_level,
                region.image_subresource.base_array_layer,
                region.image_subresource.layer_count,
            ) && offset_extent_contains(point, region.image_offset, region.image_extent)
        }),
        Command::CopyImage {
            destination,
            regions,
            ..
        } if *destination == request.image => regions.iter().any(|region| {
            layers_match(
                region.destination_subresource.aspect,
                region.destination_subresource.mip_level,
                region.destination_subresource.base_array_layer,
                region.destination_subresource.layer_count,
            ) && offset_extent_contains(point, region.destination_offset, region.extent)
        }),
        Command::BlitImage {
            destination,
            regions,
            ..
        } if *destination == request.image => regions.iter().any(|region| {
            let [x0, y0, _] = region.destination_offsets[0];
            let [x1, y1, _] = region.destination_offsets[1];
            let offset = [x0.min(x1), y0.min(y1), 0];
            let extent = [x0.abs_diff(x1), y0.abs_diff(y1), 1];
            layers_match(
                region.destination_subresource.aspect,
                region.destination_subresource.mip_level,
                region.destination_subresource.base_array_layer,
                region.destination_subresource.layer_count,
            ) && offset_extent_contains(point, offset, extent)
        }),
        Command::ResolveImage {
            destination,
            regions,
            ..
        } if *destination == request.image => regions.iter().any(|region| {
            layers_match(
                region.destination_subresource.aspect,
                region.destination_subresource.mip_level,
                region.destination_subresource.base_array_layer,
                region.destination_subresource.layer_count,
            ) && offset_extent_contains(point, region.destination_offset, region.extent)
        }),
        Command::ClearColorImage { image, ranges, .. }
        | Command::ClearDepthStencilImage { image, ranges, .. }
            if *image == request.image =>
        {
            ranges.iter().any(|range| range_covers(range, request))
        }
        Command::ClearAttachments { attachments, rects } => {
            attachments
                .iter()
                .any(|attachment| clear_attachment_covers(attachment, event, request))
                && rects
                    .iter()
                    .any(|rect| clear_rect_covers(rect, event, request))
        }
        _ => return Resolution::Unknown,
    };
    if exact {
        Resolution::Exact
    } else {
        Resolution::Unknown
    }
}

fn range_covers(range: &SubresourceRange, request: Request) -> bool {
    range.covers(
        aspect_flag(request.aspect),
        request.mip_level,
        request.array_layer,
    )
}

fn offset_extent_contains(point: [u32; 2], offset: [i32; 3], extent: [u32; 3]) -> bool {
    if extent[0] == 0 || extent[1] == 0 {
        return false;
    }
    let x = i64::from(point[0]);
    let y = i64::from(point[1]);
    let left = i64::from(offset[0]);
    let top = i64::from(offset[1]);
    x >= left && x < left + i64::from(extent[0]) && y >= top && y < top + i64::from(extent[1])
}

fn clear_attachment_covers(attachment: &ClearAttachment, event: &Event, request: Request) -> bool {
    if attachment.aspect & aspect_flag(request.aspect) == 0 {
        return false;
    }
    let targets: Vec<&EventAttachment> = event
        .attachments
        .iter()
        .filter(|candidate| candidate.image == request.image)
        .filter(|candidate| attachment_covers(candidate, request))
        .collect();
    match request.aspect {
        ImageAspect::Color => targets
            .iter()
            .any(|candidate| candidate.color_index == Some(attachment.color_attachment)),
        _ => !targets.is_empty(),
    }
}

fn clear_rect_covers(
    rect: &lampas_model::vulkan::ClearRect,
    event: &Event,
    request: Request,
) -> bool {
    request.array_layer >= rect.base_array_layer
        && request.array_layer
            < rect
                .base_array_layer
                .saturating_add(rect.layer_count.max(1))
        && rect_contains(request.x, request.y, rect.rect.offset, rect.rect.extent)
        && inside_render_area(request, event)
}
