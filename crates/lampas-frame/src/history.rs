use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_image::ClearValue;
use lampas_image::{ImageAspect, PixelFormat, mip_extent};
use lampas_model::vulkan::layout::aspect_flag;
use lampas_model::vulkan::{
    ClearAttachment, Command, ContentStage, DynamicState, Object, SubresourceRange,
};
use thiserror::Error;

use crate::capture::{Capture, FrameOp};
use crate::frame::{
    AttachmentUsage, DrawState, Event, EventAttachment, EventKind, Frame, StateSource,
};

#[derive(Debug, Error)]
pub enum Error {
    #[error("the frame carries no resource {0}")]
    MissingImage(ObjectId),
    #[error("resource {0} is not an image")]
    NotImage(ObjectId),
    #[error("image {image} uses format {format}, which pixel history cannot read")]
    UnreadableFormat { image: ObjectId, format: u32 },
    #[error(
        "image {image} is multisampled with {samples} samples, so Vulkan cannot copy one texel out of it"
    )]
    Multisampled { image: ObjectId, samples: u32 },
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
    StoreDiscard,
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
            Self::StoreDiscard => "discard",
        }
    }

    pub const fn carries_value(self) -> bool {
        !matches!(self, Self::StoreDiscard | Self::Acquire)
    }
}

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
    pub blend: bool,
    pub rasterizer_discard: bool,
    pub discard_rectangle: bool,
    pub sample_mask_zero: bool,
    pub viewport_known: bool,
    pub scissor_known: bool,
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
    pub resolution: Resolution,
    pub tests: Option<Tests>,
    pub clear: Option<ClearValue>,
}

#[derive(Clone, Copy, Debug)]
pub struct Reading {
    bytes: [u8; 16],
    len: usize,
    value: [f64; 4],
}

impl Reading {
    pub fn of(bytes: &[u8], format: PixelFormat, aspect: ImageAspect) -> Option<Self> {
        let mut storage = [0u8; 16];
        if bytes.is_empty() || bytes.len() > storage.len() {
            return None;
        }
        storage[..bytes.len()].copy_from_slice(bytes);
        let view =
            lampas_image::ImageView::new(format, aspect, [1, 1, 1], bytes.len() as u32, bytes)
                .ok()?;
        let image = view.to_rgba32f().ok()?;
        let mut value = [0.0f64; 4];
        for (slot, source) in value.iter_mut().zip(image.pixels.iter()) {
            *slot = f64::from(*source);
        }
        Some(Self {
            bytes: storage,
            len: bytes.len(),
            value,
        })
    }

    pub fn bytes(&self) -> &[u8] {
        &self.bytes[..self.len]
    }

    pub fn value(&self) -> [f64; 4] {
        self.value
    }
}

#[derive(Clone, Debug, Default)]
pub struct Snapshot {
    pub value: Option<Reading>,
}

impl Snapshot {
    pub fn differs(&self, other: &Self) -> bool {
        match (&self.value, &other.value) {
            (Some(left), Some(right)) => left.bytes() != right.bytes(),
            _ => false,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Entry {
    pub writer: Writer,
    pub before: Snapshot,
    pub after: Snapshot,
    pub changed: bool,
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
    pub aspect: ImageAspect,
    pub x: u32,
    pub y: u32,
    pub mip_level: u32,
    pub array_layer: u32,
    pub writers: Vec<Writer>,
    pub truncated: bool,
    pub notes: Vec<String>,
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
    if image.samples > 1 {
        return Err(Error::Multisampled {
            image: request.image,
            samples: image.samples,
        });
    }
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
    let extent = mip_extent(image.extent, request.mip_level);
    if request.x >= extent[0] || request.y >= extent[1] {
        return Err(Error::PixelOutside {
            image: request.image,
            extent,
            mip_level: request.mip_level,
            x: request.x,
            y: request.y,
        });
    }
    if format.aspect_bytes(request.aspect).is_none() {
        return Err(Error::MissingAspect {
            image: request.image,
            format: format.name(),
            aspect: request.aspect.name(),
        });
    }
    let ordinals: BTreeSet<u32> = frame
        .events
        .iter()
        .filter(|event| matches!(event.kind, EventKind::Copy | EventKind::Clear))
        .filter(|event| writes_image(event, request.image))
        .map(|event| event.command_end.saturating_sub(1))
        .collect();
    let commands = commands_at(capture, frame, &ordinals)?;
    let mut writers = Vec::new();
    let mut notes = Vec::new();
    let mut discards: Vec<(usize, Writer)> = Vec::new();
    let mut resolve_target = false;
    for (index, event) in frame.events.iter().enumerate() {
        match event.kind {
            EventKind::Pass | EventKind::Subpass => {
                let mut loaded = false;
                for (attachment_index, attachment) in event.attachments.iter().enumerate() {
                    if attachment.image != request.image {
                        if attachment.resolve == Some(request.image) {
                            resolve_target = true;
                        }
                        continue;
                    }
                    if !inside_render_area(request, event) {
                        continue;
                    }
                    if attachment.load_op == ATTACHMENT_LOAD_CLEAR
                        && writes_aspect(attachment, request.aspect)
                        && !loaded
                    {
                        loaded = true;
                        writers.push(Writer {
                            event: event.id.raw(),
                            index,
                            depth: event.depth,
                            kind: WriterKind::Load,
                            label: event.label.clone(),
                            pipeline: None,
                            attachment: Some(attachment_index),
                            resolution: Resolution::Exact,
                            tests: None,
                            clear: Some(attachment.clear),
                        });
                    }
                    if attachment.store_op == ATTACHMENT_STORE_DONT_CARE
                        && writes_aspect(attachment, request.aspect)
                    {
                        discards.push((
                            index,
                            Writer {
                                event: event.id.raw(),
                                index,
                                depth: event.depth,
                                kind: WriterKind::StoreDiscard,
                                label: event.label.clone(),
                                pipeline: None,
                                attachment: Some(attachment_index),
                                resolution: Resolution::Exact,
                                tests: None,
                                clear: None,
                            },
                        ));
                    }
                }
            }
            EventKind::Draw => {
                if !draw_writes(event, capture, request.image)
                    || !inside_render_area(request, event)
                {
                    continue;
                }
                if let Some(state) = event.state.as_ref()
                    && !covered_by_raster(state, request)
                {
                    continue;
                }
                writers.push(Writer {
                    event: event.id.raw(),
                    index,
                    depth: event.depth,
                    kind: WriterKind::Draw,
                    label: event.label.clone(),
                    pipeline: event.pipeline,
                    attachment: attachment_of(event, request.image),
                    resolution: Resolution::Unknown,
                    tests: event
                        .state
                        .as_ref()
                        .and_then(|state| tests(capture, event.pipeline, state)),
                    clear: None,
                });
            }
            EventKind::Dispatch => {
                if !descriptor_writes(event, capture, request.image) {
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
                    resolution: Resolution::Unknown,
                    tests: None,
                    clear: None,
                });
            }
            EventKind::Copy | EventKind::Clear => {
                if !writes_image(event, request.image) {
                    continue;
                }
                let ordinal = event.command_end.saturating_sub(1);
                let covered = commands
                    .get(&ordinal)
                    .map(|command| command_covers(command, event, request))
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
                            attachment_covers(attachment, event, request)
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
                    attachment: attachment_of(event, request.image),
                    resolution: covered,
                    tests: None,
                    clear,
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
                    resolution: Resolution::Exact,
                    tests: None,
                    clear: None,
                });
            }
            _ => {}
        }
    }
    for (index, writer) in discards {
        let position = frame.events[index..]
            .iter()
            .position(|event| event.depth <= writer.depth)
            .map(|offset| {
                writers
                    .iter()
                    .position(|candidate| candidate.index >= index + offset)
                    .unwrap_or(writers.len())
            })
            .unwrap_or(writers.len());
        writers.insert(position, writer);
    }
    if resolve_target {
        notes.push(format!(
            "image #{} is the resolve target of a render pass instance, whose write happens when the pass ends; query the multisampled source instead",
            request.image.raw()
        ));
    }
    let truncated = writers.len() > limit;
    writers.truncate(limit);
    let mut unique = BTreeSet::new();
    writers.retain(|writer| unique.insert((writer.event, writer.kind)));
    Ok(Plan {
        image: request.image,
        format,
        extent: image.extent,
        mip_levels: image.mip_levels,
        array_layers: image.array_layers,
        aspect: request.aspect,
        x: request.x,
        y: request.y,
        mip_level: request.mip_level,
        array_layer: request.array_layer,
        writers,
        truncated,
        notes,
    })
}

pub fn content_reading(
    capture: &Capture,
    frame: u32,
    image: ObjectId,
    aspect: ImageAspect,
    mip_level: u32,
    array_layer: u32,
    x: u32,
    y: u32,
) -> Option<Reading> {
    let snapshot = capture.content_at(frame, image, ContentStage::Start)?;
    let lampas_model::vulkan::Content::Image { format, layers, .. } = &snapshot.content else {
        return None;
    };
    let layer = layers.iter().find(|layer| {
        layer.aspect == aspect
            && layer.mip_level == mip_level
            && layer.array_layer == array_layer
            && layer.sample == 0
    })?;
    let texel = format.aspect_bytes(aspect)? as usize;
    let offset = (y as usize)
        .checked_mul(layer.row_pitch as usize)?
        .checked_add(x as usize * texel)?;
    let bytes = layer.data.get(offset..offset.checked_add(texel)?)?;
    Reading::of(bytes, *format, aspect)
}

impl Plan {
    pub fn initial(&self, capture: &Capture, frame: u32) -> Snapshot {
        Snapshot {
            value: content_reading(
                capture,
                frame,
                self.image,
                self.aspect,
                self.mip_level,
                self.array_layer,
                self.x,
                self.y,
            ),
        }
    }
}

impl History {
    pub fn build(plan: Plan, initial: Snapshot, observations: Vec<(Writer, Snapshot)>) -> Self {
        let mut entries = Vec::with_capacity(observations.len());
        let mut before = initial.clone();
        let mut first_change = None;
        for (writer, after) in observations {
            if !writer.kind.carries_value() {
                entries.push(Entry {
                    writer,
                    before: before.clone(),
                    after: before.clone(),
                    changed: false,
                });
                continue;
            }
            let changed = before.differs(&after);
            if changed && first_change.is_none() {
                first_change = Some(entries.len());
            }
            entries.push(Entry {
                writer,
                before: before.clone(),
                after: after.clone(),
                changed,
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

fn writes_aspect(attachment: &EventAttachment, aspect: ImageAspect) -> bool {
    match aspect {
        ImageAspect::Color => attachment.usage.contains(AttachmentUsage::COLOR),
        ImageAspect::Depth | ImageAspect::Stencil => {
            attachment.usage.contains(AttachmentUsage::DEPTH_STENCIL)
        }
        ImageAspect::Plane0 | ImageAspect::Plane1 | ImageAspect::Plane2 => false,
    }
}

fn writes_image(event: &Event, image: ObjectId) -> bool {
    event
        .edges
        .iter()
        .any(|edge| edge.resource == image && edge.access.writes())
}

fn attachment_of(event: &Event, image: ObjectId) -> Option<usize> {
    event
        .attachments
        .iter()
        .position(|attachment| attachment.image == image)
}

fn inside_render_area(request: Request, event: &Event) -> bool {
    let [x, y, width, height] = event.render_area;
    if width == 0 || height == 0 {
        return true;
    }
    let inside_x = request.x >= x && u64::from(request.x) < u64::from(x) + u64::from(width);
    let inside_y = request.y >= y && u64::from(request.y) < u64::from(y) + u64::from(height);
    inside_x && inside_y
}

fn draw_writes(event: &Event, capture: &Capture, image: ObjectId) -> bool {
    if event.depth_target == Some(image) {
        return true;
    }
    if event.attachments.iter().any(|attachment| {
        attachment.image == image
            && (attachment.usage.contains(AttachmentUsage::COLOR)
                || attachment.usage.contains(AttachmentUsage::DEPTH_STENCIL))
    }) {
        return true;
    }
    descriptor_writes(event, capture, image)
}

fn descriptor_writes(event: &Event, capture: &Capture, image: ObjectId) -> bool {
    let Some(state) = event.state.as_ref() else {
        return false;
    };
    let slots = match event.kind {
        EventKind::Dispatch => &state.compute_descriptor_sets,
        _ => &state.descriptor_sets,
    };
    event.descriptors(capture).iter().any(|binding| {
        if binding.resource != Some(image) {
            return false;
        }
        let Some(slot) = slots.iter().find(|slot| slot.slot == binding.slot) else {
            return false;
        };
        let Some(layout) = descriptor_layout(capture, slot) else {
            return false;
        };
        layout.bindings.iter().any(|declared| {
            declared.binding == binding.binding && declared.descriptor_type == STORAGE_IMAGE
        })
    })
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
    if !state.scissors.is_empty()
        && !state
            .scissors
            .iter()
            .any(|scissor| rect_contains(request.x, request.y, scissor.offset, scissor.extent))
    {
        return false;
    }
    if !state.viewports.is_empty()
        && !state.viewports.iter().any(|viewport| {
            viewport_contains(
                request.x,
                request.y,
                viewport.x,
                viewport.y,
                viewport.width,
                viewport.height,
            )
        })
    {
        return false;
    }
    true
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

fn viewport_contains(x: u32, y: u32, vx: f32, vy: f32, width: f32, height: f32) -> bool {
    if width == 0.0 || height == 0.0 {
        return false;
    }
    let left = vx.min(vx + width);
    let right = vx.max(vx + width);
    let top = vy.min(vy + height);
    let bottom = vy.max(vy + height);
    let x = x as f32 + 0.5;
    let y = y as f32 + 0.5;
    x >= left && x < right && y >= top && y < bottom
}

fn latest(state: &DrawState, wants: fn(&DynamicState) -> bool) -> Option<&DynamicState> {
    state
        .dynamic
        .iter()
        .rev()
        .find(|candidate| wants(candidate))
}

fn tests(capture: &Capture, id: Option<ObjectId>, state: &DrawState) -> Option<Tests> {
    let id = id?;
    let Some(Object::GraphicsPipeline(pipeline)) =
        capture.objects.get(id).map(|entry| &entry.object)
    else {
        return None;
    };
    let depth_test = match latest(state, |candidate| {
        matches!(candidate, DynamicState::DepthTestEnable(_))
    }) {
        Some(DynamicState::DepthTestEnable(value)) => *value,
        _ => pipeline.depth_test,
    };
    let depth_write = match latest(state, |candidate| {
        matches!(candidate, DynamicState::DepthWriteEnable(_))
    }) {
        Some(DynamicState::DepthWriteEnable(value)) => *value,
        _ => pipeline.depth_write,
    };
    let depth_compare = match latest(state, |candidate| {
        matches!(candidate, DynamicState::DepthCompareOp(_))
    }) {
        Some(DynamicState::DepthCompareOp(value)) => *value,
        _ => pipeline.depth_compare,
    };
    let stencil_test = match latest(state, |candidate| {
        matches!(candidate, DynamicState::StencilTestEnable(_))
    }) {
        Some(DynamicState::StencilTestEnable(value)) => *value,
        _ => pipeline.stencil_test,
    };
    let cull_mode = match latest(state, |candidate| {
        matches!(candidate, DynamicState::CullMode(_))
    }) {
        Some(DynamicState::CullMode(value)) => *value,
        _ => pipeline.cull_mode,
    };
    let topology = match latest(state, |candidate| {
        matches!(candidate, DynamicState::PrimitiveTopology(_))
    }) {
        Some(DynamicState::PrimitiveTopology(value)) => *value,
        _ => pipeline.topology,
    };
    let rasterizer_discard = match latest(state, |candidate| {
        matches!(candidate, DynamicState::RasterizerDiscardEnable(_))
    }) {
        Some(DynamicState::RasterizerDiscardEnable(value)) => *value,
        _ => pipeline.rasterizer_discard,
    };
    let color_write_mask = match latest(state, |candidate| {
        matches!(candidate, DynamicState::ColorWriteMask { .. })
    }) {
        Some(DynamicState::ColorWriteMask { masks, .. }) => masks.first().copied(),
        _ => pipeline
            .color_attachments
            .first()
            .map(|attachment| attachment.write_mask),
    };
    let blend = match latest(state, |candidate| {
        matches!(candidate, DynamicState::ColorBlendEnable { .. })
    }) {
        Some(DynamicState::ColorBlendEnable { masks, .. }) => {
            masks.first().is_some_and(|mask| *mask != 0)
        }
        _ => pipeline
            .color_attachments
            .first()
            .is_some_and(|attachment| attachment.blend_enable),
    };
    let discard_rectangle = matches!(
        latest(state, |candidate| matches!(candidate, DynamicState::DiscardRectangle { .. })),
        Some(DynamicState::DiscardRectangle { rectangles, .. }) if !rectangles.is_empty()
    ) || pipeline.discard_rectangles.is_some();
    Some(Tests {
        depth_test,
        depth_write,
        depth_compare,
        stencil_test,
        cull_mode,
        front_face: pipeline.front_face,
        topology,
        color_write_mask,
        blend,
        rasterizer_discard,
        discard_rectangle,
        sample_mask_zero: pipeline.sample_mask == [0, 0],
        viewport_known: state.viewport_source != StateSource::Absent,
        scissor_known: state.scissor_source != StateSource::Absent,
    })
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
    if !visited.insert(recording) || !capture.recordings.contains_key(&recording) {
        return Ok(());
    }
    let mut stream = capture.command_stream(recording)?;
    for command in &mut stream {
        let command = command?;
        let current = *ordinal;
        *ordinal = ordinal.saturating_add(1);
        if wanted.contains(&current) {
            commands.insert(current, command);
            continue;
        }
        if let Command::ExecuteCommands { command_buffers } = &command {
            for child in command_buffers {
                walk(capture, child.recording, visited, ordinal, wanted, commands)?;
            }
        }
    }
    visited.remove(&recording);
    Ok(())
}

fn command_covers(command: &Command, event: &Event, request: Request) -> Resolution {
    let layers_match = |aspect: u32, mip: u32, base: u32, count: u32| {
        aspect & aspect_flag(request.aspect) != 0
            && mip == request.mip_level
            && request.array_layer >= base
            && request.array_layer < base.saturating_add(count.max(1))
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
            ) && offset_extent_contains(
                request.x,
                request.y,
                region.image_offset,
                region.image_extent,
            )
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
            ) && offset_extent_contains(
                request.x,
                request.y,
                region.destination_offset,
                region.extent,
            )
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
            ) && offset_extent_contains(request.x, request.y, offset, extent)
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
            ) && offset_extent_contains(
                request.x,
                request.y,
                region.destination_offset,
                region.extent,
            )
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
                .any(|attachment| attachment_covers(attachment, event, request))
                && rects.iter().any(|rect| {
                    rect_contains(request.x, request.y, rect.rect.offset, rect.rect.extent)
                })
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
    range.aspect & aspect_flag(request.aspect) != 0
        && range.base_mip_level <= request.mip_level
        && request.mip_level
            < range
                .base_mip_level
                .saturating_add(range.level_count.max(1))
        && range.base_array_layer <= request.array_layer
        && request.array_layer
            < range
                .base_array_layer
                .saturating_add(range.layer_count.max(1))
}

fn offset_extent_contains(x: u32, y: u32, offset: [i32; 3], extent: [u32; 3]) -> bool {
    if extent[0] == 0 || extent[1] == 0 {
        return false;
    }
    let x = i64::from(x);
    let y = i64::from(y);
    let left = i64::from(offset[0]);
    let top = i64::from(offset[1]);
    x >= left && x < left + i64::from(extent[0]) && y >= top && y < top + i64::from(extent[1])
}

fn attachment_covers(attachment: &ClearAttachment, event: &Event, request: Request) -> bool {
    if attachment.aspect & aspect_flag(request.aspect) == 0 {
        return false;
    }
    if request.aspect == ImageAspect::Color {
        event
            .attachments
            .iter()
            .find(|candidate| candidate.image == request.image)
            .is_some_and(|candidate| candidate.color_index == Some(attachment.color_attachment))
    } else {
        event
            .attachments
            .iter()
            .any(|candidate| candidate.image == request.image)
    }
}
