use lampas_core::{EventId, ObjectId};
use lampas_model::vulkan::{
    Attachment, AttachmentReference, Command, DescriptorBindingContent, DynamicKind, DynamicState,
    Object, Rect, RenderPassSubpass, Viewport,
};

use crate::capture::{Capture, FrameOp};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EventKind {
    Marker,
    Pass,
    Draw,
    Dispatch,
    Copy,
    Clear,
    Barrier,
    Execute,
    Label,
    Present,
}

impl EventKind {
    pub fn name(self) -> &'static str {
        match self {
            Self::Marker => "marker",
            Self::Pass => "pass",
            Self::Draw => "draw",
            Self::Dispatch => "dispatch",
            Self::Copy => "copy",
            Self::Clear => "clear",
            Self::Barrier => "barrier",
            Self::Execute => "execute",
            Self::Label => "label",
            Self::Present => "present",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EventAttachment {
    pub index: u32,
    pub view: ObjectId,
    pub image: ObjectId,
    pub resolve: Option<ObjectId>,
    pub layout: u32,
    pub load_op: u32,
    pub store_op: u32,
    pub clear: [u8; 16],
}

#[derive(Clone, Debug)]
pub struct VertexBindingState {
    pub binding: u32,
    pub buffer: ObjectId,
    pub offset: u64,
    pub size: Option<u64>,
    pub stride: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct IndexBindingState {
    pub buffer: ObjectId,
    pub offset: u64,
    pub index_type: u32,
    pub size: Option<u64>,
}

#[derive(Clone, Debug)]
pub struct DescriptorSlotState {
    pub slot: u32,
    pub set: ObjectId,
    pub inline: Option<Vec<DescriptorBindingContent>>,
    pub dynamic_offsets: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct DrawState {
    pub pipeline: Option<ObjectId>,
    pub descriptor_sets: Vec<DescriptorSlotState>,
    pub vertex_buffers: Vec<VertexBindingState>,
    pub index_buffer: Option<IndexBindingState>,
    pub viewports: Vec<Viewport>,
    pub scissors: Vec<Rect>,
    pub push_constants: Vec<u8>,
    pub dynamic: Vec<DynamicState>,
}

#[derive(Clone, Debug)]
pub struct ResolvedBinding {
    pub slot: u32,
    pub binding: u32,
    pub array_index: u32,
    pub label: String,
}

impl DrawState {
    pub fn descriptors(&self, capture: &Capture, sequence: u64) -> Vec<ResolvedBinding> {
        let mut resolved = Vec::new();
        for slot in &self.descriptor_sets {
            if let Some(inline) = &slot.inline {
                for entry in inline {
                    let index = capture
                        .dynamic_index(slot.set, entry.binding, entry.array_index)
                        .unwrap_or(0);
                    let dynamic = slot
                        .dynamic_offsets
                        .get(index as usize)
                        .copied()
                        .unwrap_or(0);
                    resolved.push(ResolvedBinding {
                        slot: slot.slot,
                        binding: entry.binding,
                        array_index: entry.array_index,
                        label: capture.descriptor_content_label(&entry.content, dynamic),
                    });
                }
                continue;
            }
            let Some(entries) = capture.descriptor_bindings(slot.set, sequence) else {
                continue;
            };
            for entry in entries {
                let index = capture
                    .dynamic_index(slot.set, entry.binding, entry.array_index)
                    .unwrap_or(0);
                let dynamic = slot
                    .dynamic_offsets
                    .get(index as usize)
                    .copied()
                    .unwrap_or(0);
                resolved.push(ResolvedBinding {
                    slot: slot.slot,
                    binding: entry.binding,
                    array_index: entry.array_index,
                    label: capture.descriptor_label(
                        slot.set,
                        sequence,
                        entry.binding,
                        entry.array_index,
                        dynamic,
                    ),
                });
            }
        }
        resolved.sort_by_key(|binding| (binding.slot, binding.binding, binding.array_index));
        resolved
    }

    pub fn vertex_binding(&self, binding: u32) -> Option<&VertexBindingState> {
        self.vertex_buffers
            .iter()
            .find(|candidate| candidate.binding == binding)
    }

    pub fn apply_dynamic(&mut self, state: DynamicState) {
        let kind = state.kind();
        match self
            .dynamic
            .iter_mut()
            .find(|existing| existing.kind() == kind)
        {
            Some(existing) => *existing = state,
            None => self.dynamic.push(state),
        }
    }

    pub fn dynamic(&self, kind: DynamicKind) -> Option<DynamicState> {
        self.dynamic
            .iter()
            .find(|existing| existing.kind() == kind)
            .copied()
    }

    pub fn sorted_dynamic(&self) -> Vec<DynamicState> {
        let mut states = self.dynamic.clone();
        states.sort_by_key(|state| state.kind().tag());
        states
    }
}

#[derive(Clone, Debug)]
pub struct Event {
    pub id: EventId,
    pub parent: Option<usize>,
    pub depth: u32,
    pub kind: EventKind,
    pub label: String,
    pub queue: u32,
    pub submission: u64,
    pub pipeline: Option<ObjectId>,
    pub targets: Vec<ObjectId>,
    pub depth_target: Option<ObjectId>,
    pub attachments: Vec<EventAttachment>,
    pub render_area: [u32; 4],
    pub state: Option<DrawState>,
}

impl Event {
    pub fn descriptors(&self, capture: &Capture) -> Vec<ResolvedBinding> {
        let Some(state) = self.state.as_ref() else {
            return Vec::new();
        };
        state.descriptors(capture, capture.descriptor_sequence(self.submission))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FrameStats {
    pub events: usize,
    pub markers: usize,
    pub passes: usize,
    pub draws: usize,
    pub dispatches: usize,
    pub copies: usize,
    pub clears: usize,
    pub barriers: usize,
}

pub struct Frame {
    pub events: Vec<Event>,
    pub roots: Vec<usize>,
    pub draws: Vec<usize>,
}

impl Frame {
    pub fn build(capture: &Capture) -> Self {
        let mut walker = Walker::new(capture);
        for operation in &capture.frame_ops {
            match operation {
                FrameOp::Submit(submission) => {
                    walker.queue = submission.queue;
                    walker.submission = submission.sequence;
                    for recording in &submission.command_buffers {
                        walker.begin_command_buffer();
                        walker.walk_recording(recording.recording);
                    }
                }
                FrameOp::Present(present) => {
                    walker.queue = present.queue;
                    walker.submission = present.sequence;
                    let label = if present.swapchains.len() == 1 {
                        let entry = present.swapchains[0];
                        format!(
                            "Present {} image {}",
                            capture.object_label(entry.swapchain),
                            entry.image_index
                        )
                    } else {
                        format!("Present {} swapchains", present.swapchains.len())
                    };
                    walker.push_leaf(EventKind::Present, label);
                }
            }
        }
        Self {
            events: walker.events,
            roots: walker.roots,
            draws: walker.draws,
        }
    }

    pub fn stats(&self) -> FrameStats {
        let mut stats = FrameStats::default();
        for event in &self.events {
            stats.events += 1;
            match event.kind {
                EventKind::Marker => stats.markers += 1,
                EventKind::Pass => stats.passes += 1,
                EventKind::Draw => stats.draws += 1,
                EventKind::Dispatch => stats.dispatches += 1,
                EventKind::Copy => stats.copies += 1,
                EventKind::Clear => stats.clears += 1,
                EventKind::Barrier => stats.barriers += 1,
                EventKind::Execute | EventKind::Label | EventKind::Present => {}
            }
        }
        stats
    }

    pub fn draws(&self) -> impl Iterator<Item = &Event> {
        self.draws.iter().map(|index| &self.events[*index])
    }
}

struct Walker<'a> {
    capture: &'a Capture,
    events: Vec<Event>,
    roots: Vec<usize>,
    draws: Vec<usize>,
    stack: Vec<usize>,
    state: DrawState,
    saved: Vec<DrawState>,
    targets: Vec<ObjectId>,
    depth_target: Option<ObjectId>,
    attachments: Vec<EventAttachment>,
    current_render_pass: Option<ObjectId>,
    current_framebuffer: Option<ObjectId>,
    current_attachments: Vec<ObjectId>,
    current_subpass: u32,
    pass_clear_values: Vec<[u8; 16]>,
    render_area: [u32; 4],
    next_event: u32,
    visiting: Vec<u32>,
    queue: u32,
    submission: u64,
}

impl<'a> Walker<'a> {
    fn new(capture: &'a Capture) -> Self {
        Self {
            capture,
            events: Vec::new(),
            roots: Vec::new(),
            draws: Vec::new(),
            stack: Vec::new(),
            state: DrawState::default(),
            saved: Vec::new(),
            targets: Vec::new(),
            depth_target: None,
            attachments: Vec::new(),
            current_render_pass: None,
            current_framebuffer: None,
            current_attachments: Vec::new(),
            current_subpass: 0,
            pass_clear_values: Vec::new(),
            render_area: [0, 0, 0, 0],
            next_event: 0,
            visiting: Vec::new(),
            queue: 0,
            submission: 0,
        }
    }

    fn begin_command_buffer(&mut self) {
        self.state = DrawState::default();
        self.saved.clear();
        self.clear_pass();
        self.stack.clear();
    }

    fn push_event(&mut self, kind: EventKind, label: String) -> usize {
        let parent = self.stack.last().copied();
        let depth = self.stack.len() as u32;
        let index = self.events.len();
        self.events.push(Event {
            id: EventId::from_raw(self.next_event),
            parent,
            depth,
            kind,
            label,
            queue: self.queue,
            submission: self.submission,
            pipeline: self.state.pipeline,
            targets: self.targets.clone(),
            depth_target: self.depth_target,
            attachments: self.attachments.clone(),
            render_area: self.render_area,
            state: None,
        });
        self.next_event += 1;
        if parent.is_none() {
            self.roots.push(index);
        }
        index
    }

    fn push_leaf(&mut self, kind: EventKind, label: String) -> usize {
        let index = self.push_event(kind, label);
        if kind == EventKind::Draw || kind == EventKind::Dispatch {
            self.draws.push(index);
            self.events[index].state = Some(self.state.clone());
        }
        index
    }

    fn open(&mut self, kind: EventKind, label: String) {
        let index = self.push_event(kind, label);
        self.stack.push(index);
    }

    fn close(&mut self) {
        self.stack.pop();
    }

    fn walk_recording(&mut self, recording: u32) {
        if self.visiting.contains(&recording) {
            return;
        }
        let Some(commands) = self.capture.commands(recording) else {
            self.push_leaf(
                EventKind::Label,
                format!("missing command stream for recording {recording}"),
            );
            return;
        };
        self.visiting.push(recording);
        for command in commands {
            self.walk_command(command);
        }
        self.visiting.pop();
    }

    fn walk_command(&mut self, command: &Command) {
        match command {
            Command::MarkerBegin { name, .. } => {
                let name = name.clone();
                self.open(EventKind::Marker, name);
            }
            Command::MarkerEnd => self.close(),
            Command::InsertLabel { name } => {
                let name = name.clone();
                self.push_leaf(EventKind::Label, name);
            }
            Command::BeginRenderPass {
                framebuffer,
                render_pass,
                render_area,
                clear_values,
                attachments,
                ..
            } => {
                self.render_area = [
                    render_area.offset[0].max(0) as u32,
                    render_area.offset[1].max(0) as u32,
                    render_area.extent[0],
                    render_area.extent[1],
                ];
                self.current_framebuffer = Some(*framebuffer);
                self.current_subpass = 0;
                self.pass_clear_values = clear_values.clone();
                self.current_render_pass = Some(*render_pass);
                self.current_attachments = attachments.clone();
                self.attachments = self.render_pass_attachments(
                    *framebuffer,
                    *render_pass,
                    clear_values,
                    0,
                    attachments,
                );
                self.collect_pass_targets();
                let label = format!("RenderPass ({})", self.target_labels());
                self.open(EventKind::Pass, label);
            }
            Command::NextSubpass { .. } => {
                self.current_subpass += 1;
                if let (Some(framebuffer), Some(render_pass)) =
                    (self.current_framebuffer, self.current_render_pass)
                {
                    let clear_values = self.pass_clear_values.clone();
                    let attachments = self.current_attachments.clone();
                    self.attachments = self.render_pass_attachments(
                        framebuffer,
                        render_pass,
                        &clear_values,
                        self.current_subpass as usize,
                        &attachments,
                    );
                    self.collect_pass_targets();
                }
            }
            Command::EndRenderPass => {
                self.close();
                self.clear_pass();
            }
            Command::BeginRendering {
                flags: _,
                layer_count: _,
                area,
                view_mask: _,
                colors,
                depth,
                stencil,
            } => {
                self.current_render_pass = None;
                self.current_framebuffer = None;
                self.current_subpass = 0;
                self.pass_clear_values.clear();
                self.attachments = Vec::new();
                for (index, color) in colors.iter().enumerate() {
                    self.attachments.push(rendering_attachment(
                        self.capture,
                        color,
                        color.resolve_view,
                        index as u32,
                    ));
                }
                let depth_index = colors.len() as u32;
                self.depth_target = depth
                    .as_ref()
                    .and_then(|depth| self.capture.image_of_view(depth.view));
                if let Some(depth) = depth {
                    self.attachments.push(rendering_attachment(
                        self.capture,
                        depth,
                        depth.resolve_view,
                        depth_index,
                    ));
                }
                if let Some(stencil) = stencil {
                    self.attachments.push(rendering_attachment(
                        self.capture,
                        stencil,
                        stencil.resolve_view,
                        depth_index + 1,
                    ));
                }
                self.render_area = [
                    area.offset[0].max(0) as u32,
                    area.offset[1].max(0) as u32,
                    area.extent[0],
                    area.extent[1],
                ];
                self.collect_targets();
                let label = format!("RenderPass ({})", self.target_labels());
                self.open(EventKind::Pass, label);
            }
            Command::EndRendering => {
                self.close();
                self.clear_pass();
            }
            Command::BindPipeline { pipeline, .. } => self.state.pipeline = Some(*pipeline),
            Command::BindDescriptorSets {
                first_set,
                sets,
                dynamic_offsets,
                ..
            } => {
                let mut consumed = 0usize;
                for (index, set) in sets.iter().enumerate() {
                    let Some(slot) = first_set.checked_add(index as u32) else {
                        continue;
                    };
                    let count = self.dynamic_count(*set);
                    let end = (consumed + count as usize).min(dynamic_offsets.len());
                    let offsets = dynamic_offsets[consumed..end].to_vec();
                    consumed = end;
                    self.state
                        .descriptor_sets
                        .retain(|existing| existing.slot != slot);
                    let position = self
                        .state
                        .descriptor_sets
                        .partition_point(|existing| existing.slot < slot);
                    self.state.descriptor_sets.insert(
                        position,
                        DescriptorSlotState {
                            slot,
                            set: *set,
                            inline: None,
                            dynamic_offsets: offsets,
                        },
                    );
                }
            }
            Command::PushDescriptorSet { set, bindings, .. } => {
                let slot = *set;
                self.state
                    .descriptor_sets
                    .retain(|existing| existing.slot != slot);
                let position = self
                    .state
                    .descriptor_sets
                    .partition_point(|existing| existing.slot < slot);
                self.state.descriptor_sets.insert(
                    position,
                    DescriptorSlotState {
                        slot,
                        set: ObjectId::NONE,
                        inline: Some(bindings.clone()),
                        dynamic_offsets: Vec::new(),
                    },
                );
            }
            Command::BindVertexBuffer {
                binding,
                buffer,
                offset,
                size,
                stride,
            } => {
                self.state
                    .vertex_buffers
                    .retain(|existing| existing.binding != *binding);
                let position = self
                    .state
                    .vertex_buffers
                    .partition_point(|existing| existing.binding < *binding);
                self.state.vertex_buffers.insert(
                    position,
                    VertexBindingState {
                        binding: *binding,
                        buffer: *buffer,
                        offset: *offset,
                        size: *size,
                        stride: *stride,
                    },
                );
            }
            Command::BindIndexBuffer {
                buffer,
                offset,
                index_type,
                size,
            } => {
                self.state.index_buffer = Some(IndexBindingState {
                    buffer: *buffer,
                    offset: *offset,
                    index_type: *index_type,
                    size: *size,
                })
            }
            Command::PushConstants { offset, data, .. } => {
                let end = *offset as usize + data.len();
                if self.state.push_constants.len() < end {
                    self.state.push_constants.resize(end, 0);
                }
                self.state.push_constants[*offset as usize..end].copy_from_slice(data);
            }
            Command::SetViewport { first, viewports } => {
                let first = *first as usize;
                if self.state.viewports.len() < first + viewports.len() {
                    self.state
                        .viewports
                        .resize(first + viewports.len(), Viewport::default());
                }
                self.state.viewports[first..first + viewports.len()].copy_from_slice(viewports);
            }
            Command::SetScissor { first, scissors } => {
                let first = *first as usize;
                if self.state.scissors.len() < first + scissors.len() {
                    self.state
                        .scissors
                        .resize(first + scissors.len(), Rect::default());
                }
                self.state.scissors[first..first + scissors.len()].copy_from_slice(scissors);
            }
            Command::SetDynamic(state) => self.state.apply_dynamic(*state),
            Command::ClearAttachments { attachments, .. } => {
                let label = format!("ClearAttachments({} attachments)", attachments.len());
                self.push_leaf(EventKind::Clear, label);
            }
            Command::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                let label = format!(
                    "Draw({vertex_count} vertices, {instance_count} instances, first {first_vertex}, base {first_instance})"
                );
                self.push_leaf(EventKind::Draw, label);
            }
            Command::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                let label = format!(
                    "DrawIndexed({index_count} indices, {instance_count} instances, first {first_index}, vertex offset {vertex_offset}, base {first_instance})"
                );
                self.push_leaf(EventKind::Draw, label);
            }
            Command::DrawIndirect {
                draw_count,
                indexed,
                ..
            } => {
                let kind = if *indexed {
                    "DrawIndexedIndirect"
                } else {
                    "DrawIndirect"
                };
                let label = format!("{kind}({draw_count} draws)");
                self.push_leaf(EventKind::Draw, label);
            }
            Command::DrawIndirectCount {
                max_draw_count,
                indexed,
                ..
            } => {
                let kind = if *indexed {
                    "DrawIndexedIndirectCount"
                } else {
                    "DrawIndirectCount"
                };
                let label = format!("{kind}(up to {max_draw_count} draws)");
                self.push_leaf(EventKind::Draw, label);
            }
            Command::DrawMeshTasks {
                group_count_x,
                group_count_y,
                group_count_z,
            } => {
                let label =
                    format!("DrawMeshTasks({group_count_x} x {group_count_y} x {group_count_z})");
                self.push_leaf(EventKind::Draw, label);
            }
            Command::DrawMeshTasksIndirect { draw_count, .. } => {
                self.push_leaf(
                    EventKind::Draw,
                    format!("DrawMeshTasksIndirect({draw_count} draws)"),
                );
            }
            Command::DrawMeshTasksIndirectCount { max_draw_count, .. } => {
                self.push_leaf(
                    EventKind::Draw,
                    format!("DrawMeshTasksIndirectCount(up to {max_draw_count} draws)"),
                );
            }
            Command::Dispatch { x, y, z } => {
                let label = format!("Dispatch({x} x {y} x {z})");
                self.push_leaf(EventKind::Dispatch, label);
            }
            Command::DispatchBase {
                base_x,
                base_y,
                base_z,
                group_count_x,
                group_count_y,
                group_count_z,
            } => {
                let label = format!(
                    "DispatchBase({group_count_x} x {group_count_y} x {group_count_z} from {base_x}, {base_y}, {base_z})"
                );
                self.push_leaf(EventKind::Dispatch, label);
            }
            Command::DispatchIndirect { .. } => {
                self.push_leaf(EventKind::Dispatch, "DispatchIndirect".to_owned());
            }
            Command::TraceRays {
                width,
                height,
                depth,
            } => {
                self.push_leaf(
                    EventKind::Dispatch,
                    format!("TraceRays({width} x {height} x {depth})"),
                );
            }
            Command::CopyBuffer { regions, .. } => {
                let label = format!("CopyBuffer({} regions)", regions.len());
                self.push_leaf(EventKind::Copy, label);
            }
            Command::CopyBufferImage {
                to_image, regions, ..
            } => {
                let kind = if *to_image {
                    "CopyBufferToImage"
                } else {
                    "CopyImageToBuffer"
                };
                let label = format!("{kind}({} regions)", regions.len());
                self.push_leaf(EventKind::Copy, label);
            }
            Command::CopyImage { regions, .. } => {
                let label = format!("CopyImage({} regions)", regions.len());
                self.push_leaf(EventKind::Copy, label);
            }
            Command::BlitImage { regions, .. } => {
                let label = format!("BlitImage({} regions)", regions.len());
                self.push_leaf(EventKind::Copy, label);
            }
            Command::ResolveImage { regions, .. } => {
                let label = format!("ResolveImage({} regions)", regions.len());
                self.push_leaf(EventKind::Copy, label);
            }
            Command::ClearColorImage { image, ranges, .. } => {
                let label = format!(
                    "ClearColorImage({}, {} ranges)",
                    self.capture.object_label(*image),
                    ranges.len()
                );
                self.push_leaf(EventKind::Clear, label);
            }
            Command::ClearDepthStencilImage { image, ranges, .. } => {
                let label = format!(
                    "ClearDepthStencilImage({}, {} ranges)",
                    self.capture.object_label(*image),
                    ranges.len()
                );
                self.push_leaf(EventKind::Clear, label);
            }
            Command::FillBuffer { buffer, size, .. } => {
                let label = format!(
                    "FillBuffer({}, {size} bytes)",
                    self.capture.object_label(*buffer)
                );
                self.push_leaf(EventKind::Clear, label);
            }
            Command::UpdateBuffer { buffer, data, .. } => {
                let label = format!(
                    "UpdateBuffer({}, {} bytes)",
                    self.capture.object_label(*buffer),
                    data.len()
                );
                self.push_leaf(EventKind::Copy, label);
            }
            Command::Barrier {
                buffer_barriers,
                image_barriers,
                memory_barriers,
                ..
            } => {
                let label = format!(
                    "PipelineBarrier({} buffers, {} images, {} memory)",
                    buffer_barriers.len(),
                    image_barriers.len(),
                    memory_barriers.len()
                );
                self.push_leaf(EventKind::Barrier, label);
            }
            Command::ExecuteCommands { command_buffers } => {
                let label = format!("ExecuteCommands({})", command_buffers.len());
                self.push_leaf(EventKind::Execute, label);
                for recording in command_buffers {
                    self.saved.push(self.state.clone());
                    self.walk_recording(recording.recording);
                    self.state = self.saved.pop().expect("lampas saved state is balanced");
                }
            }
        }
    }

    fn collect_pass_targets(&mut self) {
        let subpass = self.current_subpass as usize;
        let depth = self
            .current_render_pass
            .and_then(|render_pass| self.capture.render_pass(render_pass))
            .and_then(|pass| pass.subpasses.get(subpass))
            .and_then(|subpass| subpass.depth_stencil)
            .and_then(|reference| {
                self.attachments
                    .iter()
                    .find(|attachment| attachment.index == reference.attachment)
            })
            .map(|attachment| attachment.image)
            .filter(|image| !image.is_none());
        self.depth_target = depth;
        self.collect_targets();
    }

    fn collect_targets(&mut self) {
        self.targets.clear();
        for attachment in &self.attachments {
            if !attachment.image.is_none()
                && Some(attachment.image) != self.depth_target
                && !self.targets.contains(&attachment.image)
            {
                self.targets.push(attachment.image);
            }
            if let Some(resolve) = attachment.resolve
                && !resolve.is_none()
                && !self.targets.contains(&resolve)
            {
                self.targets.push(resolve);
            }
        }
    }

    fn clear_pass(&mut self) {
        self.targets.clear();
        self.depth_target = None;
        self.attachments.clear();
        self.current_render_pass = None;
        self.current_framebuffer = None;
        self.current_attachments.clear();
        self.current_subpass = 0;
        self.pass_clear_values.clear();
        self.render_area = [0, 0, 0, 0];
    }

    fn render_pass_attachments(
        &mut self,
        framebuffer: ObjectId,
        render_pass: ObjectId,
        clear_values: &[[u8; 16]],
        subpass_index: usize,
        attachments: &[ObjectId],
    ) -> Vec<EventAttachment> {
        let framebuffer_attachments = self
            .capture
            .framebuffer(framebuffer)
            .map(|framebuffer| framebuffer.attachments.clone())
            .unwrap_or_default();
        let Some(pass) = self.capture.render_pass(render_pass) else {
            return Vec::new();
        };
        self.current_render_pass = Some(render_pass);
        let subpass = pass
            .subpasses
            .get(subpass_index)
            .cloned()
            .unwrap_or_default();
        let views: &[ObjectId] = if attachments.is_empty() {
            &framebuffer_attachments
        } else {
            attachments
        };
        let mut indices: Vec<u32> = subpass
            .colors
            .iter()
            .map(|reference| reference.attachment)
            .collect();
        if let Some(depth) = subpass.depth_stencil {
            indices.push(depth.attachment);
        }
        indices.extend(
            subpass
                .resolves
                .iter()
                .filter(|reference| reference.attachment != u32::MAX)
                .map(|reference| reference.attachment),
        );
        indices.retain(|index| (*index as usize) < views.len());
        indices.dedup();
        indices
            .into_iter()
            .map(|index| {
                let view = views[index as usize];
                let description = pass.attachments.get(index as usize);
                let resolve = resolve_attachment(&subpass, index).and_then(|reference| {
                    views
                        .get(reference.attachment as usize)
                        .and_then(|view| self.capture.image_of_view(*view))
                });
                EventAttachment {
                    index,
                    view,
                    image: self.capture.image_of_view(view).unwrap_or(ObjectId::NONE),
                    resolve,
                    layout: description.map(|value| value.initial_layout).unwrap_or(0),
                    load_op: description.map(|value| value.load_op).unwrap_or(0),
                    store_op: description.map(|value| value.store_op).unwrap_or(0),
                    clear: clear_values.get(index as usize).copied().unwrap_or([0; 16]),
                }
            })
            .collect()
    }

    fn target_labels(&self) -> String {
        self.attachments
            .iter()
            .map(|attachment| self.capture.object_label(attachment.image))
            .collect::<Vec<_>>()
            .join(", ")
    }

    fn dynamic_count(&self, set: ObjectId) -> u32 {
        let Some(Object::DescriptorSet(descriptor_set)) =
            self.capture.objects.get(set).map(|entry| &entry.object)
        else {
            return 0;
        };
        let Some(Object::DescriptorSetLayout(layout)) = self
            .capture
            .objects
            .get(descriptor_set.layout)
            .map(|entry| &entry.object)
        else {
            return 0;
        };
        layout
            .bindings
            .iter()
            .filter(|binding| matches!(binding.descriptor_type, 8 | 9))
            .map(|binding| binding.count)
            .sum()
    }
}

fn rendering_attachment(
    capture: &Capture,
    attachment: &Attachment,
    resolve_view: Option<ObjectId>,
    index: u32,
) -> EventAttachment {
    EventAttachment {
        index,
        view: attachment.view,
        image: capture
            .image_of_view(attachment.view)
            .unwrap_or(ObjectId::NONE),
        resolve: resolve_view.and_then(|view| capture.image_of_view(view)),
        layout: attachment.layout,
        load_op: attachment.load_op,
        store_op: attachment.store_op,
        clear: attachment.clear,
    }
}

fn resolve_attachment(subpass: &RenderPassSubpass, attachment: u32) -> Option<AttachmentReference> {
    let position = subpass
        .colors
        .iter()
        .position(|reference| reference.attachment == attachment)?;
    subpass
        .resolves
        .get(position)
        .copied()
        .filter(|reference| reference.attachment != u32::MAX)
}
