use lampas_core::{EventId, ObjectId};
use lampas_model::vulkan::{Command, Object};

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
}

#[derive(Clone, Debug)]
pub struct DescriptorSlotState {
    pub slot: u32,
    pub set: ObjectId,
    pub dynamic_offsets: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct DrawState {
    pub pipeline: Option<ObjectId>,
    pub descriptor_sets: Vec<DescriptorSlotState>,
    pub vertex_buffers: Vec<VertexBindingState>,
    pub index_buffer: Option<IndexBindingState>,
    pub viewport: Option<[f32; 6]>,
    pub scissor: Option<[i32; 4]>,
    pub push_constants: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct ResolvedBinding {
    pub slot: u32,
    pub binding: u32,
    pub array_index: u32,
    pub label: String,
}

impl DrawState {
    pub fn descriptors(&self, capture: &Capture) -> Vec<ResolvedBinding> {
        let mut resolved = Vec::new();
        for slot in &self.descriptor_sets {
            let Some(entries) = capture.objects.descriptor_content(slot.set) else {
                continue;
            };
            for entry in entries {
                let index = capture.dynamic_index(slot.set, entry.binding).unwrap_or(0);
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
    pub render_area: [u32; 4],
    pub state: Option<DrawState>,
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
                        walker.walk_recording(recording.recording);
                    }
                }
                FrameOp::Present(present) => {
                    let label = format!(
                        "Present {} image {}",
                        capture.object_label(present.swapchain),
                        present.image_index
                    );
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
    targets: Vec<ObjectId>,
    depth_target: Option<ObjectId>,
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
            targets: Vec::new(),
            depth_target: None,
            render_area: [0, 0, 0, 0],
            next_event: 0,
            visiting: Vec::new(),
            queue: 0,
            submission: 0,
        }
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
                render_area,
                clear_values,
                ..
            } => {
                self.targets = self.framebuffer_images(*framebuffer);
                self.depth_target = None;
                self.render_area = [
                    render_area.offset[0].max(0) as u32,
                    render_area.offset[1].max(0) as u32,
                    render_area.extent[0],
                    render_area.extent[1],
                ];
                let label = format!("RenderPass ({})", self.target_labels());
                let _ = clear_values;
                self.open(EventKind::Pass, label);
            }
            Command::NextSubpass { .. } => {}
            Command::EndRenderPass => {
                self.close();
                self.targets.clear();
                self.render_area = [0, 0, 0, 0];
            }
            Command::BeginRendering {
                area,
                colors,
                depth,
                stencil,
            } => {
                self.targets = colors.iter().map(|attachment| attachment.view).collect();
                self.depth_target = depth.as_ref().map(|attachment| attachment.view);
                let _ = stencil;
                self.render_area = [
                    area.offset[0].max(0) as u32,
                    area.offset[1].max(0) as u32,
                    area.extent[0],
                    area.extent[1],
                ];
                let label = format!("RenderPass ({})", self.target_labels());
                self.open(EventKind::Pass, label);
            }
            Command::EndRendering => {
                self.close();
                self.targets.clear();
                self.render_area = [0, 0, 0, 0];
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
                    let slot = first_set + index as u32;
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
                            dynamic_offsets: offsets,
                        },
                    );
                }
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
            } => {
                self.state.index_buffer = Some(IndexBindingState {
                    buffer: *buffer,
                    offset: *offset,
                    index_type: *index_type,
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
                if let Some(viewport) = viewports.first()
                    && *first == 0
                {
                    self.state.viewport = Some([
                        viewport.x,
                        viewport.y,
                        viewport.width,
                        viewport.height,
                        viewport.min_depth,
                        viewport.max_depth,
                    ]);
                }
            }
            Command::SetScissor { first, scissors } => {
                if let Some(scissor) = scissors.first()
                    && *first == 0
                {
                    self.state.scissor = Some([
                        scissor.offset[0],
                        scissor.offset[1],
                        scissor.extent[0] as i32,
                        scissor.extent[1] as i32,
                    ]);
                }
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
            Command::Dispatch { x, y, z } => {
                let label = format!("Dispatch({x} x {y} x {z})");
                self.push_leaf(EventKind::Dispatch, label);
            }
            Command::DispatchIndirect { .. } => {
                self.push_leaf(EventKind::Dispatch, "DispatchIndirect".to_owned());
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
            Command::PipelineBarrier {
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
                let recordings: Vec<u32> = command_buffers
                    .iter()
                    .map(|recording| recording.recording)
                    .collect();
                for recording in recordings {
                    self.walk_recording(recording);
                }
            }
        }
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
            .count() as u32
    }

    fn framebuffer_images(&self, framebuffer: ObjectId) -> Vec<ObjectId> {
        match self.capture.objects.get(framebuffer) {
            Some(entry) => match &entry.object {
                Object::Framebuffer(framebuffer) => framebuffer.attachments.clone(),
                _ => Vec::new(),
            },
            None => Vec::new(),
        }
    }

    fn target_labels(&self) -> String {
        self.targets
            .iter()
            .map(|target| self.capture.object_label(*target))
            .collect::<Vec<_>>()
            .join(", ")
    }
}
