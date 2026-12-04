use lampas_core::{EventId, ObjectId};
use lampas_model::vulkan::{Command, Object};

use crate::capture::Capture;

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

#[derive(Clone, Debug, Default)]
pub struct DrawState {
    pub pipeline: Option<ObjectId>,
    pub descriptor_sets: Vec<(u32, ObjectId)>,
    pub vertex_buffers: Vec<(u32, ObjectId, u64)>,
    pub index_buffer: Option<(ObjectId, u64, u32)>,
    pub viewport: Option<([f32; 4], [f32; 2])>,
    pub scissor: Option<([i32; 2], [u32; 2])>,
    pub push_constants: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct Event {
    pub id: EventId,
    pub parent: Option<usize>,
    pub depth: u32,
    pub kind: EventKind,
    pub label: String,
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
        for submission in &capture.submissions {
            for command_buffer in &submission.command_buffers {
                walker.walk_command_buffer(*command_buffer);
            }
        }
        for present in &capture.presents {
            let label = format!(
                "Present {} image {}",
                capture.object_label(present.swapchain),
                present.image_index
            );
            walker.push_leaf(EventKind::Present, label);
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
                EventKind::Clear => stats.copies += 1,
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
    visiting: Vec<ObjectId>,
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
        if kind == EventKind::Draw {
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

    fn walk_command_buffer(&mut self, command_buffer: ObjectId) {
        if self.visiting.contains(&command_buffer) {
            return;
        }
        let Some(commands) = self.capture.commands(command_buffer) else {
            return;
        };
        self.visiting.push(command_buffer);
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
            } => {
                self.targets = self.framebuffer_attachments(*framebuffer);
                self.depth_target = None;
                self.render_area = [
                    render_area[0].max(0) as u32,
                    render_area[1].max(0) as u32,
                    render_area[2].max(0) as u32,
                    render_area[3].max(0) as u32,
                ];
                let label = format!("RenderPass ({})", self.target_labels());
                let _ = clear_values;
                self.open(EventKind::Pass, label);
            }
            Command::EndRenderPass => {
                self.close();
                self.targets.clear();
                self.render_area = [0, 0, 0, 0];
            }
            Command::BeginRendering {
                colors,
                depth,
                extent,
            } => {
                self.targets = colors
                    .iter()
                    .map(|attachment| attachment.view)
                    .chain(depth.as_ref().map(|attachment| attachment.view))
                    .collect();
                self.depth_target = depth.as_ref().map(|attachment| attachment.view);
                self.render_area = [0, 0, extent[0], extent[1]];
                let label = format!("RenderPass ({})", self.target_labels());
                self.open(EventKind::Pass, label);
            }
            Command::EndRendering => {
                self.close();
                self.targets.clear();
                self.render_area = [0, 0, 0, 0];
            }
            Command::BindPipeline { pipeline } => self.state.pipeline = Some(*pipeline),
            Command::BindDescriptorSets {
                first_set, sets, ..
            } => {
                for (index, set) in sets.iter().enumerate() {
                    let slot = first_set + index as u32;
                    self.state
                        .descriptor_sets
                        .retain(|(existing, _)| *existing != slot);
                    let position = self
                        .state
                        .descriptor_sets
                        .partition_point(|(existing, _)| *existing < slot);
                    self.state.descriptor_sets.insert(position, (slot, *set));
                }
            }
            Command::BindVertexBuffer {
                binding,
                buffer,
                offset,
            } => {
                self.state
                    .vertex_buffers
                    .retain(|(existing, _, _)| existing != binding);
                let position = self
                    .state
                    .vertex_buffers
                    .partition_point(|(existing, _, _)| existing < binding);
                self.state
                    .vertex_buffers
                    .insert(position, (*binding, *buffer, *offset));
            }
            Command::BindIndexBuffer {
                buffer,
                offset,
                index_type,
            } => self.state.index_buffer = Some((*buffer, *offset, *index_type)),
            Command::PushConstants { data, .. } => {
                self.state.push_constants = data.clone();
            }
            Command::SetViewport {
                x,
                y,
                width,
                height,
                min_depth,
                max_depth,
            } => {
                self.state.viewport = Some(([*x, *y, *width, *height], [*min_depth, *max_depth]));
            }
            Command::SetScissor {
                x,
                y,
                width,
                height,
            } => {
                self.state.scissor = Some(([*x, *y], [*width, *height]));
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
            Command::Dispatch { x, y, z } => {
                let label = format!("Dispatch({x} x {y} x {z})");
                self.push_leaf(EventKind::Dispatch, label);
            }
            Command::DispatchIndirect { .. } => {
                self.push_leaf(EventKind::Dispatch, "DispatchIndirect".to_owned());
            }
            Command::CopyBuffer { regions, .. } => {
                let label = format!("CopyBuffer({regions} regions)");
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
                let label = format!("{kind}({regions} regions)");
                self.push_leaf(EventKind::Copy, label);
            }
            Command::CopyImage { regions, .. } => {
                let label = format!("CopyImage({regions} regions)");
                self.push_leaf(EventKind::Copy, label);
            }
            Command::BlitImage { regions, .. } => {
                let label = format!("BlitImage({regions} regions)");
                self.push_leaf(EventKind::Copy, label);
            }
            Command::ClearColorImage { image } => {
                let label = format!("ClearColorImage({})", self.capture.object_label(*image));
                self.push_leaf(EventKind::Clear, label);
            }
            Command::ClearDepthStencilImage { image } => {
                let label = format!(
                    "ClearDepthStencilImage({})",
                    self.capture.object_label(*image)
                );
                self.push_leaf(EventKind::Clear, label);
            }
            Command::PipelineBarrier {
                buffer_barriers,
                image_barriers,
            } => {
                let label =
                    format!("PipelineBarrier({buffer_barriers} buffers, {image_barriers} images)");
                self.push_leaf(EventKind::Barrier, label);
            }
            Command::ExecuteCommands { command_buffers } => {
                let label = format!("ExecuteCommands({})", command_buffers.len());
                self.push_leaf(EventKind::Execute, label);
                for command_buffer in command_buffers {
                    self.walk_command_buffer(*command_buffer);
                }
            }
        }
    }

    fn framebuffer_attachments(&self, framebuffer: ObjectId) -> Vec<ObjectId> {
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
