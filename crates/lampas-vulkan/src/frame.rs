use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ash::vk::{self, Handle};
use lampas_capture::ChunkStream;
use lampas_core::{ObjectId, ObjectKind};
use lampas_model::Record;
use lampas_model::vulkan::{
    Command, Content, ContentSnapshot, ContentStage, ImageState, Object, Present, Recording,
    RecordingBegin, RecordingInheritance, SemaphoreSignal, Submission,
};

use crate::readback::{BufferRequest, CaptureJob, ImageRequest, Snapshot};
use crate::state::{CommandBufferData, Layer, ResourceEntry};

const UNDEFINED_LAYOUT: u32 = 0;

impl Layer {
    pub fn register_command_buffer(
        &mut self,
        command_buffer: vk::CommandBuffer,
        id: ObjectId,
        level: u32,
        pool: usize,
        next: Arc<crate::ffi::DeviceNext>,
    ) {
        self.command_buffers.insert(
            command_buffer.as_raw() as usize,
            CommandBufferData {
                id,
                next,
                recording: 0,
                level,
                pool,
            },
        );
    }

    pub fn begin_recording(
        &mut self,
        command_buffer: vk::CommandBuffer,
        begin: Option<&vk::CommandBufferBeginInfo<'_>>,
    ) {
        if !self.capturing() {
            return;
        }
        let handle = command_buffer.as_raw() as usize;
        let Some((id, level)) = self
            .command_buffers
            .get(&handle)
            .map(|data| (data.id, data.level))
        else {
            self.warning("capture began an unknown command buffer".to_owned());
            return;
        };
        if id.is_none() {
            return;
        }
        self.recording_sequence = self
            .recording_sequence
            .checked_add(1)
            .expect("lampas recording ids exhausted");
        let recording = self.recording_sequence;
        let begin = begin.map(|begin| RecordingBegin {
            usage: begin.flags.as_raw(),
            inheritance: (!begin.p_inheritance_info.is_null()).then(|| {
                let inheritance = unsafe { &*begin.p_inheritance_info };
                RecordingInheritance {
                    render_pass: if inheritance.render_pass.as_raw() == 0 {
                        ObjectId::NONE
                    } else {
                        self.object_id(
                            ObjectKind::RenderPass,
                            inheritance.render_pass.as_raw() as usize,
                        )
                    },
                    subpass: inheritance.subpass,
                    framebuffer: if inheritance.framebuffer.as_raw() == 0 {
                        ObjectId::NONE
                    } else {
                        self.object_id(
                            ObjectKind::Framebuffer,
                            inheritance.framebuffer.as_raw() as usize,
                        )
                    },
                    occlusion_query: inheritance.occlusion_query_enable != 0,
                }
            }),
        });
        let begin = begin.unwrap_or_default();
        let mut stream = ChunkStream::new();
        Self::push_into(
            &mut stream,
            Record::CommandBuffer {
                id,
                recording,
                level,
                begin,
            },
            "lampas command buffer record encoding must succeed",
        );
        self.recordings.insert(recording, Arc::new(stream));
        self.recorded_commands.insert(recording, Vec::new());
        if let Some(data) = self.command_buffers.get_mut(&handle) {
            data.recording = recording;
        }
    }

    pub fn reset_recording(&mut self, command_buffer: vk::CommandBuffer) {
        if let Some(data) = self
            .command_buffers
            .get_mut(&(command_buffer.as_raw() as usize))
        {
            data.recording = 0;
        }
    }

    pub fn free_command_buffer(&mut self, command_buffer: vk::CommandBuffer) {
        self.command_buffers
            .remove(&(command_buffer.as_raw() as usize));
    }

    pub fn recording_of(&self, command_buffer: vk::CommandBuffer) -> Option<Recording> {
        self.command_buffers
            .get(&(command_buffer.as_raw() as usize))
            .filter(|data| data.recording != 0)
            .map(|data| Recording {
                buffer: data.id,
                recording: data.recording,
            })
    }

    pub fn record_command(&mut self, command_buffer: vk::CommandBuffer, command: Command) {
        if !self.capturing() {
            return;
        }
        let Some(recording) = self
            .command_buffers
            .get(&(command_buffer.as_raw() as usize))
            .map(|data| data.recording)
            .filter(|recording| *recording != 0)
        else {
            self.warning("capture recorded a command on an unrecorded command buffer".to_owned());
            return;
        };
        self.track_descriptors(recording, &command);
        let Some(stream) = self.recordings.get_mut(&recording).and_then(Arc::get_mut) else {
            self.warning(
                "capture recorded a command on a command buffer that was already submitted"
                    .to_owned(),
            );
            return;
        };
        self.recorded_commands
            .entry(recording)
            .or_default()
            .push(command.clone());
        Self::push_into(
            stream,
            Record::Command { recording, command },
            "lampas command encoding must succeed",
        );
    }

    fn track_descriptors(&mut self, recording: u32, command: &Command) {
        match command {
            Command::BindDescriptorSets { sets, .. } => {
                let referenced = self
                    .referenced_descriptor_sets
                    .entry(recording)
                    .or_default();
                referenced.extend(sets.iter().copied().filter(|set| !set.is_none()));
            }
            Command::ExecuteCommands { command_buffers } => {
                let children = self.recording_children.entry(recording).or_default();
                children.extend(command_buffers.iter().map(|child| child.recording));
            }
            _ => {}
        }
    }

    fn push_into(stream: &mut ChunkStream, record: Record, failure: &str) {
        let payload = record.encode().expect(failure);
        stream
            .push(record.chunk_id(), &payload)
            .expect("lampas capture stream append must succeed");
    }

    fn next_sequence(&mut self) -> u64 {
        self.sequence += 1;
        self.sequence
    }

    pub fn record_submit(
        &mut self,
        queue: vk::Queue,
        command_buffers: Vec<Recording>,
        waits: Vec<SemaphoreSignal>,
        signals: Vec<SemaphoreSignal>,
    ) {
        if !self.capturing() {
            return;
        }
        let queue = self.queue_info(queue).map(|info| info.id).unwrap_or(0);
        self.ensure_frame_open();
        let mut descriptor_sets = std::collections::BTreeSet::new();
        for recording in &command_buffers {
            for reachable in self.reachable_recordings(recording.recording) {
                if let Some(sets) = self.referenced_descriptor_sets.get(&reachable) {
                    descriptor_sets.extend(sets.iter().copied());
                }
            }
        }
        let descriptor_sequence = self.snapshot_descriptor_sets(&descriptor_sets);
        let sequence = self.next_sequence();
        self.extend_frame_stream(Record::Submit(Submission {
            sequence,
            queue,
            descriptor_sequence,
            command_buffers,
            waits,
            signals,
        }));
    }

    pub fn prepare_present(&mut self, present: Present, queue: vk::Queue) -> Option<CaptureJob> {
        if !self.capturing() || self.boundary_taken {
            return None;
        }
        self.ensure_frame_open();
        self.referenced.insert(present.image);
        self.extend_frame_stream(Record::Present(present));
        self.present_count += 1;
        self.remember_frame_boundary();
        let target = self
            .request
            .as_ref()
            .map(|request| request.frame)
            .unwrap_or(1);
        if self.present_count < target {
            self.rotate_frame();
            return None;
        }
        self.boundary_taken = true;
        Some(self.build_job(Some(queue), false))
    }

    pub fn prepare_submit(
        &mut self,
        queue: vk::Queue,
        recordings: &[Recording],
    ) -> Option<CaptureJob> {
        if !self.capturing() || self.boundary_taken {
            return None;
        }
        if !self.frame_open {
            let target = self
                .request
                .as_ref()
                .map(|request| request.frame)
                .unwrap_or(1);
            if self.present_count + 1 != target {
                return None;
            }
            self.open_frame_start();
        }
        let mut targets = BTreeSet::new();
        let inferred_layouts = self.submit_layouts(recordings);
        for id in self.submit_resources(recordings) {
            if !self.frame_used.insert(id) {
                continue;
            }
            if !self.frame_start_resources.contains(&id) {
                continue;
            }
            if matches!(self.resources.get(&id), Some(ResourceEntry::Image { .. })) {
                let layout = self.frame_layouts.get(&id).copied().unwrap_or(0);
                if layout == UNDEFINED_LAYOUT
                    && let Some(inferred) = inferred_layouts.get(&id)
                {
                    self.frame_layouts.insert(id, *inferred);
                } else {
                    self.frame_layouts.entry(id).or_insert(UNDEFINED_LAYOUT);
                }
            }
            targets.insert(id);
        }
        if targets.is_empty() {
            return None;
        }
        let layouts = self.frame_layouts.clone();
        Some(self.snapshot_job(
            targets,
            Some(queue),
            ContentStage::Start,
            layouts,
            Vec::new(),
            false,
        ))
    }

    pub fn commit_submit(&mut self, recordings: &[Recording]) {
        if !self.capturing() || !self.frame_open {
            return;
        }
        let mut visited = BTreeSet::new();
        let mut render_passes = Vec::new();
        for recording in recordings {
            self.apply_recording_layouts(recording.recording, &mut visited, &mut render_passes);
        }
    }

    fn open_frame_start(&mut self) {
        self.ensure_frame_open();
        self.frame_used.clear();
        if self.present_count == 0 {
            self.frame_start_resources = self
                .resources
                .iter()
                .filter(|(_, entry)| {
                    matches!(
                        entry,
                        ResourceEntry::Buffer { .. } | ResourceEntry::Image { .. }
                    )
                })
                .map(|(id, _)| *id)
                .collect();
            self.frame_layouts.clear();
        } else {
            self.frame_start_resources = self.next_frame_resources.clone();
            self.frame_layouts = self.next_frame_layouts.clone();
        }
    }

    fn remember_frame_boundary(&mut self) {
        self.next_frame_resources = self
            .resources
            .iter()
            .filter(|(_, entry)| {
                matches!(
                    entry,
                    ResourceEntry::Buffer { .. } | ResourceEntry::Image { .. }
                )
            })
            .map(|(id, _)| *id)
            .collect();
        self.next_frame_layouts = self.resource_layouts();
    }

    fn submit_resources(&self, recordings: &[Recording]) -> BTreeSet<ObjectId> {
        let mut used = BTreeSet::new();
        let mut visited = BTreeSet::new();
        for recording in recordings {
            self.collect_recording_resources(recording.recording, &mut used, &mut visited);
        }
        used
    }

    fn submit_layouts(&self, recordings: &[Recording]) -> BTreeMap<ObjectId, u32> {
        let mut layouts = BTreeMap::new();
        let mut visited = BTreeSet::new();
        for recording in recordings {
            self.collect_recording_layouts(recording.recording, &mut layouts, &mut visited);
        }
        layouts
    }

    fn collect_recording_layouts(
        &self,
        recording: u32,
        layouts: &mut BTreeMap<ObjectId, u32>,
        visited: &mut BTreeSet<u32>,
    ) {
        if !visited.insert(recording) {
            return;
        }
        let Some(commands) = self.recorded_commands.get(&recording) else {
            return;
        };
        for command in commands {
            self.collect_command_layouts(command, layouts, visited);
        }
    }

    fn collect_command_layouts(
        &self,
        command: &Command,
        layouts: &mut BTreeMap<ObjectId, u32>,
        visited: &mut BTreeSet<u32>,
    ) {
        let mut insert = |image: ObjectId, layout: u32| {
            if layout != UNDEFINED_LAYOUT && !image.is_none() {
                layouts.entry(image).or_insert(layout);
            }
        };
        match command {
            Command::BeginRenderPass { framebuffer, .. } => {
                let Some(framebuffer) = self.framebuffer(*framebuffer) else {
                    return;
                };
                let Some(render_pass) = self.render_pass(framebuffer.render_pass) else {
                    return;
                };
                for (index, view) in framebuffer.attachments.iter().enumerate() {
                    if let Some(attachment) = render_pass.attachments.get(index)
                        && let Some(image) = self.image_of_view(*view)
                    {
                        insert(image, attachment.initial_layout);
                    }
                }
            }
            Command::BeginRendering {
                colors,
                depth,
                stencil,
                ..
            } => {
                for attachment in colors.iter().chain(depth.iter()).chain(stencil.iter()) {
                    if let Some(image) = self.image_of_view(attachment.view) {
                        insert(image, attachment.layout);
                    }
                    if let Some(resolve) = attachment.resolve_view
                        && let Some(image) = self.image_of_view(resolve)
                    {
                        insert(
                            image,
                            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw() as u32,
                        );
                    }
                }
            }
            Command::PipelineBarrier { image_barriers, .. } => {
                for barrier in image_barriers {
                    if let Some(image) = barrier.image {
                        insert(image, barrier.old_layout);
                    }
                }
            }
            Command::CopyBufferImage { image, layout, .. } => insert(*image, *layout),
            Command::CopyImage {
                source,
                destination,
                source_layout,
                destination_layout,
                ..
            }
            | Command::BlitImage {
                source,
                destination,
                source_layout,
                destination_layout,
                ..
            }
            | Command::ResolveImage {
                source,
                destination,
                source_layout,
                destination_layout,
                ..
            } => {
                insert(*source, *source_layout);
                insert(*destination, *destination_layout);
            }
            Command::ClearColorImage { image, layout, .. }
            | Command::ClearDepthStencilImage { image, layout, .. } => {
                insert(*image, *layout);
            }
            Command::BindDescriptorSets { sets, .. } => {
                for set in sets {
                    if let Some(bindings) = self.descriptor_bindings(*set) {
                        for binding in bindings {
                            if let lampas_model::vulkan::DescriptorContent::Image {
                                view,
                                layout,
                                ..
                            } = &binding.content
                                && let Some(image) = self.image_of_view(*view)
                            {
                                insert(image, *layout);
                            }
                        }
                    }
                }
            }
            Command::PushDescriptorSet { bindings, .. } => {
                for binding in bindings {
                    if let lampas_model::vulkan::DescriptorContent::Image { view, layout, .. } =
                        &binding.content
                        && let Some(image) = self.image_of_view(*view)
                    {
                        insert(image, *layout);
                    }
                }
            }
            Command::ExecuteCommands { command_buffers } => {
                for child in command_buffers {
                    self.collect_recording_layouts(child.recording, layouts, visited);
                }
            }
            Command::NextSubpass { .. }
            | Command::EndRenderPass
            | Command::EndRendering
            | Command::BindPipeline { .. }
            | Command::BindVertexBuffer { .. }
            | Command::BindIndexBuffer { .. }
            | Command::PushConstants { .. }
            | Command::SetViewport { .. }
            | Command::SetScissor { .. }
            | Command::Draw { .. }
            | Command::DrawIndexed { .. }
            | Command::DrawIndirect { .. }
            | Command::DrawIndirectCount { .. }
            | Command::Dispatch { .. }
            | Command::DispatchIndirect { .. }
            | Command::CopyBuffer { .. }
            | Command::FillBuffer { .. }
            | Command::UpdateBuffer { .. }
            | Command::MarkerBegin { .. }
            | Command::MarkerEnd
            | Command::InsertLabel { .. }
            | Command::SetDynamic(_)
            | Command::ClearAttachments { .. }
            | Command::DrawMeshTasks { .. }
            | Command::DrawMeshTasksIndirect { .. }
            | Command::DrawMeshTasksIndirectCount { .. }
            | Command::DispatchBase { .. }
            | Command::TraceRays { .. } => {}
        }
    }

    fn collect_recording_resources(
        &self,
        recording: u32,
        used: &mut BTreeSet<ObjectId>,
        visited: &mut BTreeSet<u32>,
    ) {
        if !visited.insert(recording) {
            return;
        }
        let Some(commands) = self.recorded_commands.get(&recording) else {
            return;
        };
        for command in commands {
            self.collect_command_resources(command, used, visited);
        }
    }

    fn collect_command_resources(
        &self,
        command: &Command,
        used: &mut BTreeSet<ObjectId>,
        visited: &mut BTreeSet<u32>,
    ) {
        match command {
            Command::BeginRenderPass { framebuffer, .. } => {
                if let Some(images) = self.framebuffer_images.get(framebuffer) {
                    used.extend(images.iter().copied());
                }
            }
            Command::BeginRendering {
                colors,
                depth,
                stencil,
                ..
            } => {
                for attachment in colors.iter().chain(depth.iter()).chain(stencil.iter()) {
                    self.collect_attachment_resources(attachment, used);
                }
            }
            Command::BindDescriptorSets { sets, .. } => {
                for set in sets {
                    self.collect_descriptor_resources(*set, used);
                }
            }
            Command::PushDescriptorSet { bindings, .. } => {
                self.collect_binding_resources(bindings, used);
            }
            Command::BindVertexBuffer { buffer, .. } => {
                used.insert(*buffer);
            }
            Command::BindIndexBuffer { buffer, .. } => {
                used.insert(*buffer);
            }
            Command::DrawIndirect { buffer, .. }
            | Command::DrawMeshTasksIndirect { buffer, .. }
            | Command::DispatchIndirect { buffer, .. } => {
                used.insert(*buffer);
            }
            Command::DrawIndirectCount {
                buffer,
                count_buffer,
                ..
            }
            | Command::DrawMeshTasksIndirectCount {
                buffer,
                count_buffer,
                ..
            } => {
                used.insert(*buffer);
                used.insert(*count_buffer);
            }
            Command::CopyBuffer {
                source,
                destination,
                ..
            } => {
                used.insert(*source);
                used.insert(*destination);
            }
            Command::CopyBufferImage { buffer, image, .. } => {
                used.insert(*buffer);
                used.insert(*image);
            }
            Command::CopyImage {
                source,
                destination,
                ..
            }
            | Command::BlitImage {
                source,
                destination,
                ..
            }
            | Command::ResolveImage {
                source,
                destination,
                ..
            } => {
                used.insert(*source);
                used.insert(*destination);
            }
            Command::ClearColorImage { image, .. }
            | Command::ClearDepthStencilImage { image, .. } => {
                used.insert(*image);
            }
            Command::FillBuffer { buffer, .. } | Command::UpdateBuffer { buffer, .. } => {
                used.insert(*buffer);
            }
            Command::PipelineBarrier { image_barriers, .. } => {
                used.extend(
                    image_barriers
                        .iter()
                        .filter_map(|barrier| barrier.image)
                        .filter(|image| !image.is_none()),
                );
            }
            Command::ExecuteCommands { command_buffers } => {
                for recording in command_buffers {
                    self.collect_recording_resources(recording.recording, used, visited);
                }
            }
            Command::NextSubpass { .. }
            | Command::EndRenderPass
            | Command::EndRendering
            | Command::BindPipeline { .. }
            | Command::PushConstants { .. }
            | Command::SetViewport { .. }
            | Command::SetScissor { .. }
            | Command::Draw { .. }
            | Command::DrawIndexed { .. }
            | Command::Dispatch { .. }
            | Command::MarkerBegin { .. }
            | Command::MarkerEnd
            | Command::InsertLabel { .. }
            | Command::SetDynamic(_)
            | Command::ClearAttachments { .. }
            | Command::DrawMeshTasks { .. }
            | Command::DispatchBase { .. }
            | Command::TraceRays { .. } => {}
        }
    }

    fn collect_attachment_resources(
        &self,
        attachment: &lampas_model::vulkan::Attachment,
        used: &mut BTreeSet<ObjectId>,
    ) {
        if let Some(image) = self.image_of_view(attachment.view) {
            used.insert(image);
        }
        if let Some(resolve) = attachment.resolve_view
            && let Some(image) = self.image_of_view(resolve)
        {
            used.insert(image);
        }
    }

    fn collect_descriptor_resources(&self, set: ObjectId, used: &mut BTreeSet<ObjectId>) {
        if set.is_none() {
            return;
        }
        if let Some(bindings) = self.descriptor_bindings(set) {
            self.collect_binding_resources(bindings, used);
        }
    }

    fn collect_binding_resources(
        &self,
        bindings: &[lampas_model::vulkan::DescriptorBindingContent],
        used: &mut BTreeSet<ObjectId>,
    ) {
        for binding in bindings {
            match &binding.content {
                lampas_model::vulkan::DescriptorContent::Buffer { buffer, .. } => {
                    used.insert(*buffer);
                }
                lampas_model::vulkan::DescriptorContent::Image { view, .. } => {
                    if let Some(image) = self.image_of_view(*view) {
                        used.insert(image);
                    }
                }
                lampas_model::vulkan::DescriptorContent::TexelBuffer { .. }
                | lampas_model::vulkan::DescriptorContent::Unused => {}
            }
        }
    }

    fn apply_recording_layouts(
        &mut self,
        recording: u32,
        visited: &mut BTreeSet<u32>,
        render_passes: &mut Vec<(ObjectId, ObjectId)>,
    ) {
        if !visited.insert(recording) {
            return;
        }
        let Some(commands) = self.recorded_commands.get(&recording).cloned() else {
            return;
        };
        for command in commands {
            match command {
                Command::BeginRenderPass { framebuffer, .. } => {
                    let render_pass = self
                        .pending
                        .get(&framebuffer)
                        .and_then(|entry| match &entry.object {
                            Object::Framebuffer(framebuffer) => Some(framebuffer.render_pass),
                            _ => None,
                        })
                        .unwrap_or(ObjectId::NONE);
                    render_passes.push((framebuffer, render_pass));
                }
                Command::EndRenderPass => {
                    if let Some((framebuffer, render_pass)) = render_passes.pop() {
                        let images = self
                            .framebuffer_images
                            .get(&framebuffer)
                            .cloned()
                            .unwrap_or_default();
                        let layouts = self
                            .render_pass_final_layouts
                            .get(&render_pass)
                            .cloned()
                            .unwrap_or_default();
                        for (image, layout) in images.iter().zip(layouts.iter()) {
                            self.frame_layouts.insert(*image, *layout);
                        }
                    }
                }
                Command::BeginRendering {
                    colors,
                    depth,
                    stencil,
                    ..
                } => {
                    for attachment in colors.iter().chain(depth.iter()).chain(stencil.iter()) {
                        if let Some(image) = self.image_of_view(attachment.view) {
                            self.frame_layouts.insert(image, attachment.layout);
                        }
                        if let Some(resolve) = attachment.resolve_view
                            && let Some(image) = self.image_of_view(resolve)
                        {
                            self.frame_layouts.insert(
                                image,
                                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw() as u32,
                            );
                        }
                    }
                }
                Command::PipelineBarrier { image_barriers, .. } => {
                    for barrier in image_barriers {
                        if let Some(image) = barrier.image {
                            self.frame_layouts.insert(image, barrier.new_layout);
                        }
                    }
                }
                Command::ExecuteCommands { command_buffers } => {
                    for child in command_buffers {
                        self.apply_recording_layouts(child.recording, visited, render_passes);
                    }
                }
                Command::NextSubpass { .. }
                | Command::EndRendering
                | Command::BindPipeline { .. }
                | Command::BindDescriptorSets { .. }
                | Command::BindVertexBuffer { .. }
                | Command::BindIndexBuffer { .. }
                | Command::PushConstants { .. }
                | Command::SetViewport { .. }
                | Command::SetScissor { .. }
                | Command::Draw { .. }
                | Command::DrawIndexed { .. }
                | Command::DrawIndirect { .. }
                | Command::DrawIndirectCount { .. }
                | Command::Dispatch { .. }
                | Command::DispatchIndirect { .. }
                | Command::CopyBuffer { .. }
                | Command::CopyBufferImage { .. }
                | Command::CopyImage { .. }
                | Command::BlitImage { .. }
                | Command::ResolveImage { .. }
                | Command::ClearColorImage { .. }
                | Command::ClearDepthStencilImage { .. }
                | Command::FillBuffer { .. }
                | Command::UpdateBuffer { .. }
                | Command::MarkerBegin { .. }
                | Command::MarkerEnd
                | Command::InsertLabel { .. }
                | Command::SetDynamic(_)
                | Command::ClearAttachments { .. }
                | Command::DrawMeshTasks { .. }
                | Command::DrawMeshTasksIndirect { .. }
                | Command::DrawMeshTasksIndirectCount { .. }
                | Command::DispatchBase { .. }
                | Command::TraceRays { .. }
                | Command::PushDescriptorSet { .. } => {}
            }
        }
    }

    pub fn prepare_flush(&mut self, queue: Option<vk::Queue>) -> Option<CaptureJob> {
        if !self.capturing() || self.boundary_taken {
            return None;
        }
        if !self.frame_open {
            if self.last_frames.is_empty() {
                return None;
            }
            self.frames = std::mem::take(&mut self.last_frames);
            self.referenced = std::mem::take(&mut self.last_referenced);
            self.frame_open = true;
        }
        self.boundary_taken = true;
        Some(self.build_job(queue, true))
    }

    fn rotate_frame(&mut self) {
        self.last_frames = std::mem::replace(&mut self.frames, ChunkStream::new());
        self.last_referenced = std::mem::take(&mut self.referenced);
        self.frame_mark = self.frames.mark();
        self.frame_open = false;
    }

    fn build_job(&mut self, trigger: Option<vk::Queue>, flush: bool) -> CaptureJob {
        let mut warnings = Vec::new();
        if flush {
            warnings.push(
                "the capture ended before the requested frame was presented; the recorded frame was written instead"
                    .to_owned(),
            );
        }
        let mut targets: BTreeSet<ObjectId> = self.referenced.iter().copied().collect();
        for id in &self.referenced {
            if let Some(image) = self.image_of_view(*id) {
                targets.insert(image);
            }
            if let Some(bindings) = self.descriptor_bindings(*id) {
                for binding in bindings {
                    match &binding.content {
                        lampas_model::vulkan::DescriptorContent::Buffer { buffer, .. } => {
                            targets.insert(*buffer);
                        }
                        lampas_model::vulkan::DescriptorContent::Image { view, .. }
                        | lampas_model::vulkan::DescriptorContent::TexelBuffer { view } => {
                            if let Some(image) = self.image_of_view(*view) {
                                targets.insert(image);
                            }
                        }
                        lampas_model::vulkan::DescriptorContent::Unused => {}
                    }
                }
            }
        }
        let layouts = self.resource_layouts();
        self.snapshot_job(
            targets,
            trigger,
            ContentStage::End,
            layouts,
            warnings,
            flush,
        )
    }

    fn snapshot_job(
        &mut self,
        targets: BTreeSet<ObjectId>,
        trigger: Option<vk::Queue>,
        stage: ContentStage,
        layouts: BTreeMap<ObjectId, u32>,
        mut warnings: Vec<String>,
        flush: bool,
    ) -> CaptureJob {
        let mut grouped: BTreeMap<usize, (Vec<BufferRequest>, Vec<ImageRequest>)> = BTreeMap::new();
        for id in targets {
            match self.resources.get(&id).copied() {
                Some(ResourceEntry::Buffer { device, size }) => {
                    if size == 0 || !self.buffer_is_bound(id) {
                        continue;
                    }
                    let Some(handle) = self.handles.get(&id).copied() else {
                        continue;
                    };
                    if !self.content.take(id, stage.name(), "buffer", size) {
                        continue;
                    }
                    grouped.entry(device).or_default().0.push(BufferRequest {
                        id,
                        buffer: vk::Buffer::from_raw(handle as u64),
                        size,
                    });
                }
                Some(ResourceEntry::Image {
                    device,
                    pixel_format,
                    extent,
                    mip_levels,
                    array_layers,
                    samples,
                    layout,
                    swapchain,
                    ..
                }) => {
                    let Some(format) = pixel_format else {
                        warnings.push(format!(
                            "image #{id} uses a format that lampas cannot snapshot"
                        ));
                        continue;
                    };
                    if samples != 1 {
                        warnings.push(format!(
                            "image #{id} is multisampled and lampas cannot snapshot it"
                        ));
                        continue;
                    }
                    let layout = layouts.get(&id).copied().unwrap_or(layout);
                    if layout == UNDEFINED_LAYOUT || (!swapchain && !self.image_is_bound(id)) {
                        continue;
                    }
                    let Some(handle) = self.handles.get(&id).copied() else {
                        continue;
                    };
                    let aspects = image_aspects(format);
                    let bytes: u64 = aspects
                        .iter()
                        .map(|aspect| {
                            format
                                .aspect_size_of_extent(extent, mip_levels, array_layers, *aspect)
                                .expect("lampas image aspect size is defined")
                        })
                        .sum();
                    if !self.content.take(id, stage.name(), "image", bytes) {
                        continue;
                    }
                    for aspect in aspects {
                        grouped.entry(device).or_default().1.push(ImageRequest {
                            id,
                            image: vk::Image::from_raw(handle as u64),
                            format,
                            aspect,
                            extent,
                            mip_levels,
                            array_layers,
                            layout,
                        });
                    }
                }
                Some(ResourceEntry::View { .. }) | Some(ResourceEntry::Other) | None => {}
            }
        }
        self.content
            .skipped
            .drain(..)
            .for_each(|message| warnings.push(message));
        let mut snapshots = Vec::new();
        for (device_handle, (buffers, images)) in grouped {
            if buffers.is_empty() && images.is_empty() {
                continue;
            }
            let Some((queue, family)) = self.queue_for_device(device_handle, trigger) else {
                warnings.push(format!(
                    "no queue was available to snapshot the content of vk device 0x{device_handle:x}"
                ));
                continue;
            };
            let Some(device_data) = self.devices.get(&device_handle) else {
                continue;
            };
            snapshots.push(Snapshot {
                device: vk::Device::from_raw(device_handle as u64),
                next: Arc::clone(&device_data.next),
                instance: device_data.instance,
                physical_device: device_data.physical_device,
                queue,
                family,
                set_device_loader_data: device_data.set_device_loader_data,
                buffers,
                images,
            });
        }
        if snapshots.is_empty() {
            if flush {
                warnings.push(
                    "the flushed capture saved no resource content because the recorded resources no longer existed"
                        .to_owned(),
                );
            } else if stage == ContentStage::Start {
                warnings.push(
                    "the captured frame starts with no resource content that needs restoring"
                        .to_owned(),
                );
            } else {
                warnings.push("the capture saved no resource content".to_owned());
            }
        }
        CaptureJob {
            snapshots,
            warnings,
            stage,
            layouts,
        }
    }

    fn resource_layouts(&self) -> BTreeMap<ObjectId, u32> {
        self.resources
            .iter()
            .filter_map(|(id, entry)| match entry {
                ResourceEntry::Image { layout, .. } => Some((*id, *layout)),
                _ => None,
            })
            .collect()
    }

    pub fn queue_for_device(
        &self,
        device: usize,
        trigger: Option<vk::Queue>,
    ) -> Option<(vk::Queue, u32)> {
        if let Some(queue) = trigger
            && let Some(data) = self.queue_data(queue)
            && data.device == device
        {
            return Some((queue, data.info.family));
        }
        self.queues
            .iter()
            .find(|(_, data)| data.device == device)
            .map(|(handle, data)| (vk::Queue::from_raw(*handle as u64), data.info.family))
    }

    fn buffer_is_bound(&self, id: ObjectId) -> bool {
        matches!(
            self.pending.get(&id).map(|entry| &entry.object),
            Some(Object::Buffer(buffer)) if buffer.memory.memory.is_some()
        )
    }

    fn image_is_bound(&self, id: ObjectId) -> bool {
        matches!(
            self.pending.get(&id).map(|entry| &entry.object),
            Some(Object::Image(image)) if image.memory.memory.is_some()
        )
    }

    pub fn complete(
        &mut self,
        stage: ContentStage,
        layouts: &BTreeMap<ObjectId, u32>,
        contents: Vec<Content>,
        warnings: Vec<String>,
    ) {
        self.record_contents(stage, layouts, contents, warnings);
        self.finish();
    }

    pub fn complete_start(
        &mut self,
        stage: ContentStage,
        layouts: &BTreeMap<ObjectId, u32>,
        contents: Vec<Content>,
        warnings: Vec<String>,
    ) {
        self.record_contents(stage, layouts, contents, warnings);
    }

    fn record_contents(
        &mut self,
        stage: ContentStage,
        layouts: &BTreeMap<ObjectId, u32>,
        contents: Vec<Content>,
        warnings: Vec<String>,
    ) {
        for message in warnings {
            self.warning(message);
        }
        for content in contents {
            let resource = content.resource();
            let layout = match &content {
                Content::Image { .. } => layouts.get(&resource).copied(),
                Content::Buffer { .. } => None,
            };
            let snapshot = ContentSnapshot {
                stage,
                layout,
                content,
            };
            let summary = Record::ContentSummary {
                resource,
                stage,
                bytes: snapshot.byte_len(),
            };
            let payload = summary
                .encode()
                .expect("lampas content summary encoding must succeed");
            self.contents
                .push(summary.chunk_id(), &payload)
                .expect("lampas content summary append must succeed");
            let record = Record::Content(snapshot);
            let payload = record
                .encode()
                .expect("lampas content encoding must succeed");
            self.contents
                .push(record.chunk_id(), &payload)
                .expect("lampas content stream append must succeed");
        }
    }

    fn ensure_frame_open(&mut self) {
        if self.frame_open {
            return;
        }
        self.frame_mark = self.frames.mark();
        self.frame_index = self.present_count + 1;
        self.extend_frame_stream(Record::FrameBegin(self.frame_index));
        self.frame_open = true;
    }

    fn extend_frame_stream(&mut self, record: Record) {
        Self::push_into(
            &mut self.frames,
            record,
            "lampas frame record encoding must succeed",
        );
    }

    fn finish(&mut self) {
        if self.frame_open {
            self.extend_frame_stream(Record::FrameEnd(self.frame_index));
        }
        let states: Vec<ImageState> = self
            .resources
            .iter()
            .filter_map(|(id, entry)| match entry {
                ResourceEntry::Image { layout, .. } => Some(ImageState {
                    image: *id,
                    layout: *layout,
                }),
                _ => None,
            })
            .collect();
        for state in states {
            self.record(Record::ImageState(state));
        }
        self.finished = true;
        match crate::state::write_capture(self) {
            Ok(Some(path)) => eprintln!("lampas: capture written to {}", path.display()),
            Ok(None) => {}
            Err(error) => eprintln!("lampas: capture failed: {error}"),
        }
        self.objects = ChunkStream::new();
        self.contents = ChunkStream::new();
        self.frames = ChunkStream::new();
        self.last_frames = ChunkStream::new();
        self.recordings.clear();
        self.recorded_commands.clear();
        self.referenced.clear();
        self.last_referenced.clear();
    }
}

fn image_aspects(format: lampas_image::PixelFormat) -> Vec<lampas_image::ImageAspect> {
    use lampas_image::ImageAspect;
    [ImageAspect::Color, ImageAspect::Depth, ImageAspect::Stencil]
        .into_iter()
        .filter(|aspect| format.aspect_bytes(*aspect).is_some())
        .collect()
}
