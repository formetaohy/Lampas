use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ash::vk::{self, Handle};
use lampas_capture::ChunkStream;
use lampas_core::{ObjectId, ObjectKind};
use lampas_model::Record;
use lampas_model::vulkan::layout::{
    REMAINING_ARRAY_LAYERS, REMAINING_MIP_LEVELS, UNDEFINED_LAYOUT, aspect_flag,
};
use lampas_model::vulkan::{
    Command, ContentSnapshot, ContentStage, ImageLayout, Object, Present, Recording,
    RecordingBegin, RecordingInheritance, SemaphoreSignal, Submission, SubresourceRange,
};

use crate::readback::{BufferRequest, CaptureJob, Captured, ImageRequest, Snapshot};
use crate::state::{CommandBufferData, Layer, ResourceEntry};

pub enum PresentOutcome {
    Ignored,
    RecordOnly,
    Boundary(CaptureJob),
}

pub struct SubmitCapture {
    pub recordings: Vec<Recording>,
    pub waits: Vec<SemaphoreSignal>,
    pub signals: Vec<SemaphoreSignal>,
}

pub enum SubmitPlan {
    Absent,
    Reserved {
        sequences: Vec<u64>,
        queue: u32,
        descriptor_sequence: u64,
        job: Option<CaptureJob>,
    },
}

impl SubmitPlan {
    pub fn sequences(&self) -> &[u64] {
        match self {
            Self::Absent => &[],
            Self::Reserved { sequences, .. } => sequences,
        }
    }

    pub fn take_job(&mut self) -> Option<CaptureJob> {
        match self {
            Self::Absent => None,
            Self::Reserved { job, .. } => job.take(),
        }
    }
}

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

    fn target_frame(&self) -> u32 {
        self.request
            .as_ref()
            .map(|request| request.frame)
            .unwrap_or(1)
    }

    fn commit_submit(&mut self, recordings: &[Recording]) {
        let mut visited = BTreeSet::new();
        for recording in recordings {
            self.commit_recording_layouts(recording.recording, &mut visited);
        }
    }

    pub fn begin_present(&mut self, present: &Present, queue: vk::Queue) -> PresentOutcome {
        if !self.capturing() || self.boundary_taken {
            return PresentOutcome::Ignored;
        }
        self.ensure_frame_open();
        for entry in &present.swapchains {
            self.referenced.insert(entry.image);
        }
        let target = self
            .request
            .as_ref()
            .map(|request| request.frame)
            .unwrap_or(1);
        if self.present_count + 1 < target {
            return PresentOutcome::RecordOnly;
        }
        PresentOutcome::Boundary(self.build_job(Some(queue), false, present.presented()))
    }
    pub fn finish_present(&mut self, present: Present) {
        if !self.capturing() {
            return;
        }
        for entry in &present.swapchains {
            if !entry.image.is_none() {
                self.set_image_layouts(
                    entry.image,
                    &crate::state::present_range(),
                    vk::ImageLayout::PRESENT_SRC_KHR.as_raw() as u32,
                );
            }
        }
        self.presented_image = present.presented();
        self.present_count = self.present_count.saturating_add(1);
        let target = self
            .request
            .as_ref()
            .map(|request| request.frame)
            .unwrap_or(1);
        self.extend_frame_stream(Record::Present(present));
        if self.present_count >= target {
            self.boundary_taken = true;
        } else {
            self.rotate_frame();
        }
    }

    pub fn plan_submit(&mut self, queue: vk::Queue, submits: &[SubmitCapture]) -> SubmitPlan {
        if !self.capturing() || self.boundary_taken || submits.is_empty() {
            return SubmitPlan::Absent;
        }
        let recordings: Vec<Recording> = submits
            .iter()
            .flat_map(|submit| submit.recordings.iter().copied())
            .collect();
        self.ensure_frame_open();
        let captures_frame = self.frame_index == self.target_frame();
        for recording in &recordings {
            for reachable in self.reachable_recordings(recording.recording) {
                self.frame_recordings.insert(reachable);
                self.submitted_recordings.insert(reachable);
            }
        }
        let snapshot_targets = captures_frame.then(|| {
            let mut targets = BTreeSet::new();
            for id in self.submit_resources(&recordings) {
                if self.frame_used.insert(id) {
                    targets.insert(id);
                }
            }
            targets
        });
        let descriptor_sequence = self.snapshot_descriptors_for(&recordings);
        let queue_id = self.queue_info(queue).map(|info| info.id).unwrap_or(0);
        if captures_frame
            && let Some(device) = self.queue_data(queue).map(|data| data.device)
            && self.clock_devices.insert(device)
        {
            self.record_query_clock(vk::Device::from_raw(device as u64));
        }
        let mut sequences = Vec::with_capacity(submits.len());
        for _ in submits {
            sequences.push(self.next_sequence());
        }
        let job = snapshot_targets
            .filter(|targets| !targets.is_empty())
            .map(|targets| {
                self.snapshot_job(
                    targets,
                    Some(queue),
                    ContentStage::Start,
                    self.expected_layouts(&recordings),
                    Vec::new(),
                    false,
                )
            });
        SubmitPlan::Reserved {
            sequences,
            queue: queue_id,
            descriptor_sequence,
            job,
        }
    }

    pub fn record_submit(&mut self, plan: &mut SubmitPlan, submits: Vec<SubmitCapture>) {
        let SubmitPlan::Reserved {
            sequences,
            queue,
            descriptor_sequence,
            ..
        } = plan
        else {
            return;
        };
        if !self.capturing() || self.boundary_taken {
            return;
        }
        if sequences.len() != submits.len() {
            self.warning(
                "the capture reserved a different number of queue submissions than it recorded"
                    .to_owned(),
            );
            return;
        }
        let mut recordings = Vec::new();
        for (submit, sequence) in submits.into_iter().zip(sequences.iter().copied()) {
            recordings.extend(submit.recordings.iter().copied());
            self.extend_frame_stream(Record::Submit(Submission {
                sequence,
                queue: *queue,
                descriptor_sequence: *descriptor_sequence,
                command_buffers: submit.recordings,
                waits: submit.waits,
                signals: submit.signals,
            }));
        }
        self.commit_submit(&recordings);
    }

    fn commit_recording_layouts(&mut self, recording: u32, visited: &mut BTreeSet<u32>) {
        if !visited.insert(recording) {
            return;
        }
        let Some(commands) = self.recorded_commands.get(&recording).cloned() else {
            return;
        };
        let mut render_passes = Vec::new();
        for command in commands {
            match command {
                Command::Barrier { image_barriers, .. } => {
                    for barrier in image_barriers {
                        if let Some(image) = barrier.image {
                            self.set_image_layouts(image, &barrier.range, barrier.new_layout);
                        }
                    }
                }
                Command::BeginRenderPass {
                    framebuffer,
                    render_pass,
                    attachments,
                    ..
                } => {
                    let views = self.framebuffer_views(framebuffer, &attachments);
                    if let Some(pass) = self.render_pass(render_pass).cloned() {
                        for (index, view) in views.iter().enumerate() {
                            let Some(attachment) = pass.attachments.get(index) else {
                                continue;
                            };
                            if let Some((image, range)) = self.view_range(*view) {
                                self.set_image_layouts(image, &range, attachment.initial_layout);
                            }
                        }
                    }
                    render_passes.push((framebuffer, render_pass, attachments.clone()));
                }
                Command::EndRenderPass => {
                    if let Some((framebuffer, render_pass, attachments)) = render_passes.pop() {
                        let attachments = self.framebuffer_view_ranges(framebuffer, &attachments);
                        let layouts = self
                            .render_pass_final_layouts
                            .get(&render_pass)
                            .cloned()
                            .unwrap_or_default();
                        for (resolved, layout) in attachments.iter().zip(layouts.iter()) {
                            if let Some((image, range)) = resolved {
                                self.set_image_layouts(*image, range, *layout);
                            }
                        }
                    }
                }
                Command::ExecuteCommands { command_buffers } => {
                    for child in command_buffers {
                        self.commit_recording_layouts(child.recording, visited);
                    }
                }
                Command::WaitEvents { image_barriers, .. } => {
                    for barrier in image_barriers {
                        if let Some(image) = barrier.image {
                            self.set_image_layouts(image, &barrier.range, barrier.new_layout);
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
                        if let Some(range) = self.view_range(attachment.view) {
                            self.set_image_layouts(range.0, &range.1, attachment.layout);
                        }
                        if let Some(resolve) = attachment.resolve_view
                            && let Some(range) = self.view_range(resolve)
                        {
                            self.set_image_layouts(
                                range.0,
                                &range.1,
                                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw() as u32,
                            );
                        }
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
                | Command::PushDescriptorSet { .. }
                | Command::ResetQueryPool { .. }
                | Command::BeginQuery { .. }
                | Command::EndQuery { .. }
                | Command::WriteTimestamp { .. }
                | Command::CopyQueryPoolResults { .. }
                | Command::SetEvent { .. }
                | Command::ResetEvent { .. } => {}
            }
        }
    }

    fn framebuffer_view_ranges(
        &self,
        framebuffer: ObjectId,
        attachments: &[ObjectId],
    ) -> Vec<Option<(ObjectId, SubresourceRange)>> {
        self.framebuffer_views(framebuffer, attachments)
            .iter()
            .map(|view| self.view_range(*view))
            .collect()
    }

    fn framebuffer_views(&self, framebuffer: ObjectId, attachments: &[ObjectId]) -> Vec<ObjectId> {
        if attachments.is_empty() {
            self.framebuffer(framebuffer)
                .map(|framebuffer| framebuffer.attachments.clone())
                .unwrap_or_default()
        } else {
            attachments.to_vec()
        }
    }

    fn expected_layouts(&self, recordings: &[Recording]) -> BTreeMap<ObjectId, u32> {
        let mut layouts = BTreeMap::new();
        let mut visited = BTreeSet::new();
        for recording in recordings {
            self.collect_expected_layouts(recording.recording, &mut layouts, &mut visited);
        }
        layouts
    }

    fn collect_expected_layouts(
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
            fn insert(layouts: &mut BTreeMap<ObjectId, u32>, image: ObjectId, layout: u32) {
                if layout != 0 && !image.is_none() {
                    layouts.insert(image, layout);
                }
            }
            match command {
                Command::BeginRenderPass {
                    render_pass,
                    attachments,
                    framebuffer,
                    ..
                } => {
                    let Some(render_pass_object) = self.render_pass(*render_pass) else {
                        continue;
                    };
                    let views: Vec<ObjectId> = if attachments.is_empty() {
                        self.framebuffer(*framebuffer)
                            .map(|framebuffer| framebuffer.attachments.clone())
                            .unwrap_or_default()
                    } else {
                        attachments.clone()
                    };
                    for (index, view) in views.iter().enumerate() {
                        if let Some(attachment) = render_pass_object.attachments.get(index)
                            && let Some(image) = self.image_of_view(*view)
                        {
                            insert(layouts, image, attachment.initial_layout);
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
                            insert(layouts, image, attachment.layout);
                        }
                        if let Some(resolve) = attachment.resolve_view
                            && let Some(image) = self.image_of_view(resolve)
                        {
                            insert(
                                layouts,
                                image,
                                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL.as_raw() as u32,
                            );
                        }
                    }
                }
                Command::Barrier { image_barriers, .. } => {
                    for barrier in image_barriers {
                        if let Some(image) = barrier.image {
                            insert(layouts, image, barrier.old_layout);
                        }
                    }
                }
                Command::CopyBufferImage { image, layout, .. } => insert(layouts, *image, *layout),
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
                    insert(layouts, *source, *source_layout);
                    insert(layouts, *destination, *destination_layout);
                }
                Command::ClearColorImage { image, layout, .. }
                | Command::ClearDepthStencilImage { image, layout, .. } => {
                    insert(layouts, *image, *layout);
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
                                    insert(layouts, image, *layout);
                                }
                            }
                        }
                    }
                }
                Command::PushDescriptorSet { bindings, .. } => {
                    for binding in bindings {
                        if let lampas_model::vulkan::DescriptorContent::Image {
                            view, layout, ..
                        } = &binding.content
                            && let Some(image) = self.image_of_view(*view)
                        {
                            insert(layouts, image, *layout);
                        }
                    }
                }
                Command::ExecuteCommands { command_buffers } => {
                    for child in command_buffers {
                        self.collect_expected_layouts(child.recording, layouts, visited);
                    }
                }
                _ => {}
            }
        }
    }

    fn submit_resources(&self, recordings: &[Recording]) -> BTreeSet<ObjectId> {
        let mut used = BTreeSet::new();
        let mut visited = BTreeSet::new();
        for recording in recordings {
            self.collect_recording_resources(recording.recording, &mut used, &mut visited);
        }
        used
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
            Command::BeginRenderPass {
                framebuffer,
                attachments,
                ..
            } => {
                if attachments.is_empty() {
                    if let Some(images) = self.framebuffer_images.get(framebuffer) {
                        used.extend(images.iter().copied());
                    }
                } else {
                    for view in attachments {
                        if let Some(image) = self.image_of_view(*view) {
                            used.insert(image);
                        }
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
            Command::Barrier { image_barriers, .. } => {
                used.extend(
                    image_barriers
                        .iter()
                        .filter_map(|barrier| barrier.image)
                        .filter(|image| !image.is_none()),
                );
            }
            Command::WaitEvents { image_barriers, .. } => {
                used.extend(
                    image_barriers
                        .iter()
                        .filter_map(|barrier| barrier.image)
                        .filter(|image| !image.is_none()),
                );
            }
            Command::CopyQueryPoolResults { destination, .. } => {
                used.insert(*destination);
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
            | Command::TraceRays { .. }
            | Command::ResetQueryPool { .. }
            | Command::BeginQuery { .. }
            | Command::EndQuery { .. }
            | Command::WriteTimestamp { .. }
            | Command::SetEvent { .. }
            | Command::ResetEvent { .. } => {}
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
            self.frame_recordings = std::mem::take(&mut self.last_frame_recordings);
            self.frame_open = true;
        }
        self.boundary_taken = true;
        Some(self.build_job(queue, true, self.presented_image))
    }

    fn rotate_frame(&mut self) {
        self.last_frames = std::mem::replace(&mut self.frames, ChunkStream::new());
        self.last_referenced = std::mem::take(&mut self.referenced);
        self.last_frame_recordings = std::mem::take(&mut self.frame_recordings);
        self.frame_mark = self.frames.mark();
        self.frame_open = false;
        self.prune_recordings();
    }

    fn prune_recordings(&mut self) {
        self.retain_recordings();
    }

    fn build_job(
        &mut self,
        trigger: Option<vk::Queue>,
        flush: bool,
        presented: Option<ObjectId>,
    ) -> CaptureJob {
        let mut warnings = Vec::new();
        if flush {
            warnings.push(
                "the capture ended before the requested frame was presented; the recorded frame was written instead"
                    .to_owned(),
            );
        }
        let mut targets: BTreeSet<ObjectId> = BTreeSet::new();
        let mut visited = BTreeSet::new();
        let recordings: Vec<u32> = self.frame_recordings.iter().copied().collect();
        for recording in &recordings {
            self.collect_recording_resources(*recording, &mut targets, &mut visited);
        }
        targets.extend(self.referenced.iter().copied());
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
        if let Some(presented) = presented
            && !presented.is_none()
        {
            targets.insert(presented);
        }
        self.snapshot_job(
            targets,
            trigger,
            ContentStage::End,
            BTreeMap::new(),
            warnings,
            flush,
        )
    }

    fn snapshot_job(
        &mut self,
        targets: BTreeSet<ObjectId>,
        trigger: Option<vk::Queue>,
        stage: ContentStage,
        expected: BTreeMap<ObjectId, u32>,
        mut warnings: Vec<String>,
        flush: bool,
    ) -> CaptureJob {
        let mut grouped: BTreeMap<usize, (Vec<BufferRequest>, Vec<ImageRequest>)> = BTreeMap::new();
        for id in targets {
            match self.resources.get(&id).cloned() {
                Some(ResourceEntry::Buffer { device, size }) => {
                    if size == 0 || !self.buffer_is_bound(id) {
                        continue;
                    }
                    let Some(handle) = self.handles.get(&id).copied() else {
                        continue;
                    };
                    grouped.entry(device).or_default().0.push(BufferRequest {
                        id,
                        buffer: vk::Buffer::from_raw(handle as u64),
                        size,
                    });
                }
                Some(ResourceEntry::Image {
                    device,
                    format: vk_format,
                    pixel_format,
                    extent,
                    mip_levels,
                    array_layers,
                    samples,
                    linear,
                    layouts,
                    swapchain,
                    readable,
                }) => {
                    let Some(format) = pixel_format else {
                        warnings.push(format!(
                            "image #{id} uses a format that lampas cannot snapshot"
                        ));
                        continue;
                    };
                    if !readable {
                        warnings.push(format!(
                            "image #{id} has no transfer support on this device and was captured without content"
                        ));
                        continue;
                    }

                    if !swapchain && !self.image_is_bound(id) {
                        continue;
                    }
                    let Some(handle) = self.handles.get(&id).copied() else {
                        continue;
                    };
                    let aspects = image_aspects(format);
                    let expected_layout = expected.get(&id).copied();
                    let mut requests = Vec::new();
                    for aspect in aspects {
                        let mut source_layouts = Vec::new();
                        let mut content_layouts = Vec::new();
                        let mut restore_layouts = Vec::new();
                        for range in layouts.runs(
                            aspect_flag(aspect),
                            0,
                            REMAINING_MIP_LEVELS,
                            0,
                            REMAINING_ARRAY_LAYERS,
                        ) {
                            let initial = range.layout == UNDEFINED_LAYOUT
                                || range.layout == vk::ImageLayout::PREINITIALIZED.as_raw() as u32;
                            if !initial {
                                source_layouts.push(range);
                                content_layouts.push(range);
                                restore_layouts.push(range);
                            } else if linear {
                                let Some(expected) = expected_layout else {
                                    continue;
                                };
                                source_layouts.push(range);
                                let mut content = range;
                                content.layout = expected;
                                content_layouts.push(content);
                                let mut restore = range;
                                restore.layout = expected;
                                restore_layouts.push(restore);
                            }
                        }
                        if source_layouts.is_empty() {
                            continue;
                        }
                        requests.push((aspect, content_layouts, source_layouts, restore_layouts));
                    }
                    if requests.is_empty() {
                        continue;
                    }

                    for (aspect, layouts, source_layouts, restore_layouts) in requests {
                        grouped.entry(device).or_default().1.push(ImageRequest {
                            id,
                            image: vk::Image::from_raw(handle as u64),
                            vk_format: vk::Format::from_raw(vk_format as i32),
                            format,
                            aspect,
                            extent,
                            mip_levels,
                            array_layers,
                            samples,
                            layouts,
                            source_layouts,
                            restore_layouts,
                            subresources: self.linear_memory.get(&id).cloned(),
                        });
                    }
                }
                Some(ResourceEntry::View { .. }) | Some(ResourceEntry::Other) | None => {}
            }
        }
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
                features: device_data.features,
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
        }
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
        captured: Vec<Captured>,
        warnings: Vec<String>,
    ) {
        self.record_contents(stage, captured, warnings);
        self.finish();
    }

    pub fn complete_start(
        &mut self,
        stage: ContentStage,
        captured: Vec<Captured>,
        warnings: Vec<String>,
    ) {
        self.record_contents(stage, captured, warnings);
    }

    fn record_contents(
        &mut self,
        stage: ContentStage,
        captured: Vec<Captured>,
        warnings: Vec<String>,
    ) {
        for message in warnings {
            self.warning(message);
        }
        let mut batch = Vec::with_capacity(captured.len() * 3);
        let mut seen: BTreeSet<(ObjectId, u64)> = BTreeSet::new();
        for captured in captured {
            let resource = captured.content.resource();
            let snapshot = ContentSnapshot {
                stage,
                layouts: captured.layouts,
                content: captured.content,
            };
            let fingerprint = content_fingerprint(&snapshot.content);
            if !seen.insert((resource, fingerprint)) {
                continue;
            }
            let mut unit = Vec::with_capacity(3);
            for record in [
                Record::ContentHeader { resource, stage },
                Record::ContentSummary {
                    resource,
                    stage,
                    bytes: snapshot.byte_len(),
                },
            ] {
                let payload = record
                    .encode()
                    .expect("lampas content header encoding must succeed");
                unit.push((record.chunk_id(), payload));
            }
            let record = Record::Content(snapshot);
            let payload = record
                .encode()
                .expect("lampas content encoding must succeed");
            unit.push((record.chunk_id(), payload));
            batch.push(unit);
        }
        self.contents
            .push_batch(batch)
            .expect("lampas content stream append must succeed");
    }

    fn ensure_frame_open(&mut self) {
        if self.frame_open {
            return;
        }
        self.frame_mark = self.frames.mark();
        self.frame_index = self.present_count + 1;
        self.frame_used.clear();
        self.clock_devices.clear();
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
        self.flush_objects();
        let layouts: Vec<ImageLayout> = self
            .resources
            .iter()
            .filter_map(|(id, entry)| match entry {
                ResourceEntry::Image { layouts, .. } => {
                    let ranges = layouts.ranges();
                    (!ranges.is_empty()).then_some(ImageLayout { image: *id, ranges })
                }
                _ => None,
            })
            .collect();
        for layout in layouts {
            self.record(Record::ImageLayout(layout));
        }
        self.finished = true;
        match crate::state::detach_capture(self) {
            Ok(Some(payload)) => crate::io::submit(payload),
            Ok(None) => {}
            Err(error) => eprintln!("lampas: capture failed: {error}"),
        }
    }

    pub fn release_capture_state(&mut self) {
        self.objects = ChunkStream::new();
        self.contents = ChunkStream::new();
        self.frames = ChunkStream::new();
        self.last_frames = ChunkStream::new();
        self.recordings.clear();
        self.recorded_commands.clear();
        self.recording_children.clear();
        self.frame_recordings.clear();
        self.last_frame_recordings.clear();
        self.referenced.clear();
        self.last_referenced.clear();
        self.frame_used.clear();
        self.pending.clear();
        self.resources.clear();
        self.object_ids.clear();
        self.handles.clear();
        self.descriptor_sets.clear();
        self.descriptor_snapshot_sequences.clear();
        self.referenced_descriptor_sets.clear();
        self.framebuffer_images.clear();
        self.render_pass_final_layouts.clear();
        self.swapchains.clear();
        self.presented_image = None;
    }
}

fn content_fingerprint(content: &lampas_model::vulkan::Content) -> u64 {
    use lampas_model::vulkan::Content;
    let mut hasher = xxhash_rust::xxh3::Xxh3::new();
    match content {
        Content::Buffer { data, .. } => {
            hasher.update(&[0]);
            hasher.update(data);
        }
        Content::Image {
            format,
            extent,
            source_samples,
            samples,
            layers,
            ..
        } => {
            hasher.update(&[1]);
            hasher.update(&format.vulkan_code().to_le_bytes());
            for value in extent {
                hasher.update(&value.to_le_bytes());
            }
            hasher.update(&source_samples.to_le_bytes());
            hasher.update(&[samples.resolve_mode().map_or(0, |mode| mode.code())]);
            hasher.update(&samples.stored_samples().to_le_bytes());
            for layer in layers {
                hasher.update(&layer.mip_level.to_le_bytes());
                hasher.update(&layer.array_layer.to_le_bytes());
                hasher.update(&[layer.aspect.code()]);
                hasher.update(&layer.row_pitch.to_le_bytes());
                hasher.update(&layer.data);
            }
        }
    }
    hasher.digest()
}

fn image_aspects(format: lampas_image::PixelFormat) -> Vec<lampas_image::ImageAspect> {
    use lampas_image::ImageAspect;
    [ImageAspect::Color, ImageAspect::Depth, ImageAspect::Stencil]
        .into_iter()
        .filter(|aspect| format.aspect_bytes(*aspect).is_some())
        .collect()
}
