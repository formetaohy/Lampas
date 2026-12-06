use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ash::vk::{self, Handle};
use lampas_capture::ChunkSpool;
use lampas_core::{ObjectId, ObjectKind};
use lampas_model::Record;
use lampas_model::vulkan::layout::{
    REMAINING_ARRAY_LAYERS, REMAINING_MIP_LEVELS, UNDEFINED_LAYOUT, aspect_flag,
};
use lampas_model::vulkan::{
    Command, ContentStage, HostEvent, ImageLayout, Object, Present, Recording, RecordingBegin,
    RecordingInheritance, RenderingInheritance, SemaphoreSignal, Submission, SubresourceRange,
};

use crate::readback::{BufferRequest, CaptureJob, ImageRequest, Snapshot};
use crate::state::{CommandBufferData, Layer, RecordingBuffer, ResourceEntry};

pub enum PresentOutcome {
    Ignored,
    RecordOnly,
    Boundary(CaptureJob),
}

#[derive(Default)]
struct SnapshotGroup {
    buffers: Vec<BufferRequest>,
    images: Vec<ImageRequest>,
    resources: BTreeSet<ObjectId>,
    preferred_queue: Option<usize>,
}

impl SnapshotGroup {
    fn note_owner(&mut self, owner: crate::state::Ownership) {
        if let Some(queue) = owner.queue() {
            self.preferred_queue = Some(queue);
        }
    }
}

#[derive(Clone, Copy)]
struct Transfer {
    resource: ObjectId,
    source: Option<u32>,
    destination: Option<u32>,
}

fn family_index(value: u32) -> Option<u32> {
    (value != vk::QUEUE_FAMILY_IGNORED).then_some(value)
}

fn collect_transfer(
    resource: Option<ObjectId>,
    source: u32,
    destination: u32,
    transfers: &mut Vec<Transfer>,
) {
    let destination = family_index(destination);
    let source = family_index(source);
    if destination.is_none() && source.is_none() {
        return;
    }
    let Some(resource) = resource.filter(|resource| !resource.is_none()) else {
        return;
    };
    transfers.push(Transfer {
        resource,
        source,
        destination,
    });
}

fn elapsed_nanos(started: std::time::Instant) -> u64 {
    started.elapsed().as_nanos().min(u128::from(u64::MAX)) as u64
}

fn rendering_inheritance(p_next: *const std::ffi::c_void) -> Option<RenderingInheritance> {
    let pointer = unsafe {
        crate::ffi::chain_find::<vk::CommandBufferInheritanceRenderingInfo<'_>>(
            p_next,
            vk::StructureType::COMMAND_BUFFER_INHERITANCE_RENDERING_INFO.as_raw(),
        )
    }?;
    let info = unsafe { &*pointer };
    let color_formats = if info.p_color_attachment_formats.is_null() {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_color_attachment_formats,
                info.color_attachment_count as usize,
            )
        }
        .iter()
        .map(|format| format.as_raw() as u32)
        .collect()
    };
    Some(RenderingInheritance {
        flags: info.flags.as_raw(),
        view_mask: info.view_mask,
        color_formats,
        depth_format: info.depth_attachment_format.as_raw() as u32,
        stencil_format: info.stencil_attachment_format.as_raw() as u32,
        rasterization_samples: info.rasterization_samples.as_raw(),
    })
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
        queue_handle: usize,
        family: Option<u32>,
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
        crate::state::attach_command_buffer(command_buffer, next);
        self.command_buffers.insert(
            command_buffer.as_raw() as usize,
            CommandBufferData {
                id,
                recording: 0,
                level,
                pool,
                descriptor_buffers: Vec::new(),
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
                    query_flags: inheritance.query_flags.as_raw(),
                    pipeline_statistics: inheritance.pipeline_statistics.as_raw(),
                    rendering: rendering_inheritance(inheritance.p_next),
                }
            }),
        });
        let begin = begin.unwrap_or_default();
        self.recordings.insert(
            recording,
            RecordingBuffer {
                recording,
                id,
                level,
                begin,
                commands: Vec::new(),
                submitted: false,
            },
        );
        if let Some(data) = self.command_buffers.get_mut(&handle) {
            data.recording = recording;
            data.descriptor_buffers.clear();
        }
    }

    pub fn set_descriptor_buffers(
        &mut self,
        command_buffer: vk::CommandBuffer,
        buffers: Vec<lampas_model::vulkan::DescriptorBufferBinding>,
    ) {
        if let Some(data) = self
            .command_buffers
            .get_mut(&(command_buffer.as_raw() as usize))
        {
            data.descriptor_buffers = buffers;
        }
    }

    pub fn command_buffer_descriptor_buffers(
        &self,
        command_buffer: vk::CommandBuffer,
    ) -> Vec<lampas_model::vulkan::DescriptorBufferBinding> {
        self.command_buffers
            .get(&(command_buffer.as_raw() as usize))
            .map(|data| data.descriptor_buffers.clone())
            .unwrap_or_default()
    }

    pub fn pipeline_layout_sets(&self, layout: ObjectId) -> Vec<ObjectId> {
        match self.pending.get(&layout).map(|entry| &entry.object) {
            Some(Object::PipelineLayout(layout)) => layout.set_layouts.clone(),
            _ => Vec::new(),
        }
    }

    pub fn reset_recording(&mut self, command_buffer: vk::CommandBuffer) {
        if let Some(data) = self
            .command_buffers
            .get_mut(&(command_buffer.as_raw() as usize))
        {
            data.recording = 0;
            data.descriptor_buffers.clear();
        }
    }

    pub fn free_command_buffer(&mut self, command_buffer: vk::CommandBuffer) {
        crate::state::detach_command_buffer(command_buffer);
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
        let started = std::time::Instant::now();
        self.record_command_inner(command_buffer, command);
        self.overhead.record_commands = self.overhead.record_commands.saturating_add(1);
        self.overhead.record_nanos = self
            .overhead
            .record_nanos
            .saturating_add(elapsed_nanos(started));
    }

    fn record_command_inner(&mut self, command_buffer: vk::CommandBuffer, command: Command) {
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
        let Some(buffer) = self.recordings.get_mut(&recording) else {
            self.warning(format!(
                "capture recorded a command on recording {recording}, which the capture no longer holds"
            ));
            return;
        };
        if buffer.submitted {
            self.warning(
                "capture recorded a command on a command buffer that was already submitted"
                    .to_owned(),
            );
            return;
        }
        buffer.commands.push(command);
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
            Command::SetDescriptorBufferOffsets { sets, .. } => {
                let referenced = self
                    .referenced_descriptor_buffers
                    .entry(recording)
                    .or_default();
                referenced.extend(
                    sets.iter()
                        .filter(|set| !set.buffer.is_none())
                        .map(|set| (set.buffer, set.offset, set.layout)),
                );
            }
            Command::ExecuteCommands { command_buffers } => {
                let children = self.recording_children.entry(recording).or_default();
                children.extend(command_buffers.iter().map(|child| child.recording));
            }
            _ => {}
        }
    }

    fn push_into(stream: &mut ChunkSpool, record: Record, failure: &str) {
        let payload = record.encode().expect(failure);
        stream
            .push(record.chunk_id(), record.category(), &payload)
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

    pub fn record_host_event(&mut self, event: ObjectId, set: bool) {
        if !self.capturing() || self.boundary_taken {
            return;
        }
        self.ensure_frame_open();
        self.referenced.insert(event);
        let sequence = self.next_sequence();
        self.extend_frame_stream(Record::HostEvent(HostEvent {
            sequence,
            event,
            set,
        }));
    }

    fn commit_submit(&mut self, recordings: &[Recording], family: Option<u32>, queue: usize) {
        let mut visited = BTreeSet::new();
        let mut updates = Vec::new();
        let mut transfers = Vec::new();
        let mut render_passes = Vec::new();
        for recording in recordings {
            self.collect_recording_updates(
                recording.recording,
                &mut visited,
                &mut updates,
                &mut transfers,
                &mut render_passes,
            );
        }
        for (image, range, layout) in updates {
            self.set_image_layouts(image, &range, layout);
        }
        self.claim_ownership(recordings, family, queue);
        for transfer in transfers {
            self.apply_transfer(transfer, family, queue);
        }
    }

    fn claim_ownership(&mut self, recordings: &[Recording], family: Option<u32>, queue: usize) {
        let Some(family) = family else {
            return;
        };
        for id in self.submit_resources(recordings) {
            let Some(current) = self.ownership_entry(id) else {
                continue;
            };
            self.set_owner(id, current.claimed(family, queue));
        }
    }

    fn apply_transfer(&mut self, transfer: Transfer, family: Option<u32>, queue: usize) {
        let (device, current) = match self.resources.get(&transfer.resource) {
            Some(ResourceEntry::Buffer { device, owner, .. })
            | Some(ResourceEntry::Image { device, owner, .. }) => (*device, *owner),
            _ => return,
        };
        let destination = match transfer.destination {
            Some(destination) if self.family_flags(device, destination).is_some() => destination,
            _ => {
                self.set_owner(transfer.resource, crate::state::Ownership::Unused);
                return;
            }
        };
        let source = transfer.source.filter(|source| {
            *source != destination && self.family_flags(device, *source).is_some()
        });
        let owner = match source {
            Some(source) if family != Some(destination) => {
                current.released(destination, source, queue)
            }
            _ => current.acquired(destination, queue),
        };
        self.set_owner(transfer.resource, owner);
    }

    fn set_owner(&mut self, id: ObjectId, ownership: crate::state::Ownership) {
        match self.resources.get_mut(&id) {
            Some(ResourceEntry::Buffer { owner, .. })
            | Some(ResourceEntry::Image { owner, .. }) => *owner = ownership,
            _ => {}
        }
    }

    fn ownership_entry(&self, id: ObjectId) -> Option<crate::state::Ownership> {
        match self.resources.get(&id)? {
            ResourceEntry::Buffer { owner, .. } | ResourceEntry::Image { owner, .. } => {
                Some(*owner)
            }
            _ => None,
        }
    }

    fn ownership(&self, id: ObjectId) -> crate::state::Ownership {
        match self.resources.get(&id) {
            Some(ResourceEntry::Buffer { owner, .. })
            | Some(ResourceEntry::Image { owner, .. }) => *owner,
            _ => crate::state::Ownership::Unused,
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
        self.dirty_queues.insert(queue.as_raw() as usize);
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
            self.acceleration_inputs(&mut targets);
            targets
        });
        self.snapshot_descriptors_for(&recordings);
        let descriptor_sequence = self.snapshot_descriptor_buffers_for(&recordings);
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
        let family = self.queue_data(queue).map(|data| data.info.family);
        let job = snapshot_targets
            .filter(|targets| !targets.is_empty())
            .map(|targets| {
                self.snapshot_job(targets, Some(queue), ContentStage::Start, Vec::new(), false)
            });
        SubmitPlan::Reserved {
            sequences,
            queue: queue_id,
            queue_handle: queue.as_raw() as usize,
            family,
            descriptor_sequence,
            job,
        }
    }

    pub fn record_submit(&mut self, plan: &mut SubmitPlan, submits: Vec<SubmitCapture>) {
        let SubmitPlan::Reserved {
            sequences,
            queue,
            queue_handle,
            family,
            descriptor_sequence,
            ..
        } = plan
        else {
            return;
        };
        if self.finished {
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
        self.commit_submit(&recordings, *family, *queue_handle);
        for recording in &recordings {
            if let Some(buffer) = self.recordings.get_mut(&recording.recording) {
                buffer.submitted = true;
            }
        }
    }

    fn collect_recording_updates(
        &self,
        recording: u32,
        visited: &mut BTreeSet<u32>,
        updates: &mut Vec<(ObjectId, SubresourceRange, u32)>,
        transfers: &mut Vec<Transfer>,
        render_passes: &mut Vec<(ObjectId, ObjectId, Vec<ObjectId>)>,
    ) {
        if !visited.insert(recording) {
            return;
        }
        let Some(commands) = self
            .recordings
            .get(&recording)
            .map(|buffer| &buffer.commands)
        else {
            return;
        };
        for command in commands {
            match command {
                Command::Barrier {
                    image_barriers,
                    buffer_barriers,
                    ..
                } => {
                    for barrier in image_barriers {
                        if let Some(image) = barrier.image {
                            updates.push((image, barrier.range, barrier.new_layout));
                        }
                        collect_transfer(
                            barrier.image,
                            barrier.source_queue_family,
                            barrier.destination_queue_family,
                            transfers,
                        );
                    }
                    for barrier in buffer_barriers {
                        collect_transfer(
                            barrier.buffer,
                            barrier.source_queue_family,
                            barrier.destination_queue_family,
                            transfers,
                        );
                    }
                }
                Command::BeginRenderPass {
                    framebuffer,
                    render_pass,
                    attachments,
                    ..
                } => {
                    let views = self.framebuffer_views(*framebuffer, attachments);
                    if let Some(pass) = self.render_pass(*render_pass) {
                        for (index, view) in views.iter().enumerate() {
                            let Some(attachment) = pass.attachments.get(index) else {
                                continue;
                            };
                            if let Some((image, range)) = self.view_range(*view) {
                                updates.push((image, range, attachment.initial_layout));
                            }
                        }
                    }
                    render_passes.push((*framebuffer, *render_pass, attachments.clone()));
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
                                updates.push((*image, *range, *layout));
                            }
                        }
                    }
                }
                Command::ExecuteCommands { command_buffers } => {
                    for child in command_buffers {
                        self.collect_recording_updates(
                            child.recording,
                            visited,
                            updates,
                            transfers,
                            render_passes,
                        );
                    }
                }
                Command::WaitEvents { dependencies, .. } => {
                    for dependency in dependencies {
                        for barrier in &dependency.image_barriers {
                            if let Some(image) = barrier.image {
                                updates.push((image, barrier.range, barrier.new_layout));
                            }
                            collect_transfer(
                                barrier.image,
                                barrier.source_queue_family,
                                barrier.destination_queue_family,
                                transfers,
                            );
                        }
                        for barrier in &dependency.buffer_barriers {
                            collect_transfer(
                                barrier.buffer,
                                barrier.source_queue_family,
                                barrier.destination_queue_family,
                                transfers,
                            );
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
                        if let Some((image, range)) = self.view_range(attachment.view) {
                            updates.push((image, range, attachment.layout));
                        }
                        if let Some(resolve) = attachment.resolve_view
                            && let Some((image, range)) = self.view_range(resolve)
                        {
                            let layout = if attachment.resolve_layout != 0 {
                                attachment.resolve_layout
                            } else {
                                attachment.layout
                            };
                            updates.push((image, range, layout));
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
                | Command::DrawMeshTasksNv { .. }
                | Command::DrawMeshTasksIndirect { .. }
                | Command::DrawMeshTasksIndirectCount { .. }
                | Command::DispatchBase { .. }
                | Command::TraceRays { .. }
                | Command::TraceRaysIndirect { .. }
                | Command::PushDescriptorSet { .. }
                | Command::ResetQueryPool { .. }
                | Command::BeginQuery { .. }
                | Command::EndQuery { .. }
                | Command::WriteTimestamp { .. }
                | Command::CopyQueryPoolResults { .. }
                | Command::SetEvent { .. }
                | Command::ResetEvent { .. }
                | Command::ConditionalRenderingBegin { .. }
                | Command::ConditionalRenderingEnd
                | Command::DrawMulti { .. }
                | Command::DrawMultiIndexed { .. }
                | Command::BuildAccelerationStructures { .. }
                | Command::CopyAccelerationStructure { .. }
                | Command::WriteBufferMarker { .. }
                | Command::BindDescriptorBuffers { .. }
                | Command::SetDescriptorBufferOffsets { .. } => {}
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
        let Some(commands) = self
            .recordings
            .get(&recording)
            .map(|buffer| &buffer.commands)
        else {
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
            Command::BindDescriptorBuffers { buffers } => {
                used.extend(
                    buffers
                        .iter()
                        .filter(|binding| !binding.buffer.is_none())
                        .map(|binding| binding.buffer),
                );
            }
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
            Command::SetDescriptorBufferOffsets { sets, .. } => {
                for set in sets {
                    if !set.buffer.is_none() {
                        used.insert(set.buffer);
                    }
                    if let Ok(resolved) =
                        self.resolve_descriptor_buffer_set(set.buffer, set.offset, set.layout)
                    {
                        self.collect_binding_resources(&resolved.bindings, used);
                    }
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
            Command::WaitEvents { dependencies, .. } => {
                for dependency in dependencies {
                    used.extend(
                        dependency
                            .image_barriers
                            .iter()
                            .filter_map(|barrier| barrier.image)
                            .filter(|image| !image.is_none()),
                    );
                }
            }
            Command::CopyQueryPoolResults { destination, .. } => {
                used.insert(*destination);
            }
            Command::ConditionalRenderingBegin { buffer, .. } => {
                used.insert(*buffer);
            }
            Command::ExecuteCommands { command_buffers } => {
                for recording in command_buffers {
                    self.collect_recording_resources(recording.recording, used, visited);
                }
            }
            Command::TraceRays {
                raygen,
                miss,
                hit,
                callable,
                ..
            } => {
                for region in [raygen, miss, hit, callable] {
                    if !region.buffer.is_none() {
                        used.insert(region.buffer);
                    }
                }
            }
            Command::TraceRaysIndirect {
                raygen,
                miss,
                hit,
                callable,
                dispatch,
            } => {
                for region in [raygen, miss, hit, callable] {
                    if !region.buffer.is_none() {
                        used.insert(region.buffer);
                    }
                }
                if !dispatch.buffer.is_none() {
                    used.insert(dispatch.buffer);
                }
            }
            Command::BuildAccelerationStructures { builds } => {
                for build in builds {
                    if !build.destination.is_none() {
                        used.insert(build.destination);
                    }
                    if let Some(source) = build.source.filter(|source| !source.is_none()) {
                        used.insert(source);
                    }
                    for geometry in &build.geometries {
                        collect_geometry_resources(geometry, used);
                    }
                }
            }
            Command::CopyAccelerationStructure {
                source,
                destination,
                ..
            } => {
                used.insert(*source);
                used.insert(*destination);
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
            | Command::DrawMeshTasksNv { .. }
            | Command::DispatchBase { .. }
            | Command::ResetQueryPool { .. }
            | Command::BeginQuery { .. }
            | Command::EndQuery { .. }
            | Command::WriteTimestamp { .. }
            | Command::SetEvent { .. }
            | Command::ResetEvent { .. }
            | Command::ConditionalRenderingEnd
            | Command::DrawMulti { .. }
            | Command::DrawMultiIndexed { .. } => {}
            Command::WriteBufferMarker { buffer, .. } => {
                used.insert(*buffer);
            }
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
                lampas_model::vulkan::DescriptorContent::TexelBuffer { view } => {
                    if let Some(buffer) = self.buffer_of_view(*view) {
                        used.insert(buffer);
                    }
                }
                lampas_model::vulkan::DescriptorContent::TexelBufferRange { buffer, .. } => {
                    used.insert(*buffer);
                }
                lampas_model::vulkan::DescriptorContent::AccelerationStructure {
                    acceleration_structure,
                } => {
                    used.insert(*acceleration_structure);
                }
                lampas_model::vulkan::DescriptorContent::InlineUniform { .. }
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
            self.frames = std::mem::replace(&mut self.last_frames, self.frames.fork());
            self.referenced = std::mem::take(&mut self.last_referenced);
            self.frame_recordings = std::mem::take(&mut self.last_frame_recordings);
            self.frame_open = true;
        }
        self.boundary_taken = true;
        Some(self.build_job(queue, true, self.presented_image))
    }

    fn rotate_frame(&mut self) {
        self.last_frames = std::mem::replace(&mut self.frames, self.last_frames.fork());
        self.last_referenced = std::mem::take(&mut self.referenced);
        self.last_frame_recordings = std::mem::take(&mut self.frame_recordings);
        self.last_submitted_recordings = std::mem::take(&mut self.submitted_recordings);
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
                        lampas_model::vulkan::DescriptorContent::Image { view, .. } => {
                            if let Some(image) = self.image_of_view(*view) {
                                targets.insert(image);
                            }
                        }
                        lampas_model::vulkan::DescriptorContent::TexelBuffer { view } => {
                            if let Some(buffer) = self.buffer_of_view(*view) {
                                targets.insert(buffer);
                            }
                        }
                        lampas_model::vulkan::DescriptorContent::TexelBufferRange {
                            buffer,
                            ..
                        } => {
                            targets.insert(*buffer);
                        }
                        lampas_model::vulkan::DescriptorContent::AccelerationStructure {
                            ..
                        }
                        | lampas_model::vulkan::DescriptorContent::InlineUniform { .. }
                        | lampas_model::vulkan::DescriptorContent::Unused => {}
                    }
                }
            }
        }
        if let Some(presented) = presented
            && !presented.is_none()
        {
            targets.insert(presented);
        }
        self.snapshot_job(targets, trigger, ContentStage::End, warnings, flush)
    }

    fn snapshot_job(
        &mut self,
        targets: BTreeSet<ObjectId>,
        trigger: Option<vk::Queue>,
        stage: ContentStage,
        mut warnings: Vec<String>,
        flush: bool,
    ) -> CaptureJob {
        let mut grouped: BTreeMap<(usize, Option<u32>), SnapshotGroup> = BTreeMap::new();
        let mut skipped_presented = false;
        for id in targets {
            let owner = self.ownership(id);
            let family = owner.family();
            let released_from = owner.released_from();
            match self.resources.get(&id).cloned() {
                Some(ResourceEntry::Buffer {
                    device,
                    size,
                    readable,
                    ..
                }) => {
                    if size == 0 || !self.buffer_is_bound(id) {
                        continue;
                    }
                    if !readable {
                        warnings.push(format!(
                            "buffer #{id} has no transfer support on this device and was captured without content"
                        ));
                        continue;
                    }
                    let Some(handle) = self.handles.get(&id).copied() else {
                        continue;
                    };
                    let group = grouped.entry((device, family)).or_default();
                    group.note_owner(owner);
                    group.resources.insert(id);
                    group.buffers.push(BufferRequest {
                        id,
                        buffer: vk::Buffer::from_raw(handle as u64),
                        size,
                        acquire_from: released_from,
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
                    layouts,
                    swapchain,
                    readable,
                    ..
                }) => {
                    if swapchain && stage == ContentStage::Start {
                        skipped_presented = true;
                        continue;
                    }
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
                    let host_memory = (aspects.len() == 1 && !format.is_compressed())
                        .then(|| self.host_memory_of_image(id))
                        .flatten();
                    let mut requests = Vec::new();
                    for (aspect, layout) in aspects {
                        let mut device = Vec::new();
                        let mut host = Vec::new();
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
                                device.push(range);
                            } else if range.layout == UNDEFINED_LAYOUT {
                                continue;
                            } else if host_memory.is_some() {
                                host.push(range);
                            } else {
                                warnings.push(format!(
                                    "image #{id} holds host written content that lampas can only read from host visible linear memory, so it was captured without content"
                                ));
                            }
                        }
                        if device.is_empty() && host.is_empty() {
                            continue;
                        }
                        requests.push((aspect, layout, device, host));
                    }
                    if requests.is_empty() {
                        continue;
                    }
                    let group = grouped.entry((device, family)).or_default();
                    group.note_owner(owner);
                    group.resources.insert(id);
                    for (aspect, layout, ranges, host) in requests {
                        group.images.push(ImageRequest {
                            id,
                            image: vk::Image::from_raw(handle as u64),
                            vk_format: vk::Format::from_raw(vk_format as i32),
                            format,
                            aspect,
                            layout,
                            extent,
                            mip_levels,
                            array_layers,
                            samples,
                            device: ranges,
                            host,
                            memory: host_memory,
                            subresources: self.linear_memory.get(&id).cloned(),
                            acquire_from: released_from,
                        });
                    }
                }
                Some(ResourceEntry::View { .. })
                | Some(ResourceEntry::BufferView { .. })
                | Some(ResourceEntry::Other)
                | None => {}
            }
        }
        let mut snapshots = Vec::new();
        for ((device_handle, owner), group) in grouped {
            let buffers = group.buffers;
            let images = group.images;
            if buffers.is_empty() && images.is_empty() {
                continue;
            }
            let Some((queue, family)) =
                self.readback_queue(device_handle, owner, group.preferred_queue, trigger)
            else {
                warnings.push(match owner {
                    Some(family) => format!(
                        "{} resource(s) on vk device 0x{device_handle:x} are owned by queue family {family} but lampas found no queue in that family, so they were captured without content",
                        group.resources.len()
                    ),
                    None => format!(
                        "no queue was available to snapshot the content of vk device 0x{device_handle:x}"
                    ),
                });
                continue;
            };
            let Some(device_data) = self.devices.get(&device_handle) else {
                continue;
            };
            let graphics = self.family_graphics(device_handle, family);
            snapshots.push(Snapshot {
                spool: self.spool.clone(),
                device: vk::Device::from_raw(device_handle as u64),
                next: Arc::clone(&device_data.next),
                instance: device_data.instance,
                physical_device: device_data.physical_device,
                queue,
                family,
                graphics,
                set_device_loader_data: device_data.set_device_loader_data,
                features: device_data.features,
                ash: Arc::clone(&device_data.ash),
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
                if !skipped_presented {
                    warnings.push(
                        "the captured frame starts with no resource content that needs restoring"
                            .to_owned(),
                    );
                }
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

    fn readback_queue(
        &self,
        device: usize,
        owner: Option<u32>,
        preferred: Option<usize>,
        trigger: Option<vk::Queue>,
    ) -> Option<(vk::Queue, u32)> {
        let Some(owner) = owner else {
            return self.queue_for_device(device, trigger);
        };
        let handle = preferred
            .filter(|handle| {
                self.queues
                    .get(handle)
                    .is_some_and(|data| data.device == device && data.info.family == owner)
            })
            .or_else(|| {
                self.queues
                    .iter()
                    .find(|(_, data)| data.device == device && data.info.family == owner)
                    .map(|(handle, _)| *handle)
            })?;
        Some((vk::Queue::from_raw(handle as u64), owner))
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
            .filter(|(_, data)| data.device == device)
            .max_by_key(|(_, data)| u8::from(self.family_graphics(device, data.info.family)))
            .map(|(handle, data)| (vk::Queue::from_raw(*handle as u64), data.info.family))
    }

    fn family_flags(&self, device: usize, family: u32) -> Option<u32> {
        let physical = self.devices.get(&device)?.physical_device;
        self.physical_device_data(physical)?
            .queue_families
            .iter()
            .find(|candidate| candidate.index == family)
            .map(|candidate| candidate.flags)
    }

    fn family_graphics(&self, device: usize, family: u32) -> bool {
        self.family_flags(device, family)
            .is_some_and(|flags| flags & vk::QueueFlags::GRAPHICS.as_raw() != 0)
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

    pub fn complete(&mut self) {
        self.finish();
    }

    fn record_acceleration_prestate(&mut self) {
        let mut structures: Vec<ObjectId> = self
            .acceleration_builds
            .keys()
            .copied()
            .filter(|structure| self.pending.contains_key(structure))
            .collect();
        structures.sort();
        for structure in structures {
            let Some(first) = self
                .acceleration_builds
                .get(&structure)
                .and_then(|chain| chain.first())
            else {
                continue;
            };
            if first.mode == vk::BuildAccelerationStructureModeKHR::UPDATE.as_raw() as u32 {
                self.blocker(format!(
                    "acceleration structure #{structure} was only ever updated before the captured frame and the capture holds no build to reconstruct it from"
                ));
                continue;
            }
            let builds = self
                .acceleration_builds
                .get(&structure)
                .cloned()
                .unwrap_or_default();
            self.record(Record::AccelerationStructureBuilds { structure, builds });
        }
    }

    fn ensure_frame_open(&mut self) {
        if self.frame_open {
            return;
        }
        self.frame_index = self.present_count + 1;
        self.frame_used.clear();
        self.clock_devices.clear();
        self.descriptor_snapshot_sequences.clear();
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
        self.join_content();
        self.release_readback();
        if self.frame_open {
            self.extend_frame_stream(Record::FrameEnd(self.frame_index));
        }
        self.record_acceleration_prestate();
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
        let overhead = lampas_model::vulkan::CaptureOverhead {
            session_nanos: self.session_nanos(),
            ..self.overhead
        };
        self.record(Record::CaptureOverhead(overhead));
        self.finished = true;
        match crate::state::detach_capture(self) {
            Ok(Some(payload)) => crate::io::write_reported(payload),
            Ok(None) => {}
            Err(error) => eprintln!("w capture failed: {error}"),
        }
    }

    pub fn release_capture_state(&mut self) {
        self.objects = self.objects.fork();
        self.contents = self.contents.fork();
        self.frames = self.frames.fork();
        self.last_frames = self.last_frames.fork();
        self.recordings.clear();
        self.recording_children.clear();
        self.frame_recordings.clear();
        self.last_frame_recordings.clear();
        self.submitted_recordings.clear();
        self.last_submitted_recordings.clear();
        self.referenced.clear();
        self.last_referenced.clear();
        self.frame_used.clear();
        self.pending.clear();
        self.resources.clear();
        self.object_ids.clear();
        self.handles.clear();
        self.buffer_addresses.clear();
        self.buffer_address_of_handle.clear();
        self.descriptor_sets.clear();
        self.descriptor_snapshot_sequences.clear();
        self.referenced_descriptor_sets.clear();
        self.descriptor_writes.clear();
        self.descriptor_buffer_sequences.clear();
        self.referenced_descriptor_buffers.clear();
        self.mapping_starts.clear();
        self.acceleration_structures.clear();
        self.framebuffer_images.clear();
        self.render_pass_final_layouts.clear();
        self.swapchains.clear();
        self.presented_image = None;
        self.discarded.clear();
        self.dirty_queues.clear();
        self.memory_maps.clear();
        self.memory_map_counts.clear();
        self.content_sequence = 0;
    }
}

pub(crate) fn collect_geometry_resources(
    geometry: &lampas_model::vulkan::BuildGeometry,
    used: &mut BTreeSet<ObjectId>,
) {
    use lampas_model::vulkan::BuildGeometry;
    match geometry {
        BuildGeometry::Triangles {
            vertex,
            index,
            transform,
            ..
        } => {
            for slice in [Some(*vertex), *index, *transform].into_iter().flatten() {
                if !slice.buffer.is_none() {
                    used.insert(slice.buffer);
                }
            }
        }
        BuildGeometry::Aabbs { aabbs, .. } => {
            if !aabbs.buffer.is_none() {
                used.insert(aabbs.buffer);
            }
        }
        BuildGeometry::Instances { instances, .. } => {
            if !instances.buffer.is_none() {
                used.insert(instances.buffer);
            }
        }
    }
}

fn image_aspects(
    format: lampas_image::PixelFormat,
) -> Vec<(lampas_image::ImageAspect, lampas_image::AspectLayout)> {
    lampas_image::ImageAspect::ALL
        .into_iter()
        .filter_map(|aspect| format.aspect_layout(aspect).map(|layout| (aspect, layout)))
        .collect()
}
