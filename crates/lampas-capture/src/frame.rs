use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex};

use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_format::ChunkSpool;
use lampas_model::Record;
use lampas_model::vulkan::layout::{
    ASPECT_STENCIL, REMAINING_ARRAY_LAYERS, REMAINING_MIP_LEVELS, UNDEFINED_LAYOUT, aspect_flag,
};
use lampas_model::vulkan::{
    Command, ContentStage, HostEvent, ImageLayout, Object, Present, Recording, RecordingBegin,
    RecordingInheritance, RenderingInheritance, SemaphoreSignal, Submission, SubmissionKind,
    SubresourceRange,
};

use crate::readback::{BufferRequest, CaptureJob, ImageRequest, Snapshot};
use crate::state::{
    AttachmentLayouts, ColorState, CommandBufferData, Layer, RecordingBuffer, RecordingUpdate,
    ResourceEntry, tables,
};

pub enum PresentOutcome {
    Ignored,
    RecordOnly,
    Snapshot(CaptureJob),
    Boundary(CaptureJob),
}

#[derive(Default)]
struct SnapshotGroup {
    buffers: Vec<BufferRequest>,
    images: Vec<ImageRequest>,
    sparse: BTreeSet<ObjectId>,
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

fn group_sparse(
    grouped: &mut BTreeMap<(usize, Option<u32>), SnapshotGroup>,
    device: usize,
    family: Option<u32>,
    owner: crate::state::Ownership,
    id: ObjectId,
) {
    let group = grouped.entry((device, family)).or_default();
    group.note_owner(owner);
    group.resources.insert(id);
    group.sparse.insert(id);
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
    pub kind: SubmissionKind,
}

pub struct SubmitReserve {
    pub sequences: Vec<u64>,
    pub queue: u32,
    pub queue_handle: usize,
    pub family: Option<u32>,
    pub descriptor_sequence: u64,
    pub resources: BTreeSet<ObjectId>,
    pub targets: BTreeSet<ObjectId>,
    pub batch: BTreeSet<u32>,
    pub journal_writes: Vec<(lampas_core::ObjectId, u64, u64)>,
    pub job: Option<CaptureJob>,
}

pub enum SubmitPlan {
    Absent,
    Reserved(Box<SubmitReserve>),
}

impl SubmitPlan {
    pub fn sequences(&self) -> &[u64] {
        match self {
            Self::Absent => &[],
            Self::Reserved(reserve) => &reserve.sequences,
        }
    }

    pub fn take_job(&mut self) -> Option<CaptureJob> {
        match self {
            Self::Absent => None,
            Self::Reserved(reserve) => reserve.job.take(),
        }
    }

    fn take_resources(&mut self) -> BTreeSet<ObjectId> {
        match self {
            Self::Absent => BTreeSet::new(),
            Self::Reserved(reserve) => std::mem::take(&mut reserve.resources),
        }
    }
}

pub fn register_command_buffer_shared(
    command_buffer: vk::CommandBuffer,
    id: ObjectId,
    level: u32,
    pool: usize,
    next: Arc<crate::ffi::DeviceNext>,
) {
    tables()
        .command_buffers
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .insert(
            command_buffer.as_raw() as usize,
            CommandBufferData {
                id,
                recording: 0,
                level,
                pool,
                descriptor_buffers: Vec::new(),
                entry: None,
                next,
            },
        );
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
        tables()
            .command_buffers
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                command_buffer.as_raw() as usize,
                CommandBufferData {
                    id,
                    recording: 0,
                    level,
                    pool,
                    descriptor_buffers: Vec::new(),
                    entry: None,
                    next,
                },
            );
    }

    pub fn pipeline_layout_sets(&self, layout: ObjectId) -> Vec<ObjectId> {
        crate::state::pipeline_layout_sets(layout)
    }

    pub fn record_command(&mut self, command_buffer: vk::CommandBuffer, command: Command) {
        record_command(command_buffer, command);
    }

    fn push_into(stream: &mut ChunkSpool, record: Record, failure: &str) {
        let payload = record.encode().expect(failure);
        stream
            .push(record.chunk_id(), record.category(), &payload)
            .expect("lampas capture stream append must succeed");
    }

    pub(crate) fn next_sequence(&mut self) -> u64 {
        self.sequence += 1;
        self.sequence
    }

    fn capture_first(&self) -> u32 {
        self.request
            .as_ref()
            .map(|request| request.first_frame)
            .unwrap_or(1)
    }

    fn capture_last(&self) -> u32 {
        self.request
            .as_ref()
            .map(|request| request.last_frame)
            .unwrap_or(1)
    }

    pub(crate) fn captures_frame(&self) -> bool {
        self.frame_index >= self.capture_first() && self.frame_index <= self.capture_last()
    }

    fn range_started(&self) -> bool {
        self.frame_index >= self.capture_first()
    }

    pub fn record_host_event(&mut self, event: ObjectId, set: bool) {
        if !self.capturing() || self.boundary_taken {
            return;
        }
        self.ensure_frame_open();
        tables().referenced.insert(event);
        let sequence = self.next_sequence();
        self.extend_frame_stream(Record::HostEvent(HostEvent {
            sequence,
            frame_index: self.frame_index,
            kind: lampas_model::vulkan::HostEventKind::Event { event, set },
        }));
    }

    pub fn record_host_wait(&mut self, kind: lampas_model::vulkan::HostEventKind) {
        match &kind {
            lampas_model::vulkan::HostEventKind::FenceWait { fences, all } => {
                if *all || fences.len() == 1 {
                    for fence in fences {
                        crate::journal::retire_fence(*fence);
                    }
                }
            }
            lampas_model::vulkan::HostEventKind::SemaphoreWait { semaphores } => {
                for (semaphore, value) in semaphores {
                    crate::journal::retire_signal(*semaphore, *value);
                }
            }
            lampas_model::vulkan::HostEventKind::QueueIdle { queue } => {
                crate::journal::retire_queue(*queue);
            }
            lampas_model::vulkan::HostEventKind::Event { .. } => {}
        }
        if !self.capturing() || self.boundary_taken {
            return;
        }
        self.ensure_frame_open();
        let sequence = self.next_sequence();
        self.extend_frame_stream(Record::HostEvent(HostEvent {
            sequence,
            frame_index: self.frame_index,
            kind,
        }));
    }

    pub fn record_query_pool_reset(&mut self, pool: ObjectId, first: u32, count: u32) {
        if !self.capturing() || self.boundary_taken {
            return;
        }
        self.ensure_frame_open();
        self.frame.insert_host(pool);
        let end = first.saturating_add(count);
        if let Some(indices) = self.frame_queries.get_mut(&pool) {
            indices.retain(|index| *index < first || *index >= end);
        }
        self.frame_queries.retain(|_, indices| !indices.is_empty());
        let sequence = self.next_sequence();
        self.extend_frame_stream(Record::QueryPoolReset(
            lampas_model::vulkan::QueryPoolReset {
                sequence,
                pool,
                frame_index: self.frame_index,
                first,
                count,
            },
        ));
    }

    fn commit_submit(
        &mut self,
        recordings: &BTreeSet<u32>,
        resources: &BTreeSet<ObjectId>,
        family: Option<u32>,
        queue: usize,
    ) {
        let mut visited = BTreeSet::new();
        let mut updates = Vec::new();
        let mut transfer_raws = Vec::new();
        for recording in recordings {
            crate::scan::collect_recording_updates(
                *recording,
                &mut visited,
                &mut updates,
                &mut transfer_raws,
            );
        }
        for (image, range, layout) in updates {
            self.set_image_layouts(image, &range, layout);
        }
        self.claim_ownership(resources, family, queue);
        for (resource, source, destination) in transfer_raws {
            self.apply_transfer(
                Transfer {
                    resource,
                    source,
                    destination,
                },
                family,
                queue,
            );
        }
    }

    fn claim_ownership(
        &mut self,
        resources: &BTreeSet<ObjectId>,
        family: Option<u32>,
        queue: usize,
    ) {
        let Some(family) = family else {
            return;
        };
        for id in resources {
            let Some(current) = self.ownership_entry(*id) else {
                continue;
            };
            self.set_owner(*id, current.claimed(family, queue));
        }
    }

    fn apply_transfer(&mut self, transfer: Transfer, family: Option<u32>, queue: usize) {
        let (device, current) = match tables().resources_read().get(&transfer.resource) {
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
        match tables().resources_write().get_mut(&id) {
            Some(ResourceEntry::Buffer { owner, .. })
            | Some(ResourceEntry::Image { owner, .. }) => *owner = ownership,
            _ => {}
        }
    }

    fn ownership_entry(&self, id: ObjectId) -> Option<crate::state::Ownership> {
        match tables().resources_read().get(&id)? {
            ResourceEntry::Buffer { owner, .. } | ResourceEntry::Image { owner, .. } => {
                Some(*owner)
            }
            _ => None,
        }
    }

    fn ownership(&self, id: ObjectId) -> crate::state::Ownership {
        match tables().resources_read().get(&id) {
            Some(ResourceEntry::Buffer { owner, .. })
            | Some(ResourceEntry::Image { owner, .. }) => *owner,
            _ => crate::state::Ownership::Unused,
        }
    }

    pub fn begin_present(
        &mut self,
        present: &Present,
        queue: vk::Queue,
        host_copies: Vec<crate::scan::HostCopy>,
    ) -> PresentOutcome {
        if !self.capturing() || self.boundary_taken {
            return PresentOutcome::Ignored;
        }
        self.ensure_frame_open();
        self.seed_sparse_binds(queue);
        for entry in &present.swapchains {
            self.frame.insert_host(entry.image);
        }
        let watched: BTreeSet<ObjectId> = self.frame.iter().collect();
        let mut copies = crate::scan::copy_host_resources(&watched);
        copies.extend(host_copies);
        self.commit_host_copies(copies);
        if self.present_count + 1 < self.capture_first() {
            return PresentOutcome::RecordOnly;
        }
        let job = self.build_job(Some(queue), false, present.presented());
        if self.present_count + 1 < self.capture_last() {
            return PresentOutcome::Snapshot(job);
        }
        PresentOutcome::Boundary(job)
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
        self.extend_frame_stream(Record::Present(present));
        if self.present_count >= self.capture_last() {
            self.boundary_taken = true;
        } else {
            self.rotate_frame();
        }
    }

    pub fn plan_submit(
        &mut self,
        queue: vk::Queue,
        submits: &[SubmitCapture],
        scan: crate::scan::SubmitScan,
        resolved_indirect: Vec<crate::scan::ResolvedIndirect>,
    ) -> SubmitPlan {
        if !self.capturing() || self.boundary_taken || submits.is_empty() {
            return SubmitPlan::Absent;
        }
        self.ensure_frame_open();
        self.seed_sparse_binds(queue);
        let captures_frame = self.captures_frame();
        for recording in &scan.batch {
            self.frame_recordings.insert(*recording);
            if captures_frame {
                self.submitted_recordings.insert(*recording);
            }
        }
        let snapshot_targets = captures_frame.then(|| {
            let mut targets = BTreeSet::new();
            for id in &scan.resources {
                if self.frame.insert(*id) {
                    targets.insert(*id);
                }
            }
            crate::state::acceleration_inputs(&mut targets);
            targets
        });
        if captures_frame {
            self.commit_host_copies(scan.host);
        }
        if captures_frame {
            for (pool, indices) in scan.queries {
                self.frame_queries.entry(pool).or_default().extend(indices);
            }
        }
        self.commit_descriptor_snapshots(scan.descriptor_sets);
        let descriptor_sequence =
            self.commit_descriptor_buffer_snapshots(scan.descriptor_buffers, scan.write_generation);
        let queue_id = self.queue_info(queue).map(|info| info.id).unwrap_or(0);
        let queue_data = crate::state::queue_data_of(queue);
        if captures_frame
            && let Some(device) = queue_data.as_ref().map(|data| data.device)
            && self.clock_devices.insert(device)
        {
            self.record_query_clock(vk::Device::from_raw(device as u64));
        }
        let mut sequences = Vec::with_capacity(submits.len());
        for _ in submits {
            sequences.push(self.next_sequence());
        }
        let family = queue_data.as_ref().map(|data| data.info.family);
        let mut target_set = snapshot_targets.unwrap_or_default();
        if captures_frame {
            self.commit_indirect(resolved_indirect, &mut target_set);
        }
        let mut reserve = Box::new(SubmitReserve {
            sequences,
            queue: queue_id,
            queue_handle: queue.as_raw() as usize,
            family,
            descriptor_sequence,
            resources: scan.resources,
            targets: target_set,
            batch: scan.batch,
            journal_writes: scan.journal_writes,
            job: None,
        });
        if !reserve.targets.is_empty() {
            reserve.job = Some(self.snapshot_job(
                reserve.targets.clone(),
                Some(queue),
                ContentStage::Start,
                Vec::new(),
                false,
                self.frame_index,
            ));
        }
        SubmitPlan::Reserved(reserve)
    }

    fn commit_indirect(
        &mut self,
        resolved: Vec<crate::scan::ResolvedIndirect>,
        targets: &mut BTreeSet<ObjectId>,
    ) {
        for scan in resolved {
            let indirect_scan = crate::indirect::IndirectScan {
                recording: scan.recording,
                dispatches: scan.dispatches.clone(),
                range_arrays: scan.range_arrays.clone(),
                reads: Default::default(),
            };
            let mut regions = Vec::new();
            for declaration in &scan.declarations {
                for region in declaration.dispatch.regions() {
                    if !region.buffer.is_none() {
                        regions.push((
                            region.buffer,
                            region.offset,
                            region.offset.saturating_add(region.size),
                        ));
                    }
                }
            }
            let mut blockers = scan.blockers;
            if !self.indirect_blocked.contains(&scan.recording) {
                blockers.extend(crate::indirect::check_structure_writes(
                    &indirect_scan,
                    &regions,
                    &self.frame_recordings,
                    &self.submitted_recordings,
                ));
                if !blockers.is_empty() {
                    self.indirect_blocked.insert(scan.recording);
                }
            }
            for message in blockers {
                self.blocker(message);
            }
            for declaration in scan.declarations {
                if !self
                    .indirect2_declared
                    .insert((scan.recording, declaration.command))
                {
                    continue;
                }
                for region in declaration.dispatch.regions() {
                    if !region.buffer.is_none() && self.frame.insert(region.buffer) {
                        targets.insert(region.buffer);
                    }
                }
                self.extend_frame_stream(Record::Indirect2Layout {
                    recording: scan.recording,
                    command: declaration.command,
                    dispatch: declaration.dispatch,
                });
            }
        }
    }

    pub fn record_sparse_bind(
        &mut self,
        queue: vk::Queue,
        buffers: Vec<lampas_model::vulkan::SparseBindBatch>,
        opaque_images: Vec<lampas_model::vulkan::SparseBindBatch>,
        images: Vec<lampas_model::vulkan::SparseImageBatch>,
        waits: Vec<SemaphoreSignal>,
        signals: Vec<SemaphoreSignal>,
        fence: ObjectId,
    ) {
        if !self.capturing() || self.boundary_taken {
            return;
        }
        crate::state::note_dirty_queue(queue);
        self.ensure_frame_open();
        self.seed_sparse_binds(queue);
        let sequence = self.next_sequence();
        let queue_id = self.queue_info(queue).map(|info| info.id).unwrap_or(0);
        let mut journal_ranges = Vec::new();
        for batch in buffers.iter().chain(opaque_images.iter()) {
            for bind in &batch.binds {
                let Some(memory) = bind.memory else {
                    continue;
                };
                if bind.size == 0 {
                    continue;
                }
                journal_ranges.push((
                    memory,
                    bind.memory_offset,
                    bind.memory_offset.saturating_add(bind.size),
                ));
            }
        }
        for batch in &images {
            for bind in &batch.binds {
                let Some(memory) = bind.memory else {
                    continue;
                };
                let Some(allocation) = crate::hostwrite::journal_allocation_size(memory) else {
                    continue;
                };
                if bind.memory_offset >= allocation {
                    continue;
                }
                journal_ranges.push((memory, bind.memory_offset, allocation));
            }
        }
        crate::journal::record_submission(sequence, queue_id, journal_ranges);
        for signal in &signals {
            let timeline = matches!(
                crate::state::object_clone_of(signal.semaphore),
                Some(Object::Semaphore(semaphore)) if semaphore.timeline
            );
            if timeline {
                crate::journal::associate_signal(signal.semaphore, signal.value, sequence);
            }
        }
        crate::journal::associate_fence(fence, &[sequence]);
        {
            let mut table = tables()
                .sparse_binds
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            for batch in buffers.iter().chain(opaque_images.iter()) {
                let entries = table.entry(batch.resource).or_default();
                for bind in &batch.binds {
                    entries.push(crate::state::SparseBindEntry::memory(
                        bind.memory,
                        bind.memory_offset,
                        bind.resource_offset,
                        bind.size,
                    ));
                }
            }
            for batch in &images {
                let entries = table.entry(batch.resource).or_default();
                for bind in &batch.binds {
                    entries.push(crate::state::SparseBindEntry::texel(
                        bind.memory,
                        bind.memory_offset,
                        *bind,
                    ));
                }
            }
        }
        for batch in buffers.iter().chain(opaque_images.iter()) {
            self.frame.insert_host(batch.resource);
            for bind in &batch.binds {
                if let Some(memory) = bind.memory {
                    self.frame.insert_host(memory);
                }
            }
        }
        for batch in &images {
            self.frame.insert_host(batch.resource);
            for bind in &batch.binds {
                if let Some(memory) = bind.memory {
                    self.frame.insert_host(memory);
                }
            }
        }
        self.extend_frame_stream(Record::SparseBind(lampas_model::vulkan::SparseBind {
            sequence,
            queue: queue_id,
            frame_index: self.frame_index,
            buffers,
            opaque_images,
            images,
            waits,
            signals,
        }));
    }

    pub fn record_submit(
        &mut self,
        plan: &mut SubmitPlan,
        submits: Vec<SubmitCapture>,
        fence: ObjectId,
    ) {
        let resources = plan.take_resources();
        let SubmitPlan::Reserved(reserve) = plan else {
            return;
        };
        let sequences = reserve.sequences.clone();
        let queue = reserve.queue;
        let queue_handle = reserve.queue_handle;
        let family = reserve.family;
        let descriptor_sequence = reserve.descriptor_sequence;
        let batch = reserve.batch.clone();
        let journal_writes = reserve.journal_writes.clone();
        if !tables().capturing() {
            return;
        }
        if sequences.len() != submits.len() {
            self.warning(
                "the capture reserved a different number of queue submissions than it recorded"
                    .to_owned(),
            );
            return;
        }
        let memory_writes: Vec<(ObjectId, u64, u64)> = journal_writes
            .iter()
            .filter_map(|(resource, start, end)| {
                crate::hostwrite::memory_write(*resource, *start, *end)
            })
            .collect();
        let timeline_of = |semaphore: ObjectId| {
            matches!(
                crate::state::object_clone_of(semaphore),
                Some(Object::Semaphore(semaphore)) if semaphore.timeline
            )
        };
        let last = sequences.len().saturating_sub(1);
        let mut recordings = Vec::new();
        for (position, (submit, sequence)) in submits
            .into_iter()
            .zip(sequences.iter().copied())
            .enumerate()
        {
            recordings.extend(submit.recordings.iter().copied());
            crate::journal::record_submission(sequence, queue, memory_writes.clone());
            for signal in &submit.signals {
                if timeline_of(signal.semaphore) {
                    crate::journal::associate_signal(signal.semaphore, signal.value, sequence);
                }
            }
            self.extend_frame_stream(Record::Submit(Submission {
                sequence,
                queue,
                frame_index: self.frame_index,
                descriptor_sequence,
                kind: submit.kind,
                command_buffers: submit.recordings,
                waits: submit.waits,
                signals: submit.signals,
                fence: if position == last {
                    fence
                } else {
                    ObjectId::NONE
                },
            }));
        }
        crate::journal::associate_fence(fence, &sequences);
        self.commit_submit(&batch, &resources, family, queue_handle);
        for recording in &recordings {
            let entry = tables()
                .recordings_read()
                .get(&recording.recording)
                .cloned();
            if let Some(entry) = entry {
                crate::state::lock_recording(&entry).submitted = true;
            }
        }
    }

    fn merge_queries(&mut self, recordings: &BTreeSet<u32>) {
        let table = tables().recordings_read();
        for recording in recordings {
            let Some(entry) = table.get(recording) else {
                continue;
            };
            let writes = crate::state::lock_recording(entry).queries.clone();
            for (pool, indices) in writes {
                self.frame_queries.entry(pool).or_default().extend(indices);
            }
        }
    }

    fn commit_descriptor_snapshots(
        &mut self,
        snapshots: Vec<(
            ObjectId,
            u32,
            Vec<lampas_model::vulkan::DescriptorBindingContent>,
        )>,
    ) {
        if !self.capturing() {
            return;
        }
        for (set, generation, bindings) in snapshots {
            let already = {
                let sequences = tables()
                    .descriptor_sequences
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                sequences.contains_key(&(set, generation))
            };
            if already {
                continue;
            }
            self.descriptor_sequence = self
                .descriptor_sequence
                .checked_add(1)
                .expect("lampas descriptor snapshot ids exhausted");
            let sequence = self.descriptor_sequence;
            tables()
                .descriptor_sequences
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert((set, generation), sequence);
            self.record(Record::DescriptorSetSnapshot {
                set,
                sequence,
                bindings,
            });
        }
    }

    fn commit_descriptor_buffer_snapshots(
        &mut self,
        snapshots: Vec<crate::scan::DescriptorBufferScan>,
        write_generation: u64,
    ) -> u64 {
        if !self.capturing() {
            return self.descriptor_sequence;
        }
        for scan in snapshots {
            let crate::scan::DescriptorBufferScan {
                buffer,
                offset,
                layout,
                resolved,
            } = scan;
            if let Some((generation, _)) = self
                .descriptor_buffer_sequences
                .get(&(buffer, offset, layout))
                && *generation == write_generation
            {
                continue;
            }
            let resolved = match resolved {
                Ok(resolved) => resolved,
                Err(reason) => {
                    self.blocker(reason);
                    continue;
                }
            };
            if resolved.bindings.is_empty() {
                self.blocker(format!(
                    "descriptor buffer #{buffer} at offset {offset} holds no captured descriptor writes, so its content cannot be replayed"
                ));
                continue;
            }
            if resolved.missing != 0 {
                self.warning(format!(
                    "descriptor buffer #{buffer} at offset {offset} leaves {} of the descriptors of set layout #{layout} unwritten",
                    resolved.missing
                ));
            }
            self.descriptor_sequence = self
                .descriptor_sequence
                .checked_add(1)
                .expect("lampas descriptor snapshot ids exhausted");
            let sequence = self.descriptor_sequence;
            self.descriptor_buffer_sequences
                .insert((buffer, offset, layout), (write_generation, sequence));
            self.record(Record::DescriptorBufferSet {
                buffer,
                offset,
                layout,
                sequence,
                set: lampas_model::vulkan::DescriptorSetContent::new(
                    resolved.counts,
                    resolved.bindings,
                ),
            });
        }
        self.descriptor_sequence
    }

    pub fn prepare_flush(
        &mut self,
        queue: Option<vk::Queue>,
        host_copies: Vec<crate::scan::HostCopy>,
    ) -> Option<CaptureJob> {
        if !self.capturing() || self.boundary_taken {
            return None;
        }
        if self.captures_frame() {
            if self.frame_open {
                let watched: BTreeSet<ObjectId> = self.frame.iter().collect();
                let mut copies = crate::scan::copy_host_resources(&watched);
                copies.extend(host_copies);
                self.commit_host_copies(copies);
                self.extend_frame_stream(Record::FrameEnd(self.frame_index));
                self.frame_open = false;
            } else {
                self.boundary_taken = true;
                return Some(self.snapshot_job(
                    BTreeSet::new(),
                    queue,
                    ContentStage::End,
                    Vec::new(),
                    false,
                    self.capture_last(),
                ));
            }
            self.boundary_taken = true;
            return Some(self.build_job(queue, true, self.presented_image));
        }
        if !self.frame_open {
            if self.last_frames.is_empty() {
                return None;
            }
            self.frames = std::mem::replace(&mut self.last_frames, self.frames.fork());
            for id in std::mem::take(&mut self.last_referenced) {
                tables().referenced.insert(id);
            }
            self.frame_recordings = std::mem::take(&mut self.last_frame_recordings);
            let recordings = self.frame_recordings.clone();
            let resources = crate::scan::frame_resource_set(&recordings);
            self.frame.insert_all(resources);
            self.merge_queries(&recordings);
            self.commit_host_copies(host_copies);
            self.frame_open = true;
        }
        self.boundary_taken = true;
        Some(self.build_job(queue, true, self.presented_image))
    }

    fn rotate_frame(&mut self) {
        if self.captures_frame() {
            self.extend_frame_stream(Record::FrameEnd(self.frame_index));
            self.frame_recordings.clear();
            self.frame.clear();
            self.host_versions.clear();
            drop(tables().referenced.take());
        } else {
            self.last_frames = std::mem::replace(&mut self.frames, self.last_frames.fork());
            self.last_referenced = tables().referenced.take();
            self.last_frame_recordings = std::mem::take(&mut self.frame_recordings);
            self.last_submitted_recordings = std::mem::take(&mut self.submitted_recordings);
        }
        self.frame_open = false;
        self.frame_queries.clear();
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
        let mut targets: BTreeSet<ObjectId> = self.frame.iter().collect();
        crate::state::acceleration_inputs(&mut targets);
        if let Some(presented) = presented.filter(|presented| !presented.is_none()) {
            targets.insert(presented);
        }
        warnings.extend(self.out_of_frame_resources(&targets));
        self.snapshot_job(
            targets,
            trigger,
            ContentStage::End,
            warnings,
            flush,
            self.frame_index,
        )
    }

    fn out_of_frame_resources(&self, targets: &BTreeSet<ObjectId>) -> Vec<String> {
        let submitted = crate::scan::frame_resource_set(&self.frame_recordings);
        let reachable: BTreeSet<u32> = tables().recordings_read().keys().copied().collect();
        let resources = tables().resources_read();
        let mut shown = Vec::new();
        let mut total = 0usize;
        for id in crate::scan::frame_resource_set(&reachable) {
            if targets.contains(&id) || submitted.contains(&id) {
                continue;
            }
            if !matches!(
                resources.get(&id),
                Some(ResourceEntry::Buffer { .. } | ResourceEntry::Image { .. })
            ) {
                continue;
            }
            total = total.saturating_add(1);
            if shown.len() < 8 {
                shown.push(format!("#{id}"));
            }
        }
        if total == 0 {
            return Vec::new();
        }
        vec![format!(
            "the capture recorded {total} buffer or image object(s) that only command buffers this frame did not submit reach, so their content was left out of the capture: {}",
            shown.join(" ")
        )]
    }

    fn snapshot_job(
        &mut self,
        targets: BTreeSet<ObjectId>,
        trigger: Option<vk::Queue>,
        stage: ContentStage,
        mut warnings: Vec<String>,
        flush: bool,
        frame_index: u32,
    ) -> CaptureJob {
        let mut grouped: BTreeMap<(usize, Option<u32>), SnapshotGroup> = BTreeMap::new();
        let queries = if stage == ContentStage::End {
            crate::query::Request::requests(&self.frame_queries)
        } else {
            Vec::new()
        };
        let mut skipped_presented = false;
        let mut has_sparse = false;
        for id in targets {
            let owner = self.ownership(id);
            let family = owner.owner_family();
            match tables().resources_read().get(&id).cloned() {
                Some(ResourceEntry::Buffer {
                    device,
                    size,
                    sparse,
                    readable,
                    ..
                }) => {
                    if sparse {
                        has_sparse = true;
                        let known = tables()
                            .sparse_buffers
                            .read()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .contains_key(&id);
                        if !known && let Some(handle) = tables().handles().handle(id) {
                            crate::state::probe_sparse_buffer_shared(
                                vk::Device::from_raw(device as u64),
                                vk::Buffer::from_raw(handle as u64),
                            );
                        }
                        group_sparse(&mut grouped, device, family, owner, id);
                        continue;
                    }
                    if size == 0 || !self.buffer_is_bound(id) {
                        continue;
                    }
                    if !readable {
                        warnings.push(format!(
                            "buffer #{id} has no transfer support on this device and was captured without content"
                        ));
                        continue;
                    }
                    let Some(handle) = tables().handles().handle(id) else {
                        continue;
                    };
                    let group = grouped.entry((device, family)).or_default();
                    group.note_owner(owner);
                    group.resources.insert(id);
                    group.buffers.push(BufferRequest {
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
                    layouts,
                    sparse,
                    swapchain,
                    readable,
                    sampled,
                    mutable,
                    ..
                }) => {
                    if sparse {
                        has_sparse = true;
                        let known = tables()
                            .sparse_images
                            .read()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .contains_key(&id);
                        if !known && let Some(handle) = tables().handles().handle(id) {
                            crate::state::probe_sparse_image_shared(
                                vk::Device::from_raw(device as u64),
                                vk::Image::from_raw(handle as u64),
                            );
                        }
                        group_sparse(&mut grouped, device, family, owner, id);
                        continue;
                    }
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
                    let Some(handle) = tables().handles().handle(id) else {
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
                        let mut host_unreachable = false;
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
                            } else if !host_unreachable {
                                host_unreachable = true;
                                warnings.push(format!(
                                    "image #{id} holds host written content that lampas can only read from host visible linear memory, so it was captured without content"
                                ));
                            }
                        }
                        if device.is_empty() && host.is_empty() {
                            continue;
                        }
                        requests.push((aspect, layout, device, host, host_unreachable));
                    }
                    if requests.is_empty() {
                        continue;
                    }
                    let group = grouped.entry((device, family)).or_default();
                    group.note_owner(owner);
                    group.resources.insert(id);
                    for (aspect, layout, ranges, host, host_unreachable) in requests {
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
                            sampled,
                            mutable,
                            device: ranges,
                            host,
                            memory: host_memory,
                            subresources: tables()
                                .linear_memory
                                .read()
                                .unwrap_or_else(|poisoned| poisoned.into_inner())
                                .get(&id)
                                .cloned(),
                            host_unreachable,
                        });
                    }
                }
                Some(ResourceEntry::Pool { .. }) => {}
                Some(ResourceEntry::View { .. })
                | Some(ResourceEntry::BufferView { .. })
                | Some(ResourceEntry::Other)
                | None => {}
            }
        }
        const MEMORY_RANGE_CHUNK: u64 = 1 << 30;
        let mut folded = BTreeMap::new();
        if has_sparse {
            let table = tables()
                .sparse_binds
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            let has_metadata = table.values().flatten().any(|entry| {
                entry
                    .texel
                    .is_some_and(|texel| texel.metadata && entry.memory.is_some())
            });
            if has_metadata {
                warnings.push(
                    "sparse metadata bindings are not captured because their layout is implementation defined"
                        .to_owned(),
                );
            }
            let images = tables()
                .sparse_images
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            for id in crate::sparse::uncovered_aspect(&table, &images) {
                warnings.push(format!(
                    "image #{id} is sparse but the capture holds no memory requirement for one of its bound aspects, so that binding was not captured"
                ));
            }
            let memories = tables()
                .memory_objects
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            folded = crate::sparse::resident_ranges(&table, &images, &memories);
        }
        let mut claimed_devices = std::collections::BTreeSet::new();
        let mut snapshots = Vec::new();
        for ((device_handle, owner), group) in grouped {
            let buffers = group.buffers;
            let images = group.images;
            let mut memory_requests = Vec::new();
            if !group.sparse.is_empty() && claimed_devices.insert(device_handle) {
                for (memory, ranges) in folded.get(&device_handle).cloned().unwrap_or_default() {
                    let Some(object) = tables()
                        .memory_objects
                        .read()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .get(&memory)
                        .copied()
                    else {
                        continue;
                    };
                    let mut chunks = Vec::new();
                    for (offset, size) in ranges {
                        if offset >= object.size {
                            continue;
                        }
                        let mut position = offset;
                        let mut remaining = size.min(object.size - offset);
                        while remaining > 0 {
                            let chunk = remaining.min(MEMORY_RANGE_CHUNK);
                            chunks.push((position, chunk));
                            position += chunk;
                            remaining -= chunk;
                        }
                    }
                    if chunks.is_empty() {
                        continue;
                    }
                    memory_requests.push(crate::readback::MemoryRequest {
                        id: memory,
                        memory: vk::DeviceMemory::from_raw(object.handle as u64),
                        ranges: chunks,
                    });
                }
            }
            if buffers.is_empty() && images.is_empty() && memory_requests.is_empty() {
                continue;
            }
            let Some((queue, family)) =
                self.readback_queue(device_handle, owner, group.preferred_queue, trigger)
            else {
                warnings.push(match owner {
                    Some(family) => format!(
                        "{} resource(s) on vk device 0x{device_handle:x} are owned by queue family {family} but lampas found no queue in that family, so they were captured without content instead of moving the ownership the application set up",
                        group.resources.len()
                    ),
                    None => format!(
                        "no queue was available to snapshot the content of vk device 0x{device_handle:x}"
                    ),
                });
                continue;
            };
            let snapshot_parts = {
                let registry = tables().registry_read();
                registry.devices.get(&device_handle).map(|device_data| {
                    (
                        Arc::clone(&device_data.next),
                        device_data.instance,
                        device_data.physical_device,
                        device_data.set_device_loader_data,
                        device_data.features,
                        Arc::clone(&device_data.ash),
                    )
                })
            };
            let Some((next, instance, physical_device, set_device_loader_data, features, ash)) =
                snapshot_parts
            else {
                continue;
            };
            let graphics = self.family_graphics(device_handle, family);
            snapshots.push(Snapshot {
                spool: self.spool.clone(),
                device: vk::Device::from_raw(device_handle as u64),
                next,
                instance,
                physical_device,
                queue,
                family,
                graphics,
                set_device_loader_data,
                features,
                ash,
                buffers,
                images,
                memories: memory_requests,
            });
        }
        if snapshots.is_empty() && queries.is_empty() {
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
            queries,
            warnings,
            stage,
            frame_index,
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
        let registry = tables().registry_read();
        let handle = preferred
            .filter(|handle| {
                registry
                    .queues
                    .get(handle)
                    .is_some_and(|data| data.device == device && data.info.family == owner)
            })
            .or_else(|| {
                registry
                    .queues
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
            && let Some(data) = crate::state::queue_data_of(queue)
            && data.device == device
        {
            return Some((queue, data.info.family));
        }
        let candidates: Vec<(usize, u32)> = {
            let registry = tables().registry_read();
            registry
                .queues
                .iter()
                .filter(|(_, data)| data.device == device)
                .map(|(handle, data)| (*handle, data.info.family))
                .collect()
        };
        candidates
            .iter()
            .max_by_key(|(_, family)| u8::from(self.family_graphics(device, *family)))
            .map(|(handle, family)| (vk::Queue::from_raw(*handle as u64), *family))
    }

    fn family_flags(&self, device: usize, family: u32) -> Option<u32> {
        let registry = tables().registry_read();
        let physical = registry.devices.get(&device)?.physical_device;
        registry
            .physical_devices
            .get(&(physical.as_raw() as usize))?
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
            tables().pending_read().get(&id).map(|entry| &entry.object),
            Some(Object::Buffer(buffer)) if buffer.memory.memory.is_some()
        )
    }

    fn image_is_bound(&self, id: ObjectId) -> bool {
        matches!(
            tables().pending_read().get(&id).map(|entry| &entry.object),
            Some(Object::Image(image)) if image.memory.memory.is_some()
        )
    }

    pub fn complete(&mut self, counters: (u64, u64, u64), contents: lampas_format::ChunkSpool) {
        self.finish(counters, contents);
    }

    fn record_acceleration_prestate(&mut self) {
        let builds_table: BTreeMap<
            ObjectId,
            Vec<lampas_model::vulkan::AccelerationStructureBuild>,
        > = tables().acceleration_builds_read().clone();
        let mut structures: Vec<ObjectId> = builds_table
            .keys()
            .copied()
            .filter(|structure| tables().pending_read().contains_key(structure))
            .collect();
        structures.sort();
        for structure in structures {
            let Some(first) = builds_table.get(&structure).and_then(|chain| chain.first()) else {
                continue;
            };
            if first.mode == vk::BuildAccelerationStructureModeKHR::UPDATE.as_raw() as u32 {
                self.blocker(format!(
                    "acceleration structure #{structure} was only ever updated before the captured frame and the capture holds no build to reconstruct it from"
                ));
                continue;
            }
            let builds = builds_table.get(&structure).cloned().unwrap_or_default();
            self.record(Record::AccelerationStructureBuilds { structure, builds });
        }
    }

    pub(crate) fn ensure_frame_open(&mut self) {
        if self.frame_open {
            return;
        }
        self.frame_index = self.present_count + 1;
        self.frame.clear();
        self.frame_queries.clear();
        self.clock_devices.clear();
        tables()
            .descriptor_sequences
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        if self.captures_frame() {
            self.last_frames = self.last_frames.fork();
            self.last_referenced.clear();
            self.last_frame_recordings.clear();
            self.last_submitted_recordings.clear();
        }
        self.extend_frame_stream(Record::FrameBegin(self.frame_index));
        self.frame_open = true;
    }

    fn seed_sparse_binds(&mut self, queue: vk::Queue) {
        if self.sparse_seed_done || !self.range_started() {
            return;
        }
        self.sparse_seed_done = true;
        let table = tables()
            .sparse_binds
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if table.is_empty() {
            return;
        }
        let resources = tables().resources_read();
        let mut buffers = Vec::new();
        let mut opaque_images = Vec::new();
        let mut images = Vec::new();
        for (resource, entries) in table.iter() {
            if !resources.contains_key(resource) {
                continue;
            }
            let image = matches!(resources.get(resource), Some(ResourceEntry::Image { .. }));
            let mut memory_binds = Vec::new();
            let mut texel_binds = Vec::new();
            for entry in entries {
                if let Some(memory) = entry.memory
                    && !resources.contains_key(&memory)
                {
                    continue;
                }
                match entry.texel {
                    Some(texel) => texel_binds.push(lampas_model::vulkan::SparseImageBind {
                        aspect: texel.aspect,
                        mip_level: texel.mip_level,
                        array_layer: texel.array_layer,
                        offset: texel.offset,
                        extent: texel.extent,
                        memory: entry.memory,
                        memory_offset: entry.memory_offset,
                        metadata: texel.metadata,
                    }),
                    None => memory_binds.push(lampas_model::vulkan::SparseMemoryBind {
                        resource_offset: entry.resource_offset,
                        size: entry.size,
                        memory: entry.memory,
                        memory_offset: entry.memory_offset,
                    }),
                }
            }
            if !memory_binds.is_empty() {
                let batch = lampas_model::vulkan::SparseBindBatch {
                    resource: *resource,
                    binds: memory_binds,
                };
                if image {
                    opaque_images.push(batch);
                } else {
                    buffers.push(batch);
                }
            }
            if !texel_binds.is_empty() {
                images.push(lampas_model::vulkan::SparseImageBatch {
                    resource: *resource,
                    binds: texel_binds,
                });
            }
        }
        drop(resources);
        drop(table);
        if buffers.is_empty() && opaque_images.is_empty() && images.is_empty() {
            return;
        }
        let queue_id = self.queue_info(queue).map(|info| info.id).unwrap_or(0);
        let sequence = self.next_sequence();
        self.extend_frame_stream(Record::SparseBind(lampas_model::vulkan::SparseBind {
            sequence,
            queue: queue_id,
            frame_index: self.frame_index,
            buffers,
            opaque_images,
            images,
            waits: Vec::new(),
            signals: Vec::new(),
        }));
    }

    fn drain_warnings(&mut self) {
        for message in tables().warnings_since(self.warning_mark) {
            self.warning_mark = self.warning_mark.saturating_add(1);
            self.record(Record::Warning(message));
        }
        for message in tables().blockers_since(self.blocker_mark) {
            self.blocker_mark = self.blocker_mark.saturating_add(1);
            self.record(Record::ReplayBlocker(message));
        }
    }
    pub(crate) fn extend_frame_stream(&mut self, record: Record) {
        Self::push_into(
            &mut self.frames,
            record,
            "lampas frame record encoding must succeed",
        );
    }

    fn finish(&mut self, counters: (u64, u64, u64), contents: lampas_format::ChunkSpool) {
        if self.frame_open {
            self.extend_frame_stream(Record::FrameEnd(self.frame_index));
        }
        self.drain_warnings();
        self.record_acceleration_prestate();
        self.flush_objects();
        let layouts: Vec<ImageLayout> = tables()
            .resources_read()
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
        let (content_snapshots, readback_bytes, content_nanos) = counters;
        let overhead = lampas_model::vulkan::CaptureOverhead {
            session_nanos: self.session_nanos(),
            record_commands: tables()
                .overhead_record_commands
                .load(std::sync::atomic::Ordering::Relaxed),
            record_nanos: tables()
                .overhead_record_nanos
                .load(std::sync::atomic::Ordering::Relaxed),
            content_snapshots: content_snapshots as u32,
            readback_bytes,
            content_nanos,
        };
        self.record(Record::CaptureOverhead(overhead));
        tables()
            .finished
            .store(true, std::sync::atomic::Ordering::Release);
        match crate::state::detach_capture(self, contents) {
            Ok(Some(payload)) => crate::io::write_reported(payload),
            Ok(None) => {}
            Err(error) => eprintln!("w capture failed: {error}"),
        }
    }

    pub fn release_capture_state(&mut self) {
        self.frames = self.frames.fork();
        self.last_frames = self.last_frames.fork();
        tables().recordings_write().clear();
        self.frame_recordings.clear();
        self.last_frame_recordings.clear();
        self.submitted_recordings.clear();
        self.last_submitted_recordings.clear();
        tables().referenced.clear();
        self.last_referenced.clear();
        self.frame.clear();
        self.frame_queries.clear();
        tables().pending_write().clear();
        tables().resources_write().clear();
        tables().handles().clear();
        *tables().addresses_write() = crate::state::AddressTable::default();
        tables()
            .descriptor_sets
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        tables()
            .descriptor_sequences
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        self.descriptor_buffer_sequences.clear();
        tables()
            .framebuffer_images
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        tables()
            .render_pass_final_layouts
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        tables()
            .swapchains
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        tables()
            .linear_memory
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
        self.presented_image = None;
        crate::state::clear_dirty_queues();
        *tables().memory_maps_write() = crate::state::MemoryMapTable::default();
        self.indirect2_declared.clear();
        self.indirect_blocked.clear();
    }
}

pub(crate) fn collect_geometry_resources(
    geometry: &lampas_model::vulkan::BuildGeometry,
    used: &mut Vec<ObjectId>,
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
                    used.push(slice.buffer);
                }
            }
        }
        BuildGeometry::Aabbs { aabbs, .. } => {
            if !aabbs.buffer.is_none() {
                used.push(aabbs.buffer);
            }
        }
        BuildGeometry::Instances { instances, .. } => {
            if !instances.buffer.is_none() {
                used.push(instances.buffer);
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

fn aggregate_barriers(
    image_barriers: &[lampas_model::vulkan::ImageBarrier],
    buffer_barriers: &[lampas_model::vulkan::BufferBarrier],
    updates: &mut Vec<RecordingUpdate>,
) {
    let mut transfers = Vec::new();
    for barrier in image_barriers {
        if let Some(image) = barrier.image {
            updates.push(RecordingUpdate::Layout {
                image,
                range: barrier.range,
                layout: barrier.new_layout,
            });
        }
        collect_transfer(
            barrier.image,
            barrier.source_queue_family,
            barrier.destination_queue_family,
            &mut transfers,
        );
        for transfer in transfers.drain(..) {
            updates.push(RecordingUpdate::Transfer {
                resource: transfer.resource,
                source: transfer.source,
                destination: transfer.destination,
            });
        }
    }
    for barrier in buffer_barriers {
        collect_transfer(
            barrier.buffer,
            barrier.source_queue_family,
            barrier.destination_queue_family,
            &mut transfers,
        );
        for transfer in transfers.drain(..) {
            updates.push(RecordingUpdate::Transfer {
                resource: transfer.resource,
                source: transfer.source,
                destination: transfer.destination,
            });
        }
    }
}

pub fn record_command(command_buffer: vk::CommandBuffer, command: Command) {
    if !tables().capturing() {
        return;
    }
    crate::clock::prime_flush_guard();
    let clock = crate::clock::RecordClock::begin();
    record_command_inner(command_buffer, command);
    clock.charge();
}

fn record_command_inner(command_buffer: vk::CommandBuffer, command: Command) {
    let Some(Some(entry)) = crate::state::command_buffer_entry(command_buffer) else {
        crate::state::warning_now(
            "capture recorded a command on an unrecorded command buffer".to_owned(),
        );
        return;
    };
    let mut buffer = crate::state::lock_recording(&entry);
    if buffer.submitted {
        let warning = buffer.submitted;
        drop(buffer);
        if warning {
            crate::state::warning_now(
                "capture recorded a command on a command buffer that was already submitted"
                    .to_owned(),
            );
        }
        return;
    }
    aggregate(&mut buffer, &command);
    buffer
        .push_command(&command)
        .expect("lampas capture stream append must succeed");
}

fn aggregate(buffer: &mut RecordingBuffer, command: &Command) {
    let mut updates: Vec<RecordingUpdate> = Vec::new();
    match command {
        Command::Barrier {
            image_barriers,
            buffer_barriers,
            ..
        } => {
            aggregate_barriers(image_barriers, buffer_barriers, &mut updates);
        }
        Command::WaitEvents { dependencies, .. } => {
            for dependency in dependencies {
                aggregate_barriers(
                    &dependency.image_barriers,
                    &dependency.buffer_barriers,
                    &mut updates,
                );
            }
        }
        Command::BeginRenderPass {
            framebuffer,
            render_pass,
            attachments,
            ..
        } => {
            let views = framebuffer_views_shared(*framebuffer, attachments);
            if views.is_empty() {
                crate::state::warning_now(format!(
                    "render pass {} was begun through framebuffer {}, which carries no attachment view in the capture, so its attachments stay unreached and their content is left out",
                    render_pass, framebuffer
                ));
            }
            let pass_layouts = {
                let pending = tables().pending_read();
                match pending.get(render_pass).map(|entry| &entry.object) {
                    Some(Object::RenderPass(pass)) => pass
                        .attachments
                        .iter()
                        .map(|attachment| AttachmentLayouts {
                            color: attachment.initial_layout,
                            stencil: attachment.stencil_initial_layout,
                        })
                        .collect::<Vec<AttachmentLayouts>>(),
                    _ => Vec::new(),
                }
            };
            for (index, view) in views.iter().enumerate() {
                let Some(initial) = pass_layouts.get(index).copied() else {
                    continue;
                };
                if let Some((image, range)) = view_range_shared(*view) {
                    updates.push(RecordingUpdate::Layout {
                        image,
                        range,
                        layout: initial.color,
                    });
                    if let Some(stencil) = initial.stencil {
                        updates.push(RecordingUpdate::Layout {
                            image,
                            range: stencil_range(&range),
                            layout: stencil,
                        });
                    }
                }
            }
            buffer
                .passes
                .push((*framebuffer, *render_pass, attachments.clone()));
            buffer.colors = ColorState::RenderPass {
                render_pass: *render_pass,
                subpass: 0,
            };
        }
        Command::NextSubpass { .. } => {
            if let ColorState::RenderPass { subpass, .. } = &mut buffer.colors {
                *subpass = subpass.saturating_add(1);
            }
        }
        Command::EndRenderPass => {
            buffer.colors = ColorState::Absent;
            if let Some((framebuffer, render_pass, attachments)) = buffer.passes.pop() {
                let views = framebuffer_views_shared(framebuffer, &attachments);
                let ranges: Vec<Option<(ObjectId, SubresourceRange)>> =
                    views.iter().map(|view| view_range_shared(*view)).collect();
                let layouts = tables()
                    .render_pass_final_layouts
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(&render_pass)
                    .cloned()
                    .unwrap_or_default();
                for (resolved, layout) in ranges.iter().zip(layouts.iter()) {
                    if let Some((image, range)) = resolved {
                        updates.push(RecordingUpdate::Layout {
                            image: *image,
                            range: *range,
                            layout: layout.color,
                        });
                        if let Some(stencil) = layout.stencil {
                            updates.push(RecordingUpdate::Layout {
                                image: *image,
                                range: stencil_range(range),
                                layout: stencil,
                            });
                        }
                    }
                }
            }
        }
        Command::ExecuteCommands { command_buffers } => {
            for child in command_buffers {
                updates.push(RecordingUpdate::Execute {
                    recording: child.recording,
                });
                buffer.children.insert(child.recording);
            }
        }
        Command::BeginRendering {
            colors,
            depth,
            stencil,
            ..
        } => {
            for attachment in colors.iter().chain(depth.iter()).chain(stencil.iter()) {
                if let Some((image, range)) = view_range_shared(attachment.view) {
                    updates.push(RecordingUpdate::Layout {
                        image,
                        range,
                        layout: attachment.layout,
                    });
                }
                if let Some(resolve) = attachment.resolve_view
                    && let Some((image, range)) = view_range_shared(resolve)
                {
                    let layout = if attachment.resolve_layout != 0 {
                        attachment.resolve_layout
                    } else {
                        attachment.layout
                    };
                    updates.push(RecordingUpdate::Layout {
                        image,
                        range,
                        layout,
                    });
                }
            }
            buffer.colors =
                ColorState::Views(colors.iter().map(|attachment| attachment.view).collect());
        }
        Command::EndRendering => {
            buffer.colors = ColorState::Absent;
        }
        Command::BindDescriptorSets { sets, .. } => {
            buffer
                .descriptor_sets
                .extend(sets.iter().copied().filter(|set| !set.is_none()));
        }
        Command::SetDescriptorBufferOffsets { sets, .. } => {
            buffer.descriptor_buffers.extend(
                sets.iter()
                    .filter(|set| !set.buffer.is_none())
                    .map(|set| (set.buffer, set.offset, set.layout)),
            );
        }
        _ => {}
    }
    match command {
        Command::TraceRaysIndirect2 { dispatch } if !dispatch.buffer.is_none() => {
            buffer.indirect2.push((buffer.commands, *dispatch));
        }
        Command::BuildAccelerationStructures { builds } => {
            for build in builds {
                if let Some((indirect, _)) = build.ranges.indirect()
                    && !indirect.address.buffer.is_none()
                {
                    let size = u64::from(indirect.geometry_count)
                        .saturating_mul(u64::from(indirect.stride));
                    buffer.range_arrays.push((
                        indirect.address.buffer,
                        indirect.address.offset,
                        size,
                    ));
                }
            }
        }
        Command::CopyBuffer {
            destination,
            regions,
            ..
        } if !destination.is_none() => {
            for region in regions {
                buffer.transfer_writes.push((
                    *destination,
                    region.destination_offset,
                    region.destination_offset.saturating_add(region.size),
                ));
            }
        }
        Command::CopyBufferImage {
            buffer: target,
            image,
            to_image,
            ..
        } => {
            if *to_image {
                if !image.is_none() {
                    buffer.transfer_writes.push((*image, 0, u64::MAX));
                }
            } else if !target.is_none() {
                buffer.transfer_writes.push((*target, 0, u64::MAX));
            }
        }
        Command::CopyImage { destination, .. }
        | Command::BlitImage { destination, .. }
        | Command::ResolveImage { destination, .. }
            if !destination.is_none() =>
        {
            buffer.transfer_writes.push((*destination, 0, u64::MAX));
        }
        Command::ClearColorImage { image, .. } | Command::ClearDepthStencilImage { image, .. }
            if !image.is_none() =>
        {
            buffer.transfer_writes.push((*image, 0, u64::MAX));
        }
        Command::WriteBufferMarker {
            buffer: target,
            offset,
            ..
        } if !target.is_none() => {
            buffer
                .transfer_writes
                .push((*target, *offset, offset.saturating_add(4)));
        }
        Command::FillBuffer {
            buffer: target,
            offset,
            size,
            ..
        } if !target.is_none() => {
            buffer
                .transfer_writes
                .push((*target, *offset, offset.saturating_add(*size)));
        }
        Command::UpdateBuffer {
            buffer: target,
            offset,
            data,
        } if !target.is_none() => {
            buffer.transfer_writes.push((
                *target,
                *offset,
                offset.saturating_add(data.len() as u64),
            ));
        }
        Command::CopyQueryPoolResults {
            pool,
            destination,
            offset,
            count,
            stride,
            flags,
            ..
        } if !destination.is_none() => {
            let flags = vk::QueryResultFlags::from_raw(*flags);
            let width = if flags.contains(vk::QueryResultFlags::TYPE_64) {
                8u64
            } else {
                4u64
            };
            let counters = match crate::state::object_clone_of(*pool) {
                Some(Object::QueryPool(pool)) => Some(u64::from(pool.counters())),
                _ => None,
            };
            let bytes = match counters {
                Some(counters) if counters != 0 => {
                    let availability = flags.contains(vk::QueryResultFlags::WITH_STATUS_KHR)
                        || flags.contains(vk::QueryResultFlags::WITH_AVAILABILITY);
                    let slot = width * counters + if availability { width } else { 0 };
                    u64::from(count.saturating_sub(1))
                        .saturating_mul(*stride)
                        .saturating_add(slot)
                }
                _ => u64::from(count.saturating_sub(1))
                    .saturating_mul(*stride)
                    .saturating_add(8),
            };
            buffer
                .transfer_writes
                .push((*destination, *offset, offset.saturating_add(bytes)));
        }
        Command::Draw { .. }
        | Command::DrawIndexed { .. }
        | Command::DrawIndirect { .. }
        | Command::DrawIndirectCount { .. }
        | Command::DrawMeshTasks { .. }
        | Command::DrawMeshTasksNv { .. }
        | Command::DrawMeshTasksIndirect { .. }
        | Command::DrawMeshTasksIndirectCount { .. }
        | Command::DrawMulti { .. }
        | Command::DrawMultiIndexed { .. }
        | Command::Dispatch { .. }
        | Command::DispatchIndirect { .. }
        | Command::DispatchBase { .. }
        | Command::TraceRays { .. }
        | Command::TraceRaysIndirect { .. }
        | Command::TraceRaysIndirect2 { .. } => {
            buffer.shader_writes = true;
        }
        _ => {}
    }
    buffer.updates.extend(updates);
    aggregate_resources(buffer, command);
    aggregate_queries(buffer, command);
}

fn aggregate_queries(buffer: &mut RecordingBuffer, command: &Command) {
    let (pool, indices): (&ObjectId, Vec<u32>) = match command {
        Command::BeginQuery { pool, query, .. }
        | Command::EndQuery { pool, query, .. }
        | Command::WriteTimestamp { pool, query, .. } => (pool, vec![*query]),
        Command::WriteAccelerationStructuresProperties {
            structures,
            pool,
            first,
            ..
        } => {
            let count = structures.len() as u32;
            (pool, (*first..first.saturating_add(count)).collect())
        }
        Command::ResetQueryPool { pool, first, count } => {
            if !pool.is_none()
                && let Some(indices) = buffer.queries.get_mut(pool)
            {
                let end = first.saturating_add(*count);
                indices.retain(|index| *index < *first || *index >= end);
            }
            return;
        }
        _ => return,
    };
    if pool.is_none() {
        return;
    }
    buffer.queries.entry(*pool).or_default().extend(indices);
}

fn aggregate_resources(buffer: &mut RecordingBuffer, command: &Command) {
    if matches!(command, Command::ExecuteCommands { .. }) {
        return;
    }
    collect_command_resources(command, &mut buffer.resources);
}

fn stencil_range(range: &SubresourceRange) -> SubresourceRange {
    SubresourceRange {
        aspect: ASPECT_STENCIL,
        ..*range
    }
}

pub fn view_range_shared(view: ObjectId) -> Option<(ObjectId, SubresourceRange)> {
    let pending = tables().pending_read();
    match pending.get(&view).map(|entry| &entry.object) {
        Some(Object::ImageView(image_view)) => Some((
            image_view.image,
            SubresourceRange {
                aspect: image_view.aspects,
                base_mip_level: image_view.base_mip_level,
                level_count: image_view.level_count,
                base_array_layer: image_view.base_array_layer,
                layer_count: image_view.layer_count,
            },
        )),
        _ => None,
    }
}

fn framebuffer_views_shared(framebuffer: ObjectId, attachments: &[ObjectId]) -> Vec<ObjectId> {
    if attachments.is_empty() {
        let pending = tables().pending_read();
        return match pending.get(&framebuffer).map(|entry| &entry.object) {
            Some(Object::Framebuffer(framebuffer)) => framebuffer.attachments.clone(),
            _ => Vec::new(),
        };
    }
    attachments.to_vec()
}

pub fn begin_recording_shared(
    command_buffer: vk::CommandBuffer,
    begin: Option<&vk::CommandBufferBeginInfo<'_>>,
) {
    if !tables().capturing() {
        return;
    }
    let handle = command_buffer.as_raw() as usize;
    let registered = {
        let buffers = tables().command_buffers_read();
        buffers.get(&handle).map(|data| (data.id, data.level))
    };
    let Some((id, level)) = registered else {
        crate::state::warning_now("capture began an unknown command buffer".to_owned());
        return;
    };
    if id.is_none() {
        return;
    }
    let recording = tables()
        .recording_sequence
        .fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        .checked_add(1)
        .expect("lampas recording ids exhausted");
    let begin = begin.map(|begin| RecordingBegin {
        usage: begin.flags.as_raw(),
        inheritance: (!begin.p_inheritance_info.is_null()).then(|| {
            let inheritance = unsafe { &*begin.p_inheritance_info };
            RecordingInheritance {
                render_pass: if inheritance.render_pass.as_raw() == 0 {
                    ObjectId::NONE
                } else {
                    crate::state::object_id_of(
                        ObjectKind::RenderPass,
                        inheritance.render_pass.as_raw() as usize,
                    )
                },
                subpass: inheritance.subpass,
                framebuffer: if inheritance.framebuffer.as_raw() == 0 {
                    ObjectId::NONE
                } else {
                    crate::state::object_id_of(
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
    let colors = begin
        .inheritance
        .as_ref()
        .map(|inheritance| {
            if !inheritance.render_pass.is_none() {
                ColorState::RenderPass {
                    render_pass: inheritance.render_pass,
                    subpass: inheritance.subpass,
                }
            } else {
                match &inheritance.rendering {
                    Some(rendering) => {
                        ColorState::InheritedFormats(rendering.color_formats.clone())
                    }
                    None => ColorState::Absent,
                }
            }
        })
        .unwrap_or(ColorState::Absent);
    let mut stream = ChunkSpool::new(&tables().spool);
    let record = Record::CommandBuffer {
        id,
        recording,
        level,
        begin: begin.clone(),
    };
    let payload = record
        .encode()
        .expect("lampas command buffer record encoding must succeed");
    stream
        .push(record.chunk_id(), record.category(), &payload)
        .expect("lampas capture stream append must succeed");
    let entry = Arc::new(Mutex::new(RecordingBuffer {
        recording,
        id,
        level,
        begin,
        stream,
        block: lampas_model::CommandBlockEncoder::new(recording),
        sink: tables().blockpipe.sink(recording),
        commands: 0,
        updates: Vec::new(),
        resources: Vec::new(),
        passes: Vec::new(),
        colors,
        children: BTreeSet::new(),
        descriptor_sets: BTreeSet::new(),
        descriptor_buffers: BTreeSet::new(),
        queries: BTreeMap::new(),
        indirect2: Vec::new(),
        range_arrays: Vec::new(),
        transfer_writes: Vec::new(),
        shader_writes: false,
        submitted: false,
    }));
    tables().recordings_write().insert(recording, entry.clone());
    {
        let mut write = tables().command_buffers_write();
        if let Some(data) = write.get_mut(&handle) {
            data.recording = recording;
            data.descriptor_buffers.clear();
            data.entry = Some(entry);
        }
        crate::state::invalidate_command_buffer(handle);
    }
}

pub fn reset_recording_shared(command_buffer: vk::CommandBuffer) {
    let handle = command_buffer.as_raw() as usize;
    {
        let mut write = tables().command_buffers_write();
        if let Some(data) = write.get_mut(&handle) {
            data.recording = 0;
            data.descriptor_buffers.clear();
            data.entry = None;
        }
        crate::state::invalidate_command_buffer(handle);
    }
    crate::state::layer().retain_recordings();
}

pub fn free_command_buffer_shared(command_buffer: vk::CommandBuffer) {
    let handle = command_buffer.as_raw() as usize;
    {
        let mut write = tables().command_buffers_write();
        write.remove(&handle);
        crate::state::invalidate_command_buffer(handle);
    }
}

pub fn recording_of_shared(command_buffer: vk::CommandBuffer) -> Option<Recording> {
    tables()
        .command_buffers_read()
        .get(&(command_buffer.as_raw() as usize))
        .filter(|data| data.recording != 0)
        .map(|data| Recording {
            buffer: data.id,
            recording: data.recording,
        })
}

pub fn set_descriptor_buffers_shared(
    command_buffer: vk::CommandBuffer,
    buffers: Vec<lampas_model::vulkan::DescriptorBufferBinding>,
) {
    if let Some(data) = tables()
        .command_buffers_write()
        .get_mut(&(command_buffer.as_raw() as usize))
    {
        data.descriptor_buffers = buffers;
    }
}

pub fn command_buffer_descriptor_buffers_shared(
    command_buffer: vk::CommandBuffer,
) -> Vec<lampas_model::vulkan::DescriptorBufferBinding> {
    tables()
        .command_buffers_read()
        .get(&(command_buffer.as_raw() as usize))
        .map(|data| data.descriptor_buffers.clone())
        .unwrap_or_default()
}

pub fn image_of_view_shared(view: ObjectId) -> Option<ObjectId> {
    match tables().resources_read().get(&view) {
        Some(ResourceEntry::View { image }) => Some(*image),
        _ => None,
    }
}

pub fn buffer_of_view_shared(view: ObjectId) -> Option<ObjectId> {
    match tables().resources_read().get(&view) {
        Some(ResourceEntry::BufferView { buffer }) => Some(*buffer),
        _ => None,
    }
}

fn collect_attachment_resources_shared(
    attachment: &lampas_model::vulkan::Attachment,
    used: &mut Vec<ObjectId>,
) {
    if let Some(image) = image_of_view_shared(attachment.view) {
        used.push(image);
    }
    if let Some(resolve) = attachment.resolve_view
        && let Some(image) = image_of_view_shared(resolve)
    {
        used.push(image);
    }
}

pub fn collect_binding_resources(
    bindings: &[lampas_model::vulkan::DescriptorBindingContent],
    used: &mut Vec<ObjectId>,
) {
    for binding in bindings {
        match &binding.content {
            lampas_model::vulkan::DescriptorContent::Buffer { buffer, .. } => {
                used.push(*buffer);
            }
            lampas_model::vulkan::DescriptorContent::Image { view, .. } => {
                if let Some(image) = image_of_view_shared(*view) {
                    used.push(image);
                }
            }
            lampas_model::vulkan::DescriptorContent::TexelBuffer { view } => {
                if let Some(buffer) = buffer_of_view_shared(*view) {
                    used.push(buffer);
                }
            }
            lampas_model::vulkan::DescriptorContent::TexelBufferRange { buffer, .. } => {
                used.push(*buffer);
            }
            lampas_model::vulkan::DescriptorContent::AccelerationStructure {
                acceleration_structure,
            } => {
                used.push(*acceleration_structure);
            }
            lampas_model::vulkan::DescriptorContent::InlineUniform { .. }
            | lampas_model::vulkan::DescriptorContent::Unused => {}
        }
    }
}

fn collect_command_resources(command: &Command, used: &mut Vec<ObjectId>) {
    if let Some(regions) = command.sbt_regions() {
        for region in regions {
            if !region.buffer.is_none() {
                used.push(region.buffer);
            }
        }
    }
    match command {
        Command::BindShaders { shaders, .. } => {
            used.extend(shaders.iter().copied().filter(|id| !id.is_none()));
        }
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
                let images = tables()
                    .framebuffer_images
                    .read()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(framebuffer)
                    .cloned()
                    .unwrap_or_default();
                used.extend(images);
            } else {
                for view in attachments {
                    if let Some(image) = image_of_view_shared(*view) {
                        used.push(image);
                    }
                }
            }
        }
        Command::BeginRendering {
            colors,
            depth,
            stencil,
            shading_rate,
            density_map,
            ..
        } => {
            for attachment in colors.iter().chain(depth.iter()).chain(stencil.iter()) {
                collect_attachment_resources_shared(attachment, used);
            }
            for rate in shading_rate
                .iter()
                .map(|rate| rate.view)
                .chain(density_map.iter().map(|rate| rate.view))
            {
                if let Some(image) = image_of_view_shared(rate) {
                    used.push(image);
                }
            }
        }
        Command::BindDescriptorSets { .. } => {}
        Command::SetDescriptorBufferOffsets { sets, .. } => {
            for set in sets {
                if !set.buffer.is_none() {
                    used.push(set.buffer);
                }
                if let Ok(resolved) = crate::state::resolve_descriptor_buffer_set_shared(
                    set.buffer, set.offset, set.layout,
                ) {
                    collect_binding_resources(&resolved.bindings, used);
                }
            }
        }
        Command::PushDescriptorSet { bindings, .. } => {
            collect_binding_resources(bindings, used);
        }
        Command::BindVertexBuffers { buffers, .. } => {
            used.extend(buffers.iter().map(|binding| binding.buffer));
        }
        Command::BindIndexBuffer { buffer, .. } => {
            used.push(*buffer);
        }
        Command::DrawIndirect { buffer, .. }
        | Command::DrawMeshTasksIndirect { buffer, .. }
        | Command::DispatchIndirect { buffer, .. } => {
            used.push(*buffer);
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
            used.push(*buffer);
            used.push(*count_buffer);
        }
        Command::CopyBuffer {
            source,
            destination,
            ..
        } => {
            used.push(*source);
            used.push(*destination);
        }
        Command::CopyBufferImage { buffer, image, .. } => {
            used.push(*buffer);
            used.push(*image);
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
            used.push(*source);
            used.push(*destination);
        }
        Command::ClearColorImage { image, .. } | Command::ClearDepthStencilImage { image, .. } => {
            used.push(*image);
        }
        Command::FillBuffer { buffer, .. } | Command::UpdateBuffer { buffer, .. } => {
            used.push(*buffer);
        }
        Command::Barrier {
            image_barriers,
            buffer_barriers,
            ..
        } => {
            used.extend(
                image_barriers
                    .iter()
                    .filter_map(|barrier| barrier.image)
                    .chain(buffer_barriers.iter().filter_map(|barrier| barrier.buffer))
                    .filter(|resource| !resource.is_none()),
            );
        }
        Command::WaitEvents { dependencies, .. } => {
            for dependency in dependencies {
                used.extend(
                    dependency
                        .image_barriers
                        .iter()
                        .filter_map(|barrier| barrier.image)
                        .chain(
                            dependency
                                .buffer_barriers
                                .iter()
                                .filter_map(|barrier| barrier.buffer),
                        )
                        .filter(|resource| !resource.is_none()),
                );
            }
        }
        Command::CopyQueryPoolResults { destination, .. } => {
            used.push(*destination);
        }
        Command::WriteAccelerationStructuresProperties {
            structures, pool, ..
        } => {
            used.extend(structures.iter().copied().filter(|id| !id.is_none()));
            used.push(*pool);
        }
        Command::SetRayTracingPipelineStackSize { .. } => {}
        Command::ConditionalRenderingBegin { buffer, .. } => {
            used.push(*buffer);
        }
        Command::TraceRaysIndirect { dispatch, .. } => {
            if !dispatch.buffer.is_none() {
                used.push(dispatch.buffer);
            }
        }
        Command::TraceRaysIndirect2 { dispatch } => {
            if !dispatch.buffer.is_none() {
                used.push(dispatch.buffer);
            }
        }
        Command::BuildAccelerationStructures { builds } => {
            for build in builds {
                if !build.destination.is_none() {
                    used.push(build.destination);
                }
                if let Some(source) = build.source.filter(|source| !source.is_none()) {
                    used.push(source);
                }
                for geometry in &build.geometries {
                    collect_geometry_resources(geometry, used);
                }
                if let Some((indirect, _)) = build.ranges.indirect()
                    && !indirect.address.buffer.is_none()
                {
                    used.push(indirect.address.buffer);
                }
            }
        }
        Command::CopyAccelerationStructure {
            source,
            destination,
            ..
        } => {
            used.push(*source);
            used.push(*destination);
        }
        Command::WriteBufferMarker { buffer, .. } => {
            used.push(*buffer);
        }
        Command::NextSubpass { .. }
        | Command::EndRenderPass
        | Command::EndRendering
        | Command::BindPipeline { .. }
        | Command::TraceRays { .. }
        | Command::ExecuteCommands { .. }
        | Command::PushConstants { .. }
        | Command::SetViewport { .. }
        | Command::SetScissor { .. }
        | Command::SetDeviceMask { .. }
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
    }
}
