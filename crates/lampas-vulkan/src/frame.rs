use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use ash::vk::{self, Handle};
use lampas_capture::ChunkStream;
use lampas_core::ObjectId;
use lampas_model::Record;
use lampas_model::vulkan::{
    Command, Content, ImageState, Object, Present, Recording, SemaphoreSignal, Submission,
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

    pub fn begin_recording(&mut self, command_buffer: vk::CommandBuffer) {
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
        self.recording_sequence = self
            .recording_sequence
            .checked_add(1)
            .expect("lampas recording ids exhausted");
        let recording = self.recording_sequence;
        let mut stream = ChunkStream::new();
        Self::push_into(
            &mut stream,
            Record::CommandBuffer {
                id,
                recording,
                level,
            },
            "lampas command buffer record encoding must succeed",
        );
        self.recordings.insert(recording, Arc::new(stream));
        if let Some(data) = self.command_buffers.get_mut(&handle) {
            data.recording = recording;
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
                    if !self.content.take(id, "buffer", size) {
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
                    if matches!(
                        format,
                        lampas_image::PixelFormat::Depth24UnormStencil8
                            | lampas_image::PixelFormat::Depth32FloatStencil8
                    ) {
                        warnings.push(format!(
                            "image #{id} uses a combined depth stencil format that lampas cannot snapshot"
                        ));
                        continue;
                    }
                    if layout == UNDEFINED_LAYOUT || (!swapchain && !self.image_is_bound(id)) {
                        continue;
                    }
                    let Some(handle) = self.handles.get(&id).copied() else {
                        continue;
                    };
                    let bytes = format.size_of_extent(extent, mip_levels, array_layers);
                    if !self.content.take(id, "image", bytes) {
                        continue;
                    }
                    grouped.entry(device).or_default().1.push(ImageRequest {
                        id,
                        image: vk::Image::from_raw(handle as u64),
                        format,
                        extent,
                        mip_levels,
                        array_layers,
                        layout,
                    });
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
                buffers,
                images,
            });
        }
        if snapshots.is_empty() {
            warnings.push(if flush {
                "the flushed capture saved no resource content because the recorded resources no longer existed"
                    .to_owned()
            } else {
                "the capture saved no resource content".to_owned()
            });
        }
        CaptureJob {
            snapshots,
            warnings,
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

    pub fn complete(&mut self, contents: Vec<Content>, warnings: Vec<String>) {
        for message in warnings {
            self.warning(message);
        }
        for content in contents {
            let summary = Record::ContentSummary {
                resource: content.resource(),
                bytes: content.byte_len(),
            };
            let payload = summary
                .encode()
                .expect("lampas content summary encoding must succeed");
            self.contents
                .push(summary.chunk_id(), &payload)
                .expect("lampas content summary append must succeed");
            let record = Record::Content(content);
            let payload = record
                .encode()
                .expect("lampas content encoding must succeed");
            self.contents
                .push(record.chunk_id(), &payload)
                .expect("lampas content stream append must succeed");
        }
        self.finish();
    }

    fn ensure_frame_open(&mut self) {
        if self.frame_open {
            return;
        }
        self.frame_mark = self.frames.mark();
        self.extend_frame_stream(Record::FrameBegin(self.present_count + 1));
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
            let index = self.present_count.max(1);
            self.extend_frame_stream(Record::FrameEnd(index));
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
        self.referenced.clear();
        self.last_referenced.clear();
    }
}
