use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_frame::{Capture, FrameOp};
use lampas_model::vulkan::{
    AccelerationStructureBuild, BufferBarrier, Command, ImageBarrier, MemoryBarrier, Object,
};

use crate::error::Error;

#[derive(Clone, Debug)]
pub enum BuildEvent {
    Build(Vec<AccelerationStructureBuild>),
    Barrier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct BuildPosition(pub u64, pub u32);

#[derive(Default)]
pub struct FrameScan {
    frame: u32,
    recordings: BTreeSet<u32>,
    events: BTreeMap<u32, Vec<BuildEvent>>,
    build_positions: std::collections::BTreeMap<u32, Vec<BuildPosition>>,
    write_positions: std::collections::BTreeMap<ObjectId, Vec<BuildPosition>>,
    positioned_builds: Vec<(BuildPosition, AccelerationStructureBuild)>,
}

impl FrameScan {
    pub fn load(capture: &Capture, frame: u32) -> Result<Self, Error> {
        let mut scan = Self {
            frame,
            ..Self::default()
        };
        if !needs_scan(capture) {
            return Ok(scan);
        }
        let mut pending: Vec<(u64, u32)> = capture
            .frame_ops_for(frame)
            .filter_map(|operation| match operation {
                FrameOp::Submit(submission) => Some(submission),
                _ => None,
            })
            .flat_map(|submission| {
                submission
                    .command_buffers
                    .iter()
                    .map(move |recording| (submission.sequence, recording.recording))
            })
            .collect();
        let mut clock: u32 = 0;
        while let Some((sequence, recording)) = pending.pop() {
            if !scan.recordings.insert(recording) || !capture.recordings.contains_key(&recording) {
                continue;
            }
            clock += 1;
            let base = BuildPosition(sequence, clock);
            let mut events = Vec::new();
            for (step, command) in capture.command_stream(recording)?.enumerate() {
                let command = command?;
                let position = BuildPosition(base.0, base.1.wrapping_add(step as u32));
                match &command {
                    Command::ExecuteCommands { command_buffers } => {
                        for child in command_buffers {
                            pending.push((sequence, child.recording));
                        }
                    }
                    Command::BuildAccelerationStructures { builds } => {
                        for build in builds {
                            scan.build_positions
                                .entry(build.destination.raw())
                                .or_default()
                                .push(position);
                            scan.positioned_builds.push((position, build.clone()));
                        }
                        events.push(BuildEvent::Build(builds.clone()));
                    }
                    Command::Barrier {
                        memory_barriers,
                        buffer_barriers,
                        image_barriers,
                        ..
                    } if orders_builds(memory_barriers, buffer_barriers, image_barriers) => {
                        events.push(BuildEvent::Barrier);
                    }
                    _ => {}
                }
                for target in write_targets(&command) {
                    scan.write_positions
                        .entry(target)
                        .or_default()
                        .push(position);
                }
            }
            scan.events.insert(recording, events);
        }
        Ok(scan)
    }

    pub fn empty(&self) -> bool {
        self.recordings.is_empty()
    }

    pub fn frame(&self) -> u32 {
        self.frame
    }

    pub fn recordings(&self) -> &BTreeSet<u32> {
        &self.recordings
    }

    pub fn builds(&self) -> Vec<&AccelerationStructureBuild> {
        self.events
            .values()
            .flatten()
            .filter_map(|event| match event {
                BuildEvent::Build(builds) => Some(builds.iter()),
                BuildEvent::Barrier => None,
            })
            .flatten()
            .collect()
    }

    pub fn built(&self) -> BTreeSet<ObjectId> {
        self.builds()
            .into_iter()
            .map(|build| build.destination)
            .collect()
    }

    pub fn events(&self) -> &BTreeMap<u32, Vec<BuildEvent>> {
        &self.events
    }
}

fn needs_scan(capture: &Capture) -> bool {
    !capture.acceleration_builds.is_empty()
        || capture.objects.iter().any(|entry| {
            matches!(
                &entry.object,
                Object::AccelerationStructure(_) | Object::RayTracingPipeline(_)
            )
        })
}

fn write_targets(command: &Command) -> Vec<ObjectId> {
    match command {
        Command::CopyBuffer { destination, .. } => vec![*destination],
        Command::CopyBufferImage {
            buffer,
            to_image: false,
            ..
        } => vec![*buffer],
        Command::CopyImage { destination, .. } => vec![*destination],
        Command::BlitImage { destination, .. } => vec![*destination],
        Command::ResolveImage { destination, .. } => vec![*destination],
        Command::ClearColorImage { image, .. } => vec![*image],
        Command::ClearDepthStencilImage { image, .. } => vec![*image],
        Command::FillBuffer { buffer, .. } => vec![*buffer],
        Command::UpdateBuffer { buffer, .. } => vec![*buffer],
        Command::CopyQueryPoolResults { destination, .. } => vec![*destination],
        Command::WriteBufferMarker { buffer, .. } => vec![*buffer],
        Command::CopyAccelerationStructure { destination, .. } => vec![*destination],
        Command::WriteAccelerationStructuresProperties { pool, .. } => vec![*pool],
        Command::CopyMemory { regions } => regions
            .iter()
            .map(|region| region.destination.buffer)
            .collect(),
        Command::CopyMemoryImage {
            to_image: false,
            regions,
            ..
        } => regions.iter().map(|region| region.buffer.buffer).collect(),
        Command::FillMemory { destination, .. } => vec![destination.buffer],
        Command::UpdateMemory { destination, .. } => vec![destination.buffer],
        Command::CopyQueryPoolResultsMemory { destination, .. } => vec![destination.buffer],
        Command::WriteMemoryMarker { destination, .. } => vec![destination.buffer],
        _ => Vec::new(),
    }
}

impl FrameScan {
    pub fn build_positions(&self) -> &std::collections::BTreeMap<u32, Vec<BuildPosition>> {
        &self.build_positions
    }

    pub fn write_positions(&self) -> &std::collections::BTreeMap<ObjectId, Vec<BuildPosition>> {
        &self.write_positions
    }

    pub fn positioned_builds(&self) -> &[(BuildPosition, AccelerationStructureBuild)] {
        &self.positioned_builds
    }
}

pub fn orders_builds(
    memory: &[MemoryBarrier],
    buffers: &[BufferBarrier],
    images: &[ImageBarrier],
) -> bool {
    let build = ash::vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw();
    let ordered = |barrier: &MemoryBarrier| {
        barrier.source_stage & build != 0 && barrier.destination_stage & build != 0
    };
    memory.iter().any(ordered)
        || buffers.iter().any(|barrier| {
            barrier.source_stage & build != 0 && barrier.destination_stage & build != 0
        })
        || images.iter().any(|barrier| {
            barrier.source_stage & build != 0 && barrier.destination_stage & build != 0
        })
}
