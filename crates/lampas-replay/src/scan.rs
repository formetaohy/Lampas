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

#[derive(Default)]
pub struct FrameScan {
    frame: u32,
    recordings: BTreeSet<u32>,
    events: BTreeMap<u32, Vec<BuildEvent>>,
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
        let mut pending: Vec<u32> = capture
            .frame_ops_for(frame)
            .filter_map(|operation| match operation {
                FrameOp::Submit(submission) => Some(submission),
                _ => None,
            })
            .flat_map(|submission| submission.command_buffers.iter())
            .map(|recording| recording.recording)
            .collect();
        while let Some(recording) = pending.pop() {
            if !scan.recordings.insert(recording) || !capture.recordings.contains_key(&recording) {
                continue;
            }
            let mut events = Vec::new();
            for command in capture.command_stream(recording)? {
                match &command? {
                    Command::ExecuteCommands { command_buffers } => {
                        for child in command_buffers {
                            pending.push(child.recording);
                        }
                    }
                    Command::BuildAccelerationStructures { builds } => {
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
