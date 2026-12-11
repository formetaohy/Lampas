use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_frame::{Capture, FrameOp};
use lampas_model::vulkan::{
    AccelerationStructureBuild, BufferBarrier, BuildGeometry, BuildRange, Command, Content,
    ContentSnapshot, ContentStage, ImageBarrier, IndirectBuild, MemoryBarrier, Object,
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
    write_positions: std::collections::BTreeMap<ObjectId, Vec<BuildPosition>>,
    positioned_builds: Vec<(BuildPosition, AccelerationStructureBuild)>,
    unpositioned_writers: BTreeSet<ObjectId>,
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
            let mut stream = capture.command_stream(recording)?;
            let mut step = 0u32;
            while let Some(command) = stream.next_command() {
                let command = command?;
                let offset = base.1.checked_add(step).ok_or_else(|| {
                    Error::UnsupportedCapture(format!(
                        "acceleration structure build positions in recording {recording} overflow their own addressing"
                    ))
                })?;
                let position = BuildPosition(base.0, offset);
                step += 1;
                match &*command {
                    Command::ExecuteCommands { command_buffers } => {
                        for child in command_buffers {
                            pending.push((sequence, child.recording));
                        }
                    }
                    Command::BuildAccelerationStructures { builds } => {
                        for build in builds {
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
        let frame_model = lampas_frame::Frame::build(capture, frame)?;
        for event in &frame_model.events {
            if !matches!(
                event.kind,
                lampas_frame::EventKind::Draw | lampas_frame::EventKind::Dispatch
            ) {
                continue;
            }
            for edge in &event.edges {
                if edge.access.writes() && !edge.resource.is_none() {
                    scan.unpositioned_writers.insert(edge.resource);
                }
            }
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
    pub fn write_positions(&self) -> &std::collections::BTreeMap<ObjectId, Vec<BuildPosition>> {
        &self.write_positions
    }

    pub fn positioned_builds(&self) -> &[(BuildPosition, AccelerationStructureBuild)] {
        &self.positioned_builds
    }

    pub fn unpositioned_writers(&self) -> &BTreeSet<ObjectId> {
        &self.unpositioned_writers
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

pub fn acceleration_addresses(capture: &Capture) -> BTreeMap<u64, ObjectId> {
    capture
        .objects
        .iter()
        .filter_map(|entry| match &entry.object {
            Object::AccelerationStructure(structure) if structure.device_address != 0 => {
                Some((structure.device_address, entry.id))
            }
            _ => None,
        })
        .collect()
}

pub fn indirect_build_range(
    indirect: &IndirectBuild,
    index: usize,
    data: &[u8],
) -> Result<BuildRange, Error> {
    let base = (index as u64)
        .checked_mul(u64::from(indirect.stride))
        .and_then(|shift| indirect.address.offset.checked_add(shift))
        .ok_or_else(|| {
            Error::UnsupportedCapture(format!(
                "buffer #{} holds indirect build ranges whose geometry {index} offset overflows its own byte space",
                indirect.address.buffer.raw()
            ))
        })?;
    let start = usize::try_from(base).map_err(|_| {
        Error::UnsupportedCapture(format!(
            "buffer #{} holds indirect build ranges whose geometry {index} offset {base} exceeds this address space",
            indirect.address.buffer.raw()
        ))
    })?;
    if start.saturating_add(16) > data.len() {
        return Err(Error::UnsupportedCapture(format!(
            "buffer #{} holds indirect build ranges shorter than geometry {index} of a ray tracing build, so acceleration structure instances cannot be rebuilt",
            indirect.address.buffer.raw()
        )));
    }
    let word = |offset: usize| {
        u32::from_le_bytes(
            data[start + offset..start + offset + 4]
                .try_into()
                .expect("four bytes"),
        )
    };
    Ok(BuildRange {
        primitive_count: word(0),
        primitive_offset: word(4),
        first_vertex: word(8),
        transform_offset: word(12),
    })
}

pub fn instance_references(
    build: &AccelerationStructureBuild,
    index: usize,
    range: BuildRange,
    data: &[u8],
) -> Result<Vec<u64>, Error> {
    let mut references = Vec::new();
    let Some(BuildGeometry::Instances { instances, .. }) = build.geometries.get(index) else {
        return Ok(references);
    };
    let overflow = || {
        Error::UnsupportedCapture(format!(
            "acceleration structure #{} geometry {index} instance addressing overflows its own byte space, so replay cannot prove its instance references",
            build.destination.raw()
        ))
    };
    let base = instances
        .offset
        .checked_add(u64::from(range.primitive_offset))
        .ok_or_else(overflow)?;
    for instance in 0..u64::from(range.primitive_count) {
        let position = instance
            .checked_mul(64)
            .and_then(|shift| base.checked_add(shift))
            .and_then(|start| start.checked_add(56))
            .ok_or_else(overflow)?;
        let position = usize::try_from(position).map_err(|_| overflow())?;
        let end = position.checked_add(8).ok_or_else(overflow)?;
        let bytes = data.get(position..end).ok_or_else(|| {
            Error::UnsupportedCapture(format!(
                "acceleration structure #{} geometry {index} instance {instance} reads at offset {position}, beyond the {} captured instance bytes, so replay cannot prove its instance references",
                build.destination.raw(),
                data.len()
            ))
        })?;
        let reference = u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
        if reference != 0 {
            references.push(reference);
        }
    }
    Ok(references)
}

fn instance_snapshot(
    capture: &Capture,
    frame: u32,
    buffer: ObjectId,
    stage: ContentStage,
) -> Option<&ContentSnapshot> {
    capture.resource_content(frame, buffer)?.at(stage)
}

fn instance_data(
    capture: &Capture,
    frame: u32,
    buffer: ObjectId,
    stage: ContentStage,
) -> Option<&[u8]> {
    let snapshot = instance_snapshot(capture, frame, buffer, stage)?;
    let Content::Buffer { data, .. } = &snapshot.content else {
        return None;
    };
    Some(data.as_slice())
}

fn stage_name(stage: ContentStage) -> &'static str {
    match stage {
        ContentStage::Start => "start-of-frame",
        ContentStage::End => "end-of-frame",
    }
}

pub fn require_instance_data<'a>(
    capture: &'a Capture,
    frame: u32,
    structure: ObjectId,
    buffer: ObjectId,
    stage: ContentStage,
    built: &str,
) -> Result<&'a [u8], Error> {
    let snapshot = instance_snapshot(capture, frame, buffer, stage).ok_or_else(|| {
        Error::UnsupportedCapture(format!(
            "acceleration structure #{structure} was built {built} from instance buffer #{buffer}, but the capture holds no {} snapshot of that buffer to prove the built content",
            stage_name(stage)
        ))
    })?;
    if !snapshot.is_complete() {
        let reasons = snapshot
            .completeness
            .gaps
            .iter()
            .map(|gap| gap.describe())
            .collect::<Vec<_>>()
            .join("; ");
        return Err(Error::UnsupportedCapture(format!(
            "acceleration structure #{structure} was built {built} from instance buffer #{buffer}, but the {} snapshot of that buffer is incomplete because {reasons}, so the built content is unproven",
            stage_name(stage)
        )));
    }
    let Content::Buffer { data, .. } = &snapshot.content else {
        return Err(Error::UnsupportedCapture(format!(
            "acceleration structure #{structure} was built {built} from instance buffer #{buffer}, but the capture holds no {} snapshot of that buffer to prove the built content",
            stage_name(stage)
        )));
    };
    Ok(data.as_slice())
}

pub fn proven_instance_references(
    capture: &Capture,
    frame: u32,
    structure: ObjectId,
    build: &AccelerationStructureBuild,
    index: usize,
    built: &str,
    stage_for: &dyn Fn(ObjectId) -> Result<ContentStage, Error>,
) -> Result<Vec<u64>, Error> {
    let Some(BuildGeometry::Instances { instances, .. }) = build.geometries.get(index) else {
        return Ok(Vec::new());
    };
    let instances = *instances;
    let stage = stage_for(instances.buffer)?;
    let data = require_instance_data(capture, frame, structure, instances.buffer, stage, built)?;
    let range = if let Some((indirect, _)) = build.ranges.indirect() {
        let range_stage = stage_for(indirect.address.buffer)?;
        let range_data = require_instance_data(
            capture,
            frame,
            structure,
            indirect.address.buffer,
            range_stage,
            built,
        )?;
        indirect_build_range(&indirect, index, range_data)?
    } else {
        build.ranges.range(index).ok_or_else(|| {
            Error::UnsupportedCapture(format!(
                "acceleration structure #{} geometry {index} carries no build range, so replay cannot prove which instances it refers to",
                build.destination.raw()
            ))
        })?
    };
    instance_references(build, index, range, data)
}

pub fn build_instance_stage(
    writes: &[BuildPosition],
    position: BuildPosition,
    structure: ObjectId,
    buffer: ObjectId,
    unpositioned_writer: bool,
) -> Result<ContentStage, Error> {
    if unpositioned_writer {
        return Err(Error::UnsupportedCapture(format!(
            "acceleration structure #{structure} instance buffer #{buffer} is written by a shader command whose position relative to its build the capture does not prove, so replay cannot prove the build-time content of that buffer"
        )));
    }
    let before = writes.iter().any(|write| *write < position);
    let after = writes.iter().any(|write| *write > position);
    match (before, after) {
        (true, true) => Err(Error::UnsupportedCapture(format!(
            "an instance buffer of acceleration structure #{structure} is rewritten on both sides of its build in the captured frame, and the capture holds no intermediate snapshot to prove the build-time content"
        ))),
        (false, true) => Ok(ContentStage::Start),
        _ => Ok(ContentStage::End),
    }
}

fn prestate_instance_stage(
    capture: &Capture,
    frame: u32,
    rewritten: bool,
    structure: ObjectId,
    buffer: ObjectId,
    unpositioned_writer: bool,
) -> Result<ContentStage, Error> {
    if instance_data(capture, frame, buffer, ContentStage::Start).is_some() {
        return Ok(ContentStage::Start);
    }
    if unpositioned_writer {
        return Err(Error::UnsupportedCapture(format!(
            "acceleration structure #{structure} was built before the captured frame from instance buffer #{buffer}, but the capture holds no start-of-frame snapshot of that buffer and a shader command writes that buffer inside the captured frame without a proven position, so no snapshot proves the built content"
        )));
    }
    if !rewritten && instance_data(capture, frame, buffer, ContentStage::End).is_some() {
        return Ok(ContentStage::End);
    }
    Err(Error::UnsupportedCapture(format!(
        "acceleration structure #{structure} was built before the captured frame from instance buffer #{buffer}, but the capture holds no start-of-frame snapshot of that buffer to prove the built content"
    )))
}

fn collect_references(
    needed: &mut BTreeSet<ObjectId>,
    structure: ObjectId,
    references: &[u64],
    addresses: &BTreeMap<u64, ObjectId>,
) -> Result<(), Error> {
    for reference in references {
        let Some(id) = addresses.get(reference).copied() else {
            return Err(Error::UnsupportedCapture(format!(
                "an instance in acceleration structure #{structure} refers to device address {reference:#x}, which the capture never recorded for an acceleration structure"
            )));
        };
        if id != structure {
            needed.insert(id);
        }
    }
    Ok(())
}

pub fn acceleration_dependencies(
    capture: &Capture,
    frame: u32,
    positioned: &[(BuildPosition, AccelerationStructureBuild)],
    write_positions: &BTreeMap<ObjectId, Vec<BuildPosition>>,
    unpositioned_writers: &BTreeSet<ObjectId>,
) -> Result<BTreeMap<ObjectId, BTreeSet<ObjectId>>, Error> {
    let addresses = acceleration_addresses(capture);
    let mut dependencies: BTreeMap<ObjectId, BTreeSet<ObjectId>> = BTreeMap::new();
    for (structure, chain) in &capture.acceleration_builds {
        let needed = dependencies.entry(*structure).or_default();
        for build in chain {
            let stage_for = |buffer: ObjectId| {
                let rewritten = write_positions
                    .get(&buffer)
                    .is_some_and(|writes| !writes.is_empty());
                prestate_instance_stage(
                    capture,
                    frame,
                    rewritten,
                    *structure,
                    buffer,
                    unpositioned_writers.contains(&buffer),
                )
            };
            for (index, geometry) in build.geometries.iter().enumerate() {
                let BuildGeometry::Instances { .. } = geometry else {
                    continue;
                };
                let references = proven_instance_references(
                    capture,
                    frame,
                    *structure,
                    build,
                    index,
                    "before the captured frame",
                    &stage_for,
                )?;
                collect_references(needed, *structure, &references, &addresses)?;
            }
        }
    }
    for (position, build) in positioned {
        let needed = dependencies.entry(build.destination).or_default();
        let stage_for = |buffer: ObjectId| {
            let writes = write_positions
                .get(&buffer)
                .map(Vec::as_slice)
                .unwrap_or_default();
            build_instance_stage(
                writes,
                *position,
                build.destination,
                buffer,
                unpositioned_writers.contains(&buffer),
            )
        };
        for (index, geometry) in build.geometries.iter().enumerate() {
            let BuildGeometry::Instances { .. } = geometry else {
                continue;
            };
            let references = proven_instance_references(
                capture,
                frame,
                build.destination,
                build,
                index,
                "in the captured frame",
                &stage_for,
            )?;
            collect_references(needed, build.destination, &references, &addresses)?;
        }
    }
    Ok(dependencies)
}
