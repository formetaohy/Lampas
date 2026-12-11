use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use lampas_core::ObjectId;
use lampas_frame::{Capture, Frame, FrameOp};
use lampas_model::vulkan::Command;

use crate::oracle::Error;

pub struct Unit {
    pub key: (u32, u32),
    pub execution: u32,
    pub reads: Option<BTreeSet<ObjectId>>,
    pub writes: Option<BTreeSet<ObjectId>>,
}

#[derive(Clone, Debug)]
pub struct Selection {
    pub roots: BTreeSet<u32>,
    pub actions: BTreeSet<(u32, u32)>,
}

pub struct CapturePlan {
    pub capture: Capture,
    pub frame: u32,
    pub roots: Vec<u32>,
    pub children: BTreeMap<u32, BTreeSet<u32>>,
    pub closures: BTreeMap<u32, BTreeSet<u32>>,
    pub units: Vec<Unit>,
    pub structural: BTreeSet<ObjectId>,
    pub op_resources: BTreeSet<ObjectId>,
    pub frame_sequences: BTreeSet<u64>,
    pub fallback: bool,
}

impl CapturePlan {
    pub fn load(path: &Path, frame: Option<u32>) -> Result<Self, Error> {
        let capture = Capture::load_metadata(path).map_err(Error::Frame)?;
        let frame = capture
            .selected_frame(frame)
            .ok_or(Error::MissingFrame(frame.unwrap_or(0)))?;
        let mut roots: Vec<u32> = Vec::new();
        let mut seen = BTreeSet::new();
        let mut frame_sequences = BTreeSet::new();
        let mut op_resources = BTreeSet::new();
        for operation in capture.frame_ops_for(frame) {
            frame_sequences.insert(operation.sequence());
            match operation {
                FrameOp::Submit(submission) => {
                    for recording in &submission.command_buffers {
                        if seen.insert(recording.recording) {
                            roots.push(recording.recording);
                        }
                    }
                }
                FrameOp::Acquire(acquire) => {
                    insert_resource(&mut op_resources, acquire.image);
                }
                FrameOp::Present(present) => {
                    for entry in &present.swapchains {
                        insert_resource(&mut op_resources, entry.image);
                    }
                }
                FrameOp::HostWrite(write) => {
                    insert_resource(&mut op_resources, write.memory);
                    insert_resource(&mut op_resources, write.resource);
                }
                FrameOp::HostImage(image) => match &image.op {
                    lampas_model::vulkan::HostImageOp::Transition(transitions) => {
                        for transition in transitions {
                            insert_resource(&mut op_resources, transition.image);
                        }
                    }
                    lampas_model::vulkan::HostImageOp::Upload(writes) => {
                        for write in writes {
                            insert_resource(&mut op_resources, write.image);
                        }
                    }
                    lampas_model::vulkan::HostImageOp::Download(ranges) => {
                        for range in ranges {
                            insert_resource(&mut op_resources, range.image);
                        }
                    }
                    lampas_model::vulkan::HostImageOp::Copy(regions) => {
                        for region in regions {
                            insert_resource(&mut op_resources, region.source);
                            insert_resource(&mut op_resources, region.destination);
                        }
                    }
                },
                FrameOp::SparseBind(bind) => {
                    for batch in bind.buffers.iter().chain(&bind.opaque_images) {
                        insert_resource(&mut op_resources, batch.resource);
                        for memory in batch.binds.iter().filter_map(|bind| bind.memory) {
                            insert_resource(&mut op_resources, memory);
                        }
                    }
                    for batch in &bind.images {
                        insert_resource(&mut op_resources, batch.resource);
                        for memory in batch.binds.iter().filter_map(|bind| bind.memory) {
                            insert_resource(&mut op_resources, memory);
                        }
                    }
                }
                FrameOp::HostEvent(_) | FrameOp::EventStates(_) | FrameOp::QueryPoolReset(_) => {}
            }
        }
        let mut children: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for recording in capture.recordings.keys().copied().collect::<Vec<_>>() {
            let mut set = BTreeSet::new();
            if let Ok(mut stream) = capture.command_stream(recording) {
                while let Some(command) = stream.next_command() {
                    let Ok(command) = command else {
                        break;
                    };
                    if let Command::ExecuteCommands { command_buffers } = &*command {
                        for child in command_buffers {
                            set.insert(child.recording);
                        }
                    }
                }
            }
            children.insert(recording, set);
        }
        let mut closures: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for root in capture.recordings.keys() {
            let mut closure = BTreeSet::new();
            let mut pending = vec![*root];
            while let Some(recording) = pending.pop() {
                if !closure.insert(recording) {
                    continue;
                }
                if let Some(set) = children.get(&recording) {
                    pending.extend(set.iter().copied());
                }
            }
            closure.remove(root);
            closures.insert(*root, closure);
        }
        let mut live: BTreeSet<u32> = BTreeSet::new();
        for root in &roots {
            live.insert(*root);
            if let Some(closure) = closures.get(root) {
                live.extend(closure.iter().copied());
            }
        }
        for id in capture.buffer_addresses.keys() {
            op_resources.insert(*id);
        }
        let mut stream_actions = BTreeSet::new();
        for recording in live.iter().copied() {
            let Ok(mut stream) = capture.command_stream(recording) else {
                continue;
            };
            let mut ordinal = 0usize;
            while let Some(command) = stream.next_command() {
                let Ok(command) = command else {
                    break;
                };
                if command.is_action() {
                    stream_actions.insert((recording, ordinal as u32));
                }
                ordinal += 1;
            }
        }
        let mut units: BTreeMap<(u32, u32), Unit> = BTreeMap::new();
        let mut structural = BTreeSet::new();
        let mut fallback = false;
        match Frame::build(&capture, frame) {
            Ok(model) => {
                let mut order = 0u32;
                for event in &model.events {
                    let Some(key) = event.command else {
                        absorb(&mut structural, event);
                        continue;
                    };
                    if !stream_actions.contains(&key) {
                        absorb(&mut structural, event);
                        continue;
                    }
                    let unit = units.entry(key).or_insert_with(|| Unit {
                        key,
                        execution: 0,
                        reads: Some(BTreeSet::new()),
                        writes: Some(BTreeSet::new()),
                    });
                    unit.execution = order;
                    order = order.saturating_add(1);
                    let reads = unit.reads.get_or_insert_with(BTreeSet::new);
                    let writes = unit.writes.get_or_insert_with(BTreeSet::new);
                    for edge in &event.edges {
                        if edge.access.writes() {
                            insert_resource(writes, edge.resource);
                        }
                        if edge.access.reads() {
                            insert_resource(reads, edge.resource);
                        }
                    }
                }
                for key in &stream_actions {
                    if !units.contains_key(key) {
                        fallback = true;
                        units.insert(
                            *key,
                            Unit {
                                key: *key,
                                execution: u32::MAX,
                                reads: None,
                                writes: None,
                            },
                        );
                    }
                }
            }
            Err(_) => {
                fallback = true;
                for key in stream_actions.iter().copied() {
                    units.insert(
                        key,
                        Unit {
                            key,
                            execution: u32::MAX,
                            reads: None,
                            writes: None,
                        },
                    );
                }
                structural = capture.objects.iter().map(|entry| entry.id).collect();
            }
        }
        let mut ordered: Vec<Unit> = units.into_values().collect();
        ordered.sort_by_key(|unit| (unit.execution, unit.key));
        for (index, unit) in ordered.iter_mut().enumerate() {
            unit.execution = index as u32;
        }
        Ok(Self {
            capture,
            frame,
            roots,
            children,
            closures,
            units: ordered,
            structural,
            op_resources,
            frame_sequences,
            fallback,
        })
    }

    pub fn frame(&self) -> u32 {
        self.frame
    }

    pub fn kept_recordings(&self, roots: &BTreeSet<u32>) -> BTreeSet<u32> {
        let mut kept = BTreeSet::new();
        for root in roots {
            kept.insert(*root);
            if let Some(closure) = self.closures.get(root) {
                kept.extend(closure.iter().copied());
            }
        }
        kept
    }

    pub fn full(&self) -> Selection {
        Selection {
            roots: self.roots.iter().copied().collect(),
            actions: self.units.iter().map(|unit| unit.key).collect(),
        }
    }

    pub fn selection_from_roots(&self, roots: &BTreeSet<u32>) -> Selection {
        let recordings = self.kept_recordings(roots);
        Selection {
            roots: roots.clone(),
            actions: self
                .units
                .iter()
                .filter(|unit| recordings.contains(&unit.key.0))
                .map(|unit| unit.key)
                .collect(),
        }
    }

    pub fn live_resources(&self, selection: &Selection) -> BTreeSet<ObjectId> {
        let mut live = self.structural.clone();
        live.extend(self.op_resources.iter().copied());
        if self.fallback {
            for entry in self.capture.objects.iter() {
                live.insert(entry.id);
            }
            return self.expand_memory(live);
        }
        for unit in &self.units {
            if !selection.actions.contains(&unit.key) {
                continue;
            }
            match (&unit.reads, &unit.writes) {
                (Some(reads), Some(writes)) => {
                    live.extend(reads.iter().copied());
                    live.extend(writes.iter().copied());
                }
                _ => {
                    for entry in self.capture.objects.iter() {
                        live.insert(entry.id);
                    }
                    return self.expand_memory(live);
                }
            }
        }
        self.expand_memory(live)
    }

    fn expand_memory(&self, live: BTreeSet<ObjectId>) -> BTreeSet<ObjectId> {
        let mut expanded = live;
        for entry in self.capture.objects.iter() {
            if !expanded.contains(&entry.id) {
                continue;
            }
            if let Some(memory) = entry.object.memory().and_then(|binding| binding.memory)
                && !memory.is_none()
            {
                expanded.insert(memory);
            }
        }
        expanded
    }
}

fn absorb(structural: &mut BTreeSet<ObjectId>, event: &lampas_frame::Event) {
    for edge in &event.edges {
        insert_resource(structural, edge.resource);
    }
    for sync in &event.syncs {
        insert_resource(structural, sync.resource);
    }
    for target in &event.targets {
        insert_resource(structural, *target);
    }
    if let Some(target) = event.depth_target {
        insert_resource(structural, target);
    }
}

fn insert_resource(set: &mut BTreeSet<ObjectId>, id: ObjectId) {
    if !id.is_none() {
        set.insert(id);
    }
}
