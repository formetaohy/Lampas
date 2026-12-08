use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{BuildGeometry, Command, Content, Object, SbtRegion};

use crate::error::Error;
use crate::object::Scene;

const INSTANCE_BYTES: u64 = 64;
const INSTANCE_REFERENCE_OFFSET: u64 = 56;

#[derive(Clone, Copy, Debug)]
enum PatchKind {
    Handle,
    Reference,
}

#[derive(Clone, Copy, Debug)]
struct PatchPosition {
    offset: u64,
    kind: PatchKind,
}

pub struct Patcher {
    handles: BTreeMap<Vec<u8>, Vec<u8>>,
    handle_size: usize,
    positions: BTreeMap<ObjectId, Vec<PatchPosition>>,
    references: BTreeMap<u64, u64>,
}

impl Patcher {
    pub fn build(
        capture: &Capture,
        frame: u32,
        scene: &Scene,
        recordings: &BTreeSet<u32>,
    ) -> Result<Self, Error> {
        let mut handles = BTreeMap::new();
        let mut handle_size = 0usize;
        for table in scene.ray_tracing_handles.values() {
            if table.handle_size == 0 {
                continue;
            }
            if handle_size != 0 && handle_size != table.handle_size {
                return Err(Error::UnsupportedCapture(format!(
                    "ray tracing pipelines report shader group handles of {handle_size} and {} bytes, which replay cannot rewrite with one table",
                    table.handle_size
                )));
            }
            handle_size = table.handle_size;
            for (shot, replay) in table
                .captured
                .chunks_exact(table.handle_size)
                .zip(table.replay.chunks_exact(table.handle_size))
            {
                handles.insert(shot.to_vec(), replay.to_vec());
            }
        }
        let mut references = BTreeMap::new();
        for (id, structure) in &scene.acceleration_structures {
            let Some(Object::AccelerationStructure(captured)) =
                capture.objects.get(*id).map(|entry| &entry.object)
            else {
                continue;
            };
            if captured.device_address != 0 {
                references.insert(captured.device_address, structure.address);
            }
        }
        let mut positions: BTreeMap<ObjectId, Vec<PatchPosition>> = BTreeMap::new();
        for recording in recordings {
            if !capture.recordings.contains_key(recording) {
                continue;
            }
            for command in capture.command_stream(*recording)? {
                let command = command?;
                if let Some(regions) = command.sbt_regions() {
                    for region in regions {
                        let Some(table) = table_positions(region) else {
                            continue;
                        };
                        positions
                            .entry(region.buffer)
                            .or_default()
                            .extend(table.into_iter().map(|offset| PatchPosition {
                                offset,
                                kind: PatchKind::Handle,
                            }));
                    }
                    continue;
                }
                if let Command::BuildAccelerationStructures { builds } = &command {
                    for build in builds {
                        instance_positions(build, &mut positions);
                    }
                }
            }
        }
        for chain in capture.acceleration_builds.values() {
            for build in chain {
                instance_positions(build, &mut positions);
            }
        }
        propagate_copies(capture, recordings, &mut positions)?;
        verify_contents(capture, frame, &positions, handle_size)?;
        Ok(Self {
            handles,
            handle_size,
            positions,
            references,
        })
    }

    pub fn patch(&self, buffer: ObjectId, base: u64, data: &mut [u8]) {
        let Some(positions) = self.positions.get(&buffer) else {
            return;
        };
        for position in positions {
            self.apply(*position, base, data);
        }
    }

    pub fn patch_bytes(&self, buffer: ObjectId, offset: u64, data: &mut [u8]) {
        self.patch(buffer, offset, data);
    }

    pub fn covers(&self, buffer: ObjectId) -> bool {
        self.positions.contains_key(&buffer)
    }

    fn apply(&self, position: PatchPosition, base: u64, data: &mut [u8]) {
        let Some(relative) = position.offset.checked_sub(base) else {
            return;
        };
        let Ok(relative) = usize::try_from(relative) else {
            return;
        };
        match position.kind {
            PatchKind::Handle => {
                let size = self.handle_size;
                if size == 0 {
                    return;
                }
                let Some(slice) = data.get_mut(relative..relative + size) else {
                    return;
                };
                let Some(replacement) = self.handles.get(slice) else {
                    return;
                };
                slice.copy_from_slice(replacement);
            }
            PatchKind::Reference => {
                let Some(bytes) = data.get_mut(relative..relative + 8) else {
                    return;
                };
                let reference = u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
                let Some(replacement) = self.references.get(&reference) else {
                    return;
                };
                bytes.copy_from_slice(&replacement.to_le_bytes());
            }
        }
    }
}

fn instance_positions(
    build: &lampas_model::vulkan::AccelerationStructureBuild,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) {
    for geometry in &build.geometries {
        let BuildGeometry::Instances {
            instances, range, ..
        } = geometry
        else {
            continue;
        };
        let base = instances.offset + u64::from(range.primitive_offset);
        positions.entry(instances.buffer).or_default().extend(
            (0..u64::from(range.primitive_count)).map(|index| PatchPosition {
                offset: base + index * INSTANCE_BYTES + INSTANCE_REFERENCE_OFFSET,
                kind: PatchKind::Reference,
            }),
        );
    }
}

fn table_positions(region: &SbtRegion) -> Option<Vec<u64>> {
    if region.buffer.is_none() || region.size == 0 {
        return None;
    }
    match region.stride {
        0 => Some(vec![region.offset]),
        stride => {
            let count = region.size / stride;
            Some(
                (0..count)
                    .map(|index| region.offset + index * stride)
                    .collect(),
            )
        }
    }
}

fn verify_contents(
    capture: &Capture,
    frame: u32,
    positions: &BTreeMap<ObjectId, Vec<PatchPosition>>,
    handle_size: usize,
) -> Result<(), Error> {
    for buffer in positions.keys() {
        let snapshot = capture
            .resource_content(frame, *buffer)
            .and_then(|content| content.start.as_ref());
        if !snapshot.is_some_and(|snapshot| snapshot.complete) {
            return Err(Error::MissingContent(*buffer));
        }
        let Content::Buffer { data, .. } = &snapshot.expect("checked content").content else {
            continue;
        };
        for position in &positions[buffer] {
            let width = match position.kind {
                PatchKind::Handle => handle_size.max(8),
                PatchKind::Reference => 8,
            };
            let Ok(offset) = usize::try_from(position.offset) else {
                return Err(Error::UnsupportedCapture(format!(
                    "buffer #{buffer} needs patching at offset {}, beyond any captured content",
                    position.offset
                )));
            };
            if offset + width <= data.len() {
                continue;
            }
            return Err(Error::UnsupportedCapture(format!(
                "buffer #{buffer} needs patching at offset {offset}, beyond its {} captured bytes",
                data.len()
            )));
        }
    }
    Ok(())
}

fn propagate_copies(
    capture: &Capture,
    recordings: &BTreeSet<u32>,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) -> Result<(), Error> {
    let mut changed = true;
    while changed {
        changed = false;
        for recording in recordings {
            if !capture.recordings.contains_key(recording) {
                continue;
            }
            for command in capture.command_stream(*recording)? {
                let command = command?;
                let Command::CopyBuffer {
                    source,
                    destination,
                    regions,
                } = &command
                else {
                    continue;
                };
                let Some(destination_positions) = positions.get(destination).cloned() else {
                    continue;
                };
                for region in regions {
                    let start = region.destination_offset;
                    let end = start.saturating_add(region.size);
                    let mapped: Vec<PatchPosition> = destination_positions
                        .iter()
                        .filter(|position| position.offset >= start && position.offset < end)
                        .map(|position| PatchPosition {
                            offset: region.source_offset + (position.offset - start),
                            kind: position.kind,
                        })
                        .collect();
                    if mapped.is_empty() {
                        continue;
                    }
                    let entry = positions.entry(*source).or_default();
                    let known: BTreeSet<(u64, u8)> = entry
                        .iter()
                        .map(|position| {
                            (
                                position.offset,
                                match position.kind {
                                    PatchKind::Handle => 0,
                                    PatchKind::Reference => 1,
                                },
                            )
                        })
                        .collect();
                    for position in mapped {
                        let key = (
                            position.offset,
                            match position.kind {
                                PatchKind::Handle => 0,
                                PatchKind::Reference => 1,
                            },
                        );
                        if known.contains(&key) {
                            continue;
                        }
                        entry.push(position);
                        changed = true;
                    }
                }
            }
        }
    }
    Ok(())
}
