use std::collections::{BTreeMap, BTreeSet, HashMap};

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{BuildGeometry, Command, Content, Object, SbtRegion};

use crate::error::Error;
use crate::object::Scene;

const INSTANCE_BYTES: u64 = 64;
const INSTANCE_REFERENCE_OFFSET: u64 = 56;
const INSTANCE_REFERENCE_BYTES: u64 = 8;
const TOKEN_PREFIX_BYTES: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub width: u64,
}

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

impl PatchPosition {
    const fn width(self, handle_size: usize) -> u64 {
        match self.kind {
            PatchKind::Handle => handle_size as u64,
            PatchKind::Reference => INSTANCE_REFERENCE_BYTES,
        }
    }
}

pub struct Patcher {
    tokens: BTreeMap<Vec<u8>, Vec<u8>>,
    prefixes: HashMap<u64, Vec<Vec<u8>>>,
    handle_size: usize,
    positions: BTreeMap<ObjectId, Vec<PatchPosition>>,
    references: BTreeMap<u64, u64>,
    reference_buffers: BTreeSet<ObjectId>,
    relocated: BTreeMap<ObjectId, Vec<Span>>,
}

impl Patcher {
    pub fn build(
        capture: &Capture,
        frame: u32,
        scene: &Scene,
        recordings: &BTreeSet<u32>,
    ) -> Result<Self, Error> {
        let mut tokens = BTreeMap::new();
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
                tokens.insert(shot.to_vec(), replay.to_vec());
            }
        }
        let mut prefixes: HashMap<u64, Vec<Vec<u8>>> = HashMap::new();
        for shot in tokens.keys() {
            let Some(prefix) = shot.get(..TOKEN_PREFIX_BYTES) else {
                continue;
            };
            let prefix = u64::from_le_bytes(prefix.try_into().expect("eight bytes"));
            prefixes.entry(prefix).or_default().push(shot.clone());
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
        let mut reference_buffers: BTreeSet<ObjectId> = BTreeSet::new();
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
                        instance_positions(build, &mut positions, &mut reference_buffers);
                    }
                }
            }
        }
        for chain in capture.acceleration_builds.values() {
            for build in chain {
                instance_positions(build, &mut positions, &mut reference_buffers);
            }
        }
        propagate_copies(capture, recordings, &mut positions)?;
        verify_contents(capture, frame, &positions, handle_size)?;
        Ok(Self {
            tokens,
            prefixes,
            handle_size,
            positions,
            references,
            reference_buffers,
            relocated: BTreeMap::new(),
        })
    }

    pub fn patch(&mut self, buffer: ObjectId, base: u64, data: &mut [u8]) {
        let Self {
            tokens,
            prefixes,
            handle_size,
            positions,
            references,
            reference_buffers,
            relocated,
        } = self;
        let mut spans: Vec<Span> = Vec::new();
        if let Some(entries) = positions.get(&buffer) {
            for position in entries {
                apply(
                    *position,
                    *handle_size,
                    tokens,
                    references,
                    base,
                    data,
                    &mut spans,
                );
            }
        }
        if reference_buffers.contains(&buffer) {
            relocate_references(references, base, data, &mut spans);
        }
        if *handle_size != 0 {
            relocate_tokens(*handle_size, tokens, prefixes, base, data, &mut spans);
        }
        if spans.is_empty() {
            return;
        }
        merged(relocated.entry(buffer).or_default(), spans);
    }

    pub fn patch_bytes(&mut self, buffer: ObjectId, offset: u64, data: &mut [u8]) {
        self.patch(buffer, offset, data);
    }

    pub fn relocated(&self) -> &BTreeMap<ObjectId, Vec<Span>> {
        &self.relocated
    }
}

fn merged(existing: &mut Vec<Span>, spans: Vec<Span>) {
    for span in spans {
        if existing.contains(&span) {
            continue;
        }
        existing.push(span);
    }
    existing.sort_unstable_by_key(|span| span.offset);
}

fn apply(
    position: PatchPosition,
    handle_size: usize,
    tokens: &BTreeMap<Vec<u8>, Vec<u8>>,
    references: &BTreeMap<u64, u64>,
    base: u64,
    data: &mut [u8],
    spans: &mut Vec<Span>,
) {
    let Some(relative) = position.offset.checked_sub(base) else {
        return;
    };
    let Ok(relative) = usize::try_from(relative) else {
        return;
    };
    let width = position.width(handle_size);
    let Ok(width_usize) = usize::try_from(width) else {
        return;
    };
    if width == 0 {
        return;
    }
    let Some(slice) = data.get_mut(relative..relative + width_usize) else {
        return;
    };
    match position.kind {
        PatchKind::Handle => {
            let Some(replacement) = tokens.get(slice) else {
                return;
            };
            slice.copy_from_slice(replacement);
        }
        PatchKind::Reference => {
            let reference = u64::from_le_bytes(slice.try_into().expect("eight bytes"));
            let Some(replacement) = references.get(&reference) else {
                return;
            };
            slice.copy_from_slice(&replacement.to_le_bytes());
        }
    }
    spans.push(Span {
        offset: position.offset,
        width,
    });
}

fn relocate_tokens(
    handle_size: usize,
    tokens: &BTreeMap<Vec<u8>, Vec<u8>>,
    prefixes: &HashMap<u64, Vec<Vec<u8>>>,
    base: u64,
    data: &mut [u8],
    spans: &mut Vec<Span>,
) {
    if prefixes.is_empty() || data.len() < handle_size {
        return;
    }
    let mut offset = 0usize;
    while offset + handle_size <= data.len() {
        let mut word = [0u8; TOKEN_PREFIX_BYTES];
        word.copy_from_slice(&data[offset..offset + TOKEN_PREFIX_BYTES]);
        let found = prefixes
            .get(&u64::from_le_bytes(word))
            .and_then(|candidates| {
                candidates
                    .iter()
                    .find(|captured| data[offset..offset + handle_size] == captured[..])
            })
            .and_then(|captured| tokens.get(captured).map(|replay| (captured, replay)));
        let Some((captured, replay)) = found else {
            offset += 4;
            continue;
        };
        let width = captured.len();
        data[offset..offset + width].copy_from_slice(replay);
        spans.push(Span {
            offset: base.saturating_add(offset as u64),
            width: width as u64,
        });
        offset += width;
    }
}

fn instance_positions(
    build: &lampas_model::vulkan::AccelerationStructureBuild,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
    reference_buffers: &mut BTreeSet<ObjectId>,
) {
    for (index, geometry) in build.geometries.iter().enumerate() {
        let BuildGeometry::Instances { instances, .. } = geometry else {
            continue;
        };
        let Some(range) = build.ranges.range(index) else {
            if !instances.buffer.is_none() {
                reference_buffers.insert(instances.buffer);
            }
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

fn relocate_references(
    references: &BTreeMap<u64, u64>,
    base: u64,
    data: &mut [u8],
    spans: &mut Vec<Span>,
) {
    if references.is_empty() || data.len() < INSTANCE_REFERENCE_BYTES as usize {
        return;
    }
    let mut offset = 0usize;
    while offset + INSTANCE_REFERENCE_BYTES as usize <= data.len() {
        let mut word = [0u8; INSTANCE_REFERENCE_BYTES as usize];
        word.copy_from_slice(&data[offset..offset + INSTANCE_REFERENCE_BYTES as usize]);
        let value = u64::from_le_bytes(word);
        let Some(replacement) = references.get(&value) else {
            offset += INSTANCE_REFERENCE_BYTES as usize;
            continue;
        };
        data[offset..offset + INSTANCE_REFERENCE_BYTES as usize]
            .copy_from_slice(&replacement.to_le_bytes());
        spans.push(Span {
            offset: base.saturating_add(offset as u64),
            width: INSTANCE_REFERENCE_BYTES,
        });
        offset += INSTANCE_REFERENCE_BYTES as usize;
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
            let width = position.width(handle_size).max(INSTANCE_REFERENCE_BYTES);
            let Ok(offset) = usize::try_from(position.offset) else {
                return Err(Error::UnsupportedCapture(format!(
                    "buffer #{buffer} needs patching at offset {}, beyond any captured content",
                    position.offset
                )));
            };
            if offset + width as usize <= data.len() {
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
