use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_frame::{Capture, FrameOp};
use lampas_model::vulkan::{BuildGeometry, BuildRanges, Command, Content, Object, SbtRegion};

use crate::error::Error;
use crate::object::Scene;

const INSTANCE_BYTES: u64 = 64;
const INSTANCE_REFERENCE_OFFSET: u64 = 56;
const INSTANCE_REFERENCE_BYTES: u64 = 8;
const DEVICE_ADDRESS_BYTES: u64 = 8;

const INDIRECT2_REGION_ADDRESSES: [u64; 4] = [0, 16, 40, 64];
const BUILD_RANGE_BYTES: u64 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub width: u64,
}

#[derive(Clone, Copy, Debug)]
enum PatchKind {
    Handle,
    Reference,
    Address,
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
            PatchKind::Address => DEVICE_ADDRESS_BYTES,
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct CapturedRange {
    base: u64,
    end: u64,
    buffer: ObjectId,
}

#[derive(Default)]
struct AddressSpace {
    captured: Vec<CapturedRange>,
    replay: BTreeMap<ObjectId, u64>,
}

impl AddressSpace {
    fn of(capture: &Capture, scene: &Scene) -> Self {
        let mut space = Self::default();
        for (buffer, address) in &capture.buffer_addresses {
            let Some(Object::Buffer(object)) =
                capture.objects.get(*buffer).map(|entry| &entry.object)
            else {
                continue;
            };
            space.captured.push(CapturedRange {
                base: *address,
                end: address.saturating_add(object.size),
                buffer: *buffer,
            });
            if let Ok(replay) = scene.buffer_address(*buffer) {
                space.replay.insert(*buffer, replay);
            }
        }
        space.captured.sort_unstable_by_key(|range| range.base);
        space
    }

    fn locate(&self, address: u64) -> Option<(ObjectId, u64)> {
        let index = self.captured.partition_point(|range| range.base <= address);
        let range = self.captured.get(index.checked_sub(1)?)?;
        (address < range.end).then_some((range.buffer, address - range.base))
    }

    fn replay_address(&self, buffer: ObjectId) -> Result<u64, Error> {
        self.replay
            .get(&buffer)
            .copied()
            .ok_or(Error::MissingBufferAddress(buffer))
    }
}

pub struct Patcher {
    tokens: BTreeMap<Vec<u8>, Vec<u8>>,
    handle_size: usize,
    positions: BTreeMap<ObjectId, Vec<PatchPosition>>,
    references: BTreeMap<u64, u64>,
    addresses: AddressSpace,
    spans: BTreeMap<ObjectId, Vec<Span>>,
}

impl Patcher {
    pub fn build(
        capture: &Capture,
        frame: u32,
        scene: &Scene,
        recordings: &BTreeSet<u32>,
    ) -> Result<Self, Error> {
        let mut tokens: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::new();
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
                if let Some(existing) = tokens.get(shot)
                    && existing.as_slice() != replay
                {
                    return Err(Error::UnsupportedCapture(
                        "two ray tracing shader groups captured identical handle bytes but map to different replay handles, so replay cannot rewrite shader binding tables without risking silent corruption"
                            .to_owned(),
                    ));
                }
                tokens.insert(shot.to_vec(), replay.to_vec());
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
        let addresses = AddressSpace::of(capture, scene);
        let mut positions: BTreeMap<ObjectId, Vec<PatchPosition>> = BTreeMap::new();
        let mut memory: VirtualMemory = VirtualMemory::new(capture, frame);
        for recording in recordings {
            if !capture.recordings.contains_key(recording) {
                continue;
            }
            for (ordinal, command) in capture.command_stream(*recording)?.enumerate() {
                let command = command?;
                declare_positions(
                    capture,
                    *recording,
                    ordinal as u32,
                    &command,
                    &mut memory,
                    &mut positions,
                )?;
            }
        }
        for chain in capture.acceleration_builds.values() {
            for build in chain {
                direct_instance_positions(build, &mut positions);
                indirect_instance_positions(&mut memory, build, &mut positions)?;
            }
        }
        propagate_copies(capture, recordings, &mut positions)?;
        verify_contents(capture, frame, &positions, handle_size)?;
        let mut spans: BTreeMap<ObjectId, Vec<Span>> = BTreeMap::new();
        for (buffer, entries) in &positions {
            if handle_size == 0
                && entries
                    .iter()
                    .all(|position| matches!(position.kind, PatchKind::Handle))
            {
                continue;
            }
            let mut widths: Vec<Span> = entries
                .iter()
                .map(|position| Span {
                    offset: position.offset,
                    width: position.width(handle_size),
                })
                .collect();
            widths.sort_unstable_by_key(|span| span.offset);
            widths.dedup();
            spans.insert(*buffer, widths);
        }
        Ok(Self {
            tokens,
            handle_size,
            positions,
            references,
            addresses,
            spans,
        })
    }

    pub fn patch(&mut self, buffer: ObjectId, base: u64, data: &mut [u8]) -> Result<(), Error> {
        let Some(entries) = self.positions.get(&buffer) else {
            return Ok(());
        };
        for position in entries {
            apply(
                *position,
                self.handle_size,
                &self.tokens,
                &self.references,
                &self.addresses,
                base,
                data,
            )?;
        }
        Ok(())
    }

    pub fn patch_bytes(
        &mut self,
        buffer: ObjectId,
        offset: u64,
        data: &mut [u8],
    ) -> Result<(), Error> {
        self.patch(buffer, offset, data)
    }

    pub fn relocate_addresses(&self, data: &mut [u8]) -> Result<(), Error> {
        if self.addresses.captured.is_empty() || data.len() < DEVICE_ADDRESS_BYTES as usize {
            return Ok(());
        }
        for index in 0..=data.len() - DEVICE_ADDRESS_BYTES as usize {
            let captured = u64::from_le_bytes(
                data[index..index + DEVICE_ADDRESS_BYTES as usize]
                    .try_into()
                    .expect("eight bytes"),
            );
            if captured == 0 {
                continue;
            }
            let Some((target, offset)) = self.addresses.locate(captured) else {
                continue;
            };
            let address = self
                .addresses
                .replay_address(target)?
                .saturating_add(offset);
            data[index..index + DEVICE_ADDRESS_BYTES as usize]
                .copy_from_slice(&address.to_le_bytes());
        }
        Ok(())
    }

    pub fn relocated(&self) -> &BTreeMap<ObjectId, Vec<Span>> {
        &self.spans
    }
}

struct VirtualMemory<'a> {
    capture: &'a Capture,
    frame: u32,
    buffers: BTreeMap<ObjectId, Option<Vec<u8>>>,
}

impl<'a> VirtualMemory<'a> {
    fn new(capture: &'a Capture, frame: u32) -> Self {
        Self {
            capture,
            frame,
            buffers: BTreeMap::new(),
        }
    }

    fn bytes(&mut self, buffer: ObjectId) -> Result<Option<&[u8]>, Error> {
        if !self.buffers.contains_key(&buffer) {
            let content = self.reconstruct(buffer)?;
            self.buffers.insert(buffer, content);
        }
        Ok(self
            .buffers
            .get(&buffer)
            .and_then(|content| content.as_deref()))
    }

    fn reconstruct(&self, buffer: ObjectId) -> Result<Option<Vec<u8>>, Error> {
        let snapshot = self
            .capture
            .resource_content(self.frame, buffer)
            .and_then(|content| content.start.as_ref());
        let Some(snapshot) = snapshot else {
            return Ok(None);
        };
        if !snapshot.is_complete() {
            return Err(Error::IncompleteContent(buffer));
        }
        let Content::Buffer { data, .. } = &snapshot.content else {
            return Ok(None);
        };
        let mut content = data.clone();
        let binding = self.capture.objects.get(buffer).and_then(|entry| {
            if let lampas_model::vulkan::Object::Buffer(object) = &entry.object {
                Some(object.memory)
            } else {
                None
            }
        });
        for operation in self.capture.frame_ops_for(self.frame) {
            let FrameOp::HostWrite(write) = operation else {
                continue;
            };
            let (start, source) = if write.resource == buffer {
                (write.offset, 0u64)
            } else {
                let Some(binding) = binding else {
                    continue;
                };
                let memory = match binding.memory {
                    Some(memory) => memory,
                    None => continue,
                };
                if memory != write.memory || binding.size == 0 {
                    continue;
                }
                let first = write.memory_offset.max(binding.offset);
                let last = write
                    .memory_offset
                    .saturating_add(write.data.len() as u64)
                    .min(binding.offset.saturating_add(binding.size));
                if last <= first {
                    continue;
                }
                (first - binding.offset, first - write.memory_offset)
            };
            let Ok(start) = usize::try_from(start) else {
                continue;
            };
            let Ok(source) = usize::try_from(source) else {
                continue;
            };
            let available = write.data.len().saturating_sub(source);
            let end = start.saturating_add(available);
            if end > content.len() {
                continue;
            }
            content[start..end].copy_from_slice(&write.data[source..source + end - start]);
        }
        Ok(Some(content))
    }
}

fn declare_positions(
    capture: &Capture,
    recording: u32,
    ordinal: u32,
    command: &Command,
    memory: &mut VirtualMemory,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) -> Result<(), Error> {
    if let Some(regions) = command.sbt_regions() {
        for region in regions {
            table_positions(region, positions);
        }
        return Ok(());
    }
    match command {
        Command::BuildAccelerationStructures { builds } => {
            for build in builds {
                direct_instance_positions(build, positions);
                indirect_instance_positions(memory, build, positions)?;
            }
        }
        Command::TraceRaysIndirect2 { dispatch } => {
            let key = (recording, ordinal);
            let Some(declaration) = capture.indirect2_layouts.get(&key) else {
                return Err(Error::UnsupportedCapture(format!(
                    "recording {recording} command {ordinal} traces rays through vkCmdTraceRaysIndirect2KHR, but the capture declares no indirect structure layout for it, so the shader binding tables cannot be rebuilt"
                )));
            };
            for (index, region) in declaration.regions().iter().enumerate() {
                positions
                    .entry(dispatch.buffer)
                    .or_default()
                    .push(PatchPosition {
                        offset: dispatch.offset + INDIRECT2_REGION_ADDRESSES[index],
                        kind: PatchKind::Address,
                    });
                table_positions(region, positions);
            }
        }
        _ => {}
    }
    Ok(())
}

fn table_positions(region: &SbtRegion, positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>) {
    if region.buffer.is_none() || region.size == 0 {
        return;
    }
    if region.stride == 0 {
        positions
            .entry(region.buffer)
            .or_default()
            .push(PatchPosition {
                offset: region.offset,
                kind: PatchKind::Handle,
            });
        return;
    }
    let count = region.size / region.stride;
    positions
        .entry(region.buffer)
        .or_default()
        .extend((0..count).map(|index| PatchPosition {
            offset: region.offset + index * region.stride,
            kind: PatchKind::Handle,
        }));
}

fn direct_instance_positions(
    build: &lampas_model::vulkan::AccelerationStructureBuild,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) {
    for (index, geometry) in build.geometries.iter().enumerate() {
        let BuildGeometry::Instances { instances, .. } = geometry else {
            continue;
        };
        let Some(range) = build.ranges.range(index) else {
            continue;
        };
        instance_span(
            instances.buffer,
            instances.offset,
            u64::from(range.primitive_offset),
            u64::from(range.primitive_count),
            positions,
        );
    }
}

fn indirect_instance_positions(
    memory: &mut VirtualMemory,
    build: &lampas_model::vulkan::AccelerationStructureBuild,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) -> Result<(), Error> {
    let BuildRanges::Indirect { indirect, .. } = &build.ranges else {
        return Ok(());
    };
    let instances: Vec<(usize, lampas_model::vulkan::BufferSlice)> = build
        .geometries
        .iter()
        .enumerate()
        .filter_map(|(index, geometry)| match geometry {
            BuildGeometry::Instances { instances, .. } if !instances.buffer.is_none() => {
                Some((index, *instances))
            }
            _ => None,
        })
        .collect();
    if instances.is_empty() {
        return Ok(());
    }
    let Some(content) = memory.bytes(indirect.address.buffer)? else {
        return Err(Error::UnsupportedCapture(format!(
            "buffer #{} holds indirect build ranges with no captured content, so acceleration structure instances cannot be rebuilt",
            indirect.address.buffer
        )));
    };
    let content = content.to_vec();
    for (index, instance) in instances {
        let base = indirect
            .address
            .offset
            .saturating_add(index as u64 * u64::from(indirect.stride));
        let Ok(start) = usize::try_from(base) else {
            continue;
        };
        if start.saturating_add(BUILD_RANGE_BYTES as usize) > content.len() {
            return Err(Error::UnsupportedCapture(format!(
                "buffer #{} holds indirect build ranges shorter than geometry {index} of a ray tracing build, so acceleration structure instances cannot be rebuilt",
                indirect.address.buffer
            )));
        }
        let primitive_count =
            u32::from_le_bytes(content[start..start + 4].try_into().expect("four bytes"));
        let primitive_offset = u32::from_le_bytes(
            content[start + 4..start + 8]
                .try_into()
                .expect("four bytes"),
        );
        instance_span(
            instance.buffer,
            instance.offset,
            u64::from(primitive_offset),
            u64::from(primitive_count),
            positions,
        );
    }
    Ok(())
}

fn instance_span(
    buffer: ObjectId,
    offset: u64,
    primitive_offset: u64,
    primitive_count: u64,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) {
    if buffer.is_none() {
        return;
    }
    let base = offset.saturating_add(primitive_offset);
    positions
        .entry(buffer)
        .or_default()
        .extend((0..primitive_count).map(|index| PatchPosition {
            offset: base + index * INSTANCE_BYTES + INSTANCE_REFERENCE_OFFSET,
            kind: PatchKind::Reference,
        }));
}

fn apply(
    position: PatchPosition,
    handle_size: usize,
    tokens: &BTreeMap<Vec<u8>, Vec<u8>>,
    references: &BTreeMap<u64, u64>,
    addresses: &AddressSpace,
    base: u64,
    data: &mut [u8],
) -> Result<(), Error> {
    let Some(relative) = position.offset.checked_sub(base) else {
        return Ok(());
    };
    let Ok(relative) = usize::try_from(relative) else {
        return Ok(());
    };
    let width = position.width(handle_size);
    let Ok(width_usize) = usize::try_from(width) else {
        return Ok(());
    };
    if width == 0 {
        return Ok(());
    }
    let Some(slice) = data.get_mut(relative..relative + width_usize) else {
        return Ok(());
    };
    match position.kind {
        PatchKind::Handle => {
            let Some(replacement) = tokens.get(slice) else {
                return Ok(());
            };
            slice.copy_from_slice(replacement);
        }
        PatchKind::Reference => {
            let reference = u64::from_le_bytes(slice.try_into().expect("eight bytes"));
            let Some(replacement) = references.get(&reference) else {
                return Ok(());
            };
            slice.copy_from_slice(&replacement.to_le_bytes());
        }
        PatchKind::Address => {
            let captured = u64::from_le_bytes(slice.try_into().expect("eight bytes"));
            if captured == 0 {
                return Ok(());
            }
            let Some((target, offset)) = addresses.locate(captured) else {
                return Ok(());
            };
            let address = addresses.replay_address(target)?.saturating_add(offset);
            slice.copy_from_slice(&address.to_le_bytes());
        }
    }
    Ok(())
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
        if !snapshot.is_some_and(|snapshot| snapshot.is_complete()) {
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
    let kind_code = |kind: PatchKind| match kind {
        PatchKind::Handle => 0u8,
        PatchKind::Reference => 1,
        PatchKind::Address => 2,
    };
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
                        .map(|position| (position.offset, kind_code(position.kind)))
                        .collect();
                    for position in mapped {
                        let key = (position.offset, kind_code(position.kind));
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
