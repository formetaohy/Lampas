use std::collections::{BTreeMap, BTreeSet};

use lampas_core::ObjectId;
use lampas_frame::{Capture, FrameOp};
use lampas_model::vulkan::{BuildGeometry, BuildRanges, Command, Content, Object, SbtRegion};

use crate::error::Error;
use crate::object::Scene;
use crate::scan::indirect_build_range;

const INSTANCE_BYTES: u64 = 64;
const INSTANCE_REFERENCE_OFFSET: u64 = 56;
const INSTANCE_REFERENCE_BYTES: u64 = 8;
const DEVICE_ADDRESS_BYTES: u64 = 8;

const INDIRECT2_REGION_ADDRESSES: [u64; 4] = [0, 16, 40, 64];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub width: u64,
}

pub type MemorySegments = Vec<(u64, Vec<u8>)>;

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
    bindings: BTreeMap<ObjectId, (ObjectId, u64)>,
}

#[derive(Clone, Copy)]
struct Translated {
    offset: u64,
    kind: PatchKind,
}

impl Translated {
    const fn width(self, handle_size: usize) -> u64 {
        match self.kind {
            PatchKind::Handle => handle_size as u64,
            PatchKind::Reference => INSTANCE_REFERENCE_BYTES,
            PatchKind::Address => DEVICE_ADDRESS_BYTES,
        }
    }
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
        let mut bindings: BTreeMap<ObjectId, (ObjectId, u64)> = BTreeMap::new();
        for entry in capture.objects.iter() {
            let Object::Buffer(object) = &entry.object else {
                continue;
            };
            let Some(memory) = object.memory.memory else {
                continue;
            };
            bindings.insert(entry.id, (memory, object.memory.offset));
        }
        let mut positions: BTreeMap<ObjectId, Vec<PatchPosition>> = BTreeMap::new();
        let mut memory: VirtualMemory = VirtualMemory::new(capture, frame);
        for recording in recordings {
            if !capture.recordings.contains_key(recording) {
                continue;
            }
            let mut stream = capture.command_stream(*recording)?;
            let mut ordinal = 0usize;
            while let Some(command) = stream.next_command() {
                let command = command?;
                declare_positions(
                    capture,
                    *recording,
                    ordinal as u32,
                    &command,
                    &mut memory,
                    &mut positions,
                )?;
                ordinal += 1;
            }
        }
        for chain in capture.acceleration_builds.values() {
            for build in chain {
                direct_instance_positions(capture, build, &mut positions)?;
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
            bindings,
        })
    }

    pub fn needs(&self, buffer: ObjectId) -> bool {
        self.positions.contains_key(&buffer)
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
                buffer,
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

    pub fn patched_content(&mut self, buffer: ObjectId, data: &[u8]) -> Result<Vec<u8>, Error> {
        let mut image = data.to_vec();
        if self.positions.contains_key(&buffer) {
            self.patch(buffer, 0, &mut image)?;
        }
        Ok(image)
    }

    fn memory_positions(&self, memory: ObjectId) -> Vec<(ObjectId, Translated)> {
        let mut translated: Vec<(ObjectId, Translated)> = Vec::new();
        for (buffer, entries) in &self.positions {
            let Some((binding_memory, binding_offset)) = self.bindings.get(buffer).copied() else {
                continue;
            };
            if binding_memory != memory {
                continue;
            };
            for position in entries {
                let Some(offset) = position.offset.checked_add(binding_offset) else {
                    continue;
                };
                translated.push((
                    *buffer,
                    Translated {
                        offset,
                        kind: position.kind,
                    },
                ));
            }
        }
        translated
    }

    pub fn memory_ranges_patched(
        &self,
        memory: ObjectId,
        allocation: u64,
        ranges: &[lampas_model::vulkan::MemoryContentRange],
    ) -> Result<Option<MemorySegments>, Error> {
        let translated = self.memory_positions(memory);
        if translated.is_empty() {
            return Ok(None);
        }
        let mut segments: Vec<(u64, Vec<u8>)> = ranges
            .iter()
            .map(|range| (range.offset, range.data.clone()))
            .collect();
        let covered = |offset: u64, width: u64| -> bool {
            segments.iter().any(|(start, data)| {
                let end = start + data.len() as u64;
                offset >= *start && offset + width <= end
            })
        };
        let mut patches: Vec<(ObjectId, Translated, u64)> = Vec::new();
        for (buffer, position) in &translated {
            let width = position.width(self.handle_size);
            if width == 0 {
                continue;
            }
            let end = position.offset.saturating_add(width);
            if end > allocation {
                return Err(Error::UnsupportedCapture(format!(
                    "buffer #{} needs patching at memory offset {}, which its backing memory #{memory} never allocates beyond {allocation}",
                    buffer.raw(),
                    position.offset
                )));
            }
            if !covered(position.offset, width) {
                continue;
            }
            patches.push((*buffer, *position, width));
        }
        for (buffer, position, width) in patches {
            self.patch_memory_position(
                &mut segments,
                buffer,
                position,
                width,
                &self.tokens,
                &self.references,
                &self.addresses,
            )?;
        }
        Ok(Some(segments))
    }

    fn patch_memory_position(
        &self,
        segments: &mut [(u64, Vec<u8>)],
        buffer: ObjectId,
        position: Translated,
        width: u64,
        tokens: &BTreeMap<Vec<u8>, Vec<u8>>,
        references: &BTreeMap<u64, u64>,
        addresses: &AddressSpace,
    ) -> Result<(), Error> {
        let mut original: Vec<u8> = Vec::with_capacity(width as usize);
        for index in 0..width {
            let absolute = position.offset + index;
            let byte = segments
                .iter()
                .find(|(start, data)| absolute >= *start && absolute < start + data.len() as u64)
                .map(|(start, data)| data[(absolute - start) as usize]);
            let Some(byte) = byte else {
                return Err(Error::UnsupportedCapture(
                    "a patch position crossed a captured memory coverage hole".to_owned(),
                ));
            };
            original.push(byte);
        }
        let replacement: Option<Vec<u8>> = match position.kind {
            PatchKind::Handle => match tokens.get(original.as_slice()) {
                Some(replacement) => Some(replacement.clone()),
                None if original.iter().all(|byte| *byte == 0) => None,
                None => {
                    return Err(Error::UnsupportedCapture(format!(
                        "buffer #{} holds shader group handle bytes at memory offset {} that no captured ray tracing pipeline recorded, so replay cannot substitute its own handle without corruption",
                        buffer.raw(),
                        position.offset
                    )));
                }
            },
            PatchKind::Reference => {
                let reference =
                    u64::from_le_bytes(original.as_slice().try_into().expect("eight bytes"));
                match references.get(&reference) {
                    Some(replacement) => Some(replacement.to_le_bytes().to_vec()),
                    None if reference == 0 => None,
                    None => {
                        return Err(Error::UnsupportedCapture(format!(
                            "buffer #{} holds an acceleration structure reference {reference:#x} at memory offset {}, which no captured acceleration structure owns, so replay cannot relocate it",
                            buffer.raw(),
                            position.offset
                        )));
                    }
                }
            }
            PatchKind::Address => {
                let captured =
                    u64::from_le_bytes(original.as_slice().try_into().expect("eight bytes"));
                match captured {
                    0 => None,
                    _ => match addresses.locate(captured) {
                        Some((target, offset)) => Some(
                            addresses
                                .replay_address(target)?
                                .saturating_add(offset)
                                .to_le_bytes()
                                .to_vec(),
                        ),
                        None => {
                            return Err(Error::UnsupportedCapture(format!(
                                "buffer #{} holds a device address {captured:#x} at memory offset {}, which no captured buffer owns, so replay cannot relocate it",
                                buffer.raw(),
                                position.offset
                            )));
                        }
                    },
                }
            }
        };
        let Some(replacement) = replacement else {
            return Ok(());
        };
        for (index, byte) in replacement.iter().enumerate() {
            let absolute = position.offset + index as u64;
            if let Some((start, data)) = segments
                .iter_mut()
                .find(|(start, data)| absolute >= *start && absolute < start + data.len() as u64)
            {
                data[(absolute - *start) as usize] = *byte;
            }
        }
        Ok(())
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
            table_positions(capture, region, positions)?;
        }
        return Ok(());
    }
    match command {
        Command::BuildAccelerationStructures { builds } => {
            for build in builds {
                direct_instance_positions(capture, build, positions)?;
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
                let offset = dispatch
                    .offset
                    .checked_add(INDIRECT2_REGION_ADDRESSES[index])
                    .ok_or_else(|| {
                        Error::UnsupportedCapture(format!(
                            "recording {recording} command {ordinal} indirect dispatch at offset {} overflows its own byte space",
                            dispatch.offset
                        ))
                    })?;
                positions
                    .entry(dispatch.buffer)
                    .or_default()
                    .push(PatchPosition {
                        offset,
                        kind: PatchKind::Address,
                    });
                table_positions(capture, region, positions)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn buffer_size(capture: &Capture, buffer: ObjectId) -> Result<u64, Error> {
    match capture.objects.get(buffer).map(|entry| &entry.object) {
        Some(Object::Buffer(object)) => Ok(object.size),
        _ => Err(Error::MissingObject(buffer.raw())),
    }
}

fn table_positions(
    capture: &Capture,
    region: &SbtRegion,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) -> Result<(), Error> {
    if region.buffer.is_none() || region.size == 0 {
        return Ok(());
    }
    let size = buffer_size(capture, region.buffer)?;
    if region.stride == 0 {
        if region.offset >= size {
            return Err(Error::UnsupportedCapture(format!(
                "shader binding table region of buffer #{} starts at offset {}, beyond the {} captured bytes, so its handles cannot be rebuilt",
                region.buffer.raw(),
                region.offset,
                size
            )));
        }
        positions
            .entry(region.buffer)
            .or_default()
            .push(PatchPosition {
                offset: region.offset,
                kind: PatchKind::Handle,
            });
        return Ok(());
    }
    let count = region.size / region.stride;
    let entries = positions.entry(region.buffer).or_default();
    for index in 0..count {
        let offset = index
            .checked_mul(region.stride)
            .and_then(|shift| region.offset.checked_add(shift))
            .ok_or_else(|| {
                Error::UnsupportedCapture(format!(
                    "shader binding table region of buffer #{} overflows its own byte space while declaring handle {index}",
                    region.buffer.raw()
                ))
            })?;
        if offset >= size {
            return Err(Error::UnsupportedCapture(format!(
                "shader binding table region of buffer #{} reaches handle {index} at offset {offset}, beyond the {size} captured bytes, so its handles cannot be rebuilt",
                region.buffer.raw()
            )));
        }
        entries.push(PatchPosition {
            offset,
            kind: PatchKind::Handle,
        });
    }
    Ok(())
}

fn direct_instance_positions(
    capture: &Capture,
    build: &lampas_model::vulkan::AccelerationStructureBuild,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) -> Result<(), Error> {
    if build.ranges.direct().is_none() {
        return Ok(());
    }
    for (index, geometry) in build.geometries.iter().enumerate() {
        let BuildGeometry::Instances { instances, .. } = geometry else {
            continue;
        };
        let range = build.ranges.range(index).ok_or_else(|| {
            Error::UnsupportedCapture(format!(
                "acceleration structure #{} geometry {index} carries no build range, so replay cannot prove which instances it refers to",
                build.destination.raw()
            ))
        })?;
        instance_span(
            capture,
            instances.buffer,
            instances.offset,
            u64::from(range.primitive_offset),
            u64::from(range.primitive_count),
            positions,
        )?;
    }
    Ok(())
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
        let range = indirect_build_range(indirect, index, &content)?;
        instance_span(
            memory.capture,
            instance.buffer,
            instance.offset,
            u64::from(range.primitive_offset),
            u64::from(range.primitive_count),
            positions,
        )?;
    }
    Ok(())
}

fn instance_span(
    capture: &Capture,
    buffer: ObjectId,
    offset: u64,
    primitive_offset: u64,
    primitive_count: u64,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) -> Result<(), Error> {
    if buffer.is_none() {
        return Ok(());
    }
    let size = buffer_size(capture, buffer)?;
    let base = offset.checked_add(primitive_offset).ok_or_else(|| {
        Error::UnsupportedCapture(format!(
            "instance buffer #{} build offset {offset} plus primitive offset {primitive_offset} overflows its own byte space",
            buffer.raw()
        ))
    })?;
    let entries = positions.entry(buffer).or_default();
    for index in 0..primitive_count {
        let at = index
            .checked_mul(INSTANCE_BYTES)
            .and_then(|shift| base.checked_add(shift))
            .and_then(|start| start.checked_add(INSTANCE_REFERENCE_OFFSET))
            .ok_or_else(|| {
                Error::UnsupportedCapture(format!(
                    "instance {index} of buffer #{} overflows its own byte space",
                    buffer.raw()
                ))
            })?;
        if at
            .checked_add(INSTANCE_REFERENCE_BYTES)
            .is_none_or(|end| end > size)
        {
            return Err(Error::UnsupportedCapture(format!(
                "instance {index} of buffer #{} reaches offset {at}, beyond the {size} captured bytes, so its acceleration structure reference cannot be rebuilt",
                buffer.raw()
            )));
        }
        entries.push(PatchPosition {
            offset: at,
            kind: PatchKind::Reference,
        });
    }
    Ok(())
}

fn apply(
    position: PatchPosition,
    handle_size: usize,
    tokens: &BTreeMap<Vec<u8>, Vec<u8>>,
    references: &BTreeMap<u64, u64>,
    addresses: &AddressSpace,
    base: u64,
    data: &mut [u8],
    object: ObjectId,
) -> Result<(), Error> {
    let width = position.width(handle_size);
    if width == 0 {
        return Ok(());
    }
    let Some(end) = position.offset.checked_add(width) else {
        return Err(Error::UnsupportedCapture(format!(
            "buffer #{object} needs patching at offset {}, which overflows its own byte space",
            position.offset
        )));
    };
    let window_end = base.saturating_add(data.len() as u64);
    if end <= base || position.offset >= window_end {
        return Ok(());
    }
    let inside = position.offset >= base && end <= window_end;
    if !inside {
        return Err(Error::UnsupportedCapture(format!(
            "buffer #{object} needs patching at offset {} with width {width}, which straddles the write window [{base}, {window_end}), so the captured device handle bytes cannot be substituted without corruption",
            position.offset
        )));
    }
    let relative = usize::try_from(position.offset - base).expect("in window");
    let slice = data
        .get_mut(relative..relative + width as usize)
        .expect("in window");
    match position.kind {
        PatchKind::Handle => {
            let Some(replacement) = tokens.get(slice) else {
                if slice.iter().all(|byte| *byte == 0) {
                    return Ok(());
                }
                return Err(Error::UnsupportedCapture(format!(
                    "buffer #{object} holds shader group handle bytes at offset {} that no captured ray tracing pipeline recorded, so replay cannot substitute its own handle without corruption",
                    position.offset
                )));
            };
            slice.copy_from_slice(replacement);
        }
        PatchKind::Reference => {
            let reference = u64::from_le_bytes(slice.try_into().expect("eight bytes"));
            let Some(replacement) = references.get(&reference) else {
                if reference == 0 {
                    return Ok(());
                }
                return Err(Error::UnsupportedCapture(format!(
                    "buffer #{object} holds an acceleration structure reference {reference:#x} at offset {}, which no captured acceleration structure owns, so replay cannot relocate it",
                    position.offset
                )));
            };
            slice.copy_from_slice(&replacement.to_le_bytes());
        }
        PatchKind::Address => {
            let captured = u64::from_le_bytes(slice.try_into().expect("eight bytes"));
            if captured == 0 {
                return Ok(());
            }
            let Some((target, offset)) = addresses.locate(captured) else {
                return Err(Error::UnsupportedCapture(format!(
                    "buffer #{object} holds a device address {captured:#x} at offset {}, which no captured buffer owns, so replay cannot relocate it",
                    position.offset
                )));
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
        let buffer_bytes = match snapshot.map(|snapshot| &snapshot.content) {
            Some(Content::Buffer { data, .. }) => Some(data.len() as u64),
            _ => None,
        };
        let memory_ranges: Vec<(u64, u64)> = memory_coverage(capture, frame, *buffer);
        for position in &positions[buffer] {
            let width = position.width(handle_size).max(INSTANCE_REFERENCE_BYTES);
            let end = position.offset.saturating_add(width);
            let in_buffer = buffer_bytes.is_some_and(|bytes| end <= bytes);
            let in_memory = memory_ranges
                .iter()
                .any(|(start, memory_end)| position.offset >= *start && end <= *memory_end);
            if in_buffer || in_memory {
                continue;
            }
            return Err(Error::UnsupportedCapture(format!(
                "buffer #{buffer} needs patching at offset {} with width {width}, which neither its captured content nor its backing memory coverage proves, so replay cannot substitute the captured device bytes there",
                position.offset
            )));
        }
    }
    Ok(())
}

fn memory_coverage(capture: &Capture, frame: u32, buffer: ObjectId) -> Vec<(u64, u64)> {
    let Some(entry) = capture.objects.get(buffer) else {
        return Vec::new();
    };
    let Object::Buffer(object) = &entry.object else {
        return Vec::new();
    };
    let Some(memory) = object.memory.memory else {
        return Vec::new();
    };
    let Some(snapshot) = capture
        .resource_content(frame, memory)
        .and_then(|content| content.start.as_ref())
    else {
        return Vec::new();
    };
    if !snapshot.is_complete() {
        return Vec::new();
    }
    let Content::Memory { ranges, .. } = &snapshot.content else {
        return Vec::new();
    };
    let base = object.memory.offset;
    ranges
        .iter()
        .filter_map(|range| {
            let start = range.offset.checked_sub(base)?;
            let end = range
                .offset
                .checked_add(range.data.len() as u64)?
                .checked_sub(base)?;
            Some((start, end))
        })
        .collect()
}

struct CopyEdge {
    source: ObjectId,
    destination: ObjectId,
    regions: Vec<lampas_model::vulkan::BufferCopy>,
}

fn propagate_copies(
    capture: &Capture,
    recordings: &BTreeSet<u32>,
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) -> Result<(), Error> {
    let mut edges = Vec::new();
    for recording in recordings {
        if !capture.recordings.contains_key(recording) {
            continue;
        }
        let mut stream = capture.command_stream(*recording)?;
        while let Some(command) = stream.next_command() {
            let command = command?;
            let Command::CopyBuffer {
                source,
                destination,
                regions,
            } = &*command
            else {
                continue;
            };
            edges.push(CopyEdge {
                source: *source,
                destination: *destination,
                regions: regions.clone(),
            });
        }
    }
    propagate_positions(&edges, positions)
}

fn propagate_positions(
    edges: &[CopyEdge],
    positions: &mut BTreeMap<ObjectId, Vec<PatchPosition>>,
) -> Result<(), Error> {
    fn kind_code(kind: PatchKind) -> u8 {
        match kind {
            PatchKind::Handle => 0,
            PatchKind::Reference => 1,
            PatchKind::Address => 2,
        }
    }
    let mut by_destination: BTreeMap<ObjectId, Vec<usize>> = BTreeMap::new();
    for (index, edge) in edges.iter().enumerate() {
        by_destination
            .entry(edge.destination)
            .or_default()
            .push(index);
    }
    let mut queue: std::collections::VecDeque<ObjectId> = positions.keys().copied().collect();
    let mut queued: BTreeSet<ObjectId> = queue.iter().copied().collect();
    while let Some(destination) = queue.pop_front() {
        queued.remove(&destination);
        let Some(edge_indices) = by_destination.get(&destination) else {
            continue;
        };
        let destination_positions = positions.get(&destination).cloned().unwrap_or_default();
        for &index in edge_indices {
            let edge = &edges[index];
            for region in &edge.regions {
                let start = region.destination_offset;
                let end = start.saturating_add(region.size);
                let mut mapped: Vec<PatchPosition> = Vec::new();
                for position in &destination_positions {
                    if position.offset < start || position.offset >= end {
                        continue;
                    }
                    let offset = region
                        .source_offset
                        .checked_add(position.offset - start)
                        .ok_or_else(|| {
                            Error::UnsupportedCapture(format!(
                                "copy into buffer #{} maps a patch position at offset {} beyond its own byte space",
                                destination.raw(),
                                position.offset
                            ))
                        })?;
                    mapped.push(PatchPosition {
                        offset,
                        kind: position.kind,
                    });
                }
                if mapped.is_empty() {
                    continue;
                }
                let mut grew = false;
                {
                    let entry = positions.entry(edge.source).or_default();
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
                        grew = true;
                    }
                }
                if grew && queued.insert(edge.source) {
                    queue.push_back(edge.source);
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{
        AddressSpace, CapturedRange, CopyEdge, PatchKind, PatchPosition, apply, propagate_positions,
    };
    use crate::error::Error;
    use lampas_core::ObjectId;
    use std::collections::BTreeMap;

    fn buffer() -> ObjectId {
        ObjectId::from_raw(7)
    }

    #[test]
    fn handle_hit_rewrites_and_zero_miss_stays() {
        let tokens: BTreeMap<Vec<u8>, Vec<u8>> = BTreeMap::from([(vec![1u8; 8], vec![2u8; 8])]);
        let spaces = AddressSpace::default();
        let mut hit = vec![1u8; 8];
        apply(
            PatchPosition {
                offset: 0,
                kind: PatchKind::Handle,
            },
            8,
            &tokens,
            &BTreeMap::new(),
            &spaces,
            0,
            &mut hit,
            buffer(),
        )
        .unwrap();
        assert_eq!(hit, vec![2u8; 8]);
        let mut empty = vec![0u8; 8];
        apply(
            PatchPosition {
                offset: 0,
                kind: PatchKind::Handle,
            },
            8,
            &tokens,
            &BTreeMap::new(),
            &spaces,
            0,
            &mut empty,
            buffer(),
        )
        .unwrap();
        assert_eq!(empty, vec![0u8; 8]);
    }

    #[test]
    fn handle_miss_with_captured_bytes_fails_fast() {
        let mut data = vec![9u8; 8];
        let result = apply(
            PatchPosition {
                offset: 0,
                kind: PatchKind::Handle,
            },
            8,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &AddressSpace::default(),
            0,
            &mut data,
            buffer(),
        );
        assert!(matches!(result, Err(Error::UnsupportedCapture(_))));
    }

    #[test]
    fn reference_hit_rewrites_zero_miss_stays_nonzero_miss_fails() {
        let references: BTreeMap<u64, u64> = BTreeMap::from([(0x1000u64, 0x9000u64)]);
        let mut hit = 0x1000u64.to_le_bytes().to_vec();
        apply(
            PatchPosition {
                offset: 0,
                kind: PatchKind::Reference,
            },
            8,
            &BTreeMap::new(),
            &references,
            &AddressSpace::default(),
            0,
            &mut hit,
            buffer(),
        )
        .unwrap();
        assert_eq!(hit, 0x9000u64.to_le_bytes().to_vec());
        let mut empty = vec![0u8; 8];
        apply(
            PatchPosition {
                offset: 0,
                kind: PatchKind::Reference,
            },
            8,
            &BTreeMap::new(),
            &references,
            &AddressSpace::default(),
            0,
            &mut empty,
            buffer(),
        )
        .unwrap();
        let mut alien = 0x2000u64.to_le_bytes().to_vec();
        let result = apply(
            PatchPosition {
                offset: 0,
                kind: PatchKind::Reference,
            },
            8,
            &BTreeMap::new(),
            &references,
            &AddressSpace::default(),
            0,
            &mut alien,
            buffer(),
        );
        assert!(matches!(result, Err(Error::UnsupportedCapture(_))));
    }

    #[test]
    fn address_located_rewrites_zero_stays_unlocated_fails() {
        let spaces = AddressSpace {
            captured: vec![CapturedRange {
                base: 0x1000,
                end: 0x2000,
                buffer: buffer(),
            }],
            replay: BTreeMap::from([(buffer(), 0x9000u64)]),
        };
        let mut hit = 0x1010u64.to_le_bytes().to_vec();
        apply(
            PatchPosition {
                offset: 0,
                kind: PatchKind::Address,
            },
            8,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &spaces,
            0,
            &mut hit,
            buffer(),
        )
        .unwrap();
        assert_eq!(hit, 0x9010u64.to_le_bytes().to_vec());
        let mut empty = vec![0u8; 8];
        apply(
            PatchPosition {
                offset: 0,
                kind: PatchKind::Address,
            },
            8,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &spaces,
            0,
            &mut empty,
            buffer(),
        )
        .unwrap();
        let mut alien = 0x5000u64.to_le_bytes().to_vec();
        let result = apply(
            PatchPosition {
                offset: 0,
                kind: PatchKind::Address,
            },
            8,
            &BTreeMap::new(),
            &BTreeMap::new(),
            &spaces,
            0,
            &mut alien,
            buffer(),
        );
        assert!(matches!(result, Err(Error::UnsupportedCapture(_))));
    }

    fn edge(
        source: u32,
        destination: u32,
        source_offset: u64,
        destination_offset: u64,
        size: u64,
    ) -> CopyEdge {
        CopyEdge {
            source: ObjectId::from_raw(source),
            destination: ObjectId::from_raw(destination),
            regions: vec![lampas_model::vulkan::BufferCopy {
                source_offset,
                destination_offset,
                size,
            }],
        }
    }

    fn offsets(positions: &BTreeMap<ObjectId, Vec<PatchPosition>>, id: u32) -> Vec<u64> {
        let mut values: Vec<u64> = positions
            .get(&ObjectId::from_raw(id))
            .map(|entries| entries.iter().map(|position| position.offset).collect())
            .unwrap_or_default();
        values.sort_unstable();
        values
    }

    #[test]
    fn propagation_follows_copy_chains_to_the_fixed_point() {
        let mut positions: BTreeMap<ObjectId, Vec<PatchPosition>> = BTreeMap::from([(
            ObjectId::from_raw(3),
            vec![PatchPosition {
                offset: 16,
                kind: PatchKind::Handle,
            }],
        )]);
        let edges = vec![
            edge(2, 3, 100, 0, 64),
            edge(1, 2, 0, 116, 8),
            edge(4, 1, 40, 500, 64),
        ];
        propagate_positions(&edges, &mut positions).unwrap();
        assert_eq!(offsets(&positions, 2), vec![116]);
        assert_eq!(offsets(&positions, 1), vec![0]);
        assert!(offsets(&positions, 4).is_empty());
    }

    #[test]
    fn propagation_terminates_on_copy_cycles() {
        let mut positions: BTreeMap<ObjectId, Vec<PatchPosition>> = BTreeMap::from([(
            ObjectId::from_raw(1),
            vec![PatchPosition {
                offset: 8,
                kind: PatchKind::Reference,
            }],
        )]);
        let edges = vec![edge(2, 1, 0, 0, 64), edge(1, 2, 8, 0, 64)];
        propagate_positions(&edges, &mut positions).unwrap();
        assert_eq!(offsets(&positions, 2), vec![8, 16, 24, 32, 40, 48, 56]);
        assert_eq!(offsets(&positions, 1), vec![8, 16, 24, 32, 40, 48, 56, 64]);
    }

    #[test]
    fn propagation_overflow_fails_fast() {
        let mut positions: BTreeMap<ObjectId, Vec<PatchPosition>> = BTreeMap::from([(
            ObjectId::from_raw(2),
            vec![PatchPosition {
                offset: 8,
                kind: PatchKind::Address,
            }],
        )]);
        let edges = vec![edge(1, 2, u64::MAX, 0, 16)];
        let result = propagate_positions(&edges, &mut positions);
        assert!(matches!(result, Err(Error::UnsupportedCapture(_))));
    }
}
