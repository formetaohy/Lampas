use std::collections::BTreeMap;

use ash::vk;
use lampas_core::ObjectId;
use lampas_image::ImageAspect;
use lampas_model::vulkan::layout::{REMAINING_ARRAY_LAYERS, REMAINING_MIP_LEVELS, aspect_flag};
use lampas_model::vulkan::{Content, ContentLayer, ContentSnapshot, LayoutRange, SubresourceRange};

use crate::context::Context;
use crate::error::{Error, check};
use crate::object::Scene;
use crate::patch::Patcher;

const ALIGNMENT: u64 = 16;
const STAGING_CHUNK_BYTES: u64 = 64 << 20;

enum Job {
    Buffer {
        buffer: ObjectId,
        offset: u64,
        size: u64,
    },
    Image {
        image: ObjectId,
        format: lampas_image::PixelFormat,
        extent: [u32; 3],
        layer: ContentLayer,
    },
    Memory {
        memory: ObjectId,
        range: usize,
        memory_offset: u64,
        size: u64,
    },
}

impl Job {
    fn object(&self) -> ObjectId {
        match self {
            Self::Buffer { buffer, .. } => *buffer,
            Self::Image { image, .. } => *image,
            Self::Memory { memory, .. } => *memory,
        }
    }
}

struct Chunk {
    realm: usize,
    jobs: Vec<(Job, u64)>,
    bytes: u64,
}

impl Chunk {
    fn new() -> Self {
        Self {
            realm: 0,
            jobs: Vec::new(),
            bytes: 0,
        }
    }

    fn push(&mut self, job: Job, size: u64) {
        let offset = self.bytes;
        self.jobs.push((job, offset));
        self.bytes = align(offset + size);
    }

    fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }
}

struct Plan {
    chunks: Vec<Chunk>,
    remaining_layers: BTreeMap<ObjectId, usize>,
    layouts: BTreeMap<ObjectId, Vec<LayoutRange>>,
}

pub fn upload(
    scene: &mut Scene,
    federation: &crate::federation::Federation,
    capture: &lampas_frame::Capture,
    frame: u32,
    warnings: &mut Vec<String>,
    patcher: &mut Patcher,
) -> Result<Vec<Option<crate::transfer::Transfer>>, Error> {
    let contents = std::mem::take(&mut scene.start_contents);
    let mut transfers: Vec<Option<crate::transfer::Transfer>> =
        (0..federation.realms.len()).map(|_| None).collect();
    crate::multisample::restore_multisampled(
        scene,
        federation,
        capture,
        frame,
        &contents,
        warnings,
        &mut transfers,
    )?;
    let mut plan = Plan::build(scene, &contents, warnings)?;
    if plan.chunks.is_empty() {
        scene.start_contents = contents;
        return Ok(transfers);
    }
    let mut patched = Patched::default();
    for mut chunk in std::mem::take(&mut plan.chunks) {
        let realm = chunk.realm;
        let transfer = transfer_for(&mut transfers, federation, capture, frame, realm)?;
        let mut lease = transfer.acquire()?;
        write_chunk(
            lease.memory().cast(),
            &chunk,
            &contents,
            scene,
            patcher,
            &mut patched,
        )?;
        let device = &federation.realm(realm).device;
        record_chunk(
            device,
            lease.command(),
            lease.buffer(),
            &mut chunk,
            scene,
            &mut plan,
            &contents,
            &mut lease,
        )?;
        lease.submit()?;
    }
    scene.start_contents = contents;
    Ok(transfers)
}

#[derive(Default)]
struct Patched {
    buffers: BTreeMap<ObjectId, Vec<u8>>,
    memories: BTreeMap<ObjectId, crate::patch::MemorySegments>,
}

impl Patched {
    fn buffer_image(
        &mut self,
        patcher: &mut Patcher,
        buffer: ObjectId,
        data: &[u8],
    ) -> Result<Vec<u8>, Error> {
        if let std::collections::btree_map::Entry::Vacant(entry) = self.buffers.entry(buffer) {
            entry.insert(patcher.patched_content(buffer, data)?);
        }
        Ok(self.buffers.get(&buffer).expect("patched image").clone())
    }

    fn memory(
        &mut self,
        patcher: &mut Patcher,
        memory: ObjectId,
        allocation: u64,
        ranges: &[lampas_model::vulkan::MemoryContentRange],
    ) -> Result<(), Error> {
        if self.memories.contains_key(&memory) {
            return Ok(());
        }
        let segments = patcher
            .memory_ranges_patched(memory, allocation, ranges)?
            .unwrap_or_default();
        self.memories.insert(memory, segments);
        Ok(())
    }

    fn memory_segment(&self, memory: ObjectId, index: usize) -> Option<&(u64, Vec<u8>)> {
        let segments = self.memories.get(&memory)?;
        if segments.is_empty() {
            return None;
        }
        segments.get(index)
    }
}

pub(crate) fn transfer_for<'a>(
    transfers: &'a mut [Option<crate::transfer::Transfer>],
    federation: &crate::federation::Federation,
    capture: &lampas_frame::Capture,
    frame: u32,
    realm: usize,
) -> Result<&'a mut crate::transfer::Transfer, Error> {
    if transfers[realm].is_none() {
        let context = federation.realm(realm);
        let (queue, family) = context.upload_queue(capture, frame)?;
        transfers[realm] = Some(crate::transfer::Transfer::create(
            context,
            queue,
            family,
            STAGING_CHUNK_BYTES,
            vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER,
            true,
        )?);
    }
    Ok(transfers[realm]
        .as_mut()
        .expect("lampas upload transfer exists after creation"))
}

impl Plan {
    fn build(
        scene: &Scene,
        contents: &BTreeMap<ObjectId, ContentSnapshot>,
        warnings: &mut Vec<String>,
    ) -> Result<Self, Error> {
        let mut plan = Self {
            chunks: Vec::new(),
            remaining_layers: BTreeMap::new(),
            layouts: BTreeMap::new(),
        };
        let mut chunk = Chunk::new();
        for (id, snapshot) in contents {
            if !snapshot.is_complete() {
                let reasons = snapshot
                    .completeness
                    .gaps
                    .iter()
                    .map(|gap| gap.describe())
                    .collect::<Vec<_>>()
                    .join("; ");
                warnings.push(format!(
                    "resource #{id} was captured with incomplete content because {reasons}, so replay starts without it"
                ));
                continue;
            }
            match &snapshot.content {
                Content::Buffer { data, .. } => {
                    if data.is_empty() {
                        continue;
                    }
                    let size = scene
                        .buffer_sizes
                        .get(id)
                        .copied()
                        .ok_or(Error::MissingObject(id.raw()))?;
                    if data.len() as u64 > size {
                        return Err(Error::OverflowingContent {
                            resource: id.raw(),
                            captured: data.len() as u64,
                            available: size,
                        });
                    }
                    let mut offset = 0u64;
                    while offset < data.len() as u64 {
                        let size = (data.len() as u64 - offset).min(STAGING_CHUNK_BYTES);
                        push(
                            &mut plan,
                            &mut chunk,
                            scene,
                            Job::Buffer {
                                buffer: *id,
                                offset,
                                size,
                            },
                            size,
                        )?;
                        offset += size;
                    }
                }
                Content::Image {
                    format,
                    extent,
                    source_samples,
                    layers,
                    ..
                } => {
                    if *source_samples > 1 {
                        continue;
                    }
                    if layers.is_empty() {
                        continue;
                    }
                    plan.remaining_layers.insert(*id, layers.len());
                    if !snapshot.layouts.is_empty() {
                        plan.layouts.insert(*id, snapshot.layouts.clone());
                    }
                    for layer in layers {
                        push(
                            &mut plan,
                            &mut chunk,
                            scene,
                            Job::Image {
                                image: *id,
                                format: *format,
                                extent: *extent,
                                layer: layer.clone(),
                            },
                            layer.data.len() as u64,
                        )?;
                    }
                }
                Content::Memory { ranges, .. } => {
                    let allocation = scene.memory_size(*id)?;
                    for (index, range) in ranges.iter().enumerate() {
                        if range.data.is_empty() {
                            continue;
                        }
                        let end = range.offset.checked_add(range.data.len() as u64).ok_or(
                            Error::MemoryContentOverflow {
                                memory: id.raw(),
                                end: u64::MAX,
                                allocation,
                            },
                        )?;
                        if end > allocation {
                            return Err(Error::MemoryContentOverflow {
                                memory: id.raw(),
                                end,
                                allocation,
                            });
                        }
                        let mut written = 0u64;
                        while written < range.data.len() as u64 {
                            let size = (range.data.len() as u64 - written).min(STAGING_CHUNK_BYTES);
                            push(
                                &mut plan,
                                &mut chunk,
                                scene,
                                Job::Memory {
                                    memory: *id,
                                    range: index,
                                    memory_offset: range.offset + written,
                                    size,
                                },
                                size,
                            )?;
                            written += size;
                        }
                    }
                }
            }
        }
        if !chunk.is_empty() {
            plan.seal(&mut chunk);
        }
        Ok(plan)
    }

    fn seal(&mut self, chunk: &mut Chunk) {
        let sealed = std::mem::replace(chunk, Chunk::new());
        if !sealed.is_empty() {
            self.chunks.push(sealed);
        }
    }
}

fn push(
    plan: &mut Plan,
    chunk: &mut Chunk,
    scene: &Scene,
    job: Job,
    size: u64,
) -> Result<(), Error> {
    let realm = scene.owner(job.object())?;
    if chunk.bytes != 0 && chunk.realm != realm {
        plan.seal(chunk);
    }
    if chunk.bytes != 0 && chunk.bytes + size > STAGING_CHUNK_BYTES {
        plan.seal(chunk);
    }
    chunk.realm = realm;
    chunk.push(job, size);
    if chunk.bytes >= STAGING_CHUNK_BYTES {
        plan.seal(chunk);
    }
    Ok(())
}

pub(crate) struct Staging {
    pub(crate) buffer: vk::Buffer,
    pub(crate) memory: vk::DeviceMemory,
}

pub(crate) fn create_staging(context: &Context, size: u64) -> Result<Staging, Error> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = check("vkCreateBuffer", unsafe {
        context.device.create_buffer(&info, None)
    })?;
    let requirements = unsafe { context.device.get_buffer_memory_requirements(buffer) };
    let visible = vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT;
    let preferred = context.find_memory_type(
        requirements.memory_type_bits,
        visible,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    );
    let fallback = context.find_memory_type(
        requirements.memory_type_bits,
        visible,
        vk::MemoryPropertyFlags::empty(),
    );
    let mut candidates: Vec<u32> = [preferred, fallback].into_iter().flatten().collect();
    candidates.dedup();
    for memory_type in candidates {
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size.max(1))
            .memory_type_index(memory_type);
        match unsafe { context.device.allocate_memory(&allocate, None) } {
            Ok(memory) => {
                check("vkBindBufferMemory", unsafe {
                    context.device.bind_buffer_memory(buffer, memory, 0)
                })?;
                return Ok(Staging { buffer, memory });
            }
            Err(_) => continue,
        }
    }
    unsafe { context.device.destroy_buffer(buffer, None) };
    Err(Error::MemoryType)
}

fn write_chunk(
    pointer: *mut std::ffi::c_void,
    chunk: &Chunk,
    contents: &BTreeMap<ObjectId, ContentSnapshot>,
    scene: &Scene,
    patcher: &mut Patcher,
    patched: &mut Patched,
) -> Result<(), Error> {
    let base = pointer.cast::<u8>();
    for (job, offset) in &chunk.jobs {
        enum Bytes<'a> {
            Borrowed(&'a [u8]),
            Owned(Vec<u8>),
        }
        impl Bytes<'_> {
            fn slice(&self) -> &[u8] {
                match self {
                    Self::Borrowed(data) => data,
                    Self::Owned(data) => data,
                }
            }
        }
        let (source, length) = match job {
            Job::Buffer {
                buffer,
                offset,
                size,
            } => {
                let snapshot = contents
                    .get(buffer)
                    .ok_or(Error::MissingObject(buffer.raw()))?;
                let Content::Buffer { data, .. } = &snapshot.content else {
                    return Err(Error::MissingContent(*buffer));
                };
                let start = *offset as usize;
                let left = data.len().saturating_sub(start);
                let length = left.min(*size as usize);
                let bytes = if patcher.needs(*buffer) {
                    let image = patched.buffer_image(patcher, *buffer, data)?;
                    Bytes::Owned(image[start..start + length].to_vec())
                } else {
                    Bytes::Borrowed(&data[start..start + length])
                };
                (bytes, length)
            }
            Job::Image { layer, .. } => (Bytes::Borrowed(layer.data.as_slice()), layer.data.len()),
            Job::Memory {
                memory,
                range,
                memory_offset,
                size,
            } => {
                let snapshot = contents
                    .get(memory)
                    .ok_or(Error::MissingObject(memory.raw()))?;
                let Content::Memory { ranges, .. } = &snapshot.content else {
                    return Err(Error::MissingContent(*memory));
                };
                let allocation = scene.memory_size(*memory)?;
                patched.memory(patcher, *memory, allocation, ranges)?;
                let index = *range;
                let range = ranges.get(index).ok_or(Error::MissingContent(*memory))?;
                let start = memory_offset
                    .checked_sub(range.offset)
                    .ok_or(Error::MissingContent(*memory))? as usize;
                let left = range.data.len().saturating_sub(start);
                let length = left.min(*size as usize);
                let segment = patched
                    .memory_segment(*memory, index)
                    .filter(|(offset, data)| {
                        *offset == range.offset && data.len() == range.data.len()
                    });
                let bytes = match segment {
                    Some((_, data)) => Bytes::Borrowed(&data[start..start + length]),
                    None => Bytes::Borrowed(&range.data[start..start + length]),
                };
                (bytes, length)
            }
        };
        if length != 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    source.slice().as_ptr(),
                    base.add(*offset as usize),
                    length,
                );
            }
        }
    }
    Ok(())
}

fn record_chunk(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    staging: vk::Buffer,
    chunk: &mut Chunk,
    scene: &mut Scene,
    plan: &mut Plan,
    contents: &BTreeMap<ObjectId, ContentSnapshot>,
    lease: &mut crate::transfer::Lease<'_>,
) -> Result<(), Error> {
    let mut prepared: Vec<ObjectId> = Vec::new();
    for (job, _) in &chunk.jobs {
        let Job::Image { image, .. } = job else {
            continue;
        };
        if prepared.contains(image) {
            continue;
        }
        prepared.push(*image);
        let Some(snapshot) = contents.get(image) else {
            continue;
        };
        let Content::Image { layers, .. } = &snapshot.content else {
            continue;
        };
        let mut aspects = Vec::new();
        for layer in layers {
            if !aspects.contains(&layer.aspect) {
                aspects.push(layer.aspect);
            }
        }
        for aspect in aspects {
            scene.ensure_layout(
                device,
                command_buffer,
                *image,
                &full_range(aspect),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL.as_raw() as u32,
            )?;
        }
    }
    for (job, offset) in &chunk.jobs {
        match job {
            Job::Buffer {
                buffer,
                offset: source,
                size,
            } => {
                let handle = scene
                    .buffers
                    .get(buffer)
                    .copied()
                    .ok_or(Error::MissingObject(buffer.raw()))?;
                let region = vk::BufferCopy::default()
                    .src_offset(*offset)
                    .dst_offset(*source)
                    .size(*size);
                unsafe {
                    device.cmd_copy_buffer(command_buffer, staging, handle, &[region]);
                }
            }
            Job::Memory {
                memory,
                memory_offset,
                size,
                ..
            } => {
                let handle = scene.memory(*memory)?;
                let allocation = scene.memory_size(*memory)?;
                let (alias, pad) = bind_alias(
                    device,
                    *memory,
                    handle,
                    *memory_offset,
                    *size,
                    allocation,
                    vk::BufferUsageFlags::TRANSFER_DST,
                )?;
                lease.defer(crate::transfer::Garbage::Buffer(alias));
                let region = vk::BufferCopy::default()
                    .src_offset(*offset)
                    .dst_offset(pad)
                    .size(*size);
                unsafe {
                    device.cmd_copy_buffer(command_buffer, staging, alias, &[region]);
                }
            }
            Job::Image {
                image,
                format,
                extent,
                layer,
            } => {
                let handle = scene
                    .images
                    .get(image)
                    .copied()
                    .ok_or(Error::MissingObject(image.raw()))?;
                let geometry = layer_geometry(*image, *format, *extent, layer)?;
                let region = upload_region(layer, *offset, geometry);
                unsafe {
                    device.cmd_copy_buffer_to_image(
                        command_buffer,
                        staging,
                        handle,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                }
            }
        }
    }
    let mut uploaded = BTreeMap::new();
    for (job, _) in &chunk.jobs {
        if let Job::Image { image, .. } = job {
            *uploaded.entry(*image).or_insert(0usize) += 1;
        }
    }
    let mut completed: Vec<ObjectId> = Vec::new();
    for (image, count) in uploaded {
        let Some(remaining) = plan.remaining_layers.get_mut(&image) else {
            continue;
        };
        let Some(left) = remaining.checked_sub(count) else {
            continue;
        };
        *remaining = left;
        if left == 0 {
            completed.push(image);
        }
    }
    let mut finished = Vec::new();
    for image in completed {
        plan.remaining_layers.remove(&image);
        let Some(records) = plan.layouts.get(&image) else {
            continue;
        };
        finished.push((image, records.clone()));
    }
    for (image, records) in finished {
        for entry in &records {
            scene.ensure_layout(device, command_buffer, image, &entry.range, entry.layout)?;
        }
    }
    Ok(())
}

pub(crate) fn bind_alias(
    device: &ash::Device,
    memory: ObjectId,
    handle: vk::DeviceMemory,
    memory_offset: u64,
    size: u64,
    allocation: u64,
    usage: vk::BufferUsageFlags,
) -> Result<(vk::Buffer, u64), Error> {
    let mut pad = 0u64;
    for _ in 0..4 {
        let extent = size + pad;
        let info = vk::BufferCreateInfo::default()
            .size(extent.max(1))
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = check("vkCreateBuffer", unsafe {
            device.create_buffer(&info, None)
        })?;
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let alignment = requirements.alignment.max(1);
        let bind_offset = memory_offset - memory_offset % alignment;
        let bind_end =
            bind_offset
                .checked_add(requirements.size)
                .ok_or(Error::UnaliasableMemoryRange {
                    memory: memory.raw(),
                    offset: memory_offset,
                })?;
        if memory_offset - bind_offset == pad {
            if bind_end > allocation {
                unsafe { device.destroy_buffer(buffer, None) };
                return Err(Error::UnaliasableMemoryRange {
                    memory: memory.raw(),
                    offset: memory_offset,
                });
            }
            check("vkBindBufferMemory", unsafe {
                device.bind_buffer_memory(buffer, handle, bind_offset)
            })?;
            return Ok((buffer, pad));
        }
        pad = memory_offset - bind_offset;
        unsafe { device.destroy_buffer(buffer, None) };
    }
    Err(Error::UnaliasableMemoryRange {
        memory: memory.raw(),
        offset: memory_offset,
    })
}

pub(crate) fn full_range(aspect: ImageAspect) -> SubresourceRange {
    SubresourceRange {
        aspect: aspect_flag(aspect),
        base_mip_level: 0,
        level_count: REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: REMAINING_ARRAY_LAYERS,
    }
}

fn layer_geometry(
    image: ObjectId,
    format: lampas_image::PixelFormat,
    extent: [u32; 3],
    layer: &ContentLayer,
) -> Result<lampas_image::SubresourceGeometry, Error> {
    let layout = format
        .aspect_layout(layer.aspect)
        .ok_or(Error::UnreadableFormat {
            id: image,
            format: format.name(),
        })?;
    let geometry = layout.geometry(extent, layer.mip_level);
    if geometry.bytes() != layer.data.len() as u64 || geometry.row_bytes != layer.row_pitch {
        return Err(Error::ContentGeometry {
            id: image,
            mip_level: layer.mip_level,
            array_layer: layer.array_layer,
            aspect: layer.aspect.name(),
        });
    }
    Ok(geometry)
}

fn upload_region(
    layer: &ContentLayer,
    offset: u64,
    geometry: lampas_image::SubresourceGeometry,
) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(offset)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(aspect_flags(layer.aspect))
                .mip_level(layer.mip_level)
                .base_array_layer(layer.array_layer)
                .layer_count(1),
        )
        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
        .image_extent(vk::Extent3D {
            width: geometry.copy_extent[0],
            height: geometry.copy_extent[1],
            depth: geometry.copy_extent[2],
        })
}

fn align(value: u64) -> u64 {
    value.div_ceil(ALIGNMENT) * ALIGNMENT
}

fn aspect_flags(aspect: ImageAspect) -> vk::ImageAspectFlags {
    match aspect {
        ImageAspect::Color => vk::ImageAspectFlags::COLOR,
        ImageAspect::Depth => vk::ImageAspectFlags::DEPTH,
        ImageAspect::Stencil => vk::ImageAspectFlags::STENCIL,
        ImageAspect::Plane0 => vk::ImageAspectFlags::PLANE_0,
        ImageAspect::Plane1 => vk::ImageAspectFlags::PLANE_1,
        ImageAspect::Plane2 => vk::ImageAspectFlags::PLANE_2,
    }
}
