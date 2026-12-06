use std::collections::BTreeMap;
use std::ffi::c_void;

use ash::vk;
use lampas_core::ObjectId;
use lampas_image::ImageAspect;
use lampas_model::vulkan::layout::{REMAINING_ARRAY_LAYERS, REMAINING_MIP_LEVELS, aspect_flag};
use lampas_model::vulkan::{Content, ContentLayer, ContentSnapshot, SubresourceRange};

use crate::context::{Context, image_layout};
use crate::error::{Error, check};
use crate::object::Scene;

const ALIGNMENT: u64 = 16;

enum Placement {
    Buffer {
        id: ObjectId,
        size: u64,
        offset: u64,
    },
    Image {
        id: ObjectId,
        extent: [u32; 3],
        layers: Vec<(ContentLayer, u64)>,
    },
}

pub fn upload(
    scene: &mut Scene,
    context: &Context,
    queue: vk::Queue,
    family: u32,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    let mut placements = Vec::new();
    let mut cursor = 0u64;
    for (id, snapshot) in &scene.start_contents {
        if !snapshot.complete {
            warnings.push(format!(
                "resource #{id} was captured with incomplete content, so replay starts without it"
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
                placements.push(Placement::Buffer {
                    id: *id,
                    size: data.len() as u64,
                    offset: cursor,
                });
                cursor = align(cursor + data.len() as u64);
            }
            Content::Image {
                extent,
                source_samples,
                samples,
                layers,
                ..
            } => {
                if *source_samples > 1 {
                    warnings.push(format!(
                        "image #{id} is multisampled and its captured content holds {} instead of the original {source_samples} samples",
                        samples.describe(*source_samples)
                    ));
                    continue;
                }
                let mut offset = cursor;
                let mut placed = Vec::with_capacity(layers.len());
                for layer in layers {
                    placed.push((layer.clone(), offset));
                    offset = align(offset + layer.data.len() as u64);
                }
                placements.push(Placement::Image {
                    id: *id,
                    extent: *extent,
                    layers: placed,
                });
                cursor = offset;
            }
        }
    }
    if cursor == 0 {
        return Ok(());
    }
    let contents = std::mem::take(&mut scene.start_contents);
    let staging = create_staging(context, cursor)?;
    let pointer = check("vkMapMemory", unsafe {
        context
            .device
            .map_memory(staging.memory, 0, cursor, vk::MemoryMapFlags::empty())
    })?;
    write_contents(pointer, &placements, &contents)?;
    unsafe { context.device.unmap_memory(staging.memory) };
    let recorded = context.one_shot(queue, family, |command_buffer| {
        record_uploads(
            &context.device,
            command_buffer,
            staging.buffer,
            &placements,
            &contents,
            scene,
        )
    })?;
    unsafe {
        context.device.destroy_buffer(staging.buffer, None);
        context.device.free_memory(staging.memory, None);
    }
    recorded?;
    scene.start_contents = contents;
    Ok(())
}

struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
}

fn create_staging(context: &Context, size: u64) -> Result<Staging, Error> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_SRC)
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

fn write_contents(
    pointer: *mut c_void,
    placements: &[Placement],
    contents: &BTreeMap<ObjectId, ContentSnapshot>,
) -> Result<(), Error> {
    let base = pointer.cast::<u8>();
    for placement in placements {
        match placement {
            Placement::Buffer { id, size, offset } => {
                let snapshot = contents.get(id).ok_or(Error::MissingObject(id.raw()))?;
                let Content::Buffer { data, .. } = &snapshot.content else {
                    return Err(Error::MissingContent(*id));
                };
                let length = (*size as usize).min(data.len());
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        base.add(*offset as usize),
                        length,
                    );
                }
            }
            Placement::Image { id, layers, .. } => {
                let snapshot = contents.get(id).ok_or(Error::MissingObject(id.raw()))?;
                let Content::Image { layers: source, .. } = &snapshot.content else {
                    return Err(Error::MissingContent(*id));
                };
                for (layer, offset) in layers {
                    let data = &source
                        .iter()
                        .find(|source| {
                            source.mip_level == layer.mip_level
                                && source.array_layer == layer.array_layer
                                && source.aspect == layer.aspect
                        })
                        .ok_or(Error::MissingContent(*id))?
                        .data;
                    let length = data.len().min(layer.data.len());
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            base.add(*offset as usize),
                            length,
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

fn record_uploads(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    staging: vk::Buffer,
    placements: &[Placement],
    contents: &BTreeMap<ObjectId, ContentSnapshot>,
    scene: &mut Scene,
) -> Result<(), Error> {
    for placement in placements {
        match placement {
            Placement::Buffer {
                id, size, offset, ..
            } => {
                let region = vk::BufferCopy::default()
                    .src_offset(*offset)
                    .dst_offset(0)
                    .size(*size);
                let buffer = scene
                    .buffers
                    .get(id)
                    .copied()
                    .ok_or(Error::MissingObject(id.raw()))?;
                unsafe {
                    device.cmd_copy_buffer(command_buffer, staging, buffer, &[region]);
                }
            }
            Placement::Image {
                id, extent, layers, ..
            } => {
                let image = scene
                    .images
                    .get(id)
                    .copied()
                    .ok_or(Error::MissingObject(id.raw()))?;
                let mut uploaded_aspects = Vec::new();
                for (layer, _) in layers {
                    if !uploaded_aspects.contains(&layer.aspect) {
                        uploaded_aspects.push(layer.aspect);
                    }
                }
                for aspect in &uploaded_aspects {
                    scene.ensure_layout(
                        device,
                        command_buffer,
                        *id,
                        &full_range(*aspect),
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    )?;
                }
                for (layer, offset) in layers {
                    let region =
                        upload_region(layer, *offset, mip_extent(*extent, layer.mip_level));
                    unsafe {
                        device.cmd_copy_buffer_to_image(
                            command_buffer,
                            staging,
                            image,
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                            &[region],
                        );
                    }
                }
                let snapshot = contents.get(id).ok_or(Error::MissingObject(id.raw()))?;
                if snapshot.layouts.is_empty() {
                    continue;
                }
                for aspect in &uploaded_aspects {
                    if let Some(layouts) = scene.layouts.get_mut(id) {
                        layouts.set(
                            &full_range(*aspect),
                            vk::ImageLayout::TRANSFER_DST_OPTIMAL.as_raw() as u32,
                        );
                    }
                }
                for entry in &snapshot.layouts {
                    scene.ensure_layout(
                        device,
                        command_buffer,
                        *id,
                        &entry.range,
                        image_layout(entry.layout),
                    )?;
                }
            }
        }
    }
    Ok(())
}

fn full_range(aspect: ImageAspect) -> SubresourceRange {
    SubresourceRange {
        aspect: aspect_flag(aspect),
        base_mip_level: 0,
        level_count: REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: REMAINING_ARRAY_LAYERS,
    }
}

fn upload_region(layer: &ContentLayer, offset: u64, extent: [u32; 3]) -> vk::BufferImageCopy {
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
            width: extent[0],
            height: extent[1],
            depth: extent[2],
        })
}

fn mip_extent(extent: [u32; 3], mip_level: u32) -> [u32; 3] {
    let shift = |value: u32| (value >> mip_level).max(1);
    [shift(extent[0]), shift(extent[1]), shift(extent[2])]
}

fn align(value: u64) -> u64 {
    value.div_ceil(ALIGNMENT) * ALIGNMENT
}

fn aspect_flags(aspect: ImageAspect) -> vk::ImageAspectFlags {
    match aspect {
        ImageAspect::Color => vk::ImageAspectFlags::COLOR,
        ImageAspect::Depth => vk::ImageAspectFlags::DEPTH,
        ImageAspect::Stencil => vk::ImageAspectFlags::STENCIL,
    }
}
