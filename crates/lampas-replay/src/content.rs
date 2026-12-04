use std::ffi::c_void;

use ash::vk;
use lampas_core::ObjectId;
use lampas_image::ImageAspect;
use lampas_model::vulkan::{Content, ContentLayer, ContentSnapshot};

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
        layout: vk::ImageLayout,
        layers: Vec<(ContentLayer, u64)>,
    },
}

pub fn upload(
    scene: &mut Scene,
    context: &Context,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    let mut placements = Vec::new();
    let mut cursor = 0u64;
    for (id, snapshot) in &scene.start_contents {
        match &snapshot.content {
            Content::Buffer { data, .. } => {
                if data.is_empty() {
                    continue;
                }
                placements.push(Placement::Buffer {
                    id: *id,
                    size: data.len() as u64,
                    offset: cursor,
                });
                cursor = align(cursor + data.len() as u64);
            }
            Content::Image { extent, layers, .. } => {
                let Some(layout) = snapshot.layout else {
                    warnings.push(format!(
                        "image #{id} has start content but no captured layout, so replay cannot restore it"
                    ));
                    continue;
                };
                let layout = image_layout(layout);
                if layout == vk::ImageLayout::UNDEFINED {
                    continue;
                }
                let layout = if layout == vk::ImageLayout::PREINITIALIZED {
                    vk::ImageLayout::GENERAL
                } else {
                    layout
                };
                let mut offset = cursor;
                let mut placed = Vec::with_capacity(layers.len());
                for layer in layers {
                    placed.push((layer.clone(), offset));
                    offset = align(offset + layer.data.len() as u64);
                }
                placements.push(Placement::Image {
                    id: *id,
                    extent: *extent,
                    layout,
                    layers: placed,
                });
                cursor = offset;
            }
        }
    }
    if cursor == 0 {
        return Ok(());
    }
    let staging = create_staging(context, cursor)?;
    let pointer = check("vkMapMemory", unsafe {
        context
            .device
            .map_memory(staging.memory, 0, cursor, vk::MemoryMapFlags::empty())
    })?;
    write_contents(pointer, &placements, &scene.start_contents);
    unsafe { context.device.unmap_memory(staging.memory) };
    unsafe {
        context.one_shot(|command_buffer| {
            record_uploads(
                &context.device,
                command_buffer,
                staging.buffer,
                &placements,
                scene,
            );
        })?;
        context.device.destroy_buffer(staging.buffer, None);
        context.device.free_memory(staging.memory, None);
    }
    for placement in &placements {
        if let Placement::Image { id, layout, .. } = placement {
            scene.layouts.insert(*id, layout.as_raw() as u32);
        }
    }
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
    let memory_type = context
        .find_memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .ok_or(Error::MemoryType)?;
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size.max(1))
        .memory_type_index(memory_type);
    let memory = check("vkAllocateMemory", unsafe {
        context.device.allocate_memory(&allocate, None)
    })?;
    check("vkBindBufferMemory", unsafe {
        context.device.bind_buffer_memory(buffer, memory, 0)
    })?;
    Ok(Staging { buffer, memory })
}

fn write_contents(
    pointer: *mut c_void,
    placements: &[Placement],
    contents: &std::collections::BTreeMap<ObjectId, ContentSnapshot>,
) {
    let base = pointer.cast::<u8>();
    for placement in placements {
        match placement {
            Placement::Buffer { id, offset, .. } => {
                let Content::Buffer { data, .. } =
                    &contents.get(id).expect("replay start content").content
                else {
                    continue;
                };
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        data.as_ptr(),
                        base.add(*offset as usize),
                        data.len(),
                    );
                }
            }
            Placement::Image { id, layers, .. } => {
                let Content::Image { layers: source, .. } =
                    &contents.get(id).expect("replay start content").content
                else {
                    continue;
                };
                for (layer, offset) in layers {
                    let data = &source
                        .iter()
                        .find(|source| {
                            source.mip_level == layer.mip_level
                                && source.array_layer == layer.array_layer
                                && source.aspect == layer.aspect
                        })
                        .expect("replay content layer")
                        .data;
                    unsafe {
                        std::ptr::copy_nonoverlapping(
                            data.as_ptr(),
                            base.add(*offset as usize),
                            data.len(),
                        );
                    }
                }
            }
        }
    }
}

fn record_uploads(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    staging: vk::Buffer,
    placements: &[Placement],
    scene: &Scene,
) {
    for placement in placements {
        match placement {
            Placement::Buffer {
                id, size, offset, ..
            } => {
                let region = vk::BufferCopy::default()
                    .src_offset(*offset)
                    .dst_offset(0)
                    .size(*size);
                let buffer = scene.buffers.get(id).copied().expect("replay buffer");
                unsafe {
                    device.cmd_copy_buffer(command_buffer, staging, buffer, &[region]);
                }
            }
            Placement::Image {
                id,
                extent,
                layout,
                layers,
            } => {
                let image = scene.images.get(id).copied().expect("replay image");
                let mut uploaded_aspects = Vec::new();
                for (layer, _) in layers {
                    if !uploaded_aspects.contains(&layer.aspect) {
                        uploaded_aspects.push(layer.aspect);
                    }
                }
                let layout_aspects = layout_aspects(&uploaded_aspects);
                let range = vk::ImageSubresourceRange::default()
                    .aspect_mask(layout_aspects)
                    .base_mip_level(0)
                    .level_count(vk::REMAINING_MIP_LEVELS)
                    .base_array_layer(0)
                    .layer_count(vk::REMAINING_ARRAY_LAYERS);
                barrier(
                    device,
                    command_buffer,
                    image,
                    vk::ImageLayout::UNDEFINED,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    range,
                    vk::AccessFlags::empty(),
                    vk::AccessFlags::TRANSFER_WRITE,
                );
                for (layer, offset) in layers {
                    let image_extent = mip_extent(*extent, layer.mip_level);
                    let region = vk::BufferImageCopy::default()
                        .buffer_offset(*offset)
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
                            width: image_extent[0],
                            height: image_extent[1],
                            depth: image_extent[2],
                        });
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
                barrier(
                    device,
                    command_buffer,
                    image,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    *layout,
                    range,
                    vk::AccessFlags::TRANSFER_WRITE,
                    vk::AccessFlags::empty(),
                );
            }
        }
    }
}

fn barrier(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    range: vk::ImageSubresourceRange,
    source_access: vk::AccessFlags,
    destination_access: vk::AccessFlags,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
        .src_access_mask(source_access)
        .dst_access_mask(destination_access);
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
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

fn layout_aspects(uploaded: &[ImageAspect]) -> vk::ImageAspectFlags {
    if uploaded.contains(&ImageAspect::Depth) && uploaded.contains(&ImageAspect::Stencil) {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else {
        uploaded
            .first()
            .map(|aspect| aspect_flags(*aspect))
            .unwrap_or(vk::ImageAspectFlags::COLOR)
    }
}
