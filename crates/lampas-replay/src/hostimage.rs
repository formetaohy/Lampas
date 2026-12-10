use ash::vk;
use lampas_model::vulkan::{
    HostImageEvent, HostImageOp, ImageCopyRegion, ImageWrite, SubresourceLayers,
};

use crate::context::Context;
use crate::error::{Error, check};
use crate::object::Scene;

const ALIGNMENT: u64 = 4;

fn model_range(layers: &SubresourceLayers) -> lampas_model::vulkan::SubresourceRange {
    lampas_model::vulkan::SubresourceRange {
        aspect: layers.aspect,
        base_mip_level: layers.mip_level,
        level_count: 1,
        base_array_layer: layers.base_array_layer,
        layer_count: layers.layer_count,
    }
}

pub fn apply_one(
    scene: &mut Scene,
    federation: &crate::federation::Federation,
    capture: &lampas_frame::Capture,
    frame: u32,
    event: &HostImageEvent,
) -> Result<(), Error> {
    match &event.op {
        HostImageOp::Transition(transitions) => {
            let mut grouped: std::collections::BTreeMap<
                usize,
                Vec<&lampas_model::vulkan::HostLayoutTransition>,
            > = std::collections::BTreeMap::new();
            for transition in transitions {
                grouped
                    .entry(scene.owner(transition.image))
                    .or_default()
                    .push(transition);
            }
            for (realm, group) in grouped {
                let context = federation.realm(realm);
                let (queue, family) = context.upload_queue(capture, frame)?;
                let device = &context.device;
                let recorded = context.one_shot(queue, family, |command_buffer| {
                    for transition in group {
                        scene.ensure_layout(
                            device,
                            command_buffer,
                            transition.image,
                            &transition.range,
                            crate::context::image_layout(transition.new_layout),
                        )?;
                    }
                    Ok::<(), Error>(())
                });
                recorded??;
            }
            Ok(())
        }
        HostImageOp::Upload(uploads) => {
            let mut grouped: std::collections::BTreeMap<usize, Vec<&ImageWrite>> =
                std::collections::BTreeMap::new();
            for write in uploads {
                grouped
                    .entry(scene.owner(write.image))
                    .or_default()
                    .push(write);
            }
            for (realm, group) in grouped {
                let context = federation.realm(realm);
                let (queue, family) = context.upload_queue(capture, frame)?;
                upload(scene, context, queue, family, &group)?;
            }
            Ok(())
        }
        HostImageOp::Download(_) => Ok(()),
        HostImageOp::Copy(regions) => {
            let mut grouped: std::collections::BTreeMap<usize, Vec<&ImageCopyRegion>> =
                std::collections::BTreeMap::new();
            for region in regions {
                grouped
                    .entry(scene.owner(region.destination))
                    .or_default()
                    .push(region);
            }
            for (realm, group) in grouped {
                let context = federation.realm(realm);
                let (queue, family) = context.upload_queue(capture, frame)?;
                copy(scene, context, queue, family, &group)?;
            }
            Ok(())
        }
    }
}

struct Placement<'a> {
    write: &'a ImageWrite,
    offset: u64,
}

fn upload(
    scene: &mut Scene,
    context: &Context,
    queue: vk::Queue,
    family: u32,
    writes: &[&ImageWrite],
) -> Result<(), Error> {
    let mut placements = Vec::with_capacity(writes.len());
    let mut total = 0u64;
    for write in writes {
        let size = write.data.len() as u64;
        placements.push(Placement {
            write,
            offset: total,
        });
        total = (total + size).div_ceil(ALIGNMENT) * ALIGNMENT;
    }
    if total == 0 {
        return Ok(());
    }
    let staging = crate::content::create_staging(context, total)?;
    let pointer = check("vkMapMemory", unsafe {
        context
            .device
            .map_memory(staging.memory, 0, total, vk::MemoryMapFlags::empty())
    })?;
    for placement in &placements {
        let Ok(offset) = usize::try_from(placement.offset) else {
            continue;
        };
        unsafe {
            std::ptr::copy_nonoverlapping(
                placement.write.data.as_ptr(),
                pointer.cast::<u8>().add(offset),
                placement.write.data.len(),
            );
        }
    }
    unsafe { context.device.unmap_memory(staging.memory) };
    let recorded = context.one_shot(queue, family, |command_buffer| {
        for placement in &placements {
            let write = placement.write;
            let handle = scene.image(write.image)?;
            scene.ensure_layout(
                &context.device,
                command_buffer,
                write.image,
                &model_range(&write.subresource),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )?;
            let region = vk::BufferImageCopy::default()
                .buffer_offset(placement.offset)
                .buffer_row_length(write.row_length)
                .buffer_image_height(write.image_height)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::from_raw(write.subresource.aspect))
                        .mip_level(write.subresource.mip_level)
                        .base_array_layer(write.subresource.base_array_layer)
                        .layer_count(write.subresource.layer_count),
                )
                .image_offset(vk::Offset3D {
                    x: write.offset[0],
                    y: write.offset[1],
                    z: write.offset[2],
                })
                .image_extent(vk::Extent3D {
                    width: write.extent[0].max(1),
                    height: write.extent[1].max(1),
                    depth: write.extent[2].max(1),
                });
            unsafe {
                context.device.cmd_copy_buffer_to_image(
                    command_buffer,
                    staging.buffer,
                    handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[region],
                );
            }
            scene.ensure_layout(
                &context.device,
                command_buffer,
                write.image,
                &model_range(&write.subresource),
                crate::context::image_layout(write.layout),
            )?;
        }
        Ok::<(), Error>(())
    });
    unsafe {
        context.device.destroy_buffer(staging.buffer, None);
        context.device.free_memory(staging.memory, None);
    }
    recorded??;
    Ok(())
}

fn copy(
    scene: &mut Scene,
    context: &Context,
    queue: vk::Queue,
    family: u32,
    regions: &[&ImageCopyRegion],
) -> Result<(), Error> {
    let recorded = context.one_shot(queue, family, |command_buffer| {
        for &region in regions {
            let handle = scene.image(region.destination)?;
            scene.ensure_layout(
                &context.device,
                command_buffer,
                region.destination,
                &model_range(&region.destination_subresource),
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
            )?;
            let source = scene.image(region.source)?;
            scene.ensure_layout(
                &context.device,
                command_buffer,
                region.source,
                &model_range(&region.source_subresource),
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let copy = vk::ImageCopy::default()
                .src_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::from_raw(
                            region.source_subresource.aspect,
                        ))
                        .mip_level(region.source_subresource.mip_level)
                        .base_array_layer(region.source_subresource.base_array_layer)
                        .layer_count(region.source_subresource.layer_count),
                )
                .src_offset(vk::Offset3D {
                    x: region.source_offset[0],
                    y: region.source_offset[1],
                    z: region.source_offset[2],
                })
                .dst_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::from_raw(
                            region.destination_subresource.aspect,
                        ))
                        .mip_level(region.destination_subresource.mip_level)
                        .base_array_layer(region.destination_subresource.base_array_layer)
                        .layer_count(region.destination_subresource.layer_count),
                )
                .dst_offset(vk::Offset3D {
                    x: region.destination_offset[0],
                    y: region.destination_offset[1],
                    z: region.destination_offset[2],
                })
                .extent(vk::Extent3D {
                    width: region.extent[0].max(1),
                    height: region.extent[1].max(1),
                    depth: region.extent[2].max(1),
                });
            unsafe {
                context.device.cmd_copy_image(
                    command_buffer,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    &[copy],
                );
            }
            scene.ensure_layout(
                &context.device,
                command_buffer,
                region.destination,
                &model_range(&region.destination_subresource),
                crate::context::image_layout(region.destination_layout),
            )?;
            scene.ensure_layout(
                &context.device,
                command_buffer,
                region.source,
                &model_range(&region.source_subresource),
                crate::context::image_layout(region.source_layout),
            )?;
        }
        Ok::<(), Error>(())
    });
    recorded??;
    Ok(())
}
