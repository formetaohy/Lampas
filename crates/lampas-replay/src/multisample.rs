use std::collections::BTreeMap;

use ash::vk;
use lampas_core::ObjectId;
use lampas_image::ImageAspect;
use lampas_model::vulkan::{Content, ContentSnapshot, LayoutRange};

use crate::context::Context;
use crate::error::{Error, check};
use crate::object::Scene;

struct ImageRestore {
    id: ObjectId,
    format: vk::Format,
    pixel: lampas_image::PixelFormat,
    extent: [u32; 3],
    samples: u32,
    layers: Vec<(lampas_model::vulkan::ContentLayer, u64)>,
    layouts: Vec<LayoutRange>,
}

impl ImageRestore {
    fn layer_extent(&self, layer: &lampas_model::vulkan::ContentLayer) -> [u32; 2] {
        let mip = lampas_image::mip_extent(self.extent, layer.mip_level);
        [mip[0].max(1), mip[1].max(1)]
    }
}

pub fn restore_multisampled(
    scene: &mut Scene,
    federation: &crate::federation::Federation,
    capture: &lampas_frame::Capture,
    frame: u32,
    contents: &BTreeMap<ObjectId, ContentSnapshot>,
    warnings: &mut Vec<String>,
    transfers: &mut [Option<crate::transfer::Transfer>],
) -> Result<(), Error> {
    let mut images: BTreeMap<ObjectId, ImageRestore> = BTreeMap::new();
    for (id, snapshot) in contents {
        if !snapshot.is_complete() {
            continue;
        }
        let Content::Image {
            format,
            extent,
            source_samples,
            samples,
            layers,
            ..
        } = &snapshot.content
        else {
            continue;
        };
        if *source_samples <= 1 {
            continue;
        }
        let lampas_model::vulkan::ContentSamples::Sampled { samples: stored } = samples else {
            continue;
        };
        if *stored < *source_samples {
            warnings.push(format!(
                "image #{id} holds {stored} of {source_samples} samples, so replay restores only the stored samples and leaves the rest undefined"
            ));
        }
        images.insert(
            *id,
            ImageRestore {
                id: *id,
                format: vk::Format::from_raw(format.vulkan_code() as i32),
                pixel: *format,
                extent: *extent,
                samples: *source_samples,
                layers: layers
                    .iter()
                    .map(|layer| (layer.clone(), layer.data.len() as u64))
                    .collect(),
                layouts: snapshot.layouts.clone(),
            },
        );
    }
    if images.is_empty() {
        return Ok(());
    }
    let mut grouped: BTreeMap<usize, Vec<ImageRestore>> = BTreeMap::new();
    for (id, image) in images {
        grouped.entry(scene.owner(id)?).or_default().push(image);
    }
    for (realm, group) in grouped {
        let transfer = crate::content::transfer_for(transfers, federation, capture, frame, realm)?;
        let context = federation.realm(realm);
        let mut restorer = lampas_multisample::Restorer::create(&context.device)
            .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
        let pool_sizes = [vk::DescriptorPoolSize {
            ty: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 1024,
        }];
        let pool_info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(1024)
            .pool_sizes(&pool_sizes);
        let pool = check("vkCreateDescriptorPool", unsafe {
            context.device.create_descriptor_pool(&pool_info, None)
        })?;
        for image in &group {
            restore_image(
                scene,
                context,
                transfer,
                image,
                &mut restorer,
                pool,
                warnings,
            )?;
        }
        transfer.retain(crate::transfer::Garbage::DescriptorPool(pool));
        transfer.retain(crate::transfer::Garbage::Restorer(Box::new(restorer)));
    }
    Ok(())
}

fn restore_image(
    scene: &mut Scene,
    context: &Context,
    transfer: &mut crate::transfer::Transfer,
    image: &ImageRestore,
    restorer: &mut lampas_multisample::Restorer,
    pool: vk::DescriptorPool,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    let total: u64 = image
        .layers
        .iter()
        .map(|(_, len)| len.div_ceil(16) * 16)
        .sum::<u64>()
        .max(1);
    let mut lease = transfer.acquire()?;
    let dedicated = match total <= lease.capacity() {
        true => None,
        false => Some(crate::content::create_staging(context, total)?),
    };
    let staging_buffer = match &dedicated {
        Some(staging) => staging.buffer,
        None => lease.buffer(),
    };
    let base = match &dedicated {
        Some(staging) => check("vkMapMemory", unsafe {
            context
                .device
                .map_memory(staging.memory, 0, total, vk::MemoryMapFlags::empty())
        })?
        .cast::<u8>(),
        None => lease.memory(),
    };
    let mut offsets: BTreeMap<(u32, u32, u32, ImageAspect), u64> = BTreeMap::new();
    let mut cursor = 0u64;
    for (layer, len) in &image.layers {
        if *len > 0 {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    layer.data.as_ptr(),
                    base.add(cursor as usize),
                    *len as usize,
                );
            }
        }
        offsets.insert(
            (
                layer.mip_level,
                layer.array_layer,
                layer.sample,
                layer.aspect,
            ),
            cursor,
        );
        cursor += len.div_ceil(16) * 16;
    }
    if let Some(staging) = &dedicated {
        unsafe { context.device.unmap_memory(staging.memory) };
    }
    let handle = *scene
        .images
        .get(&image.id)
        .ok_or(Error::MissingObject(image.id.raw()))?;
    let mut transient_views: Vec<vk::ImageView> = Vec::new();
    let mut transient_framebuffers: Vec<vk::Framebuffer> = Vec::new();
    record_image(
        scene,
        context,
        lease.command(),
        image,
        handle,
        staging_buffer,
        &offsets,
        restorer,
        pool,
        &mut transient_views,
        &mut transient_framebuffers,
        warnings,
    )?;
    for view in transient_views {
        lease.defer(crate::transfer::Garbage::ImageView(view));
    }
    for framebuffer in transient_framebuffers {
        lease.defer(crate::transfer::Garbage::Framebuffer(framebuffer));
    }
    if let Some(staging) = dedicated {
        lease.defer(crate::transfer::Garbage::Buffer(staging.buffer));
        lease.defer(crate::transfer::Garbage::Memory(staging.memory));
    }
    lease.submit()?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_image(
    scene: &mut Scene,
    context: &Context,
    command_buffer: vk::CommandBuffer,
    image: &ImageRestore,
    handle: vk::Image,
    staging: vk::Buffer,
    offsets: &BTreeMap<(u32, u32, u32, ImageAspect), u64>,
    restorer: &mut lampas_multisample::Restorer,
    pool: vk::DescriptorPool,
    transient_views: &mut Vec<vk::ImageView>,
    transient_framebuffers: &mut Vec<vk::Framebuffer>,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    let device = &context.device;
    let mut aspects: Vec<ImageAspect> = Vec::new();
    for (layer, _) in &image.layers {
        if !aspects.contains(&layer.aspect) {
            aspects.push(layer.aspect);
        }
    }
    let color = aspects.contains(&ImageAspect::Color);
    let write_layout = if color {
        vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
    } else {
        vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
    };
    for aspect in &aspects {
        scene.ensure_layout(
            device,
            command_buffer,
            image.id,
            &crate::content::full_range(*aspect),
            write_layout.as_raw() as u32,
        )?;
    }
    for (layer, _) in &image.layers {
        let Some(packing) = lampas_multisample::SamplePacking::of(image.pixel, layer.aspect) else {
            warnings.push(format!(
                "image #{} layer {} sample {} aspect {} has no multisample packing, so it was not restored",
                image.id.raw(),
                layer.array_layer,
                layer.sample,
                layer.aspect.name()
            ));
            continue;
        };
        let offset = offsets
            .get(&(
                layer.mip_level,
                layer.array_layer,
                layer.sample,
                layer.aspect,
            ))
            .copied()
            .unwrap_or(0);
        match packing {
            lampas_multisample::SamplePacking::Color { texel_bytes } => {
                record_color_pass(
                    device,
                    command_buffer,
                    image,
                    handle,
                    staging,
                    layer,
                    texel_bytes,
                    offset,
                    restorer,
                    pool,
                    transient_views,
                    transient_framebuffers,
                    warnings,
                )?;
            }
            lampas_multisample::SamplePacking::Depth16
            | lampas_multisample::SamplePacking::Depth24
            | lampas_multisample::SamplePacking::Depth32Float => {
                record_depth_pass(
                    device,
                    command_buffer,
                    image,
                    handle,
                    staging,
                    layer,
                    packing,
                    offset,
                    restorer,
                    pool,
                    transient_views,
                    transient_framebuffers,
                )?;
            }
            lampas_multisample::SamplePacking::Stencil8 => {
                record_stencil_passes(
                    device,
                    command_buffer,
                    image,
                    handle,
                    staging,
                    layer,
                    offset,
                    restorer,
                    pool,
                    transient_views,
                    transient_framebuffers,
                )?;
            }
        }
    }
    for entry in &image.layouts {
        scene.ensure_layout(device, command_buffer, image.id, &entry.range, entry.layout)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_color_pass(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: &ImageRestore,
    handle: vk::Image,
    staging: vk::Buffer,
    layer: &lampas_model::vulkan::ContentLayer,
    texel_bytes: u32,
    offset: u64,
    restorer: &mut lampas_multisample::Restorer,
    pool: vk::DescriptorPool,
    transient_views: &mut Vec<vk::ImageView>,
    transient_framebuffers: &mut Vec<vk::Framebuffer>,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    let [width, height] = image.layer_extent(layer);
    let Some(bits) = lampas_multisample::color_view_format(texel_bytes) else {
        warnings.push(format!(
            "image #{} texels of {texel_bytes} bytes cannot be written through a color attachment",
            image.id.raw()
        ));
        return Ok(());
    };
    let view_format = vk::Format::from_raw(bits as i32);
    let view = create_view(
        device,
        handle,
        view_format,
        vk::ImageAspectFlags::COLOR,
        layer.array_layer,
        layer.mip_level,
    )?;
    transient_views.push(view);
    let samples = vk::SampleCountFlags::from_raw(image.samples.max(1));
    let render_pass = restorer
        .render_pass(
            device,
            lampas_multisample::PassKind::Color,
            view_format,
            samples,
            true,
        )
        .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
    let pipeline = restorer
        .pipeline(
            device,
            lampas_multisample::PassKind::Color,
            view_format,
            samples,
            true,
            layer.sample,
        )
        .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
    let set = allocate_set(device, pool, restorer.set_layout())?;
    let mut buffer_info = vk::DescriptorBufferInfo::default();
    let write =
        lampas_multisample::Restorer::input_descriptor_write(set, staging, &mut buffer_info);
    unsafe { device.update_descriptor_sets(std::slice::from_ref(&write), &[]) };
    record_pass(
        device,
        command_buffer,
        render_pass,
        view,
        width,
        height,
        None,
        transient_framebuffers,
    )?;
    let recorded = restorer.record_graphics(
        device,
        command_buffer,
        pipeline,
        set,
        width,
        height,
        lampas_multisample::SamplePacking::Color { texel_bytes },
        offset,
        layer.sample,
        lampas_multisample::NO_STENCIL_BIT,
    );
    end_pass(device, command_buffer);
    recorded.map_err(|error| Error::MultisampleRestore(error.to_string()))?;
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .new_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
        .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
        .dst_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(handle)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::COLOR)
                .base_mip_level(layer.mip_level)
                .level_count(1)
                .base_array_layer(layer.array_layer)
                .layer_count(1),
        );
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        )
    };
    Ok(())
}

fn record_pass(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    render_pass: vk::RenderPass,
    view: vk::ImageView,
    width: u32,
    height: u32,
    clear: Option<vk::ClearValue>,
    transient_framebuffers: &mut Vec<vk::Framebuffer>,
) -> Result<(), Error> {
    let framebuffer = check("vkCreateFramebuffer", unsafe {
        device.create_framebuffer(
            &vk::FramebufferCreateInfo::default()
                .render_pass(render_pass)
                .attachments(std::slice::from_ref(&view))
                .width(width)
                .height(height)
                .layers(1),
            None,
        )
    })?;
    transient_framebuffers.push(framebuffer);
    let area = vk::Rect2D {
        offset: vk::Offset2D { x: 0, y: 0 },
        extent: vk::Extent2D { width, height },
    };
    let mut info = vk::RenderPassBeginInfo::default()
        .render_pass(render_pass)
        .framebuffer(framebuffer)
        .render_area(area);
    let clears = [clear.unwrap_or_default()];
    if clear.is_some() {
        info = info.clear_values(&clears);
    }
    unsafe {
        device.cmd_begin_render_pass(command_buffer, &info, vk::SubpassContents::INLINE);
    }
    Ok(())
}

fn end_pass(device: &ash::Device, command_buffer: vk::CommandBuffer) {
    unsafe { device.cmd_end_render_pass(command_buffer) };
}

fn clear_stencil() -> vk::ClearValue {
    vk::ClearValue {
        depth_stencil: vk::ClearDepthStencilValue {
            depth: 0.0,
            stencil: 0,
        },
    }
}

fn create_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    aspect: vk::ImageAspectFlags,
    array_layer: u32,
    mip_level: u32,
) -> Result<vk::ImageView, Error> {
    check("vkCreateImageView", unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                .format(format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspect)
                        .base_mip_level(mip_level)
                        .level_count(1)
                        .base_array_layer(array_layer)
                        .layer_count(1),
                ),
            None,
        )
    })
}

fn allocate_set(
    device: &ash::Device,
    pool: vk::DescriptorPool,
    layout: vk::DescriptorSetLayout,
) -> Result<vk::DescriptorSet, Error> {
    let layouts = [layout];
    let allocate = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(&layouts);
    let sets = check("vkAllocateDescriptorSets", unsafe {
        device.allocate_descriptor_sets(&allocate)
    })?;
    Ok(sets[0])
}

#[allow(clippy::too_many_arguments)]
fn record_depth_pass(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: &ImageRestore,
    handle: vk::Image,
    staging: vk::Buffer,
    layer: &lampas_model::vulkan::ContentLayer,
    packing: lampas_multisample::SamplePacking,
    offset: u64,
    restorer: &mut lampas_multisample::Restorer,
    pool: vk::DescriptorPool,
    transient_views: &mut Vec<vk::ImageView>,
    transient_framebuffers: &mut Vec<vk::Framebuffer>,
) -> Result<(), Error> {
    let [width, height] = image.layer_extent(layer);
    let view = create_view(
        device,
        handle,
        image.format,
        vk::ImageAspectFlags::DEPTH,
        layer.array_layer,
        layer.mip_level,
    )?;
    transient_views.push(view);
    let samples = vk::SampleCountFlags::from_raw(image.samples.max(1));
    let render_pass = restorer
        .render_pass(
            device,
            lampas_multisample::PassKind::Depth,
            image.format,
            samples,
            true,
        )
        .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
    let pipeline = restorer
        .pipeline(
            device,
            lampas_multisample::PassKind::Depth,
            image.format,
            samples,
            true,
            layer.sample,
        )
        .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
    let set = allocate_set(device, pool, restorer.set_layout())?;
    let mut buffer_info = vk::DescriptorBufferInfo::default();
    let write =
        lampas_multisample::Restorer::input_descriptor_write(set, staging, &mut buffer_info);
    unsafe { device.update_descriptor_sets(std::slice::from_ref(&write), &[]) };
    record_pass(
        device,
        command_buffer,
        render_pass,
        view,
        width,
        height,
        None,
        transient_framebuffers,
    )?;
    let recorded = restorer.record_graphics(
        device,
        command_buffer,
        pipeline,
        set,
        width,
        height,
        packing,
        offset,
        layer.sample,
        lampas_multisample::NO_STENCIL_BIT,
    );
    end_pass(device, command_buffer);
    recorded.map_err(|error| Error::MultisampleRestore(error.to_string()))?;
    attachment_write_barrier(
        device,
        command_buffer,
        handle,
        write_aspect_mask(image.pixel, vk::ImageAspectFlags::DEPTH),
        layer.array_layer,
        layer.mip_level,
    );
    Ok(())
}

fn write_aspect_mask(
    format: lampas_image::PixelFormat,
    aspect: vk::ImageAspectFlags,
) -> vk::ImageAspectFlags {
    if format.combines_depth_stencil() {
        vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
    } else {
        aspect
    }
}

#[allow(clippy::too_many_arguments)]
fn record_stencil_passes(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: &ImageRestore,
    handle: vk::Image,
    staging: vk::Buffer,
    layer: &lampas_model::vulkan::ContentLayer,
    offset: u64,
    restorer: &mut lampas_multisample::Restorer,
    pool: vk::DescriptorPool,
    transient_views: &mut Vec<vk::ImageView>,
    transient_framebuffers: &mut Vec<vk::Framebuffer>,
) -> Result<(), Error> {
    let [width, height] = image.layer_extent(layer);
    let view = create_view(
        device,
        handle,
        image.format,
        vk::ImageAspectFlags::STENCIL,
        layer.array_layer,
        layer.mip_level,
    )?;
    transient_views.push(view);
    let samples = vk::SampleCountFlags::from_raw(image.samples.max(1));
    let set = allocate_set(device, pool, restorer.set_layout())?;
    let mut buffer_info = vk::DescriptorBufferInfo::default();
    let write =
        lampas_multisample::Restorer::input_descriptor_write(set, staging, &mut buffer_info);
    unsafe { device.update_descriptor_sets(std::slice::from_ref(&write), &[]) };
    for bit in 0..8u32 {
        let load = bit != 0;
        let render_pass = restorer
            .render_pass(
                device,
                lampas_multisample::PassKind::Stencil,
                image.format,
                samples,
                load,
            )
            .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
        let pipeline = restorer
            .pipeline(
                device,
                lampas_multisample::PassKind::Stencil,
                image.format,
                samples,
                load,
                layer.sample,
            )
            .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
        let clear = (!load).then(clear_stencil);
        record_pass(
            device,
            command_buffer,
            render_pass,
            view,
            width,
            height,
            clear,
            transient_framebuffers,
        )?;
        let recorded = restorer.record_graphics(
            device,
            command_buffer,
            pipeline,
            set,
            width,
            height,
            lampas_multisample::SamplePacking::Stencil8,
            offset,
            layer.sample,
            bit,
        );
        end_pass(device, command_buffer);
        recorded.map_err(|error| Error::MultisampleRestore(error.to_string()))?;
        attachment_write_barrier(
            device,
            command_buffer,
            handle,
            write_aspect_mask(image.pixel, vk::ImageAspectFlags::STENCIL),
            layer.array_layer,
            layer.mip_level,
        );
    }
    Ok(())
}

fn attachment_write_barrier(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    array_layer: u32,
    mip_level: u32,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        .new_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        .src_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
        .dst_access_mask(vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(aspect)
                .base_mip_level(mip_level)
                .level_count(1)
                .base_array_layer(array_layer)
                .layer_count(1),
        );
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        )
    };
}
