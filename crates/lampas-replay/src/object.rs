use std::collections::{BTreeMap, HashMap};

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{
    Content, ContentSnapshot, Object, SubresourceLayouts, SubresourceRange,
};

use crate::context::{Context, image_layout};
use crate::error::{Error, check};

pub struct Scene {
    pub buffers: HashMap<ObjectId, vk::Buffer>,
    pub texel_views: HashMap<ObjectId, vk::BufferView>,
    pub images: HashMap<ObjectId, vk::Image>,
    pub image_formats: HashMap<ObjectId, vk::Format>,
    pub views: HashMap<ObjectId, vk::ImageView>,
    pub view_images: HashMap<ObjectId, ObjectId>,
    pub view_ranges: HashMap<ObjectId, SubresourceRange>,
    pub samplers: HashMap<ObjectId, vk::Sampler>,
    pub shaders: HashMap<ObjectId, vk::ShaderModule>,
    pub render_passes: HashMap<ObjectId, vk::RenderPass>,
    pub framebuffers: HashMap<ObjectId, vk::Framebuffer>,
    pub set_layouts: HashMap<ObjectId, vk::DescriptorSetLayout>,
    pub pipeline_layouts: HashMap<ObjectId, vk::PipelineLayout>,
    pub graphics_pipelines: HashMap<ObjectId, vk::Pipeline>,
    pub compute_pipelines: HashMap<ObjectId, vk::Pipeline>,
    pub descriptor_sets: HashMap<(ObjectId, u64), vk::DescriptorSet>,
    pub descriptor_sequences: HashMap<ObjectId, Vec<u64>>,
    pub descriptor_pool: Option<vk::DescriptorPool>,
    pub push_sets: HashMap<(u32, usize), vk::DescriptorSet>,
    pub push_layouts: HashMap<(u32, usize), ObjectId>,
    pub semaphores: HashMap<ObjectId, vk::Semaphore>,
    pub start_contents: BTreeMap<ObjectId, ContentSnapshot>,
    pub layouts: HashMap<ObjectId, SubresourceLayouts>,
    memory: HashMap<ObjectId, vk::DeviceMemory>,
}

impl Scene {
    pub fn create(context: &Context, capture: &Capture) -> Result<Self, Error> {
        let mut scene = Self {
            buffers: HashMap::new(),
            texel_views: HashMap::new(),
            images: HashMap::new(),
            image_formats: HashMap::new(),
            views: HashMap::new(),
            view_images: HashMap::new(),
            view_ranges: HashMap::new(),
            samplers: HashMap::new(),
            shaders: HashMap::new(),
            render_passes: HashMap::new(),
            framebuffers: HashMap::new(),
            set_layouts: HashMap::new(),
            pipeline_layouts: HashMap::new(),
            graphics_pipelines: HashMap::new(),
            compute_pipelines: HashMap::new(),
            descriptor_sets: HashMap::new(),
            descriptor_sequences: HashMap::new(),
            descriptor_pool: None,
            push_sets: HashMap::new(),
            push_layouts: HashMap::new(),
            semaphores: HashMap::new(),
            start_contents: BTreeMap::new(),
            layouts: HashMap::new(),
            memory: HashMap::new(),
        };
        for entry in capture.objects.iter() {
            match &entry.object {
                Object::Buffer(buffer) => {
                    scene.create_buffer(context, entry.id, buffer)?;
                }
                Object::Image(image) => {
                    scene.create_image(context, entry.id, image)?;
                }
                Object::Semaphore(semaphore) => {
                    scene.create_semaphore(context, entry.id, semaphore)?;
                }
                _ => {}
            }
        }
        for entry in capture.objects.iter() {
            match &entry.object {
                Object::BufferView(view) => {
                    scene.create_buffer_view(context, entry.id, view)?;
                }
                Object::ImageView(view) => {
                    scene.create_view(context, entry.id, view)?;
                }
                Object::Sampler(sampler) => {
                    scene.create_sampler(context, entry.id, sampler)?;
                }
                Object::Shader(shader) => {
                    scene.create_shader(context, entry.id, shader)?;
                }
                _ => {}
            }
        }
        for entry in capture.objects.iter() {
            if let Object::RenderPass(render_pass) = &entry.object {
                scene.create_render_pass(context, entry.id, render_pass)?;
            }
        }
        for entry in capture.objects.iter() {
            if let Object::Framebuffer(framebuffer) = &entry.object {
                scene.create_framebuffer(context, entry.id, framebuffer)?;
            }
        }
        for entry in capture.objects.iter() {
            if let Object::DescriptorSetLayout(layout) = &entry.object {
                scene.create_set_layout(context, entry.id, layout)?;
            }
        }
        for entry in capture.objects.iter() {
            if let Object::PipelineLayout(layout) = &entry.object {
                scene.create_pipeline_layout(context, entry.id, layout)?;
            }
        }
        crate::pipeline::create_pipelines(&mut scene, context, capture)?;
        for id in capture.contents.keys().copied() {
            if let Some(content) = capture.resource_content(id)
                && let Some(start) = content.start.as_ref()
            {
                scene.start_contents.insert(id, start.clone());
            }
        }

        Ok(scene)
    }

    fn create_buffer(
        &mut self,
        context: &Context,
        id: ObjectId,
        buffer: &lampas_model::vulkan::Buffer,
    ) -> Result<(), Error> {
        let info = vk::BufferCreateInfo::default()
            .size(buffer.size)
            .usage(
                vk::BufferUsageFlags::from_raw(buffer.usage)
                    | vk::BufferUsageFlags::TRANSFER_SRC
                    | vk::BufferUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(
                if buffer.sharing_mode == vk::SharingMode::CONCURRENT.as_raw() as u32 {
                    vk::SharingMode::CONCURRENT
                } else {
                    vk::SharingMode::EXCLUSIVE
                },
            )
            .queue_family_indices(&buffer.queue_families);
        let handle = check("vkCreateBuffer", unsafe {
            context.device.create_buffer(&info, None)
        })?;
        self.allocate_and_bind_buffer(context, id, handle)
    }

    fn allocate_and_bind_buffer(
        &mut self,
        context: &Context,
        id: ObjectId,
        handle: vk::Buffer,
    ) -> Result<(), Error> {
        let requirements = unsafe { context.device.get_buffer_memory_requirements(handle) };
        let memory_type = context
            .find_memory_type(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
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
            context.device.bind_buffer_memory(handle, memory, 0)
        })?;
        self.buffers.insert(id, handle);
        self.memory.insert(id, memory);
        Ok(())
    }

    fn create_buffer_view(
        &mut self,
        context: &Context,
        id: ObjectId,
        view: &lampas_model::vulkan::BufferView,
    ) -> Result<(), Error> {
        let buffer = *self
            .buffers
            .get(&view.buffer)
            .ok_or(Error::MissingObject(view.buffer.raw()))?;
        let info = vk::BufferViewCreateInfo::default()
            .buffer(buffer)
            .format(vk::Format::from_raw(view.format as i32))
            .offset(view.offset)
            .range(view.size);
        let handle = check("vkCreateBufferView", unsafe {
            context.device.create_buffer_view(&info, None)
        })?;
        self.texel_views.insert(id, handle);
        Ok(())
    }

    fn create_image(
        &mut self,
        context: &Context,
        id: ObjectId,
        image: &lampas_model::vulkan::Image,
    ) -> Result<(), Error> {
        let create = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::from_raw(image.image_type as i32))
            .format(vk::Format::from_raw(image.format as i32))
            .extent(vk::Extent3D {
                width: image.extent[0],
                height: image.extent[1],
                depth: image.extent[2],
            })
            .mip_levels(image.mip_levels)
            .array_layers(image.array_layers)
            .samples(vk::SampleCountFlags::from_raw(image.samples))
            .flags(vk::ImageCreateFlags::from_raw(image.flags))
            .tiling(vk::ImageTiling::from_raw(image.tiling as i32))
            .usage(
                vk::ImageUsageFlags::from_raw(image.usage)
                    | vk::ImageUsageFlags::TRANSFER_SRC
                    | vk::ImageUsageFlags::TRANSFER_DST,
            )
            .sharing_mode(
                if image.sharing_mode == vk::SharingMode::CONCURRENT.as_raw() as u32 {
                    vk::SharingMode::CONCURRENT
                } else {
                    vk::SharingMode::EXCLUSIVE
                },
            )
            .queue_family_indices(&image.queue_families)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let handle = check("vkCreateImage", unsafe {
            context.device.create_image(&create, None)
        })?;
        let requirements = unsafe { context.device.get_image_memory_requirements(handle) };
        let memory_type = context
            .find_memory_type(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .ok_or(Error::MemoryType)?;
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size.max(1))
            .memory_type_index(memory_type);
        let memory = check("vkAllocateMemory", unsafe {
            context.device.allocate_memory(&allocate, None)
        })?;
        check("vkBindImageMemory", unsafe {
            context.device.bind_image_memory(handle, memory, 0)
        })?;

        self.images.insert(id, handle);
        self.memory.insert(id, memory);
        self.image_formats
            .insert(id, vk::Format::from_raw(image.format as i32));
        self.layouts.insert(
            id,
            SubresourceLayouts::new(image.mip_levels, image.array_layers),
        );
        Ok(())
    }

    fn create_view(
        &mut self,
        context: &Context,
        id: ObjectId,
        view: &lampas_model::vulkan::ImageView,
    ) -> Result<(), Error> {
        let image = *self
            .images
            .get(&view.image)
            .ok_or(Error::MissingObject(view.image.raw()))?;
        let format = vk::Format::from_raw(view.format as i32);
        let aspects = vk::ImageAspectFlags::from_raw(if view.aspects == 0 {
            aspect_for_format(format).as_raw()
        } else {
            view.aspects
        });
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspects)
            .base_mip_level(view.base_mip_level)
            .level_count(view.level_count.max(1))
            .base_array_layer(view.base_array_layer)
            .layer_count(view.layer_count.max(1));
        let components = vk::ComponentMapping {
            r: vk::ComponentSwizzle::from_raw(view.components[0] as i32),
            g: vk::ComponentSwizzle::from_raw(view.components[1] as i32),
            b: vk::ComponentSwizzle::from_raw(view.components[2] as i32),
            a: vk::ComponentSwizzle::from_raw(view.components[3] as i32),
        };
        let info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::from_raw(view.view_type as i32))
            .format(format)
            .components(components)
            .subresource_range(range);
        let handle = check("vkCreateImageView", unsafe {
            context.device.create_image_view(&info, None)
        })?;
        self.views.insert(id, handle);
        self.view_images.insert(id, view.image);
        self.view_ranges.insert(
            id,
            SubresourceRange {
                aspect: aspects.as_raw(),
                base_mip_level: view.base_mip_level,
                level_count: view.level_count.max(1),
                base_array_layer: view.base_array_layer,
                layer_count: view.layer_count.max(1),
            },
        );
        Ok(())
    }

    fn create_sampler(
        &mut self,
        context: &Context,
        id: ObjectId,
        sampler: &lampas_model::vulkan::Sampler,
    ) -> Result<(), Error> {
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::from_raw(sampler.mag_filter as i32))
            .min_filter(vk::Filter::from_raw(sampler.min_filter as i32))
            .mipmap_mode(vk::SamplerMipmapMode::from_raw(sampler.mipmap_mode as i32))
            .address_mode_u(vk::SamplerAddressMode::from_raw(sampler.address_u as i32))
            .address_mode_v(vk::SamplerAddressMode::from_raw(sampler.address_v as i32))
            .address_mode_w(vk::SamplerAddressMode::from_raw(sampler.address_w as i32))
            .anisotropy_enable(sampler.anisotropy_enable)
            .max_anisotropy(sampler.anisotropy.max(1.0))
            .compare_enable(sampler.compare_enable)
            .compare_op(vk::CompareOp::from_raw(sampler.compare as i32))
            .mip_lod_bias(sampler.mip_lod_bias)
            .min_lod(sampler.min_lod)
            .max_lod(sampler.max_lod)
            .border_color(vk::BorderColor::from_raw(sampler.border_color as i32))
            .unnormalized_coordinates(sampler.unnormalized);
        let handle = check("vkCreateSampler", unsafe {
            context.device.create_sampler(&info, None)
        })?;
        self.samplers.insert(id, handle);
        Ok(())
    }

    fn create_shader(
        &mut self,
        context: &Context,
        id: ObjectId,
        shader: &lampas_model::vulkan::Shader,
    ) -> Result<(), Error> {
        if shader.code.is_empty() {
            return Err(Error::MissingShaderCode(id));
        }
        let info = vk::ShaderModuleCreateInfo::default().code(&shader.code);
        let handle = check("vkCreateShaderModule", unsafe {
            context.device.create_shader_module(&info, None)
        })?;
        self.shaders.insert(id, handle);
        Ok(())
    }

    fn create_semaphore(
        &mut self,
        context: &Context,
        id: ObjectId,
        semaphore: &lampas_model::vulkan::Semaphore,
    ) -> Result<(), Error> {
        let info = vk::SemaphoreCreateInfo::default();
        let handle = if semaphore.timeline {
            let mut timeline = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(semaphore.initial_value);
            let info = info.push_next(&mut timeline);
            check("vkCreateSemaphore", unsafe {
                context.device.create_semaphore(&info, None)
            })?
        } else {
            check("vkCreateSemaphore", unsafe {
                context.device.create_semaphore(&info, None)
            })?
        };
        self.semaphores.insert(id, handle);
        Ok(())
    }

    fn create_render_pass(
        &mut self,
        context: &Context,
        id: ObjectId,
        render_pass: &lampas_model::vulkan::RenderPass,
    ) -> Result<(), Error> {
        let attachments: Vec<vk::AttachmentDescription> = render_pass
            .attachments
            .iter()
            .map(|attachment| {
                vk::AttachmentDescription::default()
                    .format(vk::Format::from_raw(attachment.format as i32))
                    .samples(vk::SampleCountFlags::from_raw(attachment.samples))
                    .load_op(vk::AttachmentLoadOp::from_raw(attachment.load_op as i32))
                    .store_op(vk::AttachmentStoreOp::STORE)
                    .stencil_load_op(vk::AttachmentLoadOp::from_raw(attachment.load_op as i32))
                    .stencil_store_op(vk::AttachmentStoreOp::STORE)
                    .initial_layout(image_layout(attachment.initial_layout))
                    .final_layout(image_layout(attachment.final_layout))
            })
            .collect();
        struct Build {
            input: Vec<vk::AttachmentReference>,
            colors: Vec<vk::AttachmentReference>,
            depth: Option<vk::AttachmentReference>,
            resolves: Vec<vk::AttachmentReference>,
            preserve: Vec<u32>,
        }
        let builds: Vec<Build> = render_pass
            .subpasses
            .iter()
            .map(|subpass| Build {
                input: subpass
                    .input
                    .iter()
                    .map(|reference| {
                        vk::AttachmentReference::default()
                            .attachment(reference.attachment)
                            .layout(image_layout(reference.layout))
                    })
                    .collect(),
                colors: subpass
                    .colors
                    .iter()
                    .map(|reference| {
                        vk::AttachmentReference::default()
                            .attachment(reference.attachment)
                            .layout(image_layout(reference.layout))
                    })
                    .collect(),
                depth: subpass.depth_stencil.map(|reference| {
                    vk::AttachmentReference::default()
                        .attachment(reference.attachment)
                        .layout(image_layout(reference.layout))
                }),
                resolves: subpass
                    .resolves
                    .iter()
                    .map(|reference| {
                        vk::AttachmentReference::default()
                            .attachment(reference.attachment)
                            .layout(image_layout(reference.layout))
                    })
                    .collect(),
                preserve: subpass.preserve.clone(),
            })
            .collect();
        let descriptions: Vec<vk::SubpassDescription> = builds
            .iter()
            .map(|build| vk::SubpassDescription {
                pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
                input_attachment_count: build.input.len() as u32,
                p_input_attachments: build.input.as_ptr(),
                color_attachment_count: build.colors.len() as u32,
                p_color_attachments: build.colors.as_ptr(),
                p_resolve_attachments: if build.resolves.is_empty() {
                    std::ptr::null()
                } else {
                    build.resolves.as_ptr()
                },
                p_depth_stencil_attachment: build
                    .depth
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                preserve_attachment_count: build.preserve.len() as u32,
                p_preserve_attachments: build.preserve.as_ptr(),
                ..Default::default()
            })
            .collect();
        let dependencies: Vec<vk::SubpassDependency> = render_pass
            .dependencies
            .iter()
            .map(|dependency| {
                vk::SubpassDependency::default()
                    .src_subpass(dependency.source_subpass)
                    .dst_subpass(dependency.destination_subpass)
                    .src_stage_mask(vk::PipelineStageFlags::from_raw(
                        dependency.source_stage as u32,
                    ))
                    .dst_stage_mask(vk::PipelineStageFlags::from_raw(
                        dependency.destination_stage as u32,
                    ))
                    .src_access_mask(vk::AccessFlags::from_raw(dependency.source_access as u32))
                    .dst_access_mask(vk::AccessFlags::from_raw(
                        dependency.destination_access as u32,
                    ))
                    .dependency_flags(vk::DependencyFlags::from_raw(dependency.dependency_flags))
            })
            .collect();
        let info = vk::RenderPassCreateInfo::default()
            .attachments(&attachments)
            .subpasses(&descriptions)
            .dependencies(&dependencies);
        let handle = check("vkCreateRenderPass", unsafe {
            context.device.create_render_pass(&info, None)
        })?;
        self.render_passes.insert(id, handle);
        Ok(())
    }

    fn create_framebuffer(
        &mut self,
        context: &Context,
        id: ObjectId,
        framebuffer: &lampas_model::vulkan::Framebuffer,
    ) -> Result<(), Error> {
        let render_pass = *self
            .render_passes
            .get(&framebuffer.render_pass)
            .ok_or(Error::MissingObject(framebuffer.render_pass.raw()))?;
        let attachments: Vec<vk::ImageView> = framebuffer
            .attachments
            .iter()
            .map(|view| {
                self.views
                    .get(view)
                    .copied()
                    .ok_or(Error::MissingObject(view.raw()))
            })
            .collect::<Result<_, _>>()?;
        let info = vk::FramebufferCreateInfo::default()
            .render_pass(render_pass)
            .attachments(&attachments)
            .width(framebuffer.extent[0])
            .height(framebuffer.extent[1])
            .layers(framebuffer.layers.max(1));
        let handle = check("vkCreateFramebuffer", unsafe {
            context.device.create_framebuffer(&info, None)
        })?;
        self.framebuffers.insert(id, handle);
        Ok(())
    }

    pub fn image(&self, id: ObjectId) -> Result<vk::Image, Error> {
        self.images
            .get(&id)
            .copied()
            .ok_or(Error::MissingObject(id.raw()))
    }

    pub fn ensure_layout(
        &mut self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        image: ObjectId,
        range: &SubresourceRange,
        layout: vk::ImageLayout,
    ) -> Result<(), Error> {
        if layout == vk::ImageLayout::UNDEFINED || layout == vk::ImageLayout::PREINITIALIZED {
            return Ok(());
        }
        let handle = self.image(image)?;
        let Some(layouts) = self.layouts.get(&image) else {
            return Err(Error::MissingObject(image.raw()));
        };
        let runs = layouts.runs(
            range.aspect,
            range.base_mip_level,
            range.level_count,
            range.base_array_layer,
            range.layer_count,
        );
        let mut barriers = Vec::new();
        for run in &runs {
            let current = image_layout(run.layout);
            if current != layout {
                barriers.push((run.range, current));
            }
        }
        for (barrier_range, current) in barriers {
            barrier(
                device,
                command_buffer,
                handle,
                current,
                layout,
                &barrier_range,
            );
        }
        if let Some(layouts) = self.layouts.get_mut(&image) {
            layouts.set(range, layout.as_raw() as u32);
        }
        Ok(())
    }

    pub fn set_layout(&mut self, image: ObjectId, range: &SubresourceRange, layout: u32) {
        if let Some(layouts) = self.layouts.get_mut(&image) {
            layouts.set(range, image_layout(layout).as_raw() as u32);
        }
    }

    pub fn view_range(&self, view: ObjectId) -> Option<(ObjectId, SubresourceRange)> {
        let image = self.view_images.get(&view).copied()?;
        let range = self.view_ranges.get(&view).copied()?;
        Some((image, range))
    }

    pub fn buffer(&self, id: ObjectId) -> Result<vk::Buffer, Error> {
        self.buffers
            .get(&id)
            .copied()
            .ok_or(Error::MissingObject(id.raw()))
    }

    pub fn image_of_view(&self, view: ObjectId) -> Option<ObjectId> {
        self.view_images.get(&view).copied()
    }

    pub fn image_content(&self, id: ObjectId) -> Option<&ContentSnapshot> {
        self.start_contents
            .get(&id)
            .filter(|snapshot| matches!(snapshot.content, Content::Image { .. }))
    }

    pub fn descriptor_set(&self, set: ObjectId, sequence: u64) -> Result<vk::DescriptorSet, Error> {
        let sequences = self
            .descriptor_sequences
            .get(&set)
            .ok_or(Error::MissingDescriptorSnapshot(set))?;
        let index = sequences.partition_point(|candidate| *candidate <= sequence);
        if index == 0 {
            return Err(Error::MissingDescriptorSnapshot(set));
        }
        self.descriptor_sets
            .get(&(set, sequences[index - 1]))
            .copied()
            .ok_or(Error::MissingDescriptorSnapshot(set))
    }

    pub fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            if let Some(pool) = self.descriptor_pool.take() {
                device.destroy_descriptor_pool(pool, None);
            }
            for semaphore in std::mem::take(&mut self.semaphores).into_values() {
                device.destroy_semaphore(semaphore, None);
            }
            for pipeline in std::mem::take(&mut self.graphics_pipelines).into_values() {
                device.destroy_pipeline(pipeline, None);
            }
            for pipeline in std::mem::take(&mut self.compute_pipelines).into_values() {
                device.destroy_pipeline(pipeline, None);
            }
            for layout in std::mem::take(&mut self.pipeline_layouts).into_values() {
                device.destroy_pipeline_layout(layout, None);
            }
            for framebuffer in std::mem::take(&mut self.framebuffers).into_values() {
                device.destroy_framebuffer(framebuffer, None);
            }
            for render_pass in std::mem::take(&mut self.render_passes).into_values() {
                device.destroy_render_pass(render_pass, None);
            }
            for layout in std::mem::take(&mut self.set_layouts).into_values() {
                device.destroy_descriptor_set_layout(layout, None);
            }
            for view in std::mem::take(&mut self.texel_views).into_values() {
                device.destroy_buffer_view(view, None);
            }
            for view in std::mem::take(&mut self.views).into_values() {
                device.destroy_image_view(view, None);
            }
            for sampler in std::mem::take(&mut self.samplers).into_values() {
                device.destroy_sampler(sampler, None);
            }
            for shader in std::mem::take(&mut self.shaders).into_values() {
                device.destroy_shader_module(shader, None);
            }
            for image in std::mem::take(&mut self.images).into_values() {
                device.destroy_image(image, None);
            }
            for buffer in std::mem::take(&mut self.buffers).into_values() {
                device.destroy_buffer(buffer, None);
            }
            for memory in std::mem::take(&mut self.memory).into_values() {
                device.free_memory(memory, None);
            }
        }
        self.descriptor_sets.clear();
        self.descriptor_sequences.clear();
        self.push_sets.clear();
        self.push_layouts.clear();
    }
}

pub fn aspect_for_format(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D16_UNORM | vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
        vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        _ => vk::ImageAspectFlags::COLOR,
    }
}

fn barrier(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    range: &SubresourceRange,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::from_raw(range.aspect))
                .base_mip_level(range.base_mip_level)
                .level_count(range.level_count)
                .base_array_layer(range.base_array_layer)
                .layer_count(range.layer_count),
        )
        .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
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
