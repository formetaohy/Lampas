use ash::vk::{self, Handle};
use lampas_core::ObjectKind;
use lampas_model::Record;
use lampas_model::vulkan::{DescriptorBindingContent, DescriptorContent, DescriptorSet, Object};

use crate::state;
use crate::translate;

fn handle_of<H: Handle>(handle: H) -> usize {
    handle.as_raw() as usize
}

pub unsafe extern "system" fn create_buffer(
    device: vk::Device,
    create_info: *const vk::BufferCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    buffer: *mut vk::Buffer,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_buffer)(device, create_info, allocator, buffer) };
    if result != vk::Result::SUCCESS || buffer.is_null() || create_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let object = Object::Buffer(translate::buffer(unsafe { &*create_info }));
    layer.register_object(
        ObjectKind::Buffer,
        handle_of(unsafe { *buffer }),
        String::new(),
        object,
    );
    result
}

pub unsafe extern "system" fn destroy_buffer(
    device: vk::Device,
    buffer: vk::Buffer,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_buffer)(device, buffer, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::Buffer, handle_of(buffer));
}

pub unsafe extern "system" fn create_image(
    device: vk::Device,
    create_info: *const vk::ImageCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    image: *mut vk::Image,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_image)(device, create_info, allocator, image) };
    if result != vk::Result::SUCCESS || image.is_null() || create_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let object = Object::Image(translate::image(unsafe { &*create_info }));
    layer.register_object(
        ObjectKind::Image,
        handle_of(unsafe { *image }),
        String::new(),
        object,
    );
    result
}

pub unsafe extern "system" fn destroy_image(
    device: vk::Device,
    image: vk::Image,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_image)(device, image, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::Image, handle_of(image));
}

pub unsafe extern "system" fn create_image_view(
    device: vk::Device,
    create_info: *const vk::ImageViewCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    image_view: *mut vk::ImageView,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_image_view)(device, create_info, allocator, image_view) };
    if result != vk::Result::SUCCESS || image_view.is_null() || create_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let info = unsafe { &*create_info };
    let image = layer.object_id(ObjectKind::Image, handle_of(info.image));
    let object = Object::ImageView(translate::image_view(info, image));
    layer.register_object(
        ObjectKind::ImageView,
        handle_of(unsafe { *image_view }),
        String::new(),
        object,
    );
    result
}

pub unsafe extern "system" fn destroy_image_view(
    device: vk::Device,
    image_view: vk::ImageView,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_image_view)(device, image_view, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::ImageView, handle_of(image_view));
}

pub unsafe extern "system" fn create_sampler(
    device: vk::Device,
    create_info: *const vk::SamplerCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    sampler: *mut vk::Sampler,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_sampler)(device, create_info, allocator, sampler) };
    if result != vk::Result::SUCCESS || sampler.is_null() || create_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let object = Object::Sampler(translate::sampler(unsafe { &*create_info }));
    layer.register_object(
        ObjectKind::Sampler,
        handle_of(unsafe { *sampler }),
        String::new(),
        object,
    );
    result
}

pub unsafe extern "system" fn destroy_sampler(
    device: vk::Device,
    sampler: vk::Sampler,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_sampler)(device, sampler, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::Sampler, handle_of(sampler));
}

pub unsafe extern "system" fn create_shader_module(
    device: vk::Device,
    create_info: *const vk::ShaderModuleCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    shader_module: *mut vk::ShaderModule,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result =
        unsafe { (next.create_shader_module)(device, create_info, allocator, shader_module) };
    if result != vk::Result::SUCCESS || shader_module.is_null() || create_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let object = Object::Shader(translate::shader(unsafe { &*create_info }));
    layer.register_object(
        ObjectKind::Shader,
        handle_of(unsafe { *shader_module }),
        String::new(),
        object,
    );
    result
}

pub unsafe extern "system" fn destroy_shader_module(
    device: vk::Device,
    shader_module: vk::ShaderModule,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_shader_module)(device, shader_module, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::Shader, handle_of(shader_module));
}

pub unsafe extern "system" fn create_render_pass(
    device: vk::Device,
    create_info: *const vk::RenderPassCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    render_pass: *mut vk::RenderPass,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_render_pass)(device, create_info, allocator, render_pass) };
    if result != vk::Result::SUCCESS || render_pass.is_null() || create_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let object = Object::RenderPass(translate::render_pass(unsafe { &*create_info }));
    layer.register_object(
        ObjectKind::RenderPass,
        handle_of(unsafe { *render_pass }),
        String::new(),
        object,
    );
    result
}

pub unsafe extern "system" fn destroy_render_pass(
    device: vk::Device,
    render_pass: vk::RenderPass,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_render_pass)(device, render_pass, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::RenderPass, handle_of(render_pass));
}

pub unsafe extern "system" fn create_framebuffer(
    device: vk::Device,
    create_info: *const vk::FramebufferCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    framebuffer: *mut vk::Framebuffer,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_framebuffer)(device, create_info, allocator, framebuffer) };
    if result != vk::Result::SUCCESS || framebuffer.is_null() || create_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let object = Object::Framebuffer(translate::framebuffer(&mut layer, unsafe { &*create_info }));
    layer.register_object(
        ObjectKind::Framebuffer,
        handle_of(unsafe { *framebuffer }),
        String::new(),
        object,
    );
    result
}

pub unsafe extern "system" fn destroy_framebuffer(
    device: vk::Device,
    framebuffer: vk::Framebuffer,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_framebuffer)(device, framebuffer, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::Framebuffer, handle_of(framebuffer));
}

pub unsafe extern "system" fn create_descriptor_set_layout(
    device: vk::Device,
    create_info: *const vk::DescriptorSetLayoutCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    layout: *mut vk::DescriptorSetLayout,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result =
        unsafe { (next.create_descriptor_set_layout)(device, create_info, allocator, layout) };
    if result != vk::Result::SUCCESS || layout.is_null() || create_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let object =
        Object::DescriptorSetLayout(translate::descriptor_set_layout(unsafe { &*create_info }));
    layer.register_object(
        ObjectKind::DescriptorSetLayout,
        handle_of(unsafe { *layout }),
        String::new(),
        object,
    );
    result
}

pub unsafe extern "system" fn destroy_descriptor_set_layout(
    device: vk::Device,
    layout: vk::DescriptorSetLayout,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_descriptor_set_layout)(device, layout, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::DescriptorSetLayout, handle_of(layout));
}

pub unsafe extern "system" fn create_pipeline_layout(
    device: vk::Device,
    create_info: *const vk::PipelineLayoutCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    layout: *mut vk::PipelineLayout,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_pipeline_layout)(device, create_info, allocator, layout) };
    if result != vk::Result::SUCCESS || layout.is_null() || create_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let object = Object::PipelineLayout(translate::pipeline_layout(&mut layer, unsafe {
        &*create_info
    }));
    layer.register_object(
        ObjectKind::PipelineLayout,
        handle_of(unsafe { *layout }),
        String::new(),
        object,
    );
    result
}

pub unsafe extern "system" fn destroy_pipeline_layout(
    device: vk::Device,
    layout: vk::PipelineLayout,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_pipeline_layout)(device, layout, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::PipelineLayout, handle_of(layout));
}

pub unsafe extern "system" fn create_graphics_pipelines(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    count: u32,
    create_infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    pipelines: *mut vk::Pipeline,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe {
        (next.create_graphics_pipelines)(
            device,
            pipeline_cache,
            count,
            create_infos,
            allocator,
            pipelines,
        )
    };
    if result != vk::Result::SUCCESS || pipelines.is_null() || create_infos.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let infos = unsafe { std::slice::from_raw_parts(create_infos, count as usize) };
    let created = unsafe { std::slice::from_raw_parts(pipelines, count as usize) };
    for (info, pipeline) in infos.iter().zip(created.iter()) {
        let object = Object::GraphicsPipeline(translate::graphics_pipeline(&mut layer, info));
        layer.register_object(
            ObjectKind::GraphicsPipeline,
            handle_of(*pipeline),
            String::new(),
            object,
        );
    }
    result
}

pub unsafe extern "system" fn create_compute_pipelines(
    device: vk::Device,
    pipeline_cache: vk::PipelineCache,
    count: u32,
    create_infos: *const vk::ComputePipelineCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    pipelines: *mut vk::Pipeline,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe {
        (next.create_compute_pipelines)(
            device,
            pipeline_cache,
            count,
            create_infos,
            allocator,
            pipelines,
        )
    };
    if result != vk::Result::SUCCESS || pipelines.is_null() || create_infos.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let infos = unsafe { std::slice::from_raw_parts(create_infos, count as usize) };
    let created = unsafe { std::slice::from_raw_parts(pipelines, count as usize) };
    for (info, pipeline) in infos.iter().zip(created.iter()) {
        let object = Object::ComputePipeline(translate::compute_pipeline(&mut layer, info));
        layer.register_object(
            ObjectKind::ComputePipeline,
            handle_of(*pipeline),
            String::new(),
            object,
        );
    }
    result
}

pub unsafe extern "system" fn destroy_pipeline(
    device: vk::Device,
    pipeline: vk::Pipeline,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_pipeline)(device, pipeline, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::GraphicsPipeline, handle_of(pipeline));
    layer.destroy_object(ObjectKind::ComputePipeline, handle_of(pipeline));
}

pub unsafe extern "system" fn allocate_descriptor_sets(
    device: vk::Device,
    allocate_info: *const vk::DescriptorSetAllocateInfo<'_>,
    descriptor_sets: *mut vk::DescriptorSet,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.allocate_descriptor_sets)(device, allocate_info, descriptor_sets) };
    if result != vk::Result::SUCCESS || descriptor_sets.is_null() || allocate_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let info = unsafe { &*allocate_info };
    if info.p_set_layouts.is_null() {
        return result;
    }
    let layouts = unsafe {
        std::slice::from_raw_parts(info.p_set_layouts, info.descriptor_set_count as usize)
    };
    let created =
        unsafe { std::slice::from_raw_parts(descriptor_sets, info.descriptor_set_count as usize) };
    for (layout, set) in layouts.iter().zip(created.iter()) {
        let layout = layer.object_id(ObjectKind::DescriptorSetLayout, handle_of(*layout));
        layer.register_object(
            ObjectKind::DescriptorSet,
            handle_of(*set),
            String::new(),
            Object::DescriptorSet(DescriptorSet { layout }),
        );
    }
    result
}

pub unsafe extern "system" fn update_descriptor_sets(
    device: vk::Device,
    write_count: u32,
    writes: *const vk::WriteDescriptorSet<'_>,
    copy_count: u32,
    copies: *const vk::CopyDescriptorSet<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.update_descriptor_sets)(device, write_count, writes, copy_count, copies) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    if copy_count > 0 {
        layer.warning("descriptor set copies are not captured".to_owned());
    }
    if writes.is_null() {
        return;
    }
    let writes = unsafe { std::slice::from_raw_parts(writes, write_count as usize) };
    for write in writes {
        if write.dst_set.is_null() {
            continue;
        }
        let set = layer.object_id(ObjectKind::DescriptorSet, handle_of(write.dst_set));
        let bindings = descriptor_writes(&mut layer, write);
        if bindings.is_empty() {
            continue;
        }
        layer.record(Record::DescriptorSetUpdated { set, bindings });
    }
}

fn descriptor_writes(
    layer: &mut state::Layer,
    write: &vk::WriteDescriptorSet<'_>,
) -> Vec<DescriptorBindingContent> {
    let descriptor_type = write.descriptor_type.as_raw() as u32;
    let mut bindings = Vec::new();
    match write.descriptor_type {
        vk::DescriptorType::SAMPLER
        | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
        | vk::DescriptorType::SAMPLED_IMAGE
        | vk::DescriptorType::STORAGE_IMAGE
        | vk::DescriptorType::INPUT_ATTACHMENT => {
            if write.p_image_info.is_null() {
                return bindings;
            }
            let images = unsafe {
                std::slice::from_raw_parts(write.p_image_info, write.descriptor_count as usize)
            };
            for (index, image) in images.iter().enumerate() {
                let view = layer.object_id(ObjectKind::ImageView, handle_of(image.image_view));
                let sampler = if image.sampler.is_null() {
                    None
                } else {
                    Some(layer.object_id(ObjectKind::Sampler, handle_of(image.sampler)))
                };
                bindings.push(DescriptorBindingContent {
                    binding: write.dst_binding,
                    array_index: write.dst_array_element + index as u32,
                    content: DescriptorContent::Image {
                        view,
                        sampler,
                        layout: image.image_layout.as_raw() as u32,
                    },
                });
            }
        }
        vk::DescriptorType::UNIFORM_BUFFER
        | vk::DescriptorType::STORAGE_BUFFER
        | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
        | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => {
            if write.p_buffer_info.is_null() {
                return bindings;
            }
            let buffers = unsafe {
                std::slice::from_raw_parts(write.p_buffer_info, write.descriptor_count as usize)
            };
            for (index, buffer) in buffers.iter().enumerate() {
                let buffer_id = layer.object_id(ObjectKind::Buffer, handle_of(buffer.buffer));
                bindings.push(DescriptorBindingContent {
                    binding: write.dst_binding,
                    array_index: write.dst_array_element + index as u32,
                    content: DescriptorContent::Buffer {
                        buffer: buffer_id,
                        offset: buffer.offset,
                        size: buffer.range,
                    },
                });
            }
        }
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
            if write.p_texel_buffer_view.is_null() {
                return bindings;
            }
            let views = unsafe {
                std::slice::from_raw_parts(
                    write.p_texel_buffer_view,
                    write.descriptor_count as usize,
                )
            };
            for (index, view) in views.iter().enumerate() {
                bindings.push(DescriptorBindingContent {
                    binding: write.dst_binding,
                    array_index: write.dst_array_element + index as u32,
                    content: DescriptorContent::TexelBuffer {
                        view: layer.object_id(ObjectKind::ImageView, handle_of(*view)),
                    },
                });
            }
        }
        _ => {
            layer.warning(format!("descriptor type {descriptor_type} is not captured"));
        }
    }
    bindings
}

pub unsafe extern "system" fn create_swapchain(
    device: vk::Device,
    create_info: *const vk::SwapchainCreateInfoKHR<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    swapchain: *mut vk::SwapchainKHR,
) -> vk::Result {
    let layer = state::layer();
    let Some(next) = layer.device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_create) = next.create_swapchain else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    drop(layer);
    let result = unsafe { next_create(device, create_info, allocator, swapchain) };
    if result != vk::Result::SUCCESS || swapchain.is_null() || create_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let info = unsafe { &*create_info };
    layer.register_swapchain_template(
        unsafe { *swapchain },
        crate::state::SwapchainTemplate {
            format: info.image_format.as_raw() as u32,
            extent: [info.image_extent.width, info.image_extent.height],
        },
    );
    let object = Object::Swapchain(translate::swapchain(info));
    layer.register_object(
        ObjectKind::Swapchain,
        handle_of(unsafe { *swapchain }),
        String::new(),
        object,
    );
    result
}

pub unsafe extern "system" fn destroy_swapchain(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let layer = state::layer();
    let Some(next) = layer.device_next(device) else {
        return;
    };
    let Some(next_destroy) = next.destroy_swapchain else {
        return;
    };
    drop(layer);
    unsafe { next_destroy(device, swapchain, allocator) };
    let mut layer = state::layer();
    layer.destroy_object(ObjectKind::Swapchain, handle_of(swapchain));
}

pub unsafe extern "system" fn get_device_queue(
    device: vk::Device,
    queue_family_index: u32,
    queue_index: u32,
    queue: *mut vk::Queue,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.get_device_queue)(device, queue_family_index, queue_index, queue) };
    if queue.is_null() {
        return;
    }
    let handle = unsafe { *queue };
    let mut layer = state::layer();
    layer.register_queue(handle, next);
}

pub unsafe extern "system" fn get_device_queue2(
    device: vk::Device,
    info: *const vk::DeviceQueueInfo2,
    queue: *mut vk::Queue,
) {
    let layer = state::layer();
    let Some(next) = layer.device_next(device) else {
        return;
    };
    let Some(next_get) = next.get_device_queue2 else {
        return;
    };
    drop(layer);
    unsafe { next_get(device, info, queue) };
    if queue.is_null() {
        return;
    }
    let handle = unsafe { *queue };
    let mut layer = state::layer();
    layer.register_queue(handle, next);
}

fn kind_for_object_type(object_type: vk::ObjectType) -> Option<ObjectKind> {
    Some(match object_type {
        vk::ObjectType::BUFFER => ObjectKind::Buffer,
        vk::ObjectType::IMAGE => ObjectKind::Image,
        vk::ObjectType::IMAGE_VIEW => ObjectKind::ImageView,
        vk::ObjectType::SAMPLER => ObjectKind::Sampler,
        vk::ObjectType::SHADER_EXT => ObjectKind::Shader,
        vk::ObjectType::RENDER_PASS => ObjectKind::RenderPass,
        vk::ObjectType::FRAMEBUFFER => ObjectKind::Framebuffer,
        vk::ObjectType::DESCRIPTOR_SET_LAYOUT => ObjectKind::DescriptorSetLayout,
        vk::ObjectType::PIPELINE_LAYOUT => ObjectKind::PipelineLayout,
        vk::ObjectType::DESCRIPTOR_SET => ObjectKind::DescriptorSet,
        vk::ObjectType::SWAPCHAIN_KHR => ObjectKind::Swapchain,
        vk::ObjectType::COMMAND_BUFFER => ObjectKind::CommandBuffer,
        _ => return None,
    })
}

fn name_object(layer: &mut state::Layer, object_type: vk::ObjectType, handle: u64, name: String) {
    if object_type == vk::ObjectType::PIPELINE {
        let handle = handle as usize;
        layer.name_object(ObjectKind::GraphicsPipeline, handle, name.clone());
        layer.name_object(ObjectKind::ComputePipeline, handle, name);
        return;
    }
    if let Some(kind) = kind_for_object_type(object_type) {
        layer.name_object(kind, handle as usize, name);
    }
}

pub unsafe extern "system" fn set_debug_utils_object_name(
    device: vk::Device,
    name_info: *const vk::DebugUtilsObjectNameInfoEXT<'_>,
) -> vk::Result {
    let layer = state::layer();
    let Some(next) = layer.device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_set) = next.set_debug_utils_object_name else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    drop(layer);
    let result = unsafe { next_set(device, name_info) };
    if result != vk::Result::SUCCESS || name_info.is_null() {
        return result;
    }
    let info = unsafe { &*name_info };
    if info.p_object_name.is_null() {
        return result;
    }
    let name = translate::c_string(info.p_object_name);
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    name_object(&mut layer, info.object_type, info.object_handle, name);
    result
}

pub unsafe extern "system" fn debug_marker_set_object_name(
    device: vk::Device,
    name_info: *const vk::DebugMarkerObjectNameInfoEXT<'_>,
) -> vk::Result {
    let layer = state::layer();
    let Some(next) = layer.device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_set) = next.debug_marker_set_object_name else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    drop(layer);
    let result = unsafe { next_set(device, name_info) };
    if result != vk::Result::SUCCESS || name_info.is_null() {
        return result;
    }
    let info = unsafe { &*name_info };
    if info.p_object_name.is_null() {
        return result;
    }
    let object_type = match info.object_type {
        vk::DebugReportObjectTypeEXT::BUFFER => vk::ObjectType::BUFFER,
        vk::DebugReportObjectTypeEXT::IMAGE => vk::ObjectType::IMAGE,
        vk::DebugReportObjectTypeEXT::IMAGE_VIEW => vk::ObjectType::IMAGE_VIEW,
        vk::DebugReportObjectTypeEXT::SAMPLER => vk::ObjectType::SAMPLER,
        vk::DebugReportObjectTypeEXT::SHADER_MODULE => vk::ObjectType::SHADER_EXT,
        vk::DebugReportObjectTypeEXT::RENDER_PASS => vk::ObjectType::RENDER_PASS,
        vk::DebugReportObjectTypeEXT::FRAMEBUFFER => vk::ObjectType::FRAMEBUFFER,
        vk::DebugReportObjectTypeEXT::DESCRIPTOR_SET_LAYOUT => {
            vk::ObjectType::DESCRIPTOR_SET_LAYOUT
        }
        vk::DebugReportObjectTypeEXT::PIPELINE_LAYOUT => vk::ObjectType::PIPELINE_LAYOUT,
        vk::DebugReportObjectTypeEXT::PIPELINE => vk::ObjectType::PIPELINE,
        vk::DebugReportObjectTypeEXT::DESCRIPTOR_SET => vk::ObjectType::DESCRIPTOR_SET,
        vk::DebugReportObjectTypeEXT::COMMAND_BUFFER => vk::ObjectType::COMMAND_BUFFER,
        vk::DebugReportObjectTypeEXT::SWAPCHAIN_KHR => vk::ObjectType::SWAPCHAIN_KHR,
        _ => return result,
    };
    let name = translate::c_string(info.p_object_name);
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    name_object(&mut layer, object_type, info.object, name);
    result
}

pub unsafe extern "system" fn get_swapchain_images(
    device: vk::Device,
    swapchain: vk::SwapchainKHR,
    count: *mut u32,
    images: *mut vk::Image,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_get) = next.get_swapchain_images else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { next_get(device, swapchain, count, images) };
    if result != vk::Result::SUCCESS || images.is_null() || count.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let Some(template) = layer.swapchain_template(swapchain) else {
        layer.warning("swapchain images queried for an unknown swapchain".to_owned());
        return result;
    };
    let created = unsafe { std::slice::from_raw_parts(images, *count as usize) };
    for image in created {
        let handle = handle_of(*image);
        if layer.object_known(ObjectKind::Image, handle) {
            continue;
        }
        let object = Object::Image(lampas_model::vulkan::Image {
            extent: [template.extent[0], template.extent[1], 1],
            format: template.format,
            mip_levels: 1,
            array_layers: 1,
            samples: 1,
            usage: vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw(),
            tiling: vk::ImageTiling::OPTIMAL.as_raw() as u32,
            image_type: vk::ImageType::TYPE_2D.as_raw() as u32,
        });
        layer.register_object(ObjectKind::Image, handle, String::new(), object);
    }
    result
}
