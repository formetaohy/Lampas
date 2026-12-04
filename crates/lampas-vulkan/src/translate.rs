use std::ffi::CStr;

use ash::vk::{self, Handle};
use lampas_core::ObjectKind;
use lampas_image::PixelFormat;
use lampas_model::vulkan::{
    Buffer, ComputePipeline, DescriptorBinding, DescriptorSetLayout, Framebuffer, GraphicsPipeline,
    Image, ImageView, MemoryHeap, MemoryType, PipelineLayout, PipelineStage, QueueFamilyInfo,
    RenderPass, RenderPassAttachment, Sampler, Shader, Swapchain, VertexAttribute, VertexBinding,
};

use crate::state::Layer;

pub fn c_string(pointer: *const std::ffi::c_char) -> String {
    if pointer.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(pointer) }
        .to_string_lossy()
        .into_owned()
}

fn c_string_list(count: usize, pointers: *const *const std::ffi::c_char) -> Vec<String> {
    if pointers.is_null() {
        return Vec::new();
    }
    let slice = unsafe { std::slice::from_raw_parts(pointers, count) };
    slice.iter().map(|pointer| c_string(*pointer)).collect()
}

pub fn instance_layers(info: &vk::InstanceCreateInfo<'_>) -> Vec<String> {
    c_string_list(
        info.enabled_layer_count as usize,
        info.pp_enabled_layer_names,
    )
}

pub fn instance_extensions(info: &vk::InstanceCreateInfo<'_>) -> Vec<String> {
    c_string_list(
        info.enabled_extension_count as usize,
        info.pp_enabled_extension_names,
    )
}

pub fn device_extensions(info: &vk::DeviceCreateInfo<'_>) -> Vec<String> {
    c_string_list(
        info.enabled_extension_count as usize,
        info.pp_enabled_extension_names,
    )
}

pub fn pixel_format(format: vk::Format) -> Option<PixelFormat> {
    Some(match format {
        vk::Format::R8_UNORM => PixelFormat::R8Unorm,
        vk::Format::R8_SNORM => PixelFormat::R8Snorm,
        vk::Format::R8_UINT => PixelFormat::R8Uint,
        vk::Format::R8_SINT => PixelFormat::R8Sint,
        vk::Format::R8G8_UNORM => PixelFormat::Rg8Unorm,
        vk::Format::R8G8_SNORM => PixelFormat::Rg8Snorm,
        vk::Format::R8G8_UINT => PixelFormat::Rg8Uint,
        vk::Format::R8G8_SINT => PixelFormat::Rg8Sint,
        vk::Format::R8G8B8A8_UNORM => PixelFormat::Rgba8Unorm,
        vk::Format::R8G8B8A8_SNORM => PixelFormat::Rgba8Snorm,
        vk::Format::R8G8B8A8_UINT => PixelFormat::Rgba8Uint,
        vk::Format::R8G8B8A8_SINT => PixelFormat::Rgba8Sint,
        vk::Format::R8G8B8A8_SRGB => PixelFormat::Rgba8Srgb,
        vk::Format::B8G8R8A8_UNORM => PixelFormat::Bgra8Unorm,
        vk::Format::B8G8R8A8_SRGB => PixelFormat::Bgra8Srgb,
        vk::Format::R16_UNORM => PixelFormat::R16Unorm,
        vk::Format::R16_SFLOAT => PixelFormat::R16Float,
        vk::Format::R16_UINT => PixelFormat::R16Uint,
        vk::Format::R16G16_UNORM => PixelFormat::Rg16Unorm,
        vk::Format::R16G16_SFLOAT => PixelFormat::Rg16Float,
        vk::Format::R16G16B16A16_UNORM => PixelFormat::Rgba16Unorm,
        vk::Format::R16G16B16A16_SFLOAT => PixelFormat::Rgba16Float,
        vk::Format::R16G16B16A16_UINT => PixelFormat::Rgba16Uint,
        vk::Format::R32_UINT => PixelFormat::R32Uint,
        vk::Format::R32_SINT => PixelFormat::R32Sint,
        vk::Format::R32_SFLOAT => PixelFormat::R32Float,
        vk::Format::R32G32_SFLOAT => PixelFormat::Rg32Float,
        vk::Format::R32G32B32A32_SFLOAT => PixelFormat::Rgba32Float,
        vk::Format::R32G32B32A32_UINT => PixelFormat::Rgba32Uint,
        vk::Format::A2R10G10B10_UNORM_PACK32 => PixelFormat::Rgb10a2Unorm,
        vk::Format::B10G11R11_UFLOAT_PACK32 => PixelFormat::R11g11b10Float,
        vk::Format::D16_UNORM => PixelFormat::Depth16Unorm,
        vk::Format::D32_SFLOAT => PixelFormat::Depth32Float,
        vk::Format::D24_UNORM_S8_UINT => PixelFormat::Depth24UnormStencil8,
        vk::Format::D32_SFLOAT_S8_UINT => PixelFormat::Depth32FloatStencil8,
        vk::Format::BC1_RGBA_UNORM_BLOCK => PixelFormat::Bc1RgbaUnorm,
        vk::Format::BC1_RGBA_SRGB_BLOCK => PixelFormat::Bc1RgbaSrgb,
        vk::Format::BC3_UNORM_BLOCK => PixelFormat::Bc3RgbaUnorm,
        vk::Format::BC3_SRGB_BLOCK => PixelFormat::Bc3RgbaSrgb,
        vk::Format::BC7_UNORM_BLOCK => PixelFormat::Bc7RgbaUnorm,
        vk::Format::BC7_SRGB_BLOCK => PixelFormat::Bc7RgbaSrgb,
        _ => return None,
    })
}

pub fn buffer(info: &vk::BufferCreateInfo<'_>) -> Buffer {
    Buffer {
        size: info.size,
        usage: info.usage.as_raw(),
        memory: lampas_model::vulkan::MemoryBinding::default(),
    }
}

pub fn image(info: &vk::ImageCreateInfo<'_>) -> Image {
    Image {
        extent: [info.extent.width, info.extent.height, info.extent.depth],
        format: info.format.as_raw() as u32,
        mip_levels: info.mip_levels,
        array_layers: info.array_layers,
        samples: info.samples.as_raw(),
        usage: info.usage.as_raw(),
        tiling: info.tiling.as_raw() as u32,
        image_type: info.image_type.as_raw() as u32,
        memory: lampas_model::vulkan::MemoryBinding::default(),
    }
}

pub fn image_view(info: &vk::ImageViewCreateInfo<'_>, image: lampas_core::ObjectId) -> ImageView {
    ImageView {
        image,
        format: info.format.as_raw() as u32,
        view_type: info.view_type.as_raw() as u32,
        base_mip_level: info.subresource_range.base_mip_level,
        level_count: info.subresource_range.level_count,
        base_array_layer: info.subresource_range.base_array_layer,
        layer_count: info.subresource_range.layer_count,
    }
}

pub fn sampler(info: &vk::SamplerCreateInfo<'_>) -> Sampler {
    Sampler {
        mag_filter: info.mag_filter.as_raw() as u32,
        min_filter: info.min_filter.as_raw() as u32,
        mipmap_mode: info.mipmap_mode.as_raw() as u32,
        address_u: info.address_mode_u.as_raw() as u32,
        address_v: info.address_mode_v.as_raw() as u32,
        address_w: info.address_mode_w.as_raw() as u32,
        anisotropy: info.max_anisotropy,
        compare: info.compare_op.as_raw() as u32,
    }
}

pub fn shader(info: &vk::ShaderModuleCreateInfo<'_>) -> Shader {
    let count = info.code_size / std::mem::size_of::<u32>();
    let code = if info.p_code.is_null() || count == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_code, count) }.to_vec()
    };
    Shader { code }
}

pub fn render_pass(info: &vk::RenderPassCreateInfo<'_>) -> RenderPass {
    let attachments = if info.p_attachments.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_attachments, info.attachment_count as usize) }
            .iter()
            .map(render_pass_attachment)
            .collect()
    };
    RenderPass {
        attachments,
        subpass_count: info.subpass_count,
    }
}

pub fn render_pass2(info: &vk::RenderPassCreateInfo2<'_>) -> RenderPass {
    let attachments = if info.p_attachments.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_attachments, info.attachment_count as usize) }
            .iter()
            .map(|attachment| RenderPassAttachment {
                format: attachment.format.as_raw() as u32,
                samples: attachment.samples.as_raw(),
                load_op: attachment.load_op.as_raw() as u32,
                store_op: attachment.store_op.as_raw() as u32,
                initial_layout: attachment.initial_layout.as_raw() as u32,
                final_layout: attachment.final_layout.as_raw() as u32,
            })
            .collect()
    };
    RenderPass {
        attachments,
        subpass_count: info.subpass_count,
    }
}

fn render_pass_attachment(attachment: &vk::AttachmentDescription) -> RenderPassAttachment {
    RenderPassAttachment {
        format: attachment.format.as_raw() as u32,
        samples: attachment.samples.as_raw(),
        load_op: attachment.load_op.as_raw() as u32,
        store_op: attachment.store_op.as_raw() as u32,
        initial_layout: attachment.initial_layout.as_raw() as u32,
        final_layout: attachment.final_layout.as_raw() as u32,
    }
}

pub fn framebuffer(layer: &mut Layer, info: &vk::FramebufferCreateInfo<'_>) -> Framebuffer {
    let attachments = if info.p_attachments.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_attachments, info.attachment_count as usize) }
            .iter()
            .map(|view| layer.object_id(ObjectKind::ImageView, view.as_raw() as usize))
            .collect()
    };
    Framebuffer {
        render_pass: layer.object_id(ObjectKind::RenderPass, info.render_pass.as_raw() as usize),
        attachments,
        extent: [info.width, info.height],
    }
}

pub fn descriptor_set_layout(info: &vk::DescriptorSetLayoutCreateInfo<'_>) -> DescriptorSetLayout {
    let bindings = if info.p_bindings.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_bindings, info.binding_count as usize) }
            .iter()
            .map(|binding| DescriptorBinding {
                binding: binding.binding,
                descriptor_type: binding.descriptor_type.as_raw() as u32,
                count: binding.descriptor_count,
                stages: binding.stage_flags.as_raw(),
            })
            .collect()
    };
    DescriptorSetLayout { bindings }
}

pub fn pipeline_layout(
    layer: &mut Layer,
    info: &vk::PipelineLayoutCreateInfo<'_>,
) -> PipelineLayout {
    let set_layouts = if info.p_set_layouts.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_set_layouts, info.set_layout_count as usize) }
            .iter()
            .map(|layout| {
                layer.object_id(ObjectKind::DescriptorSetLayout, layout.as_raw() as usize)
            })
            .collect()
    };
    let push_constant_size = if info.p_push_constant_ranges.is_null() {
        0
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_push_constant_ranges,
                info.push_constant_range_count as usize,
            )
        }
        .iter()
        .map(|range| range.offset + range.size)
        .max()
        .unwrap_or(0)
    };
    PipelineLayout {
        set_layouts,
        push_constant_size,
    }
}

pub fn graphics_pipeline(
    layer: &mut Layer,
    info: &vk::GraphicsPipelineCreateInfo<'_>,
) -> GraphicsPipeline {
    let stages = if info.p_stages.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_stages, info.stage_count as usize) }
            .iter()
            .map(|stage| PipelineStage {
                stage: stage.stage.as_raw(),
                module: layer.object_id(ObjectKind::Shader, stage.module.as_raw() as usize),
                entry_point: c_string(stage.p_name),
            })
            .collect()
    };
    let vertex_bindings = if info.p_vertex_input_state.is_null() {
        Vec::new()
    } else {
        let state = unsafe { &*info.p_vertex_input_state };
        if state.p_vertex_binding_descriptions.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    state.p_vertex_binding_descriptions,
                    state.vertex_binding_description_count as usize,
                )
            }
            .iter()
            .map(|binding| VertexBinding {
                binding: binding.binding,
                stride: binding.stride,
                input_rate: binding.input_rate.as_raw() as u32,
            })
            .collect()
        }
    };
    let vertex_attributes = if info.p_vertex_input_state.is_null() {
        Vec::new()
    } else {
        let state = unsafe { &*info.p_vertex_input_state };
        if state.p_vertex_attribute_descriptions.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    state.p_vertex_attribute_descriptions,
                    state.vertex_attribute_description_count as usize,
                )
            }
            .iter()
            .map(|attribute| VertexAttribute {
                location: attribute.location,
                binding: attribute.binding,
                format: attribute.format.as_raw() as u32,
                offset: attribute.offset,
            })
            .collect()
        }
    };
    let topology = if info.p_input_assembly_state.is_null() {
        vk::PrimitiveTopology::TRIANGLE_LIST.as_raw() as u32
    } else {
        unsafe { &*info.p_input_assembly_state }.topology.as_raw() as u32
    };
    let (polygon_mode, cull_mode, front_face) = if info.p_rasterization_state.is_null() {
        (
            vk::PolygonMode::FILL.as_raw() as u32,
            0,
            vk::FrontFace::COUNTER_CLOCKWISE.as_raw() as u32,
        )
    } else {
        let state = unsafe { &*info.p_rasterization_state };
        (
            state.polygon_mode.as_raw() as u32,
            state.cull_mode.as_raw(),
            state.front_face.as_raw() as u32,
        )
    };
    let (depth_test, depth_write, depth_compare) = if info.p_depth_stencil_state.is_null() {
        (false, false, vk::CompareOp::ALWAYS.as_raw() as u32)
    } else {
        let state = unsafe { &*info.p_depth_stencil_state };
        (
            state.depth_test_enable != 0,
            state.depth_write_enable != 0,
            state.depth_compare_op.as_raw() as u32,
        )
    };
    let samples = if info.p_multisample_state.is_null() {
        vk::SampleCountFlags::TYPE_1.as_raw()
    } else {
        unsafe { &*info.p_multisample_state }
            .rasterization_samples
            .as_raw()
    };
    let dynamic_states = if info.p_dynamic_state.is_null() {
        Vec::new()
    } else {
        let state = unsafe { &*info.p_dynamic_state };
        if state.p_dynamic_states.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    state.p_dynamic_states,
                    state.dynamic_state_count as usize,
                )
            }
            .iter()
            .map(|value| value.as_raw() as u32)
            .collect()
        }
    };
    let (color_attachment_count, blend_enabled) = if info.p_color_blend_state.is_null() {
        (0, 0)
    } else {
        let state = unsafe { &*info.p_color_blend_state };
        let mut mask = 0u32;
        if !state.p_attachments.is_null() {
            let attachments = unsafe {
                std::slice::from_raw_parts(state.p_attachments, state.attachment_count as usize)
            };
            for (index, attachment) in attachments.iter().enumerate() {
                if attachment.blend_enable != 0 && index < 32 {
                    mask |= 1 << index;
                }
            }
        }
        (state.attachment_count, mask)
    };
    let render_pass = if info.render_pass.as_raw() == 0 {
        None
    } else {
        Some(layer.object_id(ObjectKind::RenderPass, info.render_pass.as_raw() as usize))
    };
    GraphicsPipeline {
        layout: layer.object_id(ObjectKind::PipelineLayout, info.layout.as_raw() as usize),
        stages,
        render_pass,
        subpass: info.subpass,
        topology,
        polygon_mode,
        cull_mode,
        front_face,
        depth_test,
        depth_write,
        depth_compare,
        samples,
        dynamic_states,
        vertex_bindings,
        vertex_attributes,
        color_attachment_count,
        blend_enabled,
    }
}

pub fn compute_pipeline(
    layer: &mut Layer,
    info: &vk::ComputePipelineCreateInfo<'_>,
) -> ComputePipeline {
    ComputePipeline {
        layout: layer.object_id(ObjectKind::PipelineLayout, info.layout.as_raw() as usize),
        stage: PipelineStage {
            stage: info.stage.stage.as_raw(),
            module: layer.object_id(ObjectKind::Shader, info.stage.module.as_raw() as usize),
            entry_point: c_string(info.stage.p_name),
        },
    }
}

pub fn swapchain(info: &vk::SwapchainCreateInfoKHR<'_>) -> Swapchain {
    Swapchain {
        format: info.image_format.as_raw() as u32,
        extent: [info.image_extent.width, info.image_extent.height],
        image_count: info.min_image_count,
        present_mode: info.present_mode.as_raw() as u32,
    }
}

pub fn memory_heaps(properties: &vk::PhysicalDeviceMemoryProperties) -> Vec<MemoryHeap> {
    let heaps = &properties.memory_heaps[..properties.memory_heap_count as usize];
    heaps
        .iter()
        .map(|heap| MemoryHeap {
            size: heap.size,
            device_local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
        })
        .collect()
}

pub fn memory_types(properties: &vk::PhysicalDeviceMemoryProperties) -> Vec<MemoryType> {
    properties.memory_types[..properties.memory_type_count as usize]
        .iter()
        .map(|memory_type| MemoryType {
            flags: memory_type.property_flags.as_raw(),
            heap: memory_type.heap_index,
        })
        .collect()
}

pub fn queue_families(
    info: &vk::DeviceCreateInfo<'_>,
    physical_device: Option<&crate::state::PhysicalDeviceData>,
) -> Vec<QueueFamilyInfo> {
    if info.p_queue_create_infos.is_null() {
        return Vec::new();
    }
    let families = unsafe {
        std::slice::from_raw_parts(
            info.p_queue_create_infos,
            info.queue_create_info_count as usize,
        )
    };
    families
        .iter()
        .map(|queue| {
            let flags = physical_device
                .and_then(|data| {
                    data.queue_families
                        .iter()
                        .find(|family| family.index == queue.queue_family_index)
                })
                .map(|family| family.flags)
                .unwrap_or(0);
            QueueFamilyInfo {
                index: queue.queue_family_index,
                queue_count: queue.queue_count,
                flags,
            }
        })
        .collect()
}

pub fn queue_family_properties(properties: &[vk::QueueFamilyProperties]) -> Vec<QueueFamilyInfo> {
    properties
        .iter()
        .enumerate()
        .map(|(index, property)| QueueFamilyInfo {
            index: index as u32,
            queue_count: property.queue_count,
            flags: property.queue_flags.as_raw(),
        })
        .collect()
}

pub fn timeline_value(info: &vk::SemaphoreCreateInfo<'_>) -> Option<u64> {
    let pointer = unsafe {
        crate::ffi::chain_find::<vk::SemaphoreTypeCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::SEMAPHORE_TYPE_CREATE_INFO.as_raw(),
        )
    }?;
    let info = unsafe { &*pointer };
    match info.semaphore_type {
        vk::SemaphoreType::TIMELINE => Some(info.initial_value),
        _ => None,
    }
}
