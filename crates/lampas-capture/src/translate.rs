use std::ffi::CStr;

use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_image::PixelFormat;
use lampas_model::vulkan::{
    AccelerationStructure, AttachmentReference, Buffer, BufferView, ColorBlendAttachment,
    ComputePipeline, ConservativeRasterization, DepthStencilResolve, DescriptorBinding,
    DescriptorSetLayout, DeviceQueue, FragmentShadingRate, Framebuffer, FramebufferAttachmentImage,
    GraphicsPipeline, Image, ImageView, MemoryHeap, MemoryType, Object, PipelineLayout,
    PipelineStage, PushConstantRange, QueueFamilyInfo, RayTracingPipeline, Rect, RenderPass,
    RenderPassAttachment, RenderPassSubpass, Sampler, SamplerCustomBorderColor,
    SamplerYcbcrConversion, Shader, ShaderGroup, ShaderObject, ShadingRateReference,
    Specialization, SpecializationConstant, StencilOpState, SubpassDependency, Swapchain,
    VertexAttribute, VertexBinding, Viewport, pipeline_state,
};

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

pub fn device_features(info: &vk::DeviceCreateInfo<'_>) -> crate::state::DeviceFeatures {
    let mut features = crate::state::DeviceFeatures::default();
    if let Some(features12) = unsafe {
        crate::ffi::chain_find::<vk::PhysicalDeviceVulkan12Features>(
            info.p_next,
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES.as_raw(),
        )
    } {
        let features12 = unsafe { &*features12 };
        features.separate_depth_stencil_layouts =
            features12.separate_depth_stencil_layouts == vk::TRUE;
    }
    if let Some(features13) = unsafe {
        crate::ffi::chain_find::<vk::PhysicalDeviceVulkan13Features>(
            info.p_next,
            vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES.as_raw(),
        )
    } {
        let features13 = unsafe { &*features13 };
        features.dynamic_rendering = features13.dynamic_rendering == vk::TRUE;
    }
    if let Some(separate) = unsafe {
        crate::ffi::chain_find::<vk::PhysicalDeviceSeparateDepthStencilLayoutsFeatures>(
            info.p_next,
            vk::StructureType::PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES.as_raw(),
        )
    } {
        let separate = unsafe { &*separate };
        features.separate_depth_stencil_layouts |=
            separate.separate_depth_stencil_layouts == vk::TRUE;
    }
    if let Some(rendering) = unsafe {
        crate::ffi::chain_find::<vk::PhysicalDeviceDynamicRenderingFeatures<'_>>(
            info.p_next,
            vk::StructureType::PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES.as_raw(),
        )
    } {
        let rendering = unsafe { &*rendering };
        features.dynamic_rendering |= rendering.dynamic_rendering == vk::TRUE;
    }
    features
}
pub struct DeviceCreatePatch {
    names: Vec<std::ffi::CString>,
    pointers: Vec<*const std::ffi::c_char>,
    timeline_features: Option<Box<vk::PhysicalDeviceTimelineSemaphoreFeatures<'static>>>,
    info: vk::DeviceCreateInfo<'static>,
}

impl DeviceCreatePatch {
    pub fn as_info(&self) -> *const vk::DeviceCreateInfo<'_> {
        debug_assert_eq!(self.pointers.len(), self.names.len());
        debug_assert_eq!(
            self.info.enabled_extension_count as usize,
            self.pointers.len()
        );
        if let Some(features) = &self.timeline_features {
            debug_assert_eq!(
                self.info.p_next,
                (features.as_ref() as *const vk::PhysicalDeviceTimelineSemaphoreFeatures<'static>)
                    .cast::<std::ffi::c_void>(),
                "an injected timeline feature struct heads the patched chain"
            );
        }
        &self.info
    }
}

pub fn patched_device_create(
    info: &vk::DeviceCreateInfo<'_>,
    extra_extensions: &[&'static CStr],
    timeline_feature: bool,
) -> Option<DeviceCreatePatch> {
    let existing = if info.pp_enabled_extension_names.is_null() {
        &[][..]
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.pp_enabled_extension_names,
                info.enabled_extension_count as usize,
            )
        }
    };
    let mut names: Vec<std::ffi::CString> = existing
        .iter()
        .map(|pointer| unsafe { CStr::from_ptr(*pointer) }.to_owned())
        .collect();
    let mut added = false;
    for extension in extra_extensions {
        if names
            .iter()
            .any(|name| name.as_c_str().to_bytes() == extension.to_bytes())
        {
            continue;
        }
        names.push((*extension).to_owned());
        added = true;
    }
    let mut patched = unsafe {
        std::mem::transmute::<vk::DeviceCreateInfo<'_>, vk::DeviceCreateInfo<'static>>(*info)
    };
    let timeline_features = if timeline_feature {
        let mut features =
            vk::PhysicalDeviceTimelineSemaphoreFeatures::default().timeline_semaphore(true);
        features.p_next = patched.p_next as *mut std::ffi::c_void;
        let features = unsafe {
            std::mem::transmute::<
                vk::PhysicalDeviceTimelineSemaphoreFeatures<'_>,
                vk::PhysicalDeviceTimelineSemaphoreFeatures<'static>,
            >(features)
        };
        added = true;
        Some(Box::new(features))
    } else {
        None
    };
    if !added {
        return None;
    }
    let pointers: Vec<*const std::ffi::c_char> = names.iter().map(|name| name.as_ptr()).collect();
    patched.enabled_extension_count = pointers.len() as u32;
    patched.pp_enabled_extension_names = pointers.as_ptr();
    if let Some(features) = &timeline_features {
        patched.p_next = (features.as_ref()
            as *const vk::PhysicalDeviceTimelineSemaphoreFeatures<'static>)
            .cast::<std::ffi::c_void>();
    }
    Some(DeviceCreatePatch {
        names,
        pointers,
        timeline_features,
        info: patched,
    })
}

pub unsafe fn device_extension_supported(
    get_instance_proc_addr: crate::ffi::GetInstanceProcAddr,
    instance: vk::Instance,
    physical_device: vk::PhysicalDevice,
    name: &CStr,
) -> bool {
    let Some(enumerate) = (unsafe {
        crate::ffi::instance_function_optional::<crate::ffi::FnEnumerateDeviceExtensionProperties>(
            get_instance_proc_addr,
            instance,
            c"vkEnumerateDeviceExtensionProperties",
        )
    }) else {
        return false;
    };
    let mut count = 0u32;
    if unsafe {
        enumerate(
            physical_device,
            std::ptr::null(),
            &mut count,
            std::ptr::null_mut(),
        )
    } != vk::Result::SUCCESS
    {
        return false;
    }
    let mut properties = vec![vk::ExtensionProperties::default(); count as usize];
    if unsafe {
        enumerate(
            physical_device,
            std::ptr::null(),
            &mut count,
            properties.as_mut_ptr(),
        )
    } != vk::Result::SUCCESS
    {
        return false;
    }
    properties.truncate(count as usize);
    properties.iter().any(|entry| {
        unsafe { CStr::from_ptr(entry.extension_name.as_ptr()) }.to_bytes() == name.to_bytes()
    })
}

pub fn timeline_features_in_chain(info: &vk::DeviceCreateInfo<'_>) -> Option<bool> {
    let features = unsafe {
        crate::ffi::chain_find::<vk::PhysicalDeviceTimelineSemaphoreFeatures>(
            info.p_next,
            vk::StructureType::PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES.as_raw(),
        )
    }?;
    Some(unsafe { &*features }.timeline_semaphore == vk::TRUE)
}

pub fn timeline_semaphore_supported(
    physical_device: vk::PhysicalDevice,
    features2: crate::ffi::FnGetPhysicalDeviceFeatures2,
) -> bool {
    let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
    let mut features = vk::PhysicalDeviceFeatures2::default().push_next(&mut timeline);
    unsafe {
        features2(
            physical_device,
            (&mut features as *mut vk::PhysicalDeviceFeatures2<'_>).cast::<std::ffi::c_void>(),
        )
    };
    timeline.timeline_semaphore == vk::TRUE
}

pub fn pixel_format(format: vk::Format) -> Option<PixelFormat> {
    PixelFormat::from_vulkan_raw(format.as_raw() as u32)
}

pub fn buffer(info: &vk::BufferCreateInfo<'_>) -> Buffer {
    Buffer {
        size: info.size,
        usage: info.usage.as_raw(),
        flags: info.flags.as_raw(),
        sharing_mode: info.sharing_mode.as_raw() as u32,
        queue_families: sharing_queue_families(
            info.sharing_mode,
            info.p_queue_family_indices,
            info.queue_family_index_count,
        ),
        memory: lampas_model::vulkan::MemoryBinding::default(),
    }
}

fn sharing_queue_families(
    sharing_mode: vk::SharingMode,
    indices: *const u32,
    count: u32,
) -> Vec<u32> {
    if sharing_mode != vk::SharingMode::CONCURRENT || indices.is_null() {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(indices, count as usize) }.to_vec()
}

pub fn image(info: &vk::ImageCreateInfo<'_>) -> Image {
    let view_formats = unsafe {
        crate::ffi::chain_find::<vk::ImageFormatListCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::IMAGE_FORMAT_LIST_CREATE_INFO.as_raw(),
        )
    }
    .map(|pointer| unsafe {
        std::slice::from_raw_parts(
            (*pointer).p_view_formats,
            (*pointer).view_format_count as usize,
        )
        .iter()
        .map(|format| format.as_raw() as u32)
        .collect()
    })
    .unwrap_or_default();
    let stencil_usage = unsafe {
        crate::ffi::chain_find::<vk::ImageStencilUsageCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::IMAGE_STENCIL_USAGE_CREATE_INFO.as_raw(),
        )
    }
    .map(|pointer| unsafe { (*pointer).stencil_usage.as_raw() });
    let external_handle_types = unsafe {
        crate::ffi::chain_find::<vk::ExternalMemoryImageCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::EXTERNAL_MEMORY_IMAGE_CREATE_INFO.as_raw(),
        )
    }
    .map(|pointer| unsafe { (*pointer).handle_types.as_raw() })
    .unwrap_or(0);
    Image {
        extent: [info.extent.width, info.extent.height, info.extent.depth],
        format: info.format.as_raw() as u32,
        mip_levels: info.mip_levels,
        array_layers: info.array_layers,
        samples: info.samples.as_raw(),
        usage: info.usage.as_raw(),
        flags: info.flags.as_raw(),
        tiling: info.tiling.as_raw() as u32,
        image_type: info.image_type.as_raw() as u32,
        sharing_mode: info.sharing_mode.as_raw() as u32,
        queue_families: sharing_queue_families(
            info.sharing_mode,
            info.p_queue_family_indices,
            info.queue_family_index_count,
        ),
        view_formats,
        stencil_usage,
        external_handle_types,
        initial_layout: info.initial_layout.as_raw() as u32,
        memory: lampas_model::vulkan::MemoryBinding::default(),
    }
}

pub fn buffer_view(info: &vk::BufferViewCreateInfo<'_>, buffer: ObjectId) -> BufferView {
    BufferView {
        buffer,
        format: info.format.as_raw() as u32,
        offset: info.offset,
        size: info.range,
    }
}

pub fn image_view(info: &vk::ImageViewCreateInfo<'_>) -> ImageView {
    let usage = unsafe {
        crate::ffi::chain_find::<vk::ImageViewUsageCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::IMAGE_VIEW_USAGE_CREATE_INFO.as_raw(),
        )
    }
    .map(|pointer| unsafe { (*pointer).usage.as_raw() });
    let min_lod = unsafe {
        crate::ffi::chain_find::<vk::ImageViewMinLodCreateInfoEXT<'_>>(
            info.p_next,
            vk::StructureType::IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT.as_raw(),
        )
    }
    .map(|pointer| unsafe { (*pointer).min_lod });
    let slice = unsafe {
        crate::ffi::chain_find::<vk::ImageViewSlicedCreateInfoEXT<'_>>(
            info.p_next,
            vk::StructureType::IMAGE_VIEW_SLICED_CREATE_INFO_EXT.as_raw(),
        )
    }
    .map(|pointer| unsafe { [(*pointer).slice_offset, (*pointer).slice_count] });
    let ycbcr_conversion = unsafe {
        crate::ffi::chain_find::<vk::SamplerYcbcrConversionInfo<'_>>(
            info.p_next,
            vk::StructureType::SAMPLER_YCBCR_CONVERSION_INFO.as_raw(),
        )
    }
    .map(|pointer| {
        crate::state::object_id_of(ObjectKind::SamplerYcbcrConversion, unsafe {
            (*pointer).conversion.as_raw() as usize
        })
    })
    .filter(|id| !id.is_none());
    unmodeled_chain(
        "vkCreateImageView",
        info.p_next,
        &[
            vk::StructureType::IMAGE_VIEW_USAGE_CREATE_INFO.as_raw(),
            vk::StructureType::IMAGE_VIEW_MIN_LOD_CREATE_INFO_EXT.as_raw(),
            vk::StructureType::IMAGE_VIEW_SLICED_CREATE_INFO_EXT.as_raw(),
            vk::StructureType::SAMPLER_YCBCR_CONVERSION_INFO.as_raw(),
        ],
    );
    ImageView {
        image: crate::state::object_id_of(ObjectKind::Image, info.image.as_raw() as usize),
        format: info.format.as_raw() as u32,
        view_type: info.view_type.as_raw() as u32,
        aspects: info.subresource_range.aspect_mask.as_raw(),
        base_mip_level: info.subresource_range.base_mip_level,
        level_count: info.subresource_range.level_count,
        base_array_layer: info.subresource_range.base_array_layer,
        layer_count: info.subresource_range.layer_count,
        components: [
            info.components.r.as_raw() as u32,
            info.components.g.as_raw() as u32,
            info.components.b.as_raw() as u32,
            info.components.a.as_raw() as u32,
        ],
        flags: info.flags.as_raw(),
        usage,
        min_lod,
        slice,
        ycbcr_conversion,
    }
}

pub fn sampler(info: &vk::SamplerCreateInfo<'_>) -> Sampler {
    let custom_border_color = unsafe {
        crate::ffi::chain_find::<vk::SamplerCustomBorderColorCreateInfoEXT<'_>>(
            info.p_next,
            vk::StructureType::SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT.as_raw(),
        )
    }
    .map(|pointer| {
        let custom = unsafe { &*pointer };
        SamplerCustomBorderColor {
            color: unsafe {
                std::mem::transmute::<vk::ClearColorValue, [u32; 4]>(custom.custom_border_color)
            },
            format: custom.format.as_raw() as u32,
        }
    });
    let reduction_mode = unsafe {
        crate::ffi::chain_find::<vk::SamplerReductionModeCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::SAMPLER_REDUCTION_MODE_CREATE_INFO.as_raw(),
        )
    }
    .map(|pointer| unsafe { (*pointer).reduction_mode.as_raw() as u32 });
    let ycbcr_conversion = unsafe {
        crate::ffi::chain_find::<vk::SamplerYcbcrConversionInfo<'_>>(
            info.p_next,
            vk::StructureType::SAMPLER_YCBCR_CONVERSION_INFO.as_raw(),
        )
    }
    .map(|pointer| {
        crate::state::object_id_of(ObjectKind::SamplerYcbcrConversion, unsafe {
            (*pointer).conversion.as_raw() as usize
        })
    })
    .filter(|id| !id.is_none());
    unmodeled_chain(
        "vkCreateSampler",
        info.p_next,
        &[
            vk::StructureType::SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT.as_raw(),
            vk::StructureType::SAMPLER_REDUCTION_MODE_CREATE_INFO.as_raw(),
            vk::StructureType::SAMPLER_YCBCR_CONVERSION_INFO.as_raw(),
        ],
    );
    Sampler {
        mag_filter: info.mag_filter.as_raw() as u32,
        min_filter: info.min_filter.as_raw() as u32,
        mipmap_mode: info.mipmap_mode.as_raw() as u32,
        address_u: info.address_mode_u.as_raw() as u32,
        address_v: info.address_mode_v.as_raw() as u32,
        address_w: info.address_mode_w.as_raw() as u32,
        anisotropy_enable: info.anisotropy_enable != 0,
        anisotropy: info.max_anisotropy,
        compare_enable: info.compare_enable != 0,
        compare: info.compare_op.as_raw() as u32,
        mip_lod_bias: info.mip_lod_bias,
        min_lod: info.min_lod,
        max_lod: info.max_lod,
        border_color: info.border_color.as_raw() as u32,
        unnormalized: info.unnormalized_coordinates != 0,
        custom_border_color,
        reduction_mode,
        ycbcr_conversion,
    }
}

pub fn sampler_ycbcr_conversion(
    info: &vk::SamplerYcbcrConversionCreateInfo<'_>,
) -> SamplerYcbcrConversion {
    let external_format = unsafe {
        crate::ffi::chain_find::<vk::ExternalFormatANDROID<'_>>(
            info.p_next,
            vk::StructureType::EXTERNAL_FORMAT_ANDROID.as_raw(),
        )
    }
    .map(|pointer| unsafe { (*pointer).external_format })
    .filter(|format| *format != 0);
    SamplerYcbcrConversion {
        format: info.format.as_raw() as u32,
        model: info.ycbcr_model.as_raw() as u32,
        range: info.ycbcr_range.as_raw() as u32,
        components: [
            info.components.r.as_raw() as u32,
            info.components.g.as_raw() as u32,
            info.components.b.as_raw() as u32,
            info.components.a.as_raw() as u32,
        ],
        x_chroma_offset: info.x_chroma_offset.as_raw() as u32,
        y_chroma_offset: info.y_chroma_offset.as_raw() as u32,
        chroma_filter: info.chroma_filter.as_raw() as u32,
        force_explicit_reconstruction: info.force_explicit_reconstruction != 0,
        external_format,
    }
}
fn unmodeled_chain(subject: &str, next: *const std::ffi::c_void, modeled: &[i32]) {
    if next.is_null() {
        return;
    }
    let mut unknown = Vec::new();
    unsafe {
        crate::ffi::chain_each(next, |structure_type| {
            if !modeled.contains(&structure_type) {
                unknown.push(structure_type);
            }
        })
    };
    if !unknown.is_empty() {
        crate::state::warning_now(format!(
            "{subject} carries pNext structures {unknown:?}, which lampas does not model, so the replay ignores them"
        ));
    }
}

pub fn shader(info: &vk::ShaderModuleCreateInfo<'_>) -> Shader {
    let word = std::mem::size_of::<u32>();
    if !info.code_size.is_multiple_of(word) {
        crate::state::warning_now(format!(
            "shader module carries {} code bytes, which is not a multiple of four, so lampas drops the trailing bytes the specification forbids",
            info.code_size
        ));
    }
    let count = info.code_size / word;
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
    let multiview = unsafe {
        crate::ffi::chain_find::<vk::RenderPassMultiviewCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::RENDER_PASS_MULTIVIEW_CREATE_INFO.as_raw(),
        )
        .map(|pointer| &*pointer)
    };
    let view_masks = multiview
        .map(|multiview| u32_list(multiview.p_view_masks, multiview.subpass_count))
        .unwrap_or_default();
    let correlation_masks = multiview
        .map(|multiview| {
            u32_list(
                multiview.p_correlation_masks,
                multiview.correlation_mask_count,
            )
        })
        .unwrap_or_default();
    let input_aspects = unsafe {
        crate::ffi::chain_find::<vk::RenderPassInputAttachmentAspectCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::RENDER_PASS_INPUT_ATTACHMENT_ASPECT_CREATE_INFO.as_raw(),
        )
    }
    .map(|pointer| {
        let aspects = unsafe { &*pointer };
        if aspects.p_aspect_references.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    aspects.p_aspect_references,
                    aspects.aspect_reference_count as usize,
                )
            }
            .iter()
            .map(|reference| {
                (
                    reference.subpass,
                    reference.input_attachment_index,
                    reference.aspect_mask.as_raw(),
                )
            })
            .collect::<Vec<_>>()
        }
    })
    .unwrap_or_default();
    let subpasses = if info.p_subpasses.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_subpasses, info.subpass_count as usize) }
            .iter()
            .enumerate()
            .map(|(index, subpass)| RenderPassSubpass {
                view_mask: view_masks.get(index).copied().unwrap_or(0),
                input: {
                    let mut references = attachment_references(
                        subpass.p_input_attachments,
                        subpass.input_attachment_count,
                    );
                    for (aspect_subpass, aspect_index, aspect) in &input_aspects {
                        if *aspect_subpass != index as u32 {
                            continue;
                        }
                        if let Some(reference) = references.get_mut(*aspect_index as usize) {
                            reference.aspect = *aspect;
                        }
                    }
                    references
                },
                colors: attachment_references(
                    subpass.p_color_attachments,
                    subpass.color_attachment_count,
                ),
                depth_stencil: optional_attachment_reference(subpass.p_depth_stencil_attachment),
                depth_stencil_resolve: None,
                resolves: attachment_references(
                    subpass.p_resolve_attachments,
                    subpass.color_attachment_count,
                ),
                preserve: u32_list(
                    subpass.p_preserve_attachments,
                    subpass.preserve_attachment_count,
                ),
                shading_rate: None,
            })
            .collect()
    };
    let dependencies = if info.p_dependencies.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_dependencies, info.dependency_count as usize) }
            .iter()
            .enumerate()
            .map(|(index, dependency)| SubpassDependency {
                source_subpass: dependency.src_subpass,
                destination_subpass: dependency.dst_subpass,
                source_stage: u64::from(dependency.src_stage_mask.as_raw()),
                destination_stage: u64::from(dependency.dst_stage_mask.as_raw()),
                source_access: u64::from(dependency.src_access_mask.as_raw()),
                destination_access: u64::from(dependency.dst_access_mask.as_raw()),
                dependency_flags: dependency.dependency_flags.as_raw(),
                view_offset: multiview
                    .map(|multiview| {
                        i32_list(multiview.p_view_offsets, multiview.dependency_count)
                            .get(index)
                            .copied()
                            .unwrap_or(0)
                    })
                    .unwrap_or(0),
            })
            .collect()
    };
    RenderPass {
        flags: info.flags.as_raw(),
        attachments,
        subpasses,
        dependencies,
        correlation_masks,
        density_map: density_map_reference(info.p_next),
    }
}

pub fn render_pass2(info: &vk::RenderPassCreateInfo2<'_>) -> RenderPass {
    let attachments = if info.p_attachments.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_attachments, info.attachment_count as usize) }
            .iter()
            .map(render_pass_attachment2)
            .collect()
    };
    let subpasses = if info.p_subpasses.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_subpasses, info.subpass_count as usize) }
            .iter()
            .map(|subpass| RenderPassSubpass {
                view_mask: subpass.view_mask,
                input: attachment_references2(
                    subpass.p_input_attachments,
                    subpass.input_attachment_count,
                ),
                colors: attachment_references2(
                    subpass.p_color_attachments,
                    subpass.color_attachment_count,
                ),
                depth_stencil: optional_attachment_reference2(subpass.p_depth_stencil_attachment),
                depth_stencil_resolve: depth_stencil_resolve(subpass.p_next),
                resolves: attachment_references2(
                    subpass.p_resolve_attachments,
                    subpass.color_attachment_count,
                ),
                preserve: u32_list(
                    subpass.p_preserve_attachments,
                    subpass.preserve_attachment_count,
                ),
                shading_rate: shading_rate_reference(subpass.p_next),
            })
            .collect()
    };
    let dependencies = if info.p_dependencies.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_dependencies, info.dependency_count as usize) }
            .iter()
            .map(|dependency| {
                let barrier = unsafe {
                    crate::ffi::chain_find::<vk::MemoryBarrier2<'_>>(
                        dependency.p_next,
                        vk::StructureType::MEMORY_BARRIER_2.as_raw(),
                    )
                };
                let barrier = barrier.map(|pointer| unsafe { &*pointer });
                SubpassDependency {
                    source_subpass: dependency.src_subpass,
                    destination_subpass: dependency.dst_subpass,
                    source_stage: barrier.map_or_else(
                        || u64::from(dependency.src_stage_mask.as_raw()),
                        |barrier| barrier.src_stage_mask.as_raw(),
                    ),
                    destination_stage: barrier.map_or_else(
                        || u64::from(dependency.dst_stage_mask.as_raw()),
                        |barrier| barrier.dst_stage_mask.as_raw(),
                    ),
                    source_access: barrier.map_or_else(
                        || u64::from(dependency.src_access_mask.as_raw()),
                        |barrier| barrier.src_access_mask.as_raw(),
                    ),
                    destination_access: barrier.map_or_else(
                        || u64::from(dependency.dst_access_mask.as_raw()),
                        |barrier| barrier.dst_access_mask.as_raw(),
                    ),
                    dependency_flags: dependency.dependency_flags.as_raw(),
                    view_offset: dependency.view_offset,
                }
            })
            .collect()
    };
    RenderPass {
        flags: info.flags.as_raw(),
        attachments,
        subpasses,
        dependencies,
        correlation_masks: u32_list(
            info.p_correlated_view_masks,
            info.correlated_view_mask_count,
        ),
        density_map: density_map_reference(info.p_next),
    }
}

fn shading_rate_reference(p_next: *const std::ffi::c_void) -> Option<ShadingRateReference> {
    let pointer = unsafe {
        crate::ffi::chain_find::<vk::FragmentShadingRateAttachmentInfoKHR<'_>>(
            p_next,
            vk::StructureType::FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR.as_raw(),
        )
    }?;
    let rate = unsafe { &*pointer };
    Some(ShadingRateReference {
        reference: optional_attachment_reference2(rate.p_fragment_shading_rate_attachment)?,
        texel_size: [
            rate.shading_rate_attachment_texel_size.width,
            rate.shading_rate_attachment_texel_size.height,
        ],
    })
}

fn density_map_reference(p_next: *const std::ffi::c_void) -> Option<AttachmentReference> {
    let pointer = unsafe {
        crate::ffi::chain_find::<vk::RenderPassFragmentDensityMapCreateInfoEXT<'_>>(
            p_next,
            vk::StructureType::RENDER_PASS_FRAGMENT_DENSITY_MAP_CREATE_INFO_EXT.as_raw(),
        )
    }?;
    let density = unsafe { &*pointer };
    Some(AttachmentReference {
        attachment: density.fragment_density_map_attachment.attachment,
        layout: density.fragment_density_map_attachment.layout.as_raw() as u32,
        aspect: 0,
    })
}

fn render_pass_attachment(attachment: &vk::AttachmentDescription) -> RenderPassAttachment {
    RenderPassAttachment {
        flags: attachment.flags.as_raw(),
        format: attachment.format.as_raw() as u32,
        samples: attachment.samples.as_raw(),
        load_op: attachment.load_op.as_raw() as u32,
        store_op: attachment.store_op.as_raw() as u32,
        stencil_load_op: attachment.stencil_load_op.as_raw() as u32,
        stencil_store_op: attachment.stencil_store_op.as_raw() as u32,
        initial_layout: attachment.initial_layout.as_raw() as u32,
        final_layout: attachment.final_layout.as_raw() as u32,
        stencil_initial_layout: None,
        stencil_final_layout: None,
    }
}

fn render_pass_attachment2(attachment: &vk::AttachmentDescription2<'_>) -> RenderPassAttachment {
    let stencil = unsafe {
        crate::ffi::chain_find::<vk::AttachmentDescriptionStencilLayout<'_>>(
            attachment.p_next,
            vk::StructureType::ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT.as_raw(),
        )
    };
    let stencil = stencil.map(|pointer| unsafe { &*pointer });
    RenderPassAttachment {
        flags: attachment.flags.as_raw(),
        format: attachment.format.as_raw() as u32,
        samples: attachment.samples.as_raw(),
        load_op: attachment.load_op.as_raw() as u32,
        store_op: attachment.store_op.as_raw() as u32,
        stencil_load_op: attachment.stencil_load_op.as_raw() as u32,
        stencil_store_op: attachment.stencil_store_op.as_raw() as u32,
        initial_layout: attachment.initial_layout.as_raw() as u32,
        final_layout: attachment.final_layout.as_raw() as u32,
        stencil_initial_layout: stencil
            .map(|stencil| stencil.stencil_initial_layout.as_raw() as u32),
        stencil_final_layout: stencil.map(|stencil| stencil.stencil_final_layout.as_raw() as u32),
    }
}

fn attachment_references2(
    references: *const vk::AttachmentReference2<'_>,
    count: u32,
) -> Vec<AttachmentReference> {
    if references.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(references, count as usize) }
        .iter()
        .map(|reference| AttachmentReference {
            attachment: reference.attachment,
            layout: reference.layout.as_raw() as u32,
            aspect: reference.aspect_mask.as_raw(),
        })
        .collect()
}

fn optional_attachment_reference2(
    reference: *const vk::AttachmentReference2<'_>,
) -> Option<AttachmentReference> {
    if reference.is_null() {
        return None;
    }
    let reference = unsafe { &*reference };
    Some(AttachmentReference {
        attachment: reference.attachment,
        layout: reference.layout.as_raw() as u32,
        aspect: reference.aspect_mask.as_raw(),
    })
}

fn depth_stencil_resolve(p_next: *const std::ffi::c_void) -> Option<DepthStencilResolve> {
    let pointer = unsafe {
        crate::ffi::chain_find::<vk::SubpassDescriptionDepthStencilResolve<'_>>(
            p_next,
            vk::StructureType::SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE.as_raw(),
        )
    }?;
    let resolve = unsafe { &*pointer };
    let reference = optional_attachment_reference2(resolve.p_depth_stencil_resolve_attachment)?;
    Some(DepthStencilResolve {
        reference,
        depth_mode: resolve.depth_resolve_mode.as_raw(),
        stencil_mode: resolve.stencil_resolve_mode.as_raw(),
    })
}

fn attachment_references(
    references: *const vk::AttachmentReference,
    count: u32,
) -> Vec<AttachmentReference> {
    if references.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(references, count as usize) }
        .iter()
        .map(|reference| AttachmentReference {
            attachment: reference.attachment,
            layout: reference.layout.as_raw() as u32,
            aspect: 0,
        })
        .collect()
}

fn optional_attachment_reference(
    reference: *const vk::AttachmentReference,
) -> Option<AttachmentReference> {
    if reference.is_null() {
        return None;
    }
    let reference = unsafe { &*reference };
    Some(AttachmentReference {
        attachment: reference.attachment,
        layout: reference.layout.as_raw() as u32,
        aspect: 0,
    })
}

fn u32_list(values: *const u32, count: u32) -> Vec<u32> {
    if values.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(values, count as usize) }.to_vec()
}

fn i32_list(values: *const i32, count: u32) -> Vec<i32> {
    if values.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(values, count as usize) }.to_vec()
}

pub fn framebuffer(
    info: &vk::FramebufferCreateInfo<'_>,
    patched_usages: Option<&[u32]>,
) -> Framebuffer {
    let attachments = if info.p_attachments.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_attachments, info.attachment_count as usize) }
            .iter()
            .map(|view| crate::state::object_id_of(ObjectKind::ImageView, view.as_raw() as usize))
            .collect()
    };
    let attachment_images = unsafe {
        crate::ffi::chain_find::<vk::FramebufferAttachmentsCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::FRAMEBUFFER_ATTACHMENTS_CREATE_INFO.as_raw(),
        )
    }
    .map(|pointer| {
        let attachments = unsafe { &*pointer };
        if attachments.p_attachment_image_infos.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    attachments.p_attachment_image_infos,
                    attachments.attachment_image_info_count as usize,
                )
            }
            .iter()
            .enumerate()
            .map(|(index, image)| {
                let view_formats: Vec<u32> = if image.p_view_formats.is_null() {
                    Vec::new()
                } else {
                    unsafe {
                        std::slice::from_raw_parts(
                            image.p_view_formats,
                            image.view_format_count as usize,
                        )
                    }
                    .iter()
                    .map(|format| format.as_raw() as u32)
                    .collect()
                };
                FramebufferAttachmentImage {
                    usage: patched_usages
                        .and_then(|usages| usages.get(index))
                        .copied()
                        .unwrap_or(image.usage.as_raw()),
                    extent: [image.width, image.height],
                    layers: image.layer_count,
                    view_formats,
                }
            })
            .collect()
        }
    })
    .unwrap_or_default();
    Framebuffer {
        flags: info.flags.as_raw(),
        render_pass: crate::state::object_id_of(
            ObjectKind::RenderPass,
            info.render_pass.as_raw() as usize,
        ),
        attachments,
        attachment_images,
        extent: [info.width, info.height],
        layers: info.layers,
    }
}

pub fn descriptor_set_layout(info: &vk::DescriptorSetLayoutCreateInfo<'_>) -> DescriptorSetLayout {
    let binding_flags: Vec<u32> = unsafe {
        crate::ffi::chain_find::<vk::DescriptorSetLayoutBindingFlagsCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO.as_raw(),
        )
    }
    .map(|pointer| {
        let flags = unsafe { &*pointer };
        if flags.p_binding_flags.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(flags.p_binding_flags, flags.binding_count as usize)
            }
            .iter()
            .map(|flag| flag.as_raw())
            .collect()
        }
    })
    .unwrap_or_default();
    let mutable_types = unsafe {
        crate::ffi::chain_find::<vk::MutableDescriptorTypeCreateInfoEXT<'_>>(
            info.p_next,
            vk::StructureType::MUTABLE_DESCRIPTOR_TYPE_CREATE_INFO_EXT.as_raw(),
        )
    }
    .map(|pointer| {
        let mutable = unsafe { &*pointer };
        if mutable.p_mutable_descriptor_type_lists.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    mutable.p_mutable_descriptor_type_lists,
                    mutable.mutable_descriptor_type_list_count as usize,
                )
            }
            .iter()
            .map(|list| {
                if list.p_descriptor_types.is_null() {
                    Vec::new()
                } else {
                    unsafe {
                        std::slice::from_raw_parts(
                            list.p_descriptor_types,
                            list.descriptor_type_count as usize,
                        )
                    }
                    .iter()
                    .map(|value| value.as_raw() as u32)
                    .collect()
                }
            })
            .collect()
        }
    })
    .unwrap_or_default();
    let bindings = if info.p_bindings.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_bindings, info.binding_count as usize) }
            .iter()
            .enumerate()
            .map(|(index, binding)| DescriptorBinding {
                binding: binding.binding,
                descriptor_type: binding.descriptor_type.as_raw() as u32,
                count: binding.descriptor_count,
                stages: binding.stage_flags.as_raw(),
                flags: binding_flags.get(index).copied().unwrap_or(0),
                immutable_samplers: immutable_samplers(binding),
                mutable_types: mutable_types.get(index).cloned().unwrap_or_default(),
            })
            .collect()
    };
    DescriptorSetLayout {
        flags: info.flags.as_raw(),
        bindings,
        descriptor_buffer: None,
    }
}

fn immutable_samplers(binding: &vk::DescriptorSetLayoutBinding<'_>) -> Vec<ObjectId> {
    if binding.p_immutable_samplers.is_null() || binding.descriptor_count == 0 {
        return Vec::new();
    }
    unsafe {
        std::slice::from_raw_parts(
            binding.p_immutable_samplers,
            binding.descriptor_count as usize,
        )
    }
    .iter()
    .map(|sampler| {
        if sampler.is_null() {
            ObjectId::NONE
        } else {
            crate::state::object_id_of(ObjectKind::Sampler, sampler.as_raw() as usize)
        }
    })
    .collect()
}

pub fn shader_object(info: &vk::ShaderCreateInfoEXT<'_>) -> ShaderObject {
    let set_layouts = if info.p_set_layouts.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_set_layouts, info.set_layout_count as usize) }
            .iter()
            .map(|layout| {
                crate::state::object_id_of(
                    ObjectKind::DescriptorSetLayout,
                    layout.as_raw() as usize,
                )
            })
            .collect()
    };
    let push_constants = if info.p_push_constant_ranges.is_null() {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_push_constant_ranges,
                info.push_constant_range_count as usize,
            )
        }
        .iter()
        .map(|range| PushConstantRange {
            stages: range.stage_flags.as_raw(),
            offset: range.offset,
            size: range.size,
        })
        .collect()
    };
    let code = if info.p_code.is_null() || info.code_size == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_code.cast::<u8>(), info.code_size) }.to_vec()
    };
    ShaderObject {
        flags: info.flags.as_raw(),
        stage: info.stage.as_raw(),
        next_stage: info.next_stage.as_raw(),
        code_type: info.code_type.as_raw() as u32,
        code,
        entry_point: c_string(info.p_name),
        set_layouts,
        push_constants,
        specialization: specialization(info.p_specialization_info),
        required_subgroup_size: required_subgroup_size(info.p_next),
    }
}

fn required_subgroup_size(chain: *const std::ffi::c_void) -> Option<u32> {
    let info = unsafe {
        crate::ffi::chain_find::<vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'_>>(
            chain,
            vk::StructureType::SHADER_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT.as_raw(),
        )
    }?;
    let size = unsafe { &*info }.required_subgroup_size;
    (size != 0).then_some(size)
}

pub fn pipeline_layout(info: &vk::PipelineLayoutCreateInfo<'_>) -> PipelineLayout {
    let set_layouts = if info.p_set_layouts.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_set_layouts, info.set_layout_count as usize) }
            .iter()
            .map(|layout| {
                crate::state::object_id_of(
                    ObjectKind::DescriptorSetLayout,
                    layout.as_raw() as usize,
                )
            })
            .collect()
    };
    let push_constants = if info.p_push_constant_ranges.is_null() {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_push_constant_ranges,
                info.push_constant_range_count as usize,
            )
        }
        .iter()
        .map(|range| lampas_model::vulkan::PushConstantRange {
            stages: range.stage_flags.as_raw(),
            offset: range.offset,
            size: range.size,
        })
        .collect()
    };
    PipelineLayout {
        set_layouts,
        push_constants,
    }
}

pub fn graphics_pipeline(info: &vk::GraphicsPipelineCreateInfo<'_>) -> GraphicsPipeline {
    let stages = if info.p_stages.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_stages, info.stage_count as usize) }
            .iter()
            .map(|stage| PipelineStage {
                stage: stage.stage.as_raw(),
                module: crate::state::object_id_of(
                    ObjectKind::Shader,
                    stage.module.as_raw() as usize,
                ),
                entry_point: c_string(stage.p_name),
                specialization: specialization(stage.p_specialization_info),
            })
            .collect()
    };
    let (vertex_bindings, vertex_attributes) = vertex_input(info);
    let (topology, primitive_restart) = input_assembly(info);
    unmodeled_chain(
        "vkCreateGraphicsPipelines",
        info.p_next,
        &[
            vk::StructureType::PIPELINE_RENDERING_CREATE_INFO.as_raw(),
            vk::StructureType::GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT.as_raw(),
            vk::StructureType::PIPELINE_LIBRARY_CREATE_INFO_KHR.as_raw(),
            vk::StructureType::PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR.as_raw(),
            vk::StructureType::PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT.as_raw(),
            vk::StructureType::PIPELINE_CREATION_FEEDBACK_CREATE_INFO.as_raw(),
            vk::StructureType::PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT.as_raw(),
            vk::StructureType::PIPELINE_VIEWPORT_EXCLUSIVE_SCISSOR_STATE_CREATE_INFO_NV.as_raw(),
            vk::StructureType::PIPELINE_VIEWPORT_W_SCALING_STATE_CREATE_INFO_NV.as_raw(),
            vk::StructureType::PIPELINE_VIEWPORT_COARSE_SAMPLE_ORDER_STATE_CREATE_INFO_NV.as_raw(),
            vk::StructureType::PIPELINE_COVERAGE_MODULATION_STATE_CREATE_INFO_NV.as_raw(),
            vk::StructureType::PIPELINE_COVERAGE_REDUCTION_STATE_CREATE_INFO_NV.as_raw(),
        ],
    );
    if let Some(rasterization) = unsafe { info.p_rasterization_state.as_ref() } {
        unmodeled_chain(
            "VkPipelineRasterizationStateCreateInfo",
            rasterization.p_next,
            &[
                vk::StructureType::PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT
                    .as_raw(),
                vk::StructureType::PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR.as_raw(),
                vk::StructureType::PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT.as_raw(),
                vk::StructureType::PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT
                    .as_raw(),
            ],
        );
    }
    let patch_control_points = tessellation_patch_control_points(info);
    let viewports = viewport_state(info);
    let scissors = scissor_state(info);
    let rasterization = rasterization_state(info);
    let multisample = multisample_state(info);
    let depth_stencil = depth_stencil_state(info);
    let color_blend = color_blend_state(info);
    let libraries = pipeline_libraries(info);
    let dynamic_states = effective_dynamic_states(dynamic_states(info), &libraries);
    let (
        rendering_color_formats,
        rendering_depth_format,
        rendering_stencil_format,
        rendering_view_mask,
    ) = rendering_formats(info);
    let render_pass = if info.render_pass.as_raw() == 0 {
        None
    } else {
        Some(crate::state::object_id_of(
            ObjectKind::RenderPass,
            info.render_pass.as_raw() as usize,
        ))
    };
    let fragment_shading_rate = unsafe {
        crate::ffi::chain_find::<vk::PipelineFragmentShadingRateStateCreateInfoKHR<'_>>(
            info.p_next,
            vk::StructureType::PIPELINE_FRAGMENT_SHADING_RATE_STATE_CREATE_INFO_KHR.as_raw(),
        )
    }
    .map(|pointer| {
        let rate = unsafe { &*pointer };
        FragmentShadingRate {
            extent: [rate.fragment_size.width, rate.fragment_size.height],
            combiner_ops: [
                rate.combiner_ops[0].as_raw() as u32,
                rate.combiner_ops[1].as_raw() as u32,
            ],
        }
    });
    let sample_locations = {
        let multisample_next = unsafe { info.p_multisample_state.as_ref() }
            .map(|state| state.p_next)
            .unwrap_or(std::ptr::null());
        let pointer = unsafe {
            crate::ffi::chain_find::<vk::PipelineSampleLocationsStateCreateInfoEXT<'_>>(
                info.p_next,
                vk::StructureType::PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT.as_raw(),
            )
        }
        .or_else(|| unsafe {
            crate::ffi::chain_find::<vk::PipelineSampleLocationsStateCreateInfoEXT<'_>>(
                multisample_next,
                vk::StructureType::PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT.as_raw(),
            )
        });
        pointer.map(|pointer| {
            let state_info = unsafe { &*pointer };
            let locations = if state_info
                .sample_locations_info
                .p_sample_locations
                .is_null()
            {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        state_info.sample_locations_info.p_sample_locations,
                        state_info.sample_locations_info.sample_locations_count as usize,
                    )
                }
                .iter()
                .map(|location| lampas_model::vulkan::SampleLocation {
                    x: location.x,
                    y: location.y,
                })
                .collect()
            };
            lampas_model::vulkan::PipelineSampleLocations {
                enable: state_info.sample_locations_enable != 0,
                samples: state_info
                    .sample_locations_info
                    .sample_locations_per_pixel
                    .as_raw(),
                grid: [
                    state_info
                        .sample_locations_info
                        .sample_location_grid_size
                        .width,
                    state_info
                        .sample_locations_info
                        .sample_location_grid_size
                        .height,
                ],
                locations,
            }
        })
    };
    let discard_rectangles = unsafe {
        crate::ffi::chain_find::<vk::PipelineDiscardRectangleStateCreateInfoEXT<'_>>(
            info.p_next,
            vk::StructureType::PIPELINE_DISCARD_RECTANGLE_STATE_CREATE_INFO_EXT.as_raw(),
        )
    }
    .map(|pointer| {
        let state_info = unsafe { &*pointer };
        lampas_model::vulkan::PipelineDiscardRectangles {
            mode: state_info.discard_rectangle_mode.as_raw() as u32,
            rectangles: if state_info.p_discard_rectangles.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        state_info.p_discard_rectangles,
                        state_info.discard_rectangle_count as usize,
                    )
                }
                .iter()
                .map(|rectangle| lampas_model::vulkan::Rect {
                    offset: [rectangle.offset.x, rectangle.offset.y],
                    extent: [rectangle.extent.width, rectangle.extent.height],
                })
                .collect()
            },
        }
    });
    let viewport_next = unsafe { info.p_viewport_state.as_ref() }
        .map(|state| state.p_next)
        .unwrap_or(std::ptr::null());
    let multisample_next = unsafe { info.p_multisample_state.as_ref() }
        .map(|state| state.p_next)
        .unwrap_or(std::ptr::null());
    let viewport_w_scaling = unsafe {
        crate::ffi::chain_find::<vk::PipelineViewportWScalingStateCreateInfoNV<'_>>(
            viewport_next,
            vk::StructureType::PIPELINE_VIEWPORT_W_SCALING_STATE_CREATE_INFO_NV.as_raw(),
        )
        .or_else(|| {
            crate::ffi::chain_find::<vk::PipelineViewportWScalingStateCreateInfoNV<'_>>(
                info.p_next,
                vk::StructureType::PIPELINE_VIEWPORT_W_SCALING_STATE_CREATE_INFO_NV.as_raw(),
            )
        })
    }
    .map(|pointer| {
        let state_info = unsafe { &*pointer };
        lampas_model::vulkan::PipelineViewportWScaling {
            enable: state_info.viewport_w_scaling_enable != 0,
            scalings: if state_info.p_viewport_w_scalings.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        state_info.p_viewport_w_scalings,
                        state_info.viewport_count as usize,
                    )
                }
                .iter()
                .map(|scaling| lampas_model::vulkan::ViewportWScaling {
                    xcoeff: scaling.xcoeff,
                    ycoeff: scaling.ycoeff,
                })
                .collect()
            },
        }
    });
    let coarse_sample_order = unsafe {
        crate::ffi::chain_find::<vk::PipelineViewportCoarseSampleOrderStateCreateInfoNV<'_>>(
            viewport_next,
            vk::StructureType::PIPELINE_VIEWPORT_COARSE_SAMPLE_ORDER_STATE_CREATE_INFO_NV.as_raw(),
        )
        .or_else(|| {
            crate::ffi::chain_find::<vk::PipelineViewportCoarseSampleOrderStateCreateInfoNV<'_>>(
                info.p_next,
                vk::StructureType::PIPELINE_VIEWPORT_COARSE_SAMPLE_ORDER_STATE_CREATE_INFO_NV
                    .as_raw(),
            )
        })
    }
    .map(|pointer| {
        let state_info = unsafe { &*pointer };
        lampas_model::vulkan::PipelineCoarseSampleOrder {
            order_type: state_info.sample_order_type.as_raw() as u32,
            customs: if state_info.p_custom_sample_orders.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        state_info.p_custom_sample_orders,
                        state_info.custom_sample_order_count as usize,
                    )
                }
                .iter()
                .map(|custom| lampas_model::vulkan::CoarseSampleOrder {
                    shading_rate: custom.shading_rate.as_raw() as u32,
                    sample_count: custom.sample_count,
                    locations: if custom.p_sample_locations.is_null() {
                        Vec::new()
                    } else {
                        unsafe {
                            std::slice::from_raw_parts(
                                custom.p_sample_locations,
                                custom.sample_location_count as usize,
                            )
                        }
                        .iter()
                        .map(|location| lampas_model::vulkan::CoarseSampleLocation {
                            pixel_x: location.pixel_x,
                            pixel_y: location.pixel_y,
                            sample: location.sample,
                        })
                        .collect()
                    },
                })
                .collect()
            },
        }
    });
    let coverage_modulation = unsafe {
        crate::ffi::chain_find::<vk::PipelineCoverageModulationStateCreateInfoNV<'_>>(
            multisample_next,
            vk::StructureType::PIPELINE_COVERAGE_MODULATION_STATE_CREATE_INFO_NV.as_raw(),
        )
        .or_else(|| {
            crate::ffi::chain_find::<vk::PipelineCoverageModulationStateCreateInfoNV<'_>>(
                info.p_next,
                vk::StructureType::PIPELINE_COVERAGE_MODULATION_STATE_CREATE_INFO_NV.as_raw(),
            )
        })
    };
    let coverage_reduction = unsafe {
        crate::ffi::chain_find::<vk::PipelineCoverageReductionStateCreateInfoNV<'_>>(
            multisample_next,
            vk::StructureType::PIPELINE_COVERAGE_REDUCTION_STATE_CREATE_INFO_NV.as_raw(),
        )
        .or_else(|| {
            crate::ffi::chain_find::<vk::PipelineCoverageReductionStateCreateInfoNV<'_>>(
                info.p_next,
                vk::StructureType::PIPELINE_COVERAGE_REDUCTION_STATE_CREATE_INFO_NV.as_raw(),
            )
        })
    };
    let coverage = if coverage_modulation.is_none() && coverage_reduction.is_none() {
        None
    } else {
        let modulation = coverage_modulation.map(|pointer| {
            let state_info = unsafe { &*pointer };
            (
                state_info.coverage_modulation_mode.as_raw() as u32,
                state_info.coverage_modulation_table_enable != 0,
                if state_info.p_coverage_modulation_table.is_null() {
                    Vec::new()
                } else {
                    unsafe {
                        std::slice::from_raw_parts(
                            state_info.p_coverage_modulation_table,
                            state_info.coverage_modulation_table_count as usize,
                        )
                    }
                    .to_vec()
                },
            )
        });
        let reduction = coverage_reduction
            .map(|pointer| unsafe { &*pointer }.coverage_reduction_mode.as_raw() as u32);
        Some(lampas_model::vulkan::PipelineCoverage {
            modulation_mode: modulation.as_ref().map_or(0, |entry| entry.0),
            modulation_table_enable: modulation.as_ref().is_some_and(|entry| entry.1),
            modulation_table: modulation.map(|entry| entry.2).unwrap_or_default(),
            reduction_mode: reduction.unwrap_or(0),
        })
    };
    GraphicsPipeline {
        layout: crate::state::object_id_of(
            ObjectKind::PipelineLayout,
            info.layout.as_raw() as usize,
        ),
        stages,
        render_pass,
        subpass: info.subpass,
        rendering_color_formats,
        rendering_depth_format,
        rendering_stencil_format,
        topology,
        primitive_restart,
        patch_control_points,
        viewports,
        scissors,
        polygon_mode: rasterization.polygon_mode,
        cull_mode: rasterization.cull_mode,
        front_face: rasterization.front_face,
        line_width: rasterization.line_width,
        depth_bias: rasterization.depth_bias,
        depth_bias_enable: rasterization.depth_bias_enable,
        rasterizer_discard: rasterization.rasterizer_discard,
        depth_clamp: rasterization.depth_clamp,
        samples: multisample.samples,
        sample_shading: multisample.sample_shading,
        min_sample_shading: multisample.min_sample_shading,
        sample_mask: multisample.sample_mask,
        alpha_to_coverage: multisample.alpha_to_coverage,
        alpha_to_one: multisample.alpha_to_one,
        depth_test: depth_stencil.depth_test,
        depth_write: depth_stencil.depth_write,
        depth_compare: depth_stencil.depth_compare,
        depth_bounds_test: depth_stencil.depth_bounds_test,
        depth_bounds: depth_stencil.depth_bounds,
        stencil_test: depth_stencil.stencil_test,
        stencil_front: depth_stencil.front,
        stencil_back: depth_stencil.back,
        logic_op: color_blend.logic_op,
        logic_op_enable: color_blend.logic_op_enable,
        blend_constants: color_blend.blend_constants,
        color_attachments: color_blend.attachments,
        dynamic_states,
        vertex_bindings,
        vertex_attributes,
        rendering_view_mask,
        provoking_vertex_mode: rasterization.provoking_vertex_mode,
        line_rasterization_mode: rasterization.line_rasterization_mode,
        line_stipple_enable: rasterization.line_stipple_enable,
        line_stipple_factor: rasterization.line_stipple_factor,
        line_stipple_pattern: rasterization.line_stipple_pattern,
        flags: info.flags.as_raw(),
        library_flags: library_flags(info),
        states: pipeline_states(info),
        libraries,
        depth_clip_enable: rasterization.depth_clip_enable,
        conservative: rasterization.conservative,
        fragment_shading_rate,
        sample_locations,
        discard_rectangles,
        viewport_w_scaling,
        coarse_sample_order,
        coverage,
    }
}

fn library_flags(info: &vk::GraphicsPipelineCreateInfo<'_>) -> u32 {
    unsafe {
        crate::ffi::chain_find::<vk::GraphicsPipelineLibraryCreateInfoEXT<'_>>(
            info.p_next,
            vk::StructureType::GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT.as_raw(),
        )
    }
    .map(|pointer| unsafe { (*pointer).flags.as_raw() })
    .unwrap_or(0)
}

fn pipeline_libraries(info: &vk::GraphicsPipelineCreateInfo<'_>) -> Vec<ObjectId> {
    let Some(library) = (unsafe {
        crate::ffi::chain_find::<vk::PipelineLibraryCreateInfoKHR<'_>>(
            info.p_next,
            vk::StructureType::PIPELINE_LIBRARY_CREATE_INFO_KHR.as_raw(),
        )
    }) else {
        return Vec::new();
    };
    let library = unsafe { &*library };
    if library.p_libraries.is_null() || library.library_count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(library.p_libraries, library.library_count as usize) }
        .iter()
        .map(|handle| {
            crate::state::object_id_of(ObjectKind::GraphicsPipeline, handle.as_raw() as usize)
        })
        .collect()
}

fn effective_dynamic_states(own: Vec<u32>, libraries: &[ObjectId]) -> Vec<u32> {
    let mut states = own;
    for library in libraries {
        let Some(Object::GraphicsPipeline(library)) = crate::state::tables()
            .pending_read()
            .get(library)
            .map(|entry| entry.object.clone())
        else {
            continue;
        };
        for state in &library.dynamic_states {
            if !states.contains(state) {
                states.push(*state);
            }
        }
    }
    states.sort_unstable();
    states.dedup();
    states
}

fn pipeline_states(info: &vk::GraphicsPipelineCreateInfo<'_>) -> u32 {
    let supply = [
        (
            pipeline_state::VERTEX_INPUT,
            !info.p_vertex_input_state.is_null(),
        ),
        (
            pipeline_state::INPUT_ASSEMBLY,
            !info.p_input_assembly_state.is_null(),
        ),
        (
            pipeline_state::TESSELLATION,
            !info.p_tessellation_state.is_null(),
        ),
        (pipeline_state::VIEWPORT, !info.p_viewport_state.is_null()),
        (
            pipeline_state::RASTERIZATION,
            !info.p_rasterization_state.is_null(),
        ),
        (
            pipeline_state::MULTISAMPLE,
            !info.p_multisample_state.is_null(),
        ),
        (
            pipeline_state::DEPTH_STENCIL,
            !info.p_depth_stencil_state.is_null(),
        ),
        (
            pipeline_state::COLOR_BLEND,
            !info.p_color_blend_state.is_null(),
        ),
        (pipeline_state::DYNAMIC, !info.p_dynamic_state.is_null()),
        (
            pipeline_state::RENDERING,
            unsafe {
                crate::ffi::chain_find::<vk::PipelineRenderingCreateInfo<'_>>(
                    info.p_next,
                    vk::StructureType::PIPELINE_RENDERING_CREATE_INFO.as_raw(),
                )
            }
            .is_some(),
        ),
    ];
    supply
        .into_iter()
        .filter(|(_, present)| *present)
        .fold(0, |states, (state, _)| states | state)
}

fn vertex_input(
    info: &vk::GraphicsPipelineCreateInfo<'_>,
) -> (Vec<VertexBinding>, Vec<VertexAttribute>) {
    let Some(state) = (unsafe { info.p_vertex_input_state.as_ref() }) else {
        return (Vec::new(), Vec::new());
    };
    let divisors: Vec<vk::VertexInputBindingDivisorDescriptionKHR> = unsafe {
        crate::ffi::chain_find::<vk::PipelineVertexInputDivisorStateCreateInfoKHR<'_>>(
            state.p_next,
            vk::StructureType::PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_KHR.as_raw(),
        )
    }
    .map(|pointer| unsafe { *pointer })
    .filter(|divisor| !divisor.p_vertex_binding_divisors.is_null())
    .map(|divisor| unsafe {
        std::slice::from_raw_parts(
            divisor.p_vertex_binding_divisors,
            divisor.vertex_binding_divisor_count as usize,
        )
        .to_vec()
    })
    .unwrap_or_default();
    let bindings = if state.p_vertex_binding_descriptions.is_null() {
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
            divisor: divisors
                .iter()
                .find(|divisor| divisor.binding == binding.binding)
                .map(|divisor| divisor.divisor)
                .unwrap_or(1),
        })
        .collect()
    };
    let attributes = if state.p_vertex_attribute_descriptions.is_null() {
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
    };
    (bindings, attributes)
}

fn input_assembly(info: &vk::GraphicsPipelineCreateInfo<'_>) -> (u32, bool) {
    let Some(state) = (unsafe { info.p_input_assembly_state.as_ref() }) else {
        return (vk::PrimitiveTopology::TRIANGLE_LIST.as_raw() as u32, false);
    };
    (
        state.topology.as_raw() as u32,
        state.primitive_restart_enable != 0,
    )
}

fn tessellation_patch_control_points(info: &vk::GraphicsPipelineCreateInfo<'_>) -> u32 {
    let Some(state) = (unsafe { info.p_tessellation_state.as_ref() }) else {
        return 0;
    };
    state.patch_control_points
}

fn viewport_state(info: &vk::GraphicsPipelineCreateInfo<'_>) -> Vec<Viewport> {
    let Some(state) = (unsafe { info.p_viewport_state.as_ref() }) else {
        return Vec::new();
    };
    if state.p_viewports.is_null() || state.viewport_count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(state.p_viewports, state.viewport_count as usize) }
        .iter()
        .map(|viewport| Viewport {
            x: viewport.x,
            y: viewport.y,
            width: viewport.width,
            height: viewport.height,
            min_depth: viewport.min_depth,
            max_depth: viewport.max_depth,
        })
        .collect()
}

fn scissor_state(info: &vk::GraphicsPipelineCreateInfo<'_>) -> Vec<Rect> {
    let Some(state) = (unsafe { info.p_viewport_state.as_ref() }) else {
        return Vec::new();
    };
    if state.p_scissors.is_null() || state.scissor_count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(state.p_scissors, state.scissor_count as usize) }
        .iter()
        .map(|scissor| Rect {
            offset: [scissor.offset.x, scissor.offset.y],
            extent: [scissor.extent.width, scissor.extent.height],
        })
        .collect()
}

struct RasterizationState {
    polygon_mode: u32,
    cull_mode: u32,
    front_face: u32,
    line_width: f32,
    depth_bias: [f32; 3],
    depth_bias_enable: bool,
    rasterizer_discard: bool,
    depth_clamp: bool,
    provoking_vertex_mode: u32,
    line_rasterization_mode: u32,
    line_stipple_enable: bool,
    line_stipple_factor: u32,
    line_stipple_pattern: u32,
    depth_clip_enable: Option<bool>,
    conservative: Option<ConservativeRasterization>,
}

fn rasterization_state(info: &vk::GraphicsPipelineCreateInfo<'_>) -> RasterizationState {
    let Some(state) = (unsafe { info.p_rasterization_state.as_ref() }) else {
        return RasterizationState {
            polygon_mode: vk::PolygonMode::FILL.as_raw() as u32,
            cull_mode: 0,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE.as_raw() as u32,
            line_width: 1.0,
            depth_bias: [0.0; 3],
            depth_bias_enable: false,
            rasterizer_discard: false,
            depth_clamp: false,
            provoking_vertex_mode: 0,
            line_rasterization_mode: 0,
            line_stipple_enable: false,
            line_stipple_factor: 1,
            line_stipple_pattern: 0,
            depth_clip_enable: None,
            conservative: None,
        };
    };
    let provoking_vertex_mode = unsafe {
        crate::ffi::chain_find::<vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT<'_>>(
            state.p_next,
            vk::StructureType::PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT
                .as_raw(),
        )
    }
    .map(|pointer| unsafe { *pointer }.provoking_vertex_mode.as_raw() as u32)
    .unwrap_or(0);
    let line = unsafe {
        crate::ffi::chain_find::<vk::PipelineRasterizationLineStateCreateInfoKHR<'_>>(
            state.p_next,
            vk::StructureType::PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR.as_raw(),
        )
    }
    .map(|pointer| unsafe { *pointer });
    let depth_clip_enable = unsafe {
        crate::ffi::chain_find::<vk::PipelineRasterizationDepthClipStateCreateInfoEXT<'_>>(
            state.p_next,
            vk::StructureType::PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT.as_raw(),
        )
    }
    .map(|pointer| unsafe { *pointer }.depth_clip_enable != 0);
    let conservative = unsafe {
        crate::ffi::chain_find::<vk::PipelineRasterizationConservativeStateCreateInfoEXT<'_>>(
            state.p_next,
            vk::StructureType::PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT.as_raw(),
        )
    }
    .map(|pointer| {
        let conservative = unsafe { &*pointer };
        ConservativeRasterization {
            mode: conservative.conservative_rasterization_mode.as_raw() as u32,
            overestimation: conservative.extra_primitive_overestimation_size,
        }
    });
    RasterizationState {
        polygon_mode: state.polygon_mode.as_raw() as u32,
        cull_mode: state.cull_mode.as_raw(),
        front_face: state.front_face.as_raw() as u32,
        line_width: state.line_width,
        depth_bias: [
            state.depth_bias_constant_factor,
            state.depth_bias_clamp,
            state.depth_bias_slope_factor,
        ],
        depth_bias_enable: state.depth_bias_enable != 0,
        rasterizer_discard: state.rasterizer_discard_enable != 0,
        depth_clamp: state.depth_clamp_enable != 0,
        provoking_vertex_mode,
        depth_clip_enable,
        conservative,
        line_rasterization_mode: line
            .map(|line| line.line_rasterization_mode.as_raw() as u32)
            .unwrap_or(0),
        line_stipple_enable: line.is_some_and(|line| line.stippled_line_enable != 0),
        line_stipple_factor: line.map(|line| line.line_stipple_factor).unwrap_or(1),
        line_stipple_pattern: line
            .map(|line| u32::from(line.line_stipple_pattern))
            .unwrap_or(0),
    }
}

struct MultisampleState {
    samples: u32,
    sample_shading: bool,
    min_sample_shading: f32,
    sample_mask: [u32; 2],
    alpha_to_coverage: bool,
    alpha_to_one: bool,
}

fn multisample_state(info: &vk::GraphicsPipelineCreateInfo<'_>) -> MultisampleState {
    let Some(state) = (unsafe { info.p_multisample_state.as_ref() }) else {
        return MultisampleState {
            samples: vk::SampleCountFlags::TYPE_1.as_raw(),
            sample_shading: false,
            min_sample_shading: 0.0,
            sample_mask: [u32::MAX; 2],
            alpha_to_coverage: false,
            alpha_to_one: false,
        };
    };
    MultisampleState {
        samples: state.rasterization_samples.as_raw(),
        sample_shading: state.sample_shading_enable != 0,
        min_sample_shading: state.min_sample_shading,
        sample_mask: if state.p_sample_mask.is_null() {
            [u32::MAX; 2]
        } else {
            let words = state.rasterization_samples.as_raw().div_ceil(32);
            unsafe {
                [
                    *state.p_sample_mask,
                    if words > 1 {
                        *state.p_sample_mask.add(1)
                    } else {
                        u32::MAX
                    },
                ]
            }
        },
        alpha_to_coverage: state.alpha_to_coverage_enable != 0,
        alpha_to_one: state.alpha_to_one_enable != 0,
    }
}

struct DepthStencilState {
    depth_test: bool,
    depth_write: bool,
    depth_compare: u32,
    depth_bounds_test: bool,
    depth_bounds: [f32; 2],
    stencil_test: bool,
    front: StencilOpState,
    back: StencilOpState,
}

fn depth_stencil_state(info: &vk::GraphicsPipelineCreateInfo<'_>) -> DepthStencilState {
    let Some(state) = (unsafe { info.p_depth_stencil_state.as_ref() }) else {
        return DepthStencilState {
            depth_test: false,
            depth_write: false,
            depth_compare: vk::CompareOp::ALWAYS.as_raw() as u32,
            depth_bounds_test: false,
            depth_bounds: [0.0, 0.0],
            stencil_test: false,
            front: StencilOpState::default(),
            back: StencilOpState::default(),
        };
    };
    DepthStencilState {
        depth_test: state.depth_test_enable != 0,
        depth_write: state.depth_write_enable != 0,
        depth_compare: state.depth_compare_op.as_raw() as u32,
        depth_bounds_test: state.depth_bounds_test_enable != 0,
        depth_bounds: [state.min_depth_bounds, state.max_depth_bounds],
        stencil_test: state.stencil_test_enable != 0,
        front: stencil_op_state(&state.front),
        back: stencil_op_state(&state.back),
    }
}

fn stencil_op_state(state: &vk::StencilOpState) -> StencilOpState {
    StencilOpState {
        fail_op: state.fail_op.as_raw() as u32,
        pass_op: state.pass_op.as_raw() as u32,
        depth_fail_op: state.depth_fail_op.as_raw() as u32,
        compare_op: state.compare_op.as_raw() as u32,
        compare_mask: state.compare_mask,
        write_mask: state.write_mask,
        reference: state.reference,
    }
}

struct ColorBlendState {
    logic_op: u32,
    logic_op_enable: bool,
    blend_constants: [f32; 4],
    attachments: Vec<ColorBlendAttachment>,
}

fn color_blend_state(info: &vk::GraphicsPipelineCreateInfo<'_>) -> ColorBlendState {
    let Some(state) = (unsafe { info.p_color_blend_state.as_ref() }) else {
        return ColorBlendState {
            logic_op: vk::LogicOp::CLEAR.as_raw() as u32,
            logic_op_enable: false,
            blend_constants: [0.0; 4],
            attachments: Vec::new(),
        };
    };
    let attachments = if state.p_attachments.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(state.p_attachments, state.attachment_count as usize) }
            .iter()
            .map(|attachment| ColorBlendAttachment {
                blend_enable: attachment.blend_enable != 0,
                source_color: attachment.src_color_blend_factor.as_raw() as u32,
                destination_color: attachment.dst_color_blend_factor.as_raw() as u32,
                color_op: attachment.color_blend_op.as_raw() as u32,
                source_alpha: attachment.src_alpha_blend_factor.as_raw() as u32,
                destination_alpha: attachment.dst_alpha_blend_factor.as_raw() as u32,
                alpha_op: attachment.alpha_blend_op.as_raw() as u32,
                write_mask: attachment.color_write_mask.as_raw(),
            })
            .collect()
    };
    ColorBlendState {
        logic_op: state.logic_op.as_raw() as u32,
        logic_op_enable: state.logic_op_enable != 0,
        blend_constants: state.blend_constants,
        attachments,
    }
}

fn dynamic_states(info: &vk::GraphicsPipelineCreateInfo<'_>) -> Vec<u32> {
    let Some(state) = (unsafe { info.p_dynamic_state.as_ref() }) else {
        return Vec::new();
    };
    if state.p_dynamic_states.is_null() {
        return Vec::new();
    }
    unsafe {
        std::slice::from_raw_parts(state.p_dynamic_states, state.dynamic_state_count as usize)
    }
    .iter()
    .map(|value| value.as_raw() as u32)
    .collect()
}

fn rendering_formats(info: &vk::GraphicsPipelineCreateInfo<'_>) -> (Vec<u32>, u32, u32, u32) {
    let pointer = unsafe {
        crate::ffi::chain_find::<vk::PipelineRenderingCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::PIPELINE_RENDERING_CREATE_INFO.as_raw(),
        )
    };
    let Some(pointer) = pointer else {
        return (Vec::new(), 0, 0, 0);
    };
    let state = unsafe { &*pointer };
    let formats = if state.p_color_attachment_formats.is_null() {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(
                state.p_color_attachment_formats,
                state.color_attachment_count as usize,
            )
        }
        .iter()
        .map(|format| format.as_raw() as u32)
        .collect()
    };
    (
        formats,
        state.depth_attachment_format.as_raw() as u32,
        state.stencil_attachment_format.as_raw() as u32,
        state.view_mask,
    )
}

pub fn acceleration_structure(
    info: &vk::AccelerationStructureCreateInfoKHR<'_>,
) -> AccelerationStructure {
    AccelerationStructure {
        kind: info.ty.as_raw() as u32,
        size: info.size,
        flags: info.create_flags.as_raw(),
        device_address: 0,
        backing: if info.buffer.is_null() {
            None
        } else {
            Some(crate::state::object_id_of(
                ObjectKind::Buffer,
                info.buffer.as_raw() as usize,
            ))
        },
        backing_offset: info.offset,
    }
}

pub fn ray_tracing_pipeline(info: &vk::RayTracingPipelineCreateInfoKHR<'_>) -> RayTracingPipeline {
    let stages = if info.p_stages.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_stages, info.stage_count as usize) }
            .iter()
            .map(|stage| PipelineStage {
                stage: stage.stage.as_raw(),
                module: crate::state::object_id_of(
                    ObjectKind::Shader,
                    stage.module.as_raw() as usize,
                ),
                entry_point: c_string(stage.p_name),
                specialization: specialization(stage.p_specialization_info),
            })
            .collect()
    };
    let groups = if info.p_groups.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_groups, info.group_count as usize) }
            .iter()
            .map(|group| ShaderGroup {
                kind: group.ty.as_raw() as u32,
                general: group.general_shader,
                closest_hit: group.closest_hit_shader,
                any_hit: group.any_hit_shader,
                intersection: group.intersection_shader,
            })
            .collect()
    };
    unmodeled_chain(
        "vkCreateRayTracingPipelinesKHR",
        info.p_next,
        &[
            vk::StructureType::PIPELINE_CREATION_FEEDBACK_CREATE_INFO.as_raw(),
            vk::StructureType::PIPELINE_DYNAMIC_STATE_CREATE_INFO.as_raw(),
        ],
    );
    let dynamic_states = unsafe {
        crate::ffi::chain_find::<vk::PipelineDynamicStateCreateInfo<'_>>(
            info.p_next,
            vk::StructureType::PIPELINE_DYNAMIC_STATE_CREATE_INFO.as_raw(),
        )
    }
    .map(|pointer| {
        let state = unsafe { &*pointer };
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
    })
    .unwrap_or_default();
    let libraries = unsafe { info.p_library_info.as_ref() }
        .filter(|library| !library.p_libraries.is_null() && library.library_count != 0)
        .map(|library| {
            unsafe {
                std::slice::from_raw_parts(library.p_libraries, library.library_count as usize)
            }
            .iter()
            .map(|handle| {
                crate::state::object_id_of(ObjectKind::RayTracingPipeline, handle.as_raw() as usize)
            })
            .collect()
        })
        .unwrap_or_default();
    RayTracingPipeline {
        layout: crate::state::object_id_of(
            ObjectKind::PipelineLayout,
            info.layout.as_raw() as usize,
        ),
        stages,
        groups,
        flags: info.flags.as_raw(),
        max_recursion_depth: info.max_pipeline_ray_recursion_depth,
        dynamic_states,
        libraries,
    }
}

pub fn compute_pipeline(info: &vk::ComputePipelineCreateInfo<'_>) -> ComputePipeline {
    ComputePipeline {
        layout: crate::state::object_id_of(
            ObjectKind::PipelineLayout,
            info.layout.as_raw() as usize,
        ),
        stage: PipelineStage {
            stage: info.stage.stage.as_raw(),
            module: crate::state::object_id_of(
                ObjectKind::Shader,
                info.stage.module.as_raw() as usize,
            ),
            entry_point: c_string(info.stage.p_name),
            specialization: specialization(info.stage.p_specialization_info),
        },
        flags: info.flags.as_raw(),
    }
}

fn specialization(info: *const vk::SpecializationInfo<'_>) -> Specialization {
    if info.is_null() {
        return Specialization::default();
    }
    let info = unsafe { &*info };
    let constants = if info.p_map_entries.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_map_entries, info.map_entry_count as usize) }
            .iter()
            .map(|entry| SpecializationConstant {
                id: entry.constant_id,
                offset: entry.offset,
                size: entry.size as u32,
            })
            .collect()
    };
    let data = if info.p_data.is_null() || info.data_size == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(info.p_data.cast::<u8>(), info.data_size) }.to_vec()
    };
    Specialization { constants, data }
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

pub fn device_queues(
    info: &vk::DeviceCreateInfo<'_>,
    physical_device: Option<&crate::state::PhysicalDeviceData>,
) -> Vec<DeviceQueue> {
    if info.p_queue_create_infos.is_null() {
        return Vec::new();
    }
    let queues = unsafe {
        std::slice::from_raw_parts(
            info.p_queue_create_infos,
            info.queue_create_info_count as usize,
        )
    };
    queues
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
            DeviceQueue {
                index: queue.queue_family_index,
                flags,
                priorities: queue_priorities(queue),
            }
        })
        .collect()
}

fn queue_priorities(queue: &vk::DeviceQueueCreateInfo<'_>) -> Vec<f32> {
    if queue.p_queue_priorities.is_null() || queue.queue_count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(queue.p_queue_priorities, queue.queue_count as usize) }
        .to_vec()
}

pub fn queue_family_properties(properties: &[vk::QueueFamilyProperties]) -> Vec<QueueFamilyInfo> {
    properties
        .iter()
        .enumerate()
        .map(|(index, property)| QueueFamilyInfo {
            index: index as u32,
            queue_count: property.queue_count,
            flags: property.queue_flags.as_raw(),
            timestamp_valid_bits: property.timestamp_valid_bits,
            min_image_transfer_granularity: [
                property.min_image_transfer_granularity.width,
                property.min_image_transfer_granularity.height,
                property.min_image_transfer_granularity.depth,
            ],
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

pub fn variable_descriptor_counts(info: &vk::DescriptorSetAllocateInfo<'_>) -> Vec<u32> {
    let Some(pointer) = (unsafe {
        crate::ffi::chain_find::<vk::DescriptorSetVariableDescriptorCountAllocateInfo<'_>>(
            info.p_next,
            vk::StructureType::DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO.as_raw(),
        )
    }) else {
        return Vec::new();
    };
    let counts = unsafe { &*pointer };
    if counts.p_descriptor_counts.is_null() || counts.descriptor_set_count == 0 {
        return Vec::new();
    }
    unsafe {
        std::slice::from_raw_parts(
            counts.p_descriptor_counts,
            counts.descriptor_set_count as usize,
        )
    }
    .to_vec()
}
