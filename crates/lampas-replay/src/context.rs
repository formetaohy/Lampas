use std::collections::BTreeMap;
use std::ffi::CStr;

use ash::vk;
use lampas_frame::Capture;

use crate::device::{Profile, REPLAY_API_VERSION};
use crate::error::{Error, check};

pub fn image_layout(raw: u32) -> vk::ImageLayout {
    match vk::ImageLayout::from_raw(raw as i32) {
        vk::ImageLayout::PRESENT_SRC_KHR | vk::ImageLayout::SHARED_PRESENT_KHR => {
            vk::ImageLayout::GENERAL
        }
        layout => layout,
    }
}

pub struct OptionalCommands {
    pub set_logic_op: Option<FnCmdSetLogicOp>,
    pub set_color_write_enable: Option<FnCmdSetColorWriteEnable>,
    pub bind_index_buffer2: Option<FnCmdBindIndexBuffer2>,
    pub set_depth_bias2: Option<FnCmdSetDepthBias2>,
    pub set_alpha_to_coverage_enable: Option<FnCmdSetBool>,
    pub set_alpha_to_one_enable: Option<FnCmdSetBool>,
    pub set_line_stipple_enable: Option<FnCmdSetBool>,
    pub set_color_blend_enable: Option<FnCmdSetColorBlendEnable>,
    pub set_color_blend_equation: Option<FnCmdSetColorBlendEquation>,
    pub set_logic_op_enable: Option<FnCmdSetBool>,
    pub set_patch_control_points: Option<FnCmdSetUint>,
    pub set_tessellation_domain_origin: Option<FnCmdSetTessellationDomainOrigin>,
    pub set_depth_clip_enable: Option<FnCmdSetBool>,
    pub set_depth_clip_negative_one_to_one: Option<FnCmdSetBool>,
    pub set_line_stipple: Option<FnCmdSetLineStipple>,
    pub push_descriptor_set: Option<FnCmdPushDescriptorSet>,
    pub begin_query_indexed: Option<FnCmdBeginQueryIndexed>,
    pub end_query_indexed: Option<FnCmdEndQueryIndexed>,
    pub set_viewport_with_count: Option<FnCmdSetViewportWithCount>,
    pub set_scissor_with_count: Option<FnCmdSetScissorWithCount>,
    pub begin_conditional_rendering: Option<FnCmdBeginConditionalRendering>,
    pub end_conditional_rendering: Option<FnCmdEndConditionalRendering>,
    pub draw_multi: Option<FnCmdDrawMulti>,
    pub draw_multi_indexed: Option<FnCmdDrawMultiIndexed>,
    pub write_buffer_marker: Option<FnCmdWriteBufferMarker>,
    pub set_polygon_mode: Option<FnCmdSetPolygonMode>,
    pub set_rasterization_samples: Option<FnCmdSetRasterizationSamples>,
    pub set_sample_mask: Option<FnCmdSetSampleMask>,
    pub set_color_write_mask: Option<FnCmdSetColorWriteMask>,
    pub set_vertex_input: Option<FnCmdSetVertexInput>,
    pub set_provoking_vertex_mode: Option<FnCmdSetProvokingVertexMode>,
    pub set_line_rasterization_mode: Option<FnCmdSetLineRasterizationMode>,
    pub set_sample_locations: Option<FnCmdSetSampleLocations>,
    pub set_rendering_attachment_locations: Option<FnCmdSetRenderingAttachmentLocations>,
    pub set_rendering_input_attachment_indices: Option<FnCmdSetRenderingInputAttachmentIndices>,
    pub set_depth_clamp_enable: Option<FnCmdSetBool>,
    pub set_rasterization_stream: Option<FnCmdSetUint>,
    pub set_conservative_rasterization_mode: Option<FnCmdSetConservativeRasterizationMode>,
    pub set_extra_primitive_overestimation_size: Option<FnCmdSetExtraPrimitiveOverestimationSize>,
    pub set_sample_locations_enable: Option<FnCmdSetBool>,
    pub set_color_blend_advanced: Option<FnCmdSetColorBlendAdvanced>,
    pub set_fragment_shading_rate: Option<FnCmdSetFragmentShadingRate>,
    pub set_discard_rectangle: Option<FnCmdSetRectRange>,
    pub set_discard_rectangle_enable: Option<FnCmdSetBool>,
    pub set_discard_rectangle_mode: Option<FnCmdSetDiscardRectangleMode>,
    pub set_exclusive_scissor: Option<FnCmdSetRectRange>,
    pub set_exclusive_scissor_enable: Option<FnCmdSetExclusiveScissorEnable>,
    pub set_viewport_w_scaling: Option<FnCmdSetViewportWScaling>,
    pub set_viewport_w_scaling_enable: Option<FnCmdSetBool>,
    pub set_coarse_sample_order: Option<FnCmdSetCoarseSampleOrder>,
    pub set_coverage_modulation_table: Option<FnCmdSetCoverageModulationTable>,
    pub set_coverage_modulation_mode: Option<FnCmdSetCoverageModulationMode>,
    pub set_coverage_modulation_table_enable: Option<FnCmdSetBool>,
    pub set_coverage_reduction_mode: Option<FnCmdSetCoverageReductionMode>,
    pub draw_mesh_tasks: Option<FnCmdDrawMeshTasks>,
    pub draw_mesh_tasks_indirect: Option<FnCmdDrawMeshTasksIndirect>,
    pub draw_mesh_tasks_indirect_count: Option<FnCmdDrawMeshTasksIndirectCount>,
    pub draw_mesh_tasks_nv: Option<FnCmdDrawMeshTasksNv>,
    pub create_shaders: Option<FnCreateShaders>,
    pub destroy_shader: Option<FnDestroyShader>,
    pub bind_shaders: Option<FnCmdBindShaders>,
    pub set_ray_tracing_pipeline_stack_size: Option<FnCmdSetRayTracingPipelineStackSize>,
    pub write_acceleration_structures_properties:
        Option<FnCmdWriteAccelerationStructuresProperties>,
    pub cmd_trace_rays_indirect2: Option<FnCmdTraceRaysIndirect2>,
}

pub type FnCmdTraceRaysIndirect2 = unsafe extern "system" fn(vk::CommandBuffer, vk::DeviceAddress);

pub type FnCmdDrawMeshTasks = unsafe extern "system" fn(vk::CommandBuffer, u32, u32, u32);
pub type FnCmdBeginQueryIndexed =
    unsafe extern "system" fn(vk::CommandBuffer, vk::QueryPool, u32, vk::QueryControlFlags, u32);
pub type FnCmdEndQueryIndexed =
    unsafe extern "system" fn(vk::CommandBuffer, vk::QueryPool, u32, u32);
pub type FnCmdDrawMeshTasksIndirect =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Buffer, vk::DeviceSize, u32, u32);
pub type FnCmdDrawMeshTasksIndirectCount = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Buffer,
    vk::DeviceSize,
    vk::Buffer,
    vk::DeviceSize,
    u32,
    u32,
);
pub type FnCmdDrawMeshTasksNv = unsafe extern "system" fn(vk::CommandBuffer, u32, u32);
pub type FnCreateShaders = unsafe extern "system" fn(
    vk::Device,
    u32,
    *const ash::vk::ShaderCreateInfoEXT<'_>,
    *const vk::AllocationCallbacks<'_>,
    *mut ash::vk::ShaderEXT,
) -> vk::Result;
pub type FnDestroyShader =
    unsafe extern "system" fn(vk::Device, ash::vk::ShaderEXT, *const vk::AllocationCallbacks<'_>);
pub type FnCmdBindShaders = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::ShaderStageFlags,
    *const ash::vk::ShaderEXT,
);

pub type FnCmdDrawMulti =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::MultiDrawInfoEXT, u32, u32, u32);
pub type FnCmdDrawMultiIndexed = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::MultiDrawIndexedInfoEXT,
    u32,
    u32,
    u32,
    *const i32,
);
pub type FnCmdWriteBufferMarker =
    unsafe extern "system" fn(vk::CommandBuffer, vk::PipelineStageFlags, vk::Buffer, u64, u32);
pub type FnCmdSetPolygonMode = unsafe extern "system" fn(vk::CommandBuffer, vk::PolygonMode);
pub type FnCmdSetRasterizationSamples =
    unsafe extern "system" fn(vk::CommandBuffer, vk::SampleCountFlags);
pub type FnCmdSetSampleMask =
    unsafe extern "system" fn(vk::CommandBuffer, vk::SampleCountFlags, *const vk::SampleMask);
pub type FnCmdSetColorWriteMask =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::ColorComponentFlags);
pub type FnCmdSetVertexInput = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::VertexInputBindingDescription2EXT<'_>,
    u32,
    *const vk::VertexInputAttributeDescription2EXT<'_>,
);
pub type FnCmdSetProvokingVertexMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::ProvokingVertexModeEXT);
pub type FnCmdSetLineRasterizationMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::LineRasterizationModeKHR);
pub type FnCmdSetSampleLocations =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::SampleLocationsInfoEXT<'a>);
pub type FnCmdSetRenderingAttachmentLocations = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::RenderingAttachmentLocationInfoKHR<'a>,
);
pub type FnCmdSetRenderingInputAttachmentIndices = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::RenderingInputAttachmentIndexInfoKHR<'a>,
);

pub type FnCmdBeginConditionalRendering = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::ConditionalRenderingBeginInfoEXT<'a>,
);
pub type FnCmdEndConditionalRendering = unsafe extern "system" fn(vk::CommandBuffer);

pub type FnCmdSetViewportWithCount =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::Viewport);
pub type FnCmdSetScissorWithCount =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::Rect2D);

pub type FnCmdPushDescriptorSet = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::PipelineBindPoint,
    vk::PipelineLayout,
    u32,
    u32,
    *const vk::WriteDescriptorSet<'a>,
);

pub type FnCmdSetLogicOp = unsafe extern "system" fn(vk::CommandBuffer, vk::LogicOp);
pub type FnCmdSetColorWriteEnable =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::Bool32);
pub type FnCmdBindIndexBuffer2 = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Buffer,
    vk::DeviceSize,
    vk::DeviceSize,
    vk::IndexType,
);
pub type FnCmdSetDepthBias2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::DepthBiasInfoEXT<'a>);
pub type FnCmdSetBool = unsafe extern "system" fn(vk::CommandBuffer, vk::Bool32);
pub type FnCmdSetUint = unsafe extern "system" fn(vk::CommandBuffer, u32);
pub type FnCmdSetColorBlendEnable =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Bool32);
pub type FnCmdSetColorBlendEquation =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::ColorBlendEquationEXT);
pub type FnCmdSetTessellationDomainOrigin =
    unsafe extern "system" fn(vk::CommandBuffer, vk::TessellationDomainOrigin);
pub type FnCmdSetLineStipple = unsafe extern "system" fn(vk::CommandBuffer, u32, u16);
pub type FnCmdSetConservativeRasterizationMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::ConservativeRasterizationModeEXT);
pub type FnCmdSetExtraPrimitiveOverestimationSize =
    unsafe extern "system" fn(vk::CommandBuffer, f32);
pub type FnCmdSetColorBlendAdvanced =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::ColorBlendAdvancedEXT);
pub type FnCmdSetFragmentShadingRate = unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::Extent2D,
    *const [vk::FragmentShadingRateCombinerOpKHR; 2],
);
pub type FnCmdSetRectRange =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Rect2D);
pub type FnCmdSetViewportWScaling =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::ViewportWScalingNV);
pub type FnCmdSetExclusiveScissorEnable =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Bool32);
pub type FnCmdSetCoarseSampleOrder = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::CoarseSampleOrderTypeNV,
    u32,
    *const vk::CoarseSampleOrderCustomNV<'_>,
);
pub type FnCmdSetCoverageModulationTable =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const f32);
pub type FnCmdSetDiscardRectangleMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::DiscardRectangleModeEXT);
pub type FnCmdSetCoverageModulationMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::CoverageModulationModeNV);
pub type FnCmdSetCoverageReductionMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::CoverageReductionModeNV);
pub type FnCmdSetRayTracingPipelineStackSize = unsafe extern "system" fn(vk::CommandBuffer, u32);
pub type FnCmdWriteAccelerationStructuresProperties = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::AccelerationStructureKHR,
    vk::QueryType,
    vk::QueryPool,
    u32,
);

pub struct Context {
    entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    pub physical: vk::PhysicalDevice,
    pub acceleration: ash::khr::acceleration_structure::Device,
    pub ray_tracing: ash::khr::ray_tracing_pipeline::Device,
    pub device_address: Option<vk::PFN_vkGetBufferDeviceAddress>,
    pub queues: BTreeMap<u32, vk::Queue>,
    pub pools: BTreeMap<u32, vk::CommandPool>,
    pub upload_family: Option<u32>,
    pub optional: OptionalCommands,
    pub pipeline_cache: vk::PipelineCache,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub buffer_image_granularity: u64,
    pub timestamp_period: f32,
    pub timestamp_valid_bits: BTreeMap<u32, u32>,
    pub separate_depth_stencil_layouts: bool,
    pub name: String,
    pub warnings: Vec<String>,
    pub validation: Option<Validation>,
}

pub struct Validation {
    loader: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
    messages: std::sync::Arc<std::sync::Mutex<Vec<String>>>,
}

impl Validation {
    pub fn messages(&self) -> Vec<String> {
        match self.messages.lock() {
            Ok(messages) => messages.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

unsafe extern "system" fn validation_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    kinds: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut std::ffi::c_void,
) -> vk::Bool32 {
    if data.is_null() || user.is_null() {
        return vk::FALSE;
    }
    let data = unsafe { &*data };
    let messages = unsafe { &*user.cast::<std::sync::Mutex<Vec<String>>>() };
    let text = if data.p_message.is_null() {
        String::new()
    } else {
        unsafe { CStr::from_ptr(data.p_message) }
            .to_string_lossy()
            .into_owned()
    };
    let severity = if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR) {
        "error"
    } else if severity.contains(vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
        "warning"
    } else {
        "info"
    };
    let mut labels = Vec::new();
    for (flag, label) in [
        (vk::DebugUtilsMessageTypeFlagsEXT::GENERAL, "general"),
        (vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION, "validation"),
        (
            vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
            "performance",
        ),
        (
            vk::DebugUtilsMessageTypeFlagsEXT::DEVICE_ADDRESS_BINDING,
            "device_address_binding",
        ),
    ] {
        if kinds.contains(flag) {
            labels.push(label);
        }
    }
    let entry = format!(
        "{severity}[{}] {text}",
        if labels.is_empty() {
            "-".to_owned()
        } else {
            labels.join("|")
        }
    );
    if let Ok(mut messages) = messages.lock() {
        messages.push(entry);
    }
    vk::FALSE
}

impl Context {
    pub fn create(capture: &Capture, validate: bool) -> Result<Self, Error> {
        let profile = Profile::of(capture)?;
        let entry =
            unsafe { ash::Entry::load() }.map_err(|error| Error::Loader(error.to_string()))?;
        trace("entry loaded");
        let instance_extensions = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|source| Error::Vulkan {
                call: "vkEnumerateInstanceExtensionProperties",
                source,
            })?;
        let available_instance_extensions: Vec<String> = instance_extensions
            .iter()
            .map(|extension| {
                unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) }
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();
        let mut warnings: Vec<String> = Vec::new();
        let (mut instance_extension_names, missing_instance_extensions) =
            profile.instance_extensions(&available_instance_extensions);
        if !missing_instance_extensions.is_empty() {
            warnings.push(format!(
                "this loader does not offer the captured instance extensions {}, so replay continues without them",
                missing_instance_extensions.join(", ")
            ));
        }
        let debug_utils = available_instance_extensions
            .iter()
            .any(|extension| extension == "VK_EXT_debug_utils");
        if validate && !debug_utils {
            return Err(Error::MissingDebugUtils);
        }
        if validate
            && !instance_extension_names
                .iter()
                .any(|extension| extension == "VK_EXT_debug_utils")
        {
            instance_extension_names.push("VK_EXT_debug_utils".to_owned());
        }
        if profile.api_version > profile.captured_api_version {
            warnings.push(format!(
                "replay requested Vulkan {} because its own implementation needs it, while the capture used Vulkan {}",
                version_text(profile.api_version),
                version_text(profile.captured_api_version),
            ));
        }
        let instance_extension_strings: Vec<std::ffi::CString> = instance_extension_names
            .iter()
            .map(|name| c_string(name))
            .collect::<Result<_, Error>>()?;
        let instance_extension_pointers: Vec<*const std::ffi::c_char> = instance_extension_strings
            .iter()
            .map(|name| name.as_ptr())
            .collect();
        let layer_names: Vec<*const std::ffi::c_char> = if validate {
            let available = unsafe { entry.enumerate_instance_layer_properties() }
                .map_err(|source| Error::Vulkan {
                    call: "vkEnumerateInstanceLayerProperties",
                    source,
                })?
                .iter()
                .any(|layer| {
                    unsafe { CStr::from_ptr(layer.layer_name.as_ptr()) }.to_bytes()
                        == b"VK_LAYER_KHRONOS_validation"
                });
            if !available {
                return Err(Error::MissingValidationLayer);
            }
            vec![c"VK_LAYER_KHRONOS_validation".as_ptr()]
        } else {
            Vec::new()
        };
        let application = vk::ApplicationInfo::default()
            .application_name(c"lampas replay")
            .application_version(1)
            .engine_name(c"lampas")
            .engine_version(1)
            .api_version(profile.api_version);
        let mut instance_info = vk::InstanceCreateInfo::default()
            .application_info(&application)
            .enabled_extension_names(&instance_extension_pointers)
            .enabled_layer_names(&layer_names);
        if instance_extension_names
            .iter()
            .any(|extension| extension == "VK_KHR_portability_enumeration")
        {
            instance_info = instance_info.flags(vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR);
        }
        let instance =
            unsafe { entry.create_instance(&instance_info, None) }.map_err(|source| {
                Error::Vulkan {
                    call: "vkCreateInstance",
                    source,
                }
            })?;
        trace("instance created");
        let validation = if validate {
            let loader = ash::ext::debug_utils::Instance::new(&entry, &instance);
            let messages = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
            let info = vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(
                    vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
                        | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
                )
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(validation_message))
                .user_data(std::sync::Arc::as_ptr(&messages).cast_mut().cast());
            let messenger =
                unsafe { loader.create_debug_utils_messenger(&info, None) }.map_err(|source| {
                    unsafe { instance.destroy_instance(None) };
                    Error::Vulkan {
                        call: "vkCreateDebugUtilsMessengerEXT",
                        source,
                    }
                })?;
            Some(Validation {
                loader,
                messenger,
                messages,
            })
        } else {
            None
        };
        let physical = select_physical_device(&instance, capture, &mut warnings)?;
        trace("physical device selected");
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        trace(&format!("device {name}"));
        if properties.api_version < REPLAY_API_VERSION {
            abandon_instance(&instance, validation.as_ref());
            return Err(Error::VulkanVersion {
                required: version_text(REPLAY_API_VERSION),
                available: version_text(properties.api_version),
            });
        }
        let families = queue_families(&instance, physical, capture, &mut warnings)?;
        let family_properties =
            unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let family_count = family_properties.len() as u32;
        for family in families.keys() {
            if *family >= family_count {
                abandon_instance(&instance, validation.as_ref());
                return Err(Error::MissingQueueFamily(*family));
            }
        }
        let upload_family = families.keys().copied().find(|family| {
            family_properties[*family as usize]
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS)
        });
        let priorities: Vec<Vec<f32>> = families
            .values()
            .map(|count| vec![1.0f32; *count as usize])
            .collect();
        let create_infos: Vec<vk::DeviceQueueCreateInfo<'_>> = families
            .keys()
            .zip(priorities.iter())
            .map(|(family, priorities)| {
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(*family)
                    .queue_priorities(priorities)
            })
            .collect();
        let available: Vec<String> =
            unsafe { instance.enumerate_device_extension_properties(physical) }
                .map_err(|source| Error::Vulkan {
                    call: "vkEnumerateDeviceExtensionProperties",
                    source,
                })?
                .iter()
                .map(|extension| {
                    unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) }
                        .to_string_lossy()
                        .into_owned()
                })
                .collect();
        let (enabled_extensions, missing_extensions) = profile.extensions(&available);
        if capture_needs_ray_tracing(capture) {
            for required in required_ray_tracing_extensions(capture) {
                if !enabled_extensions.iter().any(|name| name == required) {
                    abandon_instance(&instance, validation.as_ref());
                    return Err(Error::MissingExtension(required));
                }
            }
        }
        if !missing_extensions.is_empty() {
            warnings.push(format!(
                "this device does not offer the captured device extensions {}, so replay continues without them",
                missing_extensions.join(", ")
            ));
        }
        let enabled_extension_names: Vec<std::ffi::CString> = enabled_extensions
            .iter()
            .map(|name| c_string(name))
            .collect::<Result<_, Error>>()?;
        let enabled_extension_pointers: Vec<*const std::ffi::c_char> = enabled_extension_names
            .iter()
            .map(|extension| extension.as_ptr())
            .collect();
        let unsupported = profile.missing_features(&instance, physical)?;
        if !unsupported.is_empty() {
            abandon_instance(&instance, validation.as_ref());
            return Err(Error::UnsupportedFeatures {
                features: unsupported.join(", "),
            });
        }
        let mut chain = profile.chain();
        let mut create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(&create_infos)
            .enabled_extension_names(&enabled_extension_pointers);
        create_info.p_next = chain.head().cast();
        trace("creating device");
        let device =
            unsafe { instance.create_device(physical, &create_info, None) }.map_err(|source| {
                abandon_instance(&instance, validation.as_ref());
                Error::Vulkan {
                    call: "vkCreateDevice",
                    source,
                }
            })?;
        trace("device created");
        let pipeline_cache = check("vkCreatePipelineCache", unsafe {
            device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
        })?;
        let mut queues = BTreeMap::new();
        for (family, count) in &families {
            for index in 0..*count {
                let queue = unsafe { device.get_device_queue(*family, index) };
                if let Some(id) = capture
                    .queues
                    .values()
                    .find(|info| info.family == *family && info.index == index)
                    .map(|info| info.id)
                {
                    queues.insert(id, queue);
                }
            }
        }
        let mut pools = BTreeMap::new();
        for family in families.keys() {
            let pool_info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(*family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
            let pool = check("vkCreateCommandPool", unsafe {
                device.create_command_pool(&pool_info, None)
            })?;
            pools.insert(*family, pool);
        }
        trace("command pools created");
        let handle = device.handle();
        let mut optional = OptionalCommands {
            set_logic_op: command_pointer(&instance, handle, c"vkCmdSetLogicOpEXT")
                .map(|pointer| unsafe { std::mem::transmute(pointer) }),
            set_color_write_enable: command_pointer(
                &instance,
                handle,
                c"vkCmdSetColorWriteEnableEXT",
            )
            .map(|pointer| unsafe { std::mem::transmute(pointer) }),
            bind_index_buffer2: command_pointer(&instance, handle, c"vkCmdBindIndexBuffer2")
                .or_else(|| command_pointer(&instance, handle, c"vkCmdBindIndexBuffer2KHR"))
                .map(|pointer| unsafe { std::mem::transmute(pointer) }),
            set_depth_bias2: None,
            set_alpha_to_coverage_enable: None,
            set_alpha_to_one_enable: None,
            set_line_stipple_enable: None,
            set_color_blend_enable: None,
            set_color_blend_equation: None,
            set_logic_op_enable: None,
            set_patch_control_points: None,
            set_tessellation_domain_origin: None,
            set_depth_clip_enable: None,
            set_depth_clip_negative_one_to_one: None,
            set_line_stipple: None,
            push_descriptor_set: command_pointer(&instance, handle, c"vkCmdPushDescriptorSetKHR")
                .or_else(|| command_pointer(&instance, handle, c"vkCmdPushDescriptorSet"))
                .map(|pointer| unsafe { std::mem::transmute(pointer) }),
            begin_query_indexed: None,
            end_query_indexed: None,
            set_viewport_with_count: None,
            set_scissor_with_count: None,
            begin_conditional_rendering: None,
            end_conditional_rendering: None,
            draw_multi: None,
            draw_multi_indexed: None,
            write_buffer_marker: None,
            set_polygon_mode: None,
            set_rasterization_samples: None,
            set_sample_mask: None,
            set_color_write_mask: None,
            set_vertex_input: None,
            set_provoking_vertex_mode: None,
            set_line_rasterization_mode: None,
            set_sample_locations: None,
            set_rendering_attachment_locations: None,
            set_rendering_input_attachment_indices: None,
            set_depth_clamp_enable: None,
            set_rasterization_stream: None,
            set_conservative_rasterization_mode: None,
            set_extra_primitive_overestimation_size: None,
            set_sample_locations_enable: None,
            set_color_blend_advanced: None,
            set_fragment_shading_rate: None,
            set_discard_rectangle: None,
            set_discard_rectangle_enable: None,
            set_discard_rectangle_mode: None,
            set_exclusive_scissor: None,
            set_exclusive_scissor_enable: None,
            set_viewport_w_scaling: None,
            set_viewport_w_scaling_enable: None,
            set_coarse_sample_order: None,
            set_coverage_modulation_table: None,
            set_coverage_modulation_mode: None,
            set_coverage_modulation_table_enable: None,
            set_coverage_reduction_mode: None,
            draw_mesh_tasks: None,
            draw_mesh_tasks_indirect: None,
            draw_mesh_tasks_indirect_count: None,
            draw_mesh_tasks_nv: None,
            create_shaders: None,
            destroy_shader: None,
            bind_shaders: None,
            set_ray_tracing_pipeline_stack_size: None,
            write_acceleration_structures_properties: None,
            cmd_trace_rays_indirect2: None,
        };
        macro_rules! extended {
            ($field:ident, $name:literal) => {
                optional.$field = command_pointer(&instance, handle, $name)
                    .map(|pointer| unsafe { std::mem::transmute(pointer) });
            };
        }
        extended!(set_depth_bias2, c"vkCmdSetDepthBias2EXT");
        extended!(
            set_alpha_to_coverage_enable,
            c"vkCmdSetAlphaToCoverageEnableEXT"
        );
        extended!(set_color_blend_enable, c"vkCmdSetColorBlendEnableEXT");
        extended!(set_color_blend_equation, c"vkCmdSetColorBlendEquationEXT");
        extended!(set_logic_op_enable, c"vkCmdSetLogicOpEnableEXT");
        extended!(set_patch_control_points, c"vkCmdSetPatchControlPointsEXT");
        extended!(
            set_tessellation_domain_origin,
            c"vkCmdSetTessellationDomainOriginEXT"
        );
        extended!(set_depth_clip_enable, c"vkCmdSetDepthClipEnableEXT");
        extended!(
            set_depth_clip_negative_one_to_one,
            c"vkCmdSetDepthClipNegativeOneToOneEXT"
        );
        optional.set_line_stipple = command_pointer(&instance, handle, c"vkCmdSetLineStippleKHR")
            .or_else(|| command_pointer(&instance, handle, c"vkCmdSetLineStippleEXT"))
            .or_else(|| command_pointer(&instance, handle, c"vkCmdSetLineStipple"))
            .map(|pointer| unsafe { std::mem::transmute(pointer) });
        extended!(begin_query_indexed, c"vkCmdBeginQueryIndexedEXT");
        extended!(end_query_indexed, c"vkCmdEndQueryIndexedEXT");
        extended!(set_alpha_to_one_enable, c"vkCmdSetAlphaToOneEnableEXT");
        extended!(set_line_stipple_enable, c"vkCmdSetLineStippleEnableEXT");
        extended!(draw_multi, c"vkCmdDrawMultiEXT");
        extended!(draw_multi_indexed, c"vkCmdDrawMultiIndexedEXT");
        extended!(write_buffer_marker, c"vkCmdWriteBufferMarkerAMD");
        extended!(set_polygon_mode, c"vkCmdSetPolygonModeEXT");
        extended!(
            set_rasterization_samples,
            c"vkCmdSetRasterizationSamplesEXT"
        );
        extended!(set_sample_mask, c"vkCmdSetSampleMaskEXT");
        extended!(set_color_write_mask, c"vkCmdSetColorWriteMaskEXT");
        extended!(set_vertex_input, c"vkCmdSetVertexInputEXT");
        extended!(set_provoking_vertex_mode, c"vkCmdSetProvokingVertexModeEXT");
        extended!(
            set_line_rasterization_mode,
            c"vkCmdSetLineRasterizationModeEXT"
        );
        extended!(set_sample_locations, c"vkCmdSetSampleLocationsEXT");
        optional.set_rendering_attachment_locations = command_pointer(
            &instance,
            handle,
            c"vkCmdSetRenderingAttachmentLocationsKHR",
        )
        .or_else(|| command_pointer(&instance, handle, c"vkCmdSetRenderingAttachmentLocations"))
        .map(|pointer| unsafe { std::mem::transmute(pointer) });
        optional.set_rendering_input_attachment_indices = command_pointer(
            &instance,
            handle,
            c"vkCmdSetRenderingInputAttachmentIndicesKHR",
        )
        .or_else(|| {
            command_pointer(
                &instance,
                handle,
                c"vkCmdSetRenderingInputAttachmentIndices",
            )
        })
        .map(|pointer| unsafe { std::mem::transmute(pointer) });
        extended!(set_depth_clamp_enable, c"vkCmdSetDepthClampEnableEXT");
        extended!(set_rasterization_stream, c"vkCmdSetRasterizationStreamEXT");
        extended!(
            set_conservative_rasterization_mode,
            c"vkCmdSetConservativeRasterizationModeEXT"
        );
        extended!(
            set_extra_primitive_overestimation_size,
            c"vkCmdSetExtraPrimitiveOverestimationSizeEXT"
        );
        extended!(
            set_sample_locations_enable,
            c"vkCmdSetSampleLocationsEnableEXT"
        );
        extended!(set_color_blend_advanced, c"vkCmdSetColorBlendAdvancedEXT");
        extended!(set_fragment_shading_rate, c"vkCmdSetFragmentShadingRateKHR");
        extended!(set_discard_rectangle, c"vkCmdSetDiscardRectangleEXT");
        extended!(
            set_discard_rectangle_enable,
            c"vkCmdSetDiscardRectangleEnableEXT"
        );
        extended!(
            set_discard_rectangle_mode,
            c"vkCmdSetDiscardRectangleModeEXT"
        );
        extended!(set_exclusive_scissor, c"vkCmdSetExclusiveScissorNV");
        extended!(
            set_exclusive_scissor_enable,
            c"vkCmdSetExclusiveScissorEnableNV"
        );
        extended!(set_viewport_w_scaling, c"vkCmdSetViewportWScalingNV");
        extended!(
            set_viewport_w_scaling_enable,
            c"vkCmdSetViewportWScalingEnableNV"
        );
        extended!(set_coarse_sample_order, c"vkCmdSetCoarseSampleOrderNV");
        extended!(
            set_coverage_modulation_table,
            c"vkCmdSetCoverageModulationTableNV"
        );
        extended!(
            set_coverage_modulation_mode,
            c"vkCmdSetCoverageModulationModeNV"
        );
        extended!(
            set_coverage_modulation_table_enable,
            c"vkCmdSetCoverageModulationTableEnableNV"
        );
        extended!(
            set_coverage_reduction_mode,
            c"vkCmdSetCoverageReductionModeNV"
        );
        extended!(
            set_ray_tracing_pipeline_stack_size,
            c"vkCmdSetRayTracingPipelineStackSizeKHR"
        );
        extended!(
            write_acceleration_structures_properties,
            c"vkCmdWriteAccelerationStructuresPropertiesKHR"
        );
        extended!(cmd_trace_rays_indirect2, c"vkCmdTraceRaysIndirect2KHR");
        optional.set_viewport_with_count =
            command_pointer(&instance, handle, c"vkCmdSetViewportWithCount")
                .or_else(|| command_pointer(&instance, handle, c"vkCmdSetViewportWithCountEXT"))
                .map(|pointer| unsafe { std::mem::transmute(pointer) });
        optional.set_scissor_with_count =
            command_pointer(&instance, handle, c"vkCmdSetScissorWithCount")
                .or_else(|| command_pointer(&instance, handle, c"vkCmdSetScissorWithCountEXT"))
                .map(|pointer| unsafe { std::mem::transmute(pointer) });
        optional.begin_conditional_rendering =
            command_pointer(&instance, handle, c"vkCmdBeginConditionalRenderingEXT")
                .map(|pointer| unsafe { std::mem::transmute(pointer) });
        optional.end_conditional_rendering =
            command_pointer(&instance, handle, c"vkCmdEndConditionalRenderingEXT")
                .map(|pointer| unsafe { std::mem::transmute(pointer) });
        extended!(draw_mesh_tasks, c"vkCmdDrawMeshTasksEXT");
        extended!(draw_mesh_tasks_indirect, c"vkCmdDrawMeshTasksIndirectEXT");
        extended!(
            draw_mesh_tasks_indirect_count,
            c"vkCmdDrawMeshTasksIndirectCountEXT"
        );
        extended!(draw_mesh_tasks_nv, c"vkCmdDrawMeshTasksNV");
        optional.create_shaders = command_pointer(&instance, handle, c"vkCreateShadersEXT")
            .map(|pointer| unsafe { std::mem::transmute(pointer) });
        optional.destroy_shader = command_pointer(&instance, handle, c"vkDestroyShaderEXT")
            .map(|pointer| unsafe { std::mem::transmute(pointer) });
        optional.bind_shaders = command_pointer(&instance, handle, c"vkCmdBindShadersEXT")
            .map(|pointer| unsafe { std::mem::transmute(pointer) });
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };
        let buffer_image_granularity = properties.limits.buffer_image_granularity.max(1);
        let timestamp_period = properties.limits.timestamp_period;
        let timestamp_valid_bits: BTreeMap<u32, u32> = families
            .keys()
            .map(|family| {
                (
                    *family,
                    family_properties[*family as usize].timestamp_valid_bits,
                )
            })
            .collect();
        let acceleration = ash::khr::acceleration_structure::Device::new(&instance, &device);
        let ray_tracing = ash::khr::ray_tracing_pipeline::Device::new(&instance, &device);
        let device_address = command_pointer(&instance, handle, c"vkGetBufferDeviceAddressKHR")
            .or_else(|| command_pointer(&instance, handle, c"vkGetBufferDeviceAddress"))
            .map(|pointer| unsafe { std::mem::transmute(pointer) });
        Ok(Self {
            entry,
            instance,
            device,
            physical,
            acceleration,
            ray_tracing,
            device_address,
            queues,
            pools,
            upload_family,
            optional,
            pipeline_cache,
            memory_properties,
            buffer_image_granularity,
            timestamp_period,
            timestamp_valid_bits,
            separate_depth_stencil_layouts: profile.separate_depth_stencil_layouts(),
            name,
            warnings,
            validation,
        })
    }

    pub fn queue(&self, id: u32) -> Result<vk::Queue, Error> {
        self.queues.get(&id).copied().ok_or(Error::MissingQueue(id))
    }

    pub fn upload_queue(&self, capture: &Capture, frame: u32) -> Result<(vk::Queue, u32), Error> {
        let selected = capture
            .frame_ops_for(frame)
            .filter_map(|operation| match operation {
                lampas_frame::FrameOp::Submit(submission) => Some(submission.queue),
                _ => None,
            })
            .next()
            .or_else(|| capture.queues.keys().next().copied())
            .ok_or(Error::NoQueue)?;
        let selected_family = capture
            .queues
            .get(&selected)
            .map(|info| info.family)
            .ok_or(Error::MissingQueue(selected))?;
        let family = match self.upload_family {
            Some(family) => family,
            None => selected_family,
        };
        let id = if selected_family == family {
            selected
        } else {
            capture
                .queues
                .iter()
                .find(|(_, info)| info.family == family)
                .map(|(id, _)| *id)
                .ok_or(Error::MissingQueueFamily(family))?
        };
        Ok((self.queue(id)?, family))
    }

    pub fn pool(&self, family: u32) -> Result<vk::CommandPool, Error> {
        self.pools
            .get(&family)
            .copied()
            .ok_or(Error::MissingQueueFamily(family))
    }

    pub fn one_shot<E>(
        &self,
        queue: vk::Queue,
        family: u32,
        record: impl FnOnce(vk::CommandBuffer) -> Result<(), E>,
    ) -> Result<Result<(), E>, Error> {
        let pool = self.pool(family)?;
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let buffers = check("vkAllocateCommandBuffers", unsafe {
            self.device.allocate_command_buffers(&allocate)
        })?;
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        check("vkBeginCommandBuffer", unsafe {
            self.device.begin_command_buffer(buffers[0], &begin)
        })?;
        let recorded = record(buffers[0]);
        if let Err(error) = recorded {
            unsafe {
                let _ = self.device.end_command_buffer(buffers[0]);
                self.device.free_command_buffers(pool, &buffers);
            }
            return Ok(Err(error));
        }
        check("vkEndCommandBuffer", unsafe {
            self.device.end_command_buffer(buffers[0])
        })?;
        let submit = vk::SubmitInfo::default().command_buffers(&buffers);
        let fence = check("vkCreateFence", unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        })?;
        if let Err(source) = unsafe { self.device.queue_submit(queue, &[submit], fence) } {
            unsafe {
                self.device.destroy_fence(fence, None);
                self.device.free_command_buffers(pool, &buffers);
            }
            return Err(Error::Vulkan {
                call: "vkQueueSubmit",
                source,
            });
        }
        let waited = unsafe { self.device.wait_for_fences(&[fence], true, 10_000_000_000) };
        unsafe {
            self.device.destroy_fence(fence, None);
        }
        check("vkWaitForFences", waited)?;
        unsafe {
            self.device.free_command_buffers(pool, &buffers);
        }
        Ok(Ok(()))
    }

    pub fn find_memory_type(
        &self,
        bits: u32,
        required: vk::MemoryPropertyFlags,
        preferred: vk::MemoryPropertyFlags,
    ) -> Option<u32> {
        let candidates = self.memory_properties.memory_types
            [..self.memory_properties.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(index, _)| bits & (1 << index) != 0)
            .filter(|(_, memory)| memory.property_flags.contains(required))
            .map(|(index, memory)| (index as u32, memory.property_flags));
        candidates
            .clone()
            .find(|(_, flags)| flags.contains(preferred))
            .or_else(|| candidates.into_iter().next())
            .map(|(index, _)| index)
    }

    pub fn memory_type_flags(&self, index: u32) -> vk::MemoryPropertyFlags {
        self.memory_properties.memory_types[index as usize].property_flags
    }

    pub fn has_memory_type(&self, index: u32) -> bool {
        index < self.memory_properties.memory_type_count
    }
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            for pool in std::mem::take(&mut self.pools).into_values() {
                self.device.destroy_command_pool(pool, None);
            }
            self.device.destroy_device(None);
            if let Some(validation) = self.validation.take() {
                validation
                    .loader
                    .destroy_debug_utils_messenger(validation.messenger, None);
            }
            self.instance.destroy_instance(None);
        }
        let _ = &self.entry;
    }
}

fn command_pointer(
    instance: &ash::Instance,
    device: vk::Device,
    name: &std::ffi::CStr,
) -> vk::PFN_vkVoidFunction {
    unsafe { instance.get_device_proc_addr(device, name.as_ptr()) }
}

fn abandon_instance(instance: &ash::Instance, validation: Option<&Validation>) {
    unsafe {
        if let Some(validation) = validation {
            validation
                .loader
                .destroy_debug_utils_messenger(validation.messenger, None);
        }
        instance.destroy_instance(None);
    }
}

fn version_text(version: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(version),
        vk::api_version_minor(version),
        vk::api_version_patch(version)
    )
}

fn queue_families(
    instance: &ash::Instance,
    physical: vk::PhysicalDevice,
    capture: &Capture,
    warnings: &mut Vec<String>,
) -> Result<BTreeMap<u32, u32>, Error> {
    let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
    let mut used: BTreeMap<u32, u32> = BTreeMap::new();
    for info in capture.queues.values() {
        let entry = used.entry(info.family).or_default();
        *entry = (*entry).max(info.index + 1);
    }
    let mut required: BTreeMap<u32, u32> = BTreeMap::new();
    for device in &capture.devices {
        for info in &device.queue_families {
            let entry = required.entry(info.index).or_default();
            *entry = (*entry).max(info.queue_count.max(1));
        }
    }
    for (family, count) in &used {
        let entry = required.entry(*family).or_default();
        *entry = (*entry).max(*count);
    }
    if required.is_empty() {
        let fallback = families
            .iter()
            .position(|family| family.queue_count > 0)
            .ok_or(Error::NoQueue)? as u32;
        required.insert(fallback, 1);
    }
    for (family, count) in required.iter_mut() {
        let available = families
            .get(*family as usize)
            .map(|properties| properties.queue_count)
            .ok_or(Error::MissingQueueFamily(*family))?;
        if used.get(family).is_some_and(|needed| *needed > available) {
            return Err(Error::MissingQueueFamily(*family));
        }
        if *count > available {
            warnings.push(format!(
                "the capture created {count} queue(s) in family {family}, but this device offers {available}, so replay creates {available}"
            ));
            *count = available;
        }
    }
    Ok(required)
}

fn select_physical_device(
    instance: &ash::Instance,
    capture: &Capture,
    warnings: &mut Vec<String>,
) -> Result<vk::PhysicalDevice, Error> {
    let devices =
        unsafe { instance.enumerate_physical_devices() }.map_err(|source| Error::Vulkan {
            call: "vkEnumeratePhysicalDevices",
            source,
        })?;
    let target = capture
        .devices
        .first()
        .and_then(|device| {
            capture
                .physical_devices
                .get(device.physical_device as usize)
        })
        .map(|device| device.name.as_str());
    if let Some(target) = target
        && let Some(device) = devices.iter().copied().find(|device| {
            let properties = unsafe { instance.get_physical_device_properties(*device) };
            unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }.to_string_lossy() == target
        })
    {
        return Ok(device);
    }
    let device = devices
        .into_iter()
        .max_by_key(|device| {
            let properties = unsafe { instance.get_physical_device_properties(*device) };
            match properties.device_type {
                vk::PhysicalDeviceType::DISCRETE_GPU => 4,
                vk::PhysicalDeviceType::INTEGRATED_GPU => 3,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 2,
                vk::PhysicalDeviceType::CPU => 1,
                _ => 0,
            }
        })
        .ok_or(Error::NoPhysicalDevice)?;
    let properties = unsafe { instance.get_physical_device_properties(device) };
    let name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }.to_string_lossy();
    match target {
        Some(target) => warnings.push(format!(
            "the captured device {target} is not available, so replay runs on {name}; rendering may differ"
        )),
        None => warnings.push(format!(
            "the capture does not name a physical device, so replay runs on {name}"
        )),
    }
    Ok(device)
}

pub fn c_string(value: &str) -> Result<std::ffi::CString, Error> {
    std::ffi::CString::new(value).map_err(|_| Error::InvalidName(value.to_owned()))
}

pub fn raw_clear(value: lampas_image::ClearValue) -> vk::ClearValue {
    let mut clear = vk::ClearValue::default();
    match value {
        lampas_image::ClearValue::Float(components) => {
            clear.color = vk::ClearColorValue {
                float32: components,
            };
        }
        lampas_image::ClearValue::Uint(components) => {
            clear.color = vk::ClearColorValue { uint32: components };
        }
        lampas_image::ClearValue::Sint(components) => {
            clear.color = vk::ClearColorValue { int32: components };
        }
        lampas_image::ClearValue::DepthStencil { depth, stencil } => {
            clear.depth_stencil = vk::ClearDepthStencilValue { depth, stencil };
        }
    }
    clear
}

pub fn raw_stage_flags(bits: u32) -> vk::ShaderStageFlags {
    vk::ShaderStageFlags::from_raw(bits)
}

fn trace(message: &str) {
    if std::env::var_os("LAMPAS_REPLAY_TRACE").is_some() {
        eprintln!("w replay {message}");
    }
}

fn capture_needs_ray_tracing(capture: &Capture) -> bool {
    capture.objects.iter().any(|entry| {
        matches!(
            &entry.object,
            lampas_model::vulkan::Object::AccelerationStructure(_)
                | lampas_model::vulkan::Object::RayTracingPipeline(_)
        )
    })
}

fn required_ray_tracing_extensions(capture: &Capture) -> Vec<&'static str> {
    let mut required = Vec::new();
    let mut structures = false;
    let mut pipelines = false;
    for entry in capture.objects.iter() {
        match &entry.object {
            lampas_model::vulkan::Object::AccelerationStructure(_) => structures = true,
            lampas_model::vulkan::Object::RayTracingPipeline(_) => pipelines = true,
            _ => {}
        }
    }
    if structures {
        required.push("VK_KHR_acceleration_structure");
    }
    if pipelines {
        required.push("VK_KHR_ray_tracing_pipeline");
    }
    required
}

impl Context {
    pub fn acceleration_device(&self) -> ash::khr::acceleration_structure::Device {
        ash::khr::acceleration_structure::Device::new(&self.instance, &self.device)
    }

    pub fn buffer_address(
        &self,
        info: &vk::BufferDeviceAddressInfo<'_>,
    ) -> Result<vk::DeviceAddress, Error> {
        let address_of = self.device_address.ok_or(Error::MissingDeviceAddress)?;
        Ok(unsafe { address_of(self.device.handle(), info) })
    }
}

impl Context {
    pub fn allocate_memory(
        &self,
        size: u64,
        memory_type: u32,
        dedicated: Option<vk::MemoryDedicatedAllocateInfo<'_>>,
        device_address: bool,
    ) -> Result<vk::DeviceMemory, Error> {
        let mut flags =
            vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let mut allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(size.max(1))
            .memory_type_index(memory_type);
        match dedicated {
            Some(mut dedicated) => {
                if device_address {
                    dedicated.p_next = (&flags as *const vk::MemoryAllocateFlagsInfo<'_>).cast();
                }
                allocate.p_next = (&dedicated as *const vk::MemoryDedicatedAllocateInfo<'_>).cast();
                check("vkAllocateMemory", unsafe {
                    self.device.allocate_memory(&allocate, None)
                })
            }
            None => {
                if device_address {
                    allocate = allocate.push_next(&mut flags);
                }
                check("vkAllocateMemory", unsafe {
                    self.device.allocate_memory(&allocate, None)
                })
            }
        }
    }
}
