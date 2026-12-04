use std::ffi::{CStr, c_char, c_void};

use ash::vk;

pub const STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO: i32 = 47;
pub const STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO: i32 = 48;
pub const VK_LAYER_LINK_INFO: i32 = 0;
pub const LAYER_NEGOTIATE_INTERFACE_STRUCT: u32 = 1;
pub const LOADER_LAYER_INTERFACE_VERSION: u32 = 2;

pub type GetInstanceProcAddr =
    unsafe extern "system" fn(vk::Instance, *const c_char) -> vk::PFN_vkVoidFunction;
pub type GetDeviceProcAddr =
    unsafe extern "system" fn(vk::Device, *const c_char) -> vk::PFN_vkVoidFunction;
pub type GetPhysicalDeviceProcAddr =
    unsafe extern "system" fn(vk::Instance, *const c_char) -> vk::PFN_vkVoidFunction;

#[repr(C)]
pub struct LayerInstanceLink {
    pub p_next: *mut LayerInstanceLink,
    pub next_get_instance_proc_addr: Option<GetInstanceProcAddr>,
    pub next_get_physical_device_proc_addr: Option<GetPhysicalDeviceProcAddr>,
}

#[repr(C)]
pub struct LayerDeviceLink {
    pub p_next: *mut LayerDeviceLink,
    pub next_get_instance_proc_addr: Option<GetInstanceProcAddr>,
    pub next_get_device_proc_addr: Option<GetDeviceProcAddr>,
}

#[repr(C)]
pub struct LayerInstanceCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub function: i32,
    pub layer_info: *mut LayerInstanceLink,
}

#[repr(C)]
pub struct LayerDeviceCreateInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub function: i32,
    pub layer_info: *mut LayerDeviceLink,
}

#[repr(C)]
pub struct NegotiateLayerInterface {
    pub s_type: u32,
    pub p_next: *mut c_void,
    pub loader_layer_interface_version: u32,
    pub get_instance_proc_addr: Option<GetInstanceProcAddr>,
    pub get_device_proc_addr: Option<GetDeviceProcAddr>,
    pub get_physical_device_proc_addr: Option<GetPhysicalDeviceProcAddr>,
}

#[repr(C)]
struct ChainHeader {
    s_type: i32,
    p_next: *const c_void,
}

pub unsafe fn find_instance_link(create_info: *const c_void) -> Option<*mut LayerInstanceLink> {
    let mut node = create_info.cast::<ChainHeader>();
    while !node.is_null() {
        let header = unsafe { &*node };
        if header.s_type == STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO {
            let info = node.cast::<LayerInstanceCreateInfo>();
            if unsafe { (*info).function } == VK_LAYER_LINK_INFO {
                return Some(unsafe { (*info).layer_info });
            }
        }
        node = header.p_next.cast::<ChainHeader>();
    }
    None
}

pub unsafe fn find_device_link(create_info: *const c_void) -> Option<*mut LayerDeviceLink> {
    let mut node = create_info.cast::<ChainHeader>();
    while !node.is_null() {
        let header = unsafe { &*node };
        if header.s_type == STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO {
            let info = node.cast::<LayerDeviceCreateInfo>();
            if unsafe { (*info).function } == VK_LAYER_LINK_INFO {
                return Some(unsafe { (*info).layer_info });
            }
        }
        node = header.p_next.cast::<ChainHeader>();
    }
    None
}

pub unsafe fn advance_instance_link(create_info: *const c_void) {
    let mut node = create_info.cast::<ChainHeader>();
    while !node.is_null() {
        let header = unsafe { &*node };
        if header.s_type == STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO {
            let info = node.cast::<LayerInstanceCreateInfo>();
            if unsafe { (*info).function } == VK_LAYER_LINK_INFO {
                let info = node.cast::<LayerInstanceCreateInfo>().cast_mut();
                let link = unsafe { (*info).layer_info };
                if !link.is_null() {
                    unsafe { (*info).layer_info = (*link).p_next };
                }
                return;
            }
        }
        node = header.p_next.cast::<ChainHeader>();
    }
}

pub unsafe fn advance_device_link(create_info: *const c_void) {
    let mut node = create_info.cast::<ChainHeader>();
    while !node.is_null() {
        let header = unsafe { &*node };
        if header.s_type == STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO {
            let info = node.cast::<LayerDeviceCreateInfo>();
            if unsafe { (*info).function } == VK_LAYER_LINK_INFO {
                let info = node.cast::<LayerDeviceCreateInfo>().cast_mut();
                let link = unsafe { (*info).layer_info };
                if !link.is_null() {
                    unsafe { (*info).layer_info = (*link).p_next };
                }
                return;
            }
        }
        node = header.p_next.cast::<ChainHeader>();
    }
}

pub unsafe fn instance_function<F: Copy>(
    get_instance_proc_addr: GetInstanceProcAddr,
    instance: vk::Instance,
    name: &CStr,
) -> F {
    let pointer = unsafe { get_instance_proc_addr(instance, name.as_ptr()) };
    let pointer = pointer.unwrap_or_else(|| {
        panic!(
            "the next Vulkan layer does not provide {}",
            name.to_string_lossy()
        )
    });
    unsafe { std::mem::transmute_copy(&pointer) }
}

pub unsafe fn device_function<F: Copy>(
    get_device_proc_addr: GetDeviceProcAddr,
    device: vk::Device,
    name: &CStr,
) -> F {
    unsafe { device_function_optional(get_device_proc_addr, device, name) }.unwrap_or_else(|| {
        panic!(
            "the next Vulkan layer does not provide {}",
            name.to_string_lossy()
        )
    })
}

pub unsafe fn device_function_optional<F: Copy>(
    get_device_proc_addr: GetDeviceProcAddr,
    device: vk::Device,
    name: &CStr,
) -> Option<F> {
    let pointer = unsafe { get_device_proc_addr(device, name.as_ptr()) }?;
    Some(unsafe { std::mem::transmute_copy(&pointer) })
}

pub type FnDestroyInstance =
    for<'a> unsafe extern "system" fn(vk::Instance, *const vk::AllocationCallbacks<'a>);
pub type FnEnumeratePhysicalDevices = for<'a> unsafe extern "system" fn(
    vk::Instance,
    *mut u32,
    *mut vk::PhysicalDevice,
) -> vk::Result;
pub type FnGetPhysicalDeviceProperties =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut vk::PhysicalDeviceProperties);
pub type FnGetPhysicalDeviceMemoryProperties =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut vk::PhysicalDeviceMemoryProperties);

#[derive(Clone, Copy)]
pub struct InstanceNext {
    pub destroy_instance: FnDestroyInstance,
    pub enumerate_physical_devices: FnEnumeratePhysicalDevices,
    pub get_physical_device_properties: FnGetPhysicalDeviceProperties,
    pub get_physical_device_memory_properties: FnGetPhysicalDeviceMemoryProperties,
    pub get_instance_proc_addr: GetInstanceProcAddr,
    pub get_physical_device_proc_addr: Option<GetPhysicalDeviceProcAddr>,
}

impl InstanceNext {
    pub unsafe fn load(
        get_instance_proc_addr: GetInstanceProcAddr,
        get_physical_device_proc_addr: Option<GetPhysicalDeviceProcAddr>,
        instance: vk::Instance,
    ) -> Self {
        unsafe {
            Self {
                get_physical_device_proc_addr,
                destroy_instance: instance_function(
                    get_instance_proc_addr,
                    instance,
                    c"vkDestroyInstance",
                ),
                enumerate_physical_devices: instance_function(
                    get_instance_proc_addr,
                    instance,
                    c"vkEnumeratePhysicalDevices",
                ),
                get_physical_device_properties: instance_function(
                    get_instance_proc_addr,
                    instance,
                    c"vkGetPhysicalDeviceProperties",
                ),
                get_physical_device_memory_properties: instance_function(
                    get_instance_proc_addr,
                    instance,
                    c"vkGetPhysicalDeviceMemoryProperties",
                ),
                get_instance_proc_addr,
            }
        }
    }
}

pub type FnCreateBuffer = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::BufferCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::Buffer,
) -> vk::Result;
pub type FnDestroyBuffer =
    for<'a> unsafe extern "system" fn(vk::Device, vk::Buffer, *const vk::AllocationCallbacks<'a>);
pub type FnCreateImage = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::ImageCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::Image,
) -> vk::Result;
pub type FnDestroyImage =
    for<'a> unsafe extern "system" fn(vk::Device, vk::Image, *const vk::AllocationCallbacks<'a>);
pub type FnCreateImageView = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::ImageViewCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::ImageView,
) -> vk::Result;
pub type FnDestroyImageView = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::ImageView,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnCreateSampler = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::SamplerCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::Sampler,
) -> vk::Result;
pub type FnDestroySampler =
    for<'a> unsafe extern "system" fn(vk::Device, vk::Sampler, *const vk::AllocationCallbacks<'a>);
pub type FnCreateShaderModule = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::ShaderModuleCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::ShaderModule,
) -> vk::Result;
pub type FnDestroyShaderModule = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::ShaderModule,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnCreateRenderPass = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::RenderPassCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::RenderPass,
) -> vk::Result;
pub type FnDestroyRenderPass = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::RenderPass,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnCreateFramebuffer = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::FramebufferCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::Framebuffer,
) -> vk::Result;
pub type FnDestroyFramebuffer = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::Framebuffer,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnCreateDescriptorSetLayout = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::DescriptorSetLayoutCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::DescriptorSetLayout,
) -> vk::Result;
pub type FnDestroyDescriptorSetLayout = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::DescriptorSetLayout,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnCreatePipelineLayout = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::PipelineLayoutCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::PipelineLayout,
) -> vk::Result;
pub type FnDestroyPipelineLayout = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::PipelineLayout,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnCreateGraphicsPipelines = for<'a, 'b> unsafe extern "system" fn(
    vk::Device,
    vk::PipelineCache,
    u32,
    *const vk::GraphicsPipelineCreateInfo<'a>,
    *const vk::AllocationCallbacks<'b>,
    *mut vk::Pipeline,
) -> vk::Result;
pub type FnCreateComputePipelines = for<'a, 'b> unsafe extern "system" fn(
    vk::Device,
    vk::PipelineCache,
    u32,
    *const vk::ComputePipelineCreateInfo<'a>,
    *const vk::AllocationCallbacks<'b>,
    *mut vk::Pipeline,
) -> vk::Result;
pub type FnDestroyPipeline =
    for<'a> unsafe extern "system" fn(vk::Device, vk::Pipeline, *const vk::AllocationCallbacks<'a>);
pub type FnAllocateDescriptorSets = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::DescriptorSetAllocateInfo<'a>,
    *mut vk::DescriptorSet,
) -> vk::Result;
pub type FnUpdateDescriptorSets = for<'a> unsafe extern "system" fn(
    vk::Device,
    u32,
    *const vk::WriteDescriptorSet<'a>,
    u32,
    *const vk::CopyDescriptorSet<'a>,
);
pub type FnCreateSwapchain = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::SwapchainCreateInfoKHR<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::SwapchainKHR,
) -> vk::Result;
pub type FnDestroySwapchain = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::SwapchainKHR,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnGetSwapchainImages =
    unsafe extern "system" fn(vk::Device, vk::SwapchainKHR, *mut u32, *mut vk::Image) -> vk::Result;
pub type FnGetDeviceQueue = unsafe extern "system" fn(vk::Device, u32, u32, *mut vk::Queue);
pub type FnGetDeviceQueue2 =
    unsafe extern "system" fn(vk::Device, *const vk::DeviceQueueInfo2, *mut vk::Queue);
pub type FnAllocateCommandBuffers = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::CommandBufferAllocateInfo<'a>,
    *mut vk::CommandBuffer,
) -> vk::Result;
pub type FnFreeCommandBuffers =
    unsafe extern "system" fn(vk::Device, vk::CommandPool, u32, *const vk::CommandBuffer);
pub type FnResetCommandBuffer =
    unsafe extern "system" fn(vk::CommandBuffer, vk::CommandBufferResetFlags) -> vk::Result;
pub type FnBeginCommandBuffer = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::CommandBufferBeginInfo<'a>,
) -> vk::Result;
pub type FnEndCommandBuffer = unsafe extern "system" fn(vk::CommandBuffer) -> vk::Result;
pub type FnCmdBeginRenderPass = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::RenderPassBeginInfo<'a>,
    vk::SubpassContents,
);
pub type FnCmdEndRenderPass = unsafe extern "system" fn(vk::CommandBuffer);
pub type FnCmdBeginRendering =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::RenderingInfo<'a>);
pub type FnCmdEndRendering = unsafe extern "system" fn(vk::CommandBuffer);
pub type FnCmdBindPipeline =
    unsafe extern "system" fn(vk::CommandBuffer, vk::PipelineBindPoint, vk::Pipeline);
pub type FnCmdBindDescriptorSets = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::PipelineBindPoint,
    vk::PipelineLayout,
    u32,
    u32,
    *const vk::DescriptorSet,
    u32,
    *const u32,
);
pub type FnCmdBindVertexBuffers = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    u32,
    *const vk::Buffer,
    *const vk::DeviceSize,
);
pub type FnCmdBindVertexBuffers2 = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    u32,
    *const vk::Buffer,
    *const vk::DeviceSize,
    *const vk::DeviceSize,
    *const vk::DeviceSize,
);
pub type FnCmdBindIndexBuffer =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Buffer, vk::DeviceSize, vk::IndexType);
pub type FnCmdPushConstants = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::PipelineLayout,
    vk::ShaderStageFlags,
    u32,
    u32,
    *const c_void,
);
pub type FnCmdSetViewport =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Viewport);
pub type FnCmdSetScissor =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Rect2D);
pub type FnCmdDraw = unsafe extern "system" fn(vk::CommandBuffer, u32, u32, u32, u32);
pub type FnCmdDrawIndexed = unsafe extern "system" fn(vk::CommandBuffer, u32, u32, u32, i32, u32);
pub type FnCmdDrawIndirect =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Buffer, vk::DeviceSize, u32, u32);
pub type FnCmdDrawIndexedIndirect =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Buffer, vk::DeviceSize, u32, u32);
pub type FnCmdDispatch = unsafe extern "system" fn(vk::CommandBuffer, u32, u32, u32);
pub type FnCmdDispatchIndirect =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Buffer, vk::DeviceSize);
pub type FnCmdCopyBuffer = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Buffer,
    vk::Buffer,
    u32,
    *const vk::BufferCopy,
);
pub type FnCmdCopyBufferToImage = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Buffer,
    vk::Image,
    vk::ImageLayout,
    u32,
    *const vk::BufferImageCopy,
);
pub type FnCmdCopyImageToBuffer = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Image,
    vk::ImageLayout,
    vk::Buffer,
    u32,
    *const vk::BufferImageCopy,
);
pub type FnCmdPipelineBarrier = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::PipelineStageFlags,
    vk::PipelineStageFlags,
    vk::DependencyFlags,
    u32,
    *const vk::MemoryBarrier,
    u32,
    *const vk::BufferMemoryBarrier,
    u32,
    *const vk::ImageMemoryBarrier,
);
pub type FnCmdBeginDebugUtilsLabel =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::DebugUtilsLabelEXT<'a>);
pub type FnCmdEndDebugUtilsLabel = unsafe extern "system" fn(vk::CommandBuffer);
pub type FnCmdInsertDebugUtilsLabel =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::DebugUtilsLabelEXT<'a>);
pub type FnCmdDebugMarkerBegin =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::DebugMarkerMarkerInfoEXT<'a>);
pub type FnCmdDebugMarkerEnd = unsafe extern "system" fn(vk::CommandBuffer);
pub type FnCmdDebugMarkerInsert =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::DebugMarkerMarkerInfoEXT<'a>);
pub type FnCmdExecuteCommands =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::CommandBuffer);
pub type FnQueueSubmit = for<'a> unsafe extern "system" fn(
    vk::Queue,
    u32,
    *const vk::SubmitInfo<'a>,
    vk::Fence,
) -> vk::Result;
pub type FnQueuePresent =
    for<'a> unsafe extern "system" fn(vk::Queue, *const vk::PresentInfoKHR<'a>) -> vk::Result;
pub type FnSetDebugUtilsObjectName = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::DebugUtilsObjectNameInfoEXT<'a>,
) -> vk::Result;
pub type FnDebugMarkerSetObjectName = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::DebugMarkerObjectNameInfoEXT<'a>,
) -> vk::Result;

pub struct DeviceNext {
    pub create_buffer: FnCreateBuffer,
    pub destroy_buffer: FnDestroyBuffer,
    pub create_image: FnCreateImage,
    pub destroy_image: FnDestroyImage,
    pub create_image_view: FnCreateImageView,
    pub destroy_image_view: FnDestroyImageView,
    pub create_sampler: FnCreateSampler,
    pub destroy_sampler: FnDestroySampler,
    pub create_shader_module: FnCreateShaderModule,
    pub destroy_shader_module: FnDestroyShaderModule,
    pub create_render_pass: FnCreateRenderPass,
    pub destroy_render_pass: FnDestroyRenderPass,
    pub create_framebuffer: FnCreateFramebuffer,
    pub destroy_framebuffer: FnDestroyFramebuffer,
    pub create_descriptor_set_layout: FnCreateDescriptorSetLayout,
    pub destroy_descriptor_set_layout: FnDestroyDescriptorSetLayout,
    pub create_pipeline_layout: FnCreatePipelineLayout,
    pub destroy_pipeline_layout: FnDestroyPipelineLayout,
    pub create_graphics_pipelines: FnCreateGraphicsPipelines,
    pub create_compute_pipelines: FnCreateComputePipelines,
    pub destroy_pipeline: FnDestroyPipeline,
    pub allocate_descriptor_sets: FnAllocateDescriptorSets,
    pub update_descriptor_sets: FnUpdateDescriptorSets,
    pub create_swapchain: Option<FnCreateSwapchain>,
    pub destroy_swapchain: Option<FnDestroySwapchain>,
    pub get_swapchain_images: Option<FnGetSwapchainImages>,
    pub get_device_queue: FnGetDeviceQueue,
    pub get_device_queue2: Option<FnGetDeviceQueue2>,
    pub allocate_command_buffers: FnAllocateCommandBuffers,
    pub free_command_buffers: FnFreeCommandBuffers,
    pub reset_command_buffer: FnResetCommandBuffer,
    pub begin_command_buffer: FnBeginCommandBuffer,
    pub end_command_buffer: FnEndCommandBuffer,
    pub cmd_begin_render_pass: FnCmdBeginRenderPass,
    pub cmd_end_render_pass: FnCmdEndRenderPass,
    pub cmd_begin_rendering: Option<FnCmdBeginRendering>,
    pub cmd_end_rendering: Option<FnCmdEndRendering>,
    pub cmd_bind_pipeline: FnCmdBindPipeline,
    pub cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
    pub cmd_bind_vertex_buffers: FnCmdBindVertexBuffers,
    pub cmd_bind_vertex_buffers2: Option<FnCmdBindVertexBuffers2>,
    pub cmd_bind_index_buffer: FnCmdBindIndexBuffer,
    pub cmd_push_constants: FnCmdPushConstants,
    pub cmd_set_viewport: FnCmdSetViewport,
    pub cmd_set_scissor: FnCmdSetScissor,
    pub cmd_draw: FnCmdDraw,
    pub cmd_draw_indexed: FnCmdDrawIndexed,
    pub cmd_draw_indirect: FnCmdDrawIndirect,
    pub cmd_draw_indexed_indirect: FnCmdDrawIndexedIndirect,
    pub cmd_dispatch: FnCmdDispatch,
    pub cmd_dispatch_indirect: FnCmdDispatchIndirect,
    pub cmd_copy_buffer: FnCmdCopyBuffer,
    pub cmd_copy_buffer_to_image: FnCmdCopyBufferToImage,
    pub cmd_copy_image_to_buffer: FnCmdCopyImageToBuffer,
    pub cmd_pipeline_barrier: FnCmdPipelineBarrier,
    pub cmd_begin_debug_utils_label: Option<FnCmdBeginDebugUtilsLabel>,
    pub cmd_end_debug_utils_label: Option<FnCmdEndDebugUtilsLabel>,
    pub cmd_insert_debug_utils_label: Option<FnCmdInsertDebugUtilsLabel>,
    pub cmd_debug_marker_begin: Option<FnCmdDebugMarkerBegin>,
    pub cmd_debug_marker_end: Option<FnCmdDebugMarkerEnd>,
    pub cmd_debug_marker_insert: Option<FnCmdDebugMarkerInsert>,
    pub cmd_execute_commands: FnCmdExecuteCommands,
    pub queue_submit: FnQueueSubmit,
    pub queue_present: Option<FnQueuePresent>,
    pub set_debug_utils_object_name: Option<FnSetDebugUtilsObjectName>,
    pub debug_marker_set_object_name: Option<FnDebugMarkerSetObjectName>,
    pub get_device_proc_addr: GetDeviceProcAddr,
}

impl DeviceNext {
    pub unsafe fn load(get_device_proc_addr: GetDeviceProcAddr, device: vk::Device) -> Self {
        unsafe {
            macro_rules! load {
                ($name:literal) => {
                    device_function(get_device_proc_addr, device, $name)
                };
            }
            macro_rules! load_optional {
                ($name:literal) => {
                    device_function_optional(get_device_proc_addr, device, $name)
                };
            }
            Self {
                create_buffer: load!(c"vkCreateBuffer"),
                destroy_buffer: load!(c"vkDestroyBuffer"),
                create_image: load!(c"vkCreateImage"),
                destroy_image: load!(c"vkDestroyImage"),
                create_image_view: load!(c"vkCreateImageView"),
                destroy_image_view: load!(c"vkDestroyImageView"),
                create_sampler: load!(c"vkCreateSampler"),
                destroy_sampler: load!(c"vkDestroySampler"),
                create_shader_module: load!(c"vkCreateShaderModule"),
                destroy_shader_module: load!(c"vkDestroyShaderModule"),
                create_render_pass: load!(c"vkCreateRenderPass"),
                destroy_render_pass: load!(c"vkDestroyRenderPass"),
                create_framebuffer: load!(c"vkCreateFramebuffer"),
                destroy_framebuffer: load!(c"vkDestroyFramebuffer"),
                create_descriptor_set_layout: load!(c"vkCreateDescriptorSetLayout"),
                destroy_descriptor_set_layout: load!(c"vkDestroyDescriptorSetLayout"),
                create_pipeline_layout: load!(c"vkCreatePipelineLayout"),
                destroy_pipeline_layout: load!(c"vkDestroyPipelineLayout"),
                create_graphics_pipelines: load!(c"vkCreateGraphicsPipelines"),
                create_compute_pipelines: load!(c"vkCreateComputePipelines"),
                destroy_pipeline: load!(c"vkDestroyPipeline"),
                allocate_descriptor_sets: load!(c"vkAllocateDescriptorSets"),
                update_descriptor_sets: load!(c"vkUpdateDescriptorSets"),
                create_swapchain: load_optional!(c"vkCreateSwapchainKHR"),
                destroy_swapchain: load_optional!(c"vkDestroySwapchainKHR"),
                get_swapchain_images: load_optional!(c"vkGetSwapchainImagesKHR"),
                get_device_queue: load!(c"vkGetDeviceQueue"),
                get_device_queue2: load_optional!(c"vkGetDeviceQueue2"),
                allocate_command_buffers: load!(c"vkAllocateCommandBuffers"),
                free_command_buffers: load!(c"vkFreeCommandBuffers"),
                reset_command_buffer: load!(c"vkResetCommandBuffer"),
                begin_command_buffer: load!(c"vkBeginCommandBuffer"),
                end_command_buffer: load!(c"vkEndCommandBuffer"),
                cmd_begin_render_pass: load!(c"vkCmdBeginRenderPass"),
                cmd_end_render_pass: load!(c"vkCmdEndRenderPass"),
                cmd_begin_rendering: load_optional!(c"vkCmdBeginRendering"),
                cmd_end_rendering: load_optional!(c"vkCmdEndRendering"),
                cmd_bind_pipeline: load!(c"vkCmdBindPipeline"),
                cmd_bind_descriptor_sets: load!(c"vkCmdBindDescriptorSets"),
                cmd_bind_vertex_buffers: load!(c"vkCmdBindVertexBuffers"),
                cmd_bind_vertex_buffers2: load_optional!(c"vkCmdBindVertexBuffers2"),
                cmd_bind_index_buffer: load!(c"vkCmdBindIndexBuffer"),
                cmd_push_constants: load!(c"vkCmdPushConstants"),
                cmd_set_viewport: load!(c"vkCmdSetViewport"),
                cmd_set_scissor: load!(c"vkCmdSetScissor"),
                cmd_draw: load!(c"vkCmdDraw"),
                cmd_draw_indexed: load!(c"vkCmdDrawIndexed"),
                cmd_draw_indirect: load!(c"vkCmdDrawIndirect"),
                cmd_draw_indexed_indirect: load!(c"vkCmdDrawIndexedIndirect"),
                cmd_dispatch: load!(c"vkCmdDispatch"),
                cmd_dispatch_indirect: load!(c"vkCmdDispatchIndirect"),
                cmd_copy_buffer: load!(c"vkCmdCopyBuffer"),
                cmd_copy_buffer_to_image: load!(c"vkCmdCopyBufferToImage"),
                cmd_copy_image_to_buffer: load!(c"vkCmdCopyImageToBuffer"),
                cmd_pipeline_barrier: load!(c"vkCmdPipelineBarrier"),
                cmd_begin_debug_utils_label: load_optional!(c"vkCmdBeginDebugUtilsLabelEXT"),
                cmd_end_debug_utils_label: load_optional!(c"vkCmdEndDebugUtilsLabelEXT"),
                cmd_insert_debug_utils_label: load_optional!(c"vkCmdInsertDebugUtilsLabelEXT"),
                cmd_debug_marker_begin: load_optional!(c"vkCmdDebugMarkerBeginEXT"),
                cmd_debug_marker_end: load_optional!(c"vkCmdDebugMarkerEndEXT"),
                cmd_debug_marker_insert: load_optional!(c"vkCmdDebugMarkerInsertEXT"),
                cmd_execute_commands: load!(c"vkCmdExecuteCommands"),
                queue_submit: load!(c"vkQueueSubmit"),
                queue_present: load_optional!(c"vkQueuePresentKHR"),
                set_debug_utils_object_name: load_optional!(c"vkSetDebugUtilsObjectNameEXT"),
                debug_marker_set_object_name: load_optional!(c"vkDebugMarkerSetObjectNameEXT"),
                get_device_proc_addr,
            }
        }
    }
}
