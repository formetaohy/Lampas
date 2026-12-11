use std::ffi::{CStr, c_char, c_void};

use ash::vk;

pub const STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO: i32 = 47;
pub const STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO: i32 = 48;
pub const VK_LAYER_LINK_INFO: i32 = 0;
pub const VK_LOADER_DATA_CALLBACK: i32 = 1;
pub const LAYER_NEGOTIATE_INTERFACE_STRUCT: u32 = 1;
pub const LOADER_LAYER_INTERFACE_VERSION: u32 = 2;

pub type SetDeviceLoaderData = unsafe extern "system" fn(vk::Device, *mut c_void) -> vk::Result;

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
struct LayerDeviceDataCallback {
    s_type: i32,
    p_next: *const c_void,
    function: i32,
    set_device_loader_data: Option<SetDeviceLoaderData>,
}

pub unsafe fn find_device_loader_data_callback(
    create_info: *const c_void,
) -> Option<SetDeviceLoaderData> {
    let mut node = create_info.cast::<ChainHeader>();
    while !node.is_null() {
        let header = unsafe { &*node };
        if header.s_type == STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO {
            let info = node.cast::<LayerDeviceDataCallback>();
            if unsafe { (*info).function } == VK_LOADER_DATA_CALLBACK {
                return unsafe { (*info).set_device_loader_data };
            }
        }
        node = header.p_next.cast::<ChainHeader>();
    }
    None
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

pub unsafe fn instance_function_optional<F: Copy>(
    get_instance_proc_addr: GetInstanceProcAddr,
    instance: vk::Instance,
    name: &CStr,
) -> Option<F> {
    let pointer = unsafe { get_instance_proc_addr(instance, name.as_ptr()) }?;
    Some(unsafe { std::mem::transmute_copy(&pointer) })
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

pub unsafe fn chain_find<T>(p_next: *const c_void, s_type: i32) -> Option<*const T> {
    let mut node = p_next.cast::<ChainHeader>();
    while !node.is_null() {
        let header = unsafe { &*node };
        if header.s_type == s_type {
            return Some(node.cast::<T>());
        }
        node = header.p_next.cast::<ChainHeader>();
    }
    None
}

pub unsafe fn chain_each(p_next: *const c_void, mut visit: impl FnMut(i32)) {
    let mut node = p_next.cast::<ChainHeader>();
    while !node.is_null() {
        let header = unsafe { &*node };
        visit(header.s_type);
        node = header.p_next.cast::<ChainHeader>();
    }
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
pub type FnGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut vk::QueueFamilyProperties);
pub type FnGetPhysicalDeviceFeatures2 = unsafe extern "system" fn(vk::PhysicalDevice, *mut c_void);
pub type FnGetPhysicalDeviceProperties2 =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut c_void);
pub type FnGetPhysicalDeviceMemoryProperties2 =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut c_void);
pub type FnGetPhysicalDeviceQueueFamilyProperties2 =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut c_void);
pub type FnGetPhysicalDeviceSparseImageFormatProperties = unsafe extern "system" fn(
    vk::PhysicalDevice,
    vk::Format,
    vk::ImageType,
    vk::SampleCountFlags,
    vk::ImageUsageFlags,
    vk::ImageTiling,
    *mut u32,
    *mut vk::SparseImageFormatProperties,
);

pub type FnGetPhysicalDeviceImageFormatProperties = unsafe extern "system" fn(
    vk::PhysicalDevice,
    vk::Format,
    vk::ImageType,
    vk::ImageTiling,
    vk::ImageUsageFlags,
    vk::ImageCreateFlags,
    *mut vk::ImageFormatProperties,
) -> vk::Result;

#[derive(Clone, Copy)]
pub struct InstanceNext {
    pub instance: vk::Instance,
    pub destroy_instance: FnDestroyInstance,
    pub enumerate_physical_devices: FnEnumeratePhysicalDevices,
    pub get_physical_device_properties: FnGetPhysicalDeviceProperties,
    pub get_physical_device_memory_properties: FnGetPhysicalDeviceMemoryProperties,
    pub get_physical_device_queue_family_properties: FnGetPhysicalDeviceQueueFamilyProperties,
    pub get_physical_device_properties2: Option<FnGetPhysicalDeviceProperties2>,
    pub get_physical_device_features2: Option<FnGetPhysicalDeviceFeatures2>,
    pub get_physical_device_memory_properties2: Option<FnGetPhysicalDeviceMemoryProperties2>,
    pub get_physical_device_queue_family_properties2:
        Option<FnGetPhysicalDeviceQueueFamilyProperties2>,
    pub get_physical_device_format_properties: FnGetPhysicalDeviceFormatProperties,
    pub get_physical_device_image_format_properties: FnGetPhysicalDeviceImageFormatProperties,
    pub get_physical_device_sparse_image_format_properties:
        FnGetPhysicalDeviceSparseImageFormatProperties,
    pub get_physical_device_image_format_properties2:
        Option<FnGetPhysicalDeviceImageFormatProperties2>,
    pub get_physical_device_surface_capabilities: Option<FnGetPhysicalDeviceSurfaceCapabilities>,
    pub get_physical_device_calibrateable_time_domains:
        Option<FnGetPhysicalDeviceCalibrateableTimeDomains>,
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
            macro_rules! load_alias {
                ($first:literal $(, $rest:literal)*) => {{
                    let pointer = instance_function_optional(get_instance_proc_addr, instance, $first);
                    $(let pointer = pointer.or_else(|| {
                        instance_function_optional(get_instance_proc_addr, instance, $rest)
                    });)*
                    pointer
                }};
            }
            Self {
                instance,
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
                get_physical_device_queue_family_properties: instance_function(
                    get_instance_proc_addr,
                    instance,
                    c"vkGetPhysicalDeviceQueueFamilyProperties",
                ),
                get_physical_device_properties2: load_alias!(
                    c"vkGetPhysicalDeviceProperties2KHR",
                    c"vkGetPhysicalDeviceProperties2"
                ),
                get_physical_device_memory_properties2: load_alias!(
                    c"vkGetPhysicalDeviceMemoryProperties2KHR",
                    c"vkGetPhysicalDeviceMemoryProperties2"
                ),
                get_physical_device_features2: load_alias!(
                    c"vkGetPhysicalDeviceFeatures2KHR",
                    c"vkGetPhysicalDeviceFeatures2"
                ),
                get_physical_device_queue_family_properties2: load_alias!(
                    c"vkGetPhysicalDeviceQueueFamilyProperties2KHR",
                    c"vkGetPhysicalDeviceQueueFamilyProperties2"
                ),
                get_physical_device_format_properties: instance_function(
                    get_instance_proc_addr,
                    instance,
                    c"vkGetPhysicalDeviceFormatProperties",
                ),
                get_physical_device_image_format_properties: instance_function(
                    get_instance_proc_addr,
                    instance,
                    c"vkGetPhysicalDeviceImageFormatProperties",
                ),
                get_physical_device_sparse_image_format_properties: instance_function(
                    get_instance_proc_addr,
                    instance,
                    c"vkGetPhysicalDeviceSparseImageFormatProperties",
                ),
                get_physical_device_image_format_properties2: load_alias!(
                    c"vkGetPhysicalDeviceImageFormatProperties2KHR",
                    c"vkGetPhysicalDeviceImageFormatProperties2"
                ),
                get_physical_device_surface_capabilities: load_alias!(
                    c"vkGetPhysicalDeviceSurfaceCapabilitiesKHR"
                ),
                get_physical_device_calibrateable_time_domains: load_alias!(
                    c"vkGetPhysicalDeviceCalibrateableTimeDomainsKHR",
                    c"vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"
                ),
                get_instance_proc_addr,
            }
        }
    }
}

pub type FnDestroyDevice =
    for<'a> unsafe extern "system" fn(vk::Device, *const vk::AllocationCallbacks<'a>);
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
pub type FnCreateBufferView = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::BufferViewCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::BufferView,
) -> vk::Result;
pub type FnDestroyBufferView = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::BufferView,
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
pub type FnCreateRenderPass2 = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::RenderPassCreateInfo2<'a>,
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
pub type FnFreeDescriptorSets = unsafe extern "system" fn(
    vk::Device,
    vk::DescriptorPool,
    u32,
    *const vk::DescriptorSet,
) -> vk::Result;
pub type FnResetDescriptorPool = unsafe extern "system" fn(
    vk::Device,
    vk::DescriptorPool,
    vk::DescriptorPoolResetFlags,
) -> vk::Result;
pub type FnDestroyDescriptorPool = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::DescriptorPool,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnCreateDescriptorUpdateTemplate = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::DescriptorUpdateTemplateCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::DescriptorUpdateTemplate,
) -> vk::Result;
pub type FnDestroyDescriptorUpdateTemplate = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::DescriptorUpdateTemplate,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnUpdateDescriptorSetWithTemplate = unsafe extern "system" fn(
    vk::Device,
    vk::DescriptorSet,
    vk::DescriptorUpdateTemplate,
    *const c_void,
);
pub type FnCmdPushDescriptorSetWithTemplate = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::DescriptorUpdateTemplate,
    vk::PipelineLayout,
    u32,
    *const c_void,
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
pub type FnAcquireNextImage = unsafe extern "system" fn(
    vk::Device,
    vk::SwapchainKHR,
    u64,
    vk::Semaphore,
    vk::Fence,
    *mut u32,
) -> vk::Result;
pub type FnAcquireNextImage2 = unsafe extern "system" fn(
    vk::Device,
    *const vk::AcquireNextImageInfoKHR<'_>,
    *mut u32,
) -> vk::Result;
pub type FnGetDeviceQueue = unsafe extern "system" fn(vk::Device, u32, u32, *mut vk::Queue);
pub type FnGetDeviceQueue2 =
    unsafe extern "system" fn(vk::Device, *const vk::DeviceQueueInfo2, *mut vk::Queue);
pub type FnAllocateMemory = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::MemoryAllocateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::DeviceMemory,
) -> vk::Result;
pub type FnFreeMemory = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::DeviceMemory,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnBindBufferMemory = unsafe extern "system" fn(
    vk::Device,
    vk::Buffer,
    vk::DeviceMemory,
    vk::DeviceSize,
) -> vk::Result;
pub type FnBindImageMemory = unsafe extern "system" fn(
    vk::Device,
    vk::Image,
    vk::DeviceMemory,
    vk::DeviceSize,
) -> vk::Result;
pub type FnBindBufferMemory2 = for<'a> unsafe extern "system" fn(
    vk::Device,
    u32,
    *const vk::BindBufferMemoryInfo<'a>,
) -> vk::Result;
pub type FnBindImageMemory2 = for<'a> unsafe extern "system" fn(
    vk::Device,
    u32,
    *const vk::BindImageMemoryInfo<'a>,
) -> vk::Result;
pub type FnMapMemory = unsafe extern "system" fn(
    vk::Device,
    vk::DeviceMemory,
    vk::DeviceSize,
    vk::DeviceSize,
    vk::MemoryMapFlags,
    *mut *mut c_void,
) -> vk::Result;
pub type FnUnmapMemory = unsafe extern "system" fn(vk::Device, vk::DeviceMemory);
pub type FnFlushMappedMemoryRanges = for<'a> unsafe extern "system" fn(
    vk::Device,
    u32,
    *const vk::MappedMemoryRange<'a>,
) -> vk::Result;
pub type FnInvalidateMappedMemoryRanges = for<'a> unsafe extern "system" fn(
    vk::Device,
    u32,
    *const vk::MappedMemoryRange<'a>,
) -> vk::Result;
pub type FnMapMemory2 = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::MemoryMapInfoKHR<'a>,
    *mut *mut c_void,
) -> vk::Result;
pub type FnUnmapMemory2 =
    for<'a> unsafe extern "system" fn(vk::Device, *const vk::MemoryUnmapInfoKHR<'a>) -> vk::Result;
pub type FnGetMemoryWin32Handle = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::MemoryGetWin32HandleInfoKHR<'a>,
    *mut isize,
) -> vk::Result;
pub type FnGetMemoryFd = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::MemoryGetFdInfoKHR<'a>,
    *mut std::ffi::c_int,
) -> vk::Result;
pub type FnGetMemoryRemoteAddress = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::MemoryGetRemoteAddressInfoNV<'a>,
    *mut c_void,
) -> vk::Result;
pub type FnCreateSemaphore = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::SemaphoreCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::Semaphore,
) -> vk::Result;
pub type FnDestroySemaphore = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::Semaphore,
    *const vk::AllocationCallbacks<'a>,
);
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
pub type FnCmdNextSubpass = unsafe extern "system" fn(vk::CommandBuffer, vk::SubpassContents);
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
pub type FnCmdBindIndexBuffer2 = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Buffer,
    vk::DeviceSize,
    vk::DeviceSize,
    vk::IndexType,
);
pub type FnCmdBeginConditionalRendering = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::ConditionalRenderingBeginInfoEXT<'a>,
);
pub type FnCmdEndConditionalRendering = unsafe extern "system" fn(vk::CommandBuffer);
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
pub type FnCmdSetViewportWithCount =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::Viewport);
pub type FnCmdSetScissorWithCount =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::Rect2D);
pub type FnCmdDraw = unsafe extern "system" fn(vk::CommandBuffer, u32, u32, u32, u32);
pub type FnCmdDrawIndexed = unsafe extern "system" fn(vk::CommandBuffer, u32, u32, u32, i32, u32);
pub type FnCmdDrawIndirect =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Buffer, vk::DeviceSize, u32, u32);
pub type FnCmdDrawIndexedIndirect =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Buffer, vk::DeviceSize, u32, u32);
pub type FnCmdDrawIndirectCount = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Buffer,
    vk::DeviceSize,
    vk::Buffer,
    vk::DeviceSize,
    u32,
    u32,
);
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
pub type FnCmdCopyImage = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Image,
    vk::ImageLayout,
    vk::Image,
    vk::ImageLayout,
    u32,
    *const vk::ImageCopy,
);
pub type FnCmdBlitImage = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Image,
    vk::ImageLayout,
    vk::Image,
    vk::ImageLayout,
    u32,
    *const vk::ImageBlit,
    vk::Filter,
);
pub type FnCmdResolveImage = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Image,
    vk::ImageLayout,
    vk::Image,
    vk::ImageLayout,
    u32,
    *const vk::ImageResolve,
);
pub type FnCmdClearColorImage = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Image,
    vk::ImageLayout,
    *const vk::ClearColorValue,
    u32,
    *const vk::ImageSubresourceRange,
);
pub type FnCmdClearDepthStencilImage = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Image,
    vk::ImageLayout,
    *const vk::ClearDepthStencilValue,
    u32,
    *const vk::ImageSubresourceRange,
);
pub type FnCmdFillBuffer =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Buffer, vk::DeviceSize, vk::DeviceSize, u32);
pub type FnCmdUpdateBuffer = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Buffer,
    vk::DeviceSize,
    vk::DeviceSize,
    *const c_void,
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
pub type FnCmdPipelineBarrier2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::DependencyInfo<'a>);
pub type FnCreateQueryPool = unsafe extern "system" fn(
    vk::Device,
    *const vk::QueryPoolCreateInfo<'_>,
    *const vk::AllocationCallbacks<'_>,
    *mut vk::QueryPool,
) -> vk::Result;
pub type FnDestroyQueryPool =
    unsafe extern "system" fn(vk::Device, vk::QueryPool, *const vk::AllocationCallbacks<'_>);
pub type FnGetQueryPoolResults = unsafe extern "system" fn(
    vk::Device,
    vk::QueryPool,
    u32,
    u32,
    usize,
    *mut c_void,
    vk::DeviceSize,
    vk::QueryResultFlags,
) -> vk::Result;
pub type FnCmdResetQueryPool =
    unsafe extern "system" fn(vk::CommandBuffer, vk::QueryPool, u32, u32);
pub type FnCmdBeginQuery =
    unsafe extern "system" fn(vk::CommandBuffer, vk::QueryPool, u32, vk::QueryControlFlags);
pub type FnCreateShaders = unsafe extern "system" fn(
    vk::Device,
    u32,
    *const vk::ShaderCreateInfoEXT<'_>,
    *const vk::AllocationCallbacks<'_>,
    *mut vk::ShaderEXT,
) -> vk::Result;
pub type FnDestroyShader =
    unsafe extern "system" fn(vk::Device, vk::ShaderEXT, *const vk::AllocationCallbacks<'_>);
pub type FnCmdBindShaders = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::ShaderStageFlags,
    *const vk::ShaderEXT,
);
pub type FnCmdEndQuery = unsafe extern "system" fn(vk::CommandBuffer, vk::QueryPool, u32);
pub type FnCmdBeginQueryIndexed =
    unsafe extern "system" fn(vk::CommandBuffer, vk::QueryPool, u32, vk::QueryControlFlags, u32);
pub type FnCmdEndQueryIndexed =
    unsafe extern "system" fn(vk::CommandBuffer, vk::QueryPool, u32, u32);
pub type FnCmdWriteTimestamp =
    unsafe extern "system" fn(vk::CommandBuffer, vk::PipelineStageFlags, vk::QueryPool, u32);
pub type FnCmdWriteTimestamp2 =
    unsafe extern "system" fn(vk::CommandBuffer, vk::PipelineStageFlags2, vk::QueryPool, u32);
pub type FnCmdCopyQueryPoolResults = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::QueryPool,
    u32,
    u32,
    vk::Buffer,
    vk::DeviceSize,
    vk::DeviceSize,
    vk::QueryResultFlags,
);
pub type FnCmdSetEvent =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Event, vk::PipelineStageFlags);
pub type FnCmdSetEvent2 =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Event, *const vk::DependencyInfo<'_>);
pub type FnCmdResetEvent =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Event, vk::PipelineStageFlags);
pub type FnCmdResetEvent2 =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Event, vk::PipelineStageFlags2);
pub type FnCmdWaitEvents = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::Event,
    vk::PipelineStageFlags,
    vk::PipelineStageFlags,
    u32,
    *const vk::MemoryBarrier,
    u32,
    *const vk::BufferMemoryBarrier,
    u32,
    *const vk::ImageMemoryBarrier,
);
pub type FnCmdWaitEvents2 = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::Event,
    *const vk::DependencyInfo<'_>,
);
pub type FnResetCommandPool =
    unsafe extern "system" fn(vk::Device, vk::CommandPool, vk::CommandPoolResetFlags) -> vk::Result;
pub type FnCreateEvent = unsafe extern "system" fn(
    vk::Device,
    *const vk::EventCreateInfo<'_>,
    *const vk::AllocationCallbacks<'_>,
    *mut vk::Event,
) -> vk::Result;
pub type FnDestroyEvent =
    unsafe extern "system" fn(vk::Device, vk::Event, *const vk::AllocationCallbacks<'_>);
pub type FnSetEvent = unsafe extern "system" fn(vk::Device, vk::Event) -> vk::Result;
pub type FnResetEvent = unsafe extern "system" fn(vk::Device, vk::Event) -> vk::Result;
pub type FnResetQueryPool = unsafe extern "system" fn(vk::Device, vk::QueryPool, u32, u32);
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
pub type FnCmdSetDiscardRectangle =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Rect2D);
pub type FnCmdSetExclusiveScissor =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Rect2D);
pub type FnCmdSetViewportWScaling =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::ViewportWScalingNV);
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
pub type FnCmdSetExclusiveScissorEnable =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Bool32);
pub type FnCmdSetCoverageModulationMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::CoverageModulationModeNV);
pub type FnCmdSetCoverageReductionMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::CoverageReductionModeNV);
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
pub type FnCmdSetDeviceMask = unsafe extern "system" fn(vk::CommandBuffer, u32);
pub type FnCmdSetRayTracingPipelineStackSize = unsafe extern "system" fn(vk::CommandBuffer, u32);
pub type FnCmdWriteAccelerationStructuresProperties = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::AccelerationStructureKHR,
    vk::QueryType,
    vk::QueryPool,
    u32,
);
pub type FnEnumerateDeviceExtensionProperties = for<'a> unsafe extern "system" fn(
    vk::PhysicalDevice,
    *const c_char,
    *mut u32,
    *mut vk::ExtensionProperties,
) -> vk::Result;
pub type FnGetPhysicalDeviceCalibrateableTimeDomains =
    unsafe extern "system" fn(vk::PhysicalDevice, *mut u32, *mut i32) -> vk::Result;
pub type FnGetImageSubresourceLayout = unsafe extern "system" fn(
    vk::Device,
    vk::Image,
    *const vk::ImageSubresource,
    *mut vk::SubresourceLayout,
);
pub type FnGetImageMemoryRequirements =
    unsafe extern "system" fn(vk::Device, vk::Image, *mut vk::MemoryRequirements);
pub type FnGetBufferMemoryRequirements =
    unsafe extern "system" fn(vk::Device, vk::Buffer, *mut vk::MemoryRequirements);
pub type FnGetImageSparseMemoryRequirements = unsafe extern "system" fn(
    vk::Device,
    vk::Image,
    *mut u32,
    *mut vk::SparseImageMemoryRequirements,
);
pub type FnGetCalibratedTimestamps = unsafe extern "system" fn(
    vk::Device,
    u32,
    *const vk::CalibratedTimestampInfoKHR<'_>,
    *mut u64,
    *mut u64,
) -> vk::Result;
pub type FnGetPhysicalDeviceFormatProperties =
    unsafe extern "system" fn(vk::PhysicalDevice, vk::Format, *mut vk::FormatProperties);
pub type FnGetPhysicalDeviceImageFormatProperties2 =
    unsafe extern "system" fn(vk::PhysicalDevice, *const c_void, *mut c_void) -> vk::Result;
pub type FnGetPhysicalDeviceSurfaceCapabilities = for<'a> unsafe extern "system" fn(
    vk::PhysicalDevice,
    vk::SurfaceKHR,
    *mut vk::SurfaceCapabilitiesKHR,
) -> vk::Result;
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
pub type FnQueueBindSparse = for<'a> unsafe extern "system" fn(
    vk::Queue,
    u32,
    *const vk::BindSparseInfo<'a>,
    vk::Fence,
) -> vk::Result;
pub type FnQueueSubmit2 = for<'a> unsafe extern "system" fn(
    vk::Queue,
    u32,
    *const vk::SubmitInfo2<'a>,
    vk::Fence,
) -> vk::Result;
pub type FnQueuePresent =
    for<'a> unsafe extern "system" fn(vk::Queue, *const vk::PresentInfoKHR<'a>) -> vk::Result;
pub type FnQueueWaitIdle = unsafe extern "system" fn(vk::Queue) -> vk::Result;
pub type FnDeviceWaitIdle = unsafe extern "system" fn(vk::Device) -> vk::Result;
pub type FnCreateFence = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::FenceCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::Fence,
) -> vk::Result;
pub type FnDestroyFence =
    for<'a> unsafe extern "system" fn(vk::Device, vk::Fence, *const vk::AllocationCallbacks<'a>);
pub type FnWaitForFences =
    unsafe extern "system" fn(vk::Device, u32, *const vk::Fence, vk::Bool32, u64) -> vk::Result;
pub type FnWaitSemaphores = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::SemaphoreWaitInfo<'a>,
    u64,
) -> vk::Result;
pub type FnGetFenceStatus = unsafe extern "system" fn(vk::Device, vk::Fence) -> vk::Result;
pub type FnResetFences = unsafe extern "system" fn(vk::Device, u32, *const vk::Fence) -> vk::Result;
pub type FnGetEventStatus = unsafe extern "system" fn(vk::Device, vk::Event) -> vk::Result;
pub type FnWaitForEvents =
    unsafe extern "system" fn(vk::Device, u32, *const vk::Event, vk::Bool32, u64) -> vk::Result;
pub type FnGetSemaphoreCounterValue =
    unsafe extern "system" fn(vk::Device, vk::Semaphore, *mut u64) -> vk::Result;
pub type FnSignalSemaphore =
    for<'a> unsafe extern "system" fn(vk::Device, *const vk::SemaphoreSignalInfo<'a>) -> vk::Result;
pub type FnSetDebugUtilsObjectName = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::DebugUtilsObjectNameInfoEXT<'a>,
) -> vk::Result;
pub type FnDebugMarkerSetObjectName = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::DebugMarkerObjectNameInfoEXT<'a>,
) -> vk::Result;
pub type FnCmdBeginRenderPass2 = for<'a, 'b> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::RenderPassBeginInfo<'a>,
    *const vk::SubpassBeginInfo<'b>,
);
pub type FnCmdNextSubpass2 = for<'a, 'b> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::SubpassBeginInfo<'a>,
    *const vk::SubpassEndInfo<'b>,
);
pub type FnCmdEndRenderPass2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::SubpassEndInfo<'a>);
pub type FnCmdCopyBuffer2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::CopyBufferInfo2<'a>);
pub type FnCmdCopyImage2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::CopyImageInfo2<'a>);
pub type FnCmdCopyBufferToImage2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::CopyBufferToImageInfo2<'a>);
pub type FnCmdCopyImageToBuffer2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::CopyImageToBufferInfo2<'a>);
pub type FnCmdBlitImage2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::BlitImageInfo2<'a>);
pub type FnCmdResolveImage2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::ResolveImageInfo2<'a>);
pub type FnCmdClearAttachments = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::ClearAttachment,
    u32,
    *const vk::ClearRect,
);
pub type FnCmdSetCullMode = unsafe extern "system" fn(vk::CommandBuffer, vk::CullModeFlags);
pub type FnCmdSetFrontFace = unsafe extern "system" fn(vk::CommandBuffer, vk::FrontFace);
pub type FnCmdSetPrimitiveTopology =
    unsafe extern "system" fn(vk::CommandBuffer, vk::PrimitiveTopology);
pub type FnCmdSetDepthCompareOp = unsafe extern "system" fn(vk::CommandBuffer, vk::CompareOp);
pub type FnCmdSetDepthBias = unsafe extern "system" fn(vk::CommandBuffer, f32, f32, f32);
pub type FnCmdSetStencilOp = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::StencilFaceFlags,
    vk::StencilOp,
    vk::StencilOp,
    vk::StencilOp,
    vk::CompareOp,
);
pub type FnCmdSetStencilMask =
    unsafe extern "system" fn(vk::CommandBuffer, vk::StencilFaceFlags, u32);
pub type FnCmdSetBlendConstants = unsafe extern "system" fn(vk::CommandBuffer, *const [f32; 4]);
pub type FnCmdSetDepthBounds = unsafe extern "system" fn(vk::CommandBuffer, f32, f32);
pub type FnCmdSetLogicOp = unsafe extern "system" fn(vk::CommandBuffer, vk::LogicOp);
pub type FnCmdSetLineWidth = unsafe extern "system" fn(vk::CommandBuffer, f32);
pub type FnCmdSetColorWriteEnableEXT =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::Bool32);
pub type FnCmdDispatchBase =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, u32, u32, u32, u32);
pub type FnCmdDrawMeshTasks = unsafe extern "system" fn(vk::CommandBuffer, u32, u32, u32);
pub type FnCmdDrawMeshTasksNv = unsafe extern "system" fn(vk::CommandBuffer, u32, u32);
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
pub type FnCmdPushDescriptorSet = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::PipelineBindPoint,
    vk::PipelineLayout,
    u32,
    u32,
    *const vk::WriteDescriptorSet<'a>,
);
pub type FnCmdPushDescriptorSet2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::PushDescriptorSetInfoKHR<'a>);
pub type FnCmdPushDescriptorSetWithTemplate2 = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::PushDescriptorSetWithTemplateInfoKHR<'a>,
);
pub type FnCmdPushConstants2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::PushConstantsInfoKHR<'a>);
pub type FnCmdEndRendering2 = unsafe extern "system" fn(vk::CommandBuffer, *const c_void);
pub type FnCmdBindDescriptorSets2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::BindDescriptorSetsInfoKHR<'a>);
pub type FnCmdTraceRays = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::StridedDeviceAddressRegionKHR,
    *const vk::StridedDeviceAddressRegionKHR,
    *const vk::StridedDeviceAddressRegionKHR,
    *const vk::StridedDeviceAddressRegionKHR,
    u32,
    u32,
    u32,
);
pub type FnCmdBuildAccelerationStructureNv = unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::AccelerationStructureInfoNV<'_>,
    vk::Buffer,
    vk::DeviceSize,
    vk::Bool32,
    vk::AccelerationStructureNV,
    vk::AccelerationStructureNV,
    vk::Buffer,
    vk::DeviceSize,
);
pub type FnCmdCopyAccelerationStructureNv = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::AccelerationStructureNV,
    vk::AccelerationStructureNV,
    vk::CopyAccelerationStructureModeKHR,
);
pub type FnCmdWriteAccelerationStructuresPropertiesNv = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::AccelerationStructureNV,
    vk::QueryType,
    vk::QueryPool,
    u32,
);
pub type FnCmdBindPipelineShaderGroupNv =
    unsafe extern "system" fn(vk::CommandBuffer, vk::PipelineBindPoint, vk::Pipeline, u32);
pub type FnCmdTraceRaysNv = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Buffer,
    vk::DeviceSize,
    vk::Buffer,
    vk::DeviceSize,
    vk::DeviceSize,
    vk::Buffer,
    vk::DeviceSize,
    vk::DeviceSize,
    vk::Buffer,
    vk::DeviceSize,
    vk::DeviceSize,
    u32,
    u32,
    u32,
);
pub type FnCmdBuildAccelerationStructures = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::AccelerationStructureBuildGeometryInfoKHR<'a>,
    *const *const vk::AccelerationStructureBuildRangeInfoKHR,
);
pub type FnCmdBuildAccelerationStructuresIndirect = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::AccelerationStructureBuildGeometryInfoKHR<'a>,
    *const vk::DeviceAddress,
    *const u32,
    *const *const u32,
);
pub type FnCmdCopyAccelerationStructure = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::CopyAccelerationStructureInfoKHR<'a>,
);
pub type FnCmdCopyAccelerationStructureToMemory = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::CopyAccelerationStructureToMemoryInfoKHR<'a>,
);
pub type FnCmdCopyMemoryToAccelerationStructure = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::CopyMemoryToAccelerationStructureInfoKHR<'a>,
);
pub type FnCmdTraceRaysIndirect = unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::StridedDeviceAddressRegionKHR,
    *const vk::StridedDeviceAddressRegionKHR,
    *const vk::StridedDeviceAddressRegionKHR,
    *const vk::StridedDeviceAddressRegionKHR,
    vk::DeviceAddress,
);
pub type FnCmdTraceRaysIndirect2 = unsafe extern "system" fn(vk::CommandBuffer, vk::DeviceAddress);
pub type FnCreateAccelerationStructure = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::AccelerationStructureCreateInfoKHR<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::AccelerationStructureKHR,
) -> vk::Result;
pub type FnDestroyAccelerationStructure = unsafe extern "system" fn(
    vk::Device,
    vk::AccelerationStructureKHR,
    *const vk::AllocationCallbacks<'_>,
);
pub type FnGetAccelerationStructureDeviceAddress = unsafe extern "system" fn(
    vk::Device,
    *const vk::AccelerationStructureDeviceAddressInfoKHR<'_>,
) -> vk::DeviceAddress;
pub type FnGetBufferDeviceAddress = unsafe extern "system" fn(
    vk::Device,
    *const vk::BufferDeviceAddressInfo<'_>,
) -> vk::DeviceAddress;
pub type FnCreateRayTracingPipelines = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::DeferredOperationKHR,
    vk::PipelineCache,
    u32,
    *const vk::RayTracingPipelineCreateInfoKHR<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::Pipeline,
) -> vk::Result;
pub type FnGetRayTracingShaderGroupHandles = unsafe extern "system" fn(
    vk::Device,
    vk::Pipeline,
    u32,
    u32,
    usize,
    *mut std::ffi::c_void,
) -> vk::Result;
pub type FnBuildAccelerationStructures = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::DeferredOperationKHR,
    u32,
    *const vk::AccelerationStructureBuildGeometryInfoKHR<'a>,
    *const *const vk::AccelerationStructureBuildRangeInfoKHR,
) -> vk::Result;
pub type FnCopyAccelerationStructure = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::DeferredOperationKHR,
    *const vk::CopyAccelerationStructureInfoKHR<'a>,
) -> vk::Result;
pub type FnCopyAccelerationStructureToMemory = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::DeferredOperationKHR,
    *const vk::CopyAccelerationStructureToMemoryInfoKHR<'a>,
) -> vk::Result;
pub type FnCopyMemoryToAccelerationStructure = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::DeferredOperationKHR,
    *const vk::CopyMemoryToAccelerationStructureInfoKHR<'a>,
) -> vk::Result;
pub type FnGetRayTracingCaptureReplayShaderGroupHandles = unsafe extern "system" fn(
    vk::Device,
    vk::Pipeline,
    u32,
    u32,
    usize,
    *mut std::ffi::c_void,
) -> vk::Result;
pub type FnCreateCommandPool = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::CommandPoolCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::CommandPool,
) -> vk::Result;
pub type FnDestroyCommandPool = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::CommandPool,
    *const vk::AllocationCallbacks<'a>,
);
pub type FnCreateSamplerYcbcrConversion = for<'a> unsafe extern "system" fn(
    vk::Device,
    *const vk::SamplerYcbcrConversionCreateInfo<'a>,
    *const vk::AllocationCallbacks<'a>,
    *mut vk::SamplerYcbcrConversion,
) -> vk::Result;
pub type FnDestroySamplerYcbcrConversion = for<'a> unsafe extern "system" fn(
    vk::Device,
    vk::SamplerYcbcrConversion,
    *const vk::AllocationCallbacks<'a>,
);

pub type FnGetDescriptorSetLayoutSize =
    unsafe extern "system" fn(vk::Device, vk::DescriptorSetLayout, *mut vk::DeviceSize);
pub type FnGetDescriptorSetLayoutBindingOffset =
    unsafe extern "system" fn(vk::Device, vk::DescriptorSetLayout, u32, *mut vk::DeviceSize);
pub type FnGetDescriptor =
    unsafe extern "system" fn(vk::Device, *const vk::DescriptorGetInfoEXT<'_>, usize, *mut c_void);
pub type FnCmdBindDescriptorBuffers = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::DescriptorBufferBindingInfoEXT<'_>,
);
pub type FnCmdSetDescriptorBufferOffsets = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::PipelineBindPoint,
    vk::PipelineLayout,
    u32,
    u32,
    *const u32,
    *const vk::DeviceSize,
);
pub type FnTransitionImageLayout = unsafe extern "system" fn(
    vk::Device,
    u32,
    *const vk::HostImageLayoutTransitionInfoEXT<'_>,
) -> vk::Result;
pub type FnCopyImageToMemory =
    unsafe extern "system" fn(vk::Device, *const vk::CopyImageToMemoryInfoEXT<'_>) -> vk::Result;
pub type FnCopyMemoryToImage =
    unsafe extern "system" fn(vk::Device, *const vk::CopyMemoryToImageInfoEXT<'_>) -> vk::Result;
pub type FnCopyImageToImage =
    unsafe extern "system" fn(vk::Device, *const vk::CopyImageToImageInfoEXT<'_>) -> vk::Result;

pub struct DeviceNext {
    pub device: vk::Device,
    pub destroy_device: FnDestroyDevice,
    pub create_buffer: FnCreateBuffer,
    pub destroy_buffer: FnDestroyBuffer,
    pub create_image: FnCreateImage,
    pub destroy_image: FnDestroyImage,
    pub create_image_view: FnCreateImageView,
    pub destroy_image_view: FnDestroyImageView,
    pub create_sampler: FnCreateSampler,
    pub create_sampler_ycbcr_conversion: Option<FnCreateSamplerYcbcrConversion>,
    pub destroy_sampler_ycbcr_conversion: Option<FnDestroySamplerYcbcrConversion>,
    pub create_buffer_view: FnCreateBufferView,
    pub destroy_buffer_view: FnDestroyBufferView,
    pub destroy_sampler: FnDestroySampler,
    pub create_shader_module: FnCreateShaderModule,
    pub destroy_shader_module: FnDestroyShaderModule,
    pub create_render_pass: FnCreateRenderPass,
    pub create_render_pass2: Option<FnCreateRenderPass2>,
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
    pub free_descriptor_sets: FnFreeDescriptorSets,
    pub reset_descriptor_pool: FnResetDescriptorPool,
    pub destroy_descriptor_pool: FnDestroyDescriptorPool,
    pub create_descriptor_update_template: Option<FnCreateDescriptorUpdateTemplate>,
    pub destroy_descriptor_update_template: Option<FnDestroyDescriptorUpdateTemplate>,
    pub update_descriptor_set_with_template: Option<FnUpdateDescriptorSetWithTemplate>,
    pub cmd_push_descriptor_set_with_template: Option<FnCmdPushDescriptorSetWithTemplate>,
    pub update_descriptor_sets: FnUpdateDescriptorSets,
    pub create_swapchain: Option<FnCreateSwapchain>,
    pub destroy_swapchain: Option<FnDestroySwapchain>,
    pub get_swapchain_images: Option<FnGetSwapchainImages>,
    pub acquire_next_image: Option<FnAcquireNextImage>,
    pub acquire_next_image2: Option<FnAcquireNextImage2>,
    pub get_device_queue: FnGetDeviceQueue,
    pub get_device_queue2: Option<FnGetDeviceQueue2>,
    pub allocate_memory: FnAllocateMemory,
    pub free_memory: FnFreeMemory,
    pub bind_buffer_memory: Option<FnBindBufferMemory>,
    pub bind_image_memory: Option<FnBindImageMemory>,
    pub bind_buffer_memory2: Option<FnBindBufferMemory2>,
    pub bind_image_memory2: Option<FnBindImageMemory2>,
    pub map_memory: FnMapMemory,
    pub unmap_memory: FnUnmapMemory,
    pub flush_mapped_memory_ranges: FnFlushMappedMemoryRanges,
    pub invalidate_mapped_memory_ranges: FnInvalidateMappedMemoryRanges,
    pub map_memory2: Option<FnMapMemory2>,
    pub unmap_memory2: Option<FnUnmapMemory2>,
    pub create_semaphore: FnCreateSemaphore,
    pub destroy_semaphore: FnDestroySemaphore,
    pub allocate_command_buffers: FnAllocateCommandBuffers,
    pub free_command_buffers: FnFreeCommandBuffers,
    pub reset_command_buffer: FnResetCommandBuffer,
    pub begin_command_buffer: FnBeginCommandBuffer,
    pub end_command_buffer: FnEndCommandBuffer,
    pub cmd_begin_render_pass: FnCmdBeginRenderPass,
    pub cmd_next_subpass: FnCmdNextSubpass,
    pub cmd_end_render_pass: FnCmdEndRenderPass,
    pub cmd_begin_rendering: Option<FnCmdBeginRendering>,
    pub cmd_end_rendering: Option<FnCmdEndRendering>,
    pub cmd_bind_pipeline: FnCmdBindPipeline,
    pub cmd_bind_descriptor_sets: FnCmdBindDescriptorSets,
    pub cmd_bind_vertex_buffers: FnCmdBindVertexBuffers,
    pub cmd_bind_vertex_buffers2: Option<FnCmdBindVertexBuffers2>,
    pub cmd_bind_index_buffer: FnCmdBindIndexBuffer,
    pub cmd_bind_index_buffer2: Option<FnCmdBindIndexBuffer2>,
    pub cmd_push_constants: FnCmdPushConstants,
    pub cmd_begin_conditional_rendering: Option<FnCmdBeginConditionalRendering>,
    pub cmd_bind_index_buffer3: Option<crate::address::FnCmdBindIndexBuffer3>,
    pub cmd_bind_vertex_buffers3: Option<crate::address::FnCmdBindVertexBuffers3>,
    pub cmd_copy_memory: Option<crate::address::FnCmdCopyMemory>,
    pub cmd_copy_memory_to_image: Option<crate::address::FnCmdCopyMemoryToImage>,
    pub cmd_copy_image_to_memory: Option<crate::address::FnCmdCopyImageToMemory>,
    pub cmd_copy_query_pool_results_to_memory:
        Option<crate::address::FnCmdCopyQueryPoolResultsToMemory>,
    pub cmd_dispatch_indirect2: Option<crate::address::FnCmdDispatchIndirect2>,
    pub cmd_draw_indirect2: Option<crate::address::FnCmdDrawIndirect2>,
    pub cmd_draw_indexed_indirect2: Option<crate::address::FnCmdDrawIndexedIndirect2>,
    pub cmd_draw_indirect_count2: Option<crate::address::FnCmdDrawIndirectCount2>,
    pub cmd_draw_indexed_indirect_count2: Option<crate::address::FnCmdDrawIndexedIndirectCount2>,
    pub cmd_draw_mesh_tasks_indirect2: Option<crate::address::FnCmdDrawMeshTasksIndirect2>,
    pub cmd_draw_mesh_tasks_indirect_count2:
        Option<crate::address::FnCmdDrawMeshTasksIndirectCount2>,
    pub cmd_fill_memory: Option<crate::address::FnCmdFillMemory>,
    pub cmd_update_memory: Option<crate::address::FnCmdUpdateMemory>,
    pub cmd_begin_conditional_rendering2: Option<crate::address::FnCmdBeginConditionalRendering2>,
    pub cmd_write_marker_to_memory_amd: Option<crate::address::FnCmdWriteMarkerToMemoryAmd>,
    pub create_acceleration_structure2: Option<crate::address::FnCreateAccelerationStructure2>,
    pub cmd_end_conditional_rendering: Option<FnCmdEndConditionalRendering>,
    pub cmd_set_viewport: FnCmdSetViewport,
    pub cmd_set_scissor: FnCmdSetScissor,
    pub cmd_set_viewport_with_count: Option<FnCmdSetViewportWithCount>,
    pub cmd_set_scissor_with_count: Option<FnCmdSetScissorWithCount>,
    pub cmd_draw: FnCmdDraw,
    pub cmd_draw_indexed: FnCmdDrawIndexed,
    pub cmd_draw_indirect: FnCmdDrawIndirect,
    pub cmd_draw_indexed_indirect: FnCmdDrawIndexedIndirect,
    pub cmd_draw_indirect_count: Option<FnCmdDrawIndirectCount>,
    pub cmd_draw_indexed_indirect_count: Option<FnCmdDrawIndirectCount>,
    pub cmd_dispatch: FnCmdDispatch,
    pub cmd_dispatch_indirect: FnCmdDispatchIndirect,
    pub cmd_copy_buffer: FnCmdCopyBuffer,
    pub cmd_copy_image: FnCmdCopyImage,
    pub cmd_blit_image: FnCmdBlitImage,
    pub cmd_resolve_image: FnCmdResolveImage,
    pub cmd_clear_color_image: FnCmdClearColorImage,
    pub cmd_clear_depth_stencil_image: FnCmdClearDepthStencilImage,
    pub cmd_fill_buffer: FnCmdFillBuffer,
    pub cmd_update_buffer: FnCmdUpdateBuffer,
    pub cmd_copy_buffer_to_image: FnCmdCopyBufferToImage,
    pub cmd_copy_image_to_buffer: FnCmdCopyImageToBuffer,
    pub cmd_pipeline_barrier: FnCmdPipelineBarrier,
    pub cmd_pipeline_barrier2: Option<FnCmdPipelineBarrier2>,
    pub cmd_begin_debug_utils_label: Option<FnCmdBeginDebugUtilsLabel>,
    pub cmd_end_debug_utils_label: Option<FnCmdEndDebugUtilsLabel>,
    pub cmd_insert_debug_utils_label: Option<FnCmdInsertDebugUtilsLabel>,
    pub cmd_debug_marker_begin: Option<FnCmdDebugMarkerBegin>,
    pub cmd_debug_marker_end: Option<FnCmdDebugMarkerEnd>,
    pub cmd_debug_marker_insert: Option<FnCmdDebugMarkerInsert>,
    pub cmd_execute_commands: FnCmdExecuteCommands,
    pub queue_submit: FnQueueSubmit,
    pub queue_bind_sparse: FnQueueBindSparse,
    pub queue_submit2: Option<FnQueueSubmit2>,
    pub queue_wait_idle: Option<FnQueueWaitIdle>,
    pub device_wait_idle: FnDeviceWaitIdle,
    pub create_fence: FnCreateFence,
    pub destroy_fence: FnDestroyFence,
    pub wait_for_fences: FnWaitForFences,
    pub reset_fences: FnResetFences,
    pub wait_semaphores: Option<FnWaitSemaphores>,
    pub get_fence_status: FnGetFenceStatus,
    pub get_event_status: FnGetEventStatus,
    pub wait_for_events: Option<FnWaitForEvents>,
    pub get_semaphore_counter_value: Option<FnGetSemaphoreCounterValue>,
    pub signal_semaphore: Option<FnSignalSemaphore>,
    pub queue_present: Option<FnQueuePresent>,
    pub set_debug_utils_object_name: Option<FnSetDebugUtilsObjectName>,
    pub debug_marker_set_object_name: Option<FnDebugMarkerSetObjectName>,
    pub cmd_begin_render_pass2: Option<FnCmdBeginRenderPass2>,
    pub cmd_next_subpass2: Option<FnCmdNextSubpass2>,
    pub cmd_end_render_pass2: Option<FnCmdEndRenderPass2>,
    pub cmd_copy_buffer2: Option<FnCmdCopyBuffer2>,
    pub cmd_copy_image2: Option<FnCmdCopyImage2>,
    pub cmd_copy_buffer_to_image2: Option<FnCmdCopyBufferToImage2>,
    pub cmd_copy_image_to_buffer2: Option<FnCmdCopyImageToBuffer2>,
    pub cmd_blit_image2: Option<FnCmdBlitImage2>,
    pub cmd_resolve_image2: Option<FnCmdResolveImage2>,
    pub cmd_clear_attachments: Option<FnCmdClearAttachments>,
    pub cmd_set_cull_mode: Option<FnCmdSetCullMode>,
    pub cmd_set_front_face: Option<FnCmdSetFrontFace>,
    pub cmd_set_primitive_topology: Option<FnCmdSetPrimitiveTopology>,
    pub cmd_set_primitive_restart_enable: Option<FnCmdSetBool>,
    pub cmd_set_depth_test_enable: Option<FnCmdSetBool>,
    pub cmd_set_depth_write_enable: Option<FnCmdSetBool>,
    pub cmd_set_depth_compare_op: Option<FnCmdSetDepthCompareOp>,
    pub cmd_set_depth_bounds_test_enable: Option<FnCmdSetBool>,
    pub cmd_set_depth_bounds: Option<FnCmdSetDepthBounds>,
    pub cmd_set_depth_bias: Option<FnCmdSetDepthBias>,
    pub cmd_set_depth_bias_enable: Option<FnCmdSetBool>,
    pub cmd_set_stencil_test_enable: Option<FnCmdSetBool>,
    pub cmd_set_stencil_op: Option<FnCmdSetStencilOp>,
    pub cmd_set_stencil_compare_mask: Option<FnCmdSetStencilMask>,
    pub cmd_set_stencil_write_mask: Option<FnCmdSetStencilMask>,
    pub cmd_set_stencil_reference: Option<FnCmdSetStencilMask>,
    pub cmd_set_rasterizer_discard_enable: Option<FnCmdSetBool>,
    pub cmd_set_blend_constants: Option<FnCmdSetBlendConstants>,
    pub cmd_set_logic_op: Option<FnCmdSetLogicOp>,
    pub cmd_set_line_width: Option<FnCmdSetLineWidth>,
    pub cmd_set_color_write_enable: Option<FnCmdSetColorWriteEnableEXT>,
    pub cmd_dispatch_base: Option<FnCmdDispatchBase>,
    pub cmd_draw_mesh_tasks: Option<FnCmdDrawMeshTasks>,
    pub cmd_draw_mesh_tasks_nv: Option<FnCmdDrawMeshTasksNv>,
    pub cmd_draw_mesh_tasks_indirect: Option<FnCmdDrawMeshTasksIndirect>,
    pub cmd_draw_mesh_tasks_indirect_count: Option<FnCmdDrawMeshTasksIndirectCount>,
    pub cmd_push_descriptor_set: Option<FnCmdPushDescriptorSet>,
    pub cmd_push_descriptor_set2: Option<FnCmdPushDescriptorSet2>,
    pub cmd_push_descriptor_set_with_template2: Option<FnCmdPushDescriptorSetWithTemplate2>,
    pub cmd_push_constants2: Option<FnCmdPushConstants2>,
    pub cmd_end_rendering2: Option<FnCmdEndRendering2>,
    pub cmd_bind_descriptor_sets2: Option<FnCmdBindDescriptorSets2>,
    pub cmd_trace_rays: Option<FnCmdTraceRays>,
    pub cmd_trace_rays_nv: Option<FnCmdTraceRaysNv>,
    pub cmd_build_acceleration_structure_nv: Option<FnCmdBuildAccelerationStructureNv>,
    pub cmd_copy_acceleration_structure_nv: Option<FnCmdCopyAccelerationStructureNv>,
    pub cmd_write_acceleration_structures_properties_nv:
        Option<FnCmdWriteAccelerationStructuresPropertiesNv>,
    pub cmd_bind_pipeline_shader_group_nv: Option<FnCmdBindPipelineShaderGroupNv>,
    pub cmd_trace_rays_indirect: Option<FnCmdTraceRaysIndirect>,
    pub cmd_trace_rays_indirect2: Option<FnCmdTraceRaysIndirect2>,
    pub cmd_build_acceleration_structures: Option<FnCmdBuildAccelerationStructures>,
    pub cmd_build_acceleration_structures_indirect:
        Option<FnCmdBuildAccelerationStructuresIndirect>,
    pub cmd_copy_acceleration_structure: Option<FnCmdCopyAccelerationStructure>,
    pub cmd_copy_acceleration_structure_to_memory: Option<FnCmdCopyAccelerationStructureToMemory>,
    pub cmd_copy_memory_to_acceleration_structure: Option<FnCmdCopyMemoryToAccelerationStructure>,
    pub create_acceleration_structure: Option<FnCreateAccelerationStructure>,
    pub destroy_acceleration_structure: Option<FnDestroyAccelerationStructure>,
    pub get_acceleration_structure_device_address: Option<FnGetAccelerationStructureDeviceAddress>,
    pub get_buffer_device_address: Option<FnGetBufferDeviceAddress>,
    pub create_ray_tracing_pipelines: Option<FnCreateRayTracingPipelines>,
    pub get_ray_tracing_shader_group_handles: Option<FnGetRayTracingShaderGroupHandles>,
    pub get_ray_tracing_capture_replay_shader_group_handles:
        Option<FnGetRayTracingCaptureReplayShaderGroupHandles>,
    pub build_acceleration_structures: Option<FnBuildAccelerationStructures>,
    pub copy_acceleration_structure: Option<FnCopyAccelerationStructure>,
    pub copy_acceleration_structure_to_memory: Option<FnCopyAccelerationStructureToMemory>,
    pub copy_memory_to_acceleration_structure: Option<FnCopyMemoryToAccelerationStructure>,
    pub get_memory_win32_handle: Option<FnGetMemoryWin32Handle>,
    pub get_memory_fd: Option<FnGetMemoryFd>,
    pub get_memory_remote_address: Option<FnGetMemoryRemoteAddress>,
    pub create_command_pool: FnCreateCommandPool,
    pub destroy_command_pool: FnDestroyCommandPool,
    pub create_query_pool: FnCreateQueryPool,
    pub destroy_query_pool: FnDestroyQueryPool,
    pub get_query_pool_results: FnGetQueryPoolResults,
    pub create_shaders: Option<FnCreateShaders>,
    pub destroy_shader: Option<FnDestroyShader>,
    pub cmd_bind_shaders: Option<FnCmdBindShaders>,
    pub cmd_reset_query_pool: Option<FnCmdResetQueryPool>,
    pub cmd_begin_query: Option<FnCmdBeginQuery>,
    pub cmd_end_query: Option<FnCmdEndQuery>,
    pub cmd_begin_query_indexed: Option<FnCmdBeginQueryIndexed>,
    pub cmd_end_query_indexed: Option<FnCmdEndQueryIndexed>,
    pub cmd_write_timestamp: Option<FnCmdWriteTimestamp>,
    pub cmd_write_timestamp2: Option<FnCmdWriteTimestamp2>,
    pub cmd_copy_query_pool_results: Option<FnCmdCopyQueryPoolResults>,
    pub cmd_set_event: Option<FnCmdSetEvent>,
    pub cmd_set_event2: Option<FnCmdSetEvent2>,
    pub cmd_reset_event: Option<FnCmdResetEvent>,
    pub cmd_reset_event2: Option<FnCmdResetEvent2>,
    pub cmd_wait_events: Option<FnCmdWaitEvents>,
    pub cmd_wait_events2: Option<FnCmdWaitEvents2>,
    pub reset_command_pool: Option<FnResetCommandPool>,
    pub create_event: FnCreateEvent,
    pub destroy_event: FnDestroyEvent,
    pub set_event: FnSetEvent,
    pub reset_event: FnResetEvent,
    pub reset_query_pool: Option<FnResetQueryPool>,
    pub cmd_set_depth_bias2: Option<FnCmdSetDepthBias2>,
    pub cmd_set_alpha_to_coverage_enable: Option<FnCmdSetBool>,
    pub cmd_set_color_blend_enable: Option<FnCmdSetColorBlendEnable>,
    pub cmd_set_color_blend_equation: Option<FnCmdSetColorBlendEquation>,
    pub cmd_set_logic_op_enable: Option<FnCmdSetBool>,
    pub cmd_set_patch_control_points: Option<FnCmdSetUint>,
    pub cmd_set_tessellation_domain_origin: Option<FnCmdSetTessellationDomainOrigin>,
    pub cmd_set_depth_clip_enable: Option<FnCmdSetBool>,
    pub cmd_set_depth_clip_negative_one_to_one: Option<FnCmdSetBool>,
    pub cmd_set_line_stipple: Option<FnCmdSetLineStipple>,
    pub cmd_set_alpha_to_one_enable: Option<FnCmdSetBool>,
    pub cmd_set_line_stipple_enable: Option<FnCmdSetBool>,
    pub cmd_draw_multi: Option<FnCmdDrawMulti>,
    pub cmd_draw_multi_indexed: Option<FnCmdDrawMultiIndexed>,
    pub cmd_write_buffer_marker: Option<FnCmdWriteBufferMarker>,
    pub cmd_set_polygon_mode: Option<FnCmdSetPolygonMode>,
    pub cmd_set_rasterization_samples: Option<FnCmdSetRasterizationSamples>,
    pub cmd_set_sample_mask: Option<FnCmdSetSampleMask>,
    pub cmd_set_color_write_mask: Option<FnCmdSetColorWriteMask>,
    pub cmd_set_vertex_input: Option<FnCmdSetVertexInput>,
    pub cmd_set_provoking_vertex_mode: Option<FnCmdSetProvokingVertexMode>,
    pub cmd_set_line_rasterization_mode: Option<FnCmdSetLineRasterizationMode>,
    pub cmd_set_sample_locations: Option<FnCmdSetSampleLocations>,
    pub cmd_set_rendering_attachment_locations: Option<FnCmdSetRenderingAttachmentLocations>,
    pub cmd_set_rendering_input_attachment_indices: Option<FnCmdSetRenderingInputAttachmentIndices>,
    pub cmd_set_depth_clamp_enable: Option<FnCmdSetBool>,
    pub cmd_set_rasterization_stream: Option<FnCmdSetUint>,
    pub cmd_set_conservative_rasterization_mode: Option<FnCmdSetConservativeRasterizationMode>,
    pub cmd_set_extra_primitive_overestimation_size:
        Option<FnCmdSetExtraPrimitiveOverestimationSize>,
    pub cmd_set_sample_locations_enable: Option<FnCmdSetBool>,
    pub cmd_set_color_blend_advanced: Option<FnCmdSetColorBlendAdvanced>,
    pub cmd_set_fragment_shading_rate: Option<FnCmdSetFragmentShadingRate>,
    pub cmd_set_device_mask: Option<FnCmdSetDeviceMask>,
    pub cmd_set_ray_tracing_pipeline_stack_size: Option<FnCmdSetRayTracingPipelineStackSize>,
    pub cmd_write_acceleration_structures_properties:
        Option<FnCmdWriteAccelerationStructuresProperties>,
    pub cmd_set_discard_rectangle: Option<FnCmdSetDiscardRectangle>,
    pub cmd_set_discard_rectangle_enable: Option<FnCmdSetBool>,
    pub cmd_set_discard_rectangle_mode: Option<FnCmdSetDiscardRectangleMode>,
    pub cmd_set_exclusive_scissor: Option<FnCmdSetExclusiveScissor>,
    pub cmd_set_exclusive_scissor_enable: Option<FnCmdSetExclusiveScissorEnable>,
    pub cmd_set_viewport_w_scaling: Option<FnCmdSetViewportWScaling>,
    pub cmd_set_viewport_w_scaling_enable: Option<FnCmdSetBool>,
    pub cmd_set_coarse_sample_order: Option<FnCmdSetCoarseSampleOrder>,
    pub cmd_set_coverage_modulation_table: Option<FnCmdSetCoverageModulationTable>,
    pub cmd_set_coverage_modulation_mode: Option<FnCmdSetCoverageModulationMode>,
    pub cmd_set_coverage_modulation_table_enable: Option<FnCmdSetBool>,
    pub cmd_set_coverage_reduction_mode: Option<FnCmdSetCoverageReductionMode>,
    pub get_device_proc_addr: GetDeviceProcAddr,
    pub get_calibrated_timestamps: Option<FnGetCalibratedTimestamps>,
    pub get_image_subresource_layout: Option<FnGetImageSubresourceLayout>,
    pub get_image_memory_requirements: Option<FnGetImageMemoryRequirements>,
    pub get_buffer_memory_requirements: Option<FnGetBufferMemoryRequirements>,
    pub get_image_sparse_memory_requirements: Option<FnGetImageSparseMemoryRequirements>,
    pub get_descriptor_set_layout_size: Option<FnGetDescriptorSetLayoutSize>,
    pub get_descriptor_set_layout_binding_offset: Option<FnGetDescriptorSetLayoutBindingOffset>,
    pub get_descriptor: Option<FnGetDescriptor>,
    pub cmd_bind_descriptor_buffers: Option<FnCmdBindDescriptorBuffers>,
    pub cmd_set_descriptor_buffer_offsets: Option<FnCmdSetDescriptorBufferOffsets>,
    pub transition_image_layout: Option<FnTransitionImageLayout>,
    pub copy_image_to_memory: Option<FnCopyImageToMemory>,
    pub copy_memory_to_image: Option<FnCopyMemoryToImage>,
    pub copy_image_to_image: Option<FnCopyImageToImage>,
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
            macro_rules! load_alias {
                ($first:literal $(, $rest:literal)*) => {{
                    let pointer = load_optional!($first);
                    $(let pointer = pointer.or_else(|| load_optional!($rest));)*
                    pointer
                }};
            }
            Self {
                device,
                destroy_device: load!(c"vkDestroyDevice"),
                create_buffer: load!(c"vkCreateBuffer"),
                destroy_buffer: load!(c"vkDestroyBuffer"),
                create_image: load!(c"vkCreateImage"),
                destroy_image: load!(c"vkDestroyImage"),
                create_image_view: load!(c"vkCreateImageView"),
                destroy_image_view: load!(c"vkDestroyImageView"),
                create_sampler: load!(c"vkCreateSampler"),
                create_sampler_ycbcr_conversion: load_alias!(
                    c"vkCreateSamplerYcbcrConversion",
                    c"vkCreateSamplerYcbcrConversionKHR"
                ),
                destroy_sampler_ycbcr_conversion: load_alias!(
                    c"vkDestroySamplerYcbcrConversion",
                    c"vkDestroySamplerYcbcrConversionKHR"
                ),
                create_buffer_view: load!(c"vkCreateBufferView"),
                destroy_buffer_view: load!(c"vkDestroyBufferView"),
                destroy_sampler: load!(c"vkDestroySampler"),
                create_shader_module: load!(c"vkCreateShaderModule"),
                destroy_shader_module: load!(c"vkDestroyShaderModule"),
                create_render_pass: load!(c"vkCreateRenderPass"),
                create_render_pass2: load_alias!(c"vkCreateRenderPass2", c"vkCreateRenderPass2KHR"),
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
                free_descriptor_sets: load!(c"vkFreeDescriptorSets"),
                reset_descriptor_pool: load!(c"vkResetDescriptorPool"),
                destroy_descriptor_pool: load!(c"vkDestroyDescriptorPool"),
                create_descriptor_update_template: load_alias!(
                    c"vkCreateDescriptorUpdateTemplate",
                    c"vkCreateDescriptorUpdateTemplateKHR"
                ),
                destroy_descriptor_update_template: load_alias!(
                    c"vkDestroyDescriptorUpdateTemplate",
                    c"vkDestroyDescriptorUpdateTemplateKHR"
                ),
                update_descriptor_set_with_template: load_alias!(
                    c"vkUpdateDescriptorSetWithTemplate",
                    c"vkUpdateDescriptorSetWithTemplateKHR"
                ),
                cmd_push_descriptor_set_with_template: load_alias!(
                    c"vkCmdPushDescriptorSetWithTemplateKHR",
                    c"vkCmdPushDescriptorSetWithTemplate"
                ),
                update_descriptor_sets: load!(c"vkUpdateDescriptorSets"),
                create_swapchain: load_optional!(c"vkCreateSwapchainKHR"),
                destroy_swapchain: load_optional!(c"vkDestroySwapchainKHR"),
                get_swapchain_images: load_optional!(c"vkGetSwapchainImagesKHR"),
                acquire_next_image: load_optional!(c"vkAcquireNextImageKHR"),
                acquire_next_image2: load_optional!(c"vkAcquireNextImage2KHR"),
                get_device_queue: load!(c"vkGetDeviceQueue"),
                get_device_queue2: load_optional!(c"vkGetDeviceQueue2"),
                allocate_memory: load!(c"vkAllocateMemory"),
                free_memory: load!(c"vkFreeMemory"),
                bind_buffer_memory: load_optional!(c"vkBindBufferMemory"),
                bind_image_memory: load_optional!(c"vkBindImageMemory"),
                bind_buffer_memory2: load_alias!(c"vkBindBufferMemory2", c"vkBindBufferMemory2KHR"),
                bind_image_memory2: load_alias!(c"vkBindImageMemory2", c"vkBindImageMemory2KHR"),
                map_memory: load!(c"vkMapMemory"),
                unmap_memory: load!(c"vkUnmapMemory"),
                flush_mapped_memory_ranges: load!(c"vkFlushMappedMemoryRanges"),
                invalidate_mapped_memory_ranges: load!(c"vkInvalidateMappedMemoryRanges"),
                map_memory2: load_alias!(c"vkMapMemory2", c"vkMapMemory2KHR"),
                unmap_memory2: load_alias!(c"vkUnmapMemory2", c"vkUnmapMemory2KHR"),
                create_semaphore: load!(c"vkCreateSemaphore"),
                destroy_semaphore: load!(c"vkDestroySemaphore"),
                allocate_command_buffers: load!(c"vkAllocateCommandBuffers"),
                free_command_buffers: load!(c"vkFreeCommandBuffers"),
                reset_command_buffer: load!(c"vkResetCommandBuffer"),
                begin_command_buffer: load!(c"vkBeginCommandBuffer"),
                end_command_buffer: load!(c"vkEndCommandBuffer"),
                cmd_begin_render_pass: load!(c"vkCmdBeginRenderPass"),
                cmd_next_subpass: load!(c"vkCmdNextSubpass"),
                cmd_end_render_pass: load!(c"vkCmdEndRenderPass"),
                cmd_begin_rendering: load_alias!(c"vkCmdBeginRendering", c"vkCmdBeginRenderingKHR"),
                cmd_end_rendering: load_alias!(c"vkCmdEndRendering", c"vkCmdEndRenderingKHR"),
                cmd_bind_pipeline: load!(c"vkCmdBindPipeline"),
                cmd_bind_descriptor_sets: load!(c"vkCmdBindDescriptorSets"),
                cmd_bind_vertex_buffers: load!(c"vkCmdBindVertexBuffers"),
                cmd_bind_vertex_buffers2: load_alias!(
                    c"vkCmdBindVertexBuffers2",
                    c"vkCmdBindVertexBuffers2EXT"
                ),
                cmd_bind_index_buffer: load!(c"vkCmdBindIndexBuffer"),
                cmd_bind_index_buffer2: load_alias!(
                    c"vkCmdBindIndexBuffer2",
                    c"vkCmdBindIndexBuffer2KHR"
                ),
                cmd_push_constants: load!(c"vkCmdPushConstants"),
                cmd_begin_conditional_rendering: load_optional!(
                    c"vkCmdBeginConditionalRenderingEXT"
                ),
                cmd_bind_index_buffer3: load_optional!(c"vkCmdBindIndexBuffer3KHR"),
                cmd_bind_vertex_buffers3: load_optional!(c"vkCmdBindVertexBuffers3KHR"),
                cmd_copy_memory: load_optional!(c"vkCmdCopyMemoryKHR"),
                cmd_copy_memory_to_image: load_optional!(c"vkCmdCopyMemoryToImageKHR"),
                cmd_copy_image_to_memory: load_optional!(c"vkCmdCopyImageToMemoryKHR"),
                cmd_copy_query_pool_results_to_memory: load_optional!(
                    c"vkCmdCopyQueryPoolResultsToMemoryKHR"
                ),
                cmd_dispatch_indirect2: load_optional!(c"vkCmdDispatchIndirect2KHR"),
                cmd_draw_indirect2: load_optional!(c"vkCmdDrawIndirect2KHR"),
                cmd_draw_indexed_indirect2: load_optional!(c"vkCmdDrawIndexedIndirect2KHR"),
                cmd_draw_indirect_count2: load_optional!(c"vkCmdDrawIndirectCount2KHR"),
                cmd_draw_indexed_indirect_count2: load_optional!(
                    c"vkCmdDrawIndexedIndirectCount2KHR"
                ),
                cmd_draw_mesh_tasks_indirect2: load_optional!(c"vkCmdDrawMeshTasksIndirect2EXT"),
                cmd_draw_mesh_tasks_indirect_count2: load_optional!(
                    c"vkCmdDrawMeshTasksIndirectCount2EXT"
                ),
                cmd_fill_memory: load_optional!(c"vkCmdFillMemoryKHR"),
                cmd_update_memory: load_optional!(c"vkCmdUpdateMemoryKHR"),
                cmd_begin_conditional_rendering2: load_optional!(
                    c"vkCmdBeginConditionalRendering2EXT"
                ),
                cmd_write_marker_to_memory_amd: load_optional!(c"vkCmdWriteMarkerToMemoryAMD"),
                create_acceleration_structure2: load_optional!(
                    c"vkCreateAccelerationStructure2KHR"
                ),
                cmd_end_conditional_rendering: load_optional!(c"vkCmdEndConditionalRenderingEXT"),
                cmd_set_viewport: load!(c"vkCmdSetViewport"),
                cmd_set_scissor: load!(c"vkCmdSetScissor"),
                cmd_set_viewport_with_count: load_alias!(
                    c"vkCmdSetViewportWithCount",
                    c"vkCmdSetViewportWithCountEXT"
                ),
                cmd_set_scissor_with_count: load_alias!(
                    c"vkCmdSetScissorWithCount",
                    c"vkCmdSetScissorWithCountEXT"
                ),
                cmd_draw: load!(c"vkCmdDraw"),
                cmd_draw_indexed: load!(c"vkCmdDrawIndexed"),
                cmd_draw_indirect: load!(c"vkCmdDrawIndirect"),
                cmd_draw_indexed_indirect: load!(c"vkCmdDrawIndexedIndirect"),
                cmd_draw_indirect_count: load_alias!(
                    c"vkCmdDrawIndirectCount",
                    c"vkCmdDrawIndirectCountKHR",
                    c"vkCmdDrawIndirectCountAMD"
                ),
                cmd_draw_indexed_indirect_count: load_alias!(
                    c"vkCmdDrawIndexedIndirectCount",
                    c"vkCmdDrawIndexedIndirectCountKHR",
                    c"vkCmdDrawIndexedIndirectCountAMD"
                ),
                cmd_dispatch: load!(c"vkCmdDispatch"),
                cmd_dispatch_indirect: load!(c"vkCmdDispatchIndirect"),
                cmd_copy_buffer: load!(c"vkCmdCopyBuffer"),
                cmd_copy_image: load!(c"vkCmdCopyImage"),
                cmd_blit_image: load!(c"vkCmdBlitImage"),
                cmd_resolve_image: load!(c"vkCmdResolveImage"),
                cmd_clear_color_image: load!(c"vkCmdClearColorImage"),
                cmd_clear_depth_stencil_image: load!(c"vkCmdClearDepthStencilImage"),
                cmd_fill_buffer: load!(c"vkCmdFillBuffer"),
                cmd_update_buffer: load!(c"vkCmdUpdateBuffer"),
                cmd_copy_buffer_to_image: load!(c"vkCmdCopyBufferToImage"),
                cmd_copy_image_to_buffer: load!(c"vkCmdCopyImageToBuffer"),
                cmd_pipeline_barrier: load!(c"vkCmdPipelineBarrier"),
                cmd_pipeline_barrier2: load_alias!(
                    c"vkCmdPipelineBarrier2",
                    c"vkCmdPipelineBarrier2KHR"
                ),
                cmd_begin_debug_utils_label: load_optional!(c"vkCmdBeginDebugUtilsLabelEXT"),
                cmd_end_debug_utils_label: load_optional!(c"vkCmdEndDebugUtilsLabelEXT"),
                cmd_insert_debug_utils_label: load_optional!(c"vkCmdInsertDebugUtilsLabelEXT"),
                cmd_debug_marker_begin: load_optional!(c"vkCmdDebugMarkerBeginEXT"),
                cmd_debug_marker_end: load_optional!(c"vkCmdDebugMarkerEndEXT"),
                cmd_debug_marker_insert: load_optional!(c"vkCmdDebugMarkerInsertEXT"),
                cmd_execute_commands: load!(c"vkCmdExecuteCommands"),
                queue_submit: load!(c"vkQueueSubmit"),
                queue_bind_sparse: load!(c"vkQueueBindSparse"),
                queue_submit2: load_alias!(c"vkQueueSubmit2", c"vkQueueSubmit2KHR"),
                queue_wait_idle: load_optional!(c"vkQueueWaitIdle"),
                device_wait_idle: load!(c"vkDeviceWaitIdle"),
                create_fence: load!(c"vkCreateFence"),
                destroy_fence: load!(c"vkDestroyFence"),
                wait_for_fences: load!(c"vkWaitForFences"),
                reset_fences: load!(c"vkResetFences"),
                wait_semaphores: load_alias!(c"vkWaitSemaphores", c"vkWaitSemaphoresKHR"),
                get_fence_status: load!(c"vkGetFenceStatus"),
                get_event_status: load!(c"vkGetEventStatus"),
                wait_for_events: load_optional!(c"vkWaitForEvents"),
                get_semaphore_counter_value: load_alias!(
                    c"vkGetSemaphoreCounterValue",
                    c"vkGetSemaphoreCounterValueKHR"
                ),
                signal_semaphore: load_alias!(c"vkSignalSemaphore", c"vkSignalSemaphoreKHR"),
                queue_present: load_optional!(c"vkQueuePresentKHR"),
                set_debug_utils_object_name: load_optional!(c"vkSetDebugUtilsObjectNameEXT"),
                debug_marker_set_object_name: load_optional!(c"vkDebugMarkerSetObjectNameEXT"),
                cmd_begin_render_pass2: load_alias!(
                    c"vkCmdBeginRenderPass2",
                    c"vkCmdBeginRenderPass2KHR"
                ),
                cmd_next_subpass2: load_alias!(c"vkCmdNextSubpass2", c"vkCmdNextSubpass2KHR"),
                cmd_end_render_pass2: load_alias!(
                    c"vkCmdEndRenderPass2",
                    c"vkCmdEndRenderPass2KHR"
                ),
                cmd_copy_buffer2: load_alias!(c"vkCmdCopyBuffer2", c"vkCmdCopyBuffer2KHR"),
                cmd_copy_image2: load_alias!(c"vkCmdCopyImage2", c"vkCmdCopyImage2KHR"),
                cmd_copy_buffer_to_image2: load_alias!(
                    c"vkCmdCopyBufferToImage2",
                    c"vkCmdCopyBufferToImage2KHR"
                ),
                cmd_copy_image_to_buffer2: load_alias!(
                    c"vkCmdCopyImageToBuffer2",
                    c"vkCmdCopyImageToBuffer2KHR"
                ),
                cmd_blit_image2: load_alias!(c"vkCmdBlitImage2", c"vkCmdBlitImage2KHR"),
                cmd_resolve_image2: load_alias!(c"vkCmdResolveImage2", c"vkCmdResolveImage2KHR"),
                cmd_clear_attachments: load_optional!(c"vkCmdClearAttachments"),
                cmd_set_cull_mode: load_alias!(c"vkCmdSetCullMode", c"vkCmdSetCullModeEXT"),
                cmd_set_front_face: load_alias!(c"vkCmdSetFrontFace", c"vkCmdSetFrontFaceEXT"),
                cmd_set_primitive_topology: load_alias!(
                    c"vkCmdSetPrimitiveTopology",
                    c"vkCmdSetPrimitiveTopologyEXT"
                ),
                cmd_set_primitive_restart_enable: load_alias!(
                    c"vkCmdSetPrimitiveRestartEnable",
                    c"vkCmdSetPrimitiveRestartEnableEXT"
                ),
                cmd_set_depth_test_enable: load_alias!(
                    c"vkCmdSetDepthTestEnable",
                    c"vkCmdSetDepthTestEnableEXT"
                ),
                cmd_set_depth_write_enable: load_alias!(
                    c"vkCmdSetDepthWriteEnable",
                    c"vkCmdSetDepthWriteEnableEXT"
                ),
                cmd_set_depth_compare_op: load_alias!(
                    c"vkCmdSetDepthCompareOp",
                    c"vkCmdSetDepthCompareOpEXT"
                ),
                cmd_set_depth_bounds_test_enable: load_alias!(
                    c"vkCmdSetDepthBoundsTestEnable",
                    c"vkCmdSetDepthBoundsTestEnableEXT"
                ),
                cmd_set_depth_bounds: load_optional!(c"vkCmdSetDepthBounds"),
                cmd_set_depth_bias: load_optional!(c"vkCmdSetDepthBias"),
                cmd_set_depth_bias_enable: load_alias!(
                    c"vkCmdSetDepthBiasEnable",
                    c"vkCmdSetDepthBiasEnableEXT"
                ),
                cmd_set_stencil_test_enable: load_alias!(
                    c"vkCmdSetStencilTestEnable",
                    c"vkCmdSetStencilTestEnableEXT"
                ),
                cmd_set_stencil_op: load_alias!(c"vkCmdSetStencilOp", c"vkCmdSetStencilOpEXT"),
                cmd_set_stencil_compare_mask: load_alias!(
                    c"vkCmdSetStencilCompareMask",
                    c"vkCmdSetStencilCompareMaskEXT"
                ),
                cmd_set_stencil_write_mask: load_alias!(
                    c"vkCmdSetStencilWriteMask",
                    c"vkCmdSetStencilWriteMaskEXT"
                ),
                cmd_set_stencil_reference: load_alias!(
                    c"vkCmdSetStencilReference",
                    c"vkCmdSetStencilReferenceEXT"
                ),
                cmd_set_rasterizer_discard_enable: load_alias!(
                    c"vkCmdSetRasterizerDiscardEnable",
                    c"vkCmdSetRasterizerDiscardEnableEXT"
                ),
                cmd_set_blend_constants: load_optional!(c"vkCmdSetBlendConstants"),
                cmd_set_logic_op: load_alias!(c"vkCmdSetLogicOp", c"vkCmdSetLogicOpEXT"),
                cmd_set_line_width: load_optional!(c"vkCmdSetLineWidth"),
                cmd_set_color_write_enable: load_optional!(c"vkCmdSetColorWriteEnableEXT"),
                cmd_dispatch_base: load_alias!(c"vkCmdDispatchBase", c"vkCmdDispatchBaseKHR"),
                cmd_draw_mesh_tasks: load_optional!(c"vkCmdDrawMeshTasksEXT"),
                cmd_draw_mesh_tasks_nv: load_optional!(c"vkCmdDrawMeshTasksNV"),
                cmd_draw_mesh_tasks_indirect: load_alias!(
                    c"vkCmdDrawMeshTasksIndirectEXT",
                    c"vkCmdDrawMeshTasksIndirectNV"
                ),
                cmd_draw_mesh_tasks_indirect_count: load_alias!(
                    c"vkCmdDrawMeshTasksIndirectCountEXT",
                    c"vkCmdDrawMeshTasksIndirectCountNV"
                ),
                cmd_push_descriptor_set: load_alias!(
                    c"vkCmdPushDescriptorSetKHR",
                    c"vkCmdPushDescriptorSet"
                ),
                cmd_push_descriptor_set2: load_alias!(
                    c"vkCmdPushDescriptorSet2KHR",
                    c"vkCmdPushDescriptorSet2"
                ),
                cmd_push_descriptor_set_with_template2: load_alias!(
                    c"vkCmdPushDescriptorSetWithTemplate2KHR",
                    c"vkCmdPushDescriptorSetWithTemplate2"
                ),
                cmd_push_constants2: load_alias!(c"vkCmdPushConstants2KHR", c"vkCmdPushConstants2"),
                cmd_end_rendering2: load_alias!(c"vkCmdEndRendering2KHR", c"vkCmdEndRendering2EXT"),
                cmd_bind_descriptor_sets2: load_alias!(
                    c"vkCmdBindDescriptorSets2KHR",
                    c"vkCmdBindDescriptorSets2"
                ),
                cmd_trace_rays: load_optional!(c"vkCmdTraceRaysKHR"),
                cmd_trace_rays_nv: load_optional!(c"vkCmdTraceRaysNV"),
                cmd_build_acceleration_structure_nv: load_optional!(
                    c"vkCmdBuildAccelerationStructureNV"
                ),
                cmd_copy_acceleration_structure_nv: load_optional!(
                    c"vkCmdCopyAccelerationStructureNV"
                ),
                cmd_write_acceleration_structures_properties_nv: load_optional!(
                    c"vkCmdWriteAccelerationStructuresPropertiesNV"
                ),
                cmd_bind_pipeline_shader_group_nv: load_optional!(
                    c"vkCmdBindPipelineShaderGroupNV"
                ),
                cmd_trace_rays_indirect: load_optional!(c"vkCmdTraceRaysIndirectKHR"),
                cmd_trace_rays_indirect2: load_optional!(c"vkCmdTraceRaysIndirect2KHR"),
                cmd_build_acceleration_structures: load_optional!(
                    c"vkCmdBuildAccelerationStructuresKHR"
                ),
                cmd_build_acceleration_structures_indirect: load_optional!(
                    c"vkCmdBuildAccelerationStructuresIndirectKHR"
                ),
                cmd_copy_acceleration_structure: load_optional!(
                    c"vkCmdCopyAccelerationStructureKHR"
                ),
                cmd_copy_acceleration_structure_to_memory: load_optional!(
                    c"vkCmdCopyAccelerationStructureToMemoryKHR"
                ),
                cmd_copy_memory_to_acceleration_structure: load_optional!(
                    c"vkCmdCopyMemoryToAccelerationStructureKHR"
                ),
                create_acceleration_structure: load_optional!(c"vkCreateAccelerationStructureKHR"),
                destroy_acceleration_structure: load_optional!(
                    c"vkDestroyAccelerationStructureKHR"
                ),
                get_acceleration_structure_device_address: load_optional!(
                    c"vkGetAccelerationStructureDeviceAddressKHR"
                ),
                get_buffer_device_address: load_alias!(
                    c"vkGetBufferDeviceAddress",
                    c"vkGetBufferDeviceAddressKHR",
                    c"vkGetBufferDeviceAddressEXT"
                ),
                create_ray_tracing_pipelines: load_optional!(c"vkCreateRayTracingPipelinesKHR"),
                get_ray_tracing_shader_group_handles: load_optional!(
                    c"vkGetRayTracingShaderGroupHandlesKHR"
                ),
                get_ray_tracing_capture_replay_shader_group_handles: load_optional!(
                    c"vkGetRayTracingCaptureReplayShaderGroupHandlesKHR"
                ),
                build_acceleration_structures: load_optional!(c"vkBuildAccelerationStructuresKHR"),
                copy_acceleration_structure: load_optional!(c"vkCopyAccelerationStructureKHR"),
                copy_acceleration_structure_to_memory: load_optional!(
                    c"vkCopyAccelerationStructureToMemoryKHR"
                ),
                copy_memory_to_acceleration_structure: load_optional!(
                    c"vkCopyMemoryToAccelerationStructureKHR"
                ),
                get_memory_win32_handle: load_optional!(c"vkGetMemoryWin32HandleKHR"),
                get_memory_fd: load_optional!(c"vkGetMemoryFdKHR"),
                get_memory_remote_address: load_optional!(c"vkGetMemoryRemoteAddressNV"),
                create_command_pool: load!(c"vkCreateCommandPool"),
                destroy_command_pool: load!(c"vkDestroyCommandPool"),
                create_query_pool: load!(c"vkCreateQueryPool"),
                destroy_query_pool: load!(c"vkDestroyQueryPool"),
                get_query_pool_results: load!(c"vkGetQueryPoolResults"),
                create_shaders: load_optional!(c"vkCreateShadersEXT"),
                destroy_shader: load_optional!(c"vkDestroyShaderEXT"),
                cmd_bind_shaders: load_optional!(c"vkCmdBindShadersEXT"),
                cmd_reset_query_pool: load_optional!(c"vkCmdResetQueryPool"),
                cmd_begin_query: load_optional!(c"vkCmdBeginQuery"),
                cmd_end_query: load_optional!(c"vkCmdEndQuery"),
                cmd_begin_query_indexed: load_optional!(c"vkCmdBeginQueryIndexedEXT"),
                cmd_end_query_indexed: load_optional!(c"vkCmdEndQueryIndexedEXT"),
                cmd_write_timestamp: load_optional!(c"vkCmdWriteTimestamp"),
                cmd_write_timestamp2: load_alias!(
                    c"vkCmdWriteTimestamp2",
                    c"vkCmdWriteTimestamp2KHR"
                ),
                cmd_copy_query_pool_results: load_optional!(c"vkCmdCopyQueryPoolResults"),
                cmd_set_event: load_optional!(c"vkCmdSetEvent"),
                cmd_set_event2: load_alias!(c"vkCmdSetEvent2", c"vkCmdSetEvent2KHR"),
                cmd_reset_event: load_optional!(c"vkCmdResetEvent"),
                cmd_reset_event2: load_alias!(c"vkCmdResetEvent2", c"vkCmdResetEvent2KHR"),
                cmd_wait_events: load_optional!(c"vkCmdWaitEvents"),
                cmd_wait_events2: load_alias!(c"vkCmdWaitEvents2", c"vkCmdWaitEvents2KHR"),
                reset_command_pool: load_optional!(c"vkResetCommandPool"),
                create_event: load!(c"vkCreateEvent"),
                destroy_event: load!(c"vkDestroyEvent"),
                set_event: load!(c"vkSetEvent"),
                reset_event: load!(c"vkResetEvent"),
                reset_query_pool: load_optional!(c"vkResetQueryPool"),
                cmd_set_depth_bias2: load_optional!(c"vkCmdSetDepthBias2EXT"),
                cmd_set_alpha_to_coverage_enable: load_optional!(
                    c"vkCmdSetAlphaToCoverageEnableEXT"
                ),
                cmd_set_color_blend_enable: load_optional!(c"vkCmdSetColorBlendEnableEXT"),
                cmd_set_color_blend_equation: load_optional!(c"vkCmdSetColorBlendEquationEXT"),
                cmd_set_logic_op_enable: load_optional!(c"vkCmdSetLogicOpEnableEXT"),
                cmd_set_patch_control_points: load_optional!(c"vkCmdSetPatchControlPointsEXT"),
                cmd_set_tessellation_domain_origin: load_optional!(
                    c"vkCmdSetTessellationDomainOriginEXT"
                ),
                cmd_set_depth_clip_enable: load_optional!(c"vkCmdSetDepthClipEnableEXT"),
                cmd_set_depth_clip_negative_one_to_one: load_optional!(
                    c"vkCmdSetDepthClipNegativeOneToOneEXT"
                ),
                cmd_set_line_stipple: load_alias!(
                    c"vkCmdSetLineStippleKHR",
                    c"vkCmdSetLineStippleEXT",
                    c"vkCmdSetLineStipple"
                ),
                cmd_set_alpha_to_one_enable: load_optional!(c"vkCmdSetAlphaToOneEnableEXT"),
                cmd_set_line_stipple_enable: load_optional!(c"vkCmdSetLineStippleEnableEXT"),
                cmd_draw_multi: load_optional!(c"vkCmdDrawMultiEXT"),
                cmd_draw_multi_indexed: load_optional!(c"vkCmdDrawMultiIndexedEXT"),
                cmd_write_buffer_marker: load_optional!(c"vkCmdWriteBufferMarkerAMD"),
                cmd_set_polygon_mode: load_optional!(c"vkCmdSetPolygonModeEXT"),
                cmd_set_rasterization_samples: load_optional!(c"vkCmdSetRasterizationSamplesEXT"),
                cmd_set_sample_mask: load_optional!(c"vkCmdSetSampleMaskEXT"),
                cmd_set_color_write_mask: load_optional!(c"vkCmdSetColorWriteMaskEXT"),
                cmd_set_vertex_input: load_optional!(c"vkCmdSetVertexInputEXT"),
                cmd_set_provoking_vertex_mode: load_optional!(c"vkCmdSetProvokingVertexModeEXT"),
                cmd_set_line_rasterization_mode: load_optional!(
                    c"vkCmdSetLineRasterizationModeEXT"
                ),
                cmd_set_sample_locations: load_optional!(c"vkCmdSetSampleLocationsEXT"),
                cmd_set_rendering_attachment_locations: load_alias!(
                    c"vkCmdSetRenderingAttachmentLocationsKHR",
                    c"vkCmdSetRenderingAttachmentLocations"
                ),
                cmd_set_rendering_input_attachment_indices: load_alias!(
                    c"vkCmdSetRenderingInputAttachmentIndicesKHR",
                    c"vkCmdSetRenderingInputAttachmentIndices"
                ),
                cmd_set_depth_clamp_enable: load_optional!(c"vkCmdSetDepthClampEnableEXT"),
                cmd_set_rasterization_stream: load_optional!(c"vkCmdSetRasterizationStreamEXT"),
                cmd_set_conservative_rasterization_mode: load_optional!(
                    c"vkCmdSetConservativeRasterizationModeEXT"
                ),
                cmd_set_extra_primitive_overestimation_size: load_optional!(
                    c"vkCmdSetExtraPrimitiveOverestimationSizeEXT"
                ),
                cmd_set_sample_locations_enable: load_optional!(
                    c"vkCmdSetSampleLocationsEnableEXT"
                ),
                cmd_set_color_blend_advanced: load_optional!(c"vkCmdSetColorBlendAdvancedEXT"),
                cmd_set_fragment_shading_rate: load_optional!(c"vkCmdSetFragmentShadingRateKHR"),
                cmd_set_device_mask: load_alias!(c"vkCmdSetDeviceMask", c"vkCmdSetDeviceMaskKHR"),
                cmd_set_ray_tracing_pipeline_stack_size: load_optional!(
                    c"vkCmdSetRayTracingPipelineStackSizeKHR"
                ),
                cmd_write_acceleration_structures_properties: load_optional!(
                    c"vkCmdWriteAccelerationStructuresPropertiesKHR"
                ),
                cmd_set_discard_rectangle: load_optional!(c"vkCmdSetDiscardRectangleEXT"),
                cmd_set_discard_rectangle_enable: load_optional!(
                    c"vkCmdSetDiscardRectangleEnableEXT"
                ),
                cmd_set_discard_rectangle_mode: load_optional!(c"vkCmdSetDiscardRectangleModeEXT"),
                cmd_set_exclusive_scissor: load_optional!(c"vkCmdSetExclusiveScissorNV"),
                cmd_set_exclusive_scissor_enable: load_optional!(
                    c"vkCmdSetExclusiveScissorEnableNV"
                ),
                cmd_set_viewport_w_scaling: load_optional!(c"vkCmdSetViewportWScalingNV"),
                cmd_set_viewport_w_scaling_enable: load_optional!(
                    c"vkCmdSetViewportWScalingEnableNV"
                ),
                cmd_set_coarse_sample_order: load_optional!(c"vkCmdSetCoarseSampleOrderNV"),
                cmd_set_coverage_modulation_table: load_optional!(
                    c"vkCmdSetCoverageModulationTableNV"
                ),
                cmd_set_coverage_modulation_mode: load_optional!(
                    c"vkCmdSetCoverageModulationModeNV"
                ),
                cmd_set_coverage_modulation_table_enable: load_optional!(
                    c"vkCmdSetCoverageModulationTableEnableNV"
                ),
                cmd_set_coverage_reduction_mode: load_optional!(c"vkCmdSetCoverageReductionModeNV"),
                get_calibrated_timestamps: load_alias!(
                    c"vkGetCalibratedTimestampsKHR",
                    c"vkGetCalibratedTimestampsEXT"
                ),
                get_image_subresource_layout: load_optional!(c"vkGetImageSubresourceLayout"),
                get_image_memory_requirements: load_optional!(c"vkGetImageMemoryRequirements"),
                get_buffer_memory_requirements: load_optional!(c"vkGetBufferMemoryRequirements"),
                get_image_sparse_memory_requirements: load_optional!(
                    c"vkGetImageSparseMemoryRequirements"
                ),
                get_descriptor_set_layout_size: load_optional!(c"vkGetDescriptorSetLayoutSizeEXT"),
                get_descriptor_set_layout_binding_offset: load_optional!(
                    c"vkGetDescriptorSetLayoutBindingOffsetEXT"
                ),
                get_descriptor: load_optional!(c"vkGetDescriptorEXT"),
                cmd_bind_descriptor_buffers: load_optional!(c"vkCmdBindDescriptorBuffersEXT"),
                cmd_set_descriptor_buffer_offsets: load_optional!(
                    c"vkCmdSetDescriptorBufferOffsetsEXT"
                ),
                transition_image_layout: load_alias!(
                    c"vkTransitionImageLayout",
                    c"vkTransitionImageLayoutEXT"
                ),
                copy_image_to_memory: load_alias!(
                    c"vkCopyImageToMemory",
                    c"vkCopyImageToMemoryEXT"
                ),
                copy_memory_to_image: load_alias!(
                    c"vkCopyMemoryToImage",
                    c"vkCopyMemoryToImageEXT"
                ),
                copy_image_to_image: load_alias!(c"vkCopyImageToImage", c"vkCopyImageToImageEXT"),
                get_device_proc_addr,
            }
        }
    }
}
