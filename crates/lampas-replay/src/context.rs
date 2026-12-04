use std::ffi::CStr;

use ash::vk;
use lampas_frame::Capture;

use crate::error::{Error, check};

pub fn image_layout(raw: u32) -> vk::ImageLayout {
    match vk::ImageLayout::from_raw(raw as i32) {
        vk::ImageLayout::PRESENT_SRC_KHR | vk::ImageLayout::SHARED_PRESENT_KHR => {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
        }
        layout => layout,
    }
}
pub struct Context {
    entry: ash::Entry,
    instance: ash::Instance,
    pub device: ash::Device,
    pub physical: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pub queue_family: u32,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub pool: vk::CommandPool,
    pub name: String,
}

impl Context {
    pub fn create(capture: &Capture) -> Result<Self, Error> {
        let entry =
            unsafe { ash::Entry::load() }.map_err(|error| Error::Loader(error.to_string()))?;
        trace("entry loaded");
        let instance_extensions = unsafe { entry.enumerate_instance_extension_properties(None) }
            .map_err(|source| Error::Vulkan {
                call: "vkEnumerateInstanceExtensionProperties",
                source,
            })?;
        if !instance_extensions.iter().any(|extension| {
            unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) }.to_bytes()
                == b"VK_KHR_surface"
        }) {
            return Err(Error::MissingExtension("VK_KHR_surface"));
        }
        let instance_extension_names: [*const std::ffi::c_char; 1] = [c"VK_KHR_surface".as_ptr()];
        let application = vk::ApplicationInfo::default()
            .application_name(c"lampas replay")
            .application_version(1)
            .engine_name(c"lampas")
            .engine_version(1)
            .api_version(vk::API_VERSION_1_3);
        let instance_info = vk::InstanceCreateInfo::default()
            .application_info(&application)
            .enabled_extension_names(&instance_extension_names);
        let instance =
            unsafe { entry.create_instance(&instance_info, None) }.map_err(|source| {
                Error::Vulkan {
                    call: "vkCreateInstance",
                    source,
                }
            })?;
        trace("instance created");
        let physical = select_physical_device(&instance, capture)?;
        trace("physical device selected");
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        trace(&format!("device {name}"));
        let family = capture
            .queues
            .values()
            .next()
            .map(|queue| queue.family)
            .unwrap_or(0);
        let families = unsafe { instance.get_physical_device_queue_family_properties(physical) };
        if families.get(family as usize).is_none() {
            unsafe { instance.destroy_instance(None) };
            return Err(Error::MissingQueueFamily(family));
        }
        trace("queue family checked");
        let priorities = [1.0f32];
        let queue_info = vk::DeviceQueueCreateInfo::default()
            .queue_family_index(family)
            .queue_priorities(&priorities);
        let extensions = unsafe { instance.enumerate_device_extension_properties(physical) }
            .map_err(|source| Error::Vulkan {
                call: "vkEnumerateDeviceExtensionProperties",
                source,
            })?;
        if !extensions.iter().any(|extension| {
            unsafe { CStr::from_ptr(extension.extension_name.as_ptr()) }.to_bytes()
                == b"VK_KHR_swapchain"
        }) {
            unsafe { instance.destroy_instance(None) };
            return Err(Error::MissingExtension("VK_KHR_swapchain"));
        }
        let extension_names: [*const std::ffi::c_char; 1] = [c"VK_KHR_swapchain".as_ptr()];
        let supported = unsafe { instance.get_physical_device_features(physical) };
        let mut features11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut features13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut query = vk::PhysicalDeviceFeatures2::default()
            .push_next(&mut features11)
            .push_next(&mut features12)
            .push_next(&mut features13);
        unsafe { instance.get_physical_device_features2(physical, &mut query) };
        features11.p_next = std::ptr::null_mut();
        features12.p_next = std::ptr::null_mut();
        features13.p_next = std::ptr::null_mut();
        let separate_depth_stencil_layouts = features12.separate_depth_stencil_layouts;
        let mut features12 = vk::PhysicalDeviceVulkan12Features::default()
            .separate_depth_stencil_layouts(separate_depth_stencil_layouts == vk::TRUE);
        trace("features queried");
        let create_info = vk::DeviceCreateInfo::default()
            .queue_create_infos(std::slice::from_ref(&queue_info))
            .enabled_extension_names(&extension_names)
            .enabled_features(&supported)
            .push_next(&mut features11)
            .push_next(&mut features12)
            .push_next(&mut features13);
        trace("creating device");
        let device =
            unsafe { instance.create_device(physical, &create_info, None) }.map_err(|source| {
                unsafe { instance.destroy_instance(None) };
                Error::Vulkan {
                    call: "vkCreateDevice",
                    source,
                }
            })?;
        trace("device created");
        let queue = unsafe { device.get_device_queue(family, 0) };
        let memory_properties = unsafe { instance.get_physical_device_memory_properties(physical) };
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(family)
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);
        let pool = check("vkCreateCommandPool", unsafe {
            device.create_command_pool(&pool_info, None)
        })?;
        trace("command pool created");
        Ok(Self {
            entry,
            instance,
            device,
            physical,
            queue,
            queue_family: family,
            memory_properties,
            pool,
            name,
        })
    }

    pub fn one_shot(&self, record: impl FnOnce(vk::CommandBuffer)) -> Result<(), Error> {
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(self.pool)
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
        record(buffers[0]);
        check("vkEndCommandBuffer", unsafe {
            self.device.end_command_buffer(buffers[0])
        })?;
        let submit = vk::SubmitInfo::default().command_buffers(&buffers);
        let fence = check("vkCreateFence", unsafe {
            self.device
                .create_fence(&vk::FenceCreateInfo::default(), None)
        })?;
        check("vkQueueSubmit", unsafe {
            self.device.queue_submit(self.queue, &[submit], fence)
        })?;
        check("vkWaitForFences", unsafe {
            self.device.wait_for_fences(&[fence], true, 10_000_000_000)
        })?;
        unsafe {
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.pool, &buffers);
        }
        Ok(())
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
}

impl Drop for Context {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
        let _ = &self.entry;
    }
}

fn select_physical_device(
    instance: &ash::Instance,
    capture: &Capture,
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
    devices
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
        .ok_or(Error::NoPhysicalDevice)
}

pub fn c_string(value: &str) -> std::ffi::CString {
    std::ffi::CString::new(value)
        .unwrap_or_else(|_| std::ffi::CString::new("lampas").expect("lampas"))
}

pub fn raw_clear(bytes: &[u8; 16]) -> vk::ClearValue {
    let mut clear = vk::ClearValue::default();
    unsafe {
        std::ptr::copy_nonoverlapping(
            bytes.as_ptr(),
            std::ptr::from_mut(&mut clear).cast::<u8>(),
            16,
        );
    }
    clear
}

pub fn raw_stage_flags(bits: u32) -> vk::ShaderStageFlags {
    vk::ShaderStageFlags::from_raw(bits)
}

fn trace(message: &str) {
    if std::env::var_os("LAMPAS_REPLAY_TRACE").is_some() {
        eprintln!("lampas replay: {message}");
    }
}
