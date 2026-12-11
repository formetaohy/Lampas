use std::collections::BTreeMap;
use std::ffi::CStr;

use ash::vk;
use lampas_frame::Capture;

use crate::device::{DevicePlan, Profile};
use crate::error::{Error, check};

pub struct Realm {
    pub device: ash::Device,
    pub physical: vk::PhysicalDevice,
    pub acceleration: ash::khr::acceleration_structure::Device,
    pub ray_tracing: ash::khr::ray_tracing_pipeline::Device,
    pub device_address: Option<vk::PFN_vkGetBufferDeviceAddress>,
    pub timeline_commands: Option<crate::transfer::TimelineCommands>,
    pub queues: BTreeMap<u32, vk::Queue>,
    pub pools: BTreeMap<u32, vk::CommandPool>,
    pub upload_family: Option<u32>,
    pub optional: crate::context::OptionalCommands,
    pub pipeline_cache: vk::PipelineCache,
    pub memory_properties: vk::PhysicalDeviceMemoryProperties,
    pub buffer_image_granularity: u64,
    pub timestamp_period: f32,
    pub timestamp_valid_bits: BTreeMap<u32, u32>,
    pub separate_depth_stencil_layouts: bool,
    pub memory_requirements2: bool,
    pub render_pass2: bool,
    pub device_index: usize,
    pub name: String,
}

impl Realm {
    pub fn create(
        entry: &ash::Entry,
        instance: &ash::Instance,
        capture: &Capture,
        device_index: usize,
        buffer_device_address: bool,
        warnings: &mut Vec<String>,
    ) -> Result<Self, Error> {
        let plan = DevicePlan::of(capture, device_index)?;
        Self::create_planned(entry, instance, &plan, buffer_device_address, warnings)
    }

    pub fn create_planned(
        entry: &ash::Entry,
        instance: &ash::Instance,
        plan: &DevicePlan,
        buffer_device_address: bool,
        warnings: &mut Vec<String>,
    ) -> Result<Self, Error> {
        let device_index = plan.device_index;
        let mut profile = plan.profile.clone();
        if buffer_device_address {
            profile.require_buffer_device_address();
        }
        profile.require_timeline_semaphore();
        let physical = select_physical_device(instance, plan, warnings)?;
        trace(&format!("device {device_index} physical selected"));
        let properties = unsafe { instance.get_physical_device_properties(physical) };
        let name = unsafe { CStr::from_ptr(properties.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        trace(&format!("device {name}"));
        if profile.device_api_version() > properties.api_version {
            return Err(Error::CaptureApiVersion {
                captured: version_text(profile.device_api_version()),
                available: version_text(properties.api_version),
            });
        }
        let family_properties =
            unsafe { instance.get_physical_device_queue_family_properties(physical) };
        let mut create_infos: Vec<vk::DeviceQueueCreateInfo<'_>> =
            Vec::with_capacity(profile.queues().len());
        let mut families: BTreeMap<u32, u32> = BTreeMap::new();
        for queue in profile.queues() {
            let available = family_properties
                .get(queue.index as usize)
                .map(|properties| properties.queue_count);
            let Some(available) = available else {
                return Err(Error::MissingQueueFamily(queue.index));
            };
            if queue.queue_count() > available {
                return Err(Error::MissingQueueFamily(queue.index));
            }
            create_infos.push(
                vk::DeviceQueueCreateInfo::default()
                    .queue_family_index(queue.index)
                    .queue_priorities(&queue.priorities),
            );
            families.insert(queue.index, queue.queue_count());
        }
        for info in &plan.queues {
            if families
                .get(&info.family)
                .is_none_or(|count| info.index >= *count)
            {
                return Err(Error::MissingQueue(info.id));
            }
        }
        if families.is_empty() {
            return Err(Error::NoQueue);
        }
        let upload_family = families.keys().copied().find(|family| {
            family_properties[*family as usize]
                .queue_flags
                .contains(vk::QueueFlags::GRAPHICS)
        });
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
        let enabled_extensions = profile.extensions(&available)?;
        let enabled_extension_names: Vec<std::ffi::CString> = enabled_extensions
            .iter()
            .map(|name| crate::context::c_string(name))
            .collect::<Result<_, Error>>()?;
        let enabled_extension_pointers: Vec<*const std::ffi::c_char> = enabled_extension_names
            .iter()
            .map(|extension| extension.as_ptr())
            .collect();
        let unsupported = profile.missing_features(entry, instance, physical)?;
        if !unsupported.is_empty() {
            return Err(Error::UnsupportedFeatures {
                features: unsupported.join(", "),
            });
        }
        let mut chain = profile.chain();
        let core = profile.core_features();
        let mut create_info = vk::DeviceCreateInfo::default()
            .flags(vk::DeviceCreateFlags::from_raw(profile.device_flags()))
            .queue_create_infos(&create_infos)
            .enabled_extension_names(&enabled_extension_pointers);
        create_info.p_enabled_features = core.as_ptr();
        create_info.p_next = chain.head();
        trace("creating device");
        let device =
            unsafe { instance.create_device(physical, &create_info, None) }.map_err(|source| {
                Error::Vulkan {
                    call: "vkCreateDevice",
                    source,
                }
            })?;
        trace("device created");
        match Self::fill(
            instance,
            plan,
            device_index,
            device,
            physical,
            &properties,
            &family_properties,
            &profile,
            &families,
            upload_family,
            name,
        ) {
            Ok(realm) => Ok(realm),
            Err(error) => Err(error),
        }
    }

    fn fill(
        instance: &ash::Instance,
        plan: &DevicePlan,
        device_index: usize,
        device: ash::Device,
        physical: vk::PhysicalDevice,
        properties: &vk::PhysicalDeviceProperties,
        family_properties: &[vk::QueueFamilyProperties],
        profile: &Profile,
        families: &BTreeMap<u32, u32>,
        upload_family: Option<u32>,
        name: String,
    ) -> Result<Self, Error> {
        let cleanup = |device: &ash::Device| unsafe {
            device.destroy_device(None);
        };
        let pipeline_cache = match check("vkCreatePipelineCache", unsafe {
            device.create_pipeline_cache(&vk::PipelineCacheCreateInfo::default(), None)
        }) {
            Ok(cache) => cache,
            Err(error) => {
                cleanup(&device);
                return Err(error);
            }
        };
        let mut queues = BTreeMap::new();
        for (family, count) in families {
            for index in 0..*count {
                let queue = unsafe { device.get_device_queue(*family, index) };
                if let Some(id) = plan
                    .queues
                    .iter()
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
            let pool = match check("vkCreateCommandPool", unsafe {
                device.create_command_pool(&pool_info, None)
            }) {
                Ok(pool) => pool,
                Err(error) => {
                    unsafe {
                        device.destroy_pipeline_cache(pipeline_cache, None);
                        for pool in pools.values() {
                            device.destroy_command_pool(*pool, None);
                        }
                    }
                    cleanup(&device);
                    return Err(error);
                }
            };
            pools.insert(*family, pool);
        }
        trace("command pools created");
        let optional = load_optional(instance, device.handle());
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
        let acceleration = ash::khr::acceleration_structure::Device::new(instance, &device);
        let ray_tracing = ash::khr::ray_tracing_pipeline::Device::new(instance, &device);
        let device_address =
            command_pointer(instance, device.handle(), c"vkGetBufferDeviceAddressKHR")
                .or_else(|| command_pointer(instance, device.handle(), c"vkGetBufferDeviceAddress"))
                .map(|pointer| unsafe { std::mem::transmute(pointer) });
        let timeline_commands = command_pointer(instance, device.handle(), c"vkWaitSemaphores")
            .or_else(|| command_pointer(instance, device.handle(), c"vkWaitSemaphoresKHR"))
            .and_then(|wait| {
                command_pointer(instance, device.handle(), c"vkGetSemaphoreCounterValue")
                    .or_else(|| {
                        command_pointer(instance, device.handle(), c"vkGetSemaphoreCounterValueKHR")
                    })
                    .map(|counter| (wait, counter))
            })
            .map(|(wait, counter)| crate::transfer::TimelineCommands {
                wait: unsafe {
                    std::mem::transmute::<
                        unsafe extern "system" fn(),
                        crate::transfer::FnWaitSemaphores,
                    >(wait)
                },
                counter: unsafe {
                    std::mem::transmute::<
                        unsafe extern "system" fn(),
                        crate::transfer::FnGetSemaphoreCounterValue,
                    >(counter)
                },
            });
        Ok(Self {
            device,
            physical,
            acceleration,
            ray_tracing,
            device_address,
            timeline_commands,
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
            memory_requirements2: profile.memory_requirements2(),
            render_pass2: profile.render_pass2(),
            device_index,
            name,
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
            .find(|queue| {
                capture
                    .queues
                    .get(queue)
                    .is_some_and(|info| info.device as usize == self.device_index)
            })
            .or_else(|| {
                capture
                    .queues
                    .iter()
                    .find(|(_, info)| info.device as usize == self.device_index)
                    .map(|(id, _)| *id)
            })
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
                .find(|(_, info)| {
                    info.device as usize == self.device_index && info.family == family
                })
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

    pub fn acceleration_device(
        &self,
        instance: &ash::Instance,
    ) -> ash::khr::acceleration_structure::Device {
        ash::khr::acceleration_structure::Device::new(instance, &self.device)
    }

    pub fn buffer_address(
        &self,
        info: &vk::BufferDeviceAddressInfo<'_>,
    ) -> Result<vk::DeviceAddress, Error> {
        let address_of = self.device_address.ok_or(Error::MissingDeviceAddress)?;
        Ok(unsafe { address_of(self.device.handle(), info) })
    }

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

    pub fn wait_idle(&self) -> Result<(), Error> {
        check("vkDeviceWaitIdle", unsafe {
            self.device.device_wait_idle()
        })
    }
}

impl Drop for Realm {
    fn drop(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device
                .destroy_pipeline_cache(self.pipeline_cache, None);
            for pool in std::mem::take(&mut self.pools).into_values() {
                self.device.destroy_command_pool(pool, None);
            }
            self.device.destroy_device(None);
        }
    }
}

fn command_pointer(
    instance: &ash::Instance,
    device: vk::Device,
    name: &std::ffi::CStr,
) -> vk::PFN_vkVoidFunction {
    unsafe { instance.get_device_proc_addr(device, name.as_ptr()) }
}

fn version_text(version: u32) -> String {
    format!(
        "{}.{}.{}",
        vk::api_version_major(version),
        vk::api_version_minor(version),
        vk::api_version_patch(version)
    )
}

fn select_physical_device(
    instance: &ash::Instance,
    plan: &DevicePlan,
    warnings: &mut Vec<String>,
) -> Result<vk::PhysicalDevice, Error> {
    let devices =
        unsafe { instance.enumerate_physical_devices() }.map_err(|source| Error::Vulkan {
            call: "vkEnumeratePhysicalDevices",
            source,
        })?;
    let target = plan.target_physical_name.as_deref();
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

fn trace(message: &str) {
    crate::context::trace(message);
}

fn load_optional(instance: &ash::Instance, handle: vk::Device) -> crate::context::OptionalCommands {
    let mut optional = crate::context::OptionalCommands {
        set_logic_op: command_pointer(instance, handle, c"vkCmdSetLogicOpEXT")
            .map(|pointer| unsafe { std::mem::transmute(pointer) }),
        set_color_write_enable: command_pointer(instance, handle, c"vkCmdSetColorWriteEnableEXT")
            .map(|pointer| unsafe { std::mem::transmute(pointer) }),
        bind_index_buffer2: command_pointer(instance, handle, c"vkCmdBindIndexBuffer2")
            .or_else(|| command_pointer(instance, handle, c"vkCmdBindIndexBuffer2KHR"))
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
        push_descriptor_set: command_pointer(instance, handle, c"vkCmdPushDescriptorSetKHR")
            .or_else(|| command_pointer(instance, handle, c"vkCmdPushDescriptorSet"))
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
        cmd_copy_memory: None,
        cmd_copy_memory_to_image: None,
        cmd_copy_image_to_memory: None,
        cmd_write_marker_to_memory: None,
    };
    macro_rules! extended {
        ($field:ident, $name:literal) => {
            optional.$field = command_pointer(instance, handle, $name)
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
    optional.set_line_stipple = command_pointer(instance, handle, c"vkCmdSetLineStippleKHR")
        .or_else(|| command_pointer(instance, handle, c"vkCmdSetLineStippleEXT"))
        .or_else(|| command_pointer(instance, handle, c"vkCmdSetLineStipple"))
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
    optional.set_rendering_attachment_locations =
        command_pointer(instance, handle, c"vkCmdSetRenderingAttachmentLocationsKHR")
            .or_else(|| command_pointer(instance, handle, c"vkCmdSetRenderingAttachmentLocations"))
            .map(|pointer| unsafe { std::mem::transmute(pointer) });
    optional.set_rendering_input_attachment_indices = command_pointer(
        instance,
        handle,
        c"vkCmdSetRenderingInputAttachmentIndicesKHR",
    )
    .or_else(|| command_pointer(instance, handle, c"vkCmdSetRenderingInputAttachmentIndices"))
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
    extended!(cmd_copy_memory, c"vkCmdCopyMemoryKHR");
    extended!(cmd_copy_memory_to_image, c"vkCmdCopyMemoryToImageKHR");
    extended!(cmd_copy_image_to_memory, c"vkCmdCopyImageToMemoryKHR");
    extended!(cmd_write_marker_to_memory, c"vkCmdWriteMarkerToMemoryAMD");
    optional.set_viewport_with_count =
        command_pointer(instance, handle, c"vkCmdSetViewportWithCount")
            .or_else(|| command_pointer(instance, handle, c"vkCmdSetViewportWithCountEXT"))
            .map(|pointer| unsafe { std::mem::transmute(pointer) });
    optional.set_scissor_with_count =
        command_pointer(instance, handle, c"vkCmdSetScissorWithCount")
            .or_else(|| command_pointer(instance, handle, c"vkCmdSetScissorWithCountEXT"))
            .map(|pointer| unsafe { std::mem::transmute(pointer) });
    optional.begin_conditional_rendering =
        command_pointer(instance, handle, c"vkCmdBeginConditionalRenderingEXT")
            .map(|pointer| unsafe { std::mem::transmute(pointer) });
    optional.end_conditional_rendering =
        command_pointer(instance, handle, c"vkCmdEndConditionalRenderingEXT")
            .map(|pointer| unsafe { std::mem::transmute(pointer) });
    extended!(draw_mesh_tasks, c"vkCmdDrawMeshTasksEXT");
    extended!(draw_mesh_tasks_indirect, c"vkCmdDrawMeshTasksIndirectEXT");
    extended!(
        draw_mesh_tasks_indirect_count,
        c"vkCmdDrawMeshTasksIndirectCountEXT"
    );
    extended!(draw_mesh_tasks_nv, c"vkCmdDrawMeshTasksNV");
    optional.create_shaders = command_pointer(instance, handle, c"vkCreateShadersEXT")
        .map(|pointer| unsafe { std::mem::transmute(pointer) });
    optional.destroy_shader = command_pointer(instance, handle, c"vkDestroyShaderEXT")
        .map(|pointer| unsafe { std::mem::transmute(pointer) });
    optional.bind_shaders = command_pointer(instance, handle, c"vkCmdBindShadersEXT")
        .map(|pointer| unsafe { std::mem::transmute(pointer) });
    optional
}
