use std::sync::OnceLock;

use ash::vk;

fn same<T>(function: T) -> T {
    function
}

pub fn verify() {
    static VERIFIED: OnceLock<()> = OnceLock::new();
    VERIFIED.get_or_init(|| {
        let _: vk::PFN_vkCreateInstance = same(crate::entry::create_instance);
        let _: vk::PFN_vkDestroyInstance = same(crate::entry::destroy_instance);
        let _: vk::PFN_vkCreateDevice = same(crate::entry::create_device);
        let _: vk::PFN_vkDestroyDevice = same(crate::entry::destroy_device);
        let _: vk::PFN_vkEnumeratePhysicalDevices = same(crate::entry::enumerate_physical_devices);
        let _: vk::PFN_vkGetPhysicalDeviceProperties =
            same(crate::entry::get_physical_device_properties);
        let _: vk::PFN_vkGetPhysicalDeviceMemoryProperties =
            same(crate::entry::get_physical_device_memory_properties);
        let _: vk::PFN_vkGetPhysicalDeviceQueueFamilyProperties =
            same(crate::entry::get_physical_device_queue_family_properties);
        let _: vk::PFN_vkGetInstanceProcAddr = same(crate::entry::get_instance_proc_addr);
        let _: vk::PFN_vkGetDeviceProcAddr = same(crate::entry::get_device_proc_addr);

        let _: vk::PFN_vkCreateBuffer = same(crate::object::create_buffer);
        let _: vk::PFN_vkDestroyBuffer = same(crate::object::destroy_buffer);
        let _: vk::PFN_vkCreateImage = same(crate::object::create_image);
        let _: vk::PFN_vkDestroyImage = same(crate::object::destroy_image);
        let _: vk::PFN_vkCreateImageView = same(crate::object::create_image_view);
        let _: vk::PFN_vkDestroyImageView = same(crate::object::destroy_image_view);
        let _: vk::PFN_vkCreateBufferView = same(crate::object::create_buffer_view);
        let _: vk::PFN_vkDestroyBufferView = same(crate::object::destroy_buffer_view);
        let _: vk::PFN_vkCreateSampler = same(crate::object::create_sampler);
        let _: vk::PFN_vkDestroySampler = same(crate::object::destroy_sampler);
        let _: vk::PFN_vkCreateShaderModule = same(crate::object::create_shader_module);
        let _: vk::PFN_vkDestroyShaderModule = same(crate::object::destroy_shader_module);
        let _: vk::PFN_vkCreateShadersEXT = same(crate::object::create_shaders);
        let _: vk::PFN_vkDestroyShaderEXT = same(crate::object::destroy_shader);
        let _: vk::PFN_vkCmdBindShadersEXT = same(crate::command::bind_shaders);
        let _: vk::PFN_vkCreateRenderPass = same(crate::object::create_render_pass);
        let _: vk::PFN_vkCreateRenderPass2 = same(crate::object::create_render_pass2);
        let _: vk::PFN_vkDestroyRenderPass = same(crate::object::destroy_render_pass);
        let _: vk::PFN_vkCreateFramebuffer = same(crate::object::create_framebuffer);
        let _: vk::PFN_vkDestroyFramebuffer = same(crate::object::destroy_framebuffer);
        let _: vk::PFN_vkCreateDescriptorSetLayout =
            same(crate::object::create_descriptor_set_layout);
        let _: vk::PFN_vkDestroyDescriptorSetLayout =
            same(crate::object::destroy_descriptor_set_layout);
        let _: vk::PFN_vkCreatePipelineLayout = same(crate::object::create_pipeline_layout);
        let _: vk::PFN_vkDestroyPipelineLayout = same(crate::object::destroy_pipeline_layout);
        let _: vk::PFN_vkCreateGraphicsPipelines = same(crate::object::create_graphics_pipelines);
        let _: vk::PFN_vkCreateComputePipelines = same(crate::object::create_compute_pipelines);
        let _: vk::PFN_vkDestroyPipeline = same(crate::object::destroy_pipeline);
        let _: vk::PFN_vkAllocateDescriptorSets = same(crate::object::allocate_descriptor_sets);
        let _: vk::PFN_vkFreeDescriptorSets = same(crate::object::free_descriptor_sets);
        let _: vk::PFN_vkResetDescriptorPool = same(crate::object::reset_descriptor_pool);
        let _: vk::PFN_vkDestroyDescriptorPool = same(crate::object::destroy_descriptor_pool);
        let _: vk::PFN_vkCreateDescriptorUpdateTemplate =
            same(crate::object::create_descriptor_update_template);
        let _: vk::PFN_vkDestroyDescriptorUpdateTemplate =
            same(crate::object::destroy_descriptor_update_template);
        let _: vk::PFN_vkUpdateDescriptorSetWithTemplate =
            same(crate::object::update_descriptor_set_with_template);
        let _: vk::PFN_vkUpdateDescriptorSets = same(crate::object::update_descriptor_sets);
        let _: vk::PFN_vkCreateSwapchainKHR = same(crate::object::create_swapchain);
        let _: vk::PFN_vkDestroySwapchainKHR = same(crate::object::destroy_swapchain);
        let _: vk::PFN_vkGetSwapchainImagesKHR = same(crate::object::get_swapchain_images);
        let _: vk::PFN_vkAcquireNextImageKHR = same(crate::object::acquire_next_image);
        let _: vk::PFN_vkAcquireNextImage2KHR = same(crate::object::acquire_next_image2);
        let _: vk::PFN_vkGetDeviceQueue = same(crate::object::get_device_queue);
        let _: vk::PFN_vkGetDeviceQueue2 = same(crate::object::get_device_queue2);
        let _: vk::PFN_vkAllocateMemory = same(crate::object::allocate_memory);
        let _: vk::PFN_vkFreeMemory = same(crate::object::free_memory);
        let _: vk::PFN_vkBindBufferMemory = same(crate::object::bind_buffer_memory);
        let _: vk::PFN_vkBindImageMemory = same(crate::object::bind_image_memory);
        let _: vk::PFN_vkBindBufferMemory2 = same(crate::object::bind_buffer_memory2);
        let _: vk::PFN_vkBindImageMemory2 = same(crate::object::bind_image_memory2);
        let _: vk::PFN_vkMapMemory = same(crate::object::map_memory);
        let _: vk::PFN_vkMapMemory2KHR = same(crate::object::map_memory2);
        let _: vk::PFN_vkUnmapMemory = same(crate::object::unmap_memory);
        let _: vk::PFN_vkFlushMappedMemoryRanges = same(crate::object::flush_mapped_memory_ranges);
        let _: vk::PFN_vkCreateSemaphore = same(crate::object::create_semaphore);
        let _: vk::PFN_vkDestroySemaphore = same(crate::object::destroy_semaphore);
        let _: vk::PFN_vkCreateEvent = same(crate::object::create_event);
        let _: vk::PFN_vkDestroyEvent = same(crate::object::destroy_event);
        let _: vk::PFN_vkCreateQueryPool = same(crate::object::create_query_pool);
        let _: vk::PFN_vkDestroyQueryPool = same(crate::object::destroy_query_pool);
        let _: vk::PFN_vkGetQueryPoolResults = same(crate::object::get_query_pool_results);
        let _: vk::PFN_vkCreateCommandPool = same(crate::object::create_command_pool);
        let _: vk::PFN_vkDestroyCommandPool = same(crate::object::destroy_command_pool);
        let _: vk::PFN_vkSetDebugUtilsObjectNameEXT =
            same(crate::object::set_debug_utils_object_name);
        let _: vk::PFN_vkDebugMarkerSetObjectNameEXT =
            same(crate::object::debug_marker_set_object_name);

        let _: vk::PFN_vkAllocateCommandBuffers = same(crate::command::allocate_command_buffers);
        let _: vk::PFN_vkFreeCommandBuffers = same(crate::command::free_command_buffers);
        let _: vk::PFN_vkResetCommandBuffer = same(crate::command::reset_command_buffer);
        let _: vk::PFN_vkResetCommandPool = same(crate::command::reset_command_pool);
        let _: vk::PFN_vkBeginCommandBuffer = same(crate::command::begin_command_buffer);
        let _: vk::PFN_vkEndCommandBuffer = same(crate::command::end_command_buffer);
        let _: vk::PFN_vkCmdBeginRenderPass = same(crate::command::begin_render_pass);
        let _: vk::PFN_vkCmdBeginRenderPass2 = same(crate::command::begin_render_pass2);
        let _: vk::PFN_vkCmdNextSubpass = same(crate::command::next_subpass);
        let _: vk::PFN_vkCmdNextSubpass2 = same(crate::command::next_subpass2);
        let _: vk::PFN_vkCmdEndRenderPass = same(crate::command::end_render_pass);
        let _: vk::PFN_vkCmdEndRenderPass2 = same(crate::command::end_render_pass2);
        let _: vk::PFN_vkCmdBeginRendering = same(crate::command::begin_rendering);
        let _: vk::PFN_vkCmdEndRendering = same(crate::command::end_rendering);
        let _: vk::PFN_vkCmdBindPipeline = same(crate::command::bind_pipeline);
        let _: vk::PFN_vkCmdBindDescriptorSets = same(crate::command::bind_descriptor_sets);
        let _: vk::PFN_vkCmdBindVertexBuffers = same(crate::command::bind_vertex_buffers);
        let _: vk::PFN_vkCmdBindVertexBuffers2 = same(crate::command::bind_vertex_buffers2);
        let _: vk::PFN_vkCmdBindIndexBuffer = same(crate::command::bind_index_buffer);
        let _: vk::PFN_vkCmdBindIndexBuffer2KHR = same(crate::command::bind_index_buffer2);
        let _: vk::PFN_vkCmdPushConstants = same(crate::command::push_constants);
        let _: vk::PFN_vkCmdSetViewport = same(crate::command::set_viewport);
        let _: vk::PFN_vkCmdSetScissor = same(crate::command::set_scissor);
        let _: vk::PFN_vkCmdSetViewportWithCount = same(crate::command::set_viewport_with_count);
        let _: vk::PFN_vkCmdSetScissorWithCount = same(crate::command::set_scissor_with_count);
        let _: vk::PFN_vkCmdDraw = same(crate::command::draw);
        let _: vk::PFN_vkCmdDrawIndexed = same(crate::command::draw_indexed);
        let _: vk::PFN_vkCmdDrawIndirect = same(crate::command::draw_indirect);
        let _: vk::PFN_vkCmdDrawIndexedIndirect = same(crate::command::draw_indexed_indirect);
        let _: vk::PFN_vkCmdDrawIndirectCount = same(crate::command::draw_indirect_count);
        let _: vk::PFN_vkCmdDrawIndexedIndirectCount =
            same(crate::command::draw_indexed_indirect_count);
        let _: vk::PFN_vkCmdDispatch = same(crate::command::dispatch);
        let _: vk::PFN_vkCmdDispatchIndirect = same(crate::command::dispatch_indirect);
        let _: vk::PFN_vkCmdDispatchBase = same(crate::command::dispatch_base);
        let _: vk::PFN_vkCmdCopyBuffer = same(crate::command::copy_buffer);
        let _: vk::PFN_vkCmdCopyBuffer2 = same(crate::command::copy_buffer2);
        let _: vk::PFN_vkCmdCopyImage = same(crate::command::copy_image);
        let _: vk::PFN_vkCmdCopyImage2 = same(crate::command::copy_image2);
        let _: vk::PFN_vkCmdBlitImage = same(crate::command::blit_image);
        let _: vk::PFN_vkCmdBlitImage2 = same(crate::command::blit_image2);
        let _: vk::PFN_vkCmdResolveImage = same(crate::command::resolve_image);
        let _: vk::PFN_vkCmdResolveImage2 = same(crate::command::resolve_image2);
        let _: vk::PFN_vkCmdClearAttachments = same(crate::command::clear_attachments);
        let _: vk::PFN_vkCmdClearColorImage = same(crate::command::clear_color_image);
        let _: vk::PFN_vkCmdClearDepthStencilImage =
            same(crate::command::clear_depth_stencil_image);
        let _: vk::PFN_vkCmdFillBuffer = same(crate::command::fill_buffer);
        let _: vk::PFN_vkCmdUpdateBuffer = same(crate::command::update_buffer);
        let _: vk::PFN_vkCmdCopyBufferToImage = same(crate::command::copy_buffer_to_image);
        let _: vk::PFN_vkCmdCopyBufferToImage2 = same(crate::command::copy_buffer_to_image2);
        let _: vk::PFN_vkCmdCopyImageToBuffer = same(crate::command::copy_image_to_buffer);
        let _: vk::PFN_vkCmdCopyImageToBuffer2 = same(crate::command::copy_image_to_buffer2);
        let _: vk::PFN_vkCmdPipelineBarrier = same(crate::command::pipeline_barrier);
        let _: vk::PFN_vkCmdPipelineBarrier2 = same(crate::command::pipeline_barrier2);
        let _: vk::PFN_vkCmdBeginDebugUtilsLabelEXT = same(crate::command::begin_debug_utils_label);
        let _: vk::PFN_vkCmdEndDebugUtilsLabelEXT = same(crate::command::end_debug_utils_label);
        let _: vk::PFN_vkCmdInsertDebugUtilsLabelEXT =
            same(crate::command::insert_debug_utils_label);
        let _: vk::PFN_vkCmdDebugMarkerBeginEXT = same(crate::command::debug_marker_begin);
        let _: vk::PFN_vkCmdDebugMarkerEndEXT = same(crate::command::debug_marker_end);
        let _: vk::PFN_vkCmdDebugMarkerInsertEXT = same(crate::command::debug_marker_insert);
        let _: vk::PFN_vkCmdExecuteCommands = same(crate::command::execute_commands);
        let _: vk::PFN_vkCmdSetCullMode = same(crate::command::set_cull_mode);
        let _: vk::PFN_vkCmdSetFrontFace = same(crate::command::set_front_face);
        let _: vk::PFN_vkCmdSetPrimitiveTopology = same(crate::command::set_primitive_topology);
        let _: vk::PFN_vkCmdSetPrimitiveRestartEnable =
            same(crate::command::set_primitive_restart_enable);
        let _: vk::PFN_vkCmdSetDepthTestEnable = same(crate::command::set_depth_test_enable);
        let _: vk::PFN_vkCmdSetDepthWriteEnable = same(crate::command::set_depth_write_enable);
        let _: vk::PFN_vkCmdSetDepthCompareOp = same(crate::command::set_depth_compare_op);
        let _: vk::PFN_vkCmdSetDepthBoundsTestEnable =
            same(crate::command::set_depth_bounds_test_enable);
        let _: vk::PFN_vkCmdSetDepthBounds = same(crate::command::set_depth_bounds);
        let _: vk::PFN_vkCmdSetDepthBias = same(crate::command::set_depth_bias);
        let _: vk::PFN_vkCmdSetDepthBiasEnable = same(crate::command::set_depth_bias_enable);
        let _: vk::PFN_vkCmdSetStencilTestEnable = same(crate::command::set_stencil_test_enable);
        let _: vk::PFN_vkCmdSetStencilOp = same(crate::command::set_stencil_op);
        let _: vk::PFN_vkCmdSetStencilCompareMask = same(crate::command::set_stencil_compare_mask);
        let _: vk::PFN_vkCmdSetStencilWriteMask = same(crate::command::set_stencil_write_mask);
        let _: vk::PFN_vkCmdSetStencilReference = same(crate::command::set_stencil_reference);
        let _: vk::PFN_vkCmdSetRasterizerDiscardEnable =
            same(crate::command::set_rasterizer_discard_enable);
        let _: vk::PFN_vkCmdSetBlendConstants = same(crate::command::set_blend_constants);
        let _: vk::PFN_vkCmdSetLogicOpEXT = same(crate::command::set_logic_op);
        let _: vk::PFN_vkCmdSetLineWidth = same(crate::command::set_line_width);
        let _: vk::PFN_vkCmdSetColorWriteEnableEXT = same(crate::command::set_color_write_enable);
        let _: vk::PFN_vkCmdDrawMeshTasksEXT = same(crate::command::draw_mesh_tasks);
        let _: vk::PFN_vkCmdDrawMeshTasksIndirectEXT =
            same(crate::command::draw_mesh_tasks_indirect);
        let _: vk::PFN_vkCmdDrawMeshTasksIndirectCountEXT =
            same(crate::command::draw_mesh_tasks_indirect_count);
        let _: vk::PFN_vkCmdPushDescriptorSetKHR = same(crate::command::push_descriptor_set);
        let _: vk::PFN_vkCmdPushDescriptorSetWithTemplateKHR =
            same(crate::command::push_descriptor_set_with_template);
        let _: vk::PFN_vkCmdBindDescriptorSets2KHR = same(crate::command::bind_descriptor_sets2);
        let _: vk::PFN_vkCmdTraceRaysKHR = same(crate::command::trace_rays);
        let _: vk::PFN_vkCmdTraceRaysNV = same(crate::command::trace_rays_nv);
        let _: vk::PFN_vkCmdTraceRaysIndirectKHR = same(crate::command::trace_rays_indirect);
        let _: vk::PFN_vkCmdTraceRaysIndirect2KHR = same(crate::command::trace_rays_indirect2);
        let _: vk::PFN_vkCmdBuildAccelerationStructuresKHR =
            same(crate::command::build_acceleration_structures);
        let _: vk::PFN_vkCmdBuildAccelerationStructuresIndirectKHR =
            same(crate::command::build_acceleration_structures_indirect);
        let _: vk::PFN_vkCmdCopyAccelerationStructureKHR =
            same(crate::command::copy_acceleration_structure);
        let _: vk::PFN_vkCmdCopyAccelerationStructureToMemoryKHR =
            same(crate::command::copy_acceleration_structure_to_memory);
        let _: vk::PFN_vkCmdCopyMemoryToAccelerationStructureKHR =
            same(crate::command::copy_memory_to_acceleration_structure);
        let _: vk::PFN_vkCreateAccelerationStructureKHR =
            same(crate::object::create_acceleration_structure);
        let _: vk::PFN_vkDestroyAccelerationStructureKHR =
            same(crate::object::destroy_acceleration_structure);
        let _: vk::PFN_vkGetAccelerationStructureDeviceAddressKHR =
            same(crate::object::get_acceleration_structure_device_address);
        let _: vk::PFN_vkCreateRayTracingPipelinesKHR =
            same(crate::object::create_ray_tracing_pipelines);
        let _: vk::PFN_vkGetRayTracingShaderGroupHandlesKHR =
            same(crate::object::get_ray_tracing_shader_group_handles);
        let _: vk::PFN_vkGetRayTracingCaptureReplayShaderGroupHandlesKHR =
            same(crate::object::get_ray_tracing_capture_replay_shader_group_handles);
        let _: vk::PFN_vkBuildAccelerationStructuresKHR =
            same(crate::object::build_acceleration_structures);
        let _: vk::PFN_vkCopyAccelerationStructureKHR =
            same(crate::object::copy_acceleration_structure);
        let _: vk::PFN_vkCopyAccelerationStructureToMemoryKHR =
            same(crate::object::copy_acceleration_structure_to_memory);
        let _: vk::PFN_vkCopyMemoryToAccelerationStructureKHR =
            same(crate::object::copy_memory_to_acceleration_structure);
        let _: vk::PFN_vkCmdResetQueryPool = same(crate::command::reset_query_pool);
        let _: vk::PFN_vkCmdBeginQuery = same(crate::command::begin_query);
        let _: vk::PFN_vkCmdBeginQueryIndexedEXT = same(crate::command::begin_query_indexed);
        let _: vk::PFN_vkCmdEndQuery = same(crate::command::end_query);
        let _: vk::PFN_vkCmdEndQueryIndexedEXT = same(crate::command::end_query_indexed);
        let _: vk::PFN_vkCmdPushDescriptorSet2KHR = same(crate::command::push_descriptor_set2);
        let _: vk::PFN_vkCmdPushDescriptorSetWithTemplate2KHR =
            same(crate::command::push_descriptor_set_with_template2);
        let _: vk::PFN_vkCmdPushConstants2KHR = same(crate::command::push_constants2);
        let _: vk::PFN_vkCmdWriteTimestamp = same(crate::command::write_timestamp);
        let _: vk::PFN_vkCmdWriteTimestamp2 = same(crate::command::write_timestamp2);
        let _: vk::PFN_vkCmdCopyQueryPoolResults = same(crate::command::copy_query_pool_results);
        let _: vk::PFN_vkCmdSetEvent = same(crate::command::set_event);
        let _: vk::PFN_vkCmdSetEvent2 = same(crate::command::set_event2);
        let _: vk::PFN_vkCmdResetEvent = same(crate::command::reset_event);
        let _: vk::PFN_vkCmdResetEvent2 = same(crate::command::reset_event2);
        let _: vk::PFN_vkCmdWaitEvents = same(crate::command::wait_events);
        let _: vk::PFN_vkCmdWaitEvents2 = same(crate::command::wait_events2);
        let _: vk::PFN_vkCmdSetDepthBias2EXT = same(crate::command::set_depth_bias2);
        let _: vk::PFN_vkCmdSetAlphaToCoverageEnableEXT =
            same(crate::command::set_alpha_to_coverage_enable);
        let _: vk::PFN_vkCmdSetColorBlendEnableEXT = same(crate::command::set_color_blend_enable);
        let _: vk::PFN_vkCmdSetColorBlendEquationEXT =
            same(crate::command::set_color_blend_equation);
        let _: vk::PFN_vkCmdSetLogicOpEnableEXT = same(crate::command::set_logic_op_enable);
        let _: vk::PFN_vkCmdSetPatchControlPointsEXT =
            same(crate::command::set_patch_control_points);
        let _: vk::PFN_vkCmdSetTessellationDomainOriginEXT =
            same(crate::command::set_tessellation_domain_origin);
        let _: vk::PFN_vkCmdSetDepthClipEnableEXT = same(crate::command::set_depth_clip_enable);
        let _: vk::PFN_vkCmdSetDepthClipNegativeOneToOneEXT =
            same(crate::command::set_depth_clip_negative_one_to_one);
        let _: vk::PFN_vkCmdSetLineStippleKHR = same(crate::command::set_line_stipple);
        let _: vk::PFN_vkCmdDrawMultiEXT = same(crate::command::draw_multi);
        let _: vk::PFN_vkCmdDrawMultiIndexedEXT = same(crate::command::draw_multi_indexed);
        let _: vk::PFN_vkCmdWriteBufferMarkerAMD = same(crate::command::write_buffer_marker);
        let _: vk::PFN_vkCmdSetPolygonModeEXT = same(crate::command::set_polygon_mode);
        let _: vk::PFN_vkCmdSetRasterizationSamplesEXT =
            same(crate::command::set_rasterization_samples);
        let _: vk::PFN_vkCmdSetSampleMaskEXT = same(crate::command::set_sample_mask);
        let _: vk::PFN_vkCmdSetColorWriteMaskEXT = same(crate::command::set_color_write_mask);
        let _: vk::PFN_vkCmdSetAlphaToOneEnableEXT = same(crate::command::set_alpha_to_one_enable);
        let _: vk::PFN_vkCmdSetVertexInputEXT = same(crate::command::set_vertex_input);
        let _: vk::PFN_vkCmdSetProvokingVertexModeEXT =
            same(crate::command::set_provoking_vertex_mode);
        let _: vk::PFN_vkCmdSetLineRasterizationModeEXT =
            same(crate::command::set_line_rasterization_mode);
        let _: vk::PFN_vkCmdSetLineStippleEnableEXT = same(crate::command::set_line_stipple_enable);
        let _: vk::PFN_vkCmdSetSampleLocationsEXT = same(crate::command::set_sample_locations);
        let _: vk::PFN_vkCmdSetRenderingAttachmentLocationsKHR =
            same(crate::command::set_rendering_attachment_locations);
        let _: vk::PFN_vkCmdSetRenderingInputAttachmentIndicesKHR =
            same(crate::command::set_rendering_input_attachment_indices);
        let _: vk::PFN_vkCmdSetDepthClampEnableEXT = same(crate::command::set_depth_clamp_enable);
        let _: vk::PFN_vkCmdSetRasterizationStreamEXT =
            same(crate::command::set_rasterization_stream);
        let _: vk::PFN_vkCmdSetConservativeRasterizationModeEXT =
            same(crate::command::set_conservative_rasterization_mode);
        let _: vk::PFN_vkCmdSetExtraPrimitiveOverestimationSizeEXT =
            same(crate::command::set_extra_primitive_overestimation_size);
        let _: vk::PFN_vkCmdSetSampleLocationsEnableEXT =
            same(crate::command::set_sample_locations_enable);
        let _: vk::PFN_vkCmdSetColorBlendAdvancedEXT =
            same(crate::command::set_color_blend_advanced);
        let _: vk::PFN_vkCmdBeginConditionalRenderingEXT =
            same(crate::command::begin_conditional_rendering);
        let _: vk::PFN_vkCmdEndConditionalRenderingEXT =
            same(crate::command::end_conditional_rendering);
        let _: vk::PFN_vkCmdSetDiscardRectangleEXT = same(crate::command::set_discard_rectangle);
        let _: vk::PFN_vkCmdSetDiscardRectangleEnableEXT =
            same(crate::command::set_discard_rectangle_enable);
        let _: vk::PFN_vkCmdSetDiscardRectangleModeEXT =
            same(crate::command::set_discard_rectangle_mode);
        let _: vk::PFN_vkCmdSetExclusiveScissorNV = same(crate::command::set_exclusive_scissor);
        let _: vk::PFN_vkCmdSetExclusiveScissorEnableNV =
            same(crate::command::set_exclusive_scissor_enable);
        let _: vk::PFN_vkCmdSetViewportWScalingNV = same(crate::command::set_viewport_w_scaling);
        let _: vk::PFN_vkCmdSetViewportWScalingEnableNV =
            same(crate::command::set_viewport_w_scaling_enable);
        let _: vk::PFN_vkCmdSetCoarseSampleOrderNV = same(crate::command::set_coarse_sample_order);
        let _: vk::PFN_vkCmdSetCoverageModulationTableNV =
            same(crate::command::set_coverage_modulation_table);
        let _: vk::PFN_vkCmdSetCoverageModulationModeNV =
            same(crate::command::set_coverage_modulation_mode);
        let _: vk::PFN_vkCmdSetCoverageModulationTableEnableNV =
            same(crate::command::set_coverage_modulation_table_enable);
        let _: vk::PFN_vkCmdSetCoverageReductionModeNV =
            same(crate::command::set_coverage_reduction_mode);
        let _: vk::PFN_vkCmdSetRayTracingPipelineStackSizeKHR =
            same(crate::command::set_ray_tracing_pipeline_stack_size);
        let _: vk::PFN_vkCmdWriteAccelerationStructuresPropertiesKHR =
            same(crate::command::write_acceleration_structures_properties);

        let _: vk::PFN_vkQueueSubmit = same(crate::queue::submit);
        let _: vk::PFN_vkQueueSubmit2 = same(crate::queue::submit2);
        let _: vk::PFN_vkQueuePresentKHR = same(crate::queue::present);
    });
}
