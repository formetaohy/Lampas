use std::ffi::{CStr, c_char};

use ash::vk;

pub fn device_entry(name: *const c_char) -> vk::PFN_vkVoidFunction {
    let name = unsafe { CStr::from_ptr(name) };
    match name.to_bytes() {
        b"vkDestroyDevice" => entry(crate::entry::destroy_device as *const ()),
        b"vkCreateBuffer" => entry(crate::object::create_buffer as *const ()),
        b"vkDestroyBuffer" => entry(crate::object::destroy_buffer as *const ()),
        b"vkCreateImage" => entry(crate::object::create_image as *const ()),
        b"vkDestroyImage" => entry(crate::object::destroy_image as *const ()),
        b"vkCreateImageView" => entry(crate::object::create_image_view as *const ()),
        b"vkDestroyImageView" => entry(crate::object::destroy_image_view as *const ()),
        b"vkCreateBufferView" => entry(crate::object::create_buffer_view as *const ()),
        b"vkDestroyBufferView" => entry(crate::object::destroy_buffer_view as *const ()),
        b"vkCreateSampler" => entry(crate::object::create_sampler as *const ()),
        b"vkDestroySampler" => entry(crate::object::destroy_sampler as *const ()),
        b"vkCreateShadersEXT" => entry(crate::object::create_shaders as *const ()),
        b"vkDestroyShaderEXT" => entry(crate::object::destroy_shader as *const ()),
        b"vkCmdBindShadersEXT" => entry(crate::command::bind_shaders as *const ()),
        b"vkCreateSamplerYcbcrConversion" | b"vkCreateSamplerYcbcrConversionKHR" => {
            entry(crate::object::create_sampler_ycbcr_conversion as *const ())
        }
        b"vkDestroySamplerYcbcrConversion" | b"vkDestroySamplerYcbcrConversionKHR" => {
            entry(crate::object::destroy_sampler_ycbcr_conversion as *const ())
        }
        b"vkCreateShaderModule" => entry(crate::object::create_shader_module as *const ()),
        b"vkDestroyShaderModule" => entry(crate::object::destroy_shader_module as *const ()),
        b"vkCreateRenderPass" => entry(crate::object::create_render_pass as *const ()),
        b"vkCreateRenderPass2" | b"vkCreateRenderPass2KHR" => {
            entry(crate::object::create_render_pass2 as *const ())
        }
        b"vkDestroyRenderPass" => entry(crate::object::destroy_render_pass as *const ()),
        b"vkCreateFramebuffer" => entry(crate::object::create_framebuffer as *const ()),
        b"vkDestroyFramebuffer" => entry(crate::object::destroy_framebuffer as *const ()),
        b"vkCreateDescriptorSetLayout" => {
            entry(crate::object::create_descriptor_set_layout as *const ())
        }
        b"vkDestroyDescriptorSetLayout" => {
            entry(crate::object::destroy_descriptor_set_layout as *const ())
        }
        b"vkCreatePipelineLayout" => entry(crate::object::create_pipeline_layout as *const ()),
        b"vkDestroyPipelineLayout" => entry(crate::object::destroy_pipeline_layout as *const ()),
        b"vkCreateGraphicsPipelines" => {
            entry(crate::object::create_graphics_pipelines as *const ())
        }
        b"vkCreateComputePipelines" => entry(crate::object::create_compute_pipelines as *const ()),
        b"vkDestroyPipeline" => entry(crate::object::destroy_pipeline as *const ()),
        b"vkAllocateDescriptorSets" => entry(crate::object::allocate_descriptor_sets as *const ()),
        b"vkFreeDescriptorSets" => entry(crate::object::free_descriptor_sets as *const ()),
        b"vkResetDescriptorPool" => entry(crate::object::reset_descriptor_pool as *const ()),
        b"vkDestroyDescriptorPool" => entry(crate::object::destroy_descriptor_pool as *const ()),
        b"vkCreateDescriptorUpdateTemplate" | b"vkCreateDescriptorUpdateTemplateKHR" => {
            entry(crate::object::create_descriptor_update_template as *const ())
        }
        b"vkDestroyDescriptorUpdateTemplate" | b"vkDestroyDescriptorUpdateTemplateKHR" => {
            entry(crate::object::destroy_descriptor_update_template as *const ())
        }
        b"vkUpdateDescriptorSetWithTemplate" | b"vkUpdateDescriptorSetWithTemplateKHR" => {
            entry(crate::object::update_descriptor_set_with_template as *const ())
        }
        b"vkCmdPushDescriptorSetWithTemplateKHR" | b"vkCmdPushDescriptorSetWithTemplate" => {
            entry(crate::command::push_descriptor_set_with_template as *const ())
        }
        b"vkUpdateDescriptorSets" => entry(crate::object::update_descriptor_sets as *const ()),
        b"vkCreateSwapchainKHR" => entry(crate::object::create_swapchain as *const ()),
        b"vkDestroySwapchainKHR" => entry(crate::object::destroy_swapchain as *const ()),
        b"vkGetSwapchainImagesKHR" => entry(crate::object::get_swapchain_images as *const ()),
        b"vkAcquireNextImageKHR" => entry(crate::object::acquire_next_image as *const ()),
        b"vkAcquireNextImage2KHR" => entry(crate::object::acquire_next_image2 as *const ()),
        b"vkGetDeviceQueue" => entry(crate::object::get_device_queue as *const ()),
        b"vkGetDeviceQueue2" => entry(crate::object::get_device_queue2 as *const ()),
        b"vkAllocateMemory" => entry(crate::object::allocate_memory as *const ()),
        b"vkGetMemoryWin32HandleKHR" => entry(crate::object::get_memory_win32_handle as *const ()),
        b"vkGetMemoryFdKHR" => entry(crate::object::get_memory_fd as *const ()),
        b"vkGetMemoryRemoteAddressNV" => {
            entry(crate::object::get_memory_remote_address as *const ())
        }
        b"vkFreeMemory" => entry(crate::object::free_memory as *const ()),
        b"vkBindBufferMemory" => entry(crate::object::bind_buffer_memory as *const ()),
        b"vkBindImageMemory" => entry(crate::object::bind_image_memory as *const ()),
        b"vkBindBufferMemory2" | b"vkBindBufferMemory2KHR" => {
            entry(crate::object::bind_buffer_memory2 as *const ())
        }
        b"vkBindImageMemory2" | b"vkBindImageMemory2KHR" => {
            entry(crate::object::bind_image_memory2 as *const ())
        }
        b"vkMapMemory" => entry(crate::object::map_memory as *const ()),
        b"vkMapMemory2" | b"vkMapMemory2KHR" => entry(crate::object::map_memory2 as *const ()),
        b"vkUnmapMemory" => entry(crate::object::unmap_memory as *const ()),
        b"vkUnmapMemory2" | b"vkUnmapMemory2KHR" => {
            entry(crate::object::unmap_memory2 as *const ())
        }
        b"vkFlushMappedMemoryRanges" => {
            entry(crate::object::flush_mapped_memory_ranges as *const ())
        }
        b"vkInvalidateMappedMemoryRanges" => {
            entry(crate::object::invalidate_mapped_memory_ranges as *const ())
        }
        b"vkSetEvent" => entry(crate::event::set_event as *const ()),
        b"vkResetEvent" => entry(crate::event::reset_event as *const ()),
        b"vkCreateSemaphore" => entry(crate::object::create_semaphore as *const ()),
        b"vkDestroySemaphore" => entry(crate::object::destroy_semaphore as *const ()),
        b"vkAllocateCommandBuffers" => entry(crate::command::allocate_command_buffers as *const ()),
        b"vkFreeCommandBuffers" => entry(crate::command::free_command_buffers as *const ()),
        b"vkResetCommandBuffer" => entry(crate::command::reset_command_buffer as *const ()),
        b"vkBeginCommandBuffer" => entry(crate::command::begin_command_buffer as *const ()),
        b"vkEndCommandBuffer" => entry(crate::command::end_command_buffer as *const ()),
        b"vkCmdBeginRenderPass" => entry(crate::command::begin_render_pass as *const ()),
        b"vkCmdBeginRenderPass2" | b"vkCmdBeginRenderPass2KHR" => {
            entry(crate::command::begin_render_pass2 as *const ())
        }
        b"vkCmdNextSubpass" => entry(crate::command::next_subpass as *const ()),
        b"vkCmdNextSubpass2" | b"vkCmdNextSubpass2KHR" => {
            entry(crate::command::next_subpass2 as *const ())
        }
        b"vkCmdEndRenderPass" => entry(crate::command::end_render_pass as *const ()),
        b"vkCmdEndRenderPass2" | b"vkCmdEndRenderPass2KHR" => {
            entry(crate::command::end_render_pass2 as *const ())
        }
        b"vkCmdBeginRendering" | b"vkCmdBeginRenderingKHR" => {
            entry(crate::command::begin_rendering as *const ())
        }
        b"vkCmdEndRendering" | b"vkCmdEndRenderingKHR" => {
            entry(crate::command::end_rendering as *const ())
        }
        b"vkCmdBindPipeline" => entry(crate::command::bind_pipeline as *const ()),
        b"vkCmdBindDescriptorSets" => entry(crate::command::bind_descriptor_sets as *const ()),
        b"vkCmdBindVertexBuffers" => entry(crate::command::bind_vertex_buffers as *const ()),
        b"vkCmdBindVertexBuffers2" | b"vkCmdBindVertexBuffers2EXT" => {
            entry(crate::command::bind_vertex_buffers2 as *const ())
        }
        b"vkCmdBindIndexBuffer" => entry(crate::command::bind_index_buffer as *const ()),
        b"vkCmdBindIndexBuffer2" | b"vkCmdBindIndexBuffer2KHR" => {
            entry(crate::command::bind_index_buffer2 as *const ())
        }
        b"vkCmdPushConstants" => entry(crate::command::push_constants as *const ()),
        b"vkCmdSetViewport" => entry(crate::command::set_viewport as *const ()),
        b"vkCmdSetScissor" => entry(crate::command::set_scissor as *const ()),
        b"vkCmdSetViewportWithCount" | b"vkCmdSetViewportWithCountEXT" => {
            entry(crate::command::set_viewport_with_count as *const ())
        }
        b"vkCmdSetScissorWithCount" | b"vkCmdSetScissorWithCountEXT" => {
            entry(crate::command::set_scissor_with_count as *const ())
        }
        b"vkCmdDraw" => entry(crate::command::draw as *const ()),
        b"vkCmdDrawIndexed" => entry(crate::command::draw_indexed as *const ()),
        b"vkCmdDrawIndirect" => entry(crate::command::draw_indirect as *const ()),
        b"vkCmdDrawIndexedIndirect" => entry(crate::command::draw_indexed_indirect as *const ()),
        b"vkCmdDrawIndirectCount" | b"vkCmdDrawIndirectCountKHR" | b"vkCmdDrawIndirectCountAMD" => {
            entry(crate::command::draw_indirect_count as *const ())
        }
        b"vkCmdDrawIndexedIndirectCount"
        | b"vkCmdDrawIndexedIndirectCountKHR"
        | b"vkCmdDrawIndexedIndirectCountAMD" => {
            entry(crate::command::draw_indexed_indirect_count as *const ())
        }
        b"vkCmdDispatch" => entry(crate::command::dispatch as *const ()),
        b"vkCmdDispatchIndirect" => entry(crate::command::dispatch_indirect as *const ()),
        b"vkCmdCopyBuffer" => entry(crate::command::copy_buffer as *const ()),
        b"vkCmdCopyBuffer2" | b"vkCmdCopyBuffer2KHR" => {
            entry(crate::command::copy_buffer2 as *const ())
        }
        b"vkCmdCopyImage" => entry(crate::command::copy_image as *const ()),
        b"vkCmdCopyImage2" | b"vkCmdCopyImage2KHR" => {
            entry(crate::command::copy_image2 as *const ())
        }
        b"vkCmdBlitImage" => entry(crate::command::blit_image as *const ()),
        b"vkCmdBlitImage2" | b"vkCmdBlitImage2KHR" => {
            entry(crate::command::blit_image2 as *const ())
        }
        b"vkCmdResolveImage" => entry(crate::command::resolve_image as *const ()),
        b"vkCmdResolveImage2" | b"vkCmdResolveImage2KHR" => {
            entry(crate::command::resolve_image2 as *const ())
        }
        b"vkCmdClearAttachments" => entry(crate::command::clear_attachments as *const ()),
        b"vkCmdClearColorImage" => entry(crate::command::clear_color_image as *const ()),
        b"vkCmdClearDepthStencilImage" => {
            entry(crate::command::clear_depth_stencil_image as *const ())
        }
        b"vkCmdFillBuffer" => entry(crate::command::fill_buffer as *const ()),
        b"vkCmdUpdateBuffer" => entry(crate::command::update_buffer as *const ()),
        b"vkCmdCopyBufferToImage" => entry(crate::command::copy_buffer_to_image as *const ()),
        b"vkCmdCopyBufferToImage2" | b"vkCmdCopyBufferToImage2KHR" => {
            entry(crate::command::copy_buffer_to_image2 as *const ())
        }
        b"vkCmdCopyImageToBuffer" => entry(crate::command::copy_image_to_buffer as *const ()),
        b"vkCmdCopyImageToBuffer2" | b"vkCmdCopyImageToBuffer2KHR" => {
            entry(crate::command::copy_image_to_buffer2 as *const ())
        }
        b"vkCmdPipelineBarrier" => entry(crate::command::pipeline_barrier as *const ()),
        b"vkCmdPipelineBarrier2" | b"vkCmdPipelineBarrier2KHR" => {
            entry(crate::command::pipeline_barrier2 as *const ())
        }
        b"vkCmdBeginDebugUtilsLabelEXT" => {
            entry(crate::command::begin_debug_utils_label as *const ())
        }
        b"vkCmdEndDebugUtilsLabelEXT" => entry(crate::command::end_debug_utils_label as *const ()),
        b"vkCmdInsertDebugUtilsLabelEXT" => {
            entry(crate::command::insert_debug_utils_label as *const ())
        }
        b"vkCmdDebugMarkerBeginEXT" => entry(crate::command::debug_marker_begin as *const ()),
        b"vkCmdDebugMarkerEndEXT" => entry(crate::command::debug_marker_end as *const ()),
        b"vkCmdDebugMarkerInsertEXT" => entry(crate::command::debug_marker_insert as *const ()),
        b"vkCmdExecuteCommands" => entry(crate::command::execute_commands as *const ()),
        b"vkCmdSetCullMode" | b"vkCmdSetCullModeEXT" => {
            entry(crate::command::set_cull_mode as *const ())
        }
        b"vkCmdSetFrontFace" | b"vkCmdSetFrontFaceEXT" => {
            entry(crate::command::set_front_face as *const ())
        }
        b"vkCmdSetPrimitiveTopology" | b"vkCmdSetPrimitiveTopologyEXT" => {
            entry(crate::command::set_primitive_topology as *const ())
        }
        b"vkCmdSetPrimitiveRestartEnable" | b"vkCmdSetPrimitiveRestartEnableEXT" => {
            entry(crate::command::set_primitive_restart_enable as *const ())
        }
        b"vkCmdSetDepthTestEnable" | b"vkCmdSetDepthTestEnableEXT" => {
            entry(crate::command::set_depth_test_enable as *const ())
        }
        b"vkCmdSetDepthWriteEnable" | b"vkCmdSetDepthWriteEnableEXT" => {
            entry(crate::command::set_depth_write_enable as *const ())
        }
        b"vkCmdSetDepthCompareOp" | b"vkCmdSetDepthCompareOpEXT" => {
            entry(crate::command::set_depth_compare_op as *const ())
        }
        b"vkCmdSetDepthBoundsTestEnable" | b"vkCmdSetDepthBoundsTestEnableEXT" => {
            entry(crate::command::set_depth_bounds_test_enable as *const ())
        }
        b"vkCmdSetDepthBounds" => entry(crate::command::set_depth_bounds as *const ()),
        b"vkCmdSetDepthBias" => entry(crate::command::set_depth_bias as *const ()),
        b"vkCmdSetDepthBiasEnable" | b"vkCmdSetDepthBiasEnableEXT" => {
            entry(crate::command::set_depth_bias_enable as *const ())
        }
        b"vkCmdSetStencilTestEnable" | b"vkCmdSetStencilTestEnableEXT" => {
            entry(crate::command::set_stencil_test_enable as *const ())
        }
        b"vkCmdSetStencilOp" | b"vkCmdSetStencilOpEXT" => {
            entry(crate::command::set_stencil_op as *const ())
        }
        b"vkCmdSetStencilCompareMask" | b"vkCmdSetStencilCompareMaskEXT" => {
            entry(crate::command::set_stencil_compare_mask as *const ())
        }
        b"vkCmdSetStencilWriteMask" | b"vkCmdSetStencilWriteMaskEXT" => {
            entry(crate::command::set_stencil_write_mask as *const ())
        }
        b"vkCmdSetStencilReference" | b"vkCmdSetStencilReferenceEXT" => {
            entry(crate::command::set_stencil_reference as *const ())
        }
        b"vkCmdSetRasterizerDiscardEnable" | b"vkCmdSetRasterizerDiscardEnableEXT" => {
            entry(crate::command::set_rasterizer_discard_enable as *const ())
        }
        b"vkCmdSetBlendConstants" => entry(crate::command::set_blend_constants as *const ()),
        b"vkCmdSetLogicOp" | b"vkCmdSetLogicOpEXT" => {
            entry(crate::command::set_logic_op as *const ())
        }
        b"vkCmdSetLineWidth" => entry(crate::command::set_line_width as *const ()),
        b"vkCmdSetColorWriteEnableEXT" => {
            entry(crate::command::set_color_write_enable as *const ())
        }
        b"vkCmdDispatchBase" | b"vkCmdDispatchBaseKHR" => {
            entry(crate::command::dispatch_base as *const ())
        }
        b"vkCmdDrawMeshTasksEXT" => entry(crate::command::draw_mesh_tasks as *const ()),
        b"vkCmdDrawMeshTasksNV" => entry(crate::command::draw_mesh_tasks_nv as *const ()),
        b"vkCmdDrawMeshTasksIndirectEXT" | b"vkCmdDrawMeshTasksIndirectNV" => {
            entry(crate::command::draw_mesh_tasks_indirect as *const ())
        }
        b"vkCmdDrawMeshTasksIndirectCountEXT" | b"vkCmdDrawMeshTasksIndirectCountNV" => {
            entry(crate::command::draw_mesh_tasks_indirect_count as *const ())
        }
        b"vkCmdPushDescriptorSetKHR" | b"vkCmdPushDescriptorSet" => {
            entry(crate::command::push_descriptor_set as *const ())
        }
        b"vkCmdPushDescriptorSet2KHR" | b"vkCmdPushDescriptorSet2" => {
            entry(crate::command::push_descriptor_set2 as *const ())
        }
        b"vkCmdPushDescriptorSetWithTemplate2KHR" | b"vkCmdPushDescriptorSetWithTemplate2" => {
            entry(crate::command::push_descriptor_set_with_template2 as *const ())
        }
        b"vkCmdPushConstants2KHR" | b"vkCmdPushConstants2" => {
            entry(crate::command::push_constants2 as *const ())
        }
        b"vkCmdEndRendering2KHR" | b"vkCmdEndRendering2EXT" => {
            entry(crate::command::end_rendering2 as *const ())
        }
        b"vkCmdBindDescriptorSets2KHR" | b"vkCmdBindDescriptorSets2" => {
            entry(crate::command::bind_descriptor_sets2 as *const ())
        }
        b"vkCreateRayTracingPipelinesKHR" => {
            entry(crate::object::create_ray_tracing_pipelines as *const ())
        }
        b"vkGetRayTracingShaderGroupHandlesKHR" => {
            entry(crate::object::get_ray_tracing_shader_group_handles as *const ())
        }
        b"vkGetRayTracingCaptureReplayShaderGroupHandlesKHR" => {
            entry(crate::object::get_ray_tracing_capture_replay_shader_group_handles as *const ())
        }
        b"vkCreateAccelerationStructureKHR" => {
            entry(crate::object::create_acceleration_structure as *const ())
        }
        b"vkDestroyAccelerationStructureKHR" => {
            entry(crate::object::destroy_acceleration_structure as *const ())
        }
        b"vkGetAccelerationStructureDeviceAddressKHR" => {
            entry(crate::object::get_acceleration_structure_device_address as *const ())
        }
        b"vkGetBufferDeviceAddress"
        | b"vkGetBufferDeviceAddressKHR"
        | b"vkGetBufferDeviceAddressEXT" => {
            entry(crate::object::get_buffer_device_address as *const ())
        }
        b"vkBuildAccelerationStructuresKHR" => {
            entry(crate::object::build_acceleration_structures as *const ())
        }
        b"vkCopyAccelerationStructureKHR" => {
            entry(crate::object::copy_acceleration_structure as *const ())
        }
        b"vkCopyAccelerationStructureToMemoryKHR" => {
            entry(crate::object::copy_acceleration_structure_to_memory as *const ())
        }
        b"vkCopyMemoryToAccelerationStructureKHR" => {
            entry(crate::object::copy_memory_to_acceleration_structure as *const ())
        }
        b"vkCmdBuildAccelerationStructuresKHR" => {
            entry(crate::command::build_acceleration_structures as *const ())
        }
        b"vkCmdBuildAccelerationStructuresIndirectKHR" => {
            entry(crate::command::build_acceleration_structures_indirect as *const ())
        }
        b"vkCmdCopyAccelerationStructureKHR" => {
            entry(crate::command::copy_acceleration_structure as *const ())
        }
        b"vkCmdCopyAccelerationStructureToMemoryKHR" => {
            entry(crate::command::copy_acceleration_structure_to_memory as *const ())
        }
        b"vkCmdCopyMemoryToAccelerationStructureKHR" => {
            entry(crate::command::copy_memory_to_acceleration_structure as *const ())
        }
        b"vkCmdTraceRaysIndirectKHR" => entry(crate::command::trace_rays_indirect as *const ()),
        b"vkCmdTraceRaysIndirect2KHR" => entry(crate::command::trace_rays_indirect2 as *const ()),
        b"vkCmdTraceRaysKHR" => entry(crate::command::trace_rays as *const ()),
        b"vkCmdTraceRaysNV" => entry(crate::command::trace_rays_nv as *const ()),
        b"vkCmdBuildAccelerationStructureNV" => {
            entry(crate::command::build_acceleration_structure_nv as *const ())
        }
        b"vkCmdCopyAccelerationStructureNV" => {
            entry(crate::command::copy_acceleration_structure_nv as *const ())
        }
        b"vkCmdWriteAccelerationStructuresPropertiesNV" => {
            entry(crate::command::write_acceleration_structures_properties_nv as *const ())
        }
        b"vkCmdBindPipelineShaderGroupNV" => {
            entry(crate::command::bind_pipeline_shader_group_nv as *const ())
        }
        b"vkCreateCommandPool" => entry(crate::object::create_command_pool as *const ()),
        b"vkDestroyCommandPool" => entry(crate::object::destroy_command_pool as *const ()),
        b"vkCreateQueryPool" => entry(crate::object::create_query_pool as *const ()),
        b"vkDestroyQueryPool" => entry(crate::object::destroy_query_pool as *const ()),
        b"vkGetQueryPoolResults" => entry(crate::object::get_query_pool_results as *const ()),
        b"vkResetQueryPool" | b"vkResetQueryPoolEXT" => {
            entry(crate::event::reset_query_pool as *const ())
        }
        b"vkCmdResetQueryPool" => entry(crate::command::reset_query_pool as *const ()),
        b"vkCmdBeginQuery" => entry(crate::command::begin_query as *const ()),
        b"vkCmdBeginQueryIndexedEXT" => entry(crate::command::begin_query_indexed as *const ()),
        b"vkCmdEndQuery" => entry(crate::command::end_query as *const ()),
        b"vkCmdEndQueryIndexedEXT" => entry(crate::command::end_query_indexed as *const ()),
        b"vkCmdWriteTimestamp" => entry(crate::command::write_timestamp as *const ()),
        b"vkCmdWriteTimestamp2" | b"vkCmdWriteTimestamp2KHR" => {
            entry(crate::command::write_timestamp2 as *const ())
        }
        b"vkCmdCopyQueryPoolResults" => entry(crate::command::copy_query_pool_results as *const ()),
        b"vkCmdSetEvent" => entry(crate::command::set_event as *const ()),
        b"vkCmdSetEvent2" | b"vkCmdSetEvent2KHR" => entry(crate::command::set_event2 as *const ()),
        b"vkCmdResetEvent" => entry(crate::command::reset_event as *const ()),
        b"vkCmdResetEvent2" | b"vkCmdResetEvent2KHR" => {
            entry(crate::command::reset_event2 as *const ())
        }
        b"vkCmdWaitEvents" => entry(crate::command::wait_events as *const ()),
        b"vkCmdWaitEvents2" | b"vkCmdWaitEvents2KHR" => {
            entry(crate::command::wait_events2 as *const ())
        }
        b"vkResetCommandPool" => entry(crate::command::reset_command_pool as *const ()),
        b"vkCreateEvent" => entry(crate::object::create_event as *const ()),
        b"vkDestroyEvent" => entry(crate::object::destroy_event as *const ()),
        b"vkCmdSetDepthBias2EXT" => entry(crate::command::set_depth_bias2 as *const ()),
        b"vkCmdSetAlphaToCoverageEnableEXT" => {
            entry(crate::command::set_alpha_to_coverage_enable as *const ())
        }
        b"vkCmdSetColorBlendEnableEXT" => {
            entry(crate::command::set_color_blend_enable as *const ())
        }
        b"vkCmdSetColorBlendEquationEXT" => {
            entry(crate::command::set_color_blend_equation as *const ())
        }
        b"vkCmdSetLogicOpEnableEXT" => entry(crate::command::set_logic_op_enable as *const ()),
        b"vkCmdSetPatchControlPointsEXT" => {
            entry(crate::command::set_patch_control_points as *const ())
        }
        b"vkCmdSetTessellationDomainOriginEXT" => {
            entry(crate::command::set_tessellation_domain_origin as *const ())
        }
        b"vkCmdSetDepthClipEnableEXT" => entry(crate::command::set_depth_clip_enable as *const ()),
        b"vkCmdSetDepthClipNegativeOneToOneEXT" => {
            entry(crate::command::set_depth_clip_negative_one_to_one as *const ())
        }
        b"vkCmdSetLineStipple" | b"vkCmdSetLineStippleEXT" | b"vkCmdSetLineStippleKHR" => {
            entry(crate::command::set_line_stipple as *const ())
        }
        b"vkCmdSetAlphaToOneEnableEXT" => {
            entry(crate::command::set_alpha_to_one_enable as *const ())
        }
        b"vkCmdDrawMultiEXT" => entry(crate::command::draw_multi as *const ()),
        b"vkCmdDrawMultiIndexedEXT" => entry(crate::command::draw_multi_indexed as *const ()),
        b"vkCmdWriteBufferMarkerAMD" => entry(crate::command::write_buffer_marker as *const ()),
        b"vkCmdSetPolygonModeEXT" => entry(crate::command::set_polygon_mode as *const ()),
        b"vkCmdSetRasterizationSamplesEXT" => {
            entry(crate::command::set_rasterization_samples as *const ())
        }
        b"vkCmdSetSampleMaskEXT" => entry(crate::command::set_sample_mask as *const ()),
        b"vkCmdSetColorWriteMaskEXT" => entry(crate::command::set_color_write_mask as *const ()),
        b"vkCmdSetVertexInputEXT" => entry(crate::command::set_vertex_input as *const ()),
        b"vkCmdSetProvokingVertexModeEXT" => {
            entry(crate::command::set_provoking_vertex_mode as *const ())
        }
        b"vkCmdSetLineRasterizationModeEXT" => {
            entry(crate::command::set_line_rasterization_mode as *const ())
        }
        b"vkCmdSetLineStippleEnableEXT" => {
            entry(crate::command::set_line_stipple_enable as *const ())
        }
        b"vkCmdSetSampleLocationsEXT" => entry(crate::command::set_sample_locations as *const ()),
        b"vkCmdSetDepthClampEnableEXT" => {
            entry(crate::command::set_depth_clamp_enable as *const ())
        }
        b"vkCmdSetRasterizationStreamEXT" => {
            entry(crate::command::set_rasterization_stream as *const ())
        }
        b"vkCmdSetConservativeRasterizationModeEXT" => {
            entry(crate::command::set_conservative_rasterization_mode as *const ())
        }
        b"vkCmdSetExtraPrimitiveOverestimationSizeEXT" => {
            entry(crate::command::set_extra_primitive_overestimation_size as *const ())
        }
        b"vkCmdSetSampleLocationsEnableEXT" => {
            entry(crate::command::set_sample_locations_enable as *const ())
        }
        b"vkCmdSetColorBlendAdvancedEXT" => {
            entry(crate::command::set_color_blend_advanced as *const ())
        }
        b"vkCmdSetRenderingAttachmentLocationsKHR" | b"vkCmdSetRenderingAttachmentLocations" => {
            entry(crate::command::set_rendering_attachment_locations as *const ())
        }
        b"vkCmdSetRenderingInputAttachmentIndicesKHR"
        | b"vkCmdSetRenderingInputAttachmentIndices" => {
            entry(crate::command::set_rendering_input_attachment_indices as *const ())
        }
        b"vkCmdSetFragmentShadingRateKHR" => {
            entry(crate::command::set_fragment_shading_rate as *const ())
        }
        b"vkCmdSetDeviceMask" | b"vkCmdSetDeviceMaskKHR" => {
            entry(crate::command::set_device_mask as *const ())
        }
        b"vkCmdSetRayTracingPipelineStackSizeKHR" => {
            entry(crate::command::set_ray_tracing_pipeline_stack_size as *const ())
        }
        b"vkCmdWriteAccelerationStructuresPropertiesKHR" => {
            entry(crate::command::write_acceleration_structures_properties as *const ())
        }
        b"vkCmdBindIndexBuffer3KHR" => entry(crate::command::bind_index_buffer3 as *const ()),
        b"vkCmdBindVertexBuffers3KHR" => entry(crate::command::bind_vertex_buffers3 as *const ()),
        b"vkCmdCopyMemoryKHR" => entry(crate::command::copy_memory as *const ()),
        b"vkCmdCopyMemoryToImageKHR" => entry(crate::command::copy_memory_to_image as *const ()),
        b"vkCmdCopyImageToMemoryKHR" => entry(crate::command::copy_image_to_memory as *const ()),
        b"vkCmdCopyQueryPoolResultsToMemoryKHR" => {
            entry(crate::command::copy_query_pool_results_to_memory as *const ())
        }
        b"vkCmdDispatchIndirect2KHR" => entry(crate::command::dispatch_indirect2 as *const ()),
        b"vkCmdDrawIndirect2KHR" => entry(crate::command::draw_indirect2 as *const ()),
        b"vkCmdDrawIndexedIndirect2KHR" => {
            entry(crate::command::draw_indexed_indirect2 as *const ())
        }
        b"vkCmdDrawIndirectCount2KHR" => entry(crate::command::draw_indirect_count2 as *const ()),
        b"vkCmdDrawIndexedIndirectCount2KHR" => {
            entry(crate::command::draw_indexed_indirect_count2 as *const ())
        }
        b"vkCmdDrawMeshTasksIndirect2EXT" => {
            entry(crate::command::draw_mesh_tasks_indirect2 as *const ())
        }
        b"vkCmdDrawMeshTasksIndirectCount2EXT" => {
            entry(crate::command::draw_mesh_tasks_indirect_count2 as *const ())
        }
        b"vkCmdFillMemoryKHR" => entry(crate::command::fill_memory as *const ()),
        b"vkCmdUpdateMemoryKHR" => entry(crate::command::update_memory as *const ()),
        b"vkCmdBeginConditionalRendering2EXT" => {
            entry(crate::command::begin_conditional_rendering2 as *const ())
        }
        b"vkCmdWriteMarkerToMemoryAMD" => {
            entry(crate::command::write_marker_to_memory as *const ())
        }
        b"vkCreateAccelerationStructure2KHR" => {
            entry(crate::object::create_acceleration_structure2 as *const ())
        }
        b"vkCmdBeginConditionalRenderingEXT" => {
            entry(crate::command::begin_conditional_rendering as *const ())
        }
        b"vkCmdEndConditionalRenderingEXT" => {
            entry(crate::command::end_conditional_rendering as *const ())
        }
        b"vkCmdSetDiscardRectangleEXT" => entry(crate::command::set_discard_rectangle as *const ()),
        b"vkCmdSetDiscardRectangleEnableEXT" => {
            entry(crate::command::set_discard_rectangle_enable as *const ())
        }
        b"vkCmdSetDiscardRectangleModeEXT" => {
            entry(crate::command::set_discard_rectangle_mode as *const ())
        }
        b"vkCmdSetExclusiveScissorNV" => entry(crate::command::set_exclusive_scissor as *const ()),
        b"vkCmdSetExclusiveScissorEnableNV" => {
            entry(crate::command::set_exclusive_scissor_enable as *const ())
        }
        b"vkCmdSetViewportWScalingNV" => entry(crate::command::set_viewport_w_scaling as *const ()),
        b"vkCmdSetViewportWScalingEnableNV" => {
            entry(crate::command::set_viewport_w_scaling_enable as *const ())
        }
        b"vkCmdSetCoarseSampleOrderNV" => {
            entry(crate::command::set_coarse_sample_order as *const ())
        }
        b"vkCmdSetCoverageModulationTableNV" => {
            entry(crate::command::set_coverage_modulation_table as *const ())
        }
        b"vkCmdSetCoverageModulationModeNV" => {
            entry(crate::command::set_coverage_modulation_mode as *const ())
        }
        b"vkCmdSetCoverageModulationTableEnableNV" => {
            entry(crate::command::set_coverage_modulation_table_enable as *const ())
        }
        b"vkCmdSetCoverageReductionModeNV" => {
            entry(crate::command::set_coverage_reduction_mode as *const ())
        }
        b"vkGetDescriptorSetLayoutSizeEXT" => {
            entry(crate::object::get_descriptor_set_layout_size as *const ())
        }
        b"vkGetDescriptorSetLayoutBindingOffsetEXT" => {
            entry(crate::object::get_descriptor_set_layout_binding_offset as *const ())
        }
        b"vkGetDescriptorEXT" => entry(crate::object::get_descriptor as *const ()),
        b"vkTransitionImageLayout" | b"vkTransitionImageLayoutEXT" => {
            entry(crate::hostimage::transition_image_layout as *const ())
        }
        b"vkCopyMemoryToImage" | b"vkCopyMemoryToImageEXT" => {
            entry(crate::hostimage::copy_memory_to_image as *const ())
        }
        b"vkCopyImageToMemory" | b"vkCopyImageToMemoryEXT" => {
            entry(crate::hostimage::copy_image_to_memory as *const ())
        }
        b"vkCopyImageToImage" | b"vkCopyImageToImageEXT" => {
            entry(crate::hostimage::copy_image_to_image as *const ())
        }
        b"vkCmdBindDescriptorBuffersEXT" => {
            entry(crate::command::bind_descriptor_buffers as *const ())
        }
        b"vkCmdSetDescriptorBufferOffsetsEXT" => {
            entry(crate::command::set_descriptor_buffer_offsets as *const ())
        }
        b"vkQueueSubmit" => entry(crate::queue::submit as *const ()),
        b"vkQueueBindSparse" => entry(crate::queue::bind_sparse as *const ()),
        b"vkQueueSubmit2" | b"vkQueueSubmit2KHR" => entry(crate::queue::submit2 as *const ()),
        b"vkQueueWaitIdle" => entry(crate::wait::queue_wait_idle as *const ()),
        b"vkDeviceWaitIdle" => entry(crate::wait::device_wait_idle as *const ()),
        b"vkCreateFence" => entry(crate::wait::create_fence as *const ()),
        b"vkDestroyFence" => entry(crate::wait::destroy_fence as *const ()),
        b"vkWaitForFences" => entry(crate::wait::wait_for_fences as *const ()),
        b"vkResetFences" => entry(crate::wait::reset_fences as *const ()),
        b"vkGetFenceStatus" => entry(crate::wait::get_fence_status as *const ()),
        b"vkGetEventStatus" => entry(crate::wait::get_event_status as *const ()),
        b"vkWaitForEvents" => entry(crate::event::wait_for_events as *const ()),
        b"vkGetSemaphoreCounterValue" | b"vkGetSemaphoreCounterValueKHR" => {
            entry(crate::wait::get_semaphore_counter_value as *const ())
        }
        b"vkSignalSemaphore" | b"vkSignalSemaphoreKHR" => {
            entry(crate::wait::signal_semaphore as *const ())
        }
        b"vkWaitSemaphores" | b"vkWaitSemaphoresKHR" => {
            entry(crate::wait::wait_semaphores as *const ())
        }
        b"vkQueuePresentKHR" => entry(crate::queue::present as *const ()),
        b"vkSetDebugUtilsObjectNameEXT" => {
            entry(crate::object::set_debug_utils_object_name as *const ())
        }
        b"vkDebugMarkerSetObjectNameEXT" => {
            entry(crate::object::debug_marker_set_object_name as *const ())
        }
        _ => crate::coverage::trap(name.to_bytes()),
    }
}

fn entry(pointer: *const ()) -> vk::PFN_vkVoidFunction {
    Some(unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>(pointer) })
}
