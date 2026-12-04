use std::ffi::{CStr, c_char};

use ash::vk;

pub fn device_entry(name: *const c_char) -> vk::PFN_vkVoidFunction {
    let name = unsafe { CStr::from_ptr(name) };
    match name.to_bytes() {
        b"vkCreateBuffer" => entry(crate::object::create_buffer as *const ()),
        b"vkDestroyBuffer" => entry(crate::object::destroy_buffer as *const ()),
        b"vkCreateImage" => entry(crate::object::create_image as *const ()),
        b"vkDestroyImage" => entry(crate::object::destroy_image as *const ()),
        b"vkCreateImageView" => entry(crate::object::create_image_view as *const ()),
        b"vkDestroyImageView" => entry(crate::object::destroy_image_view as *const ()),
        b"vkCreateSampler" => entry(crate::object::create_sampler as *const ()),
        b"vkDestroySampler" => entry(crate::object::destroy_sampler as *const ()),
        b"vkCreateShaderModule" => entry(crate::object::create_shader_module as *const ()),
        b"vkDestroyShaderModule" => entry(crate::object::destroy_shader_module as *const ()),
        b"vkCreateRenderPass" => entry(crate::object::create_render_pass as *const ()),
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
        b"vkUpdateDescriptorSets" => entry(crate::object::update_descriptor_sets as *const ()),
        b"vkCreateSwapchainKHR" => entry(crate::object::create_swapchain as *const ()),
        b"vkDestroySwapchainKHR" => entry(crate::object::destroy_swapchain as *const ()),
        b"vkGetSwapchainImagesKHR" => entry(crate::object::get_swapchain_images as *const ()),
        b"vkGetDeviceQueue" => entry(crate::object::get_device_queue as *const ()),
        b"vkGetDeviceQueue2" => entry(crate::object::get_device_queue2 as *const ()),
        b"vkAllocateCommandBuffers" => entry(crate::command::allocate_command_buffers as *const ()),
        b"vkFreeCommandBuffers" => entry(crate::command::free_command_buffers as *const ()),
        b"vkResetCommandBuffer" => entry(crate::command::reset_command_buffer as *const ()),
        b"vkBeginCommandBuffer" => entry(crate::command::begin_command_buffer as *const ()),
        b"vkEndCommandBuffer" => entry(crate::command::end_command_buffer as *const ()),
        b"vkCmdBeginRenderPass" => entry(crate::command::begin_render_pass as *const ()),
        b"vkCmdEndRenderPass" => entry(crate::command::end_render_pass as *const ()),
        b"vkCmdBeginRendering" => entry(crate::command::begin_rendering as *const ()),
        b"vkCmdEndRendering" => entry(crate::command::end_rendering as *const ()),
        b"vkCmdBindPipeline" => entry(crate::command::bind_pipeline as *const ()),
        b"vkCmdBindDescriptorSets" => entry(crate::command::bind_descriptor_sets as *const ()),
        b"vkCmdBindVertexBuffers" => entry(crate::command::bind_vertex_buffers as *const ()),
        b"vkCmdBindVertexBuffers2" => entry(crate::command::bind_vertex_buffers2 as *const ()),
        b"vkCmdBindIndexBuffer" => entry(crate::command::bind_index_buffer as *const ()),
        b"vkCmdPushConstants" => entry(crate::command::push_constants as *const ()),
        b"vkCmdSetViewport" => entry(crate::command::set_viewport as *const ()),
        b"vkCmdSetScissor" => entry(crate::command::set_scissor as *const ()),
        b"vkCmdDraw" => entry(crate::command::draw as *const ()),
        b"vkCmdDrawIndexed" => entry(crate::command::draw_indexed as *const ()),
        b"vkCmdDrawIndirect" => entry(crate::command::draw_indirect as *const ()),
        b"vkCmdDrawIndexedIndirect" => entry(crate::command::draw_indexed_indirect as *const ()),
        b"vkCmdDispatch" => entry(crate::command::dispatch as *const ()),
        b"vkCmdDispatchIndirect" => entry(crate::command::dispatch_indirect as *const ()),
        b"vkCmdCopyBuffer" => entry(crate::command::copy_buffer as *const ()),
        b"vkCmdCopyBufferToImage" => entry(crate::command::copy_buffer_to_image as *const ()),
        b"vkCmdCopyImageToBuffer" => entry(crate::command::copy_image_to_buffer as *const ()),
        b"vkCmdPipelineBarrier" => entry(crate::command::pipeline_barrier as *const ()),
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
        b"vkQueueSubmit" => entry(crate::queue::submit as *const ()),
        b"vkQueuePresentKHR" => entry(crate::queue::present as *const ()),
        b"vkSetDebugUtilsObjectNameEXT" => {
            entry(crate::object::set_debug_utils_object_name as *const ())
        }
        b"vkDebugMarkerSetObjectNameEXT" => {
            entry(crate::object::debug_marker_set_object_name as *const ())
        }
        _ => None,
    }
}

fn entry(pointer: *const ()) -> vk::PFN_vkVoidFunction {
    Some(unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>(pointer) })
}
