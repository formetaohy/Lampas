use ash::vk::{self, Handle};
use lampas_core::ObjectKind;
use lampas_model::vulkan::Submission;

use crate::state;

pub unsafe extern "system" fn submit(
    queue: vk::Queue,
    submit_count: u32,
    submits: *const vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let Some(next) = state::queue_next(queue) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.queue_submit)(queue, submit_count, submits, fence) };
    if result != vk::Result::SUCCESS || submits.is_null() {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let submits = unsafe { std::slice::from_raw_parts(submits, submit_count as usize) };
    for submit in submits {
        let command_buffers = if submit.p_command_buffers.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    submit.p_command_buffers,
                    submit.command_buffer_count as usize,
                )
            }
            .iter()
            .map(|command_buffer| {
                layer.object_id(ObjectKind::CommandBuffer, command_buffer.as_raw() as usize)
            })
            .collect()
        };
        layer.record_submit(Submission {
            queue: 0,
            command_buffers,
            wait_semaphores: submit.wait_semaphore_count,
            signal_semaphores: submit.signal_semaphore_count,
        });
    }
    result
}

pub unsafe extern "system" fn present(
    queue: vk::Queue,
    present_info: *const vk::PresentInfoKHR<'_>,
) -> vk::Result {
    let Some(next) = state::queue_next(queue) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_present) = next.queue_present else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { next_present(queue, present_info) };
    if present_info.is_null() {
        return result;
    }
    let info = unsafe { &*present_info };
    let swapchain = if info.p_swapchains.is_null() || info.swapchain_count == 0 {
        vk::SwapchainKHR::null()
    } else {
        unsafe { *info.p_swapchains }
    };
    let image_index = if info.p_image_indices.is_null() {
        0
    } else {
        unsafe { *info.p_image_indices }
    };
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    let swapchain = layer.object_id(ObjectKind::Swapchain, swapchain.as_raw() as usize);
    layer.record_present(swapchain, image_index);
    result
}
