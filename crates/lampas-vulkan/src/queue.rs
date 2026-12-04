use ash::vk::{self, Handle};
use lampas_core::ObjectKind;
use lampas_model::vulkan::{Present, Recording, SemaphoreSignal};

use crate::state;

#[derive(Default)]
struct PendingSubmit {
    recordings: Vec<Recording>,
    waits: Vec<SemaphoreSignal>,
    signals: Vec<SemaphoreSignal>,
}

fn semaphore_signal(
    layer: &mut state::Layer,
    semaphore: vk::Semaphore,
    value: u64,
    stage_mask: u64,
) -> SemaphoreSignal {
    SemaphoreSignal {
        semaphore: layer.object_id(ObjectKind::Semaphore, semaphore.as_raw() as usize),
        value,
        stage_mask,
    }
}

fn binary_signals(
    layer: &mut state::Layer,
    count: u32,
    semaphores: *const vk::Semaphore,
    values: &[u64],
    stage_masks: &[u64],
) -> Vec<SemaphoreSignal> {
    if semaphores.is_null() || count == 0 {
        return Vec::new();
    }
    let handles = unsafe { std::slice::from_raw_parts(semaphores, count as usize) }.to_vec();
    handles
        .into_iter()
        .enumerate()
        .map(|(index, semaphore)| {
            let value = values.get(index).copied().unwrap_or(0);
            let stage_mask = stage_masks.get(index).copied().unwrap_or(0);
            semaphore_signal(layer, semaphore, value, stage_mask)
        })
        .collect()
}

struct TimelineValues {
    waits: Vec<u64>,
    signals: Vec<u64>,
}

fn timeline_values(submit: &vk::SubmitInfo<'_>) -> TimelineValues {
    let pointer = unsafe {
        crate::ffi::chain_find::<vk::TimelineSemaphoreSubmitInfo<'_>>(
            submit.p_next,
            vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO.as_raw(),
        )
    };
    let Some(pointer) = pointer else {
        return TimelineValues {
            waits: Vec::new(),
            signals: Vec::new(),
        };
    };
    let info = unsafe { &*pointer };
    let waits = collect_u64(
        info.p_wait_semaphore_values,
        info.wait_semaphore_value_count,
    );
    let signals = collect_u64(
        info.p_signal_semaphore_values,
        info.signal_semaphore_value_count,
    );
    TimelineValues { waits, signals }
}

fn collect_u64(values: *const u64, count: u32) -> Vec<u64> {
    if values.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(values, count as usize) }.to_vec()
}

fn wait_stage_masks(submit: &vk::SubmitInfo<'_>) -> Vec<u64> {
    if submit.p_wait_dst_stage_mask.is_null() || submit.wait_semaphore_count == 0 {
        return Vec::new();
    }
    unsafe {
        std::slice::from_raw_parts(
            submit.p_wait_dst_stage_mask,
            submit.wait_semaphore_count as usize,
        )
    }
    .iter()
    .map(|mask| u64::from(mask.as_raw()))
    .collect()
}

pub unsafe extern "system" fn submit(
    queue: vk::Queue,
    submit_count: u32,
    submits: *const vk::SubmitInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let Some(next) = state::queue_next(queue) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    if submits.is_null() || submit_count == 0 {
        return unsafe { (next.queue_submit)(queue, submit_count, submits, fence) };
    }
    let pending = {
        let mut layer = state::layer();
        if !layer.capturing() {
            return unsafe { (next.queue_submit)(queue, submit_count, submits, fence) };
        }
        let submits = unsafe { std::slice::from_raw_parts(submits, submit_count as usize) };
        let mut pending = Vec::with_capacity(submits.len());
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
                .to_vec()
            };
            let mut recordings = Vec::with_capacity(command_buffers.len());
            for command_buffer in command_buffers {
                match layer.recording_of(command_buffer) {
                    Some(recording) => recordings.push(recording),
                    None => layer.warning(
                        "capture submitted a command buffer that was never recorded".to_owned(),
                    ),
                }
            }
            let timeline = timeline_values(submit);
            let waits = binary_signals(
                &mut layer,
                submit.wait_semaphore_count,
                submit.p_wait_semaphores,
                &timeline.waits,
                &wait_stage_masks(submit),
            );
            let signals = binary_signals(
                &mut layer,
                submit.signal_semaphore_count,
                submit.p_signal_semaphores,
                &timeline.signals,
                &[],
            );
            pending.push(PendingSubmit {
                recordings,
                waits,
                signals,
            });
        }
        pending
    };
    let recordings: Vec<Recording> = pending
        .iter()
        .flat_map(|submit| submit.recordings.iter().copied())
        .collect();
    let job = {
        let mut layer = state::layer();
        layer.prepare_submit(queue, &recordings)
    };
    if let Some(job) = job {
        let (contents, warnings) = job.execute();
        let mut layer = state::layer();
        layer.complete_start(job.stage, contents, warnings);
    }
    let result = unsafe { (next.queue_submit)(queue, submit_count, submits, fence) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    for submit in pending {
        layer.record_submit(queue, submit.recordings, submit.waits, submit.signals);
    }
    layer.commit_submit(&recordings);
    result
}

pub unsafe extern "system" fn submit2(
    queue: vk::Queue,
    submit_count: u32,
    submits: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let layer = state::layer();
    let Some(next) = layer
        .queue_data(queue)
        .map(|data| std::sync::Arc::clone(&data.next))
    else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_submit) = next.queue_submit2 else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    drop(layer);
    if submits.is_null() || submit_count == 0 {
        return unsafe { next_submit(queue, submit_count, submits, fence) };
    }
    let pending = {
        let mut layer = state::layer();
        if !layer.capturing() {
            return unsafe { next_submit(queue, submit_count, submits, fence) };
        }
        let submits = unsafe { std::slice::from_raw_parts(submits, submit_count as usize) };
        let mut pending = Vec::with_capacity(submits.len());
        for submit in submits {
            let mut recordings = Vec::new();
            if !submit.p_command_buffer_infos.is_null() {
                let infos = unsafe {
                    std::slice::from_raw_parts(
                        submit.p_command_buffer_infos,
                        submit.command_buffer_info_count as usize,
                    )
                };
                for info in infos {
                    if info.command_buffer.is_null() {
                        continue;
                    }
                    match layer.recording_of(info.command_buffer) {
                        Some(recording) => recordings.push(recording),
                        None => layer.warning(
                            "capture submitted a command buffer that was never recorded".to_owned(),
                        ),
                    }
                }
            }
            let waits = semaphore_submits(
                &mut layer,
                submit.wait_semaphore_info_count,
                submit.p_wait_semaphore_infos,
            );
            let signals = semaphore_submits(
                &mut layer,
                submit.signal_semaphore_info_count,
                submit.p_signal_semaphore_infos,
            );
            pending.push(PendingSubmit {
                recordings,
                waits,
                signals,
            });
        }
        pending
    };
    let recordings: Vec<Recording> = pending
        .iter()
        .flat_map(|submit| submit.recordings.iter().copied())
        .collect();
    let job = {
        let mut layer = state::layer();
        layer.prepare_submit(queue, &recordings)
    };
    if let Some(job) = job {
        let (contents, warnings) = job.execute();
        let mut layer = state::layer();
        layer.complete_start(job.stage, contents, warnings);
    }
    let result = unsafe { next_submit(queue, submit_count, submits, fence) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    for submit in pending {
        layer.record_submit(queue, submit.recordings, submit.waits, submit.signals);
    }
    layer.commit_submit(&recordings);
    result
}

fn semaphore_submits(
    layer: &mut state::Layer,
    count: u32,
    infos: *const vk::SemaphoreSubmitInfo<'_>,
) -> Vec<SemaphoreSignal> {
    if infos.is_null() || count == 0 {
        return Vec::new();
    }
    let entries = unsafe { std::slice::from_raw_parts(infos, count as usize) };
    entries
        .iter()
        .filter(|info| !info.semaphore.is_null())
        .map(|info| semaphore_signal(layer, info.semaphore, info.value, info.stage_mask.as_raw()))
        .collect()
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
    if present_info.is_null() {
        return unsafe { next_present(queue, present_info) };
    }
    let info = unsafe { &*present_info };
    let job = {
        let mut layer = state::layer();
        if !layer.capturing() || info.p_swapchains.is_null() || info.swapchain_count == 0 {
            None
        } else {
            let swapchain = unsafe { *info.p_swapchains };
            let image_index = if info.p_image_indices.is_null() {
                0
            } else {
                unsafe { *info.p_image_indices }
            };
            let swapchain_id = layer.object_id(ObjectKind::Swapchain, swapchain.as_raw() as usize);
            let image = match layer.swapchain_image(swapchain, image_index) {
                Some(image) => {
                    layer.set_image_layouts(
                        image,
                        &lampas_model::vulkan::SubresourceRange {
                            aspect: vk::ImageAspectFlags::COLOR.as_raw(),
                            base_mip_level: 0,
                            level_count: lampas_model::vulkan::layout::REMAINING_MIP_LEVELS,
                            base_array_layer: 0,
                            layer_count: lampas_model::vulkan::layout::REMAINING_ARRAY_LAYERS,
                        },
                        vk::ImageLayout::PRESENT_SRC_KHR.as_raw() as u32,
                    );
                    image
                }
                None => {
                    layer.warning("the presented swapchain image was never enumerated".to_owned());
                    lampas_core::ObjectId::from_raw(0)
                }
            };
            let frame_index = layer.present_count + 1;
            layer.sequence += 1;
            let sequence = layer.sequence;
            let present = Present {
                sequence,
                queue: layer.queue_info(queue).map(|info| info.id).unwrap_or(0),
                swapchain: swapchain_id,
                image,
                image_index,
                frame_index,
            };
            layer.prepare_present(present, queue)
        }
    };
    if let Some(job) = job {
        let (contents, warnings) = job.execute();
        let mut layer = state::layer();
        layer.complete(job.stage, contents, warnings);
    }
    unsafe { next_present(queue, present_info) }
}
