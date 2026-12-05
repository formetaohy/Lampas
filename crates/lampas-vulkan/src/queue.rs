use ash::vk::{self, Handle};
use lampas_core::ObjectKind;
use lampas_model::vulkan::{Present, PresentSwapchain, Recording, SemaphoreSignal};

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

fn drain_device_queues(device: usize, trigger: vk::Queue) -> Vec<String> {
    let queues: Vec<(vk::Queue, crate::ffi::FnQueueWaitIdle)> = {
        let layer = state::layer();
        layer
            .queues
            .iter()
            .filter(|(_, data)| data.device == device)
            .filter_map(|(handle, data)| {
                let queue = vk::Queue::from_raw(*handle as u64);
                (queue != trigger)
                    .then(|| data.next.queue_wait_idle.map(|wait| (queue, wait)))
                    .flatten()
            })
            .collect()
    };
    let mut warnings = Vec::new();
    for (queue, wait) in queues {
        let result = unsafe { wait(queue) };
        if result != vk::Result::SUCCESS {
            warnings.push(format!(
                "content snapshot could not drain vk queue 0x{:x}: {result:?}",
                queue.as_raw()
            ));
        }
    }
    warnings
}

fn drain_job_devices(job: &mut crate::readback::CaptureJob, trigger: vk::Queue) {
    let devices: std::collections::BTreeSet<usize> = job
        .snapshots
        .iter()
        .map(|snapshot| snapshot.device.as_raw() as usize)
        .collect();
    for device in devices {
        job.warnings.extend(drain_device_queues(device, trigger));
    }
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
    if let Some(mut job) = job {
        drain_job_devices(&mut job, queue);
        let (contents, warnings) = job.execute();
        let mut layer = state::layer();
        layer.complete_start(job.stage, contents, warnings);
    }
    let descriptor_sequence = {
        let mut layer = state::layer();
        layer.snapshot_descriptors_for(&recordings)
    };
    let result = unsafe { (next.queue_submit)(queue, submit_count, submits, fence) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    for submit in pending {
        layer.record_submit(
            queue,
            submit.recordings,
            submit.waits,
            submit.signals,
            descriptor_sequence,
        );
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
    if let Some(mut job) = job {
        drain_job_devices(&mut job, queue);
        let (contents, warnings) = job.execute();
        let mut layer = state::layer();
        layer.complete_start(job.stage, contents, warnings);
    }
    let descriptor_sequence = {
        let mut layer = state::layer();
        layer.snapshot_descriptors_for(&recordings)
    };
    let result = unsafe { next_submit(queue, submit_count, submits, fence) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return result;
    }
    for submit in pending {
        layer.record_submit(
            queue,
            submit.recordings,
            submit.waits,
            submit.signals,
            descriptor_sequence,
        );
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

fn present_id(info: &vk::PresentInfoKHR<'_>) -> u64 {
    let Some(pointer) = (unsafe {
        crate::ffi::chain_find::<vk::PresentIdKHR<'_>>(
            info.p_next,
            vk::StructureType::PRESENT_ID_KHR.as_raw(),
        )
    }) else {
        return 0;
    };
    let present = unsafe { &*pointer };
    if present.p_present_ids.is_null() || present.swapchain_count == 0 {
        return 0;
    }
    unsafe { *present.p_present_ids }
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
    let pending = {
        let mut layer = state::layer();
        if !layer.capturing() || info.p_swapchains.is_null() || info.swapchain_count == 0 {
            None
        } else {
            let swapchain_handles = unsafe {
                std::slice::from_raw_parts(info.p_swapchains, info.swapchain_count as usize)
            };
            let image_indices: Vec<u32> = if info.p_image_indices.is_null() {
                vec![0; info.swapchain_count as usize]
            } else {
                unsafe {
                    std::slice::from_raw_parts(info.p_image_indices, info.swapchain_count as usize)
                }
                .to_vec()
            };
            let mut swapchains = Vec::with_capacity(swapchain_handles.len());
            for (swapchain, image_index) in swapchain_handles.iter().zip(image_indices) {
                let swapchain_id =
                    layer.object_id(ObjectKind::Swapchain, swapchain.as_raw() as usize);
                let image = match layer.swapchain_image(*swapchain, image_index) {
                    Some(image) => image,
                    None => {
                        layer.warning(format!(
                            "the presented image {image_index} of swapchain #{} was never enumerated",
                            swapchain_id.raw()
                        ));
                        lampas_core::ObjectId::NONE
                    }
                };
                swapchains.push(PresentSwapchain {
                    swapchain: swapchain_id,
                    image,
                    image_index,
                });
            }
            let waits = binary_signals(
                &mut layer,
                info.wait_semaphore_count,
                info.p_wait_semaphores,
                &[],
                &[],
            );
            let frame_index = layer.present_count + 1;
            layer.sequence += 1;
            let present = Present {
                sequence: layer.sequence,
                queue: layer.queue_info(queue).map(|info| info.id).unwrap_or(0),
                frame_index,
                present_id: present_id(info),
                swapchains,
                waits,
            };
            let outcome = layer.begin_present(&present, queue);
            Some((present, outcome))
        }
    };
    let result = unsafe { next_present(queue, present_info) };
    if let Some((present, outcome)) = pending {
        let job = match outcome {
            crate::frame::PresentOutcome::Ignored => None,
            crate::frame::PresentOutcome::RecordOnly => {
                let mut layer = state::layer();
                layer.finish_present(present);
                None
            }
            crate::frame::PresentOutcome::Boundary(mut job) => {
                let mut layer = state::layer();
                layer.finish_present(present);
                drop(layer);
                drain_job_devices(&mut job, queue);
                Some(job)
            }
        };
        if let Some(job) = job {
            let (contents, warnings) = job.execute();
            let mut layer = state::layer();
            layer.complete(job.stage, contents, warnings);
        }
    }
    result
}
