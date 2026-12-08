use std::collections::BTreeSet;

use ash::vk::{self, Handle};
use lampas_core::ObjectKind;
use lampas_model::vulkan::{Present, PresentSwapchain, SemaphoreSignal};

use crate::frame::SubmitCapture;
use crate::state;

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

fn capture_submits(layer: &mut state::Layer, submits: &[vk::SubmitInfo<'_>]) -> Vec<SubmitCapture> {
    let mut captures = Vec::with_capacity(submits.len());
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
            match crate::frame::recording_of_shared(command_buffer) {
                Some(recording) => recordings.push(recording),
                None => layer.warning(
                    "capture submitted a command buffer that was never recorded".to_owned(),
                ),
            }
        }
        let timeline = timeline_values(submit);
        let waits = binary_signals(
            layer,
            submit.wait_semaphore_count,
            submit.p_wait_semaphores,
            &timeline.waits,
            &wait_stage_masks(submit),
        );
        let signals = binary_signals(
            layer,
            submit.signal_semaphore_count,
            submit.p_signal_semaphores,
            &timeline.signals,
            &[],
        );
        captures.push(SubmitCapture {
            recordings,
            waits,
            signals,
            kind: lampas_model::vulkan::SubmissionKind::Submit,
        });
    }
    captures
}

fn capture_semaphore_submits(
    layer: &mut state::Layer,
    submits: &[vk::SubmitInfo2<'_>],
) -> Vec<SubmitCapture> {
    let mut captures = Vec::with_capacity(submits.len());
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
                match crate::frame::recording_of_shared(info.command_buffer) {
                    Some(recording) => recordings.push(recording),
                    None => layer.warning(
                        "capture submitted a command buffer that was never recorded".to_owned(),
                    ),
                }
            }
        }
        let waits = semaphore_submits(
            layer,
            submit.wait_semaphore_info_count,
            submit.p_wait_semaphore_infos,
        );
        let signals = semaphore_submits(
            layer,
            submit.signal_semaphore_info_count,
            submit.p_signal_semaphore_infos,
        );
        captures.push(SubmitCapture {
            recordings,
            waits,
            signals,
            kind: lampas_model::vulkan::SubmissionKind::Submit2,
        });
    }
    captures
}

pub fn drain_queues(waits: Vec<(vk::Queue, crate::ffi::FnQueueWaitIdle)>) -> Vec<String> {
    let mut warnings = Vec::new();
    for (queue, wait) in waits {
        let result = unsafe {
            let _call = crate::gate::driver().enter(queue);
            wait(queue)
        };
        if result != vk::Result::SUCCESS {
            warnings.push(format!(
                "content snapshot could not drain vk queue 0x{:x}: {result:?}",
                queue.as_raw()
            ));
        }
    }
    warnings
}

fn stage_job(job: Option<crate::readback::CaptureJob>) -> Option<u64> {
    let job = job?;
    let triggers: BTreeSet<usize> = job
        .snapshots
        .iter()
        .map(|snapshot| snapshot.queue.as_raw() as usize)
        .collect();
    let waits = state::layer().drain_queues(&triggers);
    let warnings = drain_queues(waits);
    state::layer().stage_job(job, warnings)
}

fn complete_indirect(plan: &mut crate::frame::SubmitPlan, queue: vk::Queue) {
    let crate::frame::SubmitPlan::Reserved(reserve) = plan else {
        return;
    };
    if reserve
        .indirect
        .iter()
        .all(|scan| scan.dispatches.is_empty())
    {
        state::layer().complete_submit(plan, queue);
        return;
    }
    let scans = std::mem::take(&mut reserve.indirect);
    let devices: BTreeSet<usize> = scans
        .iter()
        .flat_map(|scan| scan.dispatches.iter())
        .filter_map(|(_, slice)| crate::indirect::device_of_slice(slice))
        .collect();
    let triggers: BTreeSet<usize> = devices
        .iter()
        .flat_map(|device| crate::indirect::queues_of_device(*device))
        .map(|handle| handle.as_raw() as usize)
        .collect();
    let waits = state::layer().drain_queues(&triggers);
    let _warnings = drain_queues(waits);
    let readback = crate::indirect::read_structs(scans, queue);
    let mut layer = state::layer();
    if let crate::frame::SubmitPlan::Reserved(reserve) = plan {
        reserve.indirect = readback;
    }
    layer.complete_submit(plan, queue);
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
    let prepared = {
        let mut layer = state::layer();
        if submits.is_null() || submit_count == 0 {
            None
        } else {
            layer.begin_submission().map(|ticket| {
                let submits = unsafe { std::slice::from_raw_parts(submits, submit_count as usize) };
                let captures = capture_submits(&mut layer, submits);
                let plan = layer.plan_submit(queue, &captures);
                (ticket, plan, captures)
            })
        }
    };
    let Some((ticket, mut plan, captures)) = prepared else {
        return unsafe { (next.queue_submit)(queue, submit_count, submits, fence) };
    };
    complete_indirect(&mut plan, queue);
    let staged = stage_job(plan.take_job());
    let result = unsafe {
        let _call = crate::gate::driver().enter(queue);
        (next.queue_submit)(queue, submit_count, submits, fence)
    };
    if result != vk::Result::SUCCESS {
        let mut layer = state::layer();
        if let Some(sequence) = staged {
            layer.discard_content(sequence);
        }
        layer.blocker(format!(
            "vkQueueSubmit returned {result:?} while capture was recording, so the frame's submission stream is incomplete and replay refuses this capture"
        ));
        return result;
    }
    let fence_id =
        crate::state::object_id_of(lampas_core::ObjectKind::Fence, fence.as_raw() as usize);
    let mut layer = state::layer();
    layer.record_submit(&mut plan, captures, fence_id);
    drop(layer);
    drop(ticket);
    result
}

pub unsafe extern "system" fn submit2(
    queue: vk::Queue,
    submit_count: u32,
    submits: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let Some(next) = state::queue_next(queue) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(next_submit) = next.queue_submit2 else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let prepared = {
        let mut layer = state::layer();
        if submits.is_null() || submit_count == 0 {
            None
        } else {
            layer.begin_submission().map(|ticket| {
                let submits = unsafe { std::slice::from_raw_parts(submits, submit_count as usize) };
                let captures = capture_semaphore_submits(&mut layer, submits);
                let plan = layer.plan_submit(queue, &captures);
                (ticket, plan, captures)
            })
        }
    };
    let Some((ticket, mut plan, captures)) = prepared else {
        return unsafe { next_submit(queue, submit_count, submits, fence) };
    };
    complete_indirect(&mut plan, queue);
    let staged = stage_job(plan.take_job());
    let result = unsafe {
        let _call = crate::gate::driver().enter(queue);
        next_submit(queue, submit_count, submits, fence)
    };
    if result != vk::Result::SUCCESS {
        let mut layer = state::layer();
        if let Some(sequence) = staged {
            layer.discard_content(sequence);
        }
        layer.blocker(format!(
            "vkQueueSubmit2 returned {result:?} while capture was recording, so the frame's submission stream is incomplete and replay refuses this capture"
        ));
        return result;
    }
    let fence_id =
        crate::state::object_id_of(lampas_core::ObjectKind::Fence, fence.as_raw() as usize);
    let mut layer = state::layer();
    layer.record_submit(&mut plan, captures, fence_id);
    drop(layer);
    drop(ticket);
    result
}

fn sparse_memory_binds(
    layer: &mut state::Layer,
    count: u32,
    binds: *const vk::SparseMemoryBind,
) -> Vec<lampas_model::vulkan::SparseMemoryBind> {
    if binds.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(binds, count as usize) }
        .iter()
        .map(|bind| lampas_model::vulkan::SparseMemoryBind {
            resource_offset: bind.resource_offset,
            size: bind.size,
            memory: if bind.memory.is_null() {
                None
            } else {
                Some(layer.object_id(ObjectKind::Memory, bind.memory.as_raw() as usize))
            },
            memory_offset: bind.memory_offset,
        })
        .collect()
}

fn sparse_batch(
    layer: &mut state::Layer,
    kind: ObjectKind,
    binds: *const vk::SparseBufferMemoryBindInfo<'_>,
    count: u32,
) -> Vec<lampas_model::vulkan::SparseBindBatch> {
    if binds.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(binds, count as usize) }
        .iter()
        .map(|batch| lampas_model::vulkan::SparseBindBatch {
            resource: layer.object_id(kind, batch.buffer.as_raw() as usize),
            binds: sparse_memory_binds(layer, batch.bind_count, batch.p_binds),
        })
        .collect()
}

fn sparse_opaque_batch(
    layer: &mut state::Layer,
    binds: *const vk::SparseImageOpaqueMemoryBindInfo<'_>,
    count: u32,
) -> Vec<lampas_model::vulkan::SparseBindBatch> {
    if binds.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(binds, count as usize) }
        .iter()
        .map(|batch| lampas_model::vulkan::SparseBindBatch {
            resource: layer.object_id(ObjectKind::Image, batch.image.as_raw() as usize),
            binds: sparse_memory_binds(layer, batch.bind_count, batch.p_binds),
        })
        .collect()
}

fn sparse_image_batch(
    layer: &mut state::Layer,
    binds: *const vk::SparseImageMemoryBindInfo<'_>,
    count: u32,
) -> Vec<lampas_model::vulkan::SparseImageBatch> {
    if binds.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(binds, count as usize) }
        .iter()
        .map(|batch| {
            let binds = if batch.p_binds.is_null() {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(batch.p_binds, batch.bind_count as usize) }
                    .iter()
                    .map(|bind| lampas_model::vulkan::SparseImageBind {
                        aspect: bind.subresource.aspect_mask.as_raw(),
                        mip_level: bind.subresource.mip_level,
                        array_layer: bind.subresource.array_layer,
                        offset: [bind.offset.x, bind.offset.y, bind.offset.z],
                        extent: [bind.extent.width, bind.extent.height, bind.extent.depth],
                        memory: if bind.memory.is_null() {
                            None
                        } else {
                            Some(layer.object_id(ObjectKind::Memory, bind.memory.as_raw() as usize))
                        },
                        memory_offset: bind.memory_offset,
                        metadata: bind.flags.contains(vk::SparseMemoryBindFlags::METADATA),
                    })
                    .collect()
            };
            lampas_model::vulkan::SparseImageBatch {
                resource: layer.object_id(ObjectKind::Image, batch.image.as_raw() as usize),
                binds,
            }
        })
        .collect()
}

pub unsafe extern "system" fn bind_sparse(
    queue: vk::Queue,
    bind_count: u32,
    bind_info: *const vk::BindSparseInfo<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let Some(next) = state::queue_next(queue) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let records = {
        let mut layer = state::layer();
        if !layer.capturing() || bind_info.is_null() || bind_count == 0 {
            None
        } else {
            let infos = unsafe { std::slice::from_raw_parts(bind_info, bind_count as usize) };
            let mut batch_records = Vec::with_capacity(infos.len());
            for info in infos {
                let timeline = sparse_timeline_values(info);
                let buffers = sparse_batch(
                    &mut layer,
                    ObjectKind::Buffer,
                    info.p_buffer_binds,
                    info.buffer_bind_count,
                );
                let opaque_images = sparse_opaque_batch(
                    &mut layer,
                    info.p_image_opaque_binds,
                    info.image_opaque_bind_count,
                );
                let images =
                    sparse_image_batch(&mut layer, info.p_image_binds, info.image_bind_count);
                let waits = binary_signals(
                    &mut layer,
                    info.wait_semaphore_count,
                    info.p_wait_semaphores,
                    &timeline.waits,
                    &[],
                );
                let signals = binary_signals(
                    &mut layer,
                    info.signal_semaphore_count,
                    info.p_signal_semaphores,
                    &timeline.signals,
                    &[],
                );
                batch_records.push((buffers, opaque_images, images, waits, signals));
            }
            Some(batch_records)
        }
    };
    let result = unsafe {
        let _call = crate::gate::driver().enter(queue);
        (next.queue_bind_sparse)(queue, bind_count, bind_info, fence)
    };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let Some(records) = records else {
        return result;
    };
    let mut layer = state::layer();
    for (buffers, opaque_images, images, waits, signals) in records {
        layer.record_sparse_bind(queue, buffers, opaque_images, images, waits, signals);
    }
    result
}

fn sparse_timeline_values(info: &vk::BindSparseInfo<'_>) -> TimelineValues {
    let pointer = unsafe {
        crate::ffi::chain_find::<vk::TimelineSemaphoreSubmitInfo<'_>>(
            info.p_next,
            vk::StructureType::TIMELINE_SEMAPHORE_SUBMIT_INFO.as_raw(),
        )
    };
    let Some(pointer) = pointer else {
        return TimelineValues {
            waits: Vec::new(),
            signals: Vec::new(),
        };
    };
    let timeline = unsafe { &*pointer };
    TimelineValues {
        waits: collect_u64(
            timeline.p_wait_semaphore_values,
            timeline.wait_semaphore_value_count,
        ),
        signals: collect_u64(
            timeline.p_signal_semaphore_values,
            timeline.signal_semaphore_value_count,
        ),
    }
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
            let sequence = layer.reserve_sequence();
            let present = Present {
                sequence,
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
    let mut record_only = None;
    let mut snapshot = None;
    let mut boundary = None;
    let mut job = None;
    match pending {
        Some((present, crate::frame::PresentOutcome::Boundary(capture))) => {
            job = Some(capture);
            boundary = Some(present);
        }
        Some((present, crate::frame::PresentOutcome::Snapshot(capture))) => {
            job = Some(capture);
            snapshot = Some(present);
        }
        Some((present, crate::frame::PresentOutcome::RecordOnly)) => record_only = Some(present),
        Some((_, crate::frame::PresentOutcome::Ignored)) | None => {}
    }
    let final_frame = boundary.is_some();
    let staged = stage_job(job);
    let result = unsafe {
        let _call = crate::gate::driver().enter(queue);
        next_present(queue, present_info)
    };
    let presented = matches!(result, vk::Result::SUCCESS | vk::Result::SUBOPTIMAL_KHR);
    if !presented {
        if record_only.is_some() || snapshot.is_some() || boundary.is_some() {
            let mut layer = state::layer();
            if let Some(sequence) = staged {
                layer.discard_content(sequence);
            }
            layer.warning(format!(
                "present on queue 0x{:x} returned {result:?}, so the frame was not counted as presented",
                queue.as_raw()
            ));
        }
    } else {
        if let Some(present) = record_only {
            state::layer().finish_present(present);
        }
        if let Some(present) = snapshot {
            state::layer().finish_present(present);
        }
        if let Some(present) = boundary {
            state::layer().finish_present(present);
        }
        if staged.is_some() && final_frame {
            state::complete_capture();
        }
    }
    result
}
