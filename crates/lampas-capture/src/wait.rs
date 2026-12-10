use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_model::vulkan::{FenceObject, HostEventKind, Object};

use crate::state::{self, ResourceEntry};

fn handle_of<H: Handle>(handle: H) -> usize {
    handle.as_raw() as usize
}

pub unsafe extern "system" fn create_fence(
    device: vk::Device,
    create_info: *const vk::FenceCreateInfo<'_>,
    allocator: *const vk::AllocationCallbacks<'_>,
    fence: *mut vk::Fence,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.create_fence)(device, create_info, allocator, fence) };
    if result != vk::Result::SUCCESS || fence.is_null() {
        return result;
    }
    if !state::tables().capturing() {
        return result;
    }
    let signaled = !create_info.is_null()
        && unsafe {
            (*create_info)
                .flags
                .contains(vk::FenceCreateFlags::SIGNALED)
        };
    state::register_object_shared(
        device,
        ObjectKind::Fence,
        handle_of(unsafe { *fence }),
        Object::Fence(FenceObject { signaled }),
        ResourceEntry::Other,
    );
    result
}

pub unsafe extern "system" fn destroy_fence(
    device: vk::Device,
    fence: vk::Fence,
    allocator: *const vk::AllocationCallbacks<'_>,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.destroy_fence)(device, fence, allocator) };
    state::destroy_object_shared(ObjectKind::Fence, handle_of(fence));
}

fn fence_id(fence: vk::Fence) -> Option<ObjectId> {
    let id = state::object_id_of(ObjectKind::Fence, fence.as_raw() as usize);
    (!id.is_none()).then_some(id)
}

pub unsafe extern "system" fn queue_wait_idle(deviceless: vk::Queue) -> vk::Result {
    let Some(data) = state::queue_data_of(deviceless) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(wait) = data.next.queue_wait_idle else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    crate::queue::gate_readbacks(deviceless);
    let result = unsafe { wait(deviceless) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let _order = crate::order::submission_order();
    state::layer().record_host_wait(HostEventKind::QueueIdle {
        queue: data.info.id,
    });
    result
}

pub unsafe extern "system" fn device_wait_idle(device: vk::Device) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let queues: Vec<vk::Queue> = state::tables()
        .registry_read()
        .queues
        .iter()
        .filter(|(_, data)| data.device == device.as_raw() as usize)
        .map(|(handle, _)| vk::Queue::from_raw(*handle as u64))
        .collect();
    for queue in queues {
        crate::queue::gate_readbacks(queue);
    }
    let result = unsafe { (next.device_wait_idle)(device) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let queues: Vec<u32> = state::tables()
        .registry_read()
        .queues
        .values()
        .filter(|data| data.device == device.as_raw() as usize)
        .map(|data| data.info.id)
        .collect();
    let _order = crate::order::submission_order();
    let mut layer = state::layer();
    for queue in queues {
        layer.record_host_wait(HostEventKind::QueueIdle { queue });
    }
    result
}

pub unsafe extern "system" fn wait_for_fences(
    device: vk::Device,
    fence_count: u32,
    fences: *const vk::Fence,
    wait_all: vk::Bool32,
    timeout: u64,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.wait_for_fences)(device, fence_count, fences, wait_all, timeout) };
    if result != vk::Result::SUCCESS || fences.is_null() || fence_count == 0 {
        return result;
    }
    let all = wait_all == vk::TRUE;
    let mut handles: Vec<vk::Fence> =
        unsafe { std::slice::from_raw_parts(fences, fence_count as usize) }.to_vec();
    if !all {
        handles.retain(|fence| {
            let status = unsafe { (next.get_fence_status)(device, *fence) };
            status == vk::Result::SUCCESS
        });
        if handles.len() != 1 {
            return result;
        }
    }
    let ids: Vec<ObjectId> = handles
        .iter()
        .filter_map(|fence| fence_id(*fence))
        .collect();
    if ids.len() != handles.len() || ids.is_empty() {
        return result;
    }
    let _order = crate::order::submission_order();
    state::layer().record_host_wait(HostEventKind::FenceWait { fences: ids, all });
    result
}

pub unsafe extern "system" fn reset_fences(
    device: vk::Device,
    fence_count: u32,
    fences: *const vk::Fence,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.reset_fences)(device, fence_count, fences) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let _order = crate::order::submission_order();
    state::layer().scan_watches();
    if fences.is_null() || fence_count == 0 {
        return result;
    }
    let handles: &[vk::Fence] = unsafe { std::slice::from_raw_parts(fences, fence_count as usize) };
    let ids: Vec<ObjectId> = handles
        .iter()
        .filter_map(|fence| fence_id(*fence))
        .collect();
    if ids.is_empty() {
        return result;
    }
    state::layer().record_host_wait(HostEventKind::FenceReset { fences: ids });
    result
}

pub unsafe extern "system" fn signal_semaphore(
    device: vk::Device,
    info: *const vk::SemaphoreSignalInfo<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(signal) = next.signal_semaphore else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { signal(device, info) };
    if result != vk::Result::SUCCESS || info.is_null() {
        return result;
    }
    let _order = crate::order::submission_order();
    state::layer().scan_watches();
    let info = unsafe { &*info };
    let id = state::object_id_of(ObjectKind::Semaphore, info.semaphore.as_raw() as usize);
    if id.is_none() {
        return result;
    }
    state::layer().record_host_wait(HostEventKind::SemaphoreSignal {
        semaphore: id,
        value: info.value,
    });
    result
}

pub unsafe extern "system" fn get_event_status(device: vk::Device, event: vk::Event) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.get_event_status)(device, event) };
    if result != vk::Result::EVENT_SET && result != vk::Result::EVENT_RESET {
        return result;
    }
    let _order = crate::order::submission_order();
    state::layer().scan_watches();
    result
}

pub unsafe extern "system" fn get_fence_status(device: vk::Device, fence: vk::Fence) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.get_fence_status)(device, fence) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let _order = crate::order::submission_order();
    state::layer().scan_watches();
    result
}

pub unsafe extern "system" fn get_semaphore_counter_value(
    device: vk::Device,
    semaphore: vk::Semaphore,
    value: *mut u64,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(get) = next.get_semaphore_counter_value else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { get(device, semaphore, value) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let _order = crate::order::submission_order();
    state::layer().scan_watches();
    result
}

pub unsafe extern "system" fn wait_semaphores(
    device: vk::Device,
    wait_info: *const vk::SemaphoreWaitInfo<'_>,
    timeout: u64,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(wait) = next.wait_semaphores else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { wait(device, wait_info, timeout) };
    if result != vk::Result::SUCCESS || wait_info.is_null() {
        return result;
    }
    let info = unsafe { &*wait_info };
    if info.semaphore_count == 0 || info.p_semaphores.is_null() || info.p_values.is_null() {
        return result;
    }
    let count = info.semaphore_count as usize;
    let semaphores: &[vk::Semaphore] =
        unsafe { std::slice::from_raw_parts(info.p_semaphores, count) };
    let values: &[u64] = unsafe { std::slice::from_raw_parts(info.p_values, count) };
    let any =
        vk::SemaphoreWaitFlags::from_raw(info.flags.as_raw()).contains(vk::SemaphoreWaitFlags::ANY);
    let mut triples: Vec<(ObjectId, u64, vk::Semaphore)> = semaphores
        .iter()
        .zip(values.iter())
        .filter_map(|(semaphore, value)| {
            let id = state::object_id_of(ObjectKind::Semaphore, semaphore.as_raw() as usize);
            (!id.is_none()).then_some((id, *value, *semaphore))
        })
        .collect();
    if any {
        let Some(get) = next.get_semaphore_counter_value else {
            return result;
        };
        triples.retain(|(_, value, semaphore)| {
            let mut current = 0u64;
            let status = unsafe { get(device, *semaphore, &mut current) };
            status == vk::Result::SUCCESS && current >= *value
        });
        if triples.len() != 1 {
            return result;
        }
    }
    let pairs: Vec<(ObjectId, u64)> = triples.iter().map(|(id, value, _)| (*id, *value)).collect();
    if pairs.is_empty() {
        return result;
    }
    let _order = crate::order::submission_order();
    state::layer().record_host_wait(HostEventKind::SemaphoreWait { semaphores: pairs });
    result
}
