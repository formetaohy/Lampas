use ash::vk::{self, Handle};
use lampas_core::ObjectKind;

use crate::state;

fn record_host_event(event: vk::Event, set: bool) {
    let _order = crate::order::submission_order();
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let event = layer.object_id(ObjectKind::Event, event.as_raw() as usize);
    layer.record_host_event(event, set);
}

pub unsafe fn poll_events(
    next: &crate::ffi::DeviceNext,
    device: vk::Device,
    event_count: u32,
    events: *const vk::Event,
    wait_all: vk::Bool32,
    timeout: u64,
) -> vk::Result {
    if events.is_null() || event_count == 0 {
        return vk::Result::SUCCESS;
    }
    let handles: &[vk::Event] = unsafe { std::slice::from_raw_parts(events, event_count as usize) };
    let deadline = timeout.saturating_add(now_nanos());
    loop {
        let mut ready = 0u32;
        for event in handles {
            let status = unsafe { (next.get_event_status)(device, *event) };
            if status == vk::Result::EVENT_SET {
                ready += 1;
            }
        }
        let satisfied = if wait_all == vk::TRUE {
            ready == event_count
        } else {
            ready > 0
        };
        if satisfied {
            return vk::Result::SUCCESS;
        }
        if timeout == 0 || now_nanos() >= deadline {
            return vk::Result::TIMEOUT;
        }
        std::thread::yield_now();
    }
}

fn now_nanos() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos() as u64)
}

pub unsafe extern "system" fn set_event(device: vk::Device, event: vk::Event) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.set_event)(device, event) };
    if result == vk::Result::SUCCESS {
        record_host_event(event, true);
    }
    result
}

pub unsafe extern "system" fn wait_for_events(
    device: vk::Device,
    event_count: u32,
    events: *const vk::Event,
    wait_all: vk::Bool32,
    timeout: u64,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = match state::next_function(next.wait_for_events, "vkWaitForEvents") {
        Some(forward) => unsafe { forward(device, event_count, events, wait_all, timeout) },
        None => unsafe { poll_events(&next, device, event_count, events, wait_all, timeout) },
    };
    if result != vk::Result::SUCCESS || events.is_null() || event_count == 0 {
        return result;
    }
    let all = wait_all == vk::TRUE;
    let mut handles: Vec<vk::Event> =
        unsafe { std::slice::from_raw_parts(events, event_count as usize) }.to_vec();
    if !all {
        handles.retain(|event| {
            let status = unsafe { (next.get_event_status)(device, *event) };
            status == vk::Result::EVENT_SET
        });
        if handles.len() != 1 {
            return result;
        }
    }
    let _order = crate::order::submission_order();
    let mut layer = state::layer();
    for handle in handles {
        let target = layer.object_id(ObjectKind::Event, handle.as_raw() as usize);
        if target.is_none() {
            return result;
        }
        layer.record_host_wait(lampas_model::vulkan::HostEventKind::EventWait { event: target });
    }
    result
}

pub unsafe extern "system" fn reset_event(device: vk::Device, event: vk::Event) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.reset_event)(device, event) };
    if result == vk::Result::SUCCESS {
        record_host_event(event, false);
    }
    result
}

pub unsafe extern "system" fn reset_query_pool(
    device: vk::Device,
    query_pool: vk::QueryPool,
    first: u32,
    count: u32,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    let Some(reset) = state::next_function(next.reset_query_pool, "vkResetQueryPool") else {
        return;
    };
    unsafe { reset(device, query_pool, first, count) };
    let _order = crate::order::submission_order();
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let pool = layer.object_id(ObjectKind::QueryPool, query_pool.as_raw() as usize);
    layer.record_query_pool_reset(pool, first, count);
}
