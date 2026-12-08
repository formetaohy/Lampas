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
