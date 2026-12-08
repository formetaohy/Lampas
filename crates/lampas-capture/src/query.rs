use std::collections::{BTreeMap, BTreeSet};

use ash::vk::{self, Handle};
use lampas_core::ObjectId;
use lampas_model::vulkan::{Object, QueryKind, QueryOrigin, QueryResult};

use crate::state::{ResourceEntry, tables};

pub struct Request {
    pool: ObjectId,
    device: usize,
    handle: vk::QueryPool,
    first: u32,
    count: u32,
    counters: u32,
    period: f32,
    valid_bits: u32,
    device_index: u32,
}

impl Request {
    pub fn pool(&self) -> ObjectId {
        self.pool
    }

    pub fn device(&self) -> usize {
        self.device
    }

    pub fn requests(writes: &BTreeMap<ObjectId, BTreeSet<u32>>) -> Vec<Self> {
        let mut requests = Vec::new();
        for (pool, indices) in writes {
            let Some(pool_object) = tables()
                .pending_read()
                .get(pool)
                .map(|entry| entry.object.clone())
            else {
                continue;
            };
            let Object::QueryPool(description) = pool_object else {
                continue;
            };
            if !matches!(
                description.kind,
                QueryKind::Occlusion
                    | QueryKind::PipelineStatistics
                    | QueryKind::Timestamp
                    | QueryKind::TransformFeedback
            ) {
                continue;
            }
            let counters = description.counters();
            if counters == 0 {
                continue;
            }
            let Some(device) = tables()
                .resources_read()
                .get(pool)
                .and_then(ResourceEntry::pool)
            else {
                continue;
            };
            let Some(handle) = tables().ids_read().handles.get(pool).copied() else {
                continue;
            };
            let Some((device_index, period, valid_bits)) = device_parameters(device) else {
                continue;
            };
            for (first, count) in runs(indices) {
                requests.push(Self {
                    pool: *pool,
                    device,
                    handle: vk::QueryPool::from_raw(handle as u64),
                    first,
                    count,
                    counters,
                    period,
                    valid_bits,
                    device_index,
                });
            }
        }
        requests
    }
}

fn runs(indices: &BTreeSet<u32>) -> Vec<(u32, u32)> {
    let mut runs: Vec<(u32, u32)> = Vec::new();
    for index in indices {
        match runs.last_mut() {
            Some((first, count)) if *first + *count == *index => *count += 1,
            _ => runs.push((*index, 1)),
        }
    }
    runs
}

fn device_parameters(device: usize) -> Option<(u32, f32, u32)> {
    let registry = tables().registry_read();
    let data = registry.devices.get(&device)?;
    let physical = registry
        .physical_devices
        .get(&(data.physical_device.as_raw() as usize))?;
    Some((
        physical.index,
        physical.query_period,
        physical.query_valid_bits,
    ))
}

pub fn read(
    device: &ash::Device,
    request: &Request,
    frame_index: u32,
    sequence: u64,
) -> Result<QueryResult, String> {
    let counters = request.counters as usize;
    let slot = counters.saturating_add(1);
    let mut data = vec![0u64; request.count as usize * slot];
    let read = device.fp_v1_0().get_query_pool_results;
    let status = unsafe {
        read(
            device.handle(),
            request.handle,
            request.first,
            request.count,
            data.len() * std::mem::size_of::<u64>(),
            data.as_mut_ptr().cast(),
            (slot * std::mem::size_of::<u64>()) as u64,
            vk::QueryResultFlags::TYPE_64
                | vk::QueryResultFlags::WITH_AVAILABILITY
                | vk::QueryResultFlags::WAIT,
        )
    };
    if status != vk::Result::SUCCESS {
        return Err(format!(
            "query pool #{} of {} queries starting at query {} could not be read at the frame boundary: {status:?}",
            request.pool.raw(),
            request.count,
            request.first
        ));
    }
    let mut values = Vec::with_capacity(request.count as usize * counters);
    let mut availability = Vec::with_capacity(request.count as usize);
    for index in 0..request.count as usize {
        let base = index * slot;
        values.extend_from_slice(&data[base..base + counters]);
        availability.push(data[base + counters] != 0);
    }
    QueryResult::new(
        request.pool,
        request.device_index,
        frame_index,
        request.first,
        request.count,
        request.counters,
        request.period,
        request.valid_bits,
        QueryOrigin::FrameBoundary,
        values,
        Some(availability),
        sequence,
    )
    .map_err(|error| {
        format!(
            "query pool #{} results could not be recorded at the frame boundary: {error}",
            request.pool.raw()
        )
    })
}
