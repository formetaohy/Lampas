use std::collections::BTreeMap;

use ash::vk;

use crate::error::{Error, check};

const POOL_CAPACITY: u32 = 256;

#[derive(Clone, Copy)]
pub struct Mark {
    pool: usize,
    start: u32,
    count: u32,
}

struct Pool {
    query: vk::QueryPool,
    capacity: u32,
    used: u32,
}

pub struct Profiler {
    pools: Vec<Pool>,
    marks: BTreeMap<u32, Mark>,
    period: f64,
    limit: u32,
}

#[derive(Clone, Debug)]
pub struct Sample {
    pub event: u32,
    pub nanos: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct ProfileData {
    pub samples: Vec<Sample>,
}

impl Profiler {
    pub fn new(period: f32) -> Self {
        Self {
            pools: Vec::new(),
            marks: BTreeMap::new(),
            period: f64::from(period),
            limit: POOL_CAPACITY,
        }
    }

    pub fn take(&mut self, device: &ash::Device, event: u32, count: u32) -> Result<Mark, Error> {
        let queries = count.saturating_mul(2);
        if queries == 0 || queries > self.limit {
            return Err(Error::ProfileUnsupported(format!(
                "event {event} needs {queries} timestamp queries, but this device allows at most {} in one pool",
                self.limit
            )));
        }
        let (pool, start) = self.allocate(device, queries)?;
        let mark = Mark { pool, start, count };
        self.marks.insert(event, mark);
        Ok(mark)
    }

    fn allocate(&mut self, device: &ash::Device, queries: u32) -> Result<(usize, u32), Error> {
        for (index, pool) in self.pools.iter_mut().enumerate() {
            if pool.capacity - pool.used >= queries {
                let start = pool.used;
                pool.used += queries;
                return Ok((index, start));
            }
        }
        let capacity = POOL_CAPACITY;
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(capacity);
        let query = check("vkCreateQueryPool", unsafe {
            device.create_query_pool(&info, None)
        })?;
        self.pools.push(Pool {
            query,
            capacity,
            used: queries,
        });
        Ok((self.pools.len() - 1, 0))
    }

    pub fn begin(&self, device: &ash::Device, buffer: vk::CommandBuffer, mark: Mark) {
        self.write(device, buffer, mark, mark.start);
    }

    pub fn end(&self, device: &ash::Device, buffer: vk::CommandBuffer, mark: Mark) {
        self.write(device, buffer, mark, mark.start + mark.count);
    }

    fn write(&self, device: &ash::Device, buffer: vk::CommandBuffer, mark: Mark, query: u32) {
        let pool = self.pools[mark.pool].query;
        unsafe {
            device.cmd_write_timestamp2(buffer, vk::PipelineStageFlags2::ALL_COMMANDS, pool, query);
        }
    }

    pub fn reset(&self, device: &ash::Device, buffer: vk::CommandBuffer) {
        for pool in &self.pools {
            unsafe {
                device.cmd_reset_query_pool(buffer, pool.query, 0, pool.used.max(1));
            }
        }
    }

    pub fn finish(self, device: &ash::Device) -> Result<ProfileData, Error> {
        let mut values: Vec<Vec<u64>> = Vec::with_capacity(self.pools.len());
        for pool in &self.pools {
            let mut data = vec![0u64; pool.used as usize * 2];
            let flags = vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY;
            let result = unsafe {
                (device.fp_v1_0().get_query_pool_results)(
                    device.handle(),
                    pool.query,
                    0,
                    pool.used,
                    data.len() * std::mem::size_of::<u64>(),
                    data.as_mut_ptr().cast(),
                    2 * std::mem::size_of::<u64>() as vk::DeviceSize,
                    flags,
                )
            };
            match result {
                vk::Result::SUCCESS | vk::Result::NOT_READY => {}
                source => {
                    return Err(Error::Vulkan {
                        call: "vkGetQueryPoolResults",
                        source,
                    });
                }
            }
            values.push(data);
        }
        let mut samples = Vec::with_capacity(self.marks.len());
        for (event, mark) in &self.marks {
            let data = &values[mark.pool];
            let start = mark.start as usize * 2;
            let end = (mark.start + mark.count) as usize * 2;
            let available = data
                .get(start + 1)
                .zip(data.get(end + 1))
                .is_some_and(|(start, end)| *start != 0 && *end != 0);
            let nanos = if available {
                data[end].saturating_sub(data[start]) as f64 * self.period
            } else {
                0.0
            };
            samples.push(Sample {
                event: *event,
                nanos: available.then_some(nanos),
            });
        }
        for pool in self.pools {
            unsafe { device.destroy_query_pool(pool.query, None) };
        }
        Ok(ProfileData { samples })
    }
}
