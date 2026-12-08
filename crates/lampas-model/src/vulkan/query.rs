use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};

use crate::codec::{get_vec, put_vec};
use crate::error::Result;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QueryKind {
    Occlusion,
    PipelineStatistics,
    Timestamp,
    TransformFeedback,
    Performance,
    Other,
}

impl QueryKind {
    pub const fn code(self) -> u8 {
        match self {
            Self::Occlusion => 0,
            Self::PipelineStatistics => 1,
            Self::Timestamp => 2,
            Self::TransformFeedback => 3,
            Self::Performance => 4,
            Self::Other => 5,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Occlusion),
            1 => Some(Self::PipelineStatistics),
            2 => Some(Self::Timestamp),
            3 => Some(Self::TransformFeedback),
            4 => Some(Self::Performance),
            5 => Some(Self::Other),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Occlusion => "occlusion",
            Self::PipelineStatistics => "pipeline statistics",
            Self::Timestamp => "timestamp",
            Self::TransformFeedback => "transform feedback",
            Self::Performance => "performance",
            Self::Other => "other",
        }
    }

    pub const fn counters(self, statistics: u32) -> u32 {
        match self {
            Self::Occlusion | Self::Timestamp | Self::Performance | Self::Other => 1,
            Self::TransformFeedback => 2,
            Self::PipelineStatistics => statistics.count_ones(),
        }
    }
}

pub const INPUT_ASSEMBLY_VERTICES: u32 = 0x0000_0001;
pub const INPUT_ASSEMBLY_PRIMITIVES: u32 = 0x0000_0002;
pub const VERTEX_SHADER_INVOCATIONS: u32 = 0x0000_0004;
pub const GEOMETRY_SHADER_INVOCATIONS: u32 = 0x0000_0008;
pub const GEOMETRY_SHADER_PRIMITIVES: u32 = 0x0000_0010;
pub const CLIPPING_INVOCATIONS: u32 = 0x0000_0020;
pub const CLIPPING_PRIMITIVES: u32 = 0x0000_0040;
pub const FRAGMENT_SHADER_INVOCATIONS: u32 = 0x0000_0080;
pub const TESSELLATION_CONTROL_SHADER_PATCHES: u32 = 0x0000_0100;
pub const TESSELLATION_EVALUATION_SHADER_INVOCATIONS: u32 = 0x0000_0200;
pub const COMPUTE_SHADER_INVOCATIONS: u32 = 0x0000_0400;

pub const STATISTICS: [(&str, u32); 11] = [
    ("input assembly vertices", INPUT_ASSEMBLY_VERTICES),
    ("input assembly primitives", INPUT_ASSEMBLY_PRIMITIVES),
    ("vertex shader invocations", VERTEX_SHADER_INVOCATIONS),
    ("geometry shader invocations", GEOMETRY_SHADER_INVOCATIONS),
    ("geometry shader primitives", GEOMETRY_SHADER_PRIMITIVES),
    ("clipping invocations", CLIPPING_INVOCATIONS),
    ("clipping primitives", CLIPPING_PRIMITIVES),
    ("fragment shader invocations", FRAGMENT_SHADER_INVOCATIONS),
    (
        "tessellation control shader patches",
        TESSELLATION_CONTROL_SHADER_PATCHES,
    ),
    (
        "tessellation evaluation shader invocations",
        TESSELLATION_EVALUATION_SHADER_INVOCATIONS,
    ),
    ("compute shader invocations", COMPUTE_SHADER_INVOCATIONS),
];

pub fn statistics_names(statistics: u32) -> Vec<&'static str> {
    STATISTICS
        .into_iter()
        .filter(|(_, flag)| statistics & flag != 0)
        .map(|(name, _)| name)
        .collect()
}

#[derive(Clone, Debug)]
pub struct QueryPool {
    pub kind: QueryKind,
    pub query_type: u32,
    pub count: u32,
    pub statistics: u32,
}

impl QueryPool {
    pub fn counters(&self) -> u32 {
        self.kind.counters(self.statistics)
    }

    pub fn counter_names(&self) -> Vec<&'static str> {
        match self.kind {
            QueryKind::Occlusion => vec!["samples"],
            QueryKind::Timestamp => vec!["ticks"],
            QueryKind::TransformFeedback => vec!["primitives written", "primitives generated"],
            QueryKind::Performance | QueryKind::Other => vec!["value"],
            QueryKind::PipelineStatistics => statistics_names(self.statistics),
        }
    }

    pub fn encode(&self, writer: &mut Writer) {
        writer.u8(self.kind.code());
        writer.u32(self.query_type);
        writer.u32(self.count);
        writer.u32(self.statistics);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let code = reader.u8()?;
        let kind = QueryKind::from_code(code).ok_or(crate::error::Error::UnknownTag {
            kind: "query kind",
            value: u32::from(code),
        })?;
        Ok(Self {
            kind,
            query_type: reader.u32()?,
            count: reader.u32()?,
            statistics: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QueryOrigin {
    FrameBoundary,
    Application,
}

impl QueryOrigin {
    pub const fn code(self) -> u8 {
        match self {
            Self::FrameBoundary => 0,
            Self::Application => 1,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::FrameBoundary),
            1 => Some(Self::Application),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::FrameBoundary => "frame boundary",
            Self::Application => "application",
        }
    }
}

#[derive(Clone, Debug)]
pub struct QueryResult {
    pub pool: ObjectId,
    pub device: u32,
    pub frame_index: u32,
    pub first: u32,
    pub count: u32,
    pub counters: u32,
    pub period: f32,
    pub valid_bits: u32,
    pub origin: QueryOrigin,
    pub values: Vec<u64>,
    pub availability: Option<Vec<bool>>,
    pub sequence: u64,
}

impl QueryResult {
    pub fn new(
        pool: ObjectId,
        device: u32,
        frame_index: u32,
        first: u32,
        count: u32,
        counters: u32,
        period: f32,
        valid_bits: u32,
        origin: QueryOrigin,
        values: Vec<u64>,
        availability: Option<Vec<bool>>,
        sequence: u64,
    ) -> Result<Self> {
        validate_shape(count, counters, values.len(), availability.as_deref())?;
        Ok(Self {
            pool,
            device,
            frame_index,
            first,
            count,
            counters,
            period,
            valid_bits,
            origin,
            values,
            availability,
            sequence,
        })
    }

    pub const fn count(&self) -> u32 {
        self.count
    }

    pub fn end(&self) -> u32 {
        self.first.saturating_add(self.count)
    }

    pub fn contains(&self, query: u32) -> bool {
        query >= self.first && query < self.end()
    }

    pub fn available(&self, query: u32) -> bool {
        let Some(offset) = self.offset(query) else {
            return false;
        };
        match &self.availability {
            Some(entries) => entries.get(offset as usize).copied().unwrap_or(false),
            None => true,
        }
    }

    fn offset(&self, query: u32) -> Option<u32> {
        self.contains(query).then(|| query - self.first)
    }

    pub fn row(&self, query: u32) -> Option<&[u64]> {
        let offset = self.offset(query)?;
        let start = offset as usize * self.counters as usize;
        self.values.get(start..start + self.counters as usize)
    }

    pub fn value(&self, query: u32, counter: u32) -> Option<u64> {
        if counter >= self.counters {
            return None;
        }
        self.row(query)?.get(counter as usize).copied()
    }

    pub fn mask(&self) -> u64 {
        if self.valid_bits == 0 || self.valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << self.valid_bits) - 1
        }
    }

    pub fn ticks(&self, query: u32) -> Option<u64> {
        if !self.available(query) {
            return None;
        }
        Some(self.value(query, 0)? & self.mask())
    }

    pub fn base_ticks(&self) -> Option<u64> {
        (self.first..self.end())
            .filter(|query| self.available(*query))
            .filter_map(|query| self.ticks(query))
            .min()
    }

    pub fn elapsed(&self, query: u32) -> Option<f64> {
        let base = self.base_ticks()?;
        let ticks = self.ticks(query)?;
        let mask = self.mask();
        let delta = if ticks >= base {
            ticks - base
        } else {
            mask.wrapping_sub(base).wrapping_add(ticks).wrapping_add(1)
        };
        Some(delta as f64 * f64::from(self.period))
    }

    pub fn nanoseconds(&self, first: u32, last: u32) -> Option<f64> {
        let start = self.ticks(first)?;
        let end = self.ticks(last)?;
        let mask = self.mask();
        let delta = if end >= start {
            end - start
        } else {
            mask.wrapping_sub(start).wrapping_add(end).wrapping_add(1)
        };
        Some(delta as f64 * f64::from(self.period))
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.pool.raw());
        writer.u32(self.device);
        writer.u32(self.frame_index);
        writer.u32(self.first);
        writer.u32(self.count);
        writer.u32(self.counters);
        writer.f32(self.period);
        writer.u32(self.valid_bits);
        writer.u8(self.origin.code());
        writer.u64(self.sequence);
        put_vec(writer, &self.values, |writer, value| {
            writer.u64(*value);
            Ok(())
        })?;
        match &self.availability {
            Some(entries) => {
                writer.bool(true);
                writer.count(entries.len())?;
                for entry in entries {
                    writer.bool(*entry);
                }
            }
            None => writer.bool(false),
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let pool = ObjectId::from_raw(reader.u32()?);
        let device = reader.u32()?;
        let frame_index = reader.u32()?;
        let first = reader.u32()?;
        let count = reader.u32()?;
        let counters = reader.u32()?;
        let period = reader.f32()?;
        let valid_bits = reader.u32()?;
        let code = reader.u8()?;
        let origin = QueryOrigin::from_code(code).ok_or(crate::error::Error::UnknownTag {
            kind: "query origin",
            value: u32::from(code),
        })?;
        let sequence = reader.u64()?;
        let values = get_vec(reader, |reader| Ok(reader.u64()?))?;
        let availability = if reader.bool()? {
            let length = reader.count()?;
            let mut entries = Vec::with_capacity(length.min(1 << 20));
            for _ in 0..length {
                entries.push(reader.bool()?);
            }
            Some(entries)
        } else {
            None
        };
        validate_shape(count, counters, values.len(), availability.as_deref())?;
        Ok(Self {
            pool,
            device,
            frame_index,
            first,
            count,
            counters,
            period,
            valid_bits,
            origin,
            values,
            availability,
            sequence,
        })
    }
}

fn validate_shape(
    count: u32,
    counters: u32,
    values: usize,
    availability: Option<&[bool]>,
) -> Result<()> {
    if count == 0 {
        return Err(crate::error::Error::OutOfRange {
            kind: "query result count",
            value: 0,
            limit: 1,
        });
    }
    if counters == 0 {
        return Err(crate::error::Error::OutOfRange {
            kind: "query result counter count",
            value: 0,
            limit: 1,
        });
    }
    let expected =
        (count as usize)
            .checked_mul(counters as usize)
            .ok_or(crate::error::Error::OutOfRange {
                kind: "query result value count",
                value: u64::from(count) * u64::from(counters),
                limit: usize::MAX as u64,
            })?;
    if values != expected {
        return Err(crate::error::Error::UnknownTag {
            kind: "query result values",
            value: values as u32,
        });
    }
    if let Some(entries) = availability
        && entries.len() != count as usize
    {
        return Err(crate::error::Error::UnknownTag {
            kind: "query result availability",
            value: entries.len() as u32,
        });
    }
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TimeDomain {
    Device,
    Monotonic,
    MonotonicRaw,
    PerformanceCounter,
    PresentStageLocal,
}

impl TimeDomain {
    pub const fn code(self) -> u8 {
        match self {
            Self::Device => 0,
            Self::Monotonic => 1,
            Self::MonotonicRaw => 2,
            Self::PerformanceCounter => 3,
            Self::PresentStageLocal => 4,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Device),
            1 => Some(Self::Monotonic),
            2 => Some(Self::MonotonicRaw),
            3 => Some(Self::PerformanceCounter),
            4 => Some(Self::PresentStageLocal),
            _ => None,
        }
    }

    pub const fn from_vulkan(code: i32) -> Option<Self> {
        match code {
            0 => Some(Self::Device),
            1 => Some(Self::Monotonic),
            2 => Some(Self::MonotonicRaw),
            3 => Some(Self::PerformanceCounter),
            4 => Some(Self::PresentStageLocal),
            _ => None,
        }
    }

    pub const fn vulkan_code(self) -> i32 {
        self.code() as i32
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Device => "device",
            Self::Monotonic => "monotonic",
            Self::MonotonicRaw => "monotonic raw",
            Self::PerformanceCounter => "performance counter",
            Self::PresentStageLocal => "present stage local",
        }
    }

    pub const fn is_cpu(self) -> bool {
        matches!(self, Self::Monotonic | Self::MonotonicRaw)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct QueryCalibration {
    pub domain: TimeDomain,
    pub reading: u64,
}

impl QueryCalibration {
    fn encode(&self, writer: &mut Writer) {
        writer.u8(self.domain.code());
        writer.u64(self.reading);
    }

    fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        let code = reader.u8()?;
        let domain = TimeDomain::from_code(code).ok_or(crate::error::Error::UnknownTag {
            kind: "time domain",
            value: u32::from(code),
        })?;
        Ok(Self {
            domain,
            reading: reader.u64()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct QueryClock {
    pub device: u32,
    pub period: f32,
    pub valid_bits: u32,
    pub max_deviation: u64,
    pub calibrations: Vec<QueryCalibration>,
}

impl QueryClock {
    pub fn monotonic(&self) -> Option<&QueryCalibration> {
        self.calibrations
            .iter()
            .find(|entry| matches!(entry.domain, TimeDomain::Monotonic))
            .or_else(|| {
                self.calibrations
                    .iter()
                    .find(|entry| entry.domain == TimeDomain::MonotonicRaw)
            })
    }

    pub fn device(&self) -> Option<&QueryCalibration> {
        self.calibrations
            .iter()
            .find(|entry| entry.domain == TimeDomain::Device)
    }

    pub fn performance_counter(&self) -> Option<&QueryCalibration> {
        self.calibrations
            .iter()
            .find(|entry| entry.domain == TimeDomain::PerformanceCounter)
    }

    pub fn device_nanoseconds(&self) -> Option<u64> {
        let device = self.device()?;
        Some((device.reading as f64 * f64::from(self.period)) as u64)
    }

    pub fn wall_clock_offset_nanoseconds(&self) -> Option<i64> {
        Some(self.cpu_clock_nanoseconds()? as i64 - self.device_nanoseconds()? as i64)
    }

    pub fn cpu_clock_nanoseconds(&self) -> Option<u64> {
        self.monotonic().map(|monotonic| monotonic.reading)
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.device);
        writer.f32(self.period);
        writer.u32(self.valid_bits);
        writer.u64(self.max_deviation);
        put_vec(writer, &self.calibrations, |writer, entry| {
            entry.encode(writer);
            Ok(())
        })
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            device: reader.u32()?,
            period: reader.f32()?,
            valid_bits: reader.u32()?,
            max_deviation: reader.u64()?,
            calibrations: get_vec(reader, QueryCalibration::decode)?,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QueryRange {
    pub pool: ObjectId,
    pub first: u32,
    pub count: u32,
}

impl QueryRange {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.pool.raw());
        writer.u32(self.first);
        writer.u32(self.count);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            pool: ObjectId::from_raw(reader.u32()?),
            first: reader.u32()?,
            count: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct EventObject {
    pub flags: u32,
}

impl EventObject {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u32(self.flags);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            flags: reader.u32()?,
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FenceObject {
    pub signaled: bool,
}

impl FenceObject {
    pub fn encode(&self, writer: &mut Writer) {
        writer.bool(self.signaled);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            signaled: reader.bool()?,
        })
    }
}
