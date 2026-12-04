use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};

use crate::codec::{get_vec, put_vec};
use crate::error::Result;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QueryKind {
    Occlusion,
    PipelineStatistics,
    Timestamp,
}

impl QueryKind {
    pub const fn code(self) -> u8 {
        match self {
            Self::Occlusion => 0,
            Self::PipelineStatistics => 1,
            Self::Timestamp => 2,
        }
    }

    pub const fn from_code(code: u8) -> Option<Self> {
        match code {
            0 => Some(Self::Occlusion),
            1 => Some(Self::PipelineStatistics),
            2 => Some(Self::Timestamp),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Occlusion => "occlusion",
            Self::PipelineStatistics => "pipeline statistics",
            Self::Timestamp => "timestamp",
        }
    }
}

#[derive(Clone, Debug)]
pub struct QueryPool {
    pub kind: QueryKind,
    pub count: u32,
    pub statistics: u32,
}

impl QueryPool {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u8(self.kind.code());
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
            count: reader.u32()?,
            statistics: reader.u32()?,
        })
    }
}

#[derive(Clone, Debug)]
pub struct QueryTimestamp {
    pub device: u32,
    pub calibration: f64,
    pub ticks: u64,
    pub period: f32,
    pub valid_bits: u32,
    pub values: Vec<(u64, u64)>,
}

impl QueryTimestamp {
    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        writer.u32(self.device);
        writer.f64(self.calibration);
        writer.u64(self.ticks);
        writer.f32(self.period);
        writer.u32(self.valid_bits);
        put_vec(writer, &self.values, |writer, (query, value)| {
            writer.u64(*query);
            writer.u64(*value);
            Ok(())
        })
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            device: reader.u32()?,
            calibration: reader.f64()?,
            ticks: reader.u64()?,
            period: reader.f32()?,
            valid_bits: reader.u32()?,
            values: get_vec(reader, |reader| Ok((reader.u64()?, reader.u64()?)))?,
        })
    }

    fn mask(&self) -> u64 {
        if self.valid_bits == 0 || self.valid_bits >= 64 {
            u64::MAX
        } else {
            (1u64 << self.valid_bits) - 1
        }
    }

    pub fn ticks_of(&self, query: u64) -> Option<u64> {
        self.values
            .iter()
            .find(|(candidate, _)| *candidate == query)
            .map(|(_, value)| *value & self.mask())
    }

    pub fn nanoseconds(&self, query: u64) -> Option<f64> {
        let ticks = self.ticks_of(query)?;
        let base = self.ticks & self.mask();
        let delta = if ticks >= base {
            ticks - base
        } else {
            let wrapped = self.mask().wrapping_sub(base).wrapping_add(ticks);
            wrapped.wrapping_add(1)
        };
        Some(delta as f64 * f64::from(self.period))
    }

    pub fn span(&self, first: u64, last: u64) -> Option<f64> {
        let start = self.nanoseconds(first)?;
        let end = self.nanoseconds(last)?;
        (end >= start).then_some(end - start)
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
