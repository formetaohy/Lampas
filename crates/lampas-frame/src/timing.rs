use std::collections::BTreeMap;

use lampas_core::ObjectId;
use lampas_model::vulkan::QueryKind;

use crate::capture::Capture;
use crate::frame::Frame;

#[derive(Clone, Debug)]
pub struct EventTiming {
    pub event: u32,
    pub label: String,
    pub pool: ObjectId,
    pub first_query: u32,
    pub last_query: u32,
    pub nanoseconds: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct RawTimestamp {
    pub pool: ObjectId,
    pub query: u32,
}

#[derive(Clone, Debug)]
pub struct Timing {
    pub device: u32,
    pub period: f32,
    pub valid_bits: u32,
    pub events: Vec<EventTiming>,
    pub unpaired: Vec<RawTimestamp>,
    pub unclocked: Vec<RawTimestamp>,
}

impl Timing {
    pub fn total_nanoseconds(&self) -> f64 {
        self.events.iter().map(|event| event.nanoseconds).sum()
    }

    pub fn slowest(&self) -> Option<&EventTiming> {
        self.events
            .iter()
            .filter(|event| event.nanoseconds.is_finite())
            .reduce(|slowest, event| {
                if event.nanoseconds > slowest.nanoseconds {
                    event
                } else {
                    slowest
                }
            })
    }

    pub fn measure(capture: &Capture, frame: &Frame) -> Option<Self> {
        let (_, anchor) = capture.query_timestamps.first()?;
        let mut pending: BTreeMap<ObjectId, (u32, usize)> = BTreeMap::new();
        let mut events = Vec::new();
        let mut unclocked = Vec::new();
        for (index, event) in frame.events.iter().enumerate() {
            let Some(write) = event.timestamp else {
                continue;
            };
            let Some((first, position)) = pending.remove(&write.pool) else {
                pending.insert(write.pool, (write.query, index));
                continue;
            };
            match anchor.span(u64::from(first), u64::from(write.query)) {
                Some(nanoseconds) => events.push(EventTiming {
                    event: position as u32,
                    label: frame.events[position].label.clone(),
                    pool: write.pool,
                    first_query: first,
                    last_query: write.query,
                    nanoseconds,
                }),
                None => unclocked.push(RawTimestamp {
                    pool: write.pool,
                    query: write.query,
                }),
            }
        }
        let unpaired = pending
            .into_iter()
            .map(|(pool, (query, _))| RawTimestamp { pool, query })
            .collect();
        Some(Self {
            device: anchor.device,
            period: anchor.period,
            valid_bits: anchor.valid_bits,
            events,
            unpaired,
            unclocked,
        })
    }
}

pub fn query_kind(capture: &Capture, pool: ObjectId) -> Option<QueryKind> {
    match &capture.objects.get(pool)?.object {
        lampas_model::vulkan::Object::QueryPool(query) => Some(query.kind),
        _ => None,
    }
}
