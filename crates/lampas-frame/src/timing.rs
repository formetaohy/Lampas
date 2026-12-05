use std::collections::BTreeMap;

use lampas_core::ObjectId;
use lampas_model::vulkan::{QueryKind, QueryResult};

use crate::capture::Capture;
use crate::frame::{Event, EventKind, Frame};

#[derive(Clone, Debug)]
pub struct Span {
    pub event: u32,
    pub label: String,
    pub pool: ObjectId,
    pub depth: u32,
    pub begin: u32,
    pub end: u32,
    pub start_nanoseconds: f64,
    pub nanoseconds: f64,
}

#[derive(Clone, Debug)]
pub struct Point {
    pub event: u32,
    pub label: String,
    pub pool: ObjectId,
    pub query: u32,
    pub nanoseconds: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Marker {
    pub event: u32,
    pub label: String,
    pub pool: ObjectId,
    pub query: u32,
}

#[derive(Clone, Debug)]
pub struct Counter {
    pub event: u32,
    pub label: String,
    pub pool: ObjectId,
    pub query: u32,
    pub depth: u32,
    pub statistics: Vec<(&'static str, u64)>,
}

#[derive(Clone, Debug)]
pub struct Timing {
    pub device: u32,
    pub period: f32,
    pub valid_bits: u32,
    pub wall_clock_offset_nanoseconds: Option<i64>,
    pub max_deviation: Option<u64>,
    pub spans: Vec<Span>,
    pub points: Vec<Point>,
    pub counters: Vec<Counter>,
    pub unpaired: Vec<Marker>,
    pub unavailable: Vec<Marker>,
}

impl Timing {
    pub fn total_nanoseconds(&self) -> f64 {
        let mut intervals: Vec<(f64, f64)> = self
            .spans
            .iter()
            .filter(|span| span.nanoseconds.is_finite())
            .map(|span| {
                (
                    span.start_nanoseconds,
                    span.start_nanoseconds + span.nanoseconds,
                )
            })
            .collect();
        intervals.sort_by(|left, right| left.0.total_cmp(&right.0));
        let mut total = 0.0;
        let mut reach = f64::NEG_INFINITY;
        for (start, end) in intervals {
            if end <= reach {
                continue;
            }
            let begin = start.max(reach);
            total += end - begin;
            reach = end;
        }
        total
    }

    pub fn slowest(&self) -> Option<&Span> {
        self.spans
            .iter()
            .filter(|span| span.nanoseconds.is_finite())
            .reduce(|slowest, span| {
                if span.nanoseconds > slowest.nanoseconds {
                    span
                } else {
                    slowest
                }
            })
    }

    pub fn measure(capture: &Capture, frame: &Frame) -> Option<Self> {
        let anchor = capture.query_results.first();
        let clock = anchor.and_then(|anchor| capture.query_clock(anchor.device));
        if anchor.is_none() && capture.query_clocks.is_empty() {
            return None;
        }
        let device = anchor
            .map(|anchor| anchor.device)
            .or_else(|| capture.query_clocks.first().map(|clock| clock.device))
            .unwrap_or(0);
        let clock = clock.or_else(|| capture.query_clock(device));
        let period = anchor
            .map(|anchor| anchor.period)
            .or_else(|| clock.map(|clock| clock.period))
            .unwrap_or(0.0);
        let valid_bits = anchor
            .map(|anchor| anchor.valid_bits)
            .or_else(|| clock.map(|clock| clock.valid_bits))
            .unwrap_or(64);
        let mut pending: BTreeMap<(ObjectId, u32), Begin> = BTreeMap::new();
        let mut spans: Vec<Span> = Vec::new();
        let mut points: Vec<Point> = Vec::new();
        let mut counters: Vec<Counter> = Vec::new();
        let mut unpaired: Vec<Marker> = Vec::new();
        let mut unavailable: Vec<Marker> = Vec::new();
        for (index, event) in frame.events.iter().enumerate() {
            let Some(annotation) = event.query.as_ref() else {
                continue;
            };
            if event.kind != EventKind::Query {
                continue;
            }
            match annotation.kind {
                QueryKind::Timestamp => match annotation.phase {
                    QueryPhase::Point => points.push(Point {
                        event: index as u32,
                        label: annotation.label(),
                        pool: annotation.pool,
                        query: annotation.query,
                        nanoseconds: capture.query_elapsed(annotation.pool, annotation.query),
                    }),
                    QueryPhase::Begin => {
                        if let Some(previous) = pending.insert(
                            (annotation.pool, annotation.query),
                            Begin {
                                query: annotation.query,
                                label: annotation.label(),
                                event: index as u32,
                                pool: annotation.pool,
                            },
                        ) {
                            unpaired.push(marker_of(&previous));
                        }
                    }
                    QueryPhase::End => {
                        let Some(begin) = pending.remove(&(annotation.pool, annotation.query))
                        else {
                            unavailable.push(Marker {
                                event: index as u32,
                                label: annotation.label(),
                                pool: annotation.pool,
                                query: annotation.query,
                            });
                            continue;
                        };
                        match capture.query_span(annotation.pool, begin.query, annotation.query) {
                            Some(nanoseconds) => spans.push(Span {
                                event: begin.event,
                                label: begin.label,
                                pool: annotation.pool,
                                depth: frame.events[begin.event as usize].depth,
                                begin: begin.query,
                                end: annotation.query,
                                start_nanoseconds: capture
                                    .query_elapsed(annotation.pool, begin.query)
                                    .unwrap_or(0.0),
                                nanoseconds,
                            }),
                            None => {
                                unavailable.push(Marker {
                                    event: index as u32,
                                    label: annotation.label(),
                                    pool: annotation.pool,
                                    query: annotation.query,
                                });
                                unpaired.push(marker_of(&begin));
                            }
                        }
                    }
                },
                QueryKind::Occlusion
                | QueryKind::PipelineStatistics
                | QueryKind::TransformFeedback
                | QueryKind::Performance
                | QueryKind::Other => {
                    if annotation.phase != QueryPhase::End {
                        continue;
                    }
                    let values = capture
                        .query_result_of(annotation.pool, annotation.query)
                        .and_then(|result| statistics(capture, result, annotation.query));
                    match values {
                        Some(statistics) => counters.push(Counter {
                            event: index as u32,
                            label: annotation.label(),
                            pool: annotation.pool,
                            query: annotation.query,
                            depth: event.depth,
                            statistics,
                        }),
                        None => unavailable.push(Marker {
                            event: index as u32,
                            label: annotation.label(),
                            pool: annotation.pool,
                            query: annotation.query,
                        }),
                    }
                }
            }
        }
        unpaired.extend(pending.into_values().map(|begin| marker_of(&begin)));
        unpaired.sort_by_key(|marker| marker.event);
        points.sort_by_key(|point| point.event);
        Some(Self {
            device,
            period,
            valid_bits,
            wall_clock_offset_nanoseconds: clock.and_then(|clock| {
                <lampas_model::vulkan::QueryClock>::wall_clock_offset_nanoseconds(clock)
            }),
            max_deviation: clock.map(|clock| clock.max_deviation),
            spans,
            points,
            counters,
            unpaired,
            unavailable,
        })
    }
}

struct Begin {
    query: u32,
    label: String,
    event: u32,
    pool: ObjectId,
}

fn marker_of(begin: &Begin) -> Marker {
    Marker {
        event: begin.event,
        label: begin.label.clone(),
        pool: begin.pool,
        query: begin.query,
    }
}

fn statistics(
    capture: &Capture,
    result: &QueryResult,
    query: u32,
) -> Option<Vec<(&'static str, u64)>> {
    let names = capture
        .objects
        .get(result.pool)
        .and_then(|entry| match &entry.object {
            lampas_model::vulkan::Object::QueryPool(pool) => Some(pool.counter_names()),
            _ => None,
        })
        .unwrap_or_default();
    let mut values = Vec::with_capacity(names.len());
    for (counter, name) in names.into_iter().enumerate() {
        values.push((name, result.value(query, counter as u32)?));
    }
    (!values.is_empty()).then_some(values)
}

pub fn query_kind(capture: &Capture, pool: ObjectId) -> Option<QueryKind> {
    match &capture.objects.get(pool)?.object {
        lampas_model::vulkan::Object::QueryPool(query) => Some(query.kind),
        _ => None,
    }
}

pub fn annotate(event: &Event) -> Option<&QueryAnnotation> {
    event.query.as_ref()
}

#[derive(Clone, Debug)]
pub struct QueryAnnotation {
    pub pool: ObjectId,
    pub query: u32,
    pub kind: QueryKind,
    pub phase: QueryPhase,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QueryPhase {
    Point,
    Begin,
    End,
}

impl QueryAnnotation {
    pub fn label(&self) -> String {
        format!("#{} query {}", self.pool.raw(), self.query)
    }
}
