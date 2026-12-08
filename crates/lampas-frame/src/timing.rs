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
    pub device: Option<u32>,
    pub period: Option<f32>,
    pub valid_bits: Option<u32>,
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
        let device = anchor
            .map(|anchor| anchor.device)
            .or_else(|| capture.query_clocks.first().map(|clock| clock.device));
        let clock = match device {
            Some(device) => capture.query_clock(device),
            None => capture.query_clocks.first(),
        };
        let period = anchor
            .map(|anchor| anchor.period)
            .or_else(|| clock.map(|clock| clock.period));
        let valid_bits = anchor
            .map(|anchor| anchor.valid_bits)
            .or_else(|| clock.map(|clock| clock.valid_bits));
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
                QueryKind::Timestamp => {
                    if annotation.phase != QueryPhase::Point {
                        unpaired.push(Marker {
                            event: index as u32,
                            label: annotation.label(),
                            pool: annotation.pool,
                            query: annotation.query,
                        });
                        continue;
                    }
                    points.push(Point {
                        event: index as u32,
                        label: annotation.label(),
                        pool: annotation.pool,
                        query: annotation.query,
                        nanoseconds: capture.query_elapsed(
                            frame.frame,
                            annotation.pool,
                            annotation.query,
                        ),
                    });
                }
                QueryKind::Occlusion
                | QueryKind::PipelineStatistics
                | QueryKind::TransformFeedback
                | QueryKind::Performance
                | QueryKind::Other => {
                    if annotation.phase != QueryPhase::End {
                        continue;
                    }
                    let values = capture
                        .query_result_at(frame.frame, annotation.pool, annotation.query)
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
        pairs_of(&mut spans, &points, capture, frame, &mut unpaired);
        unpaired.sort_by_key(|marker| marker.event);
        points.sort_by_key(|point| point.event);
        if spans.is_empty()
            && points.is_empty()
            && counters.is_empty()
            && unpaired.is_empty()
            && unavailable.is_empty()
        {
            return None;
        }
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

fn pairs_of(
    spans: &mut Vec<Span>,
    points: &[Point],
    capture: &Capture,
    frame: &Frame,
    unpaired: &mut Vec<Marker>,
) {
    let resets: Vec<(u64, ObjectId, u32, u32)> = capture
        .frame_ops_for(frame.frame)
        .filter_map(|operation| match operation {
            crate::capture::FrameOp::QueryPoolReset(reset) => {
                Some((reset.sequence, reset.pool, reset.first, reset.count))
            }
            _ => None,
        })
        .collect();
    let mut groups: BTreeMap<(Option<usize>, ObjectId, u64), Vec<usize>> = BTreeMap::new();
    for (pointer, point) in points.iter().enumerate() {
        let event = &frame.events[point.event as usize];
        groups
            .entry((event.parent, point.pool, event.submission))
            .or_default()
            .push(pointer);
    }
    for pointers in groups.values() {
        let mut cursor = 0;
        while cursor < pointers.len() {
            let start = &points[pointers[cursor]];
            let Some(&next) = pointers.get(cursor + 1) else {
                unpaired.push(marker_at(start));
                break;
            };
            let end = &points[next];
            cursor += 2;
            if invalid_pair(start, end, frame, &resets) {
                unpaired.push(marker_at(start));
                unpaired.push(marker_at(end));
                continue;
            }
            let paired = capture
                .query_result_at(frame.frame, start.pool, start.query)
                .zip(capture.query_result_at(frame.frame, end.pool, end.query))
                .is_some_and(|(first, last)| first.sequence == last.sequence);
            let nanoseconds = paired
                .then(|| capture.query_span(frame.frame, start.pool, start.query, end.query))
                .flatten();
            let Some(nanoseconds) = nanoseconds else {
                unpaired.push(marker_at(start));
                unpaired.push(marker_at(end));
                continue;
            };
            let start_nanoseconds = capture
                .query_elapsed(frame.frame, start.pool, start.query)
                .unwrap_or(0.0);
            spans.push(Span {
                event: start.event,
                label: start.label.clone(),
                pool: start.pool,
                depth: frame.events[start.event as usize].depth,
                begin: start.query,
                end: end.query,
                start_nanoseconds,
                nanoseconds,
            });
        }
    }
}

fn invalid_pair(
    start: &Point,
    end: &Point,
    frame: &Frame,
    resets: &[(u64, ObjectId, u32, u32)],
) -> bool {
    if start.pool != end.pool || start.query == end.query {
        return true;
    }
    let first = frame.events[start.event as usize].submission;
    let last = frame.events[end.event as usize].submission;
    resets.iter().any(|(sequence, pool, first_query, count)| {
        *pool == start.pool
            && *sequence > first
            && *sequence < last
            && (covers(start.query, *first_query, *count)
                || covers(end.query, *first_query, *count))
    })
}

fn covers(query: u32, first: u32, count: u32) -> bool {
    query >= first && query < first.saturating_add(count)
}

fn marker_at(point: &Point) -> Marker {
    Marker {
        event: point.event,
        label: point.label.clone(),
        pool: point.pool,
        query: point.query,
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
