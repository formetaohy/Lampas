use std::collections::BTreeMap;

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_frame::history::{History, Plan, Probe, Reading, Request, Snapshot, Writer};
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::vulkan::Object;

use crate::error::Error;
use crate::probe;
use crate::replay::{self, Boundary, Options, PixelProbe};

#[derive(Clone, Copy, Debug)]
pub struct Args {
    pub request: Request,
    pub frame: u32,
    pub limit: usize,
    pub validate: bool,
}

pub fn history(capture: &Capture, args: Args) -> Result<History, Error> {
    let model = lampas_frame::Frame::build(capture, args.frame)?;
    let plan = lampas_frame::history::plan(capture, &model, args.request, args.limit)?;
    let initial = plan.initial(capture, args.frame)?;
    let options = Options {
        compare: false,
        validate: args.validate,
        profile: false,
        boundary: None,
        target: None,
        frame: Some(args.frame),
    };
    let (probes, stops) = schedule(&plan, &model);
    let values = match probes.stops.is_empty() {
        true => None,
        false => Some(replay::probe_stops(capture, &options, &probes)?),
    };
    let mut observations = Vec::with_capacity(plan.writers.len());
    for (index, writer) in plan.writers.iter().enumerate() {
        if !writer.kind.carries_value() {
            observations.push((writer.clone(), Snapshot::default(), false));
            continue;
        }
        let readings = stops
            .get(index)
            .copied()
            .flatten()
            .and_then(|stop| values.as_ref().and_then(|values| values.stops.get(stop)))
            .filter(|readings| !readings.is_empty());
        match readings {
            Some(readings) => {
                let snapshot = snapshot_of(capture, &plan, writer, readings)?;
                observations.push((writer.clone(), snapshot, true));
            }
            None if plan.samples > 1 => {
                observations.push((writer.clone(), Snapshot::default(), false));
            }
            None => {
                let snapshot = resample(capture, &plan, writer, &options)?;
                observations.push((writer.clone(), snapshot, true));
            }
        }
    }
    Ok(History::build(plan, initial, observations))
}

fn schedule(plan: &Plan, model: &lampas_frame::Frame) -> (probe::Plan, Vec<Option<usize>>) {
    let mut ordinal_stop: BTreeMap<u32, usize> = BTreeMap::new();
    let mut stops: Vec<probe::Stop> = Vec::new();
    let mut writer_stop = Vec::with_capacity(plan.writers.len());
    for writer in &plan.writers {
        if !writer.kind.carries_value() {
            writer_stop.push(None);
            continue;
        }
        let ordinal = model
            .events
            .get(writer.index)
            .map(|event| event.command_end)
            .unwrap_or(0);
        let stop = *ordinal_stop.entry(ordinal).or_insert_with(|| {
            stops.push(probe::Stop {
                ordinal,
                sources: Vec::new(),
            });
            stops.len() - 1
        });
        for source in writer.probes.iter().filter_map(from_probe) {
            if !stops[stop].sources.contains(&source) {
                stops[stop].sources.push(source);
            }
        }
        writer_stop.push(Some(stop));
    }
    (
        probe::Plan {
            origin: [plan.x, plan.y],
            stops,
        },
        writer_stop,
    )
}

fn from_probe(probe: &Probe) -> Option<probe::Source> {
    Some(probe::Source {
        image: probe.image,
        aspect: probe.aspect,
        mip_level: probe.mip_level,
        array_layer: probe.array_layer,
    })
}

fn image_format(capture: &Capture, image: ObjectId) -> Option<PixelFormat> {
    let entry = capture.objects.get(image)?;
    let Object::Image(target) = &entry.object else {
        return None;
    };
    PixelFormat::from_vulkan_code(target.format)
}

fn snapshot_of(
    capture: &Capture,
    plan: &Plan,
    writer: &Writer,
    readings: &[probe::Reading],
) -> Result<Snapshot, Error> {
    let mut snapshot = Snapshot::default();
    let mut samples = Vec::new();
    for reading in readings {
        if !writer.probes.iter().any(|candidate| {
            candidate.image == reading.source.image
                && candidate.aspect == reading.source.aspect
                && candidate.mip_level == reading.source.mip_level
                && candidate.array_layer == reading.source.array_layer
        }) {
            continue;
        }
        let Some(format) = image_format(capture, reading.source.image) else {
            continue;
        };
        let decoded = reading
            .samples
            .iter()
            .map(|bytes| {
                Reading::of(
                    reading.source.image,
                    bytes,
                    format,
                    reading.source.aspect,
                    reading.window,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        if reading.source.image == plan.image && reading.source.aspect == plan.aspect {
            snapshot.value = decoded.first().copied();
            if decoded.len() > 1 {
                samples = decoded;
            }
        } else if reading.source.aspect == ImageAspect::Depth {
            snapshot.depth = decoded;
        } else if reading.source.aspect == ImageAspect::Stencil {
            snapshot.stencil = decoded;
        }
    }
    snapshot.samples = samples;
    Ok(snapshot)
}

fn resample(
    capture: &Capture,
    plan: &Plan,
    writer: &Writer,
    options: &Options,
) -> Result<Snapshot, Error> {
    let values = replay::read_pixels(
        capture,
        &Options {
            compare: options.compare,
            validate: options.validate,
            profile: false,
            boundary: Some(Boundary {
                event: writer.event,
                depth: writer.depth,
                resource: None,
            }),
            target: None,
            frame: options.frame,
        },
        &[PixelProbe {
            image: plan.image,
            x: plan.x,
            y: plan.y,
            mip_level: plan.mip_level,
            array_layer: plan.array_layer,
            aspect: plan.aspect,
        }],
    )?;
    let reading = match values.first() {
        Some(value) => Some(Reading::of(
            plan.image,
            &value.bytes,
            plan.format,
            plan.aspect,
            value.window,
        )?),
        None => None,
    };
    Ok(Snapshot::of(reading, Vec::new()))
}
