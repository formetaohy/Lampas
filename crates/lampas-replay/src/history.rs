use std::collections::BTreeMap;

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_frame::history::{
    History, Observation, Plan, Probe, Reading, Request, Snapshot, VariantResult, Writer,
    WriterKind,
};
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::vulkan::Object;

use crate::error::Error;
use crate::probe;
use crate::replay::{self, Boundary, Options, PixelProbe, Variant};

#[derive(Clone, Copy, Debug)]
pub struct Args {
    pub request: Request,
    pub frame: u32,
    pub limit: usize,
    pub validate: bool,
}

const VARIANT_BUDGET: usize = 8;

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
        variant: None,
    };
    let (probes, stops) = schedule(&plan);
    let values = match probes.stops.is_empty() {
        true => None,
        false => Some(replay::probe_stops(capture, &options, &probes)?),
    };
    let mut observations = Vec::with_capacity(plan.writers.len());
    for (index, writer) in plan.writers.iter().enumerate() {
        if !writer.kind.carries_value() {
            observations.push(Observation {
                writer: writer.clone(),
                after: Snapshot::default(),
                probed: false,
                variants: Vec::new(),
            });
            continue;
        }
        if !writer.blockers.is_empty() {
            observations.push(Observation {
                writer: writer.clone(),
                after: Snapshot::default(),
                probed: true,
                variants: Vec::new(),
            });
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
                observations.push(Observation {
                    writer: writer.clone(),
                    after: snapshot,
                    probed: true,
                    variants: Vec::new(),
                });
            }
            None if plan.samples > 1 => {
                observations.push(Observation {
                    writer: writer.clone(),
                    after: Snapshot::default(),
                    probed: false,
                    variants: Vec::new(),
                });
            }
            None => {
                let snapshot = resample(capture, &plan, writer, &options)?;
                observations.push(Observation {
                    writer: writer.clone(),
                    after: snapshot,
                    probed: true,
                    variants: Vec::new(),
                });
            }
        }
    }
    let mut history = History::build(plan, initial, observations);
    let multisampled = history.plan.samples > 1;
    if multisampled {
        history.plan.notes.push(
            "pixel history leaves pipeline variants untested on a multisampled target, whose per-sample readback a variant replay does not classify"
                .to_owned(),
        );
    }
    let mut tested = 0usize;
    let candidates: Vec<usize> = match multisampled {
        true => Vec::new(),
        false => history
            .entries
            .iter()
            .enumerate()
            .filter(|(_, entry)| {
                entry.writer.kind == WriterKind::Draw
                    && entry.probed
                    && !entry.changed
                    && entry.writer.blockers.is_empty()
            })
            .map(|(index, _)| index)
            .collect(),
    };
    for index in candidates {
        let writer = history.entries[index].writer.clone();
        if model.events.get(writer.index).is_none() {
            continue;
        }
        if tested >= VARIANT_BUDGET {
            history.plan.notes.push(format!(
                "pixel history stopped testing pipeline variants after {VARIANT_BUDGET} unchanged draw writers, so the rest stay unclassified"
            ));
            break;
        }
        let after = history.entries[index].after.clone();
        let mut variants = Vec::new();
        for kind in lampas_frame::history::candidate_variants(&writer) {
            let wrote =
                writes_with_variant(capture, &history.plan, &writer, &after, kind, &options)?;
            variants.push(VariantResult { kind, wrote });
        }
        if !variants.is_empty() {
            tested = tested.saturating_add(1);
        }
        history.entries[index].variants = variants;
    }
    Ok(history)
}

fn writes_with_variant(
    capture: &Capture,
    plan: &Plan,
    writer: &Writer,
    after: &Snapshot,
    kind: lampas_frame::history::VariantKind,
    options: &Options,
) -> Result<bool, Error> {
    let variant = Variant {
        event: writer.event,
        kind,
    };
    let probes: Vec<PixelProbe> = writer
        .probes
        .iter()
        .map(|probe| PixelProbe {
            image: probe.image,
            x: plan.x,
            y: plan.y,
            mip_level: probe.mip_level,
            array_layer: probe.array_layer,
            aspect: probe.aspect,
        })
        .collect();
    let values = replay::read_pixels(
        capture,
        &Options {
            compare: false,
            validate: options.validate,
            profile: false,
            boundary: Some(Boundary {
                event: writer.event,
                depth: writer.depth,
                resource: None,
            }),
            target: None,
            frame: options.frame,
            variant: Some(variant),
        },
        &probes,
    )?;
    let mut traced = Snapshot::default();
    for (probe, value) in probes.iter().zip(values.iter()) {
        let format = match image_format(capture, probe.image) {
            Some(format) => format,
            None => continue,
        };
        let reading = Reading::of(
            probe.image,
            &value.bytes,
            format,
            probe.aspect,
            value.window,
        )?;
        if probe.image == plan.image && probe.aspect == plan.aspect {
            traced.value = Some(reading);
        } else if probe.aspect == ImageAspect::Depth {
            traced.depth = vec![reading];
        } else if probe.aspect == ImageAspect::Stencil {
            traced.stencil = vec![reading];
        }
    }
    let mut changed = Snapshot::of(traced.value, Vec::new());
    changed.depth = match traced.depth.is_empty() {
        true => after.depth.clone(),
        false => traced.depth,
    };
    changed.stencil = match traced.stencil.is_empty() {
        true => after.stencil.clone(),
        false => traced.stencil,
    };
    Ok(changed.differs(after))
}

fn schedule(plan: &Plan) -> (probe::Plan, Vec<Option<usize>>) {
    let mut ordinal_stop: BTreeMap<u32, usize> = BTreeMap::new();
    let mut stops: Vec<probe::Stop> = Vec::new();
    let mut writer_stop = Vec::with_capacity(plan.writers.len());
    for writer in &plan.writers {
        if !writer.kind.carries_value() {
            writer_stop.push(None);
            continue;
        }
        let ordinal = writer.probe;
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
            variant: None,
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
