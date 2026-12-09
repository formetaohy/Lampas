use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_frame::history::{
    History, Observation, Plan, Reading, Request, Snapshot, VariantResult, Writer, WriterKind,
};
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::vulkan::Object;

use crate::error::Error;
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
    let mut observations = Vec::with_capacity(plan.writers.len());
    for writer in &plan.writers {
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
        let after = read_writer(capture, &plan, writer, None, &options)?;
        observations.push(Observation {
            writer: writer.clone(),
            after,
            probed: true,
            variants: Vec::new(),
        });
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
            let probed = read_writer(capture, &history.plan, &writer, Some(kind), &options)?;
            let wrote = merged_differs(&probed, &after);
            variants.push(VariantResult { kind, wrote });
        }
        if !variants.is_empty() {
            tested = tested.saturating_add(1);
        }
        history.entries[index].variants = variants;
    }
    Ok(history)
}

fn merged_differs(probed: &Snapshot, after: &Snapshot) -> bool {
    let mut candidate = Snapshot::of(probed.value, Vec::new());
    candidate.depth = match probed.depth.is_empty() {
        true => after.depth.clone(),
        false => probed.depth.clone(),
    };
    candidate.stencil = match probed.stencil.is_empty() {
        true => after.stencil.clone(),
        false => probed.stencil.clone(),
    };
    candidate.differs(after)
}

fn read_writer(
    capture: &Capture,
    plan: &Plan,
    writer: &Writer,
    variant: Option<lampas_frame::history::VariantKind>,
    options: &Options,
) -> Result<Snapshot, Error> {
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
            variant: variant.map(|kind| Variant {
                event: writer.event,
                kind,
            }),
        },
        &probes,
    )?;
    let mut snapshot = Snapshot::default();
    let mut per_sample = Vec::new();
    for (probe, value) in probes.iter().zip(values.iter()) {
        let Some(format) = image_format(capture, probe.image) else {
            continue;
        };
        let decoded = value
            .samples
            .iter()
            .map(|bytes| Reading::of(probe.image, bytes, format, probe.aspect, value.window))
            .collect::<Result<Vec<_>, _>>()?;
        if probe.image == plan.image && probe.aspect == plan.aspect {
            snapshot.value = decoded.first().copied();
            if decoded.len() > 1 {
                per_sample = decoded;
            }
        } else if probe.aspect == ImageAspect::Depth {
            snapshot.depth = decoded;
        } else if probe.aspect == ImageAspect::Stencil {
            snapshot.stencil = decoded;
        }
    }
    snapshot.samples = per_sample;
    Ok(snapshot)
}

fn image_format(capture: &Capture, image: ObjectId) -> Option<PixelFormat> {
    let entry = capture.objects.get(image)?;
    let Object::Image(target) = &entry.object else {
        return None;
    };
    PixelFormat::from_vulkan_code(target.format)
}
