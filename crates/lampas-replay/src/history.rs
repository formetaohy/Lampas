use lampas_frame::Capture;
use lampas_frame::history::{History, Reading, Request, Snapshot};

use crate::error::Error;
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
    let initial = plan.initial(capture, args.frame);
    let probe = PixelProbe {
        image: plan.image,
        x: plan.x,
        y: plan.y,
        mip_level: plan.mip_level,
        array_layer: plan.array_layer,
        aspect: plan.aspect,
    };
    let mut observations = Vec::with_capacity(plan.writers.len());
    for writer in plan.writers.clone() {
        if !writer.kind.carries_value() {
            observations.push((writer, Snapshot::default()));
            continue;
        }
        let values = replay::read_pixels(
            capture,
            &Options {
                compare: false,
                validate: args.validate,
                profile: false,
                boundary: Some(Boundary {
                    event: writer.event,
                    depth: writer.depth,
                    resource: None,
                }),
                target: None,
                frame: Some(args.frame),
            },
            &[probe],
        )?;
        let reading = values
            .first()
            .and_then(|value| Reading::of(&value.bytes, plan.format, plan.aspect));
        observations.push((writer, Snapshot { value: reading }));
    }
    Ok(History::build(plan, initial, observations))
}
