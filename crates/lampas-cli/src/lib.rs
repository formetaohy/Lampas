use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use lampas_core::ObjectId;
use lampas_frame::{Capture, Frame};
use lampas_model::vulkan::ContentStage;
use thiserror::Error;

pub mod calls;
pub mod capture;
pub mod content;
pub mod json;
pub mod report;
pub mod shader;
pub mod slice;
pub mod table;

#[derive(Debug, Error)]
pub enum Error {
    #[error("capture analysis failure: {0}")]
    Frame(#[from] lampas_frame::Error),
    #[error("capture layer failure: {0}")]
    Vulkan(#[from] lampas_vulkan::Error),
    #[error("replay failure: {0}")]
    Replay(#[from] lampas_replay::Error),
    #[error("io failure: {0}")]
    Io(#[from] std::io::Error),
    #[error("image encoding failure: {0}")]
    Image(#[from] lampas_image::Error),
    #[error("json encoding failure: {0}")]
    Json(#[from] serde_json::Error),
    #[error("capture validation failure: {0}")]
    Capture(#[from] lampas_capture::Error),
    #[error("no program was given; usage: lampas capture -- <program> [args...]")]
    MissingProgram,
    #[error("the lampas executable has no parent directory")]
    MissingExecutableDirectory,
    #[error("could not start {program}: {source}")]
    Spawn {
        program: String,
        source: std::io::Error,
    },
    #[error("capture destination already exists: {path}")]
    DestinationExists { path: PathBuf },
    #[error(
        "no capture was written to {path} (frame {frame}); the program exited with code {exit_code:?}. The capture layer may not have loaded, or the program presented fewer frames than requested"
    )]
    NoCapture {
        path: PathBuf,
        exit_code: Option<i32>,
        frame: u32,
    },
    #[error("resource {0} carries no {1} captured content")]
    MissingContent(u32, lampas_model::vulkan::ContentStage),
    #[error("resource {0} was captured with incomplete content")]
    IncompleteContent(u32),
    #[error("{path} has no file extension; use .raw, .png or .exr")]
    MissingExtension { path: PathBuf },
    #[error("content needs either --out or --dir")]
    MissingDestination,
    #[error("{path} uses an unsupported extension {extension}; use .raw, .png or .exr")]
    UnsupportedExtension { path: PathBuf, extension: String },
    #[error("capture {0} contains no presented image")]
    NoPresentedImage(PathBuf),
    #[error("mip level {mip} layer {layer} is not captured for resource {id}")]
    MissingSubresource { id: u32, mip: u32, layer: u32 },
    #[error(
        "mip level {mip} layer {layer} of resource {id} was captured without the {aspect} aspect"
    )]
    MissingSubresourceAspect {
        id: u32,
        mip: u32,
        layer: u32,
        aspect: &'static str,
    },
    #[error("resource {id} was captured without the {aspect} aspect")]
    MissingAspect { id: u32, aspect: &'static str },
    #[error(
        "resource {id} is a {slices} slice volume and cannot be written to {path} as a single image; use --dir, --slice or .raw"
    )]
    MultiSlice { id: u32, slices: u32, path: PathBuf },
    #[error("depth slice failure: {0}")]
    Slice(#[from] slice::Error),
    #[error("shader {id} could not be decoded: {source}")]
    Shader {
        id: u32,
        source: lampas_shader::Error,
    },
    #[error("capture {path} has no event {event}")]
    MissingEvent { path: PathBuf, event: u32 },
    #[error("event {event} has no render target to read back; pass --image")]
    MissingEventTarget { event: u32 },
    #[error("capture {path} has no resource {resource}")]
    MissingResource { path: PathBuf, resource: u32 },
    #[error("replayed image differs from the capture in {differing} of {total} bytes")]
    ReplayMismatch { differing: u64, total: u64 },
}

impl Error {
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::ReplayMismatch { .. } => 3,
            _ => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ContentStageArg {
    Start,
    End,
}

impl From<ContentStageArg> for ContentStage {
    fn from(value: ContentStageArg) -> Self {
        match value {
            ContentStageArg::Start => Self::Start,
            ContentStageArg::End => Self::End,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum AspectArg {
    Color,
    Depth,
    Stencil,
}

impl From<AspectArg> for lampas_image::ImageAspect {
    fn from(value: AspectArg) -> Self {
        match value {
            AspectArg::Color => Self::Color,
            AspectArg::Depth => Self::Depth,
            AspectArg::Stencil => Self::Stencil,
        }
    }
}

#[derive(Parser)]
#[command(
    name = "lampas",
    version,
    about = "Frame capture and inspection for Vulkan, Direct3D 12 and Metal"
)]
pub struct Arguments {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    #[command(about = "Capture a single frame from a program")]
    Capture {
        #[arg(long, help = "Capture file to write")]
        out: Option<PathBuf>,
        #[arg(long, default_value_t = 1, help = "Frame index to capture (1-based)")]
        frame: u32,
        #[arg(long, help = "Terminate the program after this many seconds")]
        timeout: Option<u64>,
        #[arg(long, help = "Terminate the program once the capture is written")]
        exit_after_capture: bool,
        #[arg(
            required = true,
            num_args = 1..,
            trailing_var_arg = true,
            allow_hyphen_values = true,
            help = "Program to run, followed by its arguments"
        )]
        program: Vec<OsString>,
    },
    #[command(about = "Show a capture overview")]
    Summary {
        capture: PathBuf,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "List frame events")]
    Events {
        capture: PathBuf,
        #[arg(long, help = "Only list draw and dispatch calls")]
        draws: bool,
        #[arg(long, help = "Stop after this many events")]
        limit: Option<usize>,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "List the API calls a frame submitted")]
    Calls {
        capture: PathBuf,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "Show the full state of one frame event")]
    Draw {
        capture: PathBuf,
        #[arg(help = "Event id from the events listing")]
        event: u32,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "List captured resources")]
    Resources {
        capture: PathBuf,
        #[arg(long, help = "Filter by resource kind")]
        kind: Option<String>,
        #[arg(long, help = "Only list resources read or written by this event")]
        used_by: Option<u32>,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "Show which events read or write a resource")]
    Usage {
        capture: PathBuf,
        #[arg(help = "Resource id from the resources listing")]
        resource: u32,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "Export captured buffer or image content")]
    Content {
        capture: PathBuf,
        #[arg(long, help = "Resource id to export; defaults to the presented image")]
        id: Option<u32>,
        #[arg(
            long,
            value_enum,
            default_value = "end",
            help = "Capture stage to export"
        )]
        stage: ContentStageArg,
        #[arg(
            long,
            default_value_t = 0,
            help = "Mip level to export",
            conflicts_with = "dir"
        )]
        mip: u32,
        #[arg(
            long,
            default_value_t = 0,
            help = "Array layer to export",
            conflicts_with = "dir"
        )]
        layer: u32,
        #[arg(
            long,
            value_enum,
            help = "Image aspect to export; defaults to the first captured aspect"
        )]
        aspect: Option<AspectArg>,
        #[arg(
            long,
            help = "Export every subresource into this directory instead of one file",
            conflicts_with = "out"
        )]
        dir: Option<PathBuf>,
        #[arg(
            long,
            help = "Zero based depth slice of a 3D image to export instead of the whole volume"
        )]
        slice: Option<u32>,
        #[arg(long, help = "Destination file; .raw, .png and .exr are supported")]
        out: Option<PathBuf>,
        #[arg(long, help = "Overwrite destination files that already exist")]
        force: bool,
    },
    #[command(about = "Export the presented image")]
    Screenshot {
        capture: PathBuf,
        #[arg(long, help = "Destination file; .png and .exr are supported")]
        out: PathBuf,
        #[arg(long, help = "Overwrite destination files that already exist")]
        force: bool,
    },
    #[command(about = "Replay the captured frame on a Vulkan device")]
    Replay {
        capture: PathBuf,
        #[arg(
            long,
            help = "Write the replayed presented image to .png, .exr or .raw"
        )]
        out: Option<PathBuf>,
        #[arg(long, help = "Overwrite destination files that already exist")]
        force: bool,
        #[arg(long, help = "Do not compare the replayed image with the capture")]
        skip_compare: bool,
        #[arg(long, help = "Enable the Vulkan validation layer during replay")]
        validate: bool,
        #[arg(
            long,
            help = "Replay only up to this event and read back the image it targets"
        )]
        event: Option<u32>,
        #[arg(
            long,
            help = "Image to read back; defaults to the presented image, or the event target"
        )]
        image: Option<u32>,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "List shader modules")]
    Shaders {
        capture: PathBuf,
        #[arg(long, help = "Write SPIR-V modules into this directory")]
        dump: Option<PathBuf>,
        #[arg(long, help = "Write spir-v assembly into this directory")]
        disassemble: Option<PathBuf>,
        #[arg(long, help = "Overwrite destination files that already exist")]
        force: bool,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "List pipelines")]
    Pipelines {
        capture: PathBuf,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "List queue submissions and presents")]
    Submissions {
        capture: PathBuf,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "Verify a capture file")]
    Validate {
        capture: PathBuf,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "Decode GPU queries captured in the frame")]
    Timing {
        capture: PathBuf,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "Compare two captures")]
    Diff {
        left: PathBuf,
        right: PathBuf,
        #[arg(long, help = "Emit machine readable json")]
        json: bool,
    },
    #[command(about = "Inspect the capture layer installation")]
    Layer {
        #[command(subcommand)]
        command: LayerCommand,
    },
}

#[derive(Subcommand)]
enum LayerCommand {
    #[command(about = "Print the resolved capture layer library")]
    Path,
    #[command(about = "Write a Vulkan layer manifest for the capture layer")]
    Manifest {
        #[arg(long, help = "Directory that receives the manifest")]
        output: PathBuf,
    },
}

pub fn run() -> Result<(), Error> {
    let arguments = Arguments::parse();
    let output = match arguments.command {
        Command::Capture {
            out,
            frame,
            timeout,
            exit_after_capture,
            program,
        } => {
            let outcome = capture::run(capture::CaptureArgs {
                out,
                frame,
                timeout,
                exit_after_capture,
                program,
            })?;
            format!("capture written to {}\n", outcome.path.display())
        }
        Command::Summary { capture, json } => {
            let data = Capture::load_metadata(&capture)?;
            let frame = Frame::build(&data)?;
            report::issues(&frame);
            if json {
                json::encode(&json::summary(&data, &capture, &frame))?
            } else {
                report::summary(&data, &capture, &frame)
            }
        }
        Command::Events {
            capture,
            draws,
            limit,
            json,
        } => {
            let data = Capture::load_metadata(&capture)?;
            let frame = Frame::build(&data)?;
            report::issues(&frame);
            if json {
                json::encode(&json::events(&data, &frame, draws, limit))?
            } else {
                report::events(&data, &frame, draws, limit)
            }
        }
        Command::Calls { capture, json } => {
            let data = Capture::load_metadata(&capture)?;
            if json {
                json::encode(&calls::json(&data))?
            } else {
                calls::text(&data)
            }
        }
        Command::Draw {
            capture,
            event,
            json,
        } => {
            let data = Capture::load_metadata(&capture)?;
            let frame = Frame::build(&data)?;
            report::issues(&frame);
            if json {
                let encoded = json::event(&data, &frame, event).ok_or(Error::MissingEvent {
                    path: capture,
                    event,
                })?;
                json::encode(&encoded)?
            } else {
                report::event(&data, &frame, event).ok_or(Error::MissingEvent {
                    path: capture,
                    event,
                })?
            }
        }
        Command::Resources {
            capture,
            kind,
            used_by,
            json,
        } => {
            let data = if used_by.is_some() {
                Capture::load_metadata(&capture)?
            } else {
                Capture::load_catalog(&capture)?
            };
            let filter = match used_by {
                Some(event) => {
                    let frame = Frame::build(&data)?;
                    report::issues(&frame);
                    let edges = frame
                        .events
                        .iter()
                        .find(|candidate| candidate.id.raw() == event)
                        .map(|entry| entry.edges.clone())
                        .ok_or(Error::MissingEvent {
                            path: capture.clone(),
                            event,
                        })?;
                    Some(
                        edges
                            .into_iter()
                            .map(|edge| edge.resource)
                            .collect::<BTreeSet<_>>(),
                    )
                }
                None => None,
            };
            if json {
                json::encode(&json::resources(&data, kind.as_deref(), filter.as_ref()))?
            } else {
                report::resources(&data, kind.as_deref(), filter.as_ref())
            }
        }
        Command::Usage {
            capture,
            resource,
            json,
        } => {
            let data = Capture::load_metadata(&capture)?;
            let frame = Frame::build(&data)?;
            report::issues(&frame);
            let target = lampas_core::ObjectId::from_raw(resource);
            if data.objects.get(target).is_none() {
                return Err(Error::MissingResource {
                    path: capture,
                    resource,
                });
            }
            if json {
                json::encode(&json::usage(&data, &frame, target))?
            } else {
                report::usage(&data, &frame, target)
            }
        }
        Command::Content {
            capture,
            id,
            stage,
            mip,
            layer,
            aspect,
            dir,
            slice,
            out,
            force,
        } => {
            let data = Capture::load_content_of(&capture, |metadata| {
                content::target(metadata, &capture, id).unwrap_or(ObjectId::NONE)
            })?;
            let target = if id.is_none() {
                data.presented_image()
                    .ok_or_else(|| Error::NoPresentedImage(capture.clone()))?
            } else {
                content::target(&data, &capture, id)?
            };
            if let Some(directory) = dir {
                let exported = content::export_all(
                    &data,
                    &capture,
                    Some(target.raw()),
                    stage.into(),
                    aspect.map(Into::into),
                    slice,
                    &directory,
                    force,
                )?;
                format!(
                    "wrote {} files ({} bytes) to {}\n",
                    exported.files.len(),
                    exported.bytes,
                    directory.display()
                )
            } else {
                let out = out.ok_or(Error::MissingDestination)?;
                let exported = content::export(
                    &data,
                    &capture,
                    Some(target.raw()),
                    stage.into(),
                    content::Selection {
                        mip_level: mip,
                        array_layer: layer,
                        aspect: aspect.map(Into::into),
                        depth_slice: slice,
                    },
                    &out,
                    force,
                )?;
                format!(
                    "wrote {} bytes to {} ({})\n",
                    exported.bytes,
                    out.display(),
                    exported.format
                )
            }
        }
        Command::Screenshot {
            capture,
            out,
            force,
        } => {
            let data = Capture::load_content_of(&capture, |metadata| {
                metadata.presented_image().unwrap_or(ObjectId::NONE)
            })?;
            let exported = content::export_presented(&data, &capture, &out, force)?;
            format!(
                "wrote {} bytes to {} ({})\n",
                exported.bytes,
                out.display(),
                exported.format
            )
        }
        Command::Replay {
            capture,
            out,
            force,
            skip_compare,
            validate,
            event,
            image,
            json,
        } => {
            let mut data = Capture::load_metadata(&capture)?;
            let frame = Frame::build(&data)?;
            let boundary = match event {
                Some(event) => {
                    let entry = frame
                        .events
                        .iter()
                        .find(|candidate| candidate.id.raw() == event)
                        .ok_or(Error::MissingEvent {
                            path: capture.clone(),
                            event,
                        })?;
                    let resource = image
                        .map(lampas_core::ObjectId::from_raw)
                        .or_else(|| entry.targets.first().copied().or(entry.depth_target))
                        .filter(|id| !id.is_none());
                    Some(lampas_replay::Boundary {
                        event,
                        depth: entry.depth,
                        resource,
                    })
                }
                None => None,
            };
            let target = match event {
                Some(event) => image
                    .map(lampas_core::ObjectId::from_raw)
                    .or_else(|| boundary.and_then(|boundary| boundary.resource))
                    .ok_or(Error::MissingEventTarget { event })?,
                None => image
                    .map(lampas_core::ObjectId::from_raw)
                    .or_else(|| data.presented_image())
                    .ok_or_else(|| Error::NoPresentedImage(capture.clone()))?,
            };
            data.attach_content(&capture, |resource, stage| {
                stage == ContentStage::Start || resource == target
            })?;
            let report = lampas_replay::replay(
                &data,
                &lampas_replay::Options {
                    compare: !skip_compare,
                    validate,
                    boundary,
                    target: image.map(lampas_core::ObjectId::from_raw),
                },
            )?;
            if let Some(path) = out.as_ref() {
                content::write_image(
                    report.width,
                    report.height,
                    report.format,
                    report.aspect,
                    &report.pixels,
                    path,
                    force,
                )?;
            }
            if json {
                print!(
                    "{}",
                    json::encode(&json::replay(&report, &capture, out.as_deref()))?
                );
            } else {
                print!("{}", report::replay(&report, out.as_deref()));
            }
            if let Some(comparison) = &report.comparison
                && !comparison.identical
            {
                return Err(Error::ReplayMismatch {
                    differing: comparison.differing_bytes,
                    total: comparison.total_bytes,
                });
            }
            String::new()
        }
        Command::Shaders {
            capture,
            dump,
            disassemble,
            force,
            json,
        } => {
            let data = Capture::load_catalog(&capture)?;
            let mut text = String::new();
            if json {
                text.push_str(&json::encode(&json::shaders(&data))?);
            } else {
                text.push_str(&report::shaders(&data));
            }
            if let Some(directory) = dump {
                let written = report::dump_shaders(&data, &directory, force)?;
                eprintln!("wrote {written} SPIR-V modules to {}", directory.display());
            }
            if let Some(directory) = disassemble {
                let written = shader::disassemble_all(&data, &directory, force)?;
                eprintln!(
                    "wrote {written} SPIR-V assembly listings to {}",
                    directory.display()
                );
            }
            text
        }
        Command::Pipelines { capture, json } => {
            let data = Capture::load_catalog(&capture)?;
            if json {
                json::encode(&json::pipelines(&data))?
            } else {
                report::pipelines(&data)
            }
        }
        Command::Submissions { capture, json } => {
            let data = Capture::load_metadata(&capture)?;
            if json {
                json::encode(&json::submissions(&data))?
            } else {
                report::submissions(&data)
            }
        }
        Command::Validate { capture, json } => {
            let data = Capture::load_verified(&capture)?;
            let frame = Frame::build(&data);
            if let Ok(frame) = &frame {
                report::issues(frame);
            }
            let validation = report::Validation::of(&data, frame.as_ref().ok());
            if json {
                json::encode(&json::validate(&validation, &capture)?)?
            } else {
                report::validate(&validation, &capture)
            }
        }
        Command::Timing { capture, json } => {
            let data = Capture::load_metadata(&capture)?;
            let frame = Frame::build(&data)?;
            report::issues(&frame);
            if json {
                json::encode(&json::timing(&data, &frame))?
            } else {
                report::timing(&data, &frame)
            }
        }
        Command::Diff { left, right, json } => {
            let left_data = Capture::load_metadata(&left)?;
            let right_data = Capture::load_metadata(&right)?;
            let left_frame = Frame::build(&left_data)?;
            let right_frame = Frame::build(&right_data)?;
            report::issues(&left_frame);
            report::issues(&right_frame);
            let difference = report::difference(&left_data, &left_frame, &right_data, &right_frame);
            if json {
                json::encode(&json::diff(
                    &left_data,
                    &left,
                    &right_data,
                    &right,
                    &difference,
                ))?
            } else {
                report::diff(&left_data, &left, &right_data, &right, &difference)
            }
        }
        Command::Layer { command } => match command {
            LayerCommand::Path => {
                let executable = std::env::current_exe()?;
                let directory = executable
                    .parent()
                    .ok_or(Error::MissingExecutableDirectory)?;
                let library = lampas_vulkan::resolve_library(directory)?;
                format!("{}\n", library.display())
            }
            LayerCommand::Manifest { output } => {
                let executable = std::env::current_exe()?;
                let directory = executable
                    .parent()
                    .ok_or(Error::MissingExecutableDirectory)?;
                let library = lampas_vulkan::resolve_library(directory)?;
                let manifest = lampas_vulkan::write_manifest(&output, &library)?;
                format!("{}\n", manifest.display())
            }
        },
    };
    print!("{output}");
    Ok(())
}
