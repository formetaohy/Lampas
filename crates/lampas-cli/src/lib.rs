use std::collections::BTreeSet;
use std::ffi::OsString;
use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};
use lampas_frame::{Capture, Frame};
use lampas_model::vulkan::ContentStage;
use thiserror::Error;

pub mod calls;
pub mod capture;
pub mod content;
pub mod format;
pub mod report;
pub mod session;
pub mod shader;

#[derive(Debug, Error)]
pub enum Error {
    #[error("{0}")]
    Frame(#[from] lampas_frame::Error),
    #[error("{0}")]
    Geometry(#[from] lampas_frame::geometry::Error),
    #[error("{0}")]
    MeshGeometry(#[from] lampas_frame::meshgeom::Error),
    #[error("{0}")]
    Vulkan(#[from] lampas_capture::Error),
    #[error("{0}")]
    Replay(#[from] lampas_replay::Error),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("{0}")]
    Image(#[from] lampas_image::Error),
    #[error("{0}")]
    Capture(#[from] lampas_format::Error),
    #[error("no program; usage: lampas capture -- <program> [args...]")]
    MissingProgram,
    #[error("executable has no parent directory")]
    MissingExecutableDirectory,
    #[error("cannot start {program}: {source}")]
    Spawn {
        program: String,
        source: std::io::Error,
    },
    #[error("exists: {path}")]
    DestinationExists { path: PathBuf },
    #[error(
        "no capture {path} (frames {frames}, exit {exit_code:?}); the layer may not have loaded or the program presented fewer frames"
    )]
    NoCapture {
        path: PathBuf,
        exit_code: Option<i32>,
        frames: String,
    },
    #[error("resource {0} has no {1} content")]
    MissingContent(u32, lampas_model::vulkan::ContentStage),
    #[error("resource {0} content is incomplete")]
    IncompleteContent(u32),
    #[error("{path}: no extension; use .raw .png .exr")]
    MissingExtension { path: PathBuf },
    #[error("content needs --out or --dir")]
    MissingDestination,
    #[error("{path}: unsupported .{extension}; use .raw .png .exr")]
    UnsupportedExtension { path: PathBuf, extension: String },
    #[error("{0} has no presented image")]
    NoPresentedImage(PathBuf),
    #[error("resource {id} has no mip {mip} layer {layer}")]
    MissingSubresource { id: u32, mip: u32, layer: u32 },
    #[error("resource {id} mip {mip} layer {layer} has no {aspect} aspect")]
    MissingSubresourceAspect {
        id: u32,
        mip: u32,
        layer: u32,
        aspect: &'static str,
    },
    #[error("resource {id} has no {aspect} aspect")]
    MissingAspect { id: u32, aspect: &'static str },
    #[error("{path}: resource {id} has {slices} depth slices; use --dir, --slice or .raw")]
    MultiSlice { id: u32, slices: u32, path: PathBuf },
    #[error("a depth slice was requested but the content is not an image")]
    NotImage,
    #[error("a depth slice was requested but the image holds {depth} of them")]
    NotVolumetric { depth: u32 },
    #[error("shader {id}: {source}")]
    Shader {
        id: u32,
        source: lampas_shader::Error,
    },
    #[error("{path} has no event {event}")]
    MissingEvent { path: PathBuf, event: u32 },
    #[error("{path} has no frame {frame}")]
    MissingFrame { path: PathBuf, frame: u32 },
    #[error("{path} carries no frame")]
    NoFrames { path: PathBuf },
    #[error("event {event} has no target; pass --image")]
    MissingEventTarget { event: u32 },
    #[error("{path} has no resource {resource}")]
    MissingResource { path: PathBuf, resource: u32 },
    #[error("replay raised {count} Vulkan validation error(s)")]
    ReplayValidation { count: usize },
    #[error("replay differs in {differing}/{total} bytes")]
    ReplayMismatch { differing: u64, total: u64 },
    #[error("replay could not read {bytes} byte(s), so equality is unproven")]
    ReplayUnreadable { bytes: u64 },
    #[error(
        "replay compared {spans} span(s) of {resources} resource(s) whose ordering the capture cannot prove, so equality is unproven"
    )]
    ReplayUnproven { spans: usize, resources: usize },
    #[error(
        "replay could not compare {resources} captured resource(s) holding {bytes} byte(s), so equality is unproven"
    )]
    ReplayUncovered { resources: usize, bytes: u64 },
    #[error(
        "the frame uses {resources} resource(s) the capture holds no content for, so equality is unproven"
    )]
    ReplayUncaptured { resources: usize },
    #[error("replay never compared {bytes} captured byte(s), so equality is unproven")]
    ReplayUnverified { bytes: u64 },
    #[error("the capture holds no byte whose value Vulkan defines, so replay compared nothing")]
    ReplayNoBytes,
    #[error("replay reproduced {count} captured query value(s) differently")]
    QueryMismatch { count: usize },
    #[error("the captures differ")]
    CapturesDiffer,
    #[error("{0}")]
    Minimize(lampas_minimize::oracle::Error),
}

impl Error {
    pub const fn exit_code(&self) -> i32 {
        match self {
            Self::ReplayMismatch { .. }
            | Self::ReplayUnproven { .. }
            | Self::ReplayUncovered { .. }
            | Self::ReplayUncaptured { .. }
            | Self::ReplayUnverified { .. }
            | Self::ReplayNoBytes
            | Self::ReplayUnreadable { .. }
            | Self::QueryMismatch { .. }
            | Self::CapturesDiffer => 3,
            _ => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ContentStageArg {
    Start,
    End,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum PropertyArg {
    Differs,
    Fails,
    Identical,
    Validation,
}

impl From<PropertyArg> for lampas_minimize::Property {
    fn from(value: PropertyArg) -> Self {
        match value {
            PropertyArg::Differs => Self::Differs,
            PropertyArg::Fails => Self::Fails,
            PropertyArg::Identical => Self::Identical,
            PropertyArg::Validation => Self::Validation,
        }
    }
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
    Plane0,
    Plane1,
    Plane2,
    /// Recombine every plane of a multi-planar image into RGB.
    Planes,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum ImageAspectArg {
    Color,
    Depth,
    Stencil,
    Plane0,
    Plane1,
    Plane2,
}

impl From<ImageAspectArg> for lampas_image::ImageAspect {
    fn from(value: ImageAspectArg) -> Self {
        match value {
            ImageAspectArg::Color => Self::Color,
            ImageAspectArg::Depth => Self::Depth,
            ImageAspectArg::Stencil => Self::Stencil,
            ImageAspectArg::Plane0 => Self::Plane0,
            ImageAspectArg::Plane1 => Self::Plane1,
            ImageAspectArg::Plane2 => Self::Plane2,
        }
    }
}

impl From<AspectArg> for content::AspectChoice {
    fn from(value: AspectArg) -> Self {
        match value {
            AspectArg::Color => Self::Aspect(lampas_image::ImageAspect::Color),
            AspectArg::Depth => Self::Aspect(lampas_image::ImageAspect::Depth),
            AspectArg::Stencil => Self::Aspect(lampas_image::ImageAspect::Stencil),
            AspectArg::Plane0 => Self::Aspect(lampas_image::ImageAspect::Plane0),
            AspectArg::Plane1 => Self::Aspect(lampas_image::ImageAspect::Plane1),
            AspectArg::Plane2 => Self::Aspect(lampas_image::ImageAspect::Plane2),
            AspectArg::Planes => Self::Recombined,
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
    #[command(about = "Capture frames from a program")]
    Capture {
        #[arg(long, help = "Capture file to write")]
        out: Option<PathBuf>,
        #[arg(
            long,
            default_value = "1",
            help = "Frame index or inclusive range to capture (1-based), such as 3 or 3..5"
        )]
        frames: String,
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
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "List frame events")]
    Events {
        capture: PathBuf,
        #[arg(long, help = "Only list draw and dispatch calls")]
        draws: bool,
        #[arg(long, help = "Stop after this many events")]
        limit: Option<usize>,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "List the API calls a frame submitted")]
    Calls {
        capture: PathBuf,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "Show the full state of one frame event")]
    Draw {
        capture: PathBuf,
        #[arg(help = "Event id from the events listing")]
        event: u32,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "List captured resources")]
    Resources {
        capture: PathBuf,
        #[arg(long, help = "Filter by resource kind")]
        kind: Option<String>,
        #[arg(long, help = "Only list resources read or written by this event")]
        used_by: Option<u32>,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "Show which events read or write a resource")]
    Usage {
        capture: PathBuf,
        #[arg(help = "Resource id from the resources listing")]
        resource: u32,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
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
            default_value_t = 0,
            help = "Sample index of a multisampled image to export",
            conflicts_with = "dir"
        )]
        sample: u32,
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
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "Export the presented image")]
    Screenshot {
        capture: PathBuf,
        #[arg(long, help = "Destination file; .png and .exr are supported")]
        out: PathBuf,
        #[arg(long, help = "Overwrite destination files that already exist")]
        force: bool,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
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
        #[arg(
            long,
            help = "Frame index to replay; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "Measure per-event GPU time by replaying the frame")]
    Profile {
        capture: PathBuf,
        #[arg(long, help = "Enable the Vulkan validation layer during replay")]
        validate: bool,
        #[arg(
            long,
            help = "Frame index to profile; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "Decode the indices and vertices one draw consumed")]
    Geometry {
        capture: PathBuf,
        #[arg(help = "Event id of the draw from the events listing")]
        event: u32,
        #[arg(long, help = "Enable the Vulkan validation layer during replay")]
        validate: bool,
        #[arg(long, default_value_t = 0, help = "Instance of the draw to decode")]
        instance: u32,
        #[arg(
            long,
            help = "Sub-draw of an indirect call to decode; defaults to listing every draw of the call"
        )]
        sub: Option<u32>,
        #[arg(long, default_value_t = 0, help = "First vertex or index to print")]
        first: u32,
        #[arg(
            long,
            help = "How many vertices or indices to print; defaults to every consumed one"
        )]
        count: Option<u32>,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "Trace every event that wrote one pixel")]
    History {
        capture: PathBuf,
        #[arg(long, default_value_t = 0, help = "Pixel x coordinate")]
        x: u32,
        #[arg(long, default_value_t = 0, help = "Pixel y coordinate")]
        y: u32,
        #[arg(long, help = "Image to trace; defaults to the presented image")]
        id: Option<u32>,
        #[arg(
            long,
            value_enum,
            default_value = "color",
            help = "Image aspect to trace"
        )]
        aspect: ImageAspectArg,
        #[arg(long, default_value_t = 0, help = "Mip level of the pixel")]
        mip: u32,
        #[arg(long, default_value_t = 0, help = "Array layer of the pixel")]
        layer: u32,
        #[arg(
            long,
            default_value_t = 64,
            help = "Stop after this many candidate writers"
        )]
        events: usize,
        #[arg(long, help = "Enable the Vulkan validation layer during replay")]
        validate: bool,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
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
    },
    #[command(about = "List pipelines")]
    Pipelines { capture: PathBuf },
    #[command(about = "List queue submissions and presents")]
    Submissions {
        capture: PathBuf,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "Verify a capture file")]
    Validate { capture: PathBuf },
    #[command(about = "Decode GPU queries captured in the frame")]
    Timing {
        capture: PathBuf,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "Shrink a capture to the smallest frame that still satisfies an oracle")]
    Minimize {
        capture: PathBuf,
        #[arg(long, help = "Destination of the minimized capture")]
        out: PathBuf,
        #[arg(
            long,
            value_enum,
            default_value_t = PropertyArg::Fails,
            help = "Property the minimized capture must preserve"
        )]
        property: PropertyArg,
        #[arg(
            long,
            num_args = 1..,
            allow_hyphen_values = true,
            help = "Run a custom oracle instead, as the last arguments; {capture} expands to the candidate path, exit code 0 means the property holds"
        )]
        oracle: Vec<String>,
        #[arg(
            long,
            help = "Frame index the capture minimizes down to; defaults to the last captured frame"
        )]
        frame: Option<u32>,
        #[arg(
            long,
            conflicts_with = "no_validate",
            help = "Drive the replay oracle with the Vulkan validation layer active; this is the default"
        )]
        validate: bool,
        #[arg(
            long,
            help = "Disable the Vulkan validation layer in the replay oracle"
        )]
        no_validate: bool,
    },
    #[command(about = "Compare two captures")]
    Diff {
        left: PathBuf,
        right: PathBuf,
        #[arg(long, help = "Compare captured resource content byte by byte as well")]
        content: bool,
        #[arg(
            long,
            default_value_t = 16,
            help = "Keep at most this many divergences per report category"
        )]
        limit: usize,
        #[arg(long, help = "Exit with code 3 when the captures differ")]
        fail_on_difference: bool,
        #[arg(
            long,
            help = "Frame index to inspect; defaults to the last captured frame"
        )]
        frame: Option<u32>,
    },
    #[command(about = "Inspect the capture layer installation")]
    Layer {
        #[command(subcommand)]
        command: LayerCommand,
    },
    #[command(
        about = "Serve capture commands over stdin with a persistent cache; each line is one command whose output ends with an '@@lampas end <code>' sentinel"
    )]
    Session,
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

fn select_frame(data: &Capture, path: &std::path::Path, frame: Option<u32>) -> Result<u32, Error> {
    data.selected_frame(frame).ok_or_else(|| match frame {
        Some(frame) => Error::MissingFrame {
            path: path.to_path_buf(),
            frame,
        },
        None => Error::NoFrames {
            path: path.to_path_buf(),
        },
    })
}

pub fn run() -> Result<(), Error> {
    let arguments = Arguments::parse();
    if matches!(arguments.command, Command::Session) {
        session::run();
    }
    let mut session = session::Session::default();
    let output = execute(arguments.command, &mut session)?;
    print!("{output}");
    Ok(())
}

pub(crate) fn execute(command: Command, session: &mut session::Session) -> Result<String, Error> {
    let output = match command {
        Command::Capture {
            out,
            frames,
            timeout,
            exit_after_capture,
            program,
        } => {
            let outcome = capture::run(capture::CaptureArgs {
                out,
                frames,
                timeout,
                exit_after_capture,
                program,
            })?;
            format!("capture {}\n", outcome.path.display())
        }
        Command::Summary { capture, frame } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let frame = session.frame(&capture, index)?;
            let data = entry.borrow();
            report::issues(&frame);
            report::summary(&data, &capture, &frame)
        }
        Command::Events {
            capture,
            draws,
            limit,
            frame,
        } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let frame = session.frame(&capture, index)?;
            let data = entry.borrow();
            report::issues(&frame);
            report::events(&data, &frame, draws, limit)
        }
        Command::Calls { capture, frame } => {
            let entry = session.load(&capture)?;
            let data = entry.borrow();
            let index = select_frame(&data, &capture, frame)?;
            calls::text(&data, index)?
        }
        Command::Draw {
            capture,
            event,
            frame,
        } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let frame = session.frame(&capture, index)?;
            let data = entry.borrow();
            report::issues(&frame);
            report::event(&data, &frame, event).ok_or(Error::MissingEvent {
                path: capture,
                event,
            })?
        }
        Command::Resources {
            capture,
            kind,
            used_by,
            frame,
        } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let filter = match used_by {
                Some(event) => {
                    let frame = session.frame(&capture, index)?;
                    report::issues(&frame);
                    let entry = frame
                        .events
                        .iter()
                        .find(|candidate| candidate.id.raw() == event)
                        .ok_or(Error::MissingEvent {
                            path: capture.clone(),
                            event,
                        })?;
                    Some(
                        entry
                            .edges
                            .iter()
                            .map(|edge| edge.resource)
                            .chain(entry.syncs.iter().map(|point| point.resource))
                            .collect::<BTreeSet<_>>(),
                    )
                }
                None => None,
            };
            let data = entry.borrow();
            report::resources(&data, index, kind.as_deref(), filter.as_ref())
        }
        Command::Usage {
            capture,
            resource,
            frame,
        } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let frame = session.frame(&capture, index)?;
            let data = entry.borrow();
            report::issues(&frame);
            let target = lampas_core::ObjectId::from_raw(resource);
            if data.objects.get(target).is_none() {
                return Err(Error::MissingResource {
                    path: capture,
                    resource,
                });
            }
            report::usage(&data, &frame, target)
        }
        Command::Content {
            capture,
            id,
            stage,
            mip,
            layer,
            sample,
            aspect,
            dir,
            slice,
            out,
            force,
            frame,
        } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let mut data = entry.borrow_mut();
            let target = content::target(&data, &capture, index, id)?;
            data.attach_content(&capture, |frame, candidate, _stage| {
                frame == index && candidate == target
            })?;
            if let Some(directory) = dir {
                let exported = content::export_all(
                    &data,
                    &capture,
                    index,
                    Some(target.raw()),
                    stage.into(),
                    aspect.map(Into::into),
                    slice,
                    &directory,
                    force,
                )?;
                format!(
                    "wrote {} files={} size={}\n",
                    directory.display(),
                    exported.files.len(),
                    format::bytes(exported.bytes)
                )
            } else {
                let out = out.ok_or(Error::MissingDestination)?;
                let exported = content::export(
                    &data,
                    &capture,
                    index,
                    Some(target.raw()),
                    stage.into(),
                    content::Selection {
                        mip_level: mip,
                        array_layer: layer,
                        sample,
                        aspect: aspect.map(Into::into),
                        depth_slice: slice,
                    },
                    &out,
                    force,
                )?;
                format!(
                    "wrote {} {} {}\n",
                    out.display(),
                    format::bytes(exported.bytes),
                    exported.format
                )
            }
        }
        Command::Screenshot {
            capture,
            out,
            force,
            frame,
        } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let mut data = entry.borrow_mut();
            let target = data
                .presented_image(index)
                .ok_or_else(|| Error::NoPresentedImage(capture.clone()))?;
            data.attach_content(&capture, |frame, candidate, _stage| {
                frame == index && candidate == target
            })?;
            let exported = content::export_presented(&data, &capture, index, &out, force)?;
            format!(
                "wrote {} {} {}\n",
                out.display(),
                format::bytes(exported.bytes),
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
            frame: frame_index,
        } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame_index)?;
            let frame = session.frame(&capture, index)?;
            let mut data = entry.borrow_mut();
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
                        probe: None,
                    })
                }
                None => None,
            };
            let readback = match image
                .map(lampas_core::ObjectId::from_raw)
                .or_else(|| boundary.and_then(|boundary| boundary.resource))
                .or_else(|| data.presented_image(index))
            {
                Some(target) => target,
                None => match event {
                    Some(event) => return Err(Error::MissingEventTarget { event }),
                    None => return Err(Error::NoPresentedImage(capture.clone())),
                },
            };
            let plans: Vec<lampas_replay::DevicePlan> = (0..data.devices.len())
                .map(|device_index| lampas_replay::DevicePlan::of(&data, device_index))
                .collect::<Result<_, _>>()?;
            let options = lampas_replay::Options {
                compare: !skip_compare,
                validate,
                profile: false,
                boundary,
                target: Some(readback),
                frame: Some(index),
                variant: None,
            };
            let federation =
                std::thread::scope(|scope| -> Result<lampas_replay::Federation, Error> {
                    let plans_ref = &plans;
                    let federation_thread = scope.spawn(|| {
                        lampas_replay::Federation::create_planned(plans_ref, validate, false)
                    });
                    let attach_result = data.attach_content(&capture, |frame, id, stage| {
                        frame == index
                            && match stage {
                                ContentStage::Start => true,
                                ContentStage::End => !skip_compare || id == readback,
                            }
                    });
                    let federation_result = federation_thread
                        .join()
                        .expect("lampas federation creation thread must not panic");
                    attach_result?;
                    Ok(federation_result?)
                })?;
            let report = lampas_replay::replay_with_federation(&data, &options, federation)?;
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
            print!("{}", report::replay(&report, &data, out.as_deref()));
            if let Some(validation) = &report.validation {
                let count = validation
                    .messages
                    .iter()
                    .filter(|message| message.starts_with("error"))
                    .count();
                if count > 0 {
                    return Err(Error::ReplayValidation { count });
                }
            }
            if let Some(comparison) = &report.comparison
                && !comparison.proven
            {
                if comparison.differing_bytes > 0 {
                    return Err(Error::ReplayMismatch {
                        differing: comparison.differing_bytes,
                        total: comparison.total_bytes,
                    });
                }
                if comparison.unreadable_bytes > 0 {
                    return Err(Error::ReplayUnreadable {
                        bytes: comparison.unreadable_bytes,
                    });
                }
                if !comparison.unordered.is_empty() {
                    return Err(Error::ReplayUnproven {
                        spans: comparison.unordered.len(),
                        resources: comparison
                            .unordered
                            .iter()
                            .map(|span| span.resource)
                            .collect::<BTreeSet<_>>()
                            .len(),
                    });
                }
                if comparison.uncovered_resources > 0 {
                    return Err(Error::ReplayUncovered {
                        resources: comparison.uncovered_resources,
                        bytes: comparison.uncovered_bytes,
                    });
                }
                if comparison.uncaptured_resources > 0 {
                    return Err(Error::ReplayUncaptured {
                        resources: comparison.uncaptured_resources,
                    });
                }
                if comparison.total_bytes == 0 {
                    return Err(Error::ReplayNoBytes);
                }
                return Err(Error::ReplayUnverified {
                    bytes: comparison
                        .unverified_bytes
                        .saturating_add(comparison.unproven_bytes),
                });
            }
            if report.queries.mismatched > 0 {
                return Err(Error::QueryMismatch {
                    count: report.queries.mismatched,
                });
            }
            String::new()
        }
        Command::Profile {
            capture,
            validate,
            frame,
        } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let mut data = entry.borrow_mut();
            data.attach_content(&capture, |frame, _, stage| {
                frame == index && stage == ContentStage::Start
            })?;
            let (profile, messages) = lampas_replay::profile_frame(
                &data,
                &lampas_replay::Options {
                    compare: false,
                    validate,
                    profile: true,
                    boundary: None,
                    target: None,
                    frame: Some(index),
                    variant: None,
                },
            )?;
            let mut out = report::profile(&profile);
            if validate {
                let errors = messages
                    .iter()
                    .filter(|message| message.starts_with("error"))
                    .count();
                out.push_str(&format!("validate active messages={}\n", messages.len()));
                for message in &messages {
                    out.push_str(&format!("v {}\n", format::quote(message)));
                }
                if errors > 0 {
                    print!("{out}");
                    return Err(Error::ReplayValidation { count: errors });
                }
            }
            out
        }
        Command::Geometry {
            capture,
            event,
            validate,
            instance,
            sub,
            first,
            count,
            frame,
        } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let model = session.frame(&capture, index)?;
            let mut data = entry.borrow_mut();
            let draw = model
                .events
                .iter()
                .find(|candidate| candidate.id.raw() == event)
                .ok_or_else(|| Error::MissingEvent {
                    path: capture.clone(),
                    event,
                })?;
            if let Some(text) =
                mesh_geometry_text(&mut data, &capture, &model, event, index, validate, sub)?
            {
                text
            } else {
                let plan = lampas_frame::geometry::Plan::of(&data, &model, event)?;
                data.attach_content(&capture, |frame, _, stage| {
                    frame == index && stage == ContentStage::Start
                })?;
                let ranges: Vec<lampas_replay::BufferRange> = plan
                    .ranges()
                    .iter()
                    .map(|range| lampas_replay::BufferRange {
                        buffer: range.buffer,
                        offset: range.offset,
                        size: range.size,
                    })
                    .collect();
                let reads = lampas_replay::read_buffers(
                    &data,
                    &lampas_replay::Options {
                        compare: false,
                        validate,
                        profile: false,
                        boundary: Some(lampas_replay::Boundary {
                            event,
                            depth: draw.depth,
                            resource: None,
                            probe: None,
                        }),
                        target: None,
                        frame: Some(index),
                        variant: None,
                    },
                    &ranges,
                )?;
                let contents = reads
                    .into_iter()
                    .map(|read| (read.buffer, read.data))
                    .collect();
                let list = plan.draws(&contents)?;
                let mut text = String::new();
                match sub {
                    Some(sub) => {
                        let geometry = plan.decode(
                            &contents,
                            lampas_frame::geometry::Selection {
                                instance,
                                sub,
                                first,
                                count,
                            },
                        )?;
                        text.push_str(&report::geometry(&geometry));
                    }
                    None if list.draws.len() == 1 => {
                        let geometry = plan.decode(
                            &contents,
                            lampas_frame::geometry::Selection {
                                instance,
                                sub: 0,
                                first,
                                count,
                            },
                        )?;
                        text.push_str(&report::geometry(&geometry));
                    }
                    None => {
                        text.push_str(&report::geometry_draws(&list));
                        if let Some(count) = count {
                            for sub in 0..list.draws.len() as u32 {
                                let geometry = plan.decode(
                                    &contents,
                                    lampas_frame::geometry::Selection {
                                        instance,
                                        sub,
                                        first,
                                        count: Some(count),
                                    },
                                )?;
                                text.push_str(&report::geometry(&geometry));
                            }
                        }
                    }
                }
                text
            }
        }
        Command::History {
            capture,
            x,
            y,
            id,
            aspect,
            mip,
            layer,
            events,
            validate,
            frame,
        } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let mut data = entry.borrow_mut();
            let image = match id {
                Some(id) => lampas_core::ObjectId::from_raw(id),
                None => data
                    .presented_image(index)
                    .ok_or_else(|| Error::NoPresentedImage(capture.clone()))?,
            };
            if data.objects.get(image).is_none() {
                return Err(Error::MissingResource {
                    path: capture,
                    resource: image.raw(),
                });
            }
            data.attach_content(&capture, |candidate, _, stage| {
                candidate == index && stage == ContentStage::Start
            })?;
            let history = lampas_replay::history::history(
                &data,
                lampas_replay::history::Args {
                    request: lampas_frame::history::Request {
                        image,
                        x,
                        y,
                        mip_level: mip,
                        array_layer: layer,
                        aspect: aspect.into(),
                    },
                    frame: index,
                    limit: events.max(1),
                    validate,
                },
            )?;
            report::history(&history)
        }
        Command::Shaders {
            capture,
            dump,
            disassemble,
            force,
        } => {
            let entry = session.load(&capture)?;
            let data = entry.borrow();
            let text = report::shaders(&data);
            if let Some(directory) = dump {
                let written = report::dump_shaders(&data, &directory, force)?;
                eprintln!("spirv {} files={written}", directory.display());
            }
            if let Some(directory) = disassemble {
                let written = shader::disassemble_all(&data, &directory, force)?;
                eprintln!("spvasm {} files={written}", directory.display());
            }
            text
        }
        Command::Pipelines { capture } => {
            let entry = session.load(&capture)?;
            let data = entry.borrow();
            report::pipelines(&data)
        }
        Command::Submissions { capture, frame } => {
            let entry = session.load(&capture)?;
            let data = entry.borrow();
            let index = select_frame(&data, &capture, frame)?;
            report::submissions(&data, index)
        }
        Command::Validate { capture } => {
            let data = Capture::load_verified(&capture)?;
            let frame = data
                .frame_index()
                .and_then(|index| Frame::build(&data, index).ok());
            if let Some(frame) = &frame {
                report::issues(frame);
            }
            let validation = report::Validation::of(&data, frame.as_ref());
            report::validate(&validation, &capture)
        }
        Command::Timing { capture, frame } => {
            let entry = session.load(&capture)?;
            let index = select_frame(&entry.borrow(), &capture, frame)?;
            let frame = session.frame(&capture, index)?;
            let data = entry.borrow();
            report::issues(&frame);
            report::timing(&data, &frame)
        }
        Command::Minimize {
            capture,
            out,
            property,
            oracle,
            frame,
            no_validate,
            ..
        } => {
            let plan =
                lampas_minimize::CapturePlan::load(&capture, frame).map_err(Error::Minimize)?;
            let kind = if oracle.is_empty() {
                lampas_minimize::OracleKind::Replay {
                    property: property.into(),
                    lampas: lampas_minimize::lampas_executable().map_err(Error::Minimize)?,
                    validate: !no_validate,
                    frame,
                }
            } else {
                let mut arguments = oracle;
                let program = arguments.remove(0);
                lampas_minimize::OracleKind::Shell { program, arguments }
            };
            let mut tester = lampas_minimize::ProcessOracle::new(kind);
            let outcome = lampas_minimize::minimize(&plan, &capture, &out, &mut tester)
                .map_err(Error::Minimize)?;
            report::minimize(&outcome, tester.notes())
        }
        Command::Diff {
            left,
            right,
            content,
            limit,
            fail_on_difference,
            frame,
        } => {
            let left_entry = session.load(&left)?;
            let left_index = select_frame(&left_entry.borrow(), &left, frame)?;
            let left_frame = session.frame(&left, left_index)?;
            if content {
                left_entry
                    .borrow_mut()
                    .attach_content(&left, |candidate, _, _| candidate == left_index)?;
            }
            let right_entry = session.load(&right)?;
            let right_index = select_frame(&right_entry.borrow(), &right, frame)?;
            let right_frame = session.frame(&right, right_index)?;
            if content {
                right_entry
                    .borrow_mut()
                    .attach_content(&right, |candidate, _, _| candidate == right_index)?;
            }
            report::issues(&left_frame);
            report::issues(&right_frame);
            let same_file = session::Session::key(&left) == session::Session::key(&right);
            let limits = lampas_frame::digest::Limits {
                divergences: limit.max(1),
            };
            let difference = if same_file {
                let data = left_entry.borrow();
                let left_digest = lampas_frame::digest::FrameDigest::build(&data, &left_frame);
                let right_digest = lampas_frame::digest::FrameDigest::build(&data, &right_frame);
                lampas_frame::digest::compare(&left_digest, &right_digest, &data, &data, limits)
            } else {
                let left_data = left_entry.borrow();
                let right_data = right_entry.borrow();
                let left_digest = lampas_frame::digest::FrameDigest::build(&left_data, &left_frame);
                let right_digest =
                    lampas_frame::digest::FrameDigest::build(&right_data, &right_frame);
                lampas_frame::digest::compare(
                    &left_digest,
                    &right_digest,
                    &left_data,
                    &right_data,
                    limits,
                )
            };
            let text = report::diff(&left, &right, &difference);
            if fail_on_difference && !difference.identical {
                print!("{text}");
                return Err(Error::CapturesDiffer);
            }
            text
        }
        Command::Layer { command } => match command {
            LayerCommand::Path => {
                let executable = std::env::current_exe()?;
                let directory = executable
                    .parent()
                    .ok_or(Error::MissingExecutableDirectory)?;
                let library = lampas_capture::resolve_library(directory)?;
                format!("{}\n", library.display())
            }
            LayerCommand::Manifest { output } => {
                let executable = std::env::current_exe()?;
                let directory = executable
                    .parent()
                    .ok_or(Error::MissingExecutableDirectory)?;
                let library = lampas_capture::resolve_library(directory)?;
                let manifest = lampas_capture::write_manifest(&output, &library)?;
                format!("{}\n", manifest.display())
            }
        },
        Command::Session => unreachable!("lampas session dispatches before execute"),
    };
    Ok(output)
}

fn mesh_geometry_text(
    data: &mut Capture,
    capture: &std::path::Path,
    model: &Frame,
    event: u32,
    index: u32,
    validate: bool,
    sub: Option<u32>,
) -> Result<Option<String>, Error> {
    let Ok(shape) = lampas_frame::meshgeom::MeshShape::of(data, model, event) else {
        return Ok(None);
    };
    data.attach_content(capture, |frame_id, _, stage| {
        frame_id == index && stage == ContentStage::Start
    })?;
    let contents = mesh_indirect_contents(data, index, event);
    let draws = lampas_replay::mesh::mesh_draws(data, index, event, &contents)?;
    let chosen = sub.unwrap_or(0);
    if chosen as usize >= draws.len() {
        return Err(lampas_frame::meshgeom::Error::SubDrawOutOfRange {
            event,
            count: draws.len() as u32,
        }
        .into());
    }
    let mesh_draw = &draws[chosen as usize];
    let slots = mesh_draw.meshlets();
    let patch = mesh_indirect_patch(data, index, event, chosen, shape)?;
    let entry = model
        .events
        .iter()
        .find(|candidate| candidate.id.raw() == event)
        .ok_or_else(|| Error::MissingEvent {
            path: capture.to_path_buf(),
            event,
        })?;
    let extraction = lampas_replay::mesh::extract(
        data,
        event,
        entry.depth,
        index,
        validate,
        slots,
        patch.as_ref(),
    )?;
    let mesh_output = extraction
        .mesh_output
        .as_ref()
        .ok_or(lampas_frame::meshgeom::Error::NotMesh(event))?;
    let mut geometry =
        lampas_frame::meshgeom::decode_mesh(mesh_output, &extraction.bytes, extraction.meshlets)?;
    geometry.event = event;
    Ok(Some(report::mesh_geometry(&geometry)))
}

fn mesh_indirect_contents(
    capture: &Capture,
    frame: u32,
    event: u32,
) -> std::collections::BTreeMap<lampas_core::ObjectId, Vec<u8>> {
    use lampas_frame::DrawCall;
    let mut contents = std::collections::BTreeMap::new();
    let Ok(model) = Frame::build(capture, frame) else {
        return contents;
    };
    let Some(entry) = model
        .events
        .iter()
        .find(|candidate| candidate.id.raw() == event)
    else {
        return contents;
    };
    let mut buffers = Vec::new();
    match entry.draw.clone() {
        Some(DrawCall::MeshTasksIndirect { buffer, .. }) => buffers.push(buffer),
        Some(DrawCall::MeshTasksIndirectCount {
            buffer,
            count_buffer,
            ..
        }) => {
            buffers.push(buffer);
            buffers.push(count_buffer);
        }
        _ => {}
    }
    for buffer in buffers {
        if let Some(content) = capture.resource_content(frame, buffer)
            && let Some(snapshot) = content.start.as_ref()
            && let lampas_model::vulkan::Content::Buffer { data, .. } = &snapshot.content
        {
            contents.insert(buffer, data.clone());
        }
    }
    contents
}

fn mesh_indirect_patch(
    capture: &Capture,
    frame: u32,
    event: u32,
    sub: u32,
    shape: lampas_frame::meshgeom::MeshShape,
) -> Result<Option<lampas_replay::mesh::MeshPatch>, Error> {
    use lampas_frame::DrawCall;
    let _ = shape;
    let model = Frame::build(capture, frame)?;
    let Some(entry) = model
        .events
        .iter()
        .find(|candidate| candidate.id.raw() == event)
    else {
        return Ok(None);
    };
    let Some(call) = entry.draw.clone() else {
        return Ok(None);
    };
    let (buffer, offset, stride, count_target) = match call {
        DrawCall::MeshTasksIndirect {
            buffer,
            offset,
            stride,
            ..
        } => (buffer, offset, stride, None),
        DrawCall::MeshTasksIndirectCount {
            buffer,
            offset,
            stride,
            count_buffer,
            count_offset,
            ..
        } => (buffer, offset, stride, Some((count_buffer, count_offset))),
        _ => return Ok(None),
    };
    let content = capture
        .resource_content(frame, buffer)
        .and_then(|content| content.start.as_ref())
        .and_then(|snapshot| match &snapshot.content {
            lampas_model::vulkan::Content::Buffer { data, .. } => Some(data.clone()),
            _ => None,
        });
    let mut writes = Vec::new();
    if let Some(data) = content
        && let Some(base) = offset
            .checked_add(u64::from(sub) * u64::from(stride.max(12)))
            .and_then(|base| {
                base.checked_add(12)
                    .filter(|end| *end <= data.len() as u64)
                    .map(|_| base)
            })
    {
        writes.push(lampas_replay::mesh::MeshPatchWrite {
            buffer,
            offset,
            bytes: data[base as usize..base as usize + 12].to_vec(),
        });
    }
    if let Some((count_buffer, count_offset)) = count_target {
        writes.push(lampas_replay::mesh::MeshPatchWrite {
            buffer: count_buffer,
            offset: count_offset,
            bytes: 1u32.to_le_bytes().to_vec(),
        });
    }
    if writes.is_empty() {
        return Ok(None);
    }
    Ok(Some(lampas_replay::mesh::MeshPatch { writes }))
}
