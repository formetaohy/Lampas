use std::ffi::OsString;
use std::path::PathBuf;

use clap::{Parser, Subcommand};
use lampas_frame::{Capture, Frame};
use thiserror::Error;

pub mod capture;
pub mod report;
pub mod table;

#[derive(Debug, Error)]
pub enum Error {
    #[error("capture analysis failure: {0}")]
    Frame(#[from] lampas_frame::Error),
    #[error("capture layer failure: {0}")]
    Vulkan(#[from] lampas_vulkan::Error),
    #[error("io failure: {0}")]
    Io(#[from] std::io::Error),
    #[error("no program was given; usage: lampas capture -- <program> [args...]")]
    MissingProgram,
    #[error("the lampas executable has no parent directory")]
    MissingExecutableDirectory,
    #[error("could not start {program}: {source}")]
    Spawn {
        program: String,
        source: std::io::Error,
    },
    #[error(
        "no capture was written to {path} (frame {frame}); the program exited with code {exit_code:?}. The capture layer may not have loaded, or the program presented fewer frames than requested"
    )]
    NoCapture {
        path: PathBuf,
        exit_code: Option<i32>,
        frame: u32,
    },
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
    Summary { capture: PathBuf },
    #[command(about = "List frame events")]
    Events {
        capture: PathBuf,
        #[arg(long, help = "Only list draw calls")]
        draws: bool,
        #[arg(long, help = "Stop after this many events")]
        limit: Option<usize>,
    },
    #[command(about = "List captured resources")]
    Resources {
        capture: PathBuf,
        #[arg(long, help = "Filter by resource kind")]
        kind: Option<String>,
    },
    #[command(about = "List shader modules")]
    Shaders {
        capture: PathBuf,
        #[arg(long, help = "Write SPIR-V modules into this directory")]
        dump: Option<PathBuf>,
    },
    #[command(about = "List pipelines")]
    Pipelines { capture: PathBuf },
    #[command(about = "Verify a capture file")]
    Validate { capture: PathBuf },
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
        Command::Summary { capture } => {
            let data = Capture::load(&capture)?;
            report::summary(&data, &capture)
        }
        Command::Events {
            capture,
            draws,
            limit,
        } => {
            let data = Capture::load(&capture)?;
            let frame = Frame::build(&data);
            report::events(&data, &frame, draws, limit)
        }
        Command::Resources { capture, kind } => {
            let data = Capture::load(&capture)?;
            report::resources(&data, kind.as_deref())
        }
        Command::Shaders { capture, dump } => {
            let data = Capture::load(&capture)?;
            let mut text = report::shaders(&data);
            if let Some(directory) = dump {
                let written = report::dump_shaders(&data, &directory)?;
                text.push_str(&format!(
                    "wrote {written} SPIR-V modules to {}\n",
                    directory.display()
                ));
            }
            text
        }
        Command::Pipelines { capture } => {
            let data = Capture::load(&capture)?;
            report::pipelines(&data)
        }
        Command::Validate { capture } => report::validate(&capture)?,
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
