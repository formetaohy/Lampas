use lampas_cli::Error;
use lampas_cli::capture::{CaptureArgs, run};

fn empty_program_args(frames: &str) -> CaptureArgs {
    CaptureArgs {
        out: None,
        frames: frames.to_owned(),
        timeout: None,
        exit_after_capture: false,
        program: Vec::new(),
    }
}

fn error_of(args: CaptureArgs) -> Error {
    match run(args) {
        Err(error) => error,
        Ok(_) => panic!("capture without program must fail"),
    }
}

#[test]
fn run_without_program_is_missing_program() {
    let error = error_of(empty_program_args("1"));
    assert!(matches!(error, Error::MissingProgram));
    assert_eq!(error.exit_code(), 1);
}

#[test]
fn run_without_program_reports_usage_hint() {
    let error = error_of(empty_program_args("1"));
    assert_eq!(
        error.to_string(),
        "no program; usage: lampas capture -- <program> [args...]"
    );
}

#[test]
fn run_checks_program_before_frame_text() {
    let error = error_of(empty_program_args("not-a-frame"));
    assert!(matches!(error, Error::MissingProgram));
}
