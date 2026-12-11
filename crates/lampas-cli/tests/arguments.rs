use clap::Parser;
use clap::error::ErrorKind;
use lampas_cli::Arguments;

fn accepted(argument: &[&str]) {
    match Arguments::try_parse_from(argument.iter().copied()) {
        Ok(_) => {}
        Err(error) => panic!("{argument:?} must parse: {error}"),
    }
}

fn rejected(argument: &[&str]) -> clap::Error {
    match Arguments::try_parse_from(argument.iter().copied()) {
        Err(error) => error,
        Ok(_) => panic!("{argument:?} must be rejected"),
    }
}

#[test]
fn parses_summary_and_events() {
    accepted(&["lampas", "summary", "capture.lcap"]);
    accepted(&["lampas", "summary", "capture.lcap", "--frame", "2"]);
    accepted(&["lampas", "events", "capture.lcap"]);
    accepted(&[
        "lampas",
        "events",
        "capture.lcap",
        "--draws",
        "--limit",
        "5",
    ]);
}

#[test]
fn parses_draw_and_usage_with_event_and_resource() {
    accepted(&["lampas", "draw", "capture.lcap", "12"]);
    accepted(&["lampas", "usage", "capture.lcap", "4"]);
}

#[test]
fn parses_calls_resources_and_frame_selection() {
    accepted(&["lampas", "calls", "capture.lcap"]);
    accepted(&["lampas", "resources", "capture.lcap", "--kind", "image"]);
    accepted(&["lampas", "resources", "capture.lcap", "--used-by", "3"]);
    accepted(&["lampas", "submissions", "capture.lcap", "--frame", "1"]);
    accepted(&["lampas", "timing", "capture.lcap"]);
}

#[test]
fn parses_session_and_layer_path() {
    accepted(&["lampas", "session"]);
    accepted(&["lampas", "layer", "path"]);
}

#[test]
fn parses_layer_manifest_with_output() {
    accepted(&["lampas", "layer", "manifest", "--output", "layer_dir"]);
}

#[test]
fn parses_capture_with_program() {
    accepted(&["lampas", "capture", "program"]);
    accepted(&["lampas", "capture", "--out", "capture.lcap", "program"]);
    accepted(&["lampas", "capture", "--frames", "3..5", "program"]);
    accepted(&["lampas", "capture", "--timeout", "30", "program"]);
}

#[test]
fn parses_capture_with_trailing_program_argument() {
    accepted(&["lampas", "capture", "program", "--flag"]);
    accepted(&["lampas", "capture", "--", "program", "-x"]);
}

#[test]
fn parses_content_with_stage_and_destination() {
    accepted(&[
        "lampas",
        "content",
        "capture.lcap",
        "--stage",
        "start",
        "--out",
        "x.png",
    ]);
    accepted(&[
        "lampas",
        "content",
        "capture.lcap",
        "--stage",
        "end",
        "--out",
        "x.raw",
    ]);
    accepted(&[
        "lampas",
        "content",
        "capture.lcap",
        "--aspect",
        "planes",
        "--out",
        "x.png",
    ]);
}

#[test]
fn parses_content_with_directory_destination() {
    accepted(&["lampas", "content", "capture.lcap", "--dir", "out_dir"]);
    accepted(&[
        "lampas",
        "content",
        "capture.lcap",
        "--dir",
        "out_dir",
        "--slice",
        "1",
    ]);
}

#[test]
fn parses_screenshot_and_replay() {
    accepted(&["lampas", "screenshot", "capture.lcap", "--out", "x.png"]);
    accepted(&["lampas", "replay", "capture.lcap"]);
    accepted(&[
        "lampas",
        "replay",
        "capture.lcap",
        "--validate",
        "--event",
        "3",
    ]);
    accepted(&["lampas", "profile", "capture.lcap", "--validate"]);
}

#[test]
fn parses_minimize_with_property() {
    accepted(&["lampas", "minimize", "capture.lcap", "--out", "small.lcap"]);
    accepted(&[
        "lampas",
        "minimize",
        "capture.lcap",
        "--out",
        "small.lcap",
        "--property",
        "differs",
    ]);
    accepted(&[
        "lampas",
        "minimize",
        "capture.lcap",
        "--out",
        "small.lcap",
        "--validate",
    ]);
    accepted(&[
        "lampas",
        "minimize",
        "capture.lcap",
        "--out",
        "small.lcap",
        "--no-validate",
    ]);
}

#[test]
fn parses_remaining_capture_commands() {
    accepted(&["lampas", "pipelines", "capture.lcap"]);
    accepted(&["lampas", "validate", "capture.lcap"]);
    accepted(&["lampas", "shaders", "capture.lcap", "--dump", "spirv_dir"]);
    accepted(&["lampas", "geometry", "capture.lcap", "9"]);
    accepted(&["lampas", "history", "capture.lcap", "--x", "1", "--y", "2"]);
    accepted(&["lampas", "diff", "left.lcap", "right.lcap"]);
}

#[test]
fn rejects_missing_subcommand() {
    rejected(&["lampas"]);
}

#[test]
fn rejects_unknown_subcommand() {
    rejected(&["lampas", "bogus"]);
}

#[test]
fn rejects_missing_required_argument() {
    rejected(&["lampas", "summary"]);
    rejected(&["lampas", "draw", "capture.lcap"]);
    rejected(&["lampas", "usage", "capture.lcap"]);
    rejected(&["lampas", "geometry", "capture.lcap"]);
    rejected(&["lampas", "screenshot", "capture.lcap"]);
    rejected(&["lampas", "layer"]);
    rejected(&["lampas", "layer", "manifest"]);
    rejected(&["lampas", "capture"]);
    rejected(&["lampas", "diff", "left.lcap"]);
    rejected(&["lampas", "minimize", "capture.lcap"]);
}

#[test]
fn rejects_extra_positional_argument() {
    rejected(&["lampas", "summary", "capture.lcap", "extra"]);
    rejected(&["lampas", "validate", "capture.lcap", "extra"]);
}

#[test]
fn rejects_invalid_numeric_value() {
    let error = rejected(&["lampas", "draw", "capture.lcap", "not-a-number"]);
    assert_eq!(error.kind(), ErrorKind::ValueValidation);
    let error = rejected(&["lampas", "events", "capture.lcap", "--limit", "many"]);
    assert_eq!(error.kind(), ErrorKind::ValueValidation);
}

#[test]
fn rejects_invalid_enum_value() {
    let error = rejected(&["lampas", "content", "capture.lcap", "--stage", "middle"]);
    assert_eq!(error.kind(), ErrorKind::InvalidValue);
    let error = rejected(&[
        "lampas",
        "minimize",
        "capture.lcap",
        "--out",
        "small.lcap",
        "--property",
        "sometimes",
    ]);
    assert_eq!(error.kind(), ErrorKind::InvalidValue);
}

#[test]
fn rejects_conflicting_argument() {
    let error = rejected(&[
        "lampas",
        "content",
        "capture.lcap",
        "--out",
        "x.png",
        "--dir",
        "out_dir",
    ]);
    assert_eq!(error.kind(), ErrorKind::ArgumentConflict);
    let error = rejected(&[
        "lampas",
        "content",
        "capture.lcap",
        "--dir",
        "out_dir",
        "--mip",
        "1",
    ]);
    assert_eq!(error.kind(), ErrorKind::ArgumentConflict);
    let error = rejected(&[
        "lampas",
        "minimize",
        "capture.lcap",
        "--out",
        "small.lcap",
        "--validate",
        "--no-validate",
    ]);
    assert_eq!(error.kind(), ErrorKind::ArgumentConflict);
}

#[test]
fn help_is_a_display_error() {
    let error = rejected(&["lampas", "--help"]);
    assert_eq!(error.kind(), ErrorKind::DisplayHelp);
    let error = rejected(&["lampas", "summary", "--help"]);
    assert_eq!(error.kind(), ErrorKind::DisplayHelp);
}

#[test]
fn version_is_a_display_error() {
    let error = rejected(&["lampas", "--version"]);
    assert_eq!(error.kind(), ErrorKind::DisplayVersion);
}
