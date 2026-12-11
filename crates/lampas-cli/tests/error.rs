use std::path::PathBuf;

use lampas_cli::Error;

fn path() -> PathBuf {
    PathBuf::from("capture.lcap")
}

#[test]
fn replay_divergence_exit_code_is_three() {
    let error = [
        Error::ReplayMismatch {
            differing: 1,
            total: 2,
        },
        Error::ReplayUnreadable { bytes: 1 },
        Error::ReplayUnproven {
            spans: 1,
            resources: 1,
        },
        Error::ReplayUncovered {
            resources: 1,
            bytes: 2,
        },
        Error::ReplayUncaptured { resources: 1 },
        Error::ReplayUnverified { bytes: 1 },
        Error::ReplayNoBytes,
        Error::QueryMismatch { count: 1 },
        Error::CapturesDiffer,
    ];
    for item in error {
        assert_eq!(item.exit_code(), 3, "{item} must exit with code 3");
    }
}

#[test]
fn other_error_exit_code_is_one() {
    let error = [
        Error::MissingProgram,
        Error::MissingExecutableDirectory,
        Error::DestinationExists { path: path() },
        Error::NoCapture {
            path: path(),
            exit_code: Some(7),
            frames: "1..3".to_owned(),
        },
        Error::IncompleteContent(9),
        Error::MissingExtension { path: path() },
        Error::MissingDestination,
        Error::UnsupportedExtension {
            path: path(),
            extension: "bmp".to_owned(),
        },
        Error::NoPresentedImage(path()),
        Error::MissingSubresource {
            id: 1,
            mip: 2,
            layer: 3,
        },
        Error::MissingSubresourceAspect {
            id: 1,
            mip: 2,
            layer: 3,
            aspect: "depth",
        },
        Error::MissingAspect {
            id: 1,
            aspect: "color",
        },
        Error::MultiSlice {
            id: 1,
            slices: 4,
            path: path(),
        },
        Error::NotImage,
        Error::NotVolumetric { depth: 1 },
        Error::MissingEvent {
            path: path(),
            event: 5,
        },
        Error::MissingFrame {
            path: path(),
            frame: 6,
        },
        Error::NoFrames { path: path() },
        Error::MissingEventTarget { event: 7 },
        Error::MissingResource {
            path: path(),
            resource: 8,
        },
        Error::ReplayValidation { count: 2 },
    ];
    for item in error {
        assert_eq!(item.exit_code(), 1, "{item} must exit with code 1");
    }
}

#[test]
fn spawn_error_exit_code_is_one() {
    let error = Error::Spawn {
        program: "program".to_owned(),
        source: std::io::Error::other("boom"),
    };
    assert_eq!(error.exit_code(), 1);
}

#[test]
fn missing_program_message_is_the_usage_hint() {
    assert_eq!(
        Error::MissingProgram.to_string(),
        "no program; usage: lampas capture -- <program> [args...]"
    );
}

#[test]
fn missing_destination_message_names_both_flags() {
    assert_eq!(
        Error::MissingDestination.to_string(),
        "content needs --out or --dir"
    );
}

#[test]
fn not_image_message_names_the_depth_slice_request() {
    assert_eq!(
        Error::NotImage.to_string(),
        "a depth slice was requested but the content is not an image"
    );
}

#[test]
fn replay_no_bytes_message_states_that_nothing_was_compared() {
    assert_eq!(
        Error::ReplayNoBytes.to_string(),
        "the capture holds no byte whose value Vulkan defines, so replay compared nothing"
    );
}

#[test]
fn captures_differ_message_is_plain() {
    assert_eq!(Error::CapturesDiffer.to_string(), "the captures differ");
}

#[test]
fn destination_exists_message_names_the_path() {
    let error = Error::DestinationExists {
        path: PathBuf::from("out.bin"),
    };
    assert_eq!(error.to_string(), "exists: out.bin");
}

#[test]
fn missing_extension_message_names_supported_extension() {
    let error = Error::MissingExtension {
        path: PathBuf::from("noext"),
    };
    assert_eq!(error.to_string(), "noext: no extension; use .raw .png .exr");
}

#[test]
fn unsupported_extension_message_names_the_extension() {
    let error = Error::UnsupportedExtension {
        path: PathBuf::from("out.bmp"),
        extension: "bmp".to_owned(),
    };
    assert_eq!(
        error.to_string(),
        "out.bmp: unsupported .bmp; use .raw .png .exr"
    );
}

#[test]
fn replay_mismatch_message_reports_differing_and_total() {
    let error = Error::ReplayMismatch {
        differing: 3,
        total: 10,
    };
    assert_eq!(error.to_string(), "replay differs in 3/10 bytes");
}

#[test]
fn missing_frame_message_names_path_and_frame() {
    let error = Error::MissingFrame {
        path: PathBuf::from("capture.lcap"),
        frame: 6,
    };
    assert_eq!(error.to_string(), "capture.lcap has no frame 6");
}

#[test]
fn missing_event_message_names_path_and_event() {
    let error = Error::MissingEvent {
        path: PathBuf::from("capture.lcap"),
        event: 5,
    };
    assert_eq!(error.to_string(), "capture.lcap has no event 5");
}

#[test]
fn no_capture_message_names_path_frames_and_exit_code() {
    let error = Error::NoCapture {
        path: PathBuf::from("capture.lcap"),
        exit_code: Some(7),
        frames: "1..3".to_owned(),
    };
    let text = error.to_string();
    assert!(text.contains("capture.lcap"));
    assert!(text.contains("frames 1..3"));
    assert!(text.contains("exit Some(7)"));
}

#[test]
fn spawn_message_names_program_and_source() {
    let error = Error::Spawn {
        program: "program".to_owned(),
        source: std::io::Error::other("boom"),
    };
    assert_eq!(error.to_string(), "cannot start program: boom");
}

#[test]
fn missing_resource_message_names_path_and_resource() {
    let error = Error::MissingResource {
        path: PathBuf::from("capture.lcap"),
        resource: 8,
    };
    assert_eq!(error.to_string(), "capture.lcap has no resource 8");
}
