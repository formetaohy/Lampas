use std::ffi::OsString;
use std::path::{Path, PathBuf};

use lampas_capture::{
    CAPTURE_ACTIVE_ENV, CAPTURE_FRAME_ENV, CAPTURE_PATH_ENV, CaptureRequest, Error, LAYER_NAME,
};

fn set(key: &str, value: &str) {
    unsafe {
        std::env::set_var(key, value);
    }
}

fn remove(key: &str) {
    unsafe {
        std::env::remove_var(key);
    }
}

fn capture_environment(active: Option<&str>, path: Option<&str>, frame: Option<&str>) {
    match active {
        Some(value) => set(CAPTURE_ACTIVE_ENV, value),
        None => remove(CAPTURE_ACTIVE_ENV),
    }
    match path {
        Some(value) => set(CAPTURE_PATH_ENV, value),
        None => remove(CAPTURE_PATH_ENV),
    }
    match frame {
        Some(value) => set(CAPTURE_FRAME_ENV, value),
        None => remove(CAPTURE_FRAME_ENV),
    }
}

fn layer_environment(
    layer_path: Option<&str>,
    add_layer_path: Option<&str>,
    instance_layers: Option<&str>,
) {
    match layer_path {
        Some(value) => set("VK_LAYER_PATH", value),
        None => remove("VK_LAYER_PATH"),
    }
    match add_layer_path {
        Some(value) => set("VK_ADD_LAYER_PATH", value),
        None => remove("VK_ADD_LAYER_PATH"),
    }
    match instance_layers {
        Some(value) => set("VK_INSTANCE_LAYERS", value),
        None => remove("VK_INSTANCE_LAYERS"),
    }
}

fn separator() -> char {
    if cfg!(windows) { ';' } else { ':' }
}

fn has_entry(environment: &[(OsString, OsString)], key: &str) -> bool {
    environment.iter().any(|(name, _)| name == key)
}

fn entry(environment: &[(OsString, OsString)], key: &str) -> OsString {
    environment
        .iter()
        .find(|(name, _)| name == key)
        .map(|(_, value)| value.clone())
        .unwrap_or_else(|| panic!("environment has no {key}"))
}

fn prepended(directory: &Path, existing: &str) -> OsString {
    let mut value = directory.as_os_str().to_owned();
    if !existing.is_empty() {
        value.push(separator().to_string());
        value.push(existing);
    }
    value
}

fn request() -> CaptureRequest {
    CaptureRequest::new(PathBuf::from("capture.lcap"), 2, 4).unwrap()
}

#[test]
fn from_environment_is_inactive_when_active_key_is_missing() {
    capture_environment(None, Some("capture.lcap"), Some("3"));
    let result = CaptureRequest::from_environment().unwrap();
    assert!(result.is_none());
}

#[test]
fn from_environment_is_inactive_for_non_one_active_value() {
    for active in ["0", "true", "yes", ""] {
        capture_environment(Some(active), Some("capture.lcap"), Some("3"));
        let result = CaptureRequest::from_environment().unwrap();
        assert!(result.is_none(), "active {active:?} must stay inactive");
    }
}

#[test]
fn from_environment_without_path_is_an_io_error() {
    capture_environment(Some("1"), None, None);
    let result = CaptureRequest::from_environment();
    assert!(matches!(&result, Err(Error::Io(_))));
    assert_eq!(
        result.unwrap_err().to_string(),
        "io failure: capture path is not configured"
    );
}

#[test]
fn from_environment_defaults_to_the_first_frame() {
    capture_environment(Some("1"), Some("capture.lcap"), None);
    let captured = CaptureRequest::from_environment().unwrap().unwrap();
    assert_eq!(captured.path, PathBuf::from("capture.lcap"));
    assert_eq!(captured.first_frame, 1);
    assert_eq!(captured.last_frame, 1);
}

#[test]
fn from_environment_reads_a_single_frame() {
    capture_environment(Some("1"), Some("capture.lcap"), Some("3"));
    let captured = CaptureRequest::from_environment().unwrap().unwrap();
    assert_eq!(captured.first_frame, 3);
    assert_eq!(captured.last_frame, 3);
}

#[test]
fn from_environment_reads_a_frame_range() {
    capture_environment(Some("1"), Some("capture.lcap"), Some("2..4"));
    let captured = CaptureRequest::from_environment().unwrap().unwrap();
    assert_eq!(captured.first_frame, 2);
    assert_eq!(captured.last_frame, 4);
}

#[test]
fn from_environment_rejects_invalid_frame_text() {
    for frame in ["abc", "3..x", "", "3..5..7"] {
        capture_environment(Some("1"), Some("capture.lcap"), Some(frame));
        let result = CaptureRequest::from_environment();
        assert!(
            matches!(result, Err(Error::InvalidFrame(value)) if value == frame),
            "frame {frame:?} must be reported verbatim"
        );
    }
}

#[test]
fn from_environment_rejects_zero_frame_as_range() {
    capture_environment(Some("1"), Some("capture.lcap"), Some("0"));
    let result = CaptureRequest::from_environment();
    assert!(matches!(result, Err(Error::InvalidFrame(value)) if value == "0..0"));
}

#[test]
fn from_environment_rejects_reversed_frame_range() {
    capture_environment(Some("1"), Some("capture.lcap"), Some("5..3"));
    let result = CaptureRequest::from_environment();
    assert!(matches!(result, Err(Error::InvalidFrame(value)) if value == "5..3"));
}

#[test]
fn environment_prepends_layer_path_and_carries_request() {
    layer_environment(Some("base"), Some("ignored"), Some("VK_LAYER_other"));
    let directory = Path::new("layer_dir");
    let environment = request().environment(directory);
    assert!(!has_entry(&environment, "VK_ADD_LAYER_PATH"));
    assert_eq!(
        entry(&environment, "VK_LAYER_PATH"),
        prepended(directory, "base")
    );
    assert_eq!(
        entry(&environment, "VK_INSTANCE_LAYERS"),
        OsString::from(format!("{LAYER_NAME}{}VK_LAYER_other", separator()))
    );
    assert_eq!(entry(&environment, CAPTURE_ACTIVE_ENV), OsString::from("1"));
    assert_eq!(
        entry(&environment, CAPTURE_PATH_ENV),
        OsString::from("capture.lcap")
    );
    assert_eq!(
        entry(&environment, CAPTURE_FRAME_ENV),
        OsString::from("2..4")
    );
}

#[test]
fn environment_falls_back_to_add_layer_path() {
    layer_environment(None, Some("addbase"), None);
    let directory = Path::new("layer_dir");
    let environment = request().environment(directory);
    assert!(!has_entry(&environment, "VK_LAYER_PATH"));
    assert_eq!(
        entry(&environment, "VK_ADD_LAYER_PATH"),
        prepended(directory, "addbase")
    );
    assert_eq!(
        entry(&environment, "VK_INSTANCE_LAYERS"),
        OsString::from(LAYER_NAME)
    );
}

#[test]
fn environment_without_existing_path_uses_layer_directory_alone() {
    layer_environment(None, None, Some(""));
    let directory = Path::new("layer_dir");
    let environment = request().environment(directory);
    assert_eq!(
        entry(&environment, "VK_ADD_LAYER_PATH"),
        directory.as_os_str().to_owned()
    );
    assert_eq!(
        entry(&environment, "VK_INSTANCE_LAYERS"),
        OsString::from(LAYER_NAME)
    );
}

#[test]
fn environment_with_empty_layer_path_keeps_layer_path_key() {
    layer_environment(Some(""), Some("addbase"), None);
    let directory = Path::new("layer_dir");
    let environment = request().environment(directory);
    assert!(!has_entry(&environment, "VK_ADD_LAYER_PATH"));
    assert_eq!(
        entry(&environment, "VK_LAYER_PATH"),
        directory.as_os_str().to_owned()
    );
}

#[test]
fn environment_frame_entry_is_always_a_range() {
    layer_environment(None, None, None);
    let directory = Path::new("layer_dir");
    let single = CaptureRequest::new(PathBuf::from("capture.lcap"), 3, 3).unwrap();
    assert_eq!(
        entry(&single.environment(directory), CAPTURE_FRAME_ENV),
        OsString::from("3..3")
    );
    assert_eq!(
        entry(&request().environment(directory), CAPTURE_FRAME_ENV),
        OsString::from("2..4")
    );
}

#[test]
fn environment_output_round_trips_through_from_environment() {
    layer_environment(None, None, None);
    let directory = Path::new("layer_dir");
    let environment = request().environment(directory);
    let active = entry(&environment, CAPTURE_ACTIVE_ENV);
    let path = entry(&environment, CAPTURE_PATH_ENV);
    let frame = entry(&environment, CAPTURE_FRAME_ENV);
    capture_environment(
        Some(active.to_str().unwrap()),
        Some(path.to_str().unwrap()),
        Some(frame.to_str().unwrap()),
    );
    let captured = CaptureRequest::from_environment().unwrap().unwrap();
    assert_eq!(captured.path, PathBuf::from("capture.lcap"));
    assert_eq!(captured.first_frame, 2);
    assert_eq!(captured.last_frame, 4);
}

#[test]
fn from_environment_rejects_an_empty_path() {
    capture_environment(Some("1"), Some(""), Some("3"));
    let result = CaptureRequest::from_environment();
    assert!(matches!(result, Err(Error::EmptyPath)));
}

#[cfg(windows)]
#[test]
fn from_environment_rejects_a_non_utf8_frame() {
    use std::os::windows::ffi::OsStringExt;

    capture_environment(Some("1"), Some("capture.lcap"), None);
    unsafe {
        std::env::set_var(CAPTURE_FRAME_ENV, OsString::from_wide(&[0xD800]));
    }
    let result = CaptureRequest::from_environment();
    assert!(matches!(&result, Err(Error::InvalidFrame(_))));
    remove(CAPTURE_FRAME_ENV);
}
