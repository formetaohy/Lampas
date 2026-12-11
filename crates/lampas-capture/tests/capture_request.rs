use std::path::PathBuf;

use lampas_capture::{CaptureRequest, Error, host::parse_frame_range};

fn request(first_frame: u32, last_frame: u32) -> Result<CaptureRequest, Error> {
    CaptureRequest::new(PathBuf::from("capture.lcap"), first_frame, last_frame)
}

#[test]
fn new_accepts_a_single_frame() {
    let captured = request(1, 1).unwrap();
    assert_eq!(captured.path, PathBuf::from("capture.lcap"));
    assert_eq!(captured.first_frame, 1);
    assert_eq!(captured.last_frame, 1);
}

#[test]
fn new_accepts_an_inclusive_frame_range() {
    let captured = request(2, 5).unwrap();
    assert_eq!(captured.first_frame, 2);
    assert_eq!(captured.last_frame, 5);
}

#[test]
fn frames_covers_the_inclusive_range() {
    let captured = request(2, 5).unwrap();
    assert!(!captured.frames(0));
    assert!(!captured.frames(1));
    assert!(captured.frames(2));
    assert!(captured.frames(3));
    assert!(captured.frames(5));
    assert!(!captured.frames(6));
    assert!(!captured.frames(u32::MAX));
}

#[test]
fn frames_covers_only_the_single_frame() {
    let captured = request(4, 4).unwrap();
    assert!(captured.frames(4));
    assert!(!captured.frames(3));
    assert!(!captured.frames(5));
}

#[test]
fn new_rejects_zero_first_frame() {
    assert!(matches!(request(0, 0), Err(Error::InvalidFrame(value)) if value == "0..0"));
    assert!(matches!(request(0, 5), Err(Error::InvalidFrame(value)) if value == "0..5"));
}

#[test]
fn new_rejects_reversed_frame_range() {
    assert!(matches!(request(5, 3), Err(Error::InvalidFrame(value)) if value == "5..3"));
    assert!(matches!(request(2, 1), Err(Error::InvalidFrame(value)) if value == "2..1"));
}

#[test]
fn new_rejects_an_empty_path() {
    let result = CaptureRequest::new(PathBuf::new(), 1, 1);
    assert!(matches!(result, Err(Error::EmptyPath)));
    assert_eq!(
        CaptureRequest::new(PathBuf::new(), 1, 1)
            .unwrap_err()
            .to_string(),
        "capture path must not be empty"
    );
}

#[test]
fn parse_frame_range_reads_a_single_frame() {
    assert_eq!(parse_frame_range("7"), Some((7, 7)));
    assert_eq!(parse_frame_range(" 7 "), Some((7, 7)));
    assert_eq!(parse_frame_range("1"), Some((1, 1)));
}

#[test]
fn parse_frame_range_reads_a_frame_range() {
    assert_eq!(parse_frame_range("3..5"), Some((3, 5)));
    assert_eq!(parse_frame_range("3 .. 5"), Some((3, 5)));
    assert_eq!(parse_frame_range(" 3..5 "), Some((3, 5)));
}

#[test]
fn parse_frame_range_is_purely_syntactic() {
    assert_eq!(parse_frame_range("0"), Some((0, 0)));
    assert_eq!(parse_frame_range("5..3"), Some((5, 3)));
    assert_eq!(parse_frame_range("0..5"), Some((0, 5)));
}

#[test]
fn parse_frame_range_rejects_non_numeric_text() {
    for text in [
        "", " ", "abc", "3..x", "x..3", "..", "3..", "..3", "-", "3..5x",
    ] {
        assert_eq!(parse_frame_range(text), None, "{text:?} must be rejected");
    }
}

#[test]
fn parse_frame_range_rejects_negative_and_overflow() {
    assert_eq!(parse_frame_range("-1"), None);
    assert_eq!(parse_frame_range("-3..5"), None);
    assert_eq!(parse_frame_range("3..-5"), None);
    assert_eq!(parse_frame_range("4294967296"), None);
    assert_eq!(parse_frame_range("3..4294967296"), None);
    assert_eq!(parse_frame_range("4294967295"), Some((u32::MAX, u32::MAX)));
}

#[test]
fn parse_frame_range_rejects_malformed_separator() {
    for text in ["3...5", "3....5", "3..5..7", "3.5", "3,5", "3:5", "3..."] {
        assert_eq!(parse_frame_range(text), None, "{text:?} must be rejected");
    }
}

#[test]
fn parse_then_new_rejects_zero_and_reversed_range() {
    let (first_frame, last_frame) = parse_frame_range("0").unwrap();
    assert!(
        matches!(request(first_frame, last_frame), Err(Error::InvalidFrame(value)) if value == "0..0")
    );
    let (first_frame, last_frame) = parse_frame_range("5..3").unwrap();
    assert!(
        matches!(request(first_frame, last_frame), Err(Error::InvalidFrame(value)) if value == "5..3")
    );
}
