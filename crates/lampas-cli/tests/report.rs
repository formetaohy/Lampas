use std::path::Path;

use lampas_cli::report::{Validation, api_version, validate};
use lampas_core::GraphicsApi;
use lampas_frame::{Capture, Frame};

fn validation() -> Validation {
    Validation {
        api: "Vulkan",
        chunks: 0,
        raw_bytes: 0,
        stored_bytes: 0,
        compressed_chunks: 0,
        ratio: 0.0,
        resources: 0,
        content_bytes: 0,
        content_resources: 0,
        events: 0,
        submissions: 0,
        presents: 0,
        warnings: 0,
        frame_warnings: 0,
        categories: Vec::new(),
        blockers: Vec::new(),
        warning_text: Vec::new(),
        unverifiable_features: 0,
    }
}

fn packed_version(major: u32, minor: u32, patch: u32) -> u32 {
    (major << 22) | (minor << 12) | patch
}

#[test]
fn api_version_decodes_packed_version() {
    assert_eq!(api_version(0), "0.0.0");
    assert_eq!(api_version(packed_version(1, 2, 3)), "1.2.3");
    assert_eq!(api_version(packed_version(1, 4, 328)), "1.4.328");
}

#[test]
fn api_version_masks_each_field() {
    assert_eq!(api_version(packed_version(3, 0, 0)), "3.0.0");
    assert_eq!(api_version(packed_version(0, 1023, 4095)), "0.1023.4095");
    assert_eq!(api_version(packed_version(255, 16, 7)), "255.16.7");
}

#[test]
fn validate_reports_identity_and_chunk_counts() {
    let mut item = validation();
    item.chunks = 12;
    item.compressed_chunks = 5;
    item.resources = 9;
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.starts_with("valid capture.lcap\n"));
    assert!(text.contains("api Vulkan\n"));
    assert!(text.contains("chunks 12\n"));
    assert!(text.contains("compressed 5\n"));
    assert!(text.contains("resources 9\n"));
}

#[test]
fn validate_reports_raw_stored_and_ratio_percent() {
    let mut item = validation();
    item.raw_bytes = 1024;
    item.stored_bytes = 512;
    item.ratio = 0.5;
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.contains("raw 1KiB stored 512B ratio 50%\n"));
}

#[test]
fn validate_reports_fractional_ratio_percent() {
    let mut item = validation();
    item.ratio = 0.125;
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.contains("ratio 12.5%"));
}

#[test]
fn validate_reports_present_event_count() {
    let mut item = validation();
    item.events = 7;
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.contains("events 7\n"));
}

#[test]
fn validate_reports_content_and_submission_counts() {
    let mut item = validation();
    item.content_resources = 3;
    item.content_bytes = 2048;
    item.submissions = 11;
    item.presents = 2;
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.contains("content 3 2KiB\n"));
    assert!(text.contains("submits 11 presents 2\n"));
}

#[test]
fn validate_reports_warning_counts() {
    let mut item = validation();
    item.warnings = 4;
    item.frame_warnings = 1;
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.contains("warnings 4\n"));
    assert!(text.contains("frameWarnings 1\n"));
}

#[test]
fn validate_omits_unverifiable_line_when_zero() {
    let item = validation();
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(!text.contains("unverifiableFeatures"));
}

#[test]
fn validate_reports_unverifiable_line_when_positive() {
    let mut item = validation();
    item.unverifiable_features = 2;
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.contains("unverifiableFeatures 2\n"));
}

#[test]
fn validate_reports_categories_as_name_count_pairs() {
    let mut item = validation();
    item.categories = vec![("Geometry", 2), ("Texture", 3)];
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.contains("categories Geometry=2 Texture=3\n"));
}

#[test]
fn validate_reports_empty_categories_line() {
    let item = validation();
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.contains("categories \n"));
}

#[test]
fn validate_quotes_blocker_and_warning_text() {
    let mut item = validation();
    item.blockers = vec!["bad thing".to_owned()];
    item.warning_text = vec!["plain".to_owned()];
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.contains("blocker \"bad thing\"\n"));
    assert!(text.contains("warning plain\n"));
}

#[test]
fn validation_of_built_frame_reports_its_event_count() {
    let capture = Capture::blank(GraphicsApi::Vulkan);
    let frame = Frame::build(&capture, 0).unwrap();
    let item = Validation::of(&capture, &frame);
    assert_eq!(item.events, frame.events.len());
    assert_eq!(item.frame_warnings, frame.warnings.len());
}

#[test]
fn validate_ends_after_categories_without_blocker_or_warning() {
    let mut item = validation();
    item.categories = vec![("Metadata", 1)];
    let text = validate(&item, Path::new("capture.lcap"));
    assert!(text.ends_with("categories Metadata=1\n"));
    assert!(!text.contains("blocker"));
    assert!(!text.contains("warning "));
}
