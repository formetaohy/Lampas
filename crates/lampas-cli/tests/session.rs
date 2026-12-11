use std::path::{Path, PathBuf};

use lampas_cli::session::{END_SENTINEL, Session};

#[test]
fn end_sentinel_prefixes_the_command_end_marker() {
    assert_eq!(END_SENTINEL, "@@lampas end");
    assert!(END_SENTINEL.starts_with("@@lampas"));
}

#[test]
fn fresh_session_has_loaded_no_capture() {
    let session = Session::default();
    assert!(session.loaded().is_empty());
}

#[test]
fn unload_of_absent_capture_reports_false() {
    let mut session = Session::default();
    assert!(!session.unload(Path::new("absent.lcap")));
    assert!(session.loaded().is_empty());
}

#[test]
fn unload_of_absent_capture_stays_absent_when_repeated() {
    let mut session = Session::default();
    let absent = PathBuf::from("absent.lcap");
    assert!(!session.unload(&absent));
    assert!(!session.unload(&absent));
    assert!(!session.unload(Path::new("other.lcap")));
    assert!(session.loaded().is_empty());
}
