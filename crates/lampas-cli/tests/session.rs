use std::io::{self, BufRead, Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use lampas_cli::session::{END_SENTINEL, Session, run_session};
use lampas_core::GraphicsApi;
use lampas_format::{Category, ChunkSpool, Section, SectionKind, SpoolTarget, ids};

#[test]
fn end_sentinel_prefixes_the_command_end_marker() {
    assert_eq!(END_SENTINEL, "@@lampas end");
    assert!(END_SENTINEL.starts_with("@@lampas"));
}

struct FailingWriter {
    attempt: usize,
}

impl Write for FailingWriter {
    fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
        self.attempt += 1;
        Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "stub write failure",
        ))
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

struct FailingReader;

impl Read for FailingReader {
    fn read(&mut self, _buffer: &mut [u8]) -> io::Result<usize> {
        Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "stub read failure",
        ))
    }
}

impl BufRead for FailingReader {
    fn fill_buf(&mut self) -> io::Result<&[u8]> {
        Err(io::Error::new(
            io::ErrorKind::BrokenPipe,
            "stub read failure",
        ))
    }

    fn consume(&mut self, _amount: usize) {}
}

fn unique_path(name: &str) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "lampas-session-test-{name}-{}-{sequence}.lcap",
        std::process::id()
    ))
}

fn frameless_capture(name: &str) -> PathBuf {
    let path = unique_path(name);
    let target = SpoolTarget::beside(&path);
    let mut objects = ChunkSpool::new(&target);
    objects
        .push(
            ids::WARNING,
            Category::Metadata,
            &lampas_model::Record::Warning("frameless".to_owned())
                .encode()
                .unwrap(),
        )
        .unwrap();
    lampas_format::write(
        &path,
        GraphicsApi::Vulkan,
        &[Section {
            kind: SectionKind::Objects,
            spool: &objects,
        }],
    )
    .unwrap();
    path
}

#[test]
fn run_session_stops_on_write_failure_without_running_next_command() {
    let mut writer = FailingWriter { attempt: 0 };
    let reader = Cursor::new(b"loaded\nloaded\n".to_vec());
    let result = run_session(reader, &mut writer, false);
    assert_eq!(writer.attempt, 1);
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::BrokenPipe);
}

#[test]
fn run_session_stops_on_read_failure() {
    let mut output: Vec<u8> = Vec::new();
    let result = run_session(FailingReader, &mut output, false);
    assert_eq!(result.unwrap_err().kind(), io::ErrorKind::BrokenPipe);
    assert!(output.is_empty());
}

#[test]
fn run_session_continues_after_business_error() {
    let mut output: Vec<u8> = Vec::new();
    let reader = Cursor::new(b"loaded\nbogus-command-xyz\nloaded\n".to_vec());
    run_session(reader, &mut output, false).unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains(&format!("{END_SENTINEL} 0\n")));
    assert!(text.contains(&format!("{END_SENTINEL} 2\n")));
}

#[test]
fn validate_of_frameless_capture_is_an_error_not_valid() {
    let path = frameless_capture("frameless-validate");
    let mut output: Vec<u8> = Vec::new();
    let input = format!("validate {}\nloaded\n", path.display());
    run_session(Cursor::new(input.into_bytes()), &mut output, false).unwrap();
    let text = String::from_utf8(output).unwrap();
    assert!(text.contains("carries no frame"), "{text}");
    assert!(text.contains(&format!("{END_SENTINEL} 1\n")), "{text}");
    assert!(!text.contains("\nvalid "), "{text}");
    assert!(!text.starts_with("valid "), "{text}");
    let _ = std::fs::remove_file(&path);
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
