use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use lampas_core::GraphicsApi;
use lampas_frame::Capture;
use lampas_minimize::scan::CapturePlan;
use lampas_minimize::{Error, Oracle, OracleKind, ProcessOracle, Property, Verdict, minimize};

fn unique_path(name: &str) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "lampas-minimize-test-{name}-{}-{sequence}.lcap",
        std::process::id()
    ))
}

fn scratch_path(output: &Path) -> PathBuf {
    let mut base = output.as_os_str().to_owned();
    base.push(format!(".{}.scratch", std::process::id()));
    PathBuf::from(base)
}

fn plan(roots: Vec<u32>) -> CapturePlan {
    CapturePlan {
        capture: Capture::blank(GraphicsApi::Vulkan),
        frame: 0,
        roots,
        children: BTreeMap::new(),
        closures: BTreeMap::new(),
        units: vec![],
        structural: BTreeSet::new(),
        op_resources: BTreeSet::new(),
        frame_sequences: BTreeSet::new(),
        fallback: false,
    }
}

struct CountingOracle {
    verdict: Verdict,
    calls: usize,
}

impl Oracle for CountingOracle {
    fn test(&mut self, _candidate: &Path) -> Verdict {
        self.calls += 1;
        self.verdict
    }
}

#[test]
fn minimize_rejects_empty_roots_without_consulting_oracle() {
    let input = unique_path("empty-input");
    let output = unique_path("empty-output");
    let mut oracle = CountingOracle {
        verdict: Verdict::Holds,
        calls: 0,
    };
    let result = minimize(&plan(vec![]), &input, &output, &mut oracle);
    assert!(matches!(result, Err(Error::EmptyUniverse)));
    assert_eq!(oracle.calls, 0);
    assert!(!output.exists());
}

#[test]
fn minimize_empty_roots_error_precedes_destination_check() {
    let input = unique_path("empty-first-input");
    let output = unique_path("empty-first-output");
    std::fs::write(&output, b"taken").unwrap();
    let mut oracle = CountingOracle {
        verdict: Verdict::Holds,
        calls: 0,
    };
    let result = minimize(&plan(vec![]), &input, &output, &mut oracle);
    assert!(matches!(result, Err(Error::EmptyUniverse)));
    assert_eq!(oracle.calls, 0);
    let _ = std::fs::remove_file(&output);
}

#[test]
fn minimize_rejects_existing_destination_without_consulting_oracle() {
    let input = unique_path("exists-input");
    let output = unique_path("exists-output");
    std::fs::write(&output, b"taken").unwrap();
    let mut oracle = CountingOracle {
        verdict: Verdict::Holds,
        calls: 0,
    };
    let result = minimize(&plan(vec![1]), &input, &output, &mut oracle);
    assert!(matches!(
        result,
        Err(Error::DestinationExists(ref path)) if path == &output
    ));
    assert_eq!(oracle.calls, 0);
    let _ = std::fs::remove_file(&output);
}

#[test]
fn minimize_rejects_capture_where_oracle_never_holds() {
    let input = unique_path("never-input");
    let output = unique_path("never-output");
    let mut oracle = CountingOracle {
        verdict: Verdict::Fails,
        calls: 0,
    };
    let result = minimize(&plan(vec![1, 2]), &input, &output, &mut oracle);
    assert!(matches!(result, Err(Error::NeverHeld)));
    assert_eq!(oracle.calls, 1);
    assert!(!output.exists());
    assert!(!scratch_path(&output).exists());
}

#[test]
fn minimize_rejects_capture_where_oracle_is_unknown() {
    let input = unique_path("unknown-input");
    let output = unique_path("unknown-output");
    let mut oracle = CountingOracle {
        verdict: Verdict::Unknown,
        calls: 0,
    };
    let result = minimize(&plan(vec![1]), &input, &output, &mut oracle);
    assert!(matches!(result, Err(Error::NeverHeld)));
    assert_eq!(oracle.calls, 1);
    assert!(!output.exists());
}

#[test]
fn property_names_match_variants() {
    assert_eq!(Property::Differs.name(), "differs");
    assert_eq!(Property::Fails.name(), "fails");
    assert_eq!(Property::Identical.name(), "identical");
    assert_eq!(Property::Validation.name(), "validation");
}

#[test]
fn shell_oracle_has_no_replay_notes() {
    let oracle = ProcessOracle::new(OracleKind::Shell {
        program: "false".to_owned(),
        arguments: vec!["{capture}".to_owned()],
    });
    assert!(oracle.notes().is_empty());
}

#[test]
fn lampas_executable_sits_beside_current_executable() {
    let executable = lampas_minimize::lampas_executable().unwrap();
    assert_eq!(executable.file_name().unwrap(), "lampas.exe");
    let current = std::env::current_exe().unwrap();
    assert_eq!(
        executable.parent(),
        current.parent(),
        "{executable:?} beside {current:?}"
    );
}
