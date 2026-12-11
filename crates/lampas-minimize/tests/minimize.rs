use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use lampas_core::{GraphicsApi, ObjectId};
use lampas_format::raw::{RawChunk, RawFile};
use lampas_format::{Category, ChunkSpool, Section, SectionKind, SpoolTarget, ids};
use lampas_frame::Capture;
use lampas_minimize::scan::{CapturePlan, Unit};
use lampas_minimize::{Oracle, Selection, Verdict, minimize, rewrite};
use lampas_model::vulkan::command::tag;
use lampas_model::vulkan::{Recording, RecordingBegin, Submission, SubmissionKind};
use lampas_model::{CommandBlockEncoder, CommandBlockScanner, CommandRun, Record};

fn unique_path(name: &str) -> PathBuf {
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQUENCE.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "lampas-minimize-e2e-{name}-{}-{sequence}.lcap",
        std::process::id()
    ))
}

fn scratch_path(output: &Path) -> PathBuf {
    let mut base = output.as_os_str().to_owned();
    base.push(format!(".{}.scratch", std::process::id()));
    PathBuf::from(base)
}

fn payload_of(file: &mut RawFile, chunk: &RawChunk) -> Option<Vec<u8>> {
    if chunk.fragmented {
        return None;
    }
    file.chunk_payload(chunk).ok()
}

#[derive(Default)]
struct Observation {
    recordings: BTreeSet<u32>,
    bodies: Vec<Vec<u8>>,
}

fn observe(path: &Path) -> Option<Observation> {
    let mut file = RawFile::open(path).ok()?;
    let mut observation = Observation::default();
    if let Some(section) = file.directory.find(SectionKind::Frames) {
        for chunk in file.scan(section).ok()? {
            if chunk.id == ids::SUBMIT
                && let Some(payload) = payload_of(&mut file, &chunk)
                && let Ok(Record::Submit(submission)) = Record::decode(chunk.id, &payload)
            {
                observation
                    .recordings
                    .extend(submission.command_buffers.iter().map(|item| item.recording));
            }
        }
    }
    if let Some(section) = file.directory.find(SectionKind::Recordings) {
        for chunk in file.scan(section).ok()? {
            if chunk.id == ids::COMMAND
                && let Some(payload) = payload_of(&mut file, &chunk)
                && let Ok((scanner, _recording)) = CommandBlockScanner::new(&payload)
            {
                for entry in scanner {
                    let Ok(entry) = entry else {
                        continue;
                    };
                    observation.bodies.push(entry[4..].to_vec());
                }
            }
        }
    }
    Some(observation)
}

struct MarkerOracle {
    calls: usize,
}

impl Oracle for MarkerOracle {
    fn test(&mut self, candidate: &Path) -> Verdict {
        self.calls += 1;
        let Some(observation) = observe(candidate) else {
            return Verdict::Unknown;
        };
        if observation.recordings.contains(&2)
            && observation.bodies.iter().any(|body| body == b"cmd-needle")
        {
            Verdict::Holds
        } else {
            Verdict::Fails
        }
    }
}

struct AlwaysOracle {
    calls: usize,
}

impl Oracle for AlwaysOracle {
    fn test(&mut self, _candidate: &Path) -> Verdict {
        self.calls += 1;
        Verdict::Holds
    }
}

fn build_input(path: &Path) {
    build_input_with(path, 0, true);
}

fn build_input_with(path: &Path, run_offset: u64, keep_index: bool) {
    let target = SpoolTarget::beside(path);
    let mut objects = ChunkSpool::new(&target);
    let payload = Record::Warning("minimize-fixture".to_owned())
        .encode()
        .unwrap();
    objects
        .push(ids::WARNING, Category::Metadata, &payload)
        .unwrap();
    let contents = ChunkSpool::new(&target);
    let mut frames = ChunkSpool::new(&target);
    let payload = Record::FrameBegin(0).encode().unwrap();
    frames
        .push(ids::FRAME_BEGIN, Category::Metadata, &payload)
        .unwrap();
    let submission = Submission {
        sequence: 7,
        queue: 0,
        frame_index: 0,
        descriptor_sequence: 0,
        kind: SubmissionKind::Submit,
        command_buffers: vec![
            Recording {
                buffer: ObjectId::from_raw(1),
                recording: 1,
            },
            Recording {
                buffer: ObjectId::from_raw(2),
                recording: 2,
            },
            Recording {
                buffer: ObjectId::from_raw(3),
                recording: 3,
            },
        ],
        waits: vec![],
        signals: vec![],
        fence: ObjectId::NONE,
    };
    let payload = Record::Submit(submission).encode().unwrap();
    frames
        .push(ids::SUBMIT, Category::Metadata, &payload)
        .unwrap();
    let payload = Record::FrameEnd(0).encode().unwrap();
    frames
        .push(ids::FRAME_END, Category::Metadata, &payload)
        .unwrap();
    let mut recordings = ChunkSpool::new(&target);
    let mut encoder = CommandBlockEncoder::new(2);
    for body in [
        b"cmd-alpha".as_slice(),
        b"cmd-needle",
        b"cmd-gamma",
        b"cmd-delta",
    ] {
        encoder.emit(|writer| writer.bytes(body));
    }
    recordings
        .push(ids::COMMAND, Category::Command, &encoder.finish())
        .unwrap();
    if keep_index {
        let payload = Record::CommandIndex {
            runs: vec![CommandRun {
                recording: 2,
                offset: run_offset,
                commands: 4,
            }],
        }
        .encode()
        .unwrap();
        recordings
            .push(ids::COMMAND_INDEX, Category::Command, &payload)
            .unwrap();
    }
    lampas_format::write(
        path,
        GraphicsApi::Vulkan,
        &[
            Section {
                kind: SectionKind::Objects,
                spool: &objects,
            },
            Section {
                kind: SectionKind::Contents,
                spool: &contents,
            },
            Section {
                kind: SectionKind::Recordings,
                spool: &recordings,
            },
            Section {
                kind: SectionKind::Frames,
                spool: &frames,
            },
        ],
    )
    .unwrap();
}

fn build_stream_input(path: &Path, corrupt_second: bool) {
    let target = SpoolTarget::beside(path);
    let objects = ChunkSpool::new(&target);
    let contents = ChunkSpool::new(&target);
    let mut frames = ChunkSpool::new(&target);
    frames
        .push(
            ids::FRAME_BEGIN,
            Category::Metadata,
            &Record::FrameBegin(0).encode().unwrap(),
        )
        .unwrap();
    let submission = Submission {
        sequence: 7,
        queue: 0,
        frame_index: 0,
        descriptor_sequence: 0,
        kind: SubmissionKind::Submit,
        command_buffers: vec![Recording {
            buffer: ObjectId::from_raw(2),
            recording: 2,
        }],
        waits: vec![],
        signals: vec![],
        fence: ObjectId::NONE,
    };
    frames
        .push(
            ids::SUBMIT,
            Category::Metadata,
            &Record::Submit(submission).encode().unwrap(),
        )
        .unwrap();
    frames
        .push(
            ids::FRAME_END,
            Category::Metadata,
            &Record::FrameEnd(0).encode().unwrap(),
        )
        .unwrap();
    let mut recordings = ChunkSpool::new(&target);
    recordings
        .push(
            ids::COMMAND_BUFFER,
            Category::Command,
            &Record::CommandBuffer {
                id: ObjectId::from_raw(2),
                recording: 2,
                level: 0,
                begin: RecordingBegin::default(),
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
    let mut encoder = CommandBlockEncoder::new(2);
    encoder.emit(|writer| {
        writer.u8(tag::DISPATCH);
        writer.u32(1);
        writer.u32(1);
        writer.u32(1);
    });
    encoder.emit(|writer| {
        if corrupt_second {
            writer.u8(250);
        } else {
            writer.u8(tag::DISPATCH);
            writer.u32(2);
        }
        writer.u32(2);
        writer.u32(2);
    });
    recordings
        .push(ids::COMMAND, Category::Command, &encoder.finish())
        .unwrap();
    recordings
        .push(
            ids::COMMAND_INDEX,
            Category::Command,
            &Record::CommandIndex {
                runs: vec![CommandRun {
                    recording: 2,
                    offset: 0,
                    commands: 2,
                }],
            }
            .encode()
            .unwrap(),
        )
        .unwrap();
    lampas_format::write(
        path,
        GraphicsApi::Vulkan,
        &[
            Section {
                kind: SectionKind::Objects,
                spool: &objects,
            },
            Section {
                kind: SectionKind::Contents,
                spool: &contents,
            },
            Section {
                kind: SectionKind::Recordings,
                spool: &recordings,
            },
            Section {
                kind: SectionKind::Frames,
                spool: &frames,
            },
        ],
    )
    .unwrap();
}

fn build_plan() -> CapturePlan {
    let units = [(1, 0), (2, 0), (2, 1), (2, 2), (2, 3), (3, 0)]
        .into_iter()
        .enumerate()
        .map(|(index, key)| Unit {
            key,
            execution: index as u32,
            reads: Some(BTreeSet::new()),
            writes: Some(BTreeSet::new()),
        })
        .collect();
    CapturePlan {
        capture: Capture::blank(GraphicsApi::Vulkan),
        frame: 0,
        roots: vec![1, 2, 3],
        children: BTreeMap::new(),
        closures: BTreeMap::new(),
        units,
        structural: BTreeSet::new(),
        op_resources: BTreeSet::new(),
        frame_sequences: BTreeSet::from([7]),
    }
}

fn is_subsequence(needle: &[Vec<u8>], haystack: &[Vec<u8>]) -> bool {
    let mut rest = haystack.iter();
    needle
        .iter()
        .all(|wanted| rest.by_ref().any(|candidate| candidate == wanted))
}

#[test]
fn minimize_reduces_to_the_needed_recording_and_command() {
    let input = unique_path("marker-input");
    let output = unique_path("marker-output");
    build_input(&input);
    let plan = build_plan();
    let input_observation = observe(&input).unwrap();
    assert_eq!(input_observation.recordings, BTreeSet::from([1, 2, 3]));
    assert_eq!(input_observation.bodies.len(), 4);
    let original_bytes = std::fs::metadata(&input).unwrap().len();
    let mut oracle = MarkerOracle { calls: 0 };
    let outcome = minimize(&plan, &input, &output, &mut oracle).unwrap();
    assert_eq!(outcome.path, output);
    assert!(output.exists());
    assert!(!scratch_path(&output).exists());
    assert_eq!(oracle.calls, outcome.progress.iterations + 1);
    assert_eq!(outcome.progress.kept, 1);
    assert_eq!(outcome.progress.total, 3);
    assert_eq!(outcome.progress.units_kept, 1);
    assert_eq!(outcome.progress.units_total, 6);
    assert_eq!(outcome.progress.original_bytes, original_bytes);
    assert!(outcome.progress.bytes > 0);
    assert_eq!(
        outcome.progress.log.first().map(String::as_str),
        Some("oracle holds on the full capture")
    );
    assert!(
        outcome
            .progress
            .log
            .last()
            .is_some_and(|line| line.starts_with("minimized to 1 recording(s) of 3")),
        "{:?}",
        outcome.progress.log
    );
    let output_observation = observe(&output).unwrap();
    assert_eq!(output_observation.recordings, BTreeSet::from([2]));
    assert!(
        output_observation
            .recordings
            .is_subset(&input_observation.recordings)
    );
    assert_eq!(output_observation.bodies, vec![b"cmd-needle".to_vec()]);
    assert!(is_subsequence(
        &output_observation.bodies,
        &input_observation.bodies
    ));
    assert_eq!(oracle.test(&output), Verdict::Holds);
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&output);
}

#[test]
fn minimized_result_is_one_minimal_under_the_same_oracle() {
    let input = unique_path("minimal-input");
    let output = unique_path("minimal-output");
    build_input(&input);
    let plan = build_plan();
    let mut oracle = MarkerOracle { calls: 0 };
    let outcome = minimize(&plan, &input, &output, &mut oracle).unwrap();
    assert_eq!(outcome.progress.kept, 1);
    assert_eq!(outcome.progress.units_kept, 1);
    let without_command = unique_path("minimal-without-command");
    rewrite(
        &input,
        &without_command,
        &plan,
        &Selection {
            roots: BTreeSet::from([2]),
            actions: BTreeSet::new(),
        },
        true,
    )
    .unwrap();
    assert_eq!(oracle.test(&without_command), Verdict::Fails);
    let without_recording = unique_path("minimal-without-recording");
    rewrite(
        &input,
        &without_recording,
        &plan,
        &Selection {
            roots: BTreeSet::new(),
            actions: BTreeSet::from([(2, 1)]),
        },
        true,
    )
    .unwrap();
    assert_eq!(oracle.test(&without_recording), Verdict::Fails);
    let kept = unique_path("minimal-kept");
    rewrite(
        &input,
        &kept,
        &plan,
        &Selection {
            roots: BTreeSet::from([2]),
            actions: BTreeSet::from([(2, 1)]),
        },
        true,
    )
    .unwrap();
    assert_eq!(oracle.test(&kept), Verdict::Holds);
    for path in [&input, &output, &without_command, &without_recording, &kept] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
fn minimize_with_always_holding_oracle_keeps_one_of_each() {
    let input = unique_path("always-input");
    let output = unique_path("always-output");
    build_input(&input);
    let plan = build_plan();
    let mut oracle = AlwaysOracle { calls: 0 };
    let outcome = minimize(&plan, &input, &output, &mut oracle).unwrap();
    assert_eq!(outcome.progress.kept, 1);
    assert_eq!(outcome.progress.units_kept, 1);
    assert_eq!(oracle.calls, outcome.progress.iterations + 1);
    let observation = observe(&output).unwrap();
    assert_eq!(observation.recordings.len(), 1);
    assert!(observation.recordings.is_subset(&BTreeSet::from([1, 2, 3])));
    for path in [&input, &output] {
        let _ = std::fs::remove_file(path);
    }
}

#[test]
fn rewrite_rejects_command_run_offset_beyond_the_recordings_section() {
    let input = unique_path("bogus-run-offset");
    let output = unique_path("bogus-run-offset-output");
    build_input_with(&input, 1 << 40, true);
    let plan = build_plan();
    let result = rewrite(&input, &output, &plan, &plan.full(), false);
    assert!(matches!(
        result,
        Err(lampas_minimize::oracle::Error::Format(
            lampas_format::Error::OffsetBeyondSection { .. }
        ))
    ));
    assert!(!output.exists());
    let _ = std::fs::remove_file(&input);
}

#[test]
fn frame_load_rejects_command_run_offset_beyond_the_recordings_section() {
    let input = unique_path("bogus-run-offset-load");
    build_input_with(&input, 1 << 40, true);
    let result = Capture::load_metadata(&input);
    assert!(matches!(
        result,
        Err(lampas_frame::Error::Capture(
            lampas_format::Error::OffsetBeyondSection { .. }
        ))
    ));
    let _ = std::fs::remove_file(&input);
}

#[test]
fn rewrite_rejects_recordings_without_command_index() {
    let input = unique_path("missing-index");
    let output = unique_path("missing-index-output");
    build_input_with(&input, 0, false);
    let plan = build_plan();
    let result = rewrite(&input, &output, &plan, &plan.full(), false);
    assert!(matches!(
        result,
        Err(lampas_minimize::oracle::Error::MissingCommandIndex)
    ));
    assert!(!output.exists());
    let _ = std::fs::remove_file(&input);
}

#[test]
fn plan_load_rejects_corrupted_command_stream() {
    let input = unique_path("corrupt-stream");
    build_stream_input(&input, false);
    assert!(CapturePlan::load(&input, None).is_ok());
    let corrupt = unique_path("corrupt-stream-second");
    build_stream_input(&corrupt, true);
    let result = CapturePlan::load(&corrupt, None);
    assert!(matches!(
        result,
        Err(lampas_minimize::oracle::Error::Recording { recording: 2, .. })
    ));
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&corrupt);
}

#[test]
fn rewrite_of_missing_input_is_an_error() {
    let missing = unique_path("rewrite-missing");
    let output = unique_path("rewrite-missing-output");
    let plan = build_plan();
    let result = rewrite(&missing, &output, &plan, &plan.full(), false);
    assert!(result.is_err());
    assert!(!output.exists());
}
