use std::path::PathBuf;

use lampas_core::GraphicsApi;
use lampas_format::{Category, ChunkSpool, Section, SectionKind, SpoolTarget, ids};
use lampas_model::CommandRun;
use lampas_model::Record as CaptureRecord;

use crate::state::RecordingBuffer;

pub struct CapturePayload {
    pub path: PathBuf,
    pub spool: SpoolTarget,
    pub objects: ChunkSpool,
    pub contents: ChunkSpool,
    pub recordings: Vec<RecordingBuffer>,
    pub frames: ChunkSpool,
}

impl CapturePayload {
    pub fn write(mut self) -> Result<PathBuf, lampas_format::Error> {
        let started = std::time::Instant::now();
        let recordings = encode_recordings(&mut self.recordings, &self.spool)?;
        crate::state::account_finalize(started.elapsed());
        let written_started = std::time::Instant::now();
        let sections = [
            Section {
                kind: SectionKind::Objects,
                spool: &self.objects,
            },
            Section {
                kind: SectionKind::Contents,
                spool: &self.contents,
            },
            Section {
                kind: SectionKind::Recordings,
                spool: &recordings,
            },
            Section {
                kind: SectionKind::Frames,
                spool: &self.frames,
            },
        ];
        let written = lampas_format::write(&self.path, GraphicsApi::Vulkan, &sections)
            .map(|written| written.path);
        crate::state::account_finalize(written_started.elapsed());
        if std::env::var_os("LAMPAS_CAPTURE_TRACE").is_some() {
            let (drain, gate, join, finalize) = crate::state::overhead_segments();
            let (copied, copied_full) = crate::state::copy_metering();
            eprintln!(
                "w capture overhead segments drain {} ms, gate {} ms, join {} ms, finalize {} ms, copies {} MiB of {} MiB full, stitched {} MiB",
                drain as f64 / 1e6,
                gate as f64 / 1e6,
                join as f64 / 1e6,
                finalize as f64 / 1e6,
                copied as f64 / 1048576.0,
                copied_full as f64 / 1048576.0,
                crate::state::stitch_metering() as f64 / 1048576.0
            );
        }
        written
    }
}

fn encode_recordings(
    recordings: &mut [RecordingBuffer],
    target: &SpoolTarget,
) -> Result<ChunkSpool, lampas_format::Error> {
    recordings.sort_by_key(|recording| recording.recording);
    let mut spool = ChunkSpool::new(target);
    let mut runs = Vec::with_capacity(recordings.len());
    for recording in recordings.iter_mut() {
        recording.seal()?;
        recording.flush_blocks();
        let offset = spool.len();
        spool.merge(std::mem::replace(
            &mut recording.stream,
            ChunkSpool::new(target),
        ))?;
        runs.push(CommandRun {
            recording: recording.recording,
            offset,
            commands: recording.commands,
        });
    }
    let payload = CaptureRecord::CommandIndex { runs }
        .encode()
        .expect("lampas capture record encoding must succeed");
    spool.push(ids::COMMAND_INDEX, Category::Command, &payload)?;
    Ok(spool)
}

pub fn write_reported(payload: CapturePayload) {
    let path = payload.path.clone();
    match payload.write() {
        Ok(_) => {}
        Err(error) => eprintln!("w capture failed {path}: {error}", path = path.display()),
    }
}
