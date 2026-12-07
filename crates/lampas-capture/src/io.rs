use std::path::PathBuf;

use lampas_core::GraphicsApi;
use lampas_format::{Category, ChunkSpool, Section, SectionKind, SpoolTarget, ids};
use lampas_model::CommandRun;
use lampas_model::Record as CaptureRecord;

use crate::state::RecordingBuffer;

pub const BLOCK_TARGET_BYTES: usize = 256 << 10;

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
        let recordings = encode_recordings(&mut self.recordings, &self.spool)?;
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
        lampas_format::write(&self.path, GraphicsApi::Vulkan, &sections).map(|written| written.path)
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
