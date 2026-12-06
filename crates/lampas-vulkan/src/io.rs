use std::path::PathBuf;

use lampas_capture::{ChunkSpool, Section, SectionKind, SpoolTarget};
use lampas_core::GraphicsApi;
use lampas_model::Record as CaptureRecord;

use crate::state::RecordingBuffer;

const RECORD_BATCH_COMMANDS: usize = 4096;

pub struct CapturePayload {
    pub path: PathBuf,
    pub spool: SpoolTarget,
    pub objects: ChunkSpool,
    pub contents: ChunkSpool,
    pub recordings: Vec<RecordingBuffer>,
    pub frames: ChunkSpool,
}

impl CapturePayload {
    pub fn write(mut self) -> Result<PathBuf, lampas_capture::Error> {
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
        lampas_capture::write(&self.path, GraphicsApi::Vulkan, &sections)
            .map(|written| written.path)
    }
}

fn encode_recordings(
    recordings: &mut [RecordingBuffer],
    target: &SpoolTarget,
) -> Result<ChunkSpool, lampas_capture::Error> {
    let mut spool = ChunkSpool::new(target);
    let mut batch: Vec<Vec<CaptureRecord>> = Vec::new();
    let mut pending = 0usize;
    for recording in recordings.iter_mut() {
        let mut unit = Vec::with_capacity(recording.commands.len() + 1);
        unit.push(CaptureRecord::CommandBuffer {
            id: recording.id,
            recording: recording.recording,
            level: recording.level,
            begin: recording.begin.clone(),
        });
        for command in std::mem::take(&mut recording.commands) {
            unit.push(CaptureRecord::Command {
                recording: recording.recording,
                command,
            });
        }
        pending += unit.len();
        batch.push(unit);
        if pending >= RECORD_BATCH_COMMANDS {
            seal_batch(&mut spool, &mut batch)?;
            pending = 0;
        }
    }
    seal_batch(&mut spool, &mut batch)?;
    Ok(spool)
}

fn seal_batch(
    spool: &mut ChunkSpool,
    batch: &mut Vec<Vec<CaptureRecord>>,
) -> Result<(), lampas_capture::Error> {
    if batch.is_empty() {
        return Ok(());
    }
    let units: Vec<Vec<lampas_capture::Record>> = batch
        .iter()
        .map(|unit| unit.iter().map(encoded).collect())
        .collect();
    spool.push_batch(&units)?;
    batch.clear();
    Ok(())
}

fn encoded(record: &CaptureRecord) -> lampas_capture::Record {
    let payload = record
        .encode()
        .expect("lampas command record encoding must succeed");
    lampas_capture::Record::new(record.chunk_id(), record.category(), payload)
}

pub fn write_reported(payload: CapturePayload) {
    let path = payload.path.clone();
    match payload.write() {
        Ok(_) => {}
        Err(error) => eprintln!("w capture failed {path}: {error}", path = path.display()),
    }
}
