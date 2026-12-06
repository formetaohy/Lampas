use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, OnceLock};
use std::thread::JoinHandle;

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
    fn write(mut self) -> Result<PathBuf, lampas_capture::Error> {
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

enum Message {
    Write(Box<CapturePayload>),
    Stop,
}

struct Writer {
    sender: Sender<Message>,
    handle: JoinHandle<()>,
}

fn writer() -> &'static Mutex<Option<Writer>> {
    static WRITER: OnceLock<Mutex<Option<Writer>>> = OnceLock::new();
    WRITER.get_or_init(|| Mutex::new(None))
}

fn start() -> Writer {
    let (sender, receiver) = channel::<Message>();
    let handle = std::thread::Builder::new()
        .name("lampas-capture-writer".to_owned())
        .spawn(move || serve(&receiver))
        .expect("lampas capture writer thread must start");
    Writer { sender, handle }
}

fn serve(receiver: &Receiver<Message>) {
    while let Ok(message) = receiver.recv() {
        match message {
            Message::Write(payload) => write_reported(*payload),
            Message::Stop => return,
        }
    }
}

fn write_reported(payload: CapturePayload) {
    let path = payload.path.clone();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| payload.write()));
    match result {
        Ok(outcome) => report(outcome),
        Err(_) => eprintln!("w capture write failed {}", path.display()),
    }
}

fn report(result: Result<PathBuf, lampas_capture::Error>) {
    if let Err(error) = result {
        eprintln!("w capture failed: {error}");
    }
}

pub fn submit(payload: CapturePayload) {
    let mut slot = writer()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let worker = slot.get_or_insert_with(start);
    let message = Message::Write(Box::new(payload));
    let Err(std::sync::mpsc::SendError(message)) = worker.sender.send(message) else {
        return;
    };
    let Message::Write(payload) = message else {
        return;
    };
    let finished = slot.take().expect("lampas capture writer is present");
    let _ = finished.handle.join();
    write_reported(*payload);
    *slot = Some(start());
}

pub fn drain() {
    let Some(worker) = writer()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .take()
    else {
        return;
    };
    let _ = worker.sender.send(Message::Stop);
    let _ = worker.handle.join();
}
