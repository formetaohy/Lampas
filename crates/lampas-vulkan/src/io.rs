use std::path::PathBuf;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Mutex, OnceLock};
use std::thread::JoinHandle;

use lampas_capture::{ChunkStream, PendingStream, Section, SectionKind};
use lampas_core::GraphicsApi;
use lampas_model::Record as CaptureRecord;

use crate::state::RecordingBuffer;

pub struct CapturePayload {
    pub path: PathBuf,
    pub objects: ChunkStream,
    pub contents: ChunkStream,
    pub recordings: Vec<RecordingBuffer>,
    pub frames: ChunkStream,
}

impl CapturePayload {
    fn write(&self) -> Result<PathBuf, lampas_capture::Error> {
        let recordings = encode_recordings(&self.recordings);
        let recordings = recordings.seal()?;
        let sections = [
            Section {
                kind: SectionKind::Objects,
                stream: &self.objects,
            },
            Section {
                kind: SectionKind::Contents,
                stream: &self.contents,
            },
            Section {
                kind: SectionKind::Recordings,
                stream: &recordings,
            },
            Section {
                kind: SectionKind::Frames,
                stream: &self.frames,
            },
        ];
        lampas_capture::write(&self.path, GraphicsApi::Vulkan, &sections)
            .map(|written| written.path)
    }
}

fn encode_recordings(recordings: &[RecordingBuffer]) -> PendingStream {
    let mut stream = PendingStream::new();
    for recording in recordings {
        push(
            &mut stream,
            CaptureRecord::CommandBuffer {
                id: recording.id,
                recording: recording.recording,
                level: recording.level,
                begin: recording.begin.clone(),
            },
        );
        for command in &recording.commands {
            push(
                &mut stream,
                CaptureRecord::Command {
                    recording: recording.recording,
                    command: command.clone(),
                },
            );
        }
    }
    stream
}

fn push(stream: &mut PendingStream, record: CaptureRecord) {
    let payload = record
        .encode()
        .expect("lampas command record encoding must succeed");
    stream.push(record.chunk_id(), record.category(), payload);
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
            Message::Write(payload) => report(payload.write()),
            Message::Stop => return,
        }
    }
}
fn report(result: Result<PathBuf, lampas_capture::Error>) {
    match result {
        Ok(path) => eprintln!("lampas: capture written to {}", path.display()),
        Err(error) => eprintln!("lampas: capture failed: {error}"),
    }
}

pub fn submit(payload: CapturePayload) {
    let mut slot = writer()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let worker = slot.get_or_insert_with(start);
    if worker
        .sender
        .send(Message::Write(Box::new(payload)))
        .is_err()
    {
        let finished = slot.take().expect("lampas capture writer is present");
        let _ = finished.handle.join();
        let restarted = start();
        let _ = restarted.sender.send(Message::Stop);
        *slot = Some(restarted);
    }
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
