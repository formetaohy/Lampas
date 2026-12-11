use lampas_core::{GraphicsApi, ObjectId};
use lampas_frame::capture::FrameOp;
use lampas_frame::{Capture, Error, Frame, ResourceSpan};
use lampas_model::vulkan::{
    Buffer, Command, DescriptorBinding, DescriptorBindingContent, DescriptorContent,
    DescriptorCounts, DescriptorKind, DescriptorSet, DescriptorSetLayout, MemoryBinding, Object,
    QueueInfo, Recording, SemaphoreSignal, Submission, SubmissionKind,
};

fn build_error(capture: &Capture) -> Error {
    match Frame::build(capture, 0) {
        Ok(_) => panic!("frame build unexpectedly succeeded"),
        Err(error) => error,
    }
}

fn id(raw: u32) -> ObjectId {
    ObjectId::from_raw(raw)
}

fn buffer() -> ObjectId {
    id(21)
}

fn layout() -> ObjectId {
    id(41)
}

fn set() -> ObjectId {
    id(42)
}

fn capture() -> Capture {
    let mut capture = Capture::blank(GraphicsApi::Vulkan);
    capture.queues.insert(
        0,
        QueueInfo {
            id: 0,
            device: 0,
            family: 0,
            index: 0,
        },
    );
    capture.objects.insert(
        buffer(),
        Some(0),
        "buffer".to_owned(),
        Object::Buffer(Buffer {
            size: 128,
            usage: 0,
            flags: 0,
            sharing_mode: 0,
            queue_families: Vec::new(),
            memory: MemoryBinding::default(),
        }),
    );
    capture.objects.insert(
        layout(),
        Some(0),
        "layout".to_owned(),
        Object::DescriptorSetLayout(DescriptorSetLayout {
            flags: 0,
            bindings: vec![DescriptorBinding {
                binding: 0,
                descriptor_type: 8,
                count: 2,
                stages: 0,
                flags: 0,
                immutable_samplers: Vec::new(),
                mutable_types: Vec::new(),
            }],
            descriptor_buffer: None,
        }),
    );
    capture.objects.insert(
        set(),
        Some(0),
        "set".to_owned(),
        Object::DescriptorSet(DescriptorSet {
            layout: layout(),
            counts: DescriptorCounts::default(),
        }),
    );
    capture.descriptor_snapshots.insert(
        (set(), 0),
        vec![
            DescriptorBindingContent {
                binding: 0,
                array_index: 0,
                descriptor_type: DescriptorKind::UniformBufferDynamic,
                content: DescriptorContent::Buffer {
                    buffer: buffer(),
                    offset: 0,
                    size: 16,
                },
            },
            DescriptorBindingContent {
                binding: 0,
                array_index: 1,
                descriptor_type: DescriptorKind::UniformBufferDynamic,
                content: DescriptorContent::Buffer {
                    buffer: buffer(),
                    offset: 0,
                    size: 16,
                },
            },
        ],
    );
    capture
}

fn submit(capture: &mut Capture, commands: Vec<Command>) {
    capture.seed_commands(1, id(101), commands);
    capture.frame_ops.push(FrameOp::Submit(Submission {
        sequence: 1,
        queue: 0,
        frame_index: 0,
        descriptor_sequence: 0,
        kind: SubmissionKind::Submit,
        command_buffers: vec![Recording {
            buffer: id(101),
            recording: 1,
        }],
        waits: Vec::<SemaphoreSignal>::new(),
        signals: Vec::<SemaphoreSignal>::new(),
        fence: ObjectId::NONE,
    }));
}

fn bind_dynamic(offsets: Vec<u32>) -> Command {
    Command::BindDescriptorSets {
        bind_point: 0,
        layout: layout(),
        first_set: 0,
        sets: vec![set()],
        dynamic_offsets: offsets,
    }
}

#[test]
fn fill_beyond_buffer_fails_fast() {
    let mut capture = capture();
    submit(
        &mut capture,
        vec![Command::FillBuffer {
            buffer: buffer(),
            offset: 112,
            size: 32,
            data: 0,
        }],
    );
    let error = build_error(&capture);
    assert!(matches!(
        error,
        Error::BufferSpanOutOfRange {
            buffer: found,
            offset: 112,
            size: 32,
            capacity: 128,
        } if found == buffer()
    ));
}

#[test]
fn whole_size_fill_stays_valid() {
    let mut capture = capture();
    submit(
        &mut capture,
        vec![Command::FillBuffer {
            buffer: buffer(),
            offset: 16,
            size: u64::MAX,
            data: 0,
        }],
    );
    assert!(Frame::build(&capture, 0).is_ok());
}

#[test]
fn missing_secondary_recording_fails_fast() {
    let mut capture = capture();
    submit(
        &mut capture,
        vec![Command::ExecuteCommands {
            command_buffers: vec![Recording {
                buffer: id(199),
                recording: 99,
            }],
        }],
    );
    let error = build_error(&capture);
    assert!(matches!(error, Error::MissingRecording { recording: 99 }));
}

#[test]
fn recursive_secondary_recording_fails_fast() {
    let mut capture = capture();
    submit(
        &mut capture,
        vec![Command::ExecuteCommands {
            command_buffers: vec![Recording {
                buffer: id(101),
                recording: 1,
            }],
        }],
    );
    let error = build_error(&capture);
    assert!(matches!(error, Error::RecursiveRecording { recording: 1 }));
}

#[test]
fn dynamic_offset_count_mismatch_fails_fast() {
    let mut capture = capture();
    submit(&mut capture, vec![bind_dynamic(vec![0])]);
    let error = build_error(&capture);
    assert!(matches!(
        error,
        Error::DynamicCountMismatch {
            expected: 2,
            actual: 1
        }
    ));
}

#[test]
fn dynamic_offsets_apply_to_descriptors_and_hazard_edges() {
    let mut capture = capture();
    submit(
        &mut capture,
        vec![
            bind_dynamic(vec![16, 32]),
            Command::Draw {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ],
    );
    let frame = Frame::build(&capture, 0).unwrap();
    let draw = frame
        .events
        .iter()
        .find(|event| matches!(event.kind, lampas_frame::EventKind::Draw))
        .expect("draw event");
    let offsets: Vec<u64> = draw
        .descriptors(&capture)
        .iter()
        .map(|binding| binding.offset)
        .collect();
    assert_eq!(offsets, vec![16, 32]);
    assert!(draw.edges.iter().any(|edge| {
        edge.resource == buffer()
            && edge.span
                == ResourceSpan::Bytes {
                    offset: 32,
                    size: 16,
                }
    }));
}

#[test]
fn dynamic_array_index_beyond_count_fails_fast() {
    let mut capture = capture();
    capture.descriptor_snapshots.insert(
        (set(), 0),
        vec![DescriptorBindingContent {
            binding: 0,
            array_index: 2,
            descriptor_type: DescriptorKind::UniformBufferDynamic,
            content: DescriptorContent::Buffer {
                buffer: buffer(),
                offset: 0,
                size: 16,
            },
        }],
    );
    submit(
        &mut capture,
        vec![
            bind_dynamic(vec![0, 16]),
            Command::Draw {
                vertex_count: 3,
                instance_count: 1,
                first_vertex: 0,
                first_instance: 0,
            },
        ],
    );
    let error = build_error(&capture);
    assert!(matches!(
        error,
        Error::DynamicOffsetOutOfRange {
            binding: 0,
            array_index: 2,
            count: 2,
            ..
        }
    ));
}
