use lampas_core::{GraphicsApi, ObjectId};
use lampas_frame::Capture;
use lampas_frame::Frame;
use lampas_frame::capture::FrameOp;
use lampas_image::ClearValue;
use lampas_model::vulkan::{
    Acquire, Buffer, BufferCopy, BufferImageCopy, Command, EventDependency, HostEvent,
    HostEventKind, HostWrite, Image, MemoryBinding, Object, QueueInfo, Recording, Semaphore,
    SemaphoreSignal, SparseBind, Submission, SubmissionKind, SubresourceLayers, SubresourceRange,
};

fn id(raw: u32) -> ObjectId {
    ObjectId::from_raw(raw)
}

fn buffer() -> ObjectId {
    id(21)
}

fn second_buffer() -> ObjectId {
    id(22)
}

fn image() -> ObjectId {
    id(23)
}

fn semaphore() -> ObjectId {
    id(31)
}

fn sync_event() -> ObjectId {
    id(32)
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
    capture.queues.insert(
        1,
        QueueInfo {
            id: 1,
            device: 0,
            family: 1,
            index: 0,
        },
    );
    for raw in [21, 22] {
        capture.objects.insert(
            id(raw),
            Some(0),
            format!("buffer-{raw}"),
            Object::Buffer(Buffer {
                size: 2048,
                usage: 0,
                flags: 0,
                sharing_mode: 0,
                queue_families: Vec::new(),
                memory: MemoryBinding::default(),
            }),
        );
    }
    capture.objects.insert(
        image(),
        Some(0),
        "image".to_owned(),
        Object::Image(Image {
            extent: [16, 16, 1],
            format: 37,
            mip_levels: 1,
            array_layers: 1,
            samples: 1,
            usage: 0,
            flags: 0,
            tiling: 0,
            image_type: 0,
            sharing_mode: 0,
            queue_families: Vec::new(),
            view_formats: Vec::new(),
            stencil_usage: None,
            external_handle_types: 0,
            initial_layout: 0,
            memory: MemoryBinding::default(),
        }),
    );
    capture.objects.insert(
        semaphore(),
        Some(0),
        "semaphore".to_owned(),
        Object::Semaphore(Semaphore {
            timeline: false,
            initial_value: 0,
        }),
    );
    capture
}

fn submit(
    capture: &mut Capture,
    sequence: u64,
    queue: u32,
    frame: u32,
    recording: u32,
    commands: Vec<Command>,
    waits: Vec<SemaphoreSignal>,
    signals: Vec<SemaphoreSignal>,
) {
    capture.seed_commands(recording, id(100 + recording), commands);
    capture.frame_ops.push(FrameOp::Submit(Submission {
        sequence,
        queue,
        frame_index: frame,
        descriptor_sequence: 0,
        kind: SubmissionKind::Submit,
        command_buffers: vec![Recording {
            buffer: id(100 + recording),
            recording,
        }],
        waits,
        signals,
        fence: ObjectId::NONE,
    }));
}

fn fill(target: ObjectId) -> Command {
    Command::FillBuffer {
        buffer: target,
        offset: 0,
        size: 16,
        data: 0,
    }
}

fn signal(target: ObjectId) -> SemaphoreSignal {
    SemaphoreSignal {
        semaphore: target,
        value: 0,
        stage_mask: 0,
    }
}

fn unordered_resources(capture: &Capture, frame: u32) -> Vec<ObjectId> {
    let built = Frame::build(capture, frame).unwrap();
    built.unordered.iter().map(|span| span.resource).collect()
}

fn host_write(sequence: u64, frame: u32) -> FrameOp {
    FrameOp::HostWrite(HostWrite {
        sequence,
        frame_index: frame,
        resource: buffer(),
        offset: 0,
        memory: ObjectId::NONE,
        memory_offset: 0,
        data: vec![0; 8],
    })
}

#[test]
fn previous_frame_copy_image_to_buffer_write_conflicts_with_next_frame_cross_queue_fill() {
    let mut capture = capture();
    submit(
        &mut capture,
        1,
        0,
        0,
        1,
        vec![Command::CopyBufferImage {
            buffer: buffer(),
            image: image(),
            layout: 0,
            to_image: false,
            regions: vec![BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: SubresourceLayers {
                    aspect: 1,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: [0, 0, 0],
                image_extent: [16, 16, 1],
            }],
        }],
        Vec::new(),
        Vec::new(),
    );
    submit(
        &mut capture,
        2,
        1,
        1,
        2,
        vec![fill(buffer())],
        Vec::new(),
        Vec::new(),
    );
    assert!(unordered_resources(&capture, 1).contains(&buffer()));
}

#[test]
fn previous_frame_update_buffer_write_conflicts_with_next_frame_cross_queue_fill() {
    let mut capture = capture();
    submit(
        &mut capture,
        1,
        0,
        0,
        1,
        vec![Command::UpdateBuffer {
            buffer: buffer(),
            offset: 0,
            data: vec![0; 16],
        }],
        Vec::new(),
        Vec::new(),
    );
    submit(
        &mut capture,
        2,
        1,
        1,
        2,
        vec![fill(buffer())],
        Vec::new(),
        Vec::new(),
    );
    assert!(unordered_resources(&capture, 1).contains(&buffer()));
}

#[test]
fn previous_frame_clear_image_write_conflicts_with_next_frame_cross_queue_read() {
    let mut capture = capture();
    submit(
        &mut capture,
        1,
        0,
        0,
        1,
        vec![Command::ClearColorImage {
            image: image(),
            layout: 0,
            value: ClearValue::ZERO,
            ranges: vec![SubresourceRange {
                aspect: 1,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            }],
        }],
        Vec::new(),
        Vec::new(),
    );
    submit(
        &mut capture,
        2,
        1,
        1,
        2,
        vec![Command::CopyBufferImage {
            buffer: buffer(),
            image: image(),
            layout: 0,
            to_image: false,
            regions: vec![BufferImageCopy {
                buffer_offset: 0,
                buffer_row_length: 0,
                buffer_image_height: 0,
                image_subresource: SubresourceLayers {
                    aspect: 1,
                    mip_level: 0,
                    base_array_layer: 0,
                    layer_count: 1,
                },
                image_offset: [0, 0, 0],
                image_extent: [16, 16, 1],
            }],
        }],
        Vec::new(),
        Vec::new(),
    );
    assert!(unordered_resources(&capture, 1).contains(&image()));
}

#[test]
fn previous_frame_writer_before_reader_on_one_queue_still_conflicts_with_next_frame_read() {
    let mut capture = capture();
    submit(
        &mut capture,
        1,
        0,
        0,
        1,
        vec![
            fill(buffer()),
            Command::CopyBuffer {
                source: buffer(),
                destination: second_buffer(),
                regions: vec![BufferCopy {
                    source_offset: 0,
                    destination_offset: 0,
                    size: 16,
                }],
            },
        ],
        Vec::new(),
        Vec::new(),
    );
    submit(
        &mut capture,
        2,
        1,
        1,
        2,
        vec![Command::CopyBuffer {
            source: buffer(),
            destination: second_buffer(),
            regions: vec![BufferCopy {
                source_offset: 0,
                destination_offset: 0,
                size: 16,
            }],
        }],
        Vec::new(),
        Vec::new(),
    );
    assert!(unordered_resources(&capture, 1).contains(&buffer()));
}

#[test]
fn host_write_after_binary_semaphore_wait_is_ordered() {
    let mut capture = capture();
    submit(
        &mut capture,
        1,
        0,
        1,
        1,
        vec![fill(buffer())],
        Vec::new(),
        vec![signal(semaphore())],
    );
    capture.frame_ops.push(FrameOp::HostEvent(HostEvent {
        sequence: 2,
        frame_index: 1,
        kind: HostEventKind::SemaphoreWait {
            semaphores: vec![(semaphore(), 0)],
        },
    }));
    capture.frame_ops.push(host_write(3, 1));
    assert!(!unordered_resources(&capture, 1).contains(&buffer()));
}

#[test]
fn host_write_after_device_event_wait_is_ordered() {
    let mut capture = capture();
    submit(
        &mut capture,
        1,
        0,
        1,
        1,
        vec![
            fill(buffer()),
            Command::SetEvent {
                event: sync_event(),
                dependency: EventDependency {
                    dependency_flags: 0,
                    source_stage: 0,
                    destination_stage: 0,
                    memory_barriers: Vec::new(),
                    buffer_barriers: Vec::new(),
                    image_barriers: Vec::new(),
                },
                sync2: false,
            },
        ],
        Vec::new(),
        Vec::new(),
    );
    capture.frame_ops.push(FrameOp::HostEvent(HostEvent {
        sequence: 2,
        frame_index: 1,
        kind: HostEventKind::EventWait {
            event: sync_event(),
        },
    }));
    capture.frame_ops.push(host_write(3, 1));
    assert!(!unordered_resources(&capture, 1).contains(&buffer()));
}

#[test]
fn host_write_after_queue_idle_covering_previous_frame_is_ordered() {
    let mut capture = capture();
    submit(
        &mut capture,
        1,
        0,
        0,
        1,
        vec![fill(buffer())],
        Vec::new(),
        Vec::new(),
    );
    capture.frame_ops.push(FrameOp::HostEvent(HostEvent {
        sequence: 2,
        frame_index: 1,
        kind: HostEventKind::QueueIdle { queue: 0 },
    }));
    capture.frame_ops.push(host_write(3, 1));
    assert!(!unordered_resources(&capture, 1).contains(&buffer()));
}

#[test]
fn sparse_bind_signal_orders_the_cross_queue_write_it_synchronizes() {
    let mut capture = capture();
    submit(
        &mut capture,
        1,
        0,
        1,
        1,
        vec![fill(buffer())],
        Vec::new(),
        Vec::new(),
    );
    capture.frame_ops.push(FrameOp::SparseBind(SparseBind {
        sequence: 2,
        queue: 0,
        frame_index: 1,
        buffers: Vec::new(),
        opaque_images: Vec::new(),
        images: Vec::new(),
        waits: Vec::new(),
        signals: vec![signal(semaphore())],
    }));
    submit(
        &mut capture,
        3,
        1,
        1,
        2,
        vec![fill(buffer())],
        vec![signal(semaphore())],
        Vec::new(),
    );
    assert!(!unordered_resources(&capture, 1).contains(&buffer()));
}

fn acquire(sequence: u64, frame: u32, semaphore: Option<ObjectId>) -> FrameOp {
    FrameOp::Acquire(Acquire {
        sequence,
        queue: 0,
        swapchain: ObjectId::NONE,
        image: ObjectId::NONE,
        image_index: 0,
        semaphore,
        device_group: false,
        frame_index: frame,
    })
}

fn sparse_bind(sequence: u64, frame: u32) -> FrameOp {
    FrameOp::SparseBind(SparseBind {
        sequence,
        queue: 0,
        frame_index: frame,
        buffers: Vec::new(),
        opaque_images: Vec::new(),
        images: Vec::new(),
        waits: Vec::new(),
        signals: Vec::new(),
    })
}

fn sequences(capture: &Capture, frame: u32) -> Vec<u64> {
    capture
        .frame_ops_for(frame)
        .map(FrameOp::sequence)
        .collect()
}

fn multi_frame_capture() -> Capture {
    let mut capture = capture();
    submit(
        &mut capture,
        1,
        0,
        0,
        1,
        vec![fill(buffer())],
        Vec::new(),
        Vec::new(),
    );
    submit(
        &mut capture,
        2,
        1,
        1,
        2,
        vec![fill(buffer())],
        Vec::new(),
        vec![signal(semaphore())],
    );
    submit(
        &mut capture,
        3,
        0,
        2,
        3,
        vec![fill(second_buffer())],
        vec![signal(semaphore())],
        Vec::new(),
    );
    submit(
        &mut capture,
        4,
        1,
        3,
        4,
        vec![Command::CopyBuffer {
            source: buffer(),
            destination: second_buffer(),
            regions: vec![BufferCopy {
                source_offset: 0,
                destination_offset: 0,
                size: 16,
            }],
        }],
        Vec::new(),
        Vec::new(),
    );
    capture
}

#[test]
fn sequential_analysis_matches_fresh_analysis_per_frame() {
    let sequential = multi_frame_capture();
    let mut sequential_results = Vec::new();
    for frame in 0..4 {
        sequential_results.push(Frame::build(&sequential, frame).unwrap().unordered);
    }
    for frame in 0..4 {
        let fresh = multi_frame_capture();
        assert_eq!(
            Frame::build(&fresh, frame).unwrap().unordered,
            sequential_results[frame as usize],
            "frame {frame}"
        );
    }
    assert_eq!(
        Frame::build(&sequential, 1).unwrap().unordered,
        sequential_results[1]
    );
    assert!(
        sequential_results[1]
            .iter()
            .any(|span| span.resource == buffer())
    );
    assert!(
        !sequential_results[2]
            .iter()
            .any(|span| span.resource == buffer())
    );
}

#[test]
fn middle_reader_between_two_ordered_readers_still_conflicts_with_cross_queue_write() {
    let mut capture = capture();
    capture.objects.insert(
        id(33),
        Some(0),
        "second-semaphore".to_owned(),
        Object::Semaphore(Semaphore {
            timeline: false,
            initial_value: 0,
        }),
    );
    let read = || Command::CopyBuffer {
        source: buffer(),
        destination: second_buffer(),
        regions: vec![BufferCopy {
            source_offset: 0,
            destination_offset: 0,
            size: 16,
        }],
    };
    submit(
        &mut capture,
        1,
        1,
        0,
        1,
        vec![read()],
        Vec::new(),
        vec![signal(semaphore())],
    );
    submit(
        &mut capture,
        2,
        1,
        0,
        2,
        vec![read()],
        Vec::new(),
        Vec::new(),
    );
    submit(
        &mut capture,
        3,
        1,
        0,
        3,
        vec![read()],
        vec![signal(id(33))],
        Vec::new(),
    );
    submit(
        &mut capture,
        4,
        0,
        0,
        4,
        vec![fill(buffer())],
        vec![signal(semaphore())],
        vec![signal(id(33))],
    );
    assert!(unordered_resources(&capture, 0).contains(&buffer()));
}

#[test]
fn frame_with_more_submissions_than_the_former_node_cap_stays_proven_on_one_queue() {
    let mut capture = capture();
    for sequence in 1..=20_000u64 {
        submit(
            &mut capture,
            sequence,
            0,
            0,
            sequence as u32,
            vec![fill(buffer())],
            Vec::new(),
            Vec::new(),
        );
    }
    let built = Frame::build(&capture, 0).unwrap();
    assert!(built.unordered.is_empty());
    assert!(
        !built
            .warnings
            .iter()
            .any(|warning| warning.contains("node count"))
    );
}

#[test]
fn frame_ops_for_upgrades_cross_frame_acquire_and_accumulates_sparse_binds() {
    let mut capture = capture();
    capture.frame_ops.push(acquire(1, 0, Some(semaphore())));
    capture.frame_ops.push(sparse_bind(2, 0));
    submit(
        &mut capture,
        3,
        0,
        0,
        1,
        vec![fill(buffer())],
        Vec::new(),
        Vec::new(),
    );
    submit(
        &mut capture,
        4,
        0,
        1,
        2,
        vec![fill(buffer())],
        vec![signal(semaphore())],
        Vec::new(),
    );
    assert_eq!(sequences(&capture, 1), vec![1, 2, 4]);
    capture.frame_ops.push(sparse_bind(5, 1));
    assert_eq!(sequences(&capture, 1), vec![1, 2, 4, 5]);
    capture.frame_ops.push(acquire(6, 1, Some(semaphore())));
    assert_eq!(sequences(&capture, 1), vec![2, 4, 5, 6]);
}
