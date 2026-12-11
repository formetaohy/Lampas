use lampas_core::{GraphicsApi, ObjectId};
use lampas_frame::{Capture, FrameOp};
use lampas_model::vulkan::{Command, Recording, Submission, SubmissionKind};

fn id(raw: u32) -> ObjectId {
    ObjectId::from_raw(raw)
}

fn recording_of(raw: u32) -> Recording {
    Recording {
        buffer: id(1000 + raw),
        recording: raw,
    }
}

fn execute(children: &[u32]) -> Command {
    Command::ExecuteCommands {
        command_buffers: children.iter().copied().map(recording_of).collect(),
    }
}

fn dispatch() -> Command {
    Command::Dispatch { x: 1, y: 1, z: 1 }
}

fn capture_with(roots: &[u32], seeded: &[(u32, Vec<Command>)]) -> Capture {
    let mut capture = Capture::blank(GraphicsApi::Vulkan);
    for (recording, commands) in seeded {
        capture.seed_commands(*recording, id(1000 + recording), commands.clone());
    }
    capture.frame_ops.push(FrameOp::Submit(Submission {
        sequence: 7,
        queue: 0,
        frame_index: 0,
        descriptor_sequence: 0,
        kind: SubmissionKind::Submit,
        command_buffers: roots.iter().copied().map(recording_of).collect(),
        waits: vec![],
        signals: vec![],
        fence: ObjectId::NONE,
    }));
    capture
}

fn visited(capture: &Capture) -> Vec<(u32, u32)> {
    let mut seen = Vec::new();
    lampas_cli::calls::visit(capture, 0, &mut |call| {
        seen.push((call.recording, call.depth));
    })
    .unwrap();
    seen
}

#[test]
fn calls_walk_deep_chain_without_recursion() {
    let depth_count = 30_000u32;
    let mut seeded = Vec::new();
    for recording in 0..depth_count {
        let commands = if recording + 1 < depth_count {
            vec![execute(&[recording + 1])]
        } else {
            vec![dispatch()]
        };
        seeded.push((recording, commands));
    }
    let capture = capture_with(&[0], &seeded);
    let seen = visited(&capture);
    assert_eq!(seen.len(), depth_count as usize);
    assert_eq!(seen.first(), Some(&(0, 0)));
    assert_eq!(seen.last(), Some(&(depth_count - 1, depth_count - 1)));
    for (index, (recording, depth)) in seen.iter().enumerate() {
        assert_eq!(*recording, index as u32);
        assert_eq!(*depth, index as u32);
    }
}

#[test]
fn calls_walk_skips_cycle_edge() {
    let capture = capture_with(
        &[1],
        &[
            (1, vec![execute(&[2])]),
            (2, vec![execute(&[3])]),
            (3, vec![execute(&[1]), dispatch()]),
        ],
    );
    assert_eq!(visited(&capture), vec![(1, 0), (2, 1), (3, 2), (3, 2)]);
}

#[test]
fn calls_walk_revisits_diamond_child_after_exit() {
    let capture = capture_with(
        &[1],
        &[
            (1, vec![execute(&[2, 3])]),
            (2, vec![execute(&[4])]),
            (3, vec![execute(&[4])]),
            (4, vec![dispatch()]),
        ],
    );
    assert_eq!(
        visited(&capture),
        vec![(1, 0), (2, 1), (4, 2), (3, 1), (4, 2)]
    );
}

#[test]
fn calls_walk_expands_children_before_next_command() {
    let capture = capture_with(
        &[1],
        &[(1, vec![execute(&[2]), dispatch()]), (2, vec![dispatch()])],
    );
    assert_eq!(visited(&capture), vec![(1, 0), (2, 1), (1, 0)]);
}
