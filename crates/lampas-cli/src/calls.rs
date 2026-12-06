use std::collections::BTreeSet;

use lampas_frame::{Capture, FrameOp};

pub struct Call<'a> {
    pub sequence: u64,
    pub queue: u32,
    pub recording: u32,
    pub depth: u32,
    pub command: &'a lampas_model::vulkan::Command,
}

pub fn visit<'a>(capture: &'a Capture, sink: &mut impl FnMut(Call<'a>)) {
    for operation in &capture.frame_ops {
        let FrameOp::Submit(submission) = operation else {
            continue;
        };
        for recording in &submission.command_buffers {
            let mut visited = BTreeSet::new();
            walk(
                capture,
                submission.sequence,
                submission.queue,
                recording.recording,
                0,
                &mut visited,
                sink,
            );
        }
    }
}

fn walk<'a>(
    capture: &'a Capture,
    sequence: u64,
    queue: u32,
    recording: u32,
    depth: u32,
    visited: &mut BTreeSet<u32>,
    sink: &mut impl FnMut(Call<'a>),
) {
    if !visited.insert(recording) {
        return;
    }
    let Some(commands) = capture.commands(recording) else {
        visited.remove(&recording);
        return;
    };
    for command in commands {
        sink(Call {
            sequence,
            queue,
            recording,
            depth,
            command,
        });
        if let lampas_model::vulkan::Command::ExecuteCommands { command_buffers } = command {
            for child in command_buffers {
                walk(
                    capture,
                    sequence,
                    queue,
                    child.recording,
                    depth + 1,
                    visited,
                    sink,
                );
            }
        }
    }
    visited.remove(&recording);
}

pub fn text(capture: &Capture) -> String {
    let mut output = String::from("seq queue depth call\n");
    let mut count = 0usize;
    visit(capture, &mut |call| {
        output.push_str(&format!(
            "{} q{} {} {}\n",
            call.sequence, call.queue, call.depth, call.command
        ));
        count += 1;
    });
    if count == 0 {
        output.push_str("calls 0\n");
    }
    output
}
