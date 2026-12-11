use std::borrow::Cow;
use std::collections::BTreeSet;

use lampas_frame::{Capture, FrameOp};

pub struct Call<'a> {
    pub sequence: u64,
    pub queue: u32,
    pub recording: u32,
    pub depth: u32,
    pub command: Cow<'a, lampas_model::vulkan::Command>,
}

pub fn visit(
    capture: &Capture,
    frame: u32,
    sink: &mut impl FnMut(&Call),
) -> Result<(), lampas_frame::Error> {
    for operation in capture.frame_ops_for(frame) {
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
            )?;
        }
    }
    Ok(())
}

fn walk(
    capture: &Capture,
    sequence: u64,
    queue: u32,
    recording: u32,
    depth: u32,
    visited: &mut BTreeSet<u32>,
    sink: &mut impl FnMut(&Call),
) -> Result<(), lampas_frame::Error> {
    if !visited.insert(recording) || !capture.recordings.contains_key(&recording) {
        return Ok(());
    }
    let mut stream = capture.command_stream(recording)?;
    while let Some(command) = stream.next_command() {
        let command = command?;
        let children = match &*command {
            lampas_model::vulkan::Command::ExecuteCommands { command_buffers } => {
                command_buffers.clone()
            }
            _ => Vec::new(),
        };
        sink(&Call {
            sequence,
            queue,
            recording,
            depth,
            command,
        });
        for child in children {
            walk(
                capture,
                sequence,
                queue,
                child.recording,
                depth + 1,
                visited,
                sink,
            )?;
        }
    }
    visited.remove(&recording);
    Ok(())
}

pub fn text(capture: &Capture, frame: u32) -> Result<String, lampas_frame::Error> {
    let mut output = String::from("seq queue depth call\n");
    let mut count = 0usize;
    visit(capture, frame, &mut |call| {
        output.push_str(&format!(
            "{} q{} {} {}\n",
            call.sequence, call.queue, call.depth, call.command
        ));
        count += 1;
    })?;
    if count == 0 {
        output.push_str("calls 0\n");
    }
    Ok(output)
}
