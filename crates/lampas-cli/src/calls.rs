use std::borrow::Cow;
use std::collections::BTreeSet;

use lampas_frame::{Capture, CommandStream, FrameOp};

pub struct Call<'a> {
    pub sequence: u64,
    pub queue: u32,
    pub recording: u32,
    pub depth: u32,
    pub command: Cow<'a, lampas_model::vulkan::Command>,
}

struct WalkFrame {
    recording: u32,
    depth: u32,
    stream: CommandStream,
    pending: Vec<lampas_model::vulkan::Recording>,
    next_child: usize,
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
            walk(
                capture,
                submission.sequence,
                submission.queue,
                recording.recording,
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
    root: u32,
    sink: &mut impl FnMut(&Call),
) -> Result<(), lampas_frame::Error> {
    if !capture.recordings.contains_key(&root) {
        return Ok(());
    }
    let mut visited = BTreeSet::new();
    visited.insert(root);
    let mut stack = vec![WalkFrame {
        recording: root,
        depth: 0,
        stream: capture.command_stream(root)?,
        pending: Vec::new(),
        next_child: 0,
    }];
    while !stack.is_empty() {
        let child = {
            let frame = stack
                .last_mut()
                .expect("lampas call walk stack is non-empty");
            if frame.next_child < frame.pending.len() {
                let child = frame.pending[frame.next_child].recording;
                let depth = frame.depth.saturating_add(1);
                frame.next_child += 1;
                Some((child, depth))
            } else {
                None
            }
        };
        if let Some((child, depth)) = child {
            if visited.contains(&child) || !capture.recordings.contains_key(&child) {
                continue;
            }
            visited.insert(child);
            stack.push(WalkFrame {
                recording: child,
                depth,
                stream: capture.command_stream(child)?,
                pending: Vec::new(),
                next_child: 0,
            });
            continue;
        }
        let exited = {
            let frame = stack
                .last_mut()
                .expect("lampas call walk stack is non-empty");
            match frame.stream.next_command() {
                None => true,
                Some(command) => {
                    let command = command?;
                    let pending = match &*command {
                        lampas_model::vulkan::Command::ExecuteCommands { command_buffers } => {
                            command_buffers.clone()
                        }
                        _ => Vec::new(),
                    };
                    sink(&Call {
                        sequence,
                        queue,
                        recording: frame.recording,
                        depth: frame.depth,
                        command,
                    });
                    frame.pending = pending;
                    frame.next_child = 0;
                    false
                }
            }
        };
        if exited {
            let frame = stack.pop().expect("lampas call walk stack is non-empty");
            visited.remove(&frame.recording);
        }
    }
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
