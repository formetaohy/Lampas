use std::collections::BTreeSet;

use lampas_frame::{Capture, FrameOp};

pub struct Call {
    pub sequence: u64,
    pub queue: u32,
    pub recording: u32,
    pub depth: u32,
    pub label: String,
}

pub fn collect(capture: &Capture) -> Vec<Call> {
    let mut calls = Vec::new();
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
                &mut calls,
            );
        }
    }
    calls
}

fn walk(
    capture: &Capture,
    sequence: u64,
    queue: u32,
    recording: u32,
    depth: u32,
    visited: &mut BTreeSet<u32>,
    calls: &mut Vec<Call>,
) {
    if !visited.insert(recording) {
        return;
    }
    let Some(commands) = capture.commands(recording) else {
        visited.remove(&recording);
        return;
    };
    for command in commands {
        calls.push(Call {
            sequence,
            queue,
            recording,
            depth,
            label: humanize(&format!("{command:?}")),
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
                    calls,
                );
            }
        }
    }
    visited.remove(&recording);
}

fn humanize(label: &str) -> String {
    let mut output = String::with_capacity(label.len());
    let mut rest = label;
    while let Some(position) = rest.find("ObjectId(") {
        output.push_str(&rest[..position]);
        let tail = &rest[position + "ObjectId(".len()..];
        match tail.find(')') {
            Some(end) if end > 0 && tail[..end].bytes().all(|byte| byte.is_ascii_digit()) => {
                output.push('#');
                output.push_str(&tail[..end]);
                rest = &tail[end + 1..];
            }
            _ => {
                output.push_str("ObjectId(");
                rest = tail;
            }
        }
    }
    output.push_str(rest);
    output
}

pub fn text(capture: &Capture) -> String {
    let mut output = String::new();
    for call in collect(capture) {
        output.push_str(&format!(
            "{:>6} q{:<3} {}{}\n",
            call.sequence,
            call.queue,
            "  ".repeat(call.depth as usize),
            call.label
        ));
    }
    if output.is_empty() {
        output.push_str("no recorded command buffers were submitted in this frame\n");
    }
    output
}

#[derive(serde::Serialize)]
pub struct CallJson {
    pub submission: u64,
    pub queue: u32,
    pub recording: u32,
    pub depth: u32,
    pub command: String,
}

pub fn json(capture: &Capture) -> Vec<CallJson> {
    collect(capture)
        .into_iter()
        .map(|call| CallJson {
            submission: call.sequence,
            queue: call.queue,
            recording: call.recording,
            depth: call.depth,
            command: call.label,
        })
        .collect()
}
