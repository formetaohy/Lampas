use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use lampas_frame::{Capture, FrameOp};
use lampas_model::vulkan::Command;

use crate::oracle::Error;

pub struct CapturePlan {
    pub capture: Capture,
    pub roots: Vec<u32>,
    pub children: BTreeMap<u32, BTreeSet<u32>>,
    pub closures: BTreeMap<u32, BTreeSet<u32>>,
}

impl CapturePlan {
    pub fn load(path: &Path) -> Result<Self, Error> {
        let capture = Capture::load_metadata(path).map_err(Error::Frame)?;
        let mut roots: Vec<u32> = Vec::new();
        let mut seen = BTreeSet::new();
        for operation in capture.frame_ops_for(capture.frame_index().unwrap_or(0)) {
            if let FrameOp::Submit(submission) = operation {
                for recording in &submission.command_buffers {
                    if seen.insert(recording.recording) {
                        roots.push(recording.recording);
                    }
                }
            }
        }
        let mut children: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for recording in capture.recordings.keys().copied().collect::<Vec<_>>() {
            let mut set = BTreeSet::new();
            if let Ok(stream) = capture.command_stream(recording) {
                for command in stream {
                    let Ok(command) = command else {
                        break;
                    };
                    if let Command::ExecuteCommands { command_buffers } = command {
                        for child in command_buffers {
                            set.insert(child.recording);
                        }
                    }
                }
            }
            children.insert(recording, set);
        }
        let mut closures: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
        for root in capture.recordings.keys() {
            let mut closure = BTreeSet::new();
            let mut pending = vec![*root];
            while let Some(recording) = pending.pop() {
                if !closure.insert(recording) {
                    continue;
                }
                if let Some(set) = children.get(&recording) {
                    pending.extend(set.iter().copied());
                }
            }
            closure.remove(root);
            closures.insert(*root, closure);
        }
        Ok(Self {
            capture,
            roots,
            children,
            closures,
        })
    }

    pub fn frame(&self) -> u32 {
        self.capture.frame_index().unwrap_or(0)
    }

    pub fn kept(&self, kept_roots: &BTreeSet<u32>) -> BTreeSet<u32> {
        let mut kept = BTreeSet::new();
        for root in kept_roots {
            kept.insert(*root);
            if let Some(closure) = self.closures.get(root) {
                kept.extend(closure.iter().copied());
            }
        }
        kept
    }

    pub fn recording_bytes(&self) -> u64 {
        let mut total = 0u64;
        for recording in self.capture.recordings.keys() {
            total = total.saturating_add(u64::from(self.capture.command_count(*recording)));
        }
        total
    }
}
