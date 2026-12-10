use std::collections::BTreeSet;

use lampas_format::{Category, ChunkSpool, ids};
use lampas_model::{COMMAND_BLOCK_TARGET_BYTES, CommandBlockEncoder, CommandBlockScanner};

use crate::oracle::Error;

pub struct BlockWriter {
    encoder: CommandBlockEncoder,
    recording: u32,
    pub commands: u32,
}

impl BlockWriter {
    pub fn new(recording: u32) -> Self {
        Self {
            encoder: CommandBlockEncoder::with_capacity(recording, COMMAND_BLOCK_TARGET_BYTES),
            recording,
            commands: 0,
        }
    }

    pub fn emit(&mut self, spool: &mut ChunkSpool, body: &[u8]) -> Result<(), Error> {
        if self.encoder.commands() > 0 && self.encoder.bytes() >= COMMAND_BLOCK_TARGET_BYTES {
            self.seal(spool)?;
        }
        self.encoder.emit(|writer| writer.bytes(body));
        self.commands = self.commands.saturating_add(1);
        Ok(())
    }

    pub fn seal(&mut self, spool: &mut ChunkSpool) -> Result<(), Error> {
        if self.encoder.commands() == 0 {
            return Ok(());
        }
        let encoder = std::mem::replace(
            &mut self.encoder,
            CommandBlockEncoder::with_capacity(self.recording, COMMAND_BLOCK_TARGET_BYTES),
        );
        let payload = encoder.finish();
        spool.push(ids::COMMAND, Category::Command, &payload)?;
        Ok(())
    }
}

pub fn splice_block(
    payload: &[u8],
    spool: &mut ChunkSpool,
    recording: u32,
    base: u32,
    deletions: &BTreeSet<u32>,
    writer: &mut BlockWriter,
) -> Result<u32, Error> {
    let (scanner, block_recording) = CommandBlockScanner::new(payload).map_err(Error::Model)?;
    if block_recording != recording {
        return Err(Error::Model(lampas_model::Error::UnknownTag {
            kind: "command block recording",
            value: block_recording,
        }));
    }
    let mut scanned = 0u32;
    for (ordinal, entry) in scanner.enumerate() {
        let entry = entry.map_err(Error::Model)?;
        scanned = scanned.saturating_add(1);
        if deletions.contains(&(base + ordinal as u32)) {
            continue;
        }
        writer.emit(spool, &entry[4..])?;
    }
    Ok(scanned)
}

pub fn ordinal_remap(
    total_actions: &BTreeSet<u32>,
    kept_actions: &BTreeSet<u32>,
    ordinal: u32,
) -> Option<u32> {
    if !kept_actions.contains(&ordinal) && total_actions.contains(&ordinal) {
        return None;
    }
    let deleted_below = total_actions
        .iter()
        .filter(|candidate| **candidate < ordinal && !kept_actions.contains(*candidate))
        .count() as u32;
    Some(ordinal - deleted_below)
}
