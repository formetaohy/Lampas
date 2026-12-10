use std::path::Path;

use lampas_format::{RecordCursor, ids};
use lampas_model::CommandBlockDecoder;
use lampas_model::vulkan::Command;

use crate::capture::Error;

#[derive(Clone, Copy, Debug)]
pub struct CommandRunEntry {
    pub offset: u64,
    pub commands: u32,
}

pub struct CommandStream {
    cursor: RecordCursor,
    recording: u32,
    remaining: u32,
    block: Option<CommandBlockDecoder>,
}

impl CommandStream {
    pub fn open(path: &Path, recording: u32, entry: CommandRunEntry) -> Result<Self, Error> {
        let cursor = RecordCursor::open(path, entry.offset, u64::MAX)?;
        let mut stream = Self {
            cursor,
            recording,
            remaining: entry.commands,
            block: None,
        };
        stream.expect_header()?;
        Ok(stream)
    }

    pub fn recording(&self) -> u32 {
        self.recording
    }

    pub fn len(&self) -> u32 {
        self.remaining
    }

    pub fn is_empty(&self) -> bool {
        self.remaining == 0
    }

    fn expect_header(&mut self) -> Result<(), Error> {
        let chunk = self.cursor.next_record()?.ok_or(Error::StreamTruncated {
            recording: self.recording,
        })?;
        if chunk.id != ids::COMMAND_BUFFER {
            return Err(Error::StreamOrder {
                recording: self.recording,
                chunk: chunk.id,
            });
        }
        let record = lampas_model::Record::decode(chunk.id, &chunk.data)?;
        let lampas_model::Record::CommandBuffer { recording, .. } = record else {
            return Err(Error::StreamOrder {
                recording: self.recording,
                chunk: chunk.id,
            });
        };
        if recording != self.recording {
            return Err(Error::StreamRecording {
                expected: self.recording,
                found: recording,
            });
        }
        Ok(())
    }

    fn load_block(&mut self) -> Result<bool, Error> {
        let Some(chunk) = self.cursor.next_record()? else {
            return Ok(false);
        };
        if chunk.id != ids::COMMAND {
            return Err(Error::StreamOrder {
                recording: self.recording,
                chunk: chunk.id,
            });
        }
        let decoder = CommandBlockDecoder::new(chunk.data)?;
        if decoder.recording() != self.recording {
            return Err(Error::StreamRecording {
                expected: self.recording,
                found: decoder.recording(),
            });
        }
        if decoder.remaining() == 0 {
            return Ok(true);
        }
        if decoder.remaining() as u32 > self.remaining {
            return Err(Error::StreamCount {
                recording: self.recording,
            });
        }
        self.block = Some(decoder);
        Ok(true)
    }
}

impl Iterator for CommandStream {
    type Item = Result<Command, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        loop {
            if let Some(block) = self.block.as_mut() {
                if let Some(command) = block.next() {
                    self.remaining -= 1;
                    return Some(command.map_err(Error::Model));
                }
                self.block = None;
            }
            match self.load_block() {
                Ok(true) => continue,
                Ok(false) => {
                    return Some(Err(Error::StreamTruncated {
                        recording: self.recording,
                    }));
                }
                Err(error) => return Some(Err(error)),
            }
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining as usize, Some(self.remaining as usize))
    }
}

impl ExactSizeIterator for CommandStream {}
