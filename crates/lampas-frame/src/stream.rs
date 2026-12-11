use std::path::Path;
use std::sync::Arc;

use lampas_format::{RecordCursor, ids};
use lampas_model::CommandBlockDecoder;
use lampas_model::vulkan::Command;

use crate::capture::Error;

#[derive(Clone, Copy, Debug)]
pub struct CommandRunEntry {
    pub offset: u64,
    pub commands: u32,
}

enum Source {
    File {
        cursor: RecordCursor,
        block: Option<CommandBlockDecoder>,
    },
    Memory {
        commands: Arc<Vec<Command>>,
        position: usize,
    },
}

pub struct CommandStream {
    source: Source,
    recording: u32,
    remaining: u32,
}

impl CommandStream {
    pub fn open(path: &Path, recording: u32, entry: CommandRunEntry) -> Result<Self, Error> {
        let cursor = RecordCursor::open(path, entry.offset, u64::MAX)?;
        let mut stream = Self {
            source: Source::File {
                cursor,
                block: None,
            },
            recording,
            remaining: entry.commands,
        };
        stream.expect_header()?;
        Ok(stream)
    }

    pub fn cached(recording: u32, commands: Arc<Vec<Command>>) -> Self {
        let remaining = u32::try_from(commands.len()).unwrap_or(u32::MAX);
        Self {
            source: Source::Memory {
                commands,
                position: 0,
            },
            recording,
            remaining,
        }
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
        let Source::File { cursor, .. } = &mut self.source else {
            return Ok(());
        };
        let chunk = cursor.next_record()?.ok_or(Error::StreamTruncated {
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

    fn load_block(
        cursor: &mut RecordCursor,
        recording: u32,
        remaining: u32,
    ) -> Result<Option<CommandBlockDecoder>, Error> {
        loop {
            let Some(chunk) = cursor.next_record()? else {
                return Ok(None);
            };
            if chunk.id != ids::COMMAND {
                return Err(Error::StreamOrder {
                    recording,
                    chunk: chunk.id,
                });
            }
            let decoder = CommandBlockDecoder::new(chunk.data)?;
            if decoder.recording() != recording {
                return Err(Error::StreamRecording {
                    expected: recording,
                    found: decoder.recording(),
                });
            }
            if decoder.remaining() == 0 {
                continue;
            }
            if decoder.remaining() as u32 > remaining {
                return Err(Error::StreamCount { recording });
            }
            return Ok(Some(decoder));
        }
    }
}

impl Iterator for CommandStream {
    type Item = Result<Command, Error>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.remaining == 0 {
            return None;
        }
        match &mut self.source {
            Source::Memory { commands, position } => {
                let command = commands.get(*position).cloned()?;
                *position += 1;
                self.remaining = self.remaining.saturating_sub(1);
                Some(Ok(command))
            }
            Source::File { cursor, block } => loop {
                if let Some(active) = block.as_mut() {
                    if let Some(command) = active.next() {
                        self.remaining -= 1;
                        return Some(command.map_err(Error::Model));
                    }
                    *block = None;
                }
                match Self::load_block(cursor, self.recording, self.remaining) {
                    Ok(Some(decoder)) => {
                        *block = Some(decoder);
                        continue;
                    }
                    Ok(None) => {
                        return Some(Err(Error::StreamTruncated {
                            recording: self.recording,
                        }));
                    }
                    Err(error) => return Some(Err(error)),
                }
            },
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        (self.remaining as usize, Some(self.remaining as usize))
    }
}

impl ExactSizeIterator for CommandStream {}
