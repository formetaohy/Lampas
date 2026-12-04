use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use lampas_core::GraphicsApi;
use lampas_core::binary::Reader as PayloadReader;
use xxhash_rust::xxh3::Xxh3;

use crate::chunk::{ChunkId, END_PAYLOAD_LEN, MAX_CHUNK_BYTES, ids};
use crate::error::Error;
use crate::stream::{CHUNK_HEADER_LEN, FLAG_COMPRESSED};
use crate::validate::CaptureStats;
use crate::writer::{HEADER_LEN, MAGIC};

pub struct Chunk {
    pub id: ChunkId,
    pub data: Vec<u8>,
}

pub struct CaptureReader {
    file: BufReader<File>,
    api: GraphicsApi,
    hasher: Xxh3,
    chunks: u64,
    raw_bytes: u64,
    stored_bytes: u64,
    compressed_chunks: u64,
    finished: bool,
}

impl CaptureReader {
    pub fn open(path: &Path) -> Result<Self, Error> {
        let file = File::open(path)?;
        let mut reader = BufReader::new(file);
        let mut header = [0u8; HEADER_LEN];
        read_exact(&mut reader, &mut header)?;
        if header[..8] != MAGIC {
            return Err(Error::Magic(header[..8].try_into().expect("magic")));
        }
        let version = u32::from_le_bytes([header[8], header[9], header[10], header[11]]);
        if version != lampas_core::FORMAT_VERSION {
            return Err(Error::Version {
                found: version,
                expected: lampas_core::FORMAT_VERSION,
            });
        }
        let api = GraphicsApi::from_code(header[12]).ok_or(Error::Api(header[12]))?;
        let mut hasher = Xxh3::new();
        hasher.update(&header);
        Ok(Self {
            file: reader,
            api,
            hasher,
            chunks: 0,
            raw_bytes: 0,
            stored_bytes: 0,
            compressed_chunks: 0,
            finished: false,
        })
    }

    pub fn api(&self) -> GraphicsApi {
        self.api
    }

    pub fn stats(&self) -> CaptureStats {
        CaptureStats {
            api: self.api,
            chunks: self.chunks,
            raw_bytes: self.raw_bytes,
            stored_bytes: self.stored_bytes,
            compressed_chunks: self.compressed_chunks,
        }
    }

    pub fn next_chunk(&mut self) -> Result<Option<Chunk>, Error> {
        self.read_next(false)
    }

    pub fn next_chunk_metadata(&mut self) -> Result<Option<Chunk>, Error> {
        self.read_next(true)
    }

    fn read_next(&mut self, metadata: bool) -> Result<Option<Chunk>, Error> {
        loop {
            if self.finished {
                return Ok(None);
            }
            let mut raw_header = [0u8; CHUNK_HEADER_LEN];
            read_exact(&mut self.file, &mut raw_header)?;
            let id = ChunkId::from_raw(u32::from_le_bytes([
                raw_header[0],
                raw_header[1],
                raw_header[2],
                raw_header[3],
            ]));
            let flags = raw_header[4];
            if raw_header[5..8] != [0, 0, 0] || flags & !FLAG_COMPRESSED != 0 {
                return Err(Error::ChunkFlags { id });
            }
            let stored_len =
                u32::from_le_bytes([raw_header[8], raw_header[9], raw_header[10], raw_header[11]]);
            let raw_len = u32::from_le_bytes([
                raw_header[12],
                raw_header[13],
                raw_header[14],
                raw_header[15],
            ]);
            let checksum = u64::from_le_bytes([
                raw_header[16],
                raw_header[17],
                raw_header[18],
                raw_header[19],
                raw_header[20],
                raw_header[21],
                raw_header[22],
                raw_header[23],
            ]);
            if id == ids::END {
                if flags != 0 || stored_len != END_PAYLOAD_LEN || raw_len != END_PAYLOAD_LEN {
                    return Err(Error::PayloadOverflow { id });
                }
                return self.finish(checksum, raw_len);
            }
            if u64::from(stored_len) > MAX_CHUNK_BYTES || u64::from(raw_len) > MAX_CHUNK_BYTES {
                return Err(Error::ChunkTooLarge {
                    id,
                    size: u64::from(stored_len.max(raw_len)),
                });
            }
            self.hasher.update(&raw_header);
            if metadata && id == ids::CONTENT {
                self.skip_payload(stored_len)?;
                self.chunks += 1;
                self.raw_bytes += u64::from(raw_len);
                self.stored_bytes += u64::from(stored_len);
                if flags & FLAG_COMPRESSED != 0 {
                    self.compressed_chunks += 1;
                }
                continue;
            }
            let mut stored = vec![0u8; stored_len as usize];
            read_exact(&mut self.file, &mut stored)?;
            self.hasher.update(&stored);
            let data = if flags & FLAG_COMPRESSED != 0 {
                self.compressed_chunks += 1;
                zstd::bulk::decompress(&stored, raw_len as usize)?
            } else {
                stored
            };
            if data.len() != raw_len as usize {
                return Err(Error::PayloadOverflow { id });
            }
            if xxhash_rust::xxh3::xxh3_64(&data) != checksum {
                return Err(Error::Checksum { id });
            }
            self.chunks += 1;
            self.raw_bytes += u64::from(raw_len);
            self.stored_bytes += u64::from(stored_len);
            return Ok(Some(Chunk { id, data }));
        }
    }

    fn skip_payload(&mut self, stored_len: u32) -> Result<(), Error> {
        let mut remaining = u64::from(stored_len);
        let mut scratch = [0u8; 64 * 1024];
        while remaining > 0 {
            let length = remaining.min(scratch.len() as u64) as usize;
            read_exact(&mut self.file, &mut scratch[..length])?;
            self.hasher.update(&scratch[..length]);
            remaining -= length as u64;
        }
        Ok(())
    }

    fn finish(&mut self, checksum: u64, raw_len: u32) -> Result<Option<Chunk>, Error> {
        let mut payload = [0u8; END_PAYLOAD_LEN as usize];
        if raw_len as usize != payload.len() {
            return Err(Error::PayloadOverflow { id: ids::END });
        }
        read_exact(&mut self.file, &mut payload)?;
        if xxhash_rust::xxh3::xxh3_64(&payload) != checksum {
            return Err(Error::Checksum { id: ids::END });
        }
        let mut trailing = [0u8; 1];
        if self.file.read(&mut trailing)? != 0 {
            return Err(Error::TrailingData);
        }
        let mut reader = PayloadReader::new(&payload);
        let declared = reader.u64()?;
        let mut digest = [0u8; 16];
        for byte in &mut digest {
            *byte = reader.u8()?;
        }
        reader.finish()?;
        if declared != self.chunks {
            return Err(Error::ChunkCount {
                declared,
                actual: self.chunks,
            });
        }
        if self.hasher.digest128().to_le_bytes() != digest {
            return Err(Error::HashMismatch);
        }
        self.finished = true;
        Ok(None)
    }
}

fn read_exact(reader: &mut BufReader<File>, buffer: &mut [u8]) -> Result<(), Error> {
    reader.read_exact(buffer).map_err(|error| {
        if error.kind() == std::io::ErrorKind::UnexpectedEof {
            Error::MissingEnd
        } else {
            Error::Io(error)
        }
    })
}
