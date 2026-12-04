use std::ffi::OsString;
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use lampas_core::GraphicsApi;
use lampas_core::binary::Writer as PayloadWriter;
use xxhash_rust::xxh3::Xxh3;

use crate::chunk::ids;
use crate::error::Error;
use crate::stream::{CHUNK_HEADER_LEN, ChunkStream};

pub const MAGIC: [u8; 8] = *b"LAMPACAP";
pub const HEADER_LEN: usize = 16;

pub struct CaptureWriter {
    file: Option<BufWriter<File>>,
    temporary: PathBuf,
    destination: PathBuf,
    hasher: Xxh3,
    chunk_count: u64,
    finished: bool,
}

impl CaptureWriter {
    pub fn create(destination: &Path, api: GraphicsApi) -> Result<Self, Error> {
        if destination.exists() {
            return Err(Error::DestinationExists(destination.to_owned()));
        }
        let mut temporary = OsString::from(destination.as_os_str());
        temporary.push(".part");
        let temporary = PathBuf::from(temporary);
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temporary)?;
        let mut writer = Self {
            file: Some(BufWriter::new(file)),
            temporary,
            destination: destination.to_owned(),
            hasher: Xxh3::new(),
            chunk_count: 0,
            finished: false,
        };
        let mut header = Vec::with_capacity(HEADER_LEN);
        header.extend_from_slice(&MAGIC);
        header.extend_from_slice(&lampas_core::FORMAT_VERSION.to_le_bytes());
        header.push(api.code());
        header.extend_from_slice(&[0, 0, 0]);
        writer.write_hashed(&header)?;
        Ok(writer)
    }

    pub fn append(&mut self, stream: &ChunkStream) -> Result<(), Error> {
        self.write_hashed(stream.bytes())?;
        self.chunk_count += u64::from(stream.chunk_count());
        Ok(())
    }

    pub fn finish(mut self) -> Result<PathBuf, Error> {
        let mut payload = PayloadWriter::new();
        payload.u64(self.chunk_count);
        payload.bytes(&self.hasher.digest128().to_le_bytes());
        let payload = payload.finish();
        let stored_len = u32::try_from(payload.len()).expect("end marker fits");
        let mut header = Vec::with_capacity(CHUNK_HEADER_LEN);
        header.extend_from_slice(&ids::END.raw().to_le_bytes());
        header.push(0);
        header.extend_from_slice(&[0, 0, 0]);
        header.extend_from_slice(&stored_len.to_le_bytes());
        header.extend_from_slice(&stored_len.to_le_bytes());
        header.extend_from_slice(&xxhash_rust::xxh3::xxh3_64(&payload).to_le_bytes());
        let mut file = self.file.take().expect("capture writer is open");
        file.write_all(&header)?;
        file.write_all(&payload)?;
        file.flush()?;
        file.get_ref().sync_all()?;
        drop(file);
        if self.destination.exists() {
            return Err(Error::DestinationExists(self.destination.clone()));
        }
        std::fs::rename(&self.temporary, &self.destination)?;
        self.finished = true;
        Ok(self.destination.clone())
    }

    fn write_hashed(&mut self, bytes: &[u8]) -> Result<(), Error> {
        let file = self.file.as_mut().expect("capture writer is open");
        file.write_all(bytes)?;
        self.hasher.update(bytes);
        Ok(())
    }
}

impl Drop for CaptureWriter {
    fn drop(&mut self) {
        if !self.finished {
            self.file.take();
            let _ = std::fs::remove_file(&self.temporary);
        }
    }
}
