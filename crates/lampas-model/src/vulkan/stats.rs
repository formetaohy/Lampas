use lampas_core::binary::{Reader, Writer};

use crate::error::Result;

#[derive(Clone, Copy, Debug, Default)]
pub struct CaptureOverhead {
    pub session_nanos: u64,
    pub content_nanos: u64,
    pub content_snapshots: u32,
    pub readback_bytes: u64,
    pub record_nanos: u64,
    pub record_commands: u64,
}

impl CaptureOverhead {
    pub fn encode(&self, writer: &mut Writer) {
        writer.u64(self.session_nanos);
        writer.u64(self.content_nanos);
        writer.u32(self.content_snapshots);
        writer.u64(self.readback_bytes);
        writer.u64(self.record_nanos);
        writer.u64(self.record_commands);
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(Self {
            session_nanos: reader.u64()?,
            content_nanos: reader.u64()?,
            content_snapshots: reader.u32()?,
            readback_bytes: reader.u64()?,
            record_nanos: reader.u64()?,
            record_commands: reader.u64()?,
        })
    }
}
