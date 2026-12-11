use std::fmt;

pub const MAX_CHUNK_BYTES: u64 = 1 << 30;
pub const END_PAYLOAD_LEN: u32 = 24;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct ChunkId(u32);

pub const fn chunk_id(name: &[u8; 4]) -> ChunkId {
    ChunkId(u32::from_le_bytes([name[0], name[1], name[2], name[3]]))
}

impl ChunkId {
    pub const fn from_raw(raw: u32) -> Self {
        Self(raw)
    }

    pub const fn raw(self) -> u32 {
        self.0
    }

    pub const fn bytes(self) -> [u8; 4] {
        self.0.to_le_bytes()
    }
}

impl fmt::Display for ChunkId {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let bytes = self.bytes();
        for byte in bytes {
            if byte.is_ascii_graphic() {
                formatter.write_str(&(byte as char).to_string())?;
            } else {
                write!(formatter, "\\x{byte:02x}")?;
            }
        }
        Ok(())
    }
}

pub mod ids {
    use super::{ChunkId, chunk_id};

    pub const CAPTURE_INFO: ChunkId = chunk_id(b"CINF");
    pub const INSTANCE: ChunkId = chunk_id(b"INST");
    pub const PHYSICAL_DEVICE: ChunkId = chunk_id(b"PHYS");
    pub const DEVICE: ChunkId = chunk_id(b"DEVI");
    pub const OBJECT_CREATED: ChunkId = chunk_id(b"OBJC");
    pub const OBJECT_DESTROYED: ChunkId = chunk_id(b"OBJD");
    pub const OBJECT_NAMED: ChunkId = chunk_id(b"OBJN");
    pub const OBJECT_MEMORY: ChunkId = chunk_id(b"OBJM");
    pub const BUFFER_ADDRESS: ChunkId = chunk_id(b"BADR");
    pub const DESCRIPTOR_WRITE: ChunkId = chunk_id(b"DSET");
    pub const DESCRIPTOR_BUFFER_SET: ChunkId = chunk_id(b"DSBF");
    pub const IMAGE_STATE: ChunkId = chunk_id(b"IMGS");
    pub const IMAGE_MEMORY: ChunkId = chunk_id(b"IMMM");
    pub const CONTENT: ChunkId = chunk_id(b"CONT");
    pub const CONTENT_HEADER: ChunkId = chunk_id(b"CNTH");
    pub const CONTENT_SUMMARY: ChunkId = chunk_id(b"CNTS");
    pub const QUEUE: ChunkId = chunk_id(b"QUEU");
    pub const WARNING: ChunkId = chunk_id(b"WARN");
    pub const COMMAND_BUFFER: ChunkId = chunk_id(b"CMDB");
    pub const COMMAND: ChunkId = chunk_id(b"COMD");
    pub const SUBMIT: ChunkId = chunk_id(b"SUBM");
    pub const ACQUIRE: ChunkId = chunk_id(b"ACQU");
    pub const PRESENT: ChunkId = chunk_id(b"PRES");
    pub const FRAME_BEGIN: ChunkId = chunk_id(b"FRMB");
    pub const FRAME_END: ChunkId = chunk_id(b"FRME");
    pub const QUERY_RESULT: ChunkId = chunk_id(b"QRES");
    pub const QUERY_CLOCK: ChunkId = chunk_id(b"QCLK");
    pub const CAPTURE_OVERHEAD: ChunkId = chunk_id(b"OVER");
    pub const HOST_EVENT: ChunkId = chunk_id(b"HEVT");
    pub const QUERY_POOL_RESET: ChunkId = chunk_id(b"QRST");
    pub const SHADER_GROUP_HANDLES: ChunkId = chunk_id(b"SGHH");
    pub const ACCELERATION_STRUCTURE_BUILDS: ChunkId = chunk_id(b"ABLD");
    pub const REPLAY_BLOCKER: ChunkId = chunk_id(b"BLKR");
    pub const COMMAND_INDEX: ChunkId = chunk_id(b"RIDX");
    pub const SPARSE_BIND: ChunkId = chunk_id(b"SPRS");
    pub const SPARSE_IMAGE_MEMORY: ChunkId = chunk_id(b"SPIM");
    pub const SPARSE_BUFFER_MEMORY: ChunkId = chunk_id(b"SPBM");
    pub const HOST_IMAGE: ChunkId = chunk_id(b"HIMG");
    pub const HOST_WRITE: ChunkId = chunk_id(b"HWRM");
    pub const INDIRECT2_LAYOUT: ChunkId = chunk_id(b"TRI2");
    pub const EVENT_STATES: ChunkId = chunk_id(b"EVST");
    pub const DEDUP_BLOCK: ChunkId = chunk_id(b"DEDB");
    pub const DEDUP_INDEX: ChunkId = chunk_id(b"DEDI");
    pub const SECTION_DIRECTORY: ChunkId = chunk_id(b"SDIR");
    pub const END: ChunkId = chunk_id(b"END ");

    pub const KNOWN: [ChunkId; 45] = [
        CAPTURE_INFO,
        INSTANCE,
        PHYSICAL_DEVICE,
        DEVICE,
        OBJECT_CREATED,
        OBJECT_DESTROYED,
        OBJECT_NAMED,
        OBJECT_MEMORY,
        BUFFER_ADDRESS,
        DESCRIPTOR_WRITE,
        DESCRIPTOR_BUFFER_SET,
        IMAGE_STATE,
        IMAGE_MEMORY,
        CONTENT,
        CONTENT_HEADER,
        CONTENT_SUMMARY,
        QUEUE,
        WARNING,
        COMMAND_BUFFER,
        COMMAND,
        SUBMIT,
        ACQUIRE,
        PRESENT,
        FRAME_BEGIN,
        FRAME_END,
        QUERY_RESULT,
        QUERY_CLOCK,
        CAPTURE_OVERHEAD,
        HOST_EVENT,
        QUERY_POOL_RESET,
        SHADER_GROUP_HANDLES,
        ACCELERATION_STRUCTURE_BUILDS,
        REPLAY_BLOCKER,
        COMMAND_INDEX,
        SPARSE_BIND,
        SPARSE_IMAGE_MEMORY,
        SPARSE_BUFFER_MEMORY,
        HOST_IMAGE,
        HOST_WRITE,
        INDIRECT2_LAYOUT,
        EVENT_STATES,
        DEDUP_BLOCK,
        DEDUP_INDEX,
        SECTION_DIRECTORY,
        END,
    ];
}
