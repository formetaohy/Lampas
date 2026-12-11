use std::collections::HashSet;
use std::sync::{Mutex, OnceLock};

pub const DEDUP_BLOCK_BYTES: u64 = lampas_model::vulkan::manifest::DEDUP_BLOCK_BYTES;

const DEDUP_SHARDS: usize = 16;

pub struct DedupTable {
    shards: [Mutex<HashSet<[u8; 16]>>; DEDUP_SHARDS],
}

impl DedupTable {
    fn new() -> Self {
        Self {
            shards: std::array::from_fn(|_| Mutex::new(HashSet::new())),
        }
    }

    pub fn insert_if_new(&self, key: &[u8; 16]) -> bool {
        self.shards[key[0] as usize % DEDUP_SHARDS]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(*key)
    }

    fn clear(&self) {
        for shard in &self.shards {
            shard
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clear();
        }
    }
}

pub fn dedup_table() -> &'static DedupTable {
    static TABLE: OnceLock<DedupTable> = OnceLock::new();
    TABLE.get_or_init(DedupTable::new)
}

pub fn reset() {
    dedup_table().clear();
}
