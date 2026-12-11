use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{OnceLock, RwLock};

use lampas_core::ObjectId;
use lampas_model::vulkan::{DescriptorContent, DescriptorKind};

use crate::state::{self, DescriptorWrite, DescriptorWriteTable};

const MAX_FIELD_SCAN: u64 = 64;
const MAX_PROBE_BYTES: u64 = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum FieldRole {
    Address,
    Range,
    Format,
}

#[derive(Clone, Copy, Debug)]
struct Field {
    offset: u64,
    role: FieldRole,
    width: u64,
}

#[derive(Default)]
struct KindLayout {
    fields: BTreeMap<(u64, FieldRole), u64>,
    conflicts: BTreeSet<(u64, FieldRole)>,
}

fn layouts() -> &'static RwLock<BTreeMap<u8, KindLayout>> {
    static LAYOUTS: OnceLock<RwLock<BTreeMap<u8, KindLayout>>> = OnceLock::new();
    LAYOUTS.get_or_init(|| RwLock::new(BTreeMap::new()))
}

fn read_u64(bytes: &[u8], offset: u64) -> Option<u64> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(8)?;
    let slice = bytes.get(start..end)?;
    Some(u64::from_le_bytes(slice.try_into().ok()?))
}

fn read_u32(bytes: &[u8], offset: u64) -> Option<u32> {
    let start = usize::try_from(offset).ok()?;
    let end = start.checked_add(4)?;
    let slice = bytes.get(start..end)?;
    Some(u32::from_le_bytes(slice.try_into().ok()?))
}

fn read_field(bytes: &[u8], field: Field) -> Option<u64> {
    match field.width {
        8 => read_u64(bytes, field.offset),
        _ => read_u32(bytes, field.offset).map(u64::from),
    }
}

fn buffer_device_address(buffer: ObjectId) -> Option<u64> {
    let handle = state::tables().handles().handle(buffer)?;
    state::tables()
        .addresses_read()
        .buffer_address_of_handle
        .get(&handle)
        .copied()
}

fn structure_device_address(structure: ObjectId) -> Option<u64> {
    state::tables()
        .addresses_read()
        .acceleration_structures
        .iter()
        .find(|(_, candidate)| **candidate == structure)
        .map(|(address, _)| *address)
}

fn expected_values(content: &DescriptorContent) -> Vec<(u64, FieldRole)> {
    match content {
        DescriptorContent::Buffer {
            buffer,
            offset,
            size,
        } => {
            let mut expected = Vec::new();
            if let Some(address) = buffer_device_address(*buffer) {
                expected.push((address.saturating_add(*offset), FieldRole::Address));
            }
            if *size != 0 && *size != u64::MAX {
                expected.push((*size, FieldRole::Range));
            }
            expected
        }
        DescriptorContent::TexelBufferRange {
            buffer,
            offset,
            size,
            format,
        } => {
            let mut expected = Vec::new();
            if let Some(address) = buffer_device_address(*buffer) {
                expected.push((address.saturating_add(*offset), FieldRole::Address));
            }
            if *size != 0 && *size != u64::MAX {
                expected.push((*size, FieldRole::Range));
            }
            if *format != 0 {
                expected.push((u64::from(*format), FieldRole::Format));
            }
            expected
        }
        DescriptorContent::AccelerationStructure {
            acceleration_structure,
        } => structure_device_address(*acceleration_structure)
            .filter(|address| *address != 0)
            .map(|address| vec![(address, FieldRole::Address)])
            .unwrap_or_default(),
        _ => Vec::new(),
    }
}

fn learn(kind: DescriptorKind, content: &DescriptorContent, bytes: &[u8]) {
    let expected = expected_values(content);
    if expected.is_empty() {
        return;
    }
    let scan_len = (bytes.len() as u64).min(MAX_FIELD_SCAN);
    let mut observations: Vec<(u64, FieldRole, u64)> = Vec::new();
    for (value, role) in expected {
        if value == 0 {
            continue;
        }
        let width = match role {
            FieldRole::Format => 4,
            _ => 8,
        };
        let mut hits = Vec::new();
        let mut position = 0u64;
        while position.saturating_add(width) <= scan_len {
            let field = Field {
                offset: position,
                role,
                width,
            };
            if read_field(bytes, field) == Some(value) {
                hits.push(position);
            }
            position += 1;
        }
        if hits.len() == 1 {
            observations.push((hits[0], role, width));
        }
    }
    if observations.is_empty() {
        return;
    }
    let mut table = layouts()
        .write()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let layout = table.entry(kind.code()).or_default();
    for (offset, role, width) in observations {
        let key = (offset, role);
        if layout.conflicts.contains(&key) {
            continue;
        }
        if let Some(existing) = layout.fields.get(&key) {
            if *existing != width {
                layout.fields.remove(&key);
                layout.conflicts.insert(key);
            }
            continue;
        }
        let occupied = layout
            .fields
            .keys()
            .any(|(other, other_role)| *other == offset && *other_role != role);
        if occupied {
            layout.conflicts.insert(key);
            continue;
        }
        layout.fields.insert(key, width);
    }
}

pub fn observe_write(kind: DescriptorKind, content: &DescriptorContent, bytes: &[u8]) {
    learn(kind, content, bytes);
}

fn fields_of(kind: DescriptorKind) -> Vec<Field> {
    let table = layouts()
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    table
        .get(&kind.code())
        .map(|layout| {
            layout
                .fields
                .iter()
                .map(|((offset, role), width)| Field {
                    offset: *offset,
                    role: *role,
                    width: *width,
                })
                .collect()
        })
        .unwrap_or_default()
}

enum Verdict {
    Exact,
    Repurposed(DescriptorContent),
    Foreign,
}

fn classify(
    kind: DescriptorKind,
    content: &DescriptorContent,
    blob: &[u8],
    candidate: &[u8],
) -> Verdict {
    if blob == candidate {
        return Verdict::Exact;
    }
    if blob.len() != candidate.len() {
        return Verdict::Foreign;
    }
    let fields = fields_of(kind);
    if fields.is_empty() {
        return Verdict::Foreign;
    }
    let covered = |position: u64| {
        fields
            .iter()
            .any(|field| position >= field.offset && position < field.offset + field.width)
    };
    for position in 0..blob.len() {
        if blob[position] != candidate[position] && !covered(position as u64) {
            return Verdict::Foreign;
        }
    }
    match re_resolve(content, candidate, &fields) {
        Some(content) => Verdict::Repurposed(content),
        None => Verdict::Foreign,
    }
}

fn re_resolve(
    content: &DescriptorContent,
    candidate: &[u8],
    fields: &[Field],
) -> Option<DescriptorContent> {
    let value_of = |role: FieldRole| -> Option<u64> {
        let field = fields.iter().find(|field| field.role == role)?;
        read_field(candidate, *field)
    };
    match content {
        DescriptorContent::Buffer { size, .. } => {
            let address = value_of(FieldRole::Address)?;
            let (buffer, offset) = state::buffer_at_address(address)?;
            let range = value_of(FieldRole::Range).unwrap_or(*size);
            Some(DescriptorContent::Buffer {
                buffer,
                offset,
                size: range,
            })
        }
        DescriptorContent::TexelBufferRange { size, format, .. } => {
            let address = value_of(FieldRole::Address)?;
            let (buffer, offset) = state::buffer_at_address(address)?;
            let range = value_of(FieldRole::Range).unwrap_or(*size);
            let resolved_format = value_of(FieldRole::Format)
                .and_then(|value| u32::try_from(value).ok())
                .unwrap_or(*format);
            Some(DescriptorContent::TexelBufferRange {
                buffer,
                offset,
                size: range,
                format: resolved_format,
            })
        }
        DescriptorContent::AccelerationStructure { .. } => {
            let address = value_of(FieldRole::Address)?;
            let structure = state::acceleration_structure_at_address(address)?;
            Some(DescriptorContent::AccelerationStructure {
                acceleration_structure: structure,
            })
        }
        _ => None,
    }
}

fn blob_zero(bytes: &[u8]) -> bool {
    bytes.iter().all(|byte| *byte == 0)
}

struct CatalogEntry {
    size: u64,
    kind: DescriptorKind,
    content: DescriptorContent,
    bytes: Vec<u8>,
}

struct Catalog {
    entries: Vec<CatalogEntry>,
    prefixed: HashMap<u64, Vec<usize>>,
    unprefixed: Vec<usize>,
}

impl Catalog {
    fn build(table: &DescriptorWriteTable) -> Self {
        let mut catalog = Catalog {
            entries: Vec::new(),
            prefixed: HashMap::new(),
            unprefixed: Vec::new(),
        };
        for write in table.writes.values() {
            if write.bytes.is_empty() || blob_zero(&write.bytes) {
                continue;
            }
            let position = catalog.entries.len();
            catalog.entries.push(CatalogEntry {
                size: write.size,
                kind: write.kind,
                content: write.content.clone(),
                bytes: write.bytes.clone(),
            });
            let prefix = write
                .bytes
                .get(..8)
                .and_then(|head| head.try_into().ok())
                .map(u64::from_le_bytes)
                .filter(|value| *value != 0);
            match prefix {
                Some(value) => catalog.prefixed.entry(value).or_default().push(position),
                None => catalog.unprefixed.push(position),
            }
        }
        catalog
    }

    fn candidates(&self, prefix: u64) -> Vec<usize> {
        let mut found: Vec<usize> = self.prefixed.get(&prefix).cloned().unwrap_or_default();
        found.extend(self.unprefixed.iter().copied());
        found
    }
}

fn subtract(ranges: &mut Vec<(u64, u64)>, start: u64, end: u64) {
    let mut kept = Vec::with_capacity(ranges.len());
    for &(lo, hi) in ranges.iter() {
        if hi <= start || lo >= end {
            kept.push((lo, hi));
            continue;
        }
        if lo < start {
            kept.push((lo, start));
        }
        if hi > end {
            kept.push((end, hi));
        }
    }
    *ranges = kept;
}

fn overlaps_existing(table: &DescriptorWriteTable, memory: ObjectId, start: u64, end: u64) -> bool {
    table
        .writes
        .range((memory, 0)..(memory, end))
        .any(|((_, offset), write)| *offset < end && offset.saturating_add(write.size) > start)
}

pub fn apply_sweep(table: &mut DescriptorWriteTable, memory: ObjectId, segments: &[(u64, u64)]) {
    let has_entries = table
        .writes
        .range((memory, 0)..=(memory, u64::MAX))
        .next()
        .is_some();
    if has_entries {
        table.descriptor_memories.insert(memory);
    }
    let gated = table.descriptor_memories.contains(&memory);
    let opaque_hit = segments
        .iter()
        .any(|&(start, end)| table.opaque_intersects(memory, start, end));
    if !has_entries && !opaque_hit && !gated {
        for &(start, end) in segments {
            table.opaque_insert(memory, start, end);
        }
        table.descriptor_memories.insert(memory);
        return;
    }
    let mut touched = false;
    for &(start, end) in segments {
        if end <= start {
            continue;
        }
        touched = true;
        let overlapped: Vec<(ObjectId, u64)> = table
            .writes
            .range((memory, 0)..(memory, end))
            .filter(|((_, offset), write)| {
                offset.saturating_add(write.size) > start && *offset < end
            })
            .map(|(key, _)| *key)
            .collect();
        let mut unexplained: Vec<(u64, u64)> = vec![(start, end)];
        for key in overlapped {
            let Some(write) = table.writes.get(&key).cloned() else {
                continue;
            };
            let entry_start = key.1;
            let entry_end = entry_start.saturating_add(write.size);
            let lower = entry_start.max(start);
            let upper = entry_end.min(end);
            if upper <= lower {
                continue;
            }
            let verdict = match crate::watch::read_shadow(memory, entry_start, write.size) {
                Some(candidate) => (
                    classify(write.kind, &write.content, &write.bytes, &candidate),
                    candidate,
                ),
                None => (Verdict::Foreign, Vec::new()),
            };
            match verdict.0 {
                Verdict::Exact => {
                    subtract(&mut unexplained, lower, upper);
                }
                Verdict::Repurposed(content) => {
                    if let Some(entry) = table.writes.get_mut(&key) {
                        entry.content = content;
                        entry.bytes = verdict.1;
                    }
                    subtract(&mut unexplained, lower, upper);
                }
                Verdict::Foreign => {
                    table.molest(memory, entry_start, entry_end);
                    table.writes.remove(&key);
                }
            }
        }
        for (lo, hi) in unexplained {
            table.opaque_insert(memory, lo, hi);
        }
    }
    if touched {
        table.generation = table.generation.saturating_add(1);
    }
}

pub fn probe_region(table: &mut DescriptorWriteTable, memory: ObjectId, start: u64, end: u64) {
    if end <= start || end - start > MAX_PROBE_BYTES {
        return;
    }
    if !table.descriptor_memories.contains(&memory) {
        return;
    }
    let catalog = Catalog::build(table);
    if catalog.entries.is_empty() {
        return;
    }
    let mut position = start;
    let mut inserted = false;
    while position < end {
        let mut advance = 1u64;
        if let Some(head) = crate::watch::read_shadow(memory, position, 8) {
            let prefix = u64::from_le_bytes(head.try_into().expect("probe prefix"));
            let candidates = catalog.candidates(prefix);
            for entry_index in candidates {
                let entry = &catalog.entries[entry_index];
                if entry.size == 0 {
                    continue;
                }
                let entry_end = position.saturating_add(entry.size);
                if entry_end > end {
                    continue;
                }
                if overlaps_existing(table, memory, position, entry_end) {
                    continue;
                }
                let Some(candidate) = crate::watch::read_shadow(memory, position, entry.size)
                else {
                    continue;
                };
                let verdict = classify(entry.kind, &entry.content, &entry.bytes, &candidate);
                match verdict {
                    Verdict::Exact => {
                        insert_propagated(
                            table,
                            memory,
                            position,
                            entry.size,
                            entry.kind,
                            entry.content.clone(),
                            candidate,
                        );
                        inserted = true;
                        advance = entry.size.max(1);
                        break;
                    }
                    Verdict::Repurposed(content) => {
                        insert_propagated(
                            table, memory, position, entry.size, entry.kind, content, candidate,
                        );
                        inserted = true;
                        advance = entry.size.max(1);
                        break;
                    }
                    Verdict::Foreign => {}
                }
            }
        }
        position = position.saturating_add(advance);
    }
    if inserted {
        table.generation = table.generation.saturating_add(1);
    }
}

fn insert_propagated(
    table: &mut DescriptorWriteTable,
    memory: ObjectId,
    offset: u64,
    size: u64,
    kind: DescriptorKind,
    content: DescriptorContent,
    bytes: Vec<u8>,
) {
    if bytes.is_empty() {
        return;
    }
    let end = offset.saturating_add(size);
    table.opaque_clip(memory, offset, end);
    table.heal(memory, offset, end);
    table.writes.insert(
        (memory, offset),
        DescriptorWrite {
            size,
            kind,
            content,
            bytes,
        },
    );
}
