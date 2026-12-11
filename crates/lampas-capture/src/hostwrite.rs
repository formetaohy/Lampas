use lampas_core::ObjectId;
use lampas_model::vulkan::{HostWrite, Object};

use crate::state::{self, Layer, tables};

#[derive(Clone, Copy)]
struct ResourceSpan {
    memory: ObjectId,
    bind: u64,
    size: u64,
}

fn resource_span(resource: ObjectId) -> Option<ResourceSpan> {
    let object = state::object_clone_of(resource)?;
    let (memory, sparse, fallback) = match object {
        Object::Buffer(buffer) => (buffer.memory, buffer.sparse(), buffer.size),
        Object::Image(image) => (image.memory, image.sparse(), 0),
        _ => return None,
    };
    if sparse {
        return None;
    }
    let bind = memory.memory?;
    Some(ResourceSpan {
        memory: bind,
        bind: memory.offset,
        size: memory.size.max(fallback),
    })
}

struct Attributed {
    resource: ObjectId,
    offset: u64,
    memory: ObjectId,
    memory_offset: u64,
    data: Vec<u8>,
}

fn attribute_segment(memory: ObjectId, start: u64, bytes: &[u8], into: &mut Vec<Attributed>) {
    let end = start.saturating_add(bytes.len() as u64);
    let owners: Vec<state::MemoryOwner> = tables()
        .memory_owners_read()
        .get(&memory)
        .cloned()
        .unwrap_or_default();
    let mut covered: Vec<(u64, u64)> = Vec::new();
    for owner in owners {
        let Some(span) = resource_span(owner.resource) else {
            continue;
        };
        if span.memory != memory {
            continue;
        }
        let first = start.max(span.bind);
        let last = end.min(span.bind.saturating_add(span.size));
        if last <= first {
            continue;
        }
        covered.push((first, last));
        let lower = usize::try_from(first - start).unwrap_or(0);
        let upper = usize::try_from(last - start).unwrap_or(0);
        if upper <= lower || upper > bytes.len() {
            continue;
        }
        into.push(Attributed {
            resource: owner.resource,
            offset: first - span.bind,
            memory,
            memory_offset: first,
            data: bytes[lower..upper].to_vec(),
        });
    }
    covered.sort_unstable();
    let mut cursor = start;
    for (first, last) in covered {
        if first > cursor {
            push_uncovered(memory, cursor, first, start, bytes, into);
        }
        cursor = cursor.max(last);
    }
    if end > cursor {
        push_uncovered(memory, cursor, end, start, bytes, into);
    }
}

fn push_uncovered(
    memory: ObjectId,
    first: u64,
    last: u64,
    start: u64,
    bytes: &[u8],
    into: &mut Vec<Attributed>,
) {
    let lower = usize::try_from(first - start).unwrap_or(0);
    let upper = usize::try_from(last - start).unwrap_or(0);
    if upper <= lower || upper > bytes.len() {
        return;
    }
    into.push(Attributed {
        resource: memory,
        offset: first,
        memory,
        memory_offset: first,
        data: bytes[lower..upper].to_vec(),
    });
}

impl Layer {
    pub fn scan_watches(&mut self) {
        let sweep = crate::watch::scan();
        self.commit_sweep(sweep);
    }

    pub fn commit_sweep(&mut self, sweep: crate::watch::Sweep) {
        let mut hits: std::collections::BTreeMap<ObjectId, Vec<(u64, u64)>> =
            std::collections::BTreeMap::new();
        for (memory, start, bytes) in sweep.writes() {
            hits.entry(*memory)
                .or_default()
                .push((*start, start.saturating_add(bytes.len() as u64)));
        }
        for (memory, segments) in hits {
            state::sweep_descriptor_writes_shared(memory, &segments);
        }
        let mut attributed = Vec::new();
        for (memory, start, bytes) in sweep.writes() {
            attribute_segment(*memory, *start, bytes, &mut attributed);
        }
        {
            let mut ranges = tables().host_write_ranges_write();
            for write in &attributed {
                let end = write.memory_offset.saturating_add(write.data.len() as u64);
                ranges.insert(write.memory, write.memory_offset, end);
                crate::dirty::note_memory_write(write.memory, write.memory_offset, end);
                if write.resource != write.memory {
                    crate::dirty::note_write(
                        write.resource,
                        write.offset,
                        write.offset.saturating_add(write.data.len() as u64),
                    );
                }
            }
        }
        for write in attributed {
            self.record_host_write(
                write.resource,
                write.offset,
                write.memory,
                write.memory_offset,
                write.data,
            );
        }
        if !sweep.uncovered.is_empty() {
            self.warning(
                "host writes could not reach the driver mapping because no live mapping covers them, so the device reads stale content there"
                    .to_owned(),
            );
        }
        if !sweep.overlapping.is_empty() {
            self.warning(
                "host writes overlapped ranges the device also wrote and were written back to the shadow, so replay attributes those bytes to the host"
                    .to_owned(),
            );
        }
    }

    fn record_host_write(
        &mut self,
        resource: ObjectId,
        offset: u64,
        memory: ObjectId,
        memory_offset: u64,
        data: Vec<u8>,
    ) {
        if data.is_empty() || !self.capturing() || self.boundary_taken || !self.frame_open {
            return;
        }
        if !self.captures_frame() {
            return;
        }
        self.frame.insert_host(resource);
        self.frame.insert_host(memory);
        let sequence = self.next_sequence();
        self.extend_frame_stream(lampas_model::Record::HostWrite(HostWrite {
            sequence,
            frame_index: self.frame_index,
            resource,
            offset,
            memory,
            memory_offset,
            data,
        }));
    }
}

pub fn finish_memory(memory: ObjectId) -> crate::watch::Sweep {
    let _order = crate::order::submission_order();
    crate::watch::finish(memory)
}
