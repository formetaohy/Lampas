use ash::vk::{self, Handle};
use lampas_core::ObjectKind;
use lampas_model::vulkan::command::{
    put_buffer_barrier, put_image_barrier, put_memory_barrier, put_object, tag,
};
use lampas_model::vulkan::{BufferBarrier, ImageBarrier, MemoryBarrier};

use crate::emit::{emit_command, handle_of, note_layout_transfer, note_query, reset_queries};
use crate::state::{self, RecordingState, RecordingUpdate, tables};

fn memory_barrier_two(barrier: &vk::MemoryBarrier2<'_>) -> MemoryBarrier {
    MemoryBarrier {
        source_stage: barrier.src_stage_mask.as_raw(),
        source_access: barrier.src_access_mask.as_raw(),
        destination_stage: barrier.dst_stage_mask.as_raw(),
        destination_access: barrier.dst_access_mask.as_raw(),
    }
}

fn memory_barrier_one(
    barrier: &vk::MemoryBarrier,
    source_stage: u64,
    destination_stage: u64,
) -> MemoryBarrier {
    MemoryBarrier {
        source_stage,
        source_access: u64::from(barrier.src_access_mask.as_raw()),
        destination_stage,
        destination_access: u64::from(barrier.dst_access_mask.as_raw()),
    }
}

pub fn image_barrier_two(barrier: &vk::ImageMemoryBarrier2<'_>) -> ImageBarrier {
    let image = if barrier.image.is_null() {
        None
    } else {
        Some(state::object_id_of(
            ObjectKind::Image,
            handle_of(barrier.image),
        ))
    };
    ImageBarrier {
        image,
        old_layout: barrier.old_layout.as_raw() as u32,
        new_layout: barrier.new_layout.as_raw() as u32,
        range: crate::emit::subresource_range(&barrier.subresource_range),
        source_stage: barrier.src_stage_mask.as_raw(),
        source_access: barrier.src_access_mask.as_raw(),
        destination_stage: barrier.dst_stage_mask.as_raw(),
        destination_access: barrier.dst_access_mask.as_raw(),
        source_queue_family: barrier.src_queue_family_index,
        destination_queue_family: barrier.dst_queue_family_index,
    }
}

fn image_barrier_one(
    barrier: &vk::ImageMemoryBarrier,
    source_stage: u64,
    destination_stage: u64,
) -> ImageBarrier {
    let image = if barrier.image.is_null() {
        None
    } else {
        Some(state::object_id_of(
            ObjectKind::Image,
            handle_of(barrier.image),
        ))
    };
    ImageBarrier {
        image,
        old_layout: barrier.old_layout.as_raw() as u32,
        new_layout: barrier.new_layout.as_raw() as u32,
        range: crate::emit::subresource_range(&barrier.subresource_range),
        source_stage,
        source_access: u64::from(barrier.src_access_mask.as_raw()),
        destination_stage,
        destination_access: u64::from(barrier.dst_access_mask.as_raw()),
        source_queue_family: barrier.src_queue_family_index,
        destination_queue_family: barrier.dst_queue_family_index,
    }
}

pub fn buffer_barrier_two(barrier: &vk::BufferMemoryBarrier2<'_>) -> BufferBarrier {
    BufferBarrier {
        buffer: if barrier.buffer.is_null() {
            None
        } else {
            Some(state::object_id_of(
                ObjectKind::Buffer,
                handle_of(barrier.buffer),
            ))
        },
        offset: barrier.offset,
        size: barrier.size,
        source_stage: barrier.src_stage_mask.as_raw(),
        source_access: barrier.src_access_mask.as_raw(),
        destination_stage: barrier.dst_stage_mask.as_raw(),
        destination_access: barrier.dst_access_mask.as_raw(),
        source_queue_family: barrier.src_queue_family_index,
        destination_queue_family: barrier.dst_queue_family_index,
    }
}

fn buffer_barrier_one(
    barrier: &vk::BufferMemoryBarrier,
    source_stage: u64,
    destination_stage: u64,
) -> BufferBarrier {
    BufferBarrier {
        buffer: if barrier.buffer.is_null() {
            None
        } else {
            Some(state::object_id_of(
                ObjectKind::Buffer,
                handle_of(barrier.buffer),
            ))
        },
        offset: barrier.offset,
        size: barrier.size,
        source_stage,
        source_access: u64::from(barrier.src_access_mask.as_raw()),
        destination_stage,
        destination_access: u64::from(barrier.dst_access_mask.as_raw()),
        source_queue_family: barrier.src_queue_family_index,
        destination_queue_family: barrier.dst_queue_family_index,
    }
}

pub fn note_image_barrier(state: &mut RecordingState, barrier: &ImageBarrier) {
    if let Some(image) = barrier.image {
        state.updates.push(RecordingUpdate::Layout {
            image,
            range: barrier.range,
            layout: barrier.new_layout,
        });
    }
    note_layout_transfer(
        state,
        barrier.image,
        barrier.source_queue_family,
        barrier.destination_queue_family,
    );
    if let Some(image) = barrier.image.filter(|image| !image.is_none()) {
        state.use_resource(image);
    }
}

pub fn note_buffer_barrier(state: &mut RecordingState, barrier: &BufferBarrier) {
    note_layout_transfer(
        state,
        barrier.buffer,
        barrier.source_queue_family,
        barrier.destination_queue_family,
    );
    if let Some(buffer) = barrier.buffer.filter(|buffer| !buffer.is_none()) {
        state.use_resource(buffer);
    }
}

fn dependency_two(info: &vk::DependencyInfo<'_>) -> u32 {
    info.dependency_flags.as_raw()
}

pub fn address_range_barriers(
    info: &vk::DependencyInfo<'_>,
) -> Vec<crate::address::MemoryRangeBarrier> {
    let mut result = Vec::new();
    let mut node = info.p_next;
    while !node.is_null() {
        #[repr(C)]
        struct Header {
            s_type: i32,
            p_next: *const std::ffi::c_void,
        }
        let header = unsafe { &*(node.cast::<Header>()) };
        if header.s_type == crate::address::STRUCTURE_TYPE_MEMORY_RANGE_BARRIERS_INFO {
            let info_node = unsafe { &*(node.cast::<crate::address::MemoryRangeBarriersInfo>()) };
            let count = info_node.memory_range_barrier_count as usize;
            if !info_node.p_memory_range_barriers.is_null() && count != 0 {
                let barriers =
                    unsafe { std::slice::from_raw_parts(info_node.p_memory_range_barriers, count) };
                result.extend_from_slice(barriers);
            }
        }
        node = header.p_next;
    }
    result
}

pub fn address_buffer_barrier(
    barrier: &crate::address::MemoryRangeBarrier,
) -> Option<BufferBarrier> {
    let slice = crate::emit::transfer::resolve_slice(
        barrier.address_range.address,
        "a memory range barrier",
    )?;
    Some(BufferBarrier {
        buffer: Some(slice.buffer),
        offset: slice.offset,
        size: barrier.address_range.size,
        source_stage: barrier.src_stage_mask.as_raw(),
        source_access: barrier.src_access_mask.as_raw(),
        destination_stage: barrier.dst_stage_mask.as_raw(),
        destination_access: barrier.dst_access_mask.as_raw(),
        source_queue_family: barrier.src_queue_family_index,
        destination_queue_family: barrier.dst_queue_family_index,
    })
}

pub fn pipeline_barrier2(entry: &crate::state::RecordingEntry, info: &vk::DependencyInfo<'_>) {
    if !tables().capturing() {
        return;
    }
    let memories: &[vk::MemoryBarrier2<'_>] = if info.p_memory_barriers.is_null() {
        &[]
    } else {
        unsafe {
            std::slice::from_raw_parts(info.p_memory_barriers, info.memory_barrier_count as usize)
        }
    };
    let buffers: &[vk::BufferMemoryBarrier2<'_>] = if info.p_buffer_memory_barriers.is_null() {
        &[]
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_buffer_memory_barriers,
                info.buffer_memory_barrier_count as usize,
            )
        }
    };
    let images: &[vk::ImageMemoryBarrier2<'_>] = if info.p_image_memory_barriers.is_null() {
        &[]
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_image_memory_barriers,
                info.image_memory_barrier_count as usize,
            )
        }
    };
    let address_barriers: Vec<BufferBarrier> = address_range_barriers(info)
        .iter()
        .filter_map(address_buffer_barrier)
        .collect();
    let dependency_flags = dependency_two(info);
    emit_command(entry, |state, writer| {
        writer.u8(tag::BARRIER);
        writer.u32(dependency_flags);
        writer.u8(1);
        writer
            .count(memories.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in memories {
            put_memory_barrier(writer, &memory_barrier_two(barrier));
        }
        writer
            .count(buffers.len() + address_barriers.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in buffers {
            let translated = buffer_barrier_two(barrier);
            put_buffer_barrier(writer, &translated);
            note_buffer_barrier(state, &translated);
        }
        for translated in &address_barriers {
            put_buffer_barrier(writer, translated);
            note_buffer_barrier(state, translated);
        }
        writer
            .count(images.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in images {
            let translated = image_barrier_two(barrier);
            put_image_barrier(writer, &translated);
            note_image_barrier(state, &translated);
        }
    });
}

pub fn pipeline_barrier(
    entry: &crate::state::RecordingEntry,
    source_stage: vk::PipelineStageFlags,
    destination_stage: vk::PipelineStageFlags,
    dependency_flags: vk::DependencyFlags,
    memory_barrier_count: u32,
    memory_barriers: *const vk::MemoryBarrier,
    buffer_barrier_count: u32,
    buffer_barriers: *const vk::BufferMemoryBarrier,
    image_barrier_count: u32,
    image_barriers: *const vk::ImageMemoryBarrier,
) {
    if !tables().capturing() {
        return;
    }
    let source_stage = source_stage.as_raw() as u64;
    let destination_stage = destination_stage.as_raw() as u64;
    let memories: &[vk::MemoryBarrier] = if memory_barriers.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(memory_barriers, memory_barrier_count as usize) }
    };
    let buffers: &[vk::BufferMemoryBarrier] = if buffer_barriers.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(buffer_barriers, buffer_barrier_count as usize) }
    };
    let images: &[vk::ImageMemoryBarrier] = if image_barriers.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(image_barriers, image_barrier_count as usize) }
    };
    let dependency_flags = dependency_flags.as_raw();
    emit_command(entry, |state, writer| {
        writer.u8(tag::BARRIER);
        writer.u32(dependency_flags);
        writer.u8(0);
        writer
            .count(memories.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in memories {
            put_memory_barrier(
                writer,
                &memory_barrier_one(barrier, source_stage, destination_stage),
            );
        }
        writer
            .count(buffers.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in buffers {
            let translated = buffer_barrier_one(barrier, source_stage, destination_stage);
            put_buffer_barrier(writer, &translated);
            note_buffer_barrier(state, &translated);
        }
        writer
            .count(images.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in images {
            let translated = image_barrier_one(barrier, source_stage, destination_stage);
            put_image_barrier(writer, &translated);
            note_image_barrier(state, &translated);
        }
    });
}

fn execute_query_transfer_writes(
    pool: lampas_core::ObjectId,
    count: u32,
    stride: u64,
    flags: vk::QueryResultFlags,
) -> u64 {
    let width = if flags.contains(vk::QueryResultFlags::TYPE_64) {
        8u64
    } else {
        4u64
    };
    let counters = match crate::state::object_clone_of(pool) {
        Some(lampas_model::vulkan::Object::QueryPool(pool)) => Some(u64::from(pool.counters())),
        _ => None,
    };
    match counters {
        Some(counters) if counters != 0 => {
            let availability = flags.contains(vk::QueryResultFlags::WITH_STATUS_KHR)
                || flags.contains(vk::QueryResultFlags::WITH_AVAILABILITY);
            let slot = width * counters + if availability { width } else { 0 };
            u64::from(count.saturating_sub(1))
                .saturating_mul(stride)
                .saturating_add(slot)
        }
        _ => u64::from(count.saturating_sub(1))
            .saturating_mul(stride)
            .saturating_add(8),
    }
}

pub fn reset_query_pool(
    entry: &crate::state::RecordingEntry,
    query_pool: vk::QueryPool,
    first: u32,
    count: u32,
) {
    if !tables().capturing() {
        return;
    }
    let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    emit_command(entry, |state, writer| {
        writer.u8(tag::RESET_QUERY_POOL);
        put_object(writer, pool);
        writer.u32(first);
        writer.u32(count);
        reset_queries(state, pool, first, count);
    });
}

pub fn begin_query(
    entry: &crate::state::RecordingEntry,
    query_pool: vk::QueryPool,
    query: u32,
    flags: vk::QueryControlFlags,
    index: u32,
) {
    if !tables().capturing() {
        return;
    }
    let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    let flags = flags.as_raw();
    emit_command(entry, |state, writer| {
        writer.u8(tag::BEGIN_QUERY);
        put_object(writer, pool);
        writer.u32(query);
        writer.u32(flags);
        writer.u32(index);
        note_query(state, pool, [query]);
    });
}

pub fn end_query(
    entry: &crate::state::RecordingEntry,
    query_pool: vk::QueryPool,
    query: u32,
    index: u32,
) {
    if !tables().capturing() {
        return;
    }
    let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    emit_command(entry, |state, writer| {
        writer.u8(tag::END_QUERY);
        put_object(writer, pool);
        writer.u32(query);
        writer.u32(index);
        note_query(state, pool, [query]);
    });
}

pub fn write_timestamp(
    entry: &crate::state::RecordingEntry,
    stage: u64,
    query_pool: vk::QueryPool,
    query: u32,
    sync2: bool,
) {
    if !tables().capturing() {
        return;
    }
    let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    emit_command(entry, |state, writer| {
        writer.u8(tag::WRITE_TIMESTAMP);
        writer.u64(stage);
        put_object(writer, pool);
        writer.u32(query);
        writer.u8(u8::from(sync2));
        note_query(state, pool, [query]);
    });
}

pub fn copy_query_pool_results(
    entry: &crate::state::RecordingEntry,
    query_pool: vk::QueryPool,
    first: u32,
    count: u32,
    destination: vk::Buffer,
    offset: vk::DeviceSize,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) {
    if !tables().capturing() {
        return;
    }
    let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(destination));
    let bytes = execute_query_transfer_writes(pool, count, stride, flags);
    let flags = flags.as_raw();
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_QUERY_POOL_RESULTS);
        put_object(writer, pool);
        writer.u32(first);
        writer.u32(count);
        put_object(writer, buffer);
        writer.u64(offset);
        writer.u64(stride);
        writer.u32(flags);
        if !buffer.is_none() {
            state.transfer_writes.push(crate::state::WriteNote::bytes(
                buffer,
                offset,
                offset.saturating_add(bytes),
            ));
        }
        state.use_resource(buffer);
    });
}

pub fn copy_query_pool_results_memory(
    entry: &crate::state::RecordingEntry,
    query_pool: vk::QueryPool,
    first: u32,
    count: u32,
    destination: lampas_model::vulkan::BufferSlice,
    stride: u64,
    flags: vk::QueryResultFlags,
) {
    if !tables().capturing() || destination.buffer.is_none() {
        return;
    }
    let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    let buffer = destination.buffer;
    let bytes = execute_query_transfer_writes(pool, count, stride, flags);
    let flags = flags.as_raw();
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_QUERY_POOL_RESULTS_MEMORY);
        put_object(writer, pool);
        writer.u32(first);
        writer.u32(count);
        lampas_model::vulkan::command::put_buffer_slice(writer, &destination);
        writer.u64(stride);
        writer.u32(flags);
        state.transfer_writes.push(crate::state::WriteNote::bytes(
            buffer,
            destination.offset,
            destination.offset.saturating_add(bytes),
        ));
        state.use_resource(buffer);
    });
}

pub fn set_event(entry: &crate::state::RecordingEntry, event: vk::Event, stage: u64) {
    if !tables().capturing() {
        return;
    }
    let event = state::object_id_of(ObjectKind::Event, handle_of(event));
    emit_command(entry, |_state, writer| {
        writer.u8(tag::SET_EVENT);
        put_object(writer, event);
        writer.bool(false);
        writer.u32(0);
        writer.u64(stage);
        writer.u64(0);
        writer
            .count(0)
            .expect("lampas barrier count fits the capture format");
        writer
            .count(0)
            .expect("lampas barrier count fits the capture format");
        writer
            .count(0)
            .expect("lampas barrier count fits the capture format");
    });
}

pub fn set_event2(
    entry: &crate::state::RecordingEntry,
    event: vk::Event,
    info: &vk::DependencyInfo<'_>,
) {
    if !tables().capturing() {
        return;
    }
    let event = state::object_id_of(ObjectKind::Event, handle_of(event));
    let address_barriers: Vec<BufferBarrier> = address_range_barriers(info)
        .iter()
        .filter_map(address_buffer_barrier)
        .collect();
    emit_command(entry, |state, writer| {
        let memories = memory_two_slice(info);
        let buffers = buffer_two_slice(info);
        let images = image_two_slice(info);
        writer.u8(tag::SET_EVENT);
        put_object(writer, event);
        writer.bool(true);
        writer.u32(info.dependency_flags.as_raw());
        writer.u64(0);
        writer.u64(0);
        writer
            .count(memories.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in memories {
            put_memory_barrier(writer, &memory_barrier_two(barrier));
        }
        writer
            .count(buffers.len() + address_barriers.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in buffers {
            put_buffer_barrier(writer, &buffer_barrier_two(barrier));
        }
        for barrier in &address_barriers {
            put_buffer_barrier(writer, barrier);
        }
        writer
            .count(images.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in images {
            put_image_barrier(writer, &image_barrier_two(barrier));
        }
        for barrier in images {
            note_image_barrier(state, &image_barrier_two(barrier));
        }
        for barrier in buffers {
            note_buffer_barrier(state, &buffer_barrier_two(barrier));
        }
        for barrier in &address_barriers {
            note_buffer_barrier(state, barrier);
        }
    });
}

pub fn reset_event(
    entry: &crate::state::RecordingEntry,
    event: vk::Event,
    stage: u64,
    sync2: bool,
) {
    if !tables().capturing() {
        return;
    }
    let event = state::object_id_of(ObjectKind::Event, handle_of(event));
    emit_command(entry, |_state, writer| {
        writer.u8(tag::RESET_EVENT);
        put_object(writer, event);
        writer.u64(stage);
        writer.bool(sync2);
    });
}

pub fn wait_events(
    entry: &crate::state::RecordingEntry,
    event_count: u32,
    events: *const vk::Event,
    source_stage: vk::PipelineStageFlags,
    destination_stage: vk::PipelineStageFlags,
    memory_barrier_count: u32,
    memory_barriers: *const vk::MemoryBarrier,
    buffer_barrier_count: u32,
    buffer_barriers: *const vk::BufferMemoryBarrier,
    image_barrier_count: u32,
    image_barriers: *const vk::ImageMemoryBarrier,
) {
    if !tables().capturing() {
        return;
    }
    let events: &[vk::Event] = if events.is_null() || event_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(events, event_count as usize) }
    };
    let source = source_stage.as_raw() as u64;
    let destination = destination_stage.as_raw() as u64;
    let memories: &[vk::MemoryBarrier] = if memory_barriers.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(memory_barriers, memory_barrier_count as usize) }
    };
    let buffers: &[vk::BufferMemoryBarrier] = if buffer_barriers.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(buffer_barriers, buffer_barrier_count as usize) }
    };
    let images: &[vk::ImageMemoryBarrier] = if image_barriers.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(image_barriers, image_barrier_count as usize) }
    };
    emit_command(entry, |state, writer| {
        writer.u8(tag::WAIT_EVENTS);
        writer.bool(false);
        writer
            .count(events.len())
            .expect("lampas event count fits the capture format");
        for event in events {
            put_object(
                writer,
                state::object_id_of(ObjectKind::Event, handle_of(*event)),
            );
        }
        writer
            .count(1)
            .expect("lampas dependency count fits the capture format");
        writer.u32(0);
        writer.u64(source);
        writer.u64(destination);
        writer
            .count(memories.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in memories {
            put_memory_barrier(writer, &memory_barrier_one(barrier, source, destination));
        }
        writer
            .count(buffers.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in buffers {
            put_buffer_barrier(writer, &buffer_barrier_one(barrier, source, destination));
        }
        writer
            .count(images.len())
            .expect("lampas barrier count fits the capture format");
        for barrier in images {
            put_image_barrier(writer, &image_barrier_one(barrier, source, destination));
        }
        for barrier in images {
            note_image_barrier(state, &image_barrier_one(barrier, source, destination));
        }
        for barrier in buffers {
            note_buffer_barrier(state, &buffer_barrier_one(barrier, source, destination));
        }
    });
}

pub fn wait_events2(
    entry: &crate::state::RecordingEntry,
    event_count: u32,
    events: *const vk::Event,
    dependencies: *const vk::DependencyInfo<'_>,
) {
    if !tables().capturing() || events.is_null() || event_count == 0 || dependencies.is_null() {
        return;
    }
    let events = unsafe { std::slice::from_raw_parts(events, event_count as usize) };
    let dependencies = unsafe { std::slice::from_raw_parts(dependencies, event_count as usize) };
    emit_command(entry, |state, writer| {
        writer.u8(tag::WAIT_EVENTS);
        writer.bool(true);
        writer
            .count(events.len())
            .expect("lampas event count fits the capture format");
        for event in events {
            put_object(
                writer,
                state::object_id_of(ObjectKind::Event, handle_of(*event)),
            );
        }
        writer
            .count(dependencies.len())
            .expect("lampas dependency count fits the capture format");
        let all_address: Vec<Vec<BufferBarrier>> = dependencies
            .iter()
            .map(|info| {
                address_range_barriers(info)
                    .iter()
                    .filter_map(address_buffer_barrier)
                    .collect()
            })
            .collect();
        for (index, info) in dependencies.iter().enumerate() {
            let memories = memory_two_slice(info);
            let buffers = buffer_two_slice(info);
            let images = image_two_slice(info);
            let address_barriers = &all_address[index];
            writer.u32(info.dependency_flags.as_raw());
            writer.u64(0);
            writer.u64(0);
            writer
                .count(memories.len())
                .expect("lampas barrier count fits the capture format");
            for barrier in memories {
                put_memory_barrier(writer, &memory_barrier_two(barrier));
            }
            writer
                .count(buffers.len() + address_barriers.len())
                .expect("lampas barrier count fits the capture format");
            for barrier in buffers {
                put_buffer_barrier(writer, &buffer_barrier_two(barrier));
            }
            for barrier in address_barriers {
                put_buffer_barrier(writer, barrier);
            }
            writer
                .count(images.len())
                .expect("lampas barrier count fits the capture format");
            for barrier in images {
                put_image_barrier(writer, &image_barrier_two(barrier));
            }
        }
        for (index, info) in dependencies.iter().enumerate() {
            for barrier in image_two_slice(info) {
                note_image_barrier(state, &image_barrier_two(barrier));
            }
            for barrier in buffer_two_slice(info) {
                note_buffer_barrier(state, &buffer_barrier_two(barrier));
            }
            for barrier in &all_address[index] {
                note_buffer_barrier(state, barrier);
            }
        }
    });
}

fn memory_two_slice<'a>(info: &'a vk::DependencyInfo<'a>) -> &'a [vk::MemoryBarrier2<'a>] {
    if info.p_memory_barriers.is_null() {
        &[]
    } else {
        unsafe {
            std::slice::from_raw_parts(info.p_memory_barriers, info.memory_barrier_count as usize)
        }
    }
}

fn buffer_two_slice<'a>(info: &'a vk::DependencyInfo<'a>) -> &'a [vk::BufferMemoryBarrier2<'a>] {
    if info.p_buffer_memory_barriers.is_null() {
        &[]
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_buffer_memory_barriers,
                info.buffer_memory_barrier_count as usize,
            )
        }
    }
}

fn image_two_slice<'a>(info: &'a vk::DependencyInfo<'a>) -> &'a [vk::ImageMemoryBarrier2<'a>] {
    if info.p_image_memory_barriers.is_null() {
        &[]
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_image_memory_barriers,
                info.image_memory_barrier_count as usize,
            )
        }
    }
}
