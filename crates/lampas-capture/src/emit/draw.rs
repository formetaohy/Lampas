use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_model::codec::put_option_u64;
use lampas_model::vulkan::command::{put_object, put_rect, put_vertex_binding, put_viewport, tag};
use lampas_model::vulkan::{Recording, Rect, VertexBufferBinding, Viewport};

use crate::emit::{emit_command, handle_of};
use crate::state::{self, RecordingUpdate, tables};

pub fn draw(
    entry: &crate::state::RecordingEntry,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::DRAW);
        writer.u32(vertex_count);
        writer.u32(instance_count);
        writer.u32(first_vertex);
        writer.u32(first_instance);
        state.shader_writes = true;
    });
}

pub fn draw_indexed(
    entry: &crate::state::RecordingEntry,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::DRAW_INDEXED);
        writer.u32(index_count);
        writer.u32(instance_count);
        writer.u32(first_index);
        writer.i32(vertex_offset);
        writer.u32(first_instance);
        state.shader_writes = true;
    });
}

pub fn draw_indirect(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
    indexed: bool,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    emit_command(entry, |state, writer| {
        writer.u8(tag::DRAW_INDIRECT);
        put_object(writer, buffer);
        writer.u64(offset);
        writer.u32(draw_count);
        writer.u32(stride);
        writer.bool(indexed);
        state.use_resource(buffer);
        state.shader_writes = true;
    });
}

pub fn draw_indirect_count(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
    indexed: bool,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    let count_buffer = state::object_id_of(ObjectKind::Buffer, handle_of(count_buffer));
    emit_command(entry, |state, writer| {
        writer.u8(tag::DRAW_INDIRECT_COUNT);
        put_object(writer, buffer);
        writer.u64(offset);
        put_object(writer, count_buffer);
        writer.u64(count_offset);
        writer.u32(max_draw_count);
        writer.u32(stride);
        writer.bool(indexed);
        state.use_resource(buffer);
        state.use_resource(count_buffer);
        state.shader_writes = true;
    });
}

pub fn draw_multi(
    entry: &crate::state::RecordingEntry,
    draw_count: u32,
    vertex_info: *const vk::MultiDrawInfoEXT,
    instance_count: u32,
    first_instance: u32,
    stride: u32,
) {
    if !tables().capturing() || vertex_info.is_null() || draw_count == 0 {
        return;
    }
    let step = if stride == 0 {
        std::mem::size_of::<vk::MultiDrawInfoEXT>()
    } else {
        stride as usize
    };
    let base = vertex_info.cast::<u8>();
    emit_command(entry, |state, writer| {
        writer.u8(tag::DRAW_MULTI);
        writer.u32(instance_count);
        writer.u32(first_instance);
        writer
            .count(draw_count as usize)
            .expect("lampas draw count fits the capture format");
        for index in 0..draw_count as usize {
            let element = unsafe { &*base.add(index * step).cast::<vk::MultiDrawInfoEXT>() };
            writer.u32(element.first_vertex);
            writer.u32(element.vertex_count);
        }
        state.shader_writes = true;
    });
}

pub fn draw_multi_indexed(
    entry: &crate::state::RecordingEntry,
    draw_count: u32,
    index_info: *const vk::MultiDrawIndexedInfoEXT,
    instance_count: u32,
    first_instance: u32,
    stride: u32,
    vertex_offset: *const i32,
) {
    if !tables().capturing() || index_info.is_null() || draw_count == 0 {
        return;
    }
    let step = if stride == 0 {
        std::mem::size_of::<vk::MultiDrawIndexedInfoEXT>()
    } else {
        stride as usize
    };
    let base = index_info.cast::<u8>();
    let vertex_offset = unsafe { vertex_offset.as_ref() }.copied();
    emit_command(entry, |state, writer| {
        writer.u8(tag::DRAW_MULTI_INDEXED);
        writer.u32(instance_count);
        writer.u32(first_instance);
        match vertex_offset {
            Some(offset) => {
                writer.bool(true);
                writer.i32(offset);
            }
            None => writer.bool(false),
        }
        writer
            .count(draw_count as usize)
            .expect("lampas draw count fits the capture format");
        for index in 0..draw_count as usize {
            let element = unsafe { &*base.add(index * step).cast::<vk::MultiDrawIndexedInfoEXT>() };
            writer.u32(element.first_index);
            writer.u32(element.index_count);
            writer.i32(element.vertex_offset);
        }
        state.shader_writes = true;
    });
}

pub fn dispatch(entry: &crate::state::RecordingEntry, x: u32, y: u32, z: u32) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::DISPATCH);
        writer.u32(x);
        writer.u32(y);
        writer.u32(z);
        state.shader_writes = true;
    });
}

pub fn dispatch_indirect(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    emit_command(entry, |state, writer| {
        writer.u8(tag::DISPATCH_INDIRECT);
        put_object(writer, buffer);
        writer.u64(offset);
        state.use_resource(buffer);
        state.shader_writes = true;
    });
}

pub fn dispatch_base(
    entry: &crate::state::RecordingEntry,
    base_x: u32,
    base_y: u32,
    base_z: u32,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::DISPATCH_BASE);
        writer.u32(base_x);
        writer.u32(base_y);
        writer.u32(base_z);
        writer.u32(group_count_x);
        writer.u32(group_count_y);
        writer.u32(group_count_z);
        state.shader_writes = true;
    });
}

pub fn draw_mesh_tasks(entry: &crate::state::RecordingEntry, x: u32, y: u32, z: u32) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::DRAW_MESH_TASKS);
        writer.u32(x);
        writer.u32(y);
        writer.u32(z);
        state.shader_writes = true;
    });
}

pub fn draw_mesh_tasks_nv(entry: &crate::state::RecordingEntry, task_count: u32, first_task: u32) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::DRAW_MESH_TASKS_NV);
        writer.u32(task_count);
        writer.u32(first_task);
        state.shader_writes = true;
    });
}

pub fn draw_mesh_tasks_indirect(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    emit_command(entry, |state, writer| {
        writer.u8(tag::DRAW_MESH_TASKS_INDIRECT);
        put_object(writer, buffer);
        writer.u64(offset);
        writer.u32(draw_count);
        writer.u32(stride);
        state.use_resource(buffer);
        state.shader_writes = true;
    });
}

pub fn draw_mesh_tasks_indirect_count(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    let count_buffer = state::object_id_of(ObjectKind::Buffer, handle_of(count_buffer));
    emit_command(entry, |state, writer| {
        writer.u8(tag::DRAW_MESH_TASKS_INDIRECT_COUNT);
        put_object(writer, buffer);
        writer.u64(offset);
        put_object(writer, count_buffer);
        writer.u64(count_offset);
        writer.u32(max_draw_count);
        writer.u32(stride);
        state.use_resource(buffer);
        state.use_resource(count_buffer);
        state.shader_writes = true;
    });
}

pub fn execute_commands(
    entry: &crate::state::RecordingEntry,
    count: u32,
    command_buffers: *const vk::CommandBuffer,
) {
    if !tables().capturing() || command_buffers.is_null() {
        return;
    }
    let handles: &[vk::CommandBuffer] =
        unsafe { std::slice::from_raw_parts(command_buffers, count as usize) };
    let mut children = Vec::with_capacity(handles.len());
    for child in handles {
        match crate::frame::recording_of_shared(*child) {
            Some(recording) => children.push(recording),
            None => {
                state::warning_now(
                    "capture executed a command buffer that was never recorded".to_owned(),
                );
                children.push(Recording {
                    buffer: state::object_id_of(ObjectKind::CommandBuffer, handle_of(*child)),
                    recording: 0,
                });
            }
        }
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::EXECUTE_COMMANDS);
        writer
            .count(children.len())
            .expect("lampas command buffer count fits the capture format");
        for child in &children {
            writer.u32(child.buffer.raw());
            writer.u32(child.recording);
        }
        for child in &children {
            state.updates.push(RecordingUpdate::Execute {
                recording: child.recording,
            });
            state.children.insert(child.recording);
        }
    });
}

pub fn set_device_mask(entry: &crate::state::RecordingEntry, mask: u32) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |_state, writer| {
        writer.u8(tag::SET_DEVICE_MASK);
        writer.u32(mask);
    });
}

pub fn bind_pipeline(
    entry: &crate::state::RecordingEntry,
    bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
) {
    if !tables().capturing() {
        return;
    }
    let kind = match bind_point {
        vk::PipelineBindPoint::GRAPHICS => ObjectKind::GraphicsPipeline,
        vk::PipelineBindPoint::COMPUTE => ObjectKind::ComputePipeline,
        vk::PipelineBindPoint::RAY_TRACING_KHR => ObjectKind::RayTracingPipeline,
        _ => {
            state::warning_now(format!(
                "vkCmdBindPipeline used bind point {}, which lampas cannot model, so the binding was not recorded",
                bind_point.as_raw()
            ));
            return;
        }
    };
    let pipeline = state::object_id_of(kind, handle_of(pipeline));
    emit_command(entry, |_state, writer| {
        writer.u8(tag::BIND_PIPELINE);
        writer.u32(bind_point.as_raw() as u32);
        put_object(writer, pipeline);
    });
}

pub fn bind_vertex_buffers(
    entry: &crate::state::RecordingEntry,
    first_binding: u32,
    binding_count: u32,
    buffers: *const vk::Buffer,
    offsets: *const vk::DeviceSize,
) {
    if !tables().capturing() || binding_count == 0 || buffers.is_null() {
        return;
    }
    let buffers = unsafe { std::slice::from_raw_parts(buffers, binding_count as usize) };
    let offsets: &[vk::DeviceSize] = if offsets.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(offsets, binding_count as usize) }
    };
    emit_command(entry, |state, writer| {
        writer.u8(tag::BIND_VERTEX_BUFFERS);
        writer.u32(first_binding);
        writer
            .count(buffers.len())
            .expect("lampas binding count fits the capture format");
        for (index, buffer) in buffers.iter().enumerate() {
            let binding = VertexBufferBinding {
                buffer: state::object_id_of(ObjectKind::Buffer, handle_of(*buffer)),
                offset: offsets.get(index).copied().unwrap_or(0),
                size: None,
                stride: None,
            };
            put_vertex_binding(writer, &binding);
            state.use_resource(binding.buffer);
        }
    });
}

pub fn bind_vertex_buffers2(
    entry: &crate::state::RecordingEntry,
    first_binding: u32,
    binding_count: u32,
    buffers: *const vk::Buffer,
    offsets: *const vk::DeviceSize,
    sizes: *const vk::DeviceSize,
    strides: *const vk::DeviceSize,
) {
    if !tables().capturing() || binding_count == 0 || buffers.is_null() {
        return;
    }
    let count = binding_count as usize;
    let buffers = unsafe { std::slice::from_raw_parts(buffers, count) };
    let slice_of = |pointer: *const vk::DeviceSize| -> Option<&[vk::DeviceSize]> {
        if pointer.is_null() {
            None
        } else {
            Some(unsafe { std::slice::from_raw_parts(pointer, count) })
        }
    };
    let offsets = slice_of(offsets);
    let sizes = slice_of(sizes);
    let strides = slice_of(strides);
    emit_command(entry, |state, writer| {
        writer.u8(tag::BIND_VERTEX_BUFFERS);
        writer.u32(first_binding);
        writer
            .count(buffers.len())
            .expect("lampas binding count fits the capture format");
        for (index, buffer) in buffers.iter().enumerate() {
            let binding = VertexBufferBinding {
                buffer: state::object_id_of(ObjectKind::Buffer, handle_of(*buffer)),
                offset: offsets
                    .and_then(|slice| slice.get(index))
                    .copied()
                    .unwrap_or(0),
                size: sizes.and_then(|slice| slice.get(index)).copied(),
                stride: strides.and_then(|slice| slice.get(index)).copied(),
            };
            put_vertex_binding(writer, &binding);
            state.use_resource(binding.buffer);
        }
    });
}

pub fn bind_index_buffer(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    index_type: vk::IndexType,
    size: Option<vk::DeviceSize>,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    emit_command(entry, |state, writer| {
        writer.u8(tag::BIND_INDEX_BUFFER);
        put_object(writer, buffer);
        writer.u64(offset);
        writer.u32(index_type.as_raw() as u32);
        put_option_u64(writer, size);
        state.use_resource(buffer);
    });
}

pub fn push_constants(
    entry: &crate::state::RecordingEntry,
    layout: vk::PipelineLayout,
    stages: vk::ShaderStageFlags,
    offset: u32,
    size: u32,
    values: *const std::ffi::c_void,
) {
    if !tables().capturing() {
        return;
    }
    let layout = state::object_id_of(ObjectKind::PipelineLayout, handle_of(layout));
    let data: &[u8] = if values.is_null() || size == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(values.cast::<u8>(), size as usize) }
    };
    emit_command(entry, |_state, writer| {
        writer.u8(tag::PUSH_CONSTANTS);
        put_object(writer, layout);
        writer.u32(stages.as_raw());
        writer.u32(offset);
        writer
            .count(data.len())
            .expect("lampas constant size fits the capture format");
        writer.bytes(data);
    });
}

pub fn set_viewport(
    entry: &crate::state::RecordingEntry,
    first: u32,
    viewport_count: u32,
    viewports: *const vk::Viewport,
    counted: bool,
) {
    if !tables().capturing() {
        return;
    }
    if viewports.is_null() && viewport_count != 0 {
        return;
    }
    let viewports: &[vk::Viewport] = if viewport_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(viewports, viewport_count as usize) }
    };
    emit_command(entry, |_state, writer| {
        writer.u8(tag::SET_VIEWPORT);
        writer.u32(first);
        writer.bool(counted);
        writer
            .count(viewports.len())
            .expect("lampas viewport count fits the capture format");
        for viewport in viewports {
            put_viewport(
                writer,
                &Viewport {
                    x: viewport.x,
                    y: viewport.y,
                    width: viewport.width,
                    height: viewport.height,
                    min_depth: viewport.min_depth,
                    max_depth: viewport.max_depth,
                },
            );
        }
    });
}

pub fn set_scissor(
    entry: &crate::state::RecordingEntry,
    first: u32,
    scissor_count: u32,
    scissors: *const vk::Rect2D,
    counted: bool,
) {
    if !tables().capturing() {
        return;
    }
    if scissors.is_null() && scissor_count != 0 {
        return;
    }
    let scissors: &[vk::Rect2D] = if scissor_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(scissors, scissor_count as usize) }
    };
    emit_command(entry, |_state, writer| {
        writer.u8(tag::SET_SCISSOR);
        writer.u32(first);
        writer.bool(counted);
        writer
            .count(scissors.len())
            .expect("lampas scissor count fits the capture format");
        for scissor in scissors {
            put_rect(
                writer,
                &Rect {
                    offset: [scissor.offset.x, scissor.offset.y],
                    extent: [scissor.extent.width, scissor.extent.height],
                },
            );
        }
    });
}

pub fn conditional_rendering_begin(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    flags: vk::ConditionalRenderingFlagsEXT,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    emit_command(entry, |state, writer| {
        writer.u8(tag::CONDITIONAL_RENDERING_BEGIN);
        put_object(writer, buffer);
        writer.u64(offset);
        writer.u32(flags.as_raw());
        state.use_resource(buffer);
    });
}

pub fn conditional_rendering_end(entry: &crate::state::RecordingEntry) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |_state, writer| {
        writer.u8(tag::CONDITIONAL_RENDERING_END);
    });
}

pub fn bind_shaders(
    entry: &crate::state::RecordingEntry,
    stage_count: u32,
    stages: *const vk::ShaderStageFlags,
    shaders: *const vk::ShaderEXT,
) {
    if !tables().capturing() || stage_count == 0 {
        return;
    }
    if stages.is_null() || shaders.is_null() {
        return;
    }
    let stages = unsafe { std::slice::from_raw_parts(stages, stage_count as usize) };
    let shaders = unsafe { std::slice::from_raw_parts(shaders, stage_count as usize) };
    let mut recorded_stages = Vec::with_capacity(stage_count as usize);
    let mut recorded_shaders = Vec::with_capacity(stage_count as usize);
    for (stage, shader) in stages.iter().zip(shaders.iter()) {
        recorded_stages.push(stage.as_raw());
        recorded_shaders.push(if shader.as_raw() == 0 {
            ObjectId::NONE
        } else {
            state::object_id_of(ObjectKind::ShaderObject, handle_of(*shader))
        });
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::BIND_SHADERS);
        writer
            .count(recorded_stages.len())
            .expect("lampas shader count fits the capture format");
        for stage in &recorded_stages {
            writer.u32(*stage);
        }
        writer
            .count(recorded_shaders.len())
            .expect("lampas shader count fits the capture format");
        for shader in &recorded_shaders {
            writer.u32(shader.raw());
        }
        for shader in recorded_shaders.iter().copied().filter(|id| !id.is_none()) {
            state.use_resource(shader);
        }
    });
}
