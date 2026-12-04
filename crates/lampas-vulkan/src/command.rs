use ash::vk::{self, Handle};
use lampas_core::ObjectKind;
use lampas_model::vulkan::{ColorAttachment, Command, DepthAttachment};

use crate::state;
use crate::translate;

fn handle_of<H: Handle>(handle: H) -> usize {
    handle.as_raw() as usize
}

fn raw_clear(value: &vk::ClearValue) -> [u8; 16] {
    let mut bytes = [0u8; 16];
    unsafe {
        std::ptr::copy_nonoverlapping(
            std::ptr::from_ref(value).cast::<u8>(),
            bytes.as_mut_ptr(),
            16,
        );
    }
    bytes
}

pub unsafe extern "system" fn allocate_command_buffers(
    device: vk::Device,
    allocate_info: *const vk::CommandBufferAllocateInfo<'_>,
    command_buffers: *mut vk::CommandBuffer,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.allocate_command_buffers)(device, allocate_info, command_buffers) };
    if result != vk::Result::SUCCESS || command_buffers.is_null() || allocate_info.is_null() {
        return result;
    }
    let mut layer = state::layer();
    let count = unsafe { (*allocate_info).command_buffer_count } as usize;
    let created = unsafe { std::slice::from_raw_parts(command_buffers, count) };
    for command_buffer in created {
        let id = layer.allocate_object(ObjectKind::CommandBuffer, handle_of(*command_buffer));
        layer.register_command_buffer(*command_buffer, id, std::sync::Arc::clone(&next));
    }
    result
}

pub unsafe extern "system" fn free_command_buffers(
    device: vk::Device,
    pool: vk::CommandPool,
    count: u32,
    command_buffers: *const vk::CommandBuffer,
) {
    let Some(next) = state::device_next(device) else {
        return;
    };
    unsafe { (next.free_command_buffers)(device, pool, count, command_buffers) };
    if command_buffers.is_null() {
        return;
    }
    let mut layer = state::layer();
    let freed = unsafe { std::slice::from_raw_parts(command_buffers, count as usize) };
    for command_buffer in freed {
        layer.free_command_buffer(*command_buffer);
        layer.destroy_object(ObjectKind::CommandBuffer, handle_of(*command_buffer));
    }
}

pub unsafe extern "system" fn reset_command_buffer(
    command_buffer: vk::CommandBuffer,
    flags: vk::CommandBufferResetFlags,
) -> vk::Result {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    unsafe { (next.reset_command_buffer)(command_buffer, flags) }
}

pub unsafe extern "system" fn begin_command_buffer(
    command_buffer: vk::CommandBuffer,
    begin_info: *const vk::CommandBufferBeginInfo<'_>,
) -> vk::Result {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { (next.begin_command_buffer)(command_buffer, begin_info) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let mut layer = state::layer();
    layer.begin_command_buffer_record(command_buffer, String::new());
    result
}

pub unsafe extern "system" fn end_command_buffer(command_buffer: vk::CommandBuffer) -> vk::Result {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    unsafe { (next.end_command_buffer)(command_buffer) }
}

pub unsafe extern "system" fn begin_render_pass(
    command_buffer: vk::CommandBuffer,
    begin_info: *const vk::RenderPassBeginInfo<'_>,
    contents: vk::SubpassContents,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_begin_render_pass)(command_buffer, begin_info, contents) };
    if begin_info.is_null() {
        return;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let begin_info = unsafe { &*begin_info };
    let framebuffer = layer.object_id(ObjectKind::Framebuffer, handle_of(begin_info.framebuffer));
    let render_area = [
        begin_info.render_area.offset.x,
        begin_info.render_area.offset.y,
        begin_info.render_area.extent.width as i32,
        begin_info.render_area.extent.height as i32,
    ];
    let clear_values = if begin_info.p_clear_values.is_null() {
        Vec::new()
    } else {
        (0..begin_info.clear_value_count as usize)
            .map(|index| raw_clear(unsafe { &*begin_info.p_clear_values.add(index) }))
            .collect()
    };
    layer.record_command(
        command_buffer,
        Command::BeginRenderPass {
            framebuffer,
            render_area,
            clear_values,
        },
    );
}

pub unsafe extern "system" fn end_render_pass(command_buffer: vk::CommandBuffer) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_end_render_pass)(command_buffer) };
    let mut layer = state::layer();
    layer.record_command(command_buffer, Command::EndRenderPass);
}

pub unsafe extern "system" fn begin_rendering(
    command_buffer: vk::CommandBuffer,
    rendering_info: *const vk::RenderingInfo<'_>,
) {
    let layer = state::layer();
    let Some(next) = layer.command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_begin) = next.cmd_begin_rendering else {
        return;
    };
    drop(layer);
    unsafe { next_begin(command_buffer, rendering_info) };
    if rendering_info.is_null() {
        return;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let info = unsafe { &*rendering_info };
    let colors = if info.p_color_attachments.is_null() {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_color_attachments,
                info.color_attachment_count as usize,
            )
        }
        .iter()
        .map(|attachment| ColorAttachment {
            view: layer.object_id(ObjectKind::ImageView, handle_of(attachment.image_view)),
            load: attachment.load_op != vk::AttachmentLoadOp::CLEAR,
            clear: raw_clear(&attachment.clear_value),
        })
        .collect()
    };
    let depth = if info.p_depth_attachment.is_null() {
        None
    } else {
        let attachment = unsafe { &*info.p_depth_attachment };
        Some(DepthAttachment {
            view: layer.object_id(ObjectKind::ImageView, handle_of(attachment.image_view)),
            load: attachment.load_op != vk::AttachmentLoadOp::CLEAR,
            clear: raw_clear(&attachment.clear_value),
        })
    };
    let extent = [
        info.render_area.extent.width,
        info.render_area.extent.height,
    ];
    layer.record_command(
        command_buffer,
        Command::BeginRendering {
            colors,
            depth,
            extent,
        },
    );
}

pub unsafe extern "system" fn end_rendering(command_buffer: vk::CommandBuffer) {
    let layer = state::layer();
    let Some(next) = layer.command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_end) = next.cmd_end_rendering else {
        return;
    };
    drop(layer);
    unsafe { next_end(command_buffer) };
    let mut layer = state::layer();
    layer.record_command(command_buffer, Command::EndRendering);
}

pub unsafe extern "system" fn bind_pipeline(
    command_buffer: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_bind_pipeline)(command_buffer, bind_point, pipeline) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let kind = match bind_point {
        vk::PipelineBindPoint::GRAPHICS => ObjectKind::GraphicsPipeline,
        _ => ObjectKind::ComputePipeline,
    };
    let pipeline = layer.object_id(kind, handle_of(pipeline));
    layer.record_command(command_buffer, Command::BindPipeline { pipeline });
}

pub unsafe extern "system" fn bind_descriptor_sets(
    command_buffer: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    first_set: u32,
    set_count: u32,
    descriptor_sets: *const vk::DescriptorSet,
    dynamic_offset_count: u32,
    dynamic_offsets: *const u32,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_bind_descriptor_sets)(
            command_buffer,
            bind_point,
            layout,
            first_set,
            set_count,
            descriptor_sets,
            dynamic_offset_count,
            dynamic_offsets,
        )
    };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let layout = layer.object_id(ObjectKind::PipelineLayout, handle_of(layout));
    let sets = if set_count == 0 || descriptor_sets.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(descriptor_sets, set_count as usize) }
            .iter()
            .map(|set| layer.object_id(ObjectKind::DescriptorSet, handle_of(*set)))
            .collect()
    };
    layer.record_command(
        command_buffer,
        Command::BindDescriptorSets {
            layout,
            first_set,
            sets,
        },
    );
}

pub unsafe extern "system" fn bind_vertex_buffers(
    command_buffer: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    buffers: *const vk::Buffer,
    offsets: *const vk::DeviceSize,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_bind_vertex_buffers)(
            command_buffer,
            first_binding,
            binding_count,
            buffers,
            offsets,
        )
    };
    let mut layer = state::layer();
    if !layer.capturing() || binding_count == 0 || buffers.is_null() {
        return;
    }
    let buffer_slice = unsafe { std::slice::from_raw_parts(buffers, binding_count as usize) };
    let offset_slice = if offsets.is_null() {
        vec![0; binding_count as usize]
    } else {
        unsafe { std::slice::from_raw_parts(offsets, binding_count as usize) }.to_vec()
    };
    for (index, buffer) in buffer_slice.iter().enumerate() {
        let buffer = layer.object_id(ObjectKind::Buffer, handle_of(*buffer));
        layer.record_command(
            command_buffer,
            Command::BindVertexBuffer {
                binding: first_binding + index as u32,
                buffer,
                offset: offset_slice[index],
            },
        );
    }
}

pub unsafe extern "system" fn bind_index_buffer(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_bind_index_buffer)(command_buffer, buffer, offset, index_type) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    layer.record_command(
        command_buffer,
        Command::BindIndexBuffer {
            buffer,
            offset,
            index_type: index_type.as_raw() as u32,
        },
    );
}

pub unsafe extern "system" fn push_constants(
    command_buffer: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    stages: vk::ShaderStageFlags,
    offset: u32,
    size: u32,
    values: *const std::ffi::c_void,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_push_constants)(command_buffer, layout, stages, offset, size, values) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let data = if values.is_null() || size == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(values.cast::<u8>(), size as usize) }.to_vec()
    };
    layer.record_command(command_buffer, Command::PushConstants { offset, data });
}

pub unsafe extern "system" fn set_viewport(
    command_buffer: vk::CommandBuffer,
    first_viewport: u32,
    viewport_count: u32,
    viewports: *const vk::Viewport,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_set_viewport)(command_buffer, first_viewport, viewport_count, viewports) };
    if viewports.is_null() || viewport_count == 0 {
        return;
    }
    let viewport = unsafe { *viewports };
    let mut layer = state::layer();
    layer.record_command(
        command_buffer,
        Command::SetViewport {
            x: viewport.x,
            y: viewport.y,
            width: viewport.width,
            height: viewport.height,
            min_depth: viewport.min_depth,
            max_depth: viewport.max_depth,
        },
    );
}

pub unsafe extern "system" fn set_scissor(
    command_buffer: vk::CommandBuffer,
    first_scissor: u32,
    scissor_count: u32,
    scissors: *const vk::Rect2D,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_set_scissor)(command_buffer, first_scissor, scissor_count, scissors) };
    if scissors.is_null() || scissor_count == 0 {
        return;
    }
    let scissor = unsafe { *scissors };
    let mut layer = state::layer();
    layer.record_command(
        command_buffer,
        Command::SetScissor {
            x: scissor.offset.x,
            y: scissor.offset.y,
            width: scissor.extent.width,
            height: scissor.extent.height,
        },
    );
}

pub unsafe extern "system" fn draw(
    command_buffer: vk::CommandBuffer,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_draw)(
            command_buffer,
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        )
    };
    let mut layer = state::layer();
    layer.record_command(
        command_buffer,
        Command::Draw {
            vertex_count,
            instance_count,
            first_vertex,
            first_instance,
        },
    );
}

pub unsafe extern "system" fn draw_indexed(
    command_buffer: vk::CommandBuffer,
    index_count: u32,
    instance_count: u32,
    first_index: u32,
    vertex_offset: i32,
    first_instance: u32,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_draw_indexed)(
            command_buffer,
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        )
    };
    let mut layer = state::layer();
    layer.record_command(
        command_buffer,
        Command::DrawIndexed {
            index_count,
            instance_count,
            first_index,
            vertex_offset,
            first_instance,
        },
    );
}

pub unsafe extern "system" fn draw_indirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_draw_indirect)(command_buffer, buffer, offset, draw_count, stride) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    layer.record_command(
        command_buffer,
        Command::DrawIndirect {
            buffer,
            offset,
            draw_count,
            stride,
            indexed: false,
        },
    );
}

pub unsafe extern "system" fn draw_indexed_indirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_draw_indexed_indirect)(command_buffer, buffer, offset, draw_count, stride) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    layer.record_command(
        command_buffer,
        Command::DrawIndirect {
            buffer,
            offset,
            draw_count,
            stride,
            indexed: true,
        },
    );
}

pub unsafe extern "system" fn dispatch(
    command_buffer: vk::CommandBuffer,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_dispatch)(command_buffer, group_count_x, group_count_y, group_count_z) };
    let mut layer = state::layer();
    layer.record_command(
        command_buffer,
        Command::Dispatch {
            x: group_count_x,
            y: group_count_y,
            z: group_count_z,
        },
    );
}

pub unsafe extern "system" fn dispatch_indirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_dispatch_indirect)(command_buffer, buffer, offset) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    layer.record_command(command_buffer, Command::DispatchIndirect { buffer, offset });
}

pub unsafe extern "system" fn copy_buffer(
    command_buffer: vk::CommandBuffer,
    source: vk::Buffer,
    destination: vk::Buffer,
    region_count: u32,
    regions: *const vk::BufferCopy,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_copy_buffer)(command_buffer, source, destination, region_count, regions) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let source = layer.object_id(ObjectKind::Buffer, handle_of(source));
    let destination = layer.object_id(ObjectKind::Buffer, handle_of(destination));
    layer.record_command(
        command_buffer,
        Command::CopyBuffer {
            source,
            destination,
            regions: region_count,
        },
    );
}

pub unsafe extern "system" fn copy_buffer_to_image(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    region_count: u32,
    regions: *const vk::BufferImageCopy,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_copy_buffer_to_image)(
            command_buffer,
            buffer,
            image,
            layout,
            region_count,
            regions,
        )
    };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    let image = layer.object_id(ObjectKind::Image, handle_of(image));
    layer.record_command(
        command_buffer,
        Command::CopyBufferImage {
            buffer,
            image,
            to_image: true,
            regions: region_count,
        },
    );
}

pub unsafe extern "system" fn copy_image_to_buffer(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    buffer: vk::Buffer,
    region_count: u32,
    regions: *const vk::BufferImageCopy,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_copy_image_to_buffer)(
            command_buffer,
            image,
            layout,
            buffer,
            region_count,
            regions,
        )
    };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    let image = layer.object_id(ObjectKind::Image, handle_of(image));
    layer.record_command(
        command_buffer,
        Command::CopyBufferImage {
            buffer,
            image,
            to_image: false,
            regions: region_count,
        },
    );
}

pub unsafe extern "system" fn pipeline_barrier(
    command_buffer: vk::CommandBuffer,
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
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_pipeline_barrier)(
            command_buffer,
            source_stage,
            destination_stage,
            dependency_flags,
            memory_barrier_count,
            memory_barriers,
            buffer_barrier_count,
            buffer_barriers,
            image_barrier_count,
            image_barriers,
        )
    };
    let mut layer = state::layer();
    layer.record_command(
        command_buffer,
        Command::PipelineBarrier {
            buffer_barriers: buffer_barrier_count,
            image_barriers: image_barrier_count,
        },
    );
}

pub unsafe extern "system" fn begin_debug_utils_label(
    command_buffer: vk::CommandBuffer,
    label_info: *const vk::DebugUtilsLabelEXT<'_>,
) {
    let layer = state::layer();
    let Some(next) = layer.command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_begin) = next.cmd_begin_debug_utils_label else {
        return;
    };
    drop(layer);
    unsafe { next_begin(command_buffer, label_info) };
    if label_info.is_null() {
        return;
    }
    let info = unsafe { &*label_info };
    let name = translate::c_string(info.p_label_name);
    let color = info.color;
    let mut layer = state::layer();
    layer.record_command(command_buffer, Command::MarkerBegin { name, color });
}

pub unsafe extern "system" fn end_debug_utils_label(command_buffer: vk::CommandBuffer) {
    let layer = state::layer();
    let Some(next) = layer.command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_end) = next.cmd_end_debug_utils_label else {
        return;
    };
    drop(layer);
    unsafe { next_end(command_buffer) };
    let mut layer = state::layer();
    layer.record_command(command_buffer, Command::MarkerEnd);
}

pub unsafe extern "system" fn insert_debug_utils_label(
    command_buffer: vk::CommandBuffer,
    label_info: *const vk::DebugUtilsLabelEXT<'_>,
) {
    let layer = state::layer();
    let Some(next) = layer.command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_insert) = next.cmd_insert_debug_utils_label else {
        return;
    };
    drop(layer);
    unsafe { next_insert(command_buffer, label_info) };
    if label_info.is_null() {
        return;
    }
    let name = translate::c_string(unsafe { &*label_info }.p_label_name);
    let mut layer = state::layer();
    layer.record_command(command_buffer, Command::InsertLabel { name });
}

pub unsafe extern "system" fn debug_marker_begin(
    command_buffer: vk::CommandBuffer,
    marker_info: *const vk::DebugMarkerMarkerInfoEXT<'_>,
) {
    let layer = state::layer();
    let Some(next) = layer.command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_begin) = next.cmd_debug_marker_begin else {
        return;
    };
    drop(layer);
    unsafe { next_begin(command_buffer, marker_info) };
    if marker_info.is_null() {
        return;
    }
    let info = unsafe { &*marker_info };
    let name = translate::c_string(info.p_marker_name);
    let color = info.color;
    let mut layer = state::layer();
    layer.record_command(command_buffer, Command::MarkerBegin { name, color });
}

pub unsafe extern "system" fn debug_marker_end(command_buffer: vk::CommandBuffer) {
    let layer = state::layer();
    let Some(next) = layer.command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_end) = next.cmd_debug_marker_end else {
        return;
    };
    drop(layer);
    unsafe { next_end(command_buffer) };
    let mut layer = state::layer();
    layer.record_command(command_buffer, Command::MarkerEnd);
}

pub unsafe extern "system" fn debug_marker_insert(
    command_buffer: vk::CommandBuffer,
    marker_info: *const vk::DebugMarkerMarkerInfoEXT<'_>,
) {
    let layer = state::layer();
    let Some(next) = layer.command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_insert) = next.cmd_debug_marker_insert else {
        return;
    };
    drop(layer);
    unsafe { next_insert(command_buffer, marker_info) };
    if marker_info.is_null() {
        return;
    }
    let name = translate::c_string(unsafe { &*marker_info }.p_marker_name);
    let mut layer = state::layer();
    layer.record_command(command_buffer, Command::InsertLabel { name });
}

pub unsafe extern "system" fn execute_commands(
    command_buffer: vk::CommandBuffer,
    count: u32,
    command_buffers: *const vk::CommandBuffer,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_execute_commands)(command_buffer, count, command_buffers) };
    if command_buffers.is_null() {
        return;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let children = unsafe { std::slice::from_raw_parts(command_buffers, count as usize) }
        .iter()
        .map(|child| layer.object_id(ObjectKind::CommandBuffer, handle_of(*child)))
        .collect();
    layer.record_command(
        command_buffer,
        Command::ExecuteCommands {
            command_buffers: children,
        },
    );
}

pub unsafe extern "system" fn bind_vertex_buffers2(
    command_buffer: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    buffers: *const vk::Buffer,
    offsets: *const vk::DeviceSize,
    sizes: *const vk::DeviceSize,
    strides: *const vk::DeviceSize,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_bind) = next.cmd_bind_vertex_buffers2 else {
        return;
    };
    unsafe {
        next_bind(
            command_buffer,
            first_binding,
            binding_count,
            buffers,
            offsets,
            sizes,
            strides,
        )
    };
    let mut layer = state::layer();
    if !layer.capturing() || binding_count == 0 || buffers.is_null() {
        return;
    }
    let buffer_slice = unsafe { std::slice::from_raw_parts(buffers, binding_count as usize) };
    let offset_slice = if offsets.is_null() {
        vec![0; binding_count as usize]
    } else {
        unsafe { std::slice::from_raw_parts(offsets, binding_count as usize) }.to_vec()
    };
    for (index, buffer) in buffer_slice.iter().enumerate() {
        let buffer = layer.object_id(ObjectKind::Buffer, handle_of(*buffer));
        layer.record_command(
            command_buffer,
            Command::BindVertexBuffer {
                binding: first_binding + index as u32,
                buffer,
                offset: offset_slice[index],
            },
        );
    }
}
