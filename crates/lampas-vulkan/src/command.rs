use ash::vk::{self, Handle};
use lampas_core::ObjectKind;
use lampas_model::vulkan::{
    Attachment, BufferBarrier, BufferCopy, BufferImageCopy, Command, ImageBarrier, ImageBlit,
    ImageCopy, ImageResolve, MemoryBarrier, Rect, SubresourceLayers, SubresourceRange, Viewport,
};

use crate::state::{self, Layer, PassFrame};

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

fn rect(offset: [i32; 2], extent: [u32; 2]) -> Rect {
    Rect { offset, extent }
}

fn subresource_range(range: &vk::ImageSubresourceRange) -> SubresourceRange {
    SubresourceRange {
        aspect: range.aspect_mask.as_raw(),
        base_mip_level: range.base_mip_level,
        level_count: range.level_count,
        base_array_layer: range.base_array_layer,
        layer_count: range.layer_count,
    }
}

fn subresource_layers(layers: &vk::ImageSubresourceLayers) -> SubresourceLayers {
    SubresourceLayers {
        aspect: layers.aspect_mask.as_raw(),
        mip_level: layers.mip_level,
        base_array_layer: layers.base_array_layer,
        layer_count: layers.layer_count,
    }
}

fn image_barrier_one(layer: &mut Layer, barrier: &vk::ImageMemoryBarrier) -> ImageBarrier {
    let image = if barrier.image.is_null() {
        None
    } else {
        Some(layer.object_id(ObjectKind::Image, handle_of(barrier.image)))
    };
    ImageBarrier {
        image,
        old_layout: barrier.old_layout.as_raw() as u32,
        new_layout: barrier.new_layout.as_raw() as u32,
        range: subresource_range(&barrier.subresource_range),
        source_access: u64::from(barrier.src_access_mask.as_raw()),
        destination_access: u64::from(barrier.dst_access_mask.as_raw()),
        source_queue_family: barrier.src_queue_family_index,
        destination_queue_family: barrier.dst_queue_family_index,
    }
}

fn image_barrier_two(layer: &mut Layer, barrier: &vk::ImageMemoryBarrier2<'_>) -> ImageBarrier {
    let image = if barrier.image.is_null() {
        None
    } else {
        Some(layer.object_id(ObjectKind::Image, handle_of(barrier.image)))
    };
    ImageBarrier {
        image,
        old_layout: barrier.old_layout.as_raw() as u32,
        new_layout: barrier.new_layout.as_raw() as u32,
        range: subresource_range(&barrier.subresource_range),
        source_access: barrier.src_access_mask.as_raw(),
        destination_access: barrier.dst_access_mask.as_raw(),
        source_queue_family: barrier.src_queue_family_index,
        destination_queue_family: barrier.dst_queue_family_index,
    }
}

fn apply_barrier_layouts(layer: &mut Layer, barriers: &[ImageBarrier]) {
    for barrier in barriers {
        if let Some(image) = barrier.image {
            layer.set_image_layout(image, barrier.new_layout);
        }
    }
}

fn buffer_barrier_one(layer: &mut Layer, barrier: &vk::BufferMemoryBarrier) -> BufferBarrier {
    BufferBarrier {
        buffer: if barrier.buffer.is_null() {
            None
        } else {
            Some(layer.object_id(ObjectKind::Buffer, handle_of(barrier.buffer)))
        },
        offset: barrier.offset,
        size: barrier.size,
        source_access: u64::from(barrier.src_access_mask.as_raw()),
        destination_access: u64::from(barrier.dst_access_mask.as_raw()),
        source_queue_family: barrier.src_queue_family_index,
        destination_queue_family: barrier.dst_queue_family_index,
    }
}

fn buffer_barrier_two(layer: &mut Layer, barrier: &vk::BufferMemoryBarrier2<'_>) -> BufferBarrier {
    BufferBarrier {
        buffer: if barrier.buffer.is_null() {
            None
        } else {
            Some(layer.object_id(ObjectKind::Buffer, handle_of(barrier.buffer)))
        },
        offset: barrier.offset,
        size: barrier.size,
        source_access: barrier.src_access_mask.as_raw(),
        destination_access: barrier.dst_access_mask.as_raw(),
        source_queue_family: barrier.src_queue_family_index,
        destination_queue_family: barrier.dst_queue_family_index,
    }
}

fn attachment(layer: &mut Layer, color: &vk::RenderingAttachmentInfo<'_>) -> Attachment {
    Attachment {
        view: layer.object_id(ObjectKind::ImageView, handle_of(color.image_view)),
        layout: color.image_layout.as_raw() as u32,
        load_op: color.load_op.as_raw() as u32,
        store_op: color.store_op.as_raw() as u32,
        clear: raw_clear(&color.clear_value),
    }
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
    let result = unsafe { (next.reset_command_buffer)(command_buffer, flags) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    let mut layer = state::layer();
    layer.begin_recording(command_buffer);
    result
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
    layer.begin_recording(command_buffer);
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
    let render_pass = layer.object_id(ObjectKind::RenderPass, handle_of(begin_info.render_pass));
    let render_area = rect(
        [
            begin_info.render_area.offset.x,
            begin_info.render_area.offset.y,
        ],
        [
            begin_info.render_area.extent.width,
            begin_info.render_area.extent.height,
        ],
    );
    let clear_values = if begin_info.p_clear_values.is_null() {
        Vec::new()
    } else {
        (0..begin_info.clear_value_count as usize)
            .map(|index| raw_clear(unsafe { &*begin_info.p_clear_values.add(index) }))
            .collect()
    };
    layer.render_pass_stack.push(PassFrame::RenderPass {
        framebuffer,
        render_pass,
    });
    layer.record_command(
        command_buffer,
        Command::BeginRenderPass {
            framebuffer,
            render_area,
            subpass_contents: contents.as_raw() as u32,
            clear_values,
        },
    );
}

pub unsafe extern "system" fn next_subpass(
    command_buffer: vk::CommandBuffer,
    contents: vk::SubpassContents,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_next_subpass)(command_buffer, contents) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    layer.record_command(
        command_buffer,
        Command::NextSubpass {
            subpass_contents: contents.as_raw() as u32,
        },
    );
}

pub unsafe extern "system" fn end_render_pass(command_buffer: vk::CommandBuffer) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_end_render_pass)(command_buffer) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    if let Some(PassFrame::RenderPass {
        framebuffer,
        render_pass,
    }) = layer.render_pass_stack.pop()
    {
        let images = layer
            .framebuffer_images
            .get(&framebuffer)
            .cloned()
            .unwrap_or_default();
        let layouts = layer
            .render_pass_final_layouts
            .get(&render_pass)
            .cloned()
            .unwrap_or_default();
        for (image, layout) in images.iter().zip(layouts.iter()) {
            layer.set_image_layout(*image, *layout);
        }
    }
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
        .map(|color| attachment(&mut layer, color))
        .collect()
    };
    let depth = if info.p_depth_attachment.is_null() {
        None
    } else {
        Some(attachment(&mut layer, unsafe { &*info.p_depth_attachment }))
    };
    let stencil = if info.p_stencil_attachment.is_null() {
        None
    } else {
        Some(attachment(&mut layer, unsafe {
            &*info.p_stencil_attachment
        }))
    };
    let area = rect(
        [info.render_area.offset.x, info.render_area.offset.y],
        [
            info.render_area.extent.width,
            info.render_area.extent.height,
        ],
    );
    let mut images = Vec::new();
    for color in colors.iter().chain(depth.iter()).chain(stencil.iter()) {
        if let Some(image) = layer.image_of_view(color.view) {
            layer.set_image_layout(image, color.layout);
            images.push(image);
        }
    }
    layer
        .render_pass_stack
        .push(PassFrame::Rendering { images });
    layer.record_command(
        command_buffer,
        Command::BeginRendering {
            area,
            colors,
            depth,
            stencil,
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
    if !layer.capturing() {
        return;
    }
    if let Some(PassFrame::Rendering { .. }) = layer.render_pass_stack.pop() {}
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
    layer.record_command(
        command_buffer,
        Command::BindPipeline {
            bind_point: bind_point.as_raw() as u32,
            pipeline,
        },
    );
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
    let offsets = if dynamic_offset_count == 0 || dynamic_offsets.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(dynamic_offsets, dynamic_offset_count as usize) }
            .to_vec()
    };
    layer.record_command(
        command_buffer,
        Command::BindDescriptorSets {
            bind_point: bind_point.as_raw() as u32,
            layout,
            first_set,
            sets,
            dynamic_offsets: offsets,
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
                size: None,
                stride: None,
            },
        );
    }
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
    let count = binding_count as usize;
    let buffer_slice = unsafe { std::slice::from_raw_parts(buffers, count) };
    let offset_slice = if offsets.is_null() {
        vec![0; count]
    } else {
        unsafe { std::slice::from_raw_parts(offsets, count) }.to_vec()
    };
    let size_slice = if sizes.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(sizes, count) }.to_vec())
    };
    let stride_slice = if strides.is_null() {
        None
    } else {
        Some(unsafe { std::slice::from_raw_parts(strides, count) }.to_vec())
    };
    for (index, buffer) in buffer_slice.iter().enumerate() {
        let buffer = layer.object_id(ObjectKind::Buffer, handle_of(*buffer));
        layer.record_command(
            command_buffer,
            Command::BindVertexBuffer {
                binding: first_binding + index as u32,
                buffer,
                offset: offset_slice[index],
                size: size_slice.as_ref().map(|sizes| sizes[index]),
                stride: stride_slice.as_ref().map(|strides| strides[index]),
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
    layer.record_command(
        command_buffer,
        Command::PushConstants {
            stages: stages.as_raw(),
            offset,
            data,
        },
    );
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
    let slice = unsafe { std::slice::from_raw_parts(viewports, viewport_count as usize) };
    let values: Vec<Viewport> = slice
        .iter()
        .map(|viewport| Viewport {
            x: viewport.x,
            y: viewport.y,
            width: viewport.width,
            height: viewport.height,
            min_depth: viewport.min_depth,
            max_depth: viewport.max_depth,
        })
        .collect();
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    layer.record_command(
        command_buffer,
        Command::SetViewport {
            first: first_viewport,
            viewports: values,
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
    record_scissor(command_buffer, first_scissor, scissor_count, scissors);
}

pub fn record_scissor(
    command_buffer: vk::CommandBuffer,
    first_scissor: u32,
    scissor_count: u32,
    scissors: *const vk::Rect2D,
) {
    if scissors.is_null() || scissor_count == 0 {
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(scissors, scissor_count as usize) };
    let values: Vec<Rect> = slice
        .iter()
        .map(|scissor| {
            rect(
                [scissor.offset.x, scissor.offset.y],
                [scissor.extent.width, scissor.extent.height],
            )
        })
        .collect();
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    layer.record_command(
        command_buffer,
        Command::SetScissor {
            first: first_scissor,
            scissors: values,
        },
    );
}

pub unsafe extern "system" fn set_viewport_with_count(
    command_buffer: vk::CommandBuffer,
    viewport_count: u32,
    viewports: *const vk::Viewport,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_set) = next.cmd_set_viewport_with_count else {
        return;
    };
    unsafe { next_set(command_buffer, viewport_count, viewports) };
    if viewports.is_null() || viewport_count == 0 {
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(viewports, viewport_count as usize) };
    let values: Vec<Viewport> = slice
        .iter()
        .map(|viewport| Viewport {
            x: viewport.x,
            y: viewport.y,
            width: viewport.width,
            height: viewport.height,
            min_depth: viewport.min_depth,
            max_depth: viewport.max_depth,
        })
        .collect();
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    layer.record_command(
        command_buffer,
        Command::SetViewport {
            first: 0,
            viewports: values,
        },
    );
}

pub unsafe extern "system" fn set_scissor_with_count(
    command_buffer: vk::CommandBuffer,
    scissor_count: u32,
    scissors: *const vk::Rect2D,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_set) = next.cmd_set_scissor_with_count else {
        return;
    };
    unsafe { next_set(command_buffer, scissor_count, scissors) };
    record_scissor(command_buffer, 0, scissor_count, scissors);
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
            stride: Some(stride),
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
            stride: Some(stride),
            indexed: true,
        },
    );
}

pub unsafe extern "system" fn draw_indirect_count(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_draw) = next.cmd_draw_indirect_count else {
        return;
    };
    unsafe {
        next_draw(
            command_buffer,
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_draw_count,
            stride,
        )
    };
    record_draw_indirect_count(
        command_buffer,
        buffer,
        offset,
        count_buffer,
        count_offset,
        max_draw_count,
        stride,
        false,
    );
}

pub unsafe extern "system" fn draw_indexed_indirect_count(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_draw) = next.cmd_draw_indexed_indirect_count else {
        return;
    };
    unsafe {
        next_draw(
            command_buffer,
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_draw_count,
            stride,
        )
    };
    record_draw_indirect_count(
        command_buffer,
        buffer,
        offset,
        count_buffer,
        count_offset,
        max_draw_count,
        stride,
        true,
    );
}

fn record_draw_indirect_count(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
    indexed: bool,
) {
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    let count_buffer = layer.object_id(ObjectKind::Buffer, handle_of(count_buffer));
    layer.record_command(
        command_buffer,
        Command::DrawIndirectCount {
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_draw_count,
            stride: Some(stride),
            indexed,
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
    let copied: Vec<BufferCopy> = if regions.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
            .iter()
            .map(|region| BufferCopy {
                source_offset: region.src_offset,
                destination_offset: region.dst_offset,
                size: region.size,
            })
            .collect()
    };
    let source = layer.object_id(ObjectKind::Buffer, handle_of(source));
    let destination = layer.object_id(ObjectKind::Buffer, handle_of(destination));
    layer.record_command(
        command_buffer,
        Command::CopyBuffer {
            source,
            destination,
            regions: copied,
        },
    );
}

pub unsafe extern "system" fn copy_image(
    command_buffer: vk::CommandBuffer,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    region_count: u32,
    regions: *const vk::ImageCopy,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_copy_image)(
            command_buffer,
            source,
            source_layout,
            destination,
            destination_layout,
            region_count,
            regions,
        )
    };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let copied = image_copies(region_count, regions);
    let source = layer.object_id(ObjectKind::Image, handle_of(source));
    let destination = layer.object_id(ObjectKind::Image, handle_of(destination));
    layer.set_image_layout(source, source_layout.as_raw() as u32);
    layer.set_image_layout(destination, destination_layout.as_raw() as u32);
    layer.record_command(
        command_buffer,
        Command::CopyImage {
            source,
            destination,
            regions: copied,
        },
    );
}

fn image_copies(region_count: u32, regions: *const vk::ImageCopy) -> Vec<ImageCopy> {
    if regions.is_null() {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
        .iter()
        .map(|region| ImageCopy {
            source_subresource: subresource_layers(&region.src_subresource),
            source_offset: [
                region.src_offset.x,
                region.src_offset.y,
                region.src_offset.z,
            ],
            destination_subresource: subresource_layers(&region.dst_subresource),
            destination_offset: [
                region.dst_offset.x,
                region.dst_offset.y,
                region.dst_offset.z,
            ],
            extent: [
                region.extent.width,
                region.extent.height,
                region.extent.depth,
            ],
        })
        .collect()
}

pub unsafe extern "system" fn blit_image(
    command_buffer: vk::CommandBuffer,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    region_count: u32,
    regions: *const vk::ImageBlit,
    filter: vk::Filter,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_blit_image)(
            command_buffer,
            source,
            source_layout,
            destination,
            destination_layout,
            region_count,
            regions,
            filter,
        )
    };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let blits: Vec<ImageBlit> = if regions.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
            .iter()
            .map(|region| ImageBlit {
                source_subresource: subresource_layers(&region.src_subresource),
                source_offsets: [
                    [
                        region.src_offsets[0].x,
                        region.src_offsets[0].y,
                        region.src_offsets[0].z,
                    ],
                    [
                        region.src_offsets[1].x,
                        region.src_offsets[1].y,
                        region.src_offsets[1].z,
                    ],
                ],
                destination_subresource: subresource_layers(&region.dst_subresource),
                destination_offsets: [
                    [
                        region.dst_offsets[0].x,
                        region.dst_offsets[0].y,
                        region.dst_offsets[0].z,
                    ],
                    [
                        region.dst_offsets[1].x,
                        region.dst_offsets[1].y,
                        region.dst_offsets[1].z,
                    ],
                ],
            })
            .collect()
    };
    let source = layer.object_id(ObjectKind::Image, handle_of(source));
    let destination = layer.object_id(ObjectKind::Image, handle_of(destination));
    layer.set_image_layout(source, source_layout.as_raw() as u32);
    layer.set_image_layout(destination, destination_layout.as_raw() as u32);
    layer.record_command(
        command_buffer,
        Command::BlitImage {
            source,
            destination,
            filter: filter.as_raw() as u32,
            regions: blits,
        },
    );
}

pub unsafe extern "system" fn resolve_image(
    command_buffer: vk::CommandBuffer,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    region_count: u32,
    regions: *const vk::ImageResolve,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_resolve_image)(
            command_buffer,
            source,
            source_layout,
            destination,
            destination_layout,
            region_count,
            regions,
        )
    };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let resolved: Vec<ImageResolve> = if regions.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
            .iter()
            .map(|region| ImageResolve {
                source_subresource: subresource_layers(&region.src_subresource),
                source_offset: [
                    region.src_offset.x,
                    region.src_offset.y,
                    region.src_offset.z,
                ],
                destination_subresource: subresource_layers(&region.dst_subresource),
                destination_offset: [
                    region.dst_offset.x,
                    region.dst_offset.y,
                    region.dst_offset.z,
                ],
                extent: [
                    region.extent.width,
                    region.extent.height,
                    region.extent.depth,
                ],
            })
            .collect()
    };
    let source = layer.object_id(ObjectKind::Image, handle_of(source));
    let destination = layer.object_id(ObjectKind::Image, handle_of(destination));
    layer.set_image_layout(source, source_layout.as_raw() as u32);
    layer.set_image_layout(destination, destination_layout.as_raw() as u32);
    layer.record_command(
        command_buffer,
        Command::ResolveImage {
            source,
            destination,
            regions: resolved,
        },
    );
}

pub unsafe extern "system" fn clear_color_image(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    value: *const vk::ClearColorValue,
    range_count: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_clear_color_image)(command_buffer, image, layout, value, range_count, ranges)
    };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let id = layer.object_id(ObjectKind::Image, handle_of(image));
    layer.set_image_layout(id, layout.as_raw() as u32);
    let clear = if value.is_null() {
        [0u8; 16]
    } else {
        raw_clear(unsafe { &*value.cast::<vk::ClearValue>() })
    };
    layer.record_command(
        command_buffer,
        Command::ClearColorImage {
            image: id,
            layout: layout.as_raw() as u32,
            value: clear,
            ranges: subresource_ranges(range_count, ranges),
        },
    );
}

fn subresource_ranges(
    count: u32,
    ranges: *const vk::ImageSubresourceRange,
) -> Vec<SubresourceRange> {
    if ranges.is_null() {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(ranges, count as usize) }
        .iter()
        .map(subresource_range)
        .collect()
}

pub unsafe extern "system" fn clear_depth_stencil_image(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    value: *const vk::ClearDepthStencilValue,
    range_count: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe {
        (next.cmd_clear_depth_stencil_image)(
            command_buffer,
            image,
            layout,
            value,
            range_count,
            ranges,
        )
    };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let id = layer.object_id(ObjectKind::Image, handle_of(image));
    layer.set_image_layout(id, layout.as_raw() as u32);
    let (depth, stencil) = if value.is_null() {
        (0.0, 0)
    } else {
        let value = unsafe { &*value };
        (value.depth, value.stencil)
    };
    layer.record_command(
        command_buffer,
        Command::ClearDepthStencilImage {
            image: id,
            layout: layout.as_raw() as u32,
            depth,
            stencil,
            ranges: subresource_ranges(range_count, ranges),
        },
    );
}

pub unsafe extern "system" fn fill_buffer(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    data: u32,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_fill_buffer)(command_buffer, buffer, offset, size, data) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    layer.record_command(
        command_buffer,
        Command::FillBuffer {
            buffer,
            offset,
            size,
            data,
        },
    );
}

pub unsafe extern "system" fn update_buffer(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    data: *const std::ffi::c_void,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    unsafe { (next.cmd_update_buffer)(command_buffer, buffer, offset, size, data) };
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let contents = if data.is_null() || size == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size as usize) }.to_vec()
    };
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    layer.record_command(
        command_buffer,
        Command::UpdateBuffer {
            buffer,
            offset,
            data: contents,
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
    let copied = buffer_image_copies(region_count, regions);
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    let image = layer.object_id(ObjectKind::Image, handle_of(image));
    layer.set_image_layout(image, layout.as_raw() as u32);
    layer.record_command(
        command_buffer,
        Command::CopyBufferImage {
            buffer,
            image,
            to_image: true,
            regions: copied,
        },
    );
}

fn buffer_image_copies(
    region_count: u32,
    regions: *const vk::BufferImageCopy,
) -> Vec<BufferImageCopy> {
    if regions.is_null() {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
        .iter()
        .map(|region| BufferImageCopy {
            buffer_offset: region.buffer_offset,
            buffer_row_length: region.buffer_row_length,
            buffer_image_height: region.buffer_image_height,
            image_subresource: subresource_layers(&region.image_subresource),
            image_offset: [
                region.image_offset.x,
                region.image_offset.y,
                region.image_offset.z,
            ],
            image_extent: [
                region.image_extent.width,
                region.image_extent.height,
                region.image_extent.depth,
            ],
        })
        .collect()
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
    let copied = buffer_image_copies(region_count, regions);
    let buffer = layer.object_id(ObjectKind::Buffer, handle_of(buffer));
    let image = layer.object_id(ObjectKind::Image, handle_of(image));
    layer.set_image_layout(image, layout.as_raw() as u32);
    layer.record_command(
        command_buffer,
        Command::CopyBufferImage {
            buffer,
            image,
            to_image: false,
            regions: copied,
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
    if !layer.capturing() {
        return;
    }
    let memories: Vec<MemoryBarrier> = if memory_barriers.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(memory_barriers, memory_barrier_count as usize) }
            .iter()
            .map(|barrier| MemoryBarrier {
                source_access: u64::from(barrier.src_access_mask.as_raw()),
                destination_access: u64::from(barrier.dst_access_mask.as_raw()),
            })
            .collect()
    };
    let buffers: Vec<BufferBarrier> = if buffer_barriers.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(buffer_barriers, buffer_barrier_count as usize) }
            .iter()
            .map(|barrier| buffer_barrier_one(&mut layer, barrier))
            .collect()
    };
    let images: Vec<ImageBarrier> = if image_barriers.is_null() {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(image_barriers, image_barrier_count as usize) }
            .iter()
            .map(|barrier| image_barrier_one(&mut layer, barrier))
            .collect()
    };
    apply_barrier_layouts(&mut layer, &images);
    layer.record_command(
        command_buffer,
        Command::PipelineBarrier {
            source_stage: u64::from(source_stage.as_raw()),
            destination_stage: u64::from(destination_stage.as_raw()),
            dependency_flags: dependency_flags.as_raw(),
            memory_barriers: memories,
            buffer_barriers: buffers,
            image_barriers: images,
        },
    );
}

pub unsafe extern "system" fn pipeline_barrier2(
    command_buffer: vk::CommandBuffer,
    dependency_info: *const vk::DependencyInfo<'_>,
) {
    let Some(next) = state::command_buffer_next(command_buffer) else {
        return;
    };
    let Some(next_barrier) = next.cmd_pipeline_barrier2 else {
        return;
    };
    unsafe { next_barrier(command_buffer, dependency_info) };
    if dependency_info.is_null() {
        return;
    }
    let mut layer = state::layer();
    if !layer.capturing() {
        return;
    }
    let info = unsafe { &*dependency_info };
    let memories: Vec<MemoryBarrier> = if info.p_memory_barriers.is_null() {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(info.p_memory_barriers, info.memory_barrier_count as usize)
        }
        .iter()
        .map(|barrier| MemoryBarrier {
            source_access: barrier.src_access_mask.as_raw(),
            destination_access: barrier.dst_access_mask.as_raw(),
        })
        .collect()
    };
    let buffers: Vec<BufferBarrier> = if info.p_buffer_memory_barriers.is_null() {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_buffer_memory_barriers,
                info.buffer_memory_barrier_count as usize,
            )
        }
        .iter()
        .map(|barrier| buffer_barrier_two(&mut layer, barrier))
        .collect()
    };
    let images: Vec<ImageBarrier> = if info.p_image_memory_barriers.is_null() {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_image_memory_barriers,
                info.image_memory_barrier_count as usize,
            )
        }
        .iter()
        .map(|barrier| image_barrier_two(&mut layer, barrier))
        .collect()
    };
    apply_barrier_layouts(&mut layer, &images);
    layer.record_command(
        command_buffer,
        Command::PipelineBarrier {
            source_stage: 0,
            destination_stage: 0,
            dependency_flags: info.dependency_flags.as_raw(),
            memory_barriers: memories,
            buffer_barriers: buffers,
            image_barriers: images,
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
    let name = crate::translate::c_string(info.p_label_name);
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
    let name = crate::translate::c_string(unsafe { &*label_info }.p_label_name);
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
    let name = crate::translate::c_string(info.p_marker_name);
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
    let name = crate::translate::c_string(unsafe { &*marker_info }.p_marker_name);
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
    let handles: Vec<vk::CommandBuffer> =
        unsafe { std::slice::from_raw_parts(command_buffers, count as usize) }.to_vec();
    let mut children = Vec::with_capacity(handles.len());
    for child in handles {
        match layer.recording_of(child) {
            Some(recording) => children.push(recording),
            None => {
                layer.warning(
                    "capture executed a command buffer that was never recorded".to_owned(),
                );
                children.push(lampas_model::vulkan::Recording {
                    buffer: layer.object_id(ObjectKind::CommandBuffer, handle_of(child)),
                    recording: 0,
                });
            }
        }
    }
    layer.record_command(
        command_buffer,
        Command::ExecuteCommands {
            command_buffers: children,
        },
    );
}
