use ash::vk::{self, Handle};
use lampas_core::ObjectKind;

use crate::address::{
    BindIndexBuffer3Info, BindVertexBuffer3Info, ConditionalRenderingBeginInfo2,
    CopyDeviceMemoryImageInfo, CopyDeviceMemoryInfo, DeviceAddressRange, DispatchIndirect2Info,
    DrawIndirect2Info, DrawIndirectCount2Info, MemoryMarkerInfoAmd, StridedDeviceAddressRange,
};
use crate::state;

fn handle_of<H: Handle>(handle: H) -> usize {
    handle.as_raw() as usize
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
    let capturing = state::tables().capturing();
    let info = unsafe { &*allocate_info };
    let count = info.command_buffer_count as usize;
    let level = info.level.as_raw() as u32;
    let pool = handle_of(info.command_pool);
    let created = unsafe { std::slice::from_raw_parts(command_buffers, count) };
    for command_buffer in created {
        let id = if capturing {
            state::register_object_shared(
                device,
                ObjectKind::CommandBuffer,
                handle_of(*command_buffer),
                lampas_model::vulkan::Object::CommandBuffer(lampas_model::vulkan::CommandBuffer {
                    level,
                }),
                crate::state::ResourceEntry::Other,
            )
        } else {
            lampas_core::ObjectId::NONE
        };
        crate::frame::register_command_buffer_shared(
            *command_buffer,
            id,
            level,
            pool,
            std::sync::Arc::clone(&next),
        );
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
    let freed = unsafe { std::slice::from_raw_parts(command_buffers, count as usize) };
    for command_buffer in freed {
        crate::frame::free_command_buffer_shared(*command_buffer);
        state::destroy_object_shared(ObjectKind::CommandBuffer, handle_of(*command_buffer));
    }
}

pub unsafe extern "system" fn reset_command_buffer(
    command_buffer: vk::CommandBuffer,
    flags: vk::CommandBufferResetFlags,
) -> vk::Result {
    state::with_command_buffer(
        command_buffer,
        |next, _entry| {
            let result = unsafe { (next.reset_command_buffer)(command_buffer, flags) };
            if result != vk::Result::SUCCESS {
                return result;
            }
            crate::frame::reset_recording_shared(command_buffer);
            result
        },
        || vk::Result::ERROR_INITIALIZATION_FAILED,
    )
}

pub unsafe extern "system" fn begin_command_buffer(
    command_buffer: vk::CommandBuffer,
    begin_info: *const vk::CommandBufferBeginInfo<'_>,
) -> vk::Result {
    state::with_command_buffer(
        command_buffer,
        |next, _entry| {
            let result = unsafe { (next.begin_command_buffer)(command_buffer, begin_info) };
            if result != vk::Result::SUCCESS {
                return result;
            }
            let begin = if begin_info.is_null() {
                None
            } else {
                Some(unsafe { &*begin_info })
            };
            crate::frame::begin_recording_shared(command_buffer, begin);
            result
        },
        || vk::Result::ERROR_INITIALIZATION_FAILED,
    )
}

pub unsafe extern "system" fn end_command_buffer(command_buffer: vk::CommandBuffer) -> vk::Result {
    state::with_command_buffer(
        command_buffer,
        |next, _entry| {
            let result = unsafe { (next.end_command_buffer)(command_buffer) };
            crate::clock::flush_thread_clock();
            result
        },
        || vk::Result::ERROR_INITIALIZATION_FAILED,
    )
}

pub unsafe extern "system" fn begin_render_pass(
    command_buffer: vk::CommandBuffer,
    begin_info: *const vk::RenderPassBeginInfo<'_>,
    contents: vk::SubpassContents,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_begin_render_pass)(command_buffer, begin_info, contents) };
            if begin_info.is_null() {
                return;
            }
            if !state::tables().capturing() {
                return;
            }
            crate::emit::render::begin_render_pass(entry, unsafe { &*begin_info }, contents);
        },
        || {},
    );
}

pub unsafe extern "system" fn begin_render_pass2(
    command_buffer: vk::CommandBuffer,
    begin_info: *const vk::RenderPassBeginInfo<'_>,
    subpass_info: *const vk::SubpassBeginInfo<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(begin) =
                state::next_function(next.cmd_begin_render_pass2, "vkCmdBeginRenderPass2")
            else {
                return;
            };
            unsafe { begin(command_buffer, begin_info, subpass_info) };
            if begin_info.is_null() || subpass_info.is_null() {
                return;
            }
            if !state::tables().capturing() {
                return;
            }
            let contents = unsafe { (*subpass_info).contents };
            crate::emit::render::begin_render_pass(entry, unsafe { &*begin_info }, contents);
        },
        || {},
    );
}

pub unsafe extern "system" fn next_subpass(
    command_buffer: vk::CommandBuffer,
    contents: vk::SubpassContents,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_next_subpass)(command_buffer, contents) };
            crate::emit::render::next_subpass(entry, contents);
        },
        || {},
    );
}

pub unsafe extern "system" fn next_subpass2(
    command_buffer: vk::CommandBuffer,
    subpass_info: *const vk::SubpassBeginInfo<'_>,
    end_info: *const vk::SubpassEndInfo<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(subpass) = state::next_function(next.cmd_next_subpass2, "vkCmdNextSubpass2")
            else {
                return;
            };
            unsafe { subpass(command_buffer, subpass_info, end_info) };
            if subpass_info.is_null() {
                return;
            }
            if !state::tables().capturing() {
                return;
            }
            crate::emit::render::next_subpass(entry, unsafe { (*subpass_info).contents });
        },
        || {},
    );
}

pub unsafe extern "system" fn end_render_pass(command_buffer: vk::CommandBuffer) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_end_render_pass)(command_buffer) };
            crate::emit::render::end_render_pass(entry);
        },
        || {},
    );
}

pub unsafe extern "system" fn end_render_pass2(
    command_buffer: vk::CommandBuffer,
    end_info: *const vk::SubpassEndInfo<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(end) = state::next_function(next.cmd_end_render_pass2, "vkCmdEndRenderPass2")
            else {
                return;
            };
            unsafe { end(command_buffer, end_info) };
            crate::emit::render::end_render_pass(entry);
        },
        || {},
    );
}

pub unsafe extern "system" fn begin_rendering(
    command_buffer: vk::CommandBuffer,
    rendering_info: *const vk::RenderingInfo<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_begin) =
                state::next_function(next.cmd_begin_rendering, "vkCmdBeginRendering")
            else {
                return;
            };
            unsafe { next_begin(command_buffer, rendering_info) };
            if rendering_info.is_null() {
                return;
            }
            if !state::tables().capturing() {
                return;
            }
            let info = unsafe { &*rendering_info };
            unsupported_rendering_attachment(info.p_next);
            crate::emit::render::begin_rendering(entry, info);
        },
        || {},
    );
}

fn unsupported_rendering_attachment(next: *const std::ffi::c_void) {
    let modeled = [
        vk::StructureType::RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR.as_raw(),
        vk::StructureType::RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_INFO_EXT.as_raw(),
    ];
    unsafe {
        crate::ffi::chain_each(next, |structure_type| {
            if !modeled.contains(&structure_type) {
                state::warning_now(format!(
                    "a dynamic render pass carries a pNext structure of type {structure_type}, which lampas does not model, so the captured frame does not include it"
                ));
            }
        });
    }
}

fn warn_unmodeled_chain(subject: &str, next: *const std::ffi::c_void) {
    if next.is_null() {
        return;
    }
    let mut types = Vec::new();
    unsafe { crate::ffi::chain_each(next, |structure_type| types.push(structure_type)) };
    state::warning_now(format!(
        "{subject} carries pNext structures {types:?}, which lampas does not model, so the replay ignores them"
    ));
}

pub unsafe extern "system" fn end_rendering(command_buffer: vk::CommandBuffer) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_end) = state::next_function(next.cmd_end_rendering, "vkCmdEndRendering")
            else {
                return;
            };
            unsafe { next_end(command_buffer) };
            crate::emit::render::end_rendering(entry);
        },
        || {},
    );
}

pub unsafe extern "system" fn end_rendering2(
    command_buffer: vk::CommandBuffer,
    info: *const std::ffi::c_void,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_end) =
                state::next_function(next.cmd_end_rendering2, "vkCmdEndRendering2KHR")
            else {
                return;
            };
            unsafe { next_end(command_buffer, info) };
            crate::emit::render::end_rendering(entry);
        },
        || {},
    );
}

pub unsafe extern "system" fn bind_pipeline(
    command_buffer: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_bind_pipeline)(command_buffer, bind_point, pipeline) };
            crate::emit::draw::bind_pipeline(entry, bind_point, pipeline);
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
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
            crate::emit::descriptor::bind_descriptor_sets(
                entry,
                bind_point,
                layout,
                first_set,
                set_count,
                descriptor_sets,
                dynamic_offset_count,
                dynamic_offsets,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn bind_descriptor_sets2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::BindDescriptorSetsInfoKHR<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(bind) = state::next_function(
                next.cmd_bind_descriptor_sets2,
                "vkCmdBindDescriptorSets2KHR",
            ) else {
                return;
            };
            unsafe { bind(command_buffer, info) };
            if info.is_null() {
                return;
            }
            crate::emit::descriptor::bind_descriptor_sets2(entry, unsafe { &*info });
        },
        || {},
    );
}

pub unsafe extern "system" fn bind_descriptor_buffers(
    command_buffer: vk::CommandBuffer,
    buffer_count: u32,
    infos: *const vk::DescriptorBufferBindingInfoEXT<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(bind) = state::next_function(
                next.cmd_bind_descriptor_buffers,
                "vkCmdBindDescriptorBuffersEXT",
            ) else {
                return;
            };
            unsafe { bind(command_buffer, buffer_count, infos) };
            if infos.is_null() || buffer_count == 0 {
                return;
            }
            let buffers =
                crate::emit::descriptor::bind_descriptor_buffers(entry, buffer_count, infos);
            if !state::tables().capturing() {
                return;
            }
            crate::frame::set_descriptor_buffers_shared(command_buffer, buffers);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_descriptor_buffer_offsets(
    command_buffer: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    first_set: u32,
    set_count: u32,
    buffer_indices: *const u32,
    offsets: *const vk::DeviceSize,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(bind) = state::next_function(
                next.cmd_set_descriptor_buffer_offsets,
                "vkCmdSetDescriptorBufferOffsetsEXT",
            ) else {
                return;
            };
            unsafe {
                bind(
                    command_buffer,
                    bind_point,
                    layout,
                    first_set,
                    set_count,
                    buffer_indices,
                    offsets,
                )
            };
            if set_count == 0 || buffer_indices.is_null() || offsets.is_null() {
                return;
            }
            let bound = crate::frame::command_buffer_descriptor_buffers_shared(command_buffer);
            crate::emit::descriptor::set_descriptor_buffer_offsets(
                entry,
                bind_point,
                layout,
                first_set,
                set_count,
                buffer_indices,
                offsets,
                &bound,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn push_descriptor_set(
    command_buffer: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    set: u32,
    write_count: u32,
    writes: *const vk::WriteDescriptorSet<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(push) =
                state::next_function(next.cmd_push_descriptor_set, "vkCmdPushDescriptorSetKHR")
            else {
                return;
            };
            unsafe { push(command_buffer, bind_point, layout, set, write_count, writes) };
            crate::emit::descriptor::push_descriptor_set(
                entry,
                &[bind_point],
                layout,
                set,
                writes,
                write_count,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn push_descriptor_set2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::PushDescriptorSetInfoKHR<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(push) =
                state::next_function(next.cmd_push_descriptor_set2, "vkCmdPushDescriptorSet2KHR")
            else {
                return;
            };
            unsafe { push(command_buffer, info) };
            if info.is_null() {
                return;
            }
            crate::emit::descriptor::push_descriptor_set2(entry, unsafe { &*info });
        },
        || {},
    );
}

pub unsafe extern "system" fn push_descriptor_set_with_template(
    command_buffer: vk::CommandBuffer,
    template: vk::DescriptorUpdateTemplate,
    layout: vk::PipelineLayout,
    set: u32,
    data: *const std::ffi::c_void,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(push) = state::next_function(
                next.cmd_push_descriptor_set_with_template,
                "vkCmdPushDescriptorSetWithTemplateKHR",
            ) else {
                return;
            };
            unsafe { push(command_buffer, template, layout, set, data) };
            crate::emit::descriptor::push_descriptor_set_with_template(
                entry, template, layout, set, data,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn push_descriptor_set_with_template2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::PushDescriptorSetWithTemplateInfoKHR<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(push) = state::next_function(
                next.cmd_push_descriptor_set_with_template2,
                "vkCmdPushDescriptorSetWithTemplate2KHR",
            ) else {
                return;
            };
            unsafe { push(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            crate::emit::descriptor::push_descriptor_set_with_template(
                entry,
                info.descriptor_update_template,
                info.layout,
                info.set,
                info.p_data,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn bind_vertex_buffers(
    command_buffer: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    buffers: *const vk::Buffer,
    offsets: *const vk::DeviceSize,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_bind_vertex_buffers)(
                    command_buffer,
                    first_binding,
                    binding_count,
                    buffers,
                    offsets,
                )
            };
            crate::emit::draw::bind_vertex_buffers(
                entry,
                first_binding,
                binding_count,
                buffers,
                offsets,
            );
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_bind) =
                state::next_function(next.cmd_bind_vertex_buffers2, "vkCmdBindVertexBuffers2")
            else {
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
            crate::emit::draw::bind_vertex_buffers2(
                entry,
                first_binding,
                binding_count,
                buffers,
                offsets,
                sizes,
                strides,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn bind_index_buffer(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_bind_index_buffer)(command_buffer, buffer, offset, index_type) };
            crate::emit::draw::bind_index_buffer(entry, buffer, offset, index_type, None);
        },
        || {},
    );
}

pub unsafe extern "system" fn bind_index_buffer2(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    index_type: vk::IndexType,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(bind) =
                state::next_function(next.cmd_bind_index_buffer2, "vkCmdBindIndexBuffer2")
            else {
                return;
            };
            unsafe { bind(command_buffer, buffer, offset, size, index_type) };
            crate::emit::draw::bind_index_buffer(entry, buffer, offset, index_type, Some(size));
        },
        || {},
    );
}

pub unsafe extern "system" fn bind_index_buffer3(
    command_buffer: vk::CommandBuffer,
    info: *const BindIndexBuffer3Info,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(bind) =
                state::next_function(next.cmd_bind_index_buffer3, "vkCmdBindIndexBuffer3KHR")
            else {
                return;
            };
            unsafe { bind(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            let Some(slice) = crate::emit::transfer::resolve_slice(
                info.address_range.address,
                "vkCmdBindIndexBuffer3KHR",
            ) else {
                return;
            };
            crate::emit::draw::bind_index_buffer(
                entry,
                vk::Buffer::from_raw(
                    crate::state::tables()
                        .handles()
                        .handle(slice.buffer)
                        .unwrap_or(0) as u64,
                ),
                slice.offset,
                info.index_type,
                Some(info.address_range.size),
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn bind_vertex_buffers3(
    command_buffer: vk::CommandBuffer,
    first_binding: u32,
    binding_count: u32,
    infos: *const BindVertexBuffer3Info,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(bind) =
                state::next_function(next.cmd_bind_vertex_buffers3, "vkCmdBindVertexBuffers3KHR")
            else {
                return;
            };
            unsafe { bind(command_buffer, first_binding, binding_count, infos) };
            if infos.is_null() || binding_count == 0 {
                return;
            }
            let infos = unsafe { std::slice::from_raw_parts(infos, binding_count as usize) };
            let mut buffers = Vec::with_capacity(infos.len());
            let mut offsets = Vec::with_capacity(infos.len());
            let mut sizes = Vec::with_capacity(infos.len());
            let mut strides = Vec::with_capacity(infos.len());
            for info in infos {
                let Some(slice) = crate::emit::transfer::resolve_slice(
                    info.address_range.address,
                    "vkCmdBindVertexBuffers3KHR",
                ) else {
                    state::blocker_now(
                        "vkCmdBindVertexBuffers3KHR named a device address range the capture could not attribute, so the capture cannot reconstruct vertex bindings"
                            .to_owned(),
                    );
                    return;
                };
                let handle = crate::state::tables()
                    .handles()
                    .handle(slice.buffer)
                    .unwrap_or(0);
                buffers.push(vk::Buffer::from_raw(handle as u64));
                offsets.push(slice.offset);
                sizes.push(info.address_range.size);
                strides.push(if info.set_stride != 0 {
                    Some(info.address_range.stride)
                } else {
                    None
                });
            }
            let size_slice: Vec<u64> = sizes;
            let stride_values: Vec<u64> =
                strides.iter().map(|stride| stride.unwrap_or(0)).collect();
            if strides.iter().any(Option::is_some) && strides.iter().any(Option::is_none) {
                state::blocker_now(
                    "vkCmdBindVertexBuffers3KHR mixed bindings with and without explicit strides, which the capture cannot express"
                        .to_owned(),
                );
                return;
            }
            let strides_present = strides.iter().any(Option::is_some);
            crate::emit::draw::bind_vertex_buffers2(
                entry,
                first_binding,
                buffers.len() as u32,
                buffers.as_ptr(),
                offsets.as_ptr(),
                size_slice.as_ptr(),
                if strides_present {
                    stride_values.as_ptr()
                } else {
                    std::ptr::null()
                },
            );
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_push_constants)(command_buffer, layout, stages, offset, size, values)
            };
            crate::emit::draw::push_constants(entry, layout, stages, offset, size, values);
        },
        || {},
    );
}

pub unsafe extern "system" fn push_constants2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::PushConstantsInfoKHR<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(push) =
                state::next_function(next.cmd_push_constants2, "vkCmdPushConstants2KHR")
            else {
                return;
            };
            unsafe { push(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            crate::emit::draw::push_constants(
                entry,
                info.layout,
                info.stage_flags,
                info.offset,
                info.size,
                info.p_values,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn set_viewport(
    command_buffer: vk::CommandBuffer,
    first_viewport: u32,
    viewport_count: u32,
    viewports: *const vk::Viewport,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_set_viewport)(command_buffer, first_viewport, viewport_count, viewports)
            };
            crate::emit::draw::set_viewport(
                entry,
                first_viewport,
                viewport_count,
                viewports,
                false,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn set_scissor(
    command_buffer: vk::CommandBuffer,
    first_scissor: u32,
    scissor_count: u32,
    scissors: *const vk::Rect2D,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_set_scissor)(command_buffer, first_scissor, scissor_count, scissors)
            };
            crate::emit::draw::set_scissor(entry, first_scissor, scissor_count, scissors, false);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_viewport_with_count(
    command_buffer: vk::CommandBuffer,
    viewport_count: u32,
    viewports: *const vk::Viewport,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_set) = state::next_function(
                next.cmd_set_viewport_with_count,
                "vkCmdSetViewportWithCount",
            ) else {
                return;
            };
            unsafe { next_set(command_buffer, viewport_count, viewports) };
            crate::emit::draw::set_viewport(entry, 0, viewport_count, viewports, true);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_scissor_with_count(
    command_buffer: vk::CommandBuffer,
    scissor_count: u32,
    scissors: *const vk::Rect2D,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_set) =
                state::next_function(next.cmd_set_scissor_with_count, "vkCmdSetScissorWithCount")
            else {
                return;
            };
            unsafe { next_set(command_buffer, scissor_count, scissors) };
            crate::emit::draw::set_scissor(entry, 0, scissor_count, scissors, true);
        },
        || {},
    );
}

pub unsafe extern "system" fn draw(
    command_buffer: vk::CommandBuffer,
    vertex_count: u32,
    instance_count: u32,
    first_vertex: u32,
    first_instance: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_draw)(
                    command_buffer,
                    vertex_count,
                    instance_count,
                    first_vertex,
                    first_instance,
                )
            };
            crate::emit::draw::draw(
                entry,
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            );
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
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
            crate::emit::draw::draw_indexed(
                entry,
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_indirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_draw_indirect)(command_buffer, buffer, offset, draw_count, stride) };
            crate::emit::draw::draw_indirect(entry, buffer, offset, draw_count, stride, false);
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_indexed_indirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_draw_indexed_indirect)(command_buffer, buffer, offset, draw_count, stride)
            };
            crate::emit::draw::draw_indirect(entry, buffer, offset, draw_count, stride, true);
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_draw) =
                state::next_function(next.cmd_draw_indirect_count, "vkCmdDrawIndirectCount")
            else {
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
            crate::emit::draw::draw_indirect_count(
                entry,
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
                false,
            );
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_draw) = state::next_function(
                next.cmd_draw_indexed_indirect_count,
                "vkCmdDrawIndexedIndirectCount",
            ) else {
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
            crate::emit::draw::draw_indirect_count(
                entry,
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
                true,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_indirect2(
    command_buffer: vk::CommandBuffer,
    info: *const DrawIndirect2Info,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_draw_indirect2, "vkCmdDrawIndirect2KHR")
            else {
                return;
            };
            unsafe { call(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            let Some(slice) = crate::emit::transfer::resolve_slice(
                info.address_range.address,
                "vkCmdDrawIndirect2KHR",
            ) else {
                return;
            };
            let handle = crate::state::tables()
                .handles()
                .handle(slice.buffer)
                .unwrap_or(0);
            crate::emit::draw::draw_indirect(
                entry,
                vk::Buffer::from_raw(handle as u64),
                slice.offset,
                info.draw_count,
                info.address_range.stride as u32,
                false,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_indexed_indirect2(
    command_buffer: vk::CommandBuffer,
    info: *const DrawIndirect2Info,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(
                next.cmd_draw_indexed_indirect2,
                "vkCmdDrawIndexedIndirect2KHR",
            ) else {
                return;
            };
            unsafe { call(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            let Some(slice) = crate::emit::transfer::resolve_slice(
                info.address_range.address,
                "vkCmdDrawIndexedIndirect2KHR",
            ) else {
                return;
            };
            let handle = crate::state::tables()
                .handles()
                .handle(slice.buffer)
                .unwrap_or(0);
            crate::emit::draw::draw_indirect(
                entry,
                vk::Buffer::from_raw(handle as u64),
                slice.offset,
                info.draw_count,
                info.address_range.stride as u32,
                true,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_indirect_count2(
    command_buffer: vk::CommandBuffer,
    info: *const DrawIndirectCount2Info,
) {
    address_draw_indirect_count(command_buffer, info, false);
}

pub unsafe extern "system" fn draw_indexed_indirect_count2(
    command_buffer: vk::CommandBuffer,
    info: *const DrawIndirectCount2Info,
) {
    address_draw_indirect_count(command_buffer, info, true);
}

fn address_draw_indirect_count(
    command_buffer: vk::CommandBuffer,
    info: *const DrawIndirectCount2Info,
    indexed: bool,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            if indexed {
                let Some(call) = state::next_function(
                    next.cmd_draw_indexed_indirect_count2,
                    "vkCmdDrawIndexedIndirectCount2KHR",
                ) else {
                    return;
                };
                unsafe { call(command_buffer, info) };
            } else {
                let Some(call) = state::next_function(
                    next.cmd_draw_indirect_count2,
                    "vkCmdDrawIndirectCount2KHR",
                ) else {
                    return;
                };
                unsafe { call(command_buffer, info) };
            }
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            let name = if indexed {
                "vkCmdDrawIndexedIndirectCount2KHR"
            } else {
                "vkCmdDrawIndirectCount2KHR"
            };
            let Some(args) = crate::emit::transfer::resolve_slice(info.address_range.address, name)
            else {
                return;
            };
            let Some(count) =
                crate::emit::transfer::resolve_slice(info.count_address_range.address, name)
            else {
                return;
            };
            let tables = crate::state::tables();
            let args_handle = tables.handles().handle(args.buffer).unwrap_or(0);
            let count_handle = tables.handles().handle(count.buffer).unwrap_or(0);
            crate::emit::draw::draw_indirect_count(
                entry,
                vk::Buffer::from_raw(args_handle as u64),
                args.offset,
                vk::Buffer::from_raw(count_handle as u64),
                count.offset,
                info.max_draw_count,
                info.address_range.stride as u32,
                indexed,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn dispatch(
    command_buffer: vk::CommandBuffer,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_dispatch)(command_buffer, group_count_x, group_count_y, group_count_z)
            };
            crate::emit::draw::dispatch(entry, group_count_x, group_count_y, group_count_z);
        },
        || {},
    );
}

pub unsafe extern "system" fn dispatch_indirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_dispatch_indirect)(command_buffer, buffer, offset) };
            crate::emit::draw::dispatch_indirect(entry, buffer, offset);
        },
        || {},
    );
}

pub unsafe extern "system" fn dispatch_indirect2(
    command_buffer: vk::CommandBuffer,
    info: *const DispatchIndirect2Info,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) =
                state::next_function(next.cmd_dispatch_indirect2, "vkCmdDispatchIndirect2KHR")
            else {
                return;
            };
            unsafe { call(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            let Some(slice) = crate::emit::transfer::resolve_slice(
                info.address_range.address,
                "vkCmdDispatchIndirect2KHR",
            ) else {
                return;
            };
            let handle = crate::state::tables()
                .handles()
                .handle(slice.buffer)
                .unwrap_or(0);
            crate::emit::draw::dispatch_indirect(
                entry,
                vk::Buffer::from_raw(handle as u64),
                slice.offset,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_buffer(
    command_buffer: vk::CommandBuffer,
    source: vk::Buffer,
    destination: vk::Buffer,
    region_count: u32,
    regions: *const vk::BufferCopy,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_copy_buffer)(command_buffer, source, destination, region_count, regions)
            };
            crate::emit::transfer::copy_buffer(entry, source, destination, region_count, regions);
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_buffer2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::CopyBufferInfo2<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(copy) = state::next_function(next.cmd_copy_buffer2, "vkCmdCopyBuffer2") else {
                return;
            };
            unsafe { copy(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            warn_unmodeled_chain(
                "vkCmdCopyBuffer2",
                if info.p_regions.is_null() || info.region_count == 0 {
                    std::ptr::null()
                } else {
                    unsafe { (*info.p_regions).p_next }
                },
            );
            crate::emit::transfer::copy_buffer2(entry, info);
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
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
            crate::emit::transfer::copy_image(
                entry,
                source,
                source_layout,
                destination,
                destination_layout,
                region_count,
                regions,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_image2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::CopyImageInfo2<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(copy) = state::next_function(next.cmd_copy_image2, "vkCmdCopyImage2") else {
                return;
            };
            unsafe { copy(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            warn_unmodeled_chain(
                "vkCmdCopyImage2",
                if info.p_regions.is_null() || info.region_count == 0 {
                    std::ptr::null()
                } else {
                    unsafe { (*info.p_regions).p_next }
                },
            );
            crate::emit::transfer::copy_image2(entry, info);
        },
        || {},
    );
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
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
            crate::emit::transfer::blit_image(
                entry,
                source,
                source_layout,
                destination,
                destination_layout,
                filter,
                region_count,
                regions,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn blit_image2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::BlitImageInfo2<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(blit) = state::next_function(next.cmd_blit_image2, "vkCmdBlitImage2") else {
                return;
            };
            unsafe { blit(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            warn_unmodeled_chain(
                "vkCmdBlitImage2",
                if info.p_regions.is_null() || info.region_count == 0 {
                    std::ptr::null()
                } else {
                    unsafe { (*info.p_regions).p_next }
                },
            );
            crate::emit::transfer::blit_image2(entry, info);
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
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
            crate::emit::transfer::resolve_image(
                entry,
                source,
                source_layout,
                destination,
                destination_layout,
                region_count,
                regions,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn resolve_image2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::ResolveImageInfo2<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(resolve) = state::next_function(next.cmd_resolve_image2, "vkCmdResolveImage2")
            else {
                return;
            };
            unsafe { resolve(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            warn_unmodeled_chain(
                "vkCmdResolveImage2",
                if info.p_regions.is_null() || info.region_count == 0 {
                    std::ptr::null()
                } else {
                    unsafe { (*info.p_regions).p_next }
                },
            );
            crate::emit::transfer::resolve_image2(entry, info);
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_clear_color_image)(
                    command_buffer,
                    image,
                    layout,
                    value,
                    range_count,
                    ranges,
                )
            };
            crate::emit::transfer::clear_color_image(
                entry,
                image,
                layout,
                value,
                range_count,
                ranges,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn clear_depth_stencil_image(
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    value: *const vk::ClearDepthStencilValue,
    range_count: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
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
            crate::emit::transfer::clear_depth_stencil_image(
                entry,
                image,
                layout,
                value,
                range_count,
                ranges,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn fill_buffer(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    data: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_fill_buffer)(command_buffer, buffer, offset, size, data) };
            crate::emit::transfer::fill_buffer(entry, buffer, offset, size, data);
        },
        || {},
    );
}

pub unsafe extern "system" fn update_buffer(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    data: *const std::ffi::c_void,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_update_buffer)(command_buffer, buffer, offset, size, data) };
            crate::emit::transfer::update_buffer(entry, buffer, offset, size, data);
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_memory(
    command_buffer: vk::CommandBuffer,
    info: *const CopyDeviceMemoryInfo,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_copy_memory, "vkCmdCopyMemoryKHR")
            else {
                return;
            };
            unsafe { call(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            if info.p_regions.is_null() || info.region_count == 0 {
                return;
            }
            let regions =
                unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) };
            let mut translated = Vec::with_capacity(regions.len());
            for region in regions {
                let Some(source) = crate::emit::transfer::resolve_slice(
                    region.src_range.address,
                    "vkCmdCopyMemoryKHR",
                ) else {
                    return;
                };
                let Some(destination) = crate::emit::transfer::resolve_slice(
                    region.dst_range.address,
                    "vkCmdCopyMemoryKHR",
                ) else {
                    return;
                };
                translated.push(lampas_model::vulkan::MemoryCopy {
                    source,
                    source_size: region.src_range.size,
                    source_flags: region.src_flags,
                    destination,
                    destination_size: region.dst_range.size,
                    destination_flags: region.dst_flags,
                });
            }
            crate::emit::transfer::copy_memory(entry, translated);
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_memory_to_image(
    command_buffer: vk::CommandBuffer,
    info: *const CopyDeviceMemoryImageInfo,
) {
    address_copy_memory_image(command_buffer, info, true);
}

pub unsafe extern "system" fn copy_image_to_memory(
    command_buffer: vk::CommandBuffer,
    info: *const CopyDeviceMemoryImageInfo,
) {
    address_copy_memory_image(command_buffer, info, false);
}

fn address_copy_memory_image(
    command_buffer: vk::CommandBuffer,
    info: *const CopyDeviceMemoryImageInfo,
    to_image: bool,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            if to_image {
                let Some(call) = state::next_function(
                    next.cmd_copy_memory_to_image,
                    "vkCmdCopyMemoryToImageKHR",
                ) else {
                    return;
                };
                unsafe { call(command_buffer, info) };
            } else {
                let Some(call) = state::next_function(
                    next.cmd_copy_image_to_memory,
                    "vkCmdCopyImageToMemoryKHR",
                ) else {
                    return;
                };
                unsafe { call(command_buffer, info) };
            }
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            let subject = if to_image {
                "vkCmdCopyMemoryToImageKHR"
            } else {
                "vkCmdCopyImageToMemoryKHR"
            };
            if info.p_regions.is_null() || info.region_count == 0 {
                return;
            }
            let regions =
                unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) };
            let mut translated = Vec::with_capacity(regions.len());
            for region in regions {
                let Some(buffer) =
                    crate::emit::transfer::resolve_slice(region.address_range.address, subject)
                else {
                    return;
                };
                translated.push(lampas_model::vulkan::MemoryImageCopy {
                    buffer,
                    size: region.address_range.size,
                    flags: region.address_flags,
                    buffer_row_length: region.address_row_length,
                    buffer_image_height: region.address_image_height,
                    image_subresource: crate::emit::subresource_layers(&region.image_subresource),
                    image_layout: region.image_layout.as_raw() as u32,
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
                });
            }
            let image = state::object_id_of(lampas_core::ObjectKind::Image, handle_of(info.image));
            crate::emit::transfer::copy_memory_image(entry, image, to_image, translated);
        },
        || {},
    );
}

pub unsafe extern "system" fn fill_memory(
    command_buffer: vk::CommandBuffer,
    destination: *const DeviceAddressRange,
    flags: u32,
    data: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_fill_memory, "vkCmdFillMemoryKHR")
            else {
                return;
            };
            unsafe { call(command_buffer, destination, flags, data) };
            if destination.is_null() {
                return;
            }
            let destination_range = unsafe { &*destination };
            let Some(slice) = crate::emit::transfer::resolve_slice(
                destination_range.address,
                "vkCmdFillMemoryKHR",
            ) else {
                return;
            };
            crate::emit::transfer::fill_memory(entry, slice, destination_range.size, data);
        },
        || {},
    );
}

pub unsafe extern "system" fn update_memory(
    command_buffer: vk::CommandBuffer,
    destination: *const DeviceAddressRange,
    flags: u32,
    data_size: vk::DeviceSize,
    data: *const std::ffi::c_void,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_update_memory, "vkCmdUpdateMemoryKHR")
            else {
                return;
            };
            unsafe { call(command_buffer, destination, flags, data_size, data) };
            if destination.is_null() || data.is_null() || data_size == 0 {
                return;
            }
            let destination_range = unsafe { &*destination };
            let Some(slice) = crate::emit::transfer::resolve_slice(
                destination_range.address,
                "vkCmdUpdateMemoryKHR",
            ) else {
                return;
            };
            let contents =
                unsafe { std::slice::from_raw_parts(data.cast::<u8>(), data_size as usize) };
            crate::emit::transfer::update_memory(entry, slice, contents);
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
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
            crate::emit::transfer::copy_buffer_to_image(
                entry,
                buffer,
                image,
                layout,
                region_count,
                regions,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_buffer_to_image2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::CopyBufferToImageInfo2<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(copy) =
                state::next_function(next.cmd_copy_buffer_to_image2, "vkCmdCopyBufferToImage2")
            else {
                return;
            };
            unsafe { copy(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            warn_unmodeled_chain(
                "vkCmdCopyBufferToImage2",
                if info.p_regions.is_null() || info.region_count == 0 {
                    std::ptr::null()
                } else {
                    unsafe { (*info.p_regions).p_next }
                },
            );
            crate::emit::transfer::copy_buffer_to_image2(entry, info);
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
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
            crate::emit::transfer::copy_image_to_buffer(
                entry,
                image,
                layout,
                buffer,
                region_count,
                regions,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_image_to_buffer2(
    command_buffer: vk::CommandBuffer,
    info: *const vk::CopyImageToBufferInfo2<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(copy) =
                state::next_function(next.cmd_copy_image_to_buffer2, "vkCmdCopyImageToBuffer2")
            else {
                return;
            };
            unsafe { copy(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            warn_unmodeled_chain(
                "vkCmdCopyImageToBuffer2",
                if info.p_regions.is_null() || info.region_count == 0 {
                    std::ptr::null()
                } else {
                    unsafe { (*info.p_regions).p_next }
                },
            );
            crate::emit::transfer::copy_image_to_buffer2(entry, info);
        },
        || {},
    );
}

pub unsafe extern "system" fn clear_attachments(
    command_buffer: vk::CommandBuffer,
    attachment_count: u32,
    attachments: *const vk::ClearAttachment,
    rect_count: u32,
    rects: *const vk::ClearRect,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(clear) =
                state::next_function(next.cmd_clear_attachments, "vkCmdClearAttachments")
            else {
                return;
            };
            unsafe {
                clear(
                    command_buffer,
                    attachment_count,
                    attachments,
                    rect_count,
                    rects,
                )
            };
            crate::emit::render::clear_attachments(
                entry,
                command_buffer,
                attachment_count,
                attachments,
                rect_count,
                rects,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn dispatch_base(
    command_buffer: vk::CommandBuffer,
    base_x: u32,
    base_y: u32,
    base_z: u32,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(dispatch) = state::next_function(next.cmd_dispatch_base, "vkCmdDispatchBase")
            else {
                return;
            };
            unsafe {
                dispatch(
                    command_buffer,
                    base_x,
                    base_y,
                    base_z,
                    group_count_x,
                    group_count_y,
                    group_count_z,
                )
            };
            crate::emit::draw::dispatch_base(
                entry,
                base_x,
                base_y,
                base_z,
                group_count_x,
                group_count_y,
                group_count_z,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn set_cull_mode(
    command_buffer: vk::CommandBuffer,
    cull_mode: vk::CullModeFlags,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(next.cmd_set_cull_mode, "vkCmdSetCullMode") else {
                return;
            };
            unsafe { set(command_buffer, cull_mode) };
            crate::emit::dynamic::set_cull_mode(entry, cull_mode);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_front_face(
    command_buffer: vk::CommandBuffer,
    front_face: vk::FrontFace,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(next.cmd_set_front_face, "vkCmdSetFrontFace")
            else {
                return;
            };
            unsafe { set(command_buffer, front_face) };
            crate::emit::dynamic::set_front_face(entry, front_face);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_primitive_topology(
    command_buffer: vk::CommandBuffer,
    topology: vk::PrimitiveTopology,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_primitive_topology, "vkCmdSetPrimitiveTopology")
            else {
                return;
            };
            unsafe { set(command_buffer, topology) };
            crate::emit::dynamic::set_primitive_topology(entry, topology);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_primitive_restart_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_primitive_restart_enable,
                "vkCmdSetPrimitiveRestartEnable",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_primitive_restart_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_depth_test_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_depth_test_enable, "vkCmdSetDepthTestEnable")
            else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_depth_test_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_depth_write_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_depth_write_enable, "vkCmdSetDepthWriteEnable")
            else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_depth_write_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_depth_compare_op(
    command_buffer: vk::CommandBuffer,
    compare_op: vk::CompareOp,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_depth_compare_op, "vkCmdSetDepthCompareOp")
            else {
                return;
            };
            unsafe { set(command_buffer, compare_op) };
            crate::emit::dynamic::set_depth_compare_op(entry, compare_op);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_depth_bounds_test_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_depth_bounds_test_enable,
                "vkCmdSetDepthBoundsTestEnable",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_depth_bounds_test_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_depth_bias(
    command_buffer: vk::CommandBuffer,
    constant_factor: f32,
    clamp: f32,
    slope_factor: f32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(next.cmd_set_depth_bias, "vkCmdSetDepthBias")
            else {
                return;
            };
            unsafe { set(command_buffer, constant_factor, clamp, slope_factor) };
            crate::emit::dynamic::set_depth_bias(entry, constant_factor, clamp, slope_factor);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_depth_bias_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_depth_bias_enable, "vkCmdSetDepthBiasEnable")
            else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_depth_bias_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_stencil_test_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_stencil_test_enable,
                "vkCmdSetStencilTestEnable",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_stencil_test_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_stencil_op(
    command_buffer: vk::CommandBuffer,
    face: vk::StencilFaceFlags,
    fail_op: vk::StencilOp,
    pass_op: vk::StencilOp,
    depth_fail_op: vk::StencilOp,
    compare_op: vk::CompareOp,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(next.cmd_set_stencil_op, "vkCmdSetStencilOp")
            else {
                return;
            };
            unsafe {
                set(
                    command_buffer,
                    face,
                    fail_op,
                    pass_op,
                    depth_fail_op,
                    compare_op,
                )
            };
            crate::emit::dynamic::set_stencil_op(
                entry,
                face,
                fail_op,
                pass_op,
                depth_fail_op,
                compare_op,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn set_stencil_compare_mask(
    command_buffer: vk::CommandBuffer,
    face: vk::StencilFaceFlags,
    compare_mask: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_stencil_compare_mask,
                "vkCmdSetStencilCompareMask",
            ) else {
                return;
            };
            unsafe { set(command_buffer, face, compare_mask) };
            crate::emit::dynamic::set_stencil_compare_mask(entry, face, compare_mask);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_stencil_write_mask(
    command_buffer: vk::CommandBuffer,
    face: vk::StencilFaceFlags,
    write_mask: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_stencil_write_mask, "vkCmdSetStencilWriteMask")
            else {
                return;
            };
            unsafe { set(command_buffer, face, write_mask) };
            crate::emit::dynamic::set_stencil_write_mask(entry, face, write_mask);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_stencil_reference(
    command_buffer: vk::CommandBuffer,
    face: vk::StencilFaceFlags,
    reference: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_stencil_reference, "vkCmdSetStencilReference")
            else {
                return;
            };
            unsafe { set(command_buffer, face, reference) };
            crate::emit::dynamic::set_stencil_reference(entry, face, reference);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_rasterizer_discard_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_rasterizer_discard_enable,
                "vkCmdSetRasterizerDiscardEnable",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_rasterizer_discard_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_depth_bounds(
    command_buffer: vk::CommandBuffer,
    min_depth_bounds: f32,
    max_depth_bounds: f32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(next.cmd_set_depth_bounds, "vkCmdSetDepthBounds")
            else {
                return;
            };
            unsafe { set(command_buffer, min_depth_bounds, max_depth_bounds) };
            crate::emit::dynamic::set_depth_bounds(entry, min_depth_bounds, max_depth_bounds);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_blend_constants(
    command_buffer: vk::CommandBuffer,
    constants: *const [f32; 4],
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_blend_constants, "vkCmdSetBlendConstants")
            else {
                return;
            };
            unsafe { set(command_buffer, constants) };
            if constants.is_null() {
                return;
            }
            crate::emit::dynamic::set_blend_constants(entry, unsafe { &*constants });
        },
        || {},
    );
}

pub unsafe extern "system" fn set_logic_op(
    command_buffer: vk::CommandBuffer,
    logic_op: vk::LogicOp,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(next.cmd_set_logic_op, "vkCmdSetLogicOp") else {
                return;
            };
            unsafe { set(command_buffer, logic_op) };
            crate::emit::dynamic::set_logic_op(entry, logic_op);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_line_width(command_buffer: vk::CommandBuffer, line_width: f32) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(next.cmd_set_line_width, "vkCmdSetLineWidth")
            else {
                return;
            };
            unsafe { set(command_buffer, line_width) };
            crate::emit::dynamic::set_line_width(entry, line_width);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_color_write_enable(
    command_buffer: vk::CommandBuffer,
    attachment_count: u32,
    enables: *const vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_color_write_enable,
                "vkCmdSetColorWriteEnableEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, attachment_count, enables) };
            crate::emit::dynamic::set_color_write_enable(entry, attachment_count, enables);
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_mesh_tasks(
    command_buffer: vk::CommandBuffer,
    group_count_x: u32,
    group_count_y: u32,
    group_count_z: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(draw) =
                state::next_function(next.cmd_draw_mesh_tasks, "vkCmdDrawMeshTasksEXT")
            else {
                return;
            };
            unsafe { draw(command_buffer, group_count_x, group_count_y, group_count_z) };
            crate::emit::draw::draw_mesh_tasks(entry, group_count_x, group_count_y, group_count_z);
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_mesh_tasks_nv(
    command_buffer: vk::CommandBuffer,
    task_count: u32,
    first_task: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(draw) =
                state::next_function(next.cmd_draw_mesh_tasks_nv, "vkCmdDrawMeshTasksNV")
            else {
                return;
            };
            unsafe { draw(command_buffer, task_count, first_task) };
            crate::emit::draw::draw_mesh_tasks_nv(entry, task_count, first_task);
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_mesh_tasks_indirect(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    draw_count: u32,
    stride: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(draw) = state::next_function(
                next.cmd_draw_mesh_tasks_indirect,
                "vkCmdDrawMeshTasksIndirectEXT",
            ) else {
                return;
            };
            unsafe { draw(command_buffer, buffer, offset, draw_count, stride) };
            crate::emit::draw::draw_mesh_tasks_indirect(entry, buffer, offset, draw_count, stride);
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_mesh_tasks_indirect_count(
    command_buffer: vk::CommandBuffer,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(draw) = state::next_function(
                next.cmd_draw_mesh_tasks_indirect_count,
                "vkCmdDrawMeshTasksIndirectCountEXT",
            ) else {
                return;
            };
            unsafe {
                draw(
                    command_buffer,
                    buffer,
                    offset,
                    count_buffer,
                    count_offset,
                    max_draw_count,
                    stride,
                )
            };
            crate::emit::draw::draw_mesh_tasks_indirect_count(
                entry,
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_mesh_tasks_indirect2(
    command_buffer: vk::CommandBuffer,
    info: *const DrawIndirect2Info,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(
                next.cmd_draw_mesh_tasks_indirect2,
                "vkCmdDrawMeshTasksIndirect2EXT",
            ) else {
                return;
            };
            unsafe { call(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            let Some(slice) = crate::emit::transfer::resolve_slice(
                info.address_range.address,
                "vkCmdDrawMeshTasksIndirect2EXT",
            ) else {
                return;
            };
            let handle = crate::state::tables()
                .handles()
                .handle(slice.buffer)
                .unwrap_or(0);
            crate::emit::draw::draw_mesh_tasks_indirect(
                entry,
                vk::Buffer::from_raw(handle as u64),
                slice.offset,
                info.draw_count,
                info.address_range.stride as u32,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_mesh_tasks_indirect_count2(
    command_buffer: vk::CommandBuffer,
    info: *const DrawIndirectCount2Info,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(
                next.cmd_draw_mesh_tasks_indirect_count2,
                "vkCmdDrawMeshTasksIndirectCount2EXT",
            ) else {
                return;
            };
            unsafe { call(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            let Some(args) = crate::emit::transfer::resolve_slice(
                info.address_range.address,
                "vkCmdDrawMeshTasksIndirectCount2EXT",
            ) else {
                return;
            };
            let Some(count) = crate::emit::transfer::resolve_slice(
                info.count_address_range.address,
                "vkCmdDrawMeshTasksIndirectCount2EXT",
            ) else {
                return;
            };
            let tables = crate::state::tables();
            let args_handle = tables.handles().handle(args.buffer).unwrap_or(0);
            let count_handle = tables.handles().handle(count.buffer).unwrap_or(0);
            crate::emit::draw::draw_mesh_tasks_indirect_count(
                entry,
                vk::Buffer::from_raw(args_handle as u64),
                args.offset,
                vk::Buffer::from_raw(count_handle as u64),
                count.offset,
                info.max_draw_count,
                info.address_range.stride as u32,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn trace_rays(
    command_buffer: vk::CommandBuffer,
    raygen: *const vk::StridedDeviceAddressRegionKHR,
    miss: *const vk::StridedDeviceAddressRegionKHR,
    hit: *const vk::StridedDeviceAddressRegionKHR,
    callable: *const vk::StridedDeviceAddressRegionKHR,
    width: u32,
    height: u32,
    depth: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(trace) = state::next_function(next.cmd_trace_rays, "vkCmdTraceRaysKHR") else {
                return;
            };
            unsafe {
                trace(
                    command_buffer,
                    raygen,
                    miss,
                    hit,
                    callable,
                    width,
                    height,
                    depth,
                )
            };
            crate::emit::rt::trace_rays(entry, raygen, miss, hit, callable, width, height, depth);
        },
        || {},
    );
}

pub unsafe extern "system" fn build_acceleration_structures(
    command_buffer: vk::CommandBuffer,
    build_count: u32,
    build_infos: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    ranges: *const *const vk::AccelerationStructureBuildRangeInfoKHR,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(build) = state::next_function(
                next.cmd_build_acceleration_structures,
                "vkCmdBuildAccelerationStructuresKHR",
            ) else {
                return;
            };
            unsafe { build(command_buffer, build_count, build_infos, ranges) };
            crate::emit::rt::build_acceleration_structures(entry, build_count, build_infos, ranges);
        },
        || {},
    );
}

pub unsafe extern "system" fn build_acceleration_structures_indirect(
    command_buffer: vk::CommandBuffer,
    build_count: u32,
    build_infos: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    addresses: *const vk::DeviceAddress,
    strides: *const u32,
    counts: *const *const u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(build) = state::next_function(
                next.cmd_build_acceleration_structures_indirect,
                "vkCmdBuildAccelerationStructuresIndirectKHR",
            ) else {
                return;
            };
            unsafe {
                build(
                    command_buffer,
                    build_count,
                    build_infos,
                    addresses,
                    strides,
                    counts,
                )
            };
            crate::emit::rt::build_acceleration_structures_indirect(
                entry,
                build_count,
                build_infos,
                addresses,
                strides,
                counts,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_acceleration_structure(
    command_buffer: vk::CommandBuffer,
    info: *const vk::CopyAccelerationStructureInfoKHR<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(copy) = state::next_function(
                next.cmd_copy_acceleration_structure,
                "vkCmdCopyAccelerationStructureKHR",
            ) else {
                return;
            };
            unsafe { copy(command_buffer, info) };
            let Some(info) = (unsafe { info.as_ref() }) else {
                return;
            };
            crate::emit::rt::copy_acceleration_structure(entry, info);
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_acceleration_structure_to_memory(
    command_buffer: vk::CommandBuffer,
    info: *const vk::CopyAccelerationStructureToMemoryInfoKHR<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, _entry| {
            let Some(copy) = state::next_function(
                next.cmd_copy_acceleration_structure_to_memory,
                "vkCmdCopyAccelerationStructureToMemoryKHR",
            ) else {
                return;
            };
            unsafe { copy(command_buffer, info) };
            if !state::tables().capturing() {
                return;
            }
            state::blocker_now(
        "vkCmdCopyAccelerationStructureToMemoryKHR serialized an acceleration structure, which lampas cannot rebuild"
            .to_owned(),
    );
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_memory_to_acceleration_structure(
    command_buffer: vk::CommandBuffer,
    info: *const vk::CopyMemoryToAccelerationStructureInfoKHR<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, _entry| {
            let Some(copy) = state::next_function(
                next.cmd_copy_memory_to_acceleration_structure,
                "vkCmdCopyMemoryToAccelerationStructureKHR",
            ) else {
                return;
            };
            unsafe { copy(command_buffer, info) };
            if !state::tables().capturing() {
                return;
            }
            state::blocker_now(
        "vkCmdCopyMemoryToAccelerationStructureKHR deserialized an acceleration structure, which lampas cannot rebuild"
            .to_owned(),
    );
        },
        || {},
    );
}

pub unsafe extern "system" fn trace_rays_indirect(
    command_buffer: vk::CommandBuffer,
    raygen: *const vk::StridedDeviceAddressRegionKHR,
    miss: *const vk::StridedDeviceAddressRegionKHR,
    hit: *const vk::StridedDeviceAddressRegionKHR,
    callable: *const vk::StridedDeviceAddressRegionKHR,
    address: vk::DeviceAddress,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(trace) =
                state::next_function(next.cmd_trace_rays_indirect, "vkCmdTraceRaysIndirectKHR")
            else {
                return;
            };
            unsafe { trace(command_buffer, raygen, miss, hit, callable, address) };
            crate::emit::rt::trace_rays_indirect(entry, raygen, miss, hit, callable, address);
        },
        || {},
    );
}

pub unsafe extern "system" fn trace_rays_indirect2(
    command_buffer: vk::CommandBuffer,
    address: vk::DeviceAddress,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(trace) =
                state::next_function(next.cmd_trace_rays_indirect2, "vkCmdTraceRaysIndirect2KHR")
            else {
                return;
            };
            unsafe { trace(command_buffer, address) };
            crate::emit::rt::trace_rays_indirect2(entry, address);
        },
        || {},
    );
}

pub unsafe extern "system" fn trace_rays_nv(
    command_buffer: vk::CommandBuffer,
    raygen: vk::Buffer,
    raygen_offset: vk::DeviceSize,
    miss: vk::Buffer,
    miss_offset: vk::DeviceSize,
    miss_stride: vk::DeviceSize,
    hit: vk::Buffer,
    hit_offset: vk::DeviceSize,
    hit_stride: vk::DeviceSize,
    callable: vk::Buffer,
    callable_offset: vk::DeviceSize,
    callable_stride: vk::DeviceSize,
    width: u32,
    height: u32,
    depth: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, _entry| {
            let Some(trace) = state::next_function(next.cmd_trace_rays_nv, "vkCmdTraceRaysNV")
            else {
                return;
            };
            unsafe {
                trace(
                    command_buffer,
                    raygen,
                    raygen_offset,
                    miss,
                    miss_offset,
                    miss_stride,
                    hit,
                    hit_offset,
                    hit_stride,
                    callable,
                    callable_offset,
                    callable_stride,
                    width,
                    height,
                    depth,
                )
            };
            if !state::tables().capturing() {
                return;
            }
            state::blocker_now(
        "vkCmdTraceRaysNV traced rays through the NVIDIA extension, which lampas does not model"
            .to_owned(),
    );
        },
        || {},
    );
}

pub unsafe extern "system" fn build_acceleration_structure_nv(
    command_buffer: vk::CommandBuffer,
    info: *const vk::AccelerationStructureInfoNV<'_>,
    instance_data: vk::Buffer,
    instance_offset: vk::DeviceSize,
    update: vk::Bool32,
    destination: vk::AccelerationStructureNV,
    source: vk::AccelerationStructureNV,
    scratch: vk::Buffer,
    scratch_offset: vk::DeviceSize,
) {
    state::with_command_buffer(
        command_buffer,
        |next, _entry| {
            let Some(build) = state::next_function(
                next.cmd_build_acceleration_structure_nv,
                "vkCmdBuildAccelerationStructureNV",
            ) else {
                return;
            };
            unsafe {
                build(
                    command_buffer,
                    info,
                    instance_data,
                    instance_offset,
                    update,
                    destination,
                    source,
                    scratch,
                    scratch_offset,
                )
            };
            if !state::tables().capturing() {
                return;
            }
            state::blocker_now(
        "vkCmdBuildAccelerationStructureNV builds acceleration structures through the NVIDIA extension, which lampas does not model"
            .to_owned(),
    );
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_acceleration_structure_nv(
    command_buffer: vk::CommandBuffer,
    destination: vk::AccelerationStructureNV,
    source: vk::AccelerationStructureNV,
    mode: vk::CopyAccelerationStructureModeKHR,
) {
    state::with_command_buffer(
        command_buffer,
        |next, _entry| {
            let Some(copy) = state::next_function(
                next.cmd_copy_acceleration_structure_nv,
                "vkCmdCopyAccelerationStructureNV",
            ) else {
                return;
            };
            unsafe { copy(command_buffer, destination, source, mode) };
            if !state::tables().capturing() {
                return;
            }
            state::blocker_now(
        "vkCmdCopyAccelerationStructureNV copies acceleration structures through the NVIDIA extension, which lampas does not model"
            .to_owned(),
    );
        },
        || {},
    );
}

pub unsafe extern "system" fn write_acceleration_structures_properties_nv(
    command_buffer: vk::CommandBuffer,
    count: u32,
    structures: *const vk::AccelerationStructureNV,
    query_type: vk::QueryType,
    query_pool: vk::QueryPool,
    first_query: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, _entry| {
            let Some(write) = state::next_function(
                next.cmd_write_acceleration_structures_properties_nv,
                "vkCmdWriteAccelerationStructuresPropertiesNV",
            ) else {
                return;
            };
            unsafe {
                write(
                    command_buffer,
                    count,
                    structures,
                    query_type,
                    query_pool,
                    first_query,
                )
            };
            if !state::tables().capturing() {
                return;
            }
            state::blocker_now(
        "vkCmdWriteAccelerationStructuresPropertiesNV reads acceleration structure sizes through the NVIDIA extension, which lampas does not model"
            .to_owned(),
    );
        },
        || {},
    );
}

pub unsafe extern "system" fn bind_pipeline_shader_group_nv(
    command_buffer: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    pipeline: vk::Pipeline,
    group: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, _entry| {
            let Some(bind) = state::next_function(
                next.cmd_bind_pipeline_shader_group_nv,
                "vkCmdBindPipelineShaderGroupNV",
            ) else {
                return;
            };
            unsafe { bind(command_buffer, bind_point, pipeline, group) };
            if !state::tables().capturing() {
                return;
            }
            state::blocker_now(
        "vkCmdBindPipelineShaderGroupNV binds shader groups through the NVIDIA extension, which lampas does not model"
            .to_owned(),
    );
        },
        || {},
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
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
            crate::emit::sync::pipeline_barrier(
                entry,
                source_stage,
                destination_stage,
                dependency_flags,
                memory_barrier_count,
                memory_barriers,
                buffer_barrier_count,
                buffer_barriers,
                image_barrier_count,
                image_barriers,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn pipeline_barrier2(
    command_buffer: vk::CommandBuffer,
    dependency_info: *const vk::DependencyInfo<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_barrier) =
                state::next_function(next.cmd_pipeline_barrier2, "vkCmdPipelineBarrier2")
            else {
                return;
            };
            unsafe { next_barrier(command_buffer, dependency_info) };
            if dependency_info.is_null() {
                return;
            }
            if !state::tables().capturing() {
                return;
            }
            crate::emit::sync::pipeline_barrier2(entry, unsafe { &*dependency_info });
        },
        || {},
    );
}

pub unsafe extern "system" fn begin_debug_utils_label(
    command_buffer: vk::CommandBuffer,
    label_info: *const vk::DebugUtilsLabelEXT<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_begin) = state::next_function(
                next.cmd_begin_debug_utils_label,
                "vkCmdBeginDebugUtilsLabelEXT",
            ) else {
                return;
            };
            unsafe { next_begin(command_buffer, label_info) };
            if label_info.is_null() {
                return;
            }
            let info = unsafe { &*label_info };
            let name = crate::translate::c_string(info.p_label_name);
            let color = info.color;
            crate::emit::marker::marker_begin(entry, name, color);
        },
        || {},
    );
}

pub unsafe extern "system" fn end_debug_utils_label(command_buffer: vk::CommandBuffer) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_end) =
                state::next_function(next.cmd_end_debug_utils_label, "vkCmdEndDebugUtilsLabelEXT")
            else {
                return;
            };
            unsafe { next_end(command_buffer) };
            crate::emit::marker::marker_end(entry);
        },
        || {},
    );
}

pub unsafe extern "system" fn insert_debug_utils_label(
    command_buffer: vk::CommandBuffer,
    label_info: *const vk::DebugUtilsLabelEXT<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_insert) = state::next_function(
                next.cmd_insert_debug_utils_label,
                "vkCmdInsertDebugUtilsLabelEXT",
            ) else {
                return;
            };
            unsafe { next_insert(command_buffer, label_info) };
            if label_info.is_null() {
                return;
            }
            let name = crate::translate::c_string(unsafe { &*label_info }.p_label_name);
            crate::emit::marker::insert_label(entry, name);
        },
        || {},
    );
}

pub unsafe extern "system" fn debug_marker_begin(
    command_buffer: vk::CommandBuffer,
    marker_info: *const vk::DebugMarkerMarkerInfoEXT<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_begin) =
                state::next_function(next.cmd_debug_marker_begin, "vkCmdDebugMarkerBeginEXT")
            else {
                return;
            };
            unsafe { next_begin(command_buffer, marker_info) };
            if marker_info.is_null() {
                return;
            }
            let info = unsafe { &*marker_info };
            let name = crate::translate::c_string(info.p_marker_name);
            let color = info.color;
            crate::emit::marker::marker_begin(entry, name, color);
        },
        || {},
    );
}

pub unsafe extern "system" fn debug_marker_end(command_buffer: vk::CommandBuffer) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_end) =
                state::next_function(next.cmd_debug_marker_end, "vkCmdDebugMarkerEndEXT")
            else {
                return;
            };
            unsafe { next_end(command_buffer) };
            crate::emit::marker::marker_end(entry);
        },
        || {},
    );
}

pub unsafe extern "system" fn debug_marker_insert(
    command_buffer: vk::CommandBuffer,
    marker_info: *const vk::DebugMarkerMarkerInfoEXT<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(next_insert) =
                state::next_function(next.cmd_debug_marker_insert, "vkCmdDebugMarkerInsertEXT")
            else {
                return;
            };
            unsafe { next_insert(command_buffer, marker_info) };
            if marker_info.is_null() {
                return;
            }
            let name = crate::translate::c_string(unsafe { &*marker_info }.p_marker_name);
            crate::emit::marker::insert_label(entry, name);
        },
        || {},
    );
}

pub unsafe extern "system" fn execute_commands(
    command_buffer: vk::CommandBuffer,
    count: u32,
    command_buffers: *const vk::CommandBuffer,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_execute_commands)(command_buffer, count, command_buffers) };
            crate::emit::draw::execute_commands(entry, count, command_buffers);
        },
        || {},
    );
}

pub unsafe extern "system" fn reset_query_pool(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    first: u32,
    count: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(reset) =
                state::next_function(next.cmd_reset_query_pool, "vkCmdResetQueryPool")
            else {
                return;
            };
            unsafe { reset(command_buffer, query_pool, first, count) };
            crate::emit::sync::reset_query_pool(entry, query_pool, first, count);
        },
        || {},
    );
}

pub unsafe extern "system" fn begin_query(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
    flags: vk::QueryControlFlags,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(begin) = state::next_function(next.cmd_begin_query, "vkCmdBeginQuery") else {
                return;
            };
            unsafe { begin(command_buffer, query_pool, query, flags) };
            crate::emit::sync::begin_query(entry, query_pool, query, flags, 0);
        },
        || {},
    );
}

pub unsafe extern "system" fn begin_query_indexed(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
    flags: vk::QueryControlFlags,
    index: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(begin) =
                state::next_function(next.cmd_begin_query_indexed, "vkCmdBeginQueryIndexedEXT")
            else {
                return;
            };
            unsafe { begin(command_buffer, query_pool, query, flags, index) };
            crate::emit::sync::begin_query(entry, query_pool, query, flags, index);
        },
        || {},
    );
}

pub unsafe extern "system" fn end_query(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(end) = state::next_function(next.cmd_end_query, "vkCmdEndQuery") else {
                return;
            };
            unsafe { end(command_buffer, query_pool, query) };
            crate::emit::sync::end_query(entry, query_pool, query, 0);
        },
        || {},
    );
}

pub unsafe extern "system" fn end_query_indexed(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    query: u32,
    index: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(end) =
                state::next_function(next.cmd_end_query_indexed, "vkCmdEndQueryIndexedEXT")
            else {
                return;
            };
            unsafe { end(command_buffer, query_pool, query, index) };
            crate::emit::sync::end_query(entry, query_pool, query, index);
        },
        || {},
    );
}

pub unsafe extern "system" fn write_timestamp(
    command_buffer: vk::CommandBuffer,
    stage: vk::PipelineStageFlags,
    query_pool: vk::QueryPool,
    query: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(write) = state::next_function(next.cmd_write_timestamp, "vkCmdWriteTimestamp")
            else {
                return;
            };
            unsafe { write(command_buffer, stage, query_pool, query) };
            crate::emit::sync::write_timestamp(
                entry,
                stage.as_raw() as u64,
                query_pool,
                query,
                false,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn write_timestamp2(
    command_buffer: vk::CommandBuffer,
    stage: vk::PipelineStageFlags2,
    query_pool: vk::QueryPool,
    query: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(write) =
                state::next_function(next.cmd_write_timestamp2, "vkCmdWriteTimestamp2")
            else {
                return;
            };
            unsafe { write(command_buffer, stage, query_pool, query) };
            crate::emit::sync::write_timestamp(entry, stage.as_raw(), query_pool, query, true);
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_query_pool_results(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    first: u32,
    count: u32,
    destination: vk::Buffer,
    offset: vk::DeviceSize,
    stride: vk::DeviceSize,
    flags: vk::QueryResultFlags,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(copy) = state::next_function(
                next.cmd_copy_query_pool_results,
                "vkCmdCopyQueryPoolResults",
            ) else {
                return;
            };
            unsafe {
                copy(
                    command_buffer,
                    query_pool,
                    first,
                    count,
                    destination,
                    offset,
                    stride,
                    flags,
                )
            };
            crate::emit::sync::copy_query_pool_results(
                entry,
                query_pool,
                first,
                count,
                destination,
                offset,
                stride,
                flags,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn copy_query_pool_results_to_memory(
    command_buffer: vk::CommandBuffer,
    query_pool: vk::QueryPool,
    first: u32,
    count: u32,
    destination: *const StridedDeviceAddressRange,
    flags: u32,
    query_flags: vk::QueryResultFlags,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(
                next.cmd_copy_query_pool_results_to_memory,
                "vkCmdCopyQueryPoolResultsToMemoryKHR",
            ) else {
                return;
            };
            unsafe {
                call(
                    command_buffer,
                    query_pool,
                    first,
                    count,
                    destination,
                    flags,
                    query_flags,
                )
            };
            if destination.is_null() {
                return;
            }
            let destination_range = unsafe { &*destination };
            let Some(slice) = crate::emit::transfer::resolve_slice(
                destination_range.address,
                "vkCmdCopyQueryPoolResultsToMemoryKHR",
            ) else {
                return;
            };
            crate::emit::sync::copy_query_pool_results_memory(
                entry,
                query_pool,
                first,
                count,
                slice,
                destination_range.stride,
                query_flags,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn set_event(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    stage: vk::PipelineStageFlags,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_set_event, "vkCmdSetEvent") else {
                return;
            };
            unsafe { call(command_buffer, event, stage) };
            crate::emit::sync::set_event(entry, event, stage.as_raw() as u64);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_event2(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    dependency_info: *const vk::DependencyInfo<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_set_event2, "vkCmdSetEvent2") else {
                return;
            };
            unsafe { call(command_buffer, event, dependency_info) };
            if dependency_info.is_null() {
                return;
            }
            crate::emit::sync::set_event2(entry, event, unsafe { &*dependency_info });
        },
        || {},
    );
}

pub unsafe extern "system" fn reset_event(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    stage: vk::PipelineStageFlags,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_reset_event, "vkCmdResetEvent") else {
                return;
            };
            unsafe { call(command_buffer, event, stage) };
            crate::emit::sync::reset_event(entry, event, stage.as_raw() as u64, false);
        },
        || {},
    );
}

pub unsafe extern "system" fn reset_event2(
    command_buffer: vk::CommandBuffer,
    event: vk::Event,
    stage: vk::PipelineStageFlags2,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_reset_event2, "vkCmdResetEvent2") else {
                return;
            };
            unsafe { call(command_buffer, event, stage) };
            crate::emit::sync::reset_event(entry, event, stage.as_raw(), true);
        },
        || {},
    );
}

pub unsafe extern "system" fn wait_events(
    command_buffer: vk::CommandBuffer,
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_wait_events, "vkCmdWaitEvents") else {
                return;
            };
            unsafe {
                call(
                    command_buffer,
                    event_count,
                    events,
                    source_stage,
                    destination_stage,
                    memory_barrier_count,
                    memory_barriers,
                    buffer_barrier_count,
                    buffer_barriers,
                    image_barrier_count,
                    image_barriers,
                )
            };
            crate::emit::sync::wait_events(
                entry,
                event_count,
                events,
                source_stage,
                destination_stage,
                memory_barrier_count,
                memory_barriers,
                buffer_barrier_count,
                buffer_barriers,
                image_barrier_count,
                image_barriers,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn wait_events2(
    command_buffer: vk::CommandBuffer,
    event_count: u32,
    events: *const vk::Event,
    dependencies: *const vk::DependencyInfo<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_wait_events2, "vkCmdWaitEvents2") else {
                return;
            };
            unsafe { call(command_buffer, event_count, events, dependencies) };
            crate::emit::sync::wait_events2(entry, event_count, events, dependencies);
        },
        || {},
    );
}

pub unsafe extern "system" fn reset_command_pool(
    device: vk::Device,
    command_pool: vk::CommandPool,
    flags: vk::CommandPoolResetFlags,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(reset) = next.reset_command_pool else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let result = unsafe { reset(device, command_pool, flags) };
    if result != vk::Result::SUCCESS {
        return result;
    }
    state::layer().reset_command_pool(handle_of(command_pool));
    result
}

pub unsafe extern "system" fn set_depth_bias2(
    command_buffer: vk::CommandBuffer,
    bias_info: *const vk::DepthBiasInfoEXT<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(next.cmd_set_depth_bias2, "vkCmdSetDepthBias2EXT")
            else {
                return;
            };
            unsafe { set(command_buffer, bias_info) };
            if bias_info.is_null() {
                return;
            }
            crate::emit::dynamic::set_depth_bias2(entry, unsafe { &*bias_info });
        },
        || {},
    );
}

pub unsafe extern "system" fn set_alpha_to_coverage_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_alpha_to_coverage_enable,
                "vkCmdSetAlphaToCoverageEnableEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_alpha_to_coverage_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_color_blend_enable(
    command_buffer: vk::CommandBuffer,
    first: u32,
    count: u32,
    enables: *const vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_color_blend_enable,
                "vkCmdSetColorBlendEnableEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, first, count, enables) };
            crate::emit::dynamic::set_color_blend_enable(entry, first, count, enables);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_color_blend_equation(
    command_buffer: vk::CommandBuffer,
    first: u32,
    count: u32,
    equations: *const vk::ColorBlendEquationEXT,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_color_blend_equation,
                "vkCmdSetColorBlendEquationEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, first, count, equations) };
            crate::emit::dynamic::set_color_blend_equation(entry, first, count, equations);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_logic_op_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_logic_op_enable, "vkCmdSetLogicOpEnableEXT")
            else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_logic_op_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_patch_control_points(
    command_buffer: vk::CommandBuffer,
    points: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_patch_control_points,
                "vkCmdSetPatchControlPointsEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, points) };
            crate::emit::dynamic::set_patch_control_points(entry, points);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_tessellation_domain_origin(
    command_buffer: vk::CommandBuffer,
    origin: vk::TessellationDomainOrigin,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_tessellation_domain_origin,
                "vkCmdSetTessellationDomainOriginEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, origin) };
            crate::emit::dynamic::set_tessellation_domain_origin(entry, origin);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_depth_clip_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_depth_clip_enable, "vkCmdSetDepthClipEnableEXT")
            else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_depth_clip_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_depth_clip_negative_one_to_one(
    command_buffer: vk::CommandBuffer,
    negative_one_to_one: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_depth_clip_negative_one_to_one,
                "vkCmdSetDepthClipNegativeOneToOneEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, negative_one_to_one) };
            crate::emit::dynamic::set_depth_clip_negative_one_to_one(entry, negative_one_to_one);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_line_stipple(
    command_buffer: vk::CommandBuffer,
    factor: u32,
    pattern: u16,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_line_stipple, "vkCmdSetLineStippleKHR")
            else {
                return;
            };
            unsafe { set(command_buffer, factor, pattern) };
            crate::emit::dynamic::set_line_stipple(entry, factor, pattern);
        },
        || {},
    );
}

pub unsafe extern "system" fn begin_conditional_rendering(
    command_buffer: vk::CommandBuffer,
    begin: *const vk::ConditionalRenderingBeginInfoEXT<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(
                next.cmd_begin_conditional_rendering,
                "vkCmdBeginConditionalRenderingEXT",
            ) else {
                return;
            };
            unsafe { call(command_buffer, begin) };
            if begin.is_null() {
                return;
            }
            let begin = unsafe { &*begin };
            crate::emit::draw::conditional_rendering_begin(
                entry,
                begin.buffer,
                begin.offset,
                begin.flags,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn begin_conditional_rendering2(
    command_buffer: vk::CommandBuffer,
    begin: *const ConditionalRenderingBeginInfo2,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(
                next.cmd_begin_conditional_rendering2,
                "vkCmdBeginConditionalRendering2EXT",
            ) else {
                return;
            };
            unsafe { call(command_buffer, begin) };
            if begin.is_null() {
                return;
            }
            let begin = unsafe { &*begin };
            let Some(slice) = crate::emit::transfer::resolve_slice(
                begin.address_range.address,
                "vkCmdBeginConditionalRendering2EXT",
            ) else {
                return;
            };
            let handle = crate::state::tables()
                .handles()
                .handle(slice.buffer)
                .unwrap_or(0);
            crate::emit::draw::conditional_rendering_begin(
                entry,
                vk::Buffer::from_raw(handle as u64),
                slice.offset,
                begin.flags,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn end_conditional_rendering(command_buffer: vk::CommandBuffer) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(
                next.cmd_end_conditional_rendering,
                "vkCmdEndConditionalRenderingEXT",
            ) else {
                return;
            };
            unsafe { call(command_buffer) };
            crate::emit::draw::conditional_rendering_end(entry);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_polygon_mode(
    command_buffer: vk::CommandBuffer,
    mode: vk::PolygonMode,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_polygon_mode, "vkCmdSetPolygonModeEXT")
            else {
                return;
            };
            unsafe { set(command_buffer, mode) };
            crate::emit::dynamic::set_polygon_mode(entry, mode);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_rasterization_samples(
    command_buffer: vk::CommandBuffer,
    samples: vk::SampleCountFlags,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_rasterization_samples,
                "vkCmdSetRasterizationSamplesEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, samples) };
            crate::emit::dynamic::set_rasterization_samples(entry, samples);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_sample_mask(
    command_buffer: vk::CommandBuffer,
    samples: vk::SampleCountFlags,
    sample_mask: *const vk::SampleMask,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(next.cmd_set_sample_mask, "vkCmdSetSampleMaskEXT")
            else {
                return;
            };
            unsafe { set(command_buffer, samples, sample_mask) };
            crate::emit::dynamic::set_sample_mask(entry, samples, sample_mask);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_color_write_mask(
    command_buffer: vk::CommandBuffer,
    first: u32,
    count: u32,
    masks: *const vk::ColorComponentFlags,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_color_write_mask, "vkCmdSetColorWriteMaskEXT")
            else {
                return;
            };
            unsafe { set(command_buffer, first, count, masks) };
            crate::emit::dynamic::set_color_write_mask(entry, first, count, masks);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_alpha_to_one_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_alpha_to_one_enable,
                "vkCmdSetAlphaToOneEnableEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_alpha_to_one_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_vertex_input(
    command_buffer: vk::CommandBuffer,
    binding_count: u32,
    bindings: *const vk::VertexInputBindingDescription2EXT<'_>,
    attribute_count: u32,
    attributes: *const vk::VertexInputAttributeDescription2EXT<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_vertex_input, "vkCmdSetVertexInputEXT")
            else {
                return;
            };
            unsafe {
                set(
                    command_buffer,
                    binding_count,
                    bindings,
                    attribute_count,
                    attributes,
                )
            };
            crate::emit::dynamic::set_vertex_input(
                entry,
                binding_count,
                bindings,
                attribute_count,
                attributes,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn set_provoking_vertex_mode(
    command_buffer: vk::CommandBuffer,
    mode: vk::ProvokingVertexModeEXT,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_provoking_vertex_mode,
                "vkCmdSetProvokingVertexModeEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, mode) };
            crate::emit::dynamic::set_provoking_vertex_mode(entry, mode);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_line_rasterization_mode(
    command_buffer: vk::CommandBuffer,
    mode: vk::LineRasterizationModeKHR,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_line_rasterization_mode,
                "vkCmdSetLineRasterizationModeEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, mode) };
            crate::emit::dynamic::set_line_rasterization_mode(entry, mode);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_line_stipple_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_line_stipple_enable,
                "vkCmdSetLineStippleEnableEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_line_stipple_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn bind_shaders(
    command_buffer: vk::CommandBuffer,
    stage_count: u32,
    stages: *const vk::ShaderStageFlags,
    shaders: *const vk::ShaderEXT,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(bind) = state::next_function(next.cmd_bind_shaders, "vkCmdBindShadersEXT")
            else {
                return;
            };
            unsafe { bind(command_buffer, stage_count, stages, shaders) };
            crate::emit::draw::bind_shaders(entry, stage_count, stages, shaders);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_sample_locations(
    command_buffer: vk::CommandBuffer,
    info: *const vk::SampleLocationsInfoEXT<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_sample_locations, "vkCmdSetSampleLocationsEXT")
            else {
                return;
            };
            unsafe { set(command_buffer, info) };
            if info.is_null() {
                return;
            }
            crate::emit::dynamic::set_sample_locations(entry, unsafe { &*info });
        },
        || {},
    );
}

pub unsafe extern "system" fn set_fragment_shading_rate(
    command_buffer: vk::CommandBuffer,
    fragment_size: *const vk::Extent2D,
    combiner_ops: *const [vk::FragmentShadingRateCombinerOpKHR; 2],
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_fragment_shading_rate,
                "vkCmdSetFragmentShadingRateKHR",
            ) else {
                return;
            };
            unsafe { set(command_buffer, fragment_size, combiner_ops) };
            if fragment_size.is_null() || combiner_ops.is_null() {
                return;
            }
            let fragment_size = unsafe { &*fragment_size };
            let combiner_ops = unsafe { &*combiner_ops };
            crate::emit::dynamic::set_fragment_shading_rate(
                entry,
                [fragment_size.width, fragment_size.height],
                [
                    combiner_ops[0].as_raw() as u32,
                    combiner_ops[1].as_raw() as u32,
                ],
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn set_device_mask(command_buffer: vk::CommandBuffer, mask: u32) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(next.cmd_set_device_mask, "vkCmdSetDeviceMask")
            else {
                return;
            };
            unsafe { set(command_buffer, mask) };
            crate::emit::draw::set_device_mask(entry, mask);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_rendering_attachment_locations(
    command_buffer: vk::CommandBuffer,
    info: *const vk::RenderingAttachmentLocationInfoKHR<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_rendering_attachment_locations,
                "vkCmdSetRenderingAttachmentLocationsKHR",
            ) else {
                return;
            };
            unsafe { set(command_buffer, info) };
            if info.is_null() {
                return;
            }
            crate::emit::dynamic::set_rendering_attachment_locations(entry, unsafe { &*info });
        },
        || {},
    );
}

pub unsafe extern "system" fn set_rendering_input_attachment_indices(
    command_buffer: vk::CommandBuffer,
    info: *const vk::RenderingInputAttachmentIndexInfoKHR<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_rendering_input_attachment_indices,
                "vkCmdSetRenderingInputAttachmentIndicesKHR",
            ) else {
                return;
            };
            unsafe { set(command_buffer, info) };
            if info.is_null() {
                return;
            }
            crate::emit::dynamic::set_rendering_input_attachment_indices(entry, unsafe { &*info });
        },
        || {},
    );
}

pub unsafe extern "system" fn set_depth_clamp_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_depth_clamp_enable,
                "vkCmdSetDepthClampEnableEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_depth_clamp_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_rasterization_stream(
    command_buffer: vk::CommandBuffer,
    stream: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_rasterization_stream,
                "vkCmdSetRasterizationStreamEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, stream) };
            crate::emit::dynamic::set_rasterization_stream(entry, stream);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_conservative_rasterization_mode(
    command_buffer: vk::CommandBuffer,
    mode: vk::ConservativeRasterizationModeEXT,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_conservative_rasterization_mode,
                "vkCmdSetConservativeRasterizationModeEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, mode) };
            crate::emit::dynamic::set_conservative_rasterization_mode(entry, mode);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_extra_primitive_overestimation_size(
    command_buffer: vk::CommandBuffer,
    size: f32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_extra_primitive_overestimation_size,
                "vkCmdSetExtraPrimitiveOverestimationSizeEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, size) };
            crate::emit::dynamic::set_extra_primitive_overestimation_size(entry, size);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_sample_locations_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_sample_locations_enable,
                "vkCmdSetSampleLocationsEnableEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_sample_locations_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_color_blend_advanced(
    command_buffer: vk::CommandBuffer,
    first: u32,
    count: u32,
    states: *const vk::ColorBlendAdvancedEXT,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_color_blend_advanced,
                "vkCmdSetColorBlendAdvancedEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, first, count, states) };
            crate::emit::dynamic::set_color_blend_advanced(entry, first, count, states);
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_multi(
    command_buffer: vk::CommandBuffer,
    draw_count: u32,
    vertex_info: *const vk::MultiDrawInfoEXT,
    instance_count: u32,
    first_instance: u32,
    stride: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(next.cmd_draw_multi, "vkCmdDrawMultiEXT") else {
                return;
            };
            unsafe {
                call(
                    command_buffer,
                    draw_count,
                    vertex_info,
                    instance_count,
                    first_instance,
                    stride,
                )
            };
            crate::emit::draw::draw_multi(
                entry,
                draw_count,
                vertex_info,
                instance_count,
                first_instance,
                stride,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn draw_multi_indexed(
    command_buffer: vk::CommandBuffer,
    draw_count: u32,
    index_info: *const vk::MultiDrawIndexedInfoEXT,
    instance_count: u32,
    first_instance: u32,
    stride: u32,
    vertex_offset: *const i32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) =
                state::next_function(next.cmd_draw_multi_indexed, "vkCmdDrawMultiIndexedEXT")
            else {
                return;
            };
            unsafe {
                call(
                    command_buffer,
                    draw_count,
                    index_info,
                    instance_count,
                    first_instance,
                    stride,
                    vertex_offset,
                )
            };
            crate::emit::draw::draw_multi_indexed(
                entry,
                draw_count,
                index_info,
                instance_count,
                first_instance,
                stride,
                vertex_offset,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn write_buffer_marker(
    command_buffer: vk::CommandBuffer,
    stage: vk::PipelineStageFlags,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    marker: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) =
                state::next_function(next.cmd_write_buffer_marker, "vkCmdWriteBufferMarkerAMD")
            else {
                return;
            };
            unsafe { call(command_buffer, stage, buffer, offset, marker) };
            crate::emit::transfer::write_buffer_marker(entry, stage, buffer, offset, marker);
        },
        || {},
    );
}

pub unsafe extern "system" fn write_marker_to_memory(
    command_buffer: vk::CommandBuffer,
    info: *const MemoryMarkerInfoAmd,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(call) = state::next_function(
                next.cmd_write_marker_to_memory_amd,
                "vkCmdWriteMarkerToMemoryAMD",
            ) else {
                return;
            };
            unsafe { call(command_buffer, info) };
            if info.is_null() {
                return;
            }
            let info = unsafe { &*info };
            let Some(slice) = crate::emit::transfer::resolve_slice(
                info.dst_range.address,
                "vkCmdWriteMarkerToMemoryAMD",
            ) else {
                return;
            };
            crate::emit::transfer::write_memory_marker(
                entry,
                info.stage.as_raw(),
                slice,
                info.marker,
            );
        },
        || {},
    );
}

pub unsafe extern "system" fn set_discard_rectangle(
    command_buffer: vk::CommandBuffer,
    first: u32,
    count: u32,
    rectangles: *const vk::Rect2D,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_discard_rectangle,
                "vkCmdSetDiscardRectangleEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, first, count, rectangles) };
            crate::emit::dynamic::set_discard_rectangle(entry, first, count, rectangles);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_discard_rectangle_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_discard_rectangle_enable,
                "vkCmdSetDiscardRectangleEnableEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_discard_rectangle_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_discard_rectangle_mode(
    command_buffer: vk::CommandBuffer,
    mode: vk::DiscardRectangleModeEXT,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_discard_rectangle_mode,
                "vkCmdSetDiscardRectangleModeEXT",
            ) else {
                return;
            };
            unsafe { set(command_buffer, mode) };
            crate::emit::dynamic::set_discard_rectangle_mode(entry, mode);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_exclusive_scissor(
    command_buffer: vk::CommandBuffer,
    first: u32,
    count: u32,
    rectangles: *const vk::Rect2D,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) =
                state::next_function(next.cmd_set_exclusive_scissor, "vkCmdSetExclusiveScissorNV")
            else {
                return;
            };
            unsafe { set(command_buffer, first, count, rectangles) };
            crate::emit::dynamic::set_exclusive_scissor(entry, first, count, rectangles);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_exclusive_scissor_enable(
    command_buffer: vk::CommandBuffer,
    first: u32,
    count: u32,
    enables: *const vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_exclusive_scissor_enable,
                "vkCmdSetExclusiveScissorEnableNV",
            ) else {
                return;
            };
            unsafe { set(command_buffer, first, count, enables) };
            crate::emit::dynamic::set_exclusive_scissor_enable(entry, first, count, enables);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_viewport_w_scaling(
    command_buffer: vk::CommandBuffer,
    first: u32,
    count: u32,
    scalings: *const vk::ViewportWScalingNV,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_viewport_w_scaling,
                "vkCmdSetViewportWScalingNV",
            ) else {
                return;
            };
            unsafe { set(command_buffer, first, count, scalings) };
            crate::emit::dynamic::set_viewport_w_scaling(entry, first, count, scalings);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_viewport_w_scaling_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_viewport_w_scaling_enable,
                "vkCmdSetViewportWScalingEnableNV",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_viewport_w_scaling_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_coarse_sample_order(
    command_buffer: vk::CommandBuffer,
    order_type: vk::CoarseSampleOrderTypeNV,
    count: u32,
    customs: *const vk::CoarseSampleOrderCustomNV<'_>,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_coarse_sample_order,
                "vkCmdSetCoarseSampleOrderNV",
            ) else {
                return;
            };
            unsafe { set(command_buffer, order_type, count, customs) };
            crate::emit::dynamic::set_coarse_sample_order(entry, order_type, count, customs);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_coverage_modulation_table(
    command_buffer: vk::CommandBuffer,
    count: u32,
    table: *const f32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_coverage_modulation_table,
                "vkCmdSetCoverageModulationTableNV",
            ) else {
                return;
            };
            unsafe { set(command_buffer, count, table) };
            crate::emit::dynamic::set_coverage_modulation_table(entry, count, table);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_coverage_modulation_mode(
    command_buffer: vk::CommandBuffer,
    mode: vk::CoverageModulationModeNV,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_coverage_modulation_mode,
                "vkCmdSetCoverageModulationModeNV",
            ) else {
                return;
            };
            unsafe { set(command_buffer, mode) };
            crate::emit::dynamic::set_coverage_modulation_mode(entry, mode);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_coverage_modulation_table_enable(
    command_buffer: vk::CommandBuffer,
    enable: vk::Bool32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_coverage_modulation_table_enable,
                "vkCmdSetCoverageModulationTableEnableNV",
            ) else {
                return;
            };
            unsafe { set(command_buffer, enable) };
            crate::emit::dynamic::set_coverage_modulation_table_enable(entry, enable);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_coverage_reduction_mode(
    command_buffer: vk::CommandBuffer,
    mode: vk::CoverageReductionModeNV,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_coverage_reduction_mode,
                "vkCmdSetCoverageReductionModeNV",
            ) else {
                return;
            };
            unsafe { set(command_buffer, mode) };
            crate::emit::dynamic::set_coverage_reduction_mode(entry, mode);
        },
        || {},
    );
}

pub unsafe extern "system" fn set_ray_tracing_pipeline_stack_size(
    command_buffer: vk::CommandBuffer,
    size: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(set) = state::next_function(
                next.cmd_set_ray_tracing_pipeline_stack_size,
                "vkCmdSetRayTracingPipelineStackSizeKHR",
            ) else {
                return;
            };
            unsafe { set(command_buffer, size) };
            crate::emit::rt::set_ray_tracing_pipeline_stack_size(entry, size);
        },
        || {},
    );
}

pub unsafe extern "system" fn write_acceleration_structures_properties(
    command_buffer: vk::CommandBuffer,
    count: u32,
    structures: *const vk::AccelerationStructureKHR,
    query_type: vk::QueryType,
    query_pool: vk::QueryPool,
    first: u32,
) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            let Some(write) = state::next_function(
                next.cmd_write_acceleration_structures_properties,
                "vkCmdWriteAccelerationStructuresPropertiesKHR",
            ) else {
                return;
            };
            unsafe {
                write(
                    command_buffer,
                    count,
                    structures,
                    query_type,
                    query_pool,
                    first,
                )
            };
            crate::emit::rt::write_acceleration_structures_properties(
                entry, count, structures, query_type, query_pool, first,
            );
        },
        || {},
    );
}
