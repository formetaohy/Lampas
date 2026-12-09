use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_image::ClearValue;
use lampas_model::vulkan::{
    AccelerationStructureBuild, Attachment, BufferBarrier, BufferCopy, BufferImageCopy,
    BufferSlice, BuildGeometry, BuildRange, BuildRanges, Command, DescriptorBufferBinding,
    DescriptorBufferSet, EventDependency, ImageBarrier, ImageBlit, ImageCopy, ImageResolve,
    IndirectBuild, MemoryBarrier, Object, Rect, SbtRegion, SubresourceLayers, SubresourceRange,
    VertexBufferBinding, Viewport,
};

use crate::state;

fn handle_of<H: Handle>(handle: H) -> usize {
    handle.as_raw() as usize
}

fn color_clear(value: &vk::ClearColorValue) -> ClearValue {
    ClearValue::Float(unsafe { value.float32 })
}

fn uint_clear(value: &vk::ClearColorValue) -> ClearValue {
    ClearValue::Uint(unsafe { value.uint32 })
}

fn sint_clear(value: &vk::ClearColorValue) -> ClearValue {
    ClearValue::Sint(unsafe { value.int32 })
}

fn clear_attachment_value(
    value: &vk::ClearValue,
    aspect: vk::ImageAspectFlags,
    format: Option<lampas_image::PixelFormat>,
) -> ClearValue {
    if aspect.contains(vk::ImageAspectFlags::DEPTH)
        || aspect.contains(vk::ImageAspectFlags::STENCIL)
    {
        unsafe {
            ClearValue::DepthStencil {
                depth: value.depth_stencil.depth,
                stencil: value.depth_stencil.stencil,
            }
        }
    } else {
        let color = unsafe { value.color };
        typed_color_clear(format, &color)
    }
}

fn view_pixel_format(view: lampas_core::ObjectId) -> Option<lampas_image::PixelFormat> {
    if let Some(Object::ImageView(image_view)) = state::object_clone_of(view) {
        return lampas_image::PixelFormat::from_vulkan_raw(image_view.format);
    }
    state::pixel_format_of_view(view)
}

fn typed_color_clear(
    format: Option<lampas_image::PixelFormat>,
    value: &vk::ClearColorValue,
) -> ClearValue {
    match format.and_then(lampas_image::PixelFormat::numeric_class) {
        Some(lampas_image::NumericClass::Uint) => uint_clear(value),
        Some(lampas_image::NumericClass::Sint) => sint_clear(value),
        Some(lampas_image::NumericClass::Float) | None => color_clear(value),
    }
}

fn rect(offset: [i32; 2], extent: [u32; 2]) -> Rect {
    Rect { offset, extent }
}

fn memory_barriers_one(
    count: u32,
    barriers: *const vk::MemoryBarrier,
    source_stage: u64,
    destination_stage: u64,
) -> Vec<MemoryBarrier> {
    if barriers.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(barriers, count as usize) }
        .iter()
        .map(|barrier| MemoryBarrier {
            source_stage,
            source_access: u64::from(barrier.src_access_mask.as_raw()),
            destination_stage,
            destination_access: u64::from(barrier.dst_access_mask.as_raw()),
        })
        .collect()
}

fn buffer_barriers_one_staged(
    count: u32,
    barriers: *const vk::BufferMemoryBarrier,
    source_stage: u64,
    destination_stage: u64,
) -> Vec<BufferBarrier> {
    if barriers.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(barriers, count as usize) }
        .iter()
        .map(|barrier| buffer_barrier_one(barrier, source_stage, destination_stage))
        .collect()
}

fn image_barriers_one_staged(
    count: u32,
    barriers: *const vk::ImageMemoryBarrier,
    source_stage: u64,
    destination_stage: u64,
) -> Vec<ImageBarrier> {
    if barriers.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(barriers, count as usize) }
        .iter()
        .map(|barrier| image_barrier_one(barrier, source_stage, destination_stage))
        .collect()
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
        range: subresource_range(&barrier.subresource_range),
        source_stage,
        source_access: u64::from(barrier.src_access_mask.as_raw()),
        destination_stage,
        destination_access: u64::from(barrier.dst_access_mask.as_raw()),
        source_queue_family: barrier.src_queue_family_index,
        destination_queue_family: barrier.dst_queue_family_index,
    }
}

fn image_barrier_two(barrier: &vk::ImageMemoryBarrier2<'_>) -> ImageBarrier {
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
        range: subresource_range(&barrier.subresource_range),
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

fn buffer_barrier_two(barrier: &vk::BufferMemoryBarrier2<'_>) -> BufferBarrier {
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

fn dependency(info: &vk::DependencyInfo<'_>) -> EventDependency {
    let memories: Vec<MemoryBarrier> = if info.p_memory_barriers.is_null() {
        Vec::new()
    } else {
        unsafe {
            std::slice::from_raw_parts(info.p_memory_barriers, info.memory_barrier_count as usize)
        }
        .iter()
        .map(|barrier| MemoryBarrier {
            source_stage: barrier.src_stage_mask.as_raw(),
            source_access: barrier.src_access_mask.as_raw(),
            destination_stage: barrier.dst_stage_mask.as_raw(),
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
        .map(|barrier| buffer_barrier_two(barrier))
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
        .map(|barrier| image_barrier_two(barrier))
        .collect()
    };
    EventDependency {
        dependency_flags: info.dependency_flags.as_raw(),
        source_stage: 0,
        destination_stage: 0,
        memory_barriers: memories,
        buffer_barriers: buffers,
        image_barriers: images,
    }
}

fn execution_dependency(source_stage: u64, destination_stage: u64) -> EventDependency {
    EventDependency {
        dependency_flags: 0,
        source_stage,
        destination_stage,
        memory_barriers: Vec::new(),
        buffer_barriers: Vec::new(),
        image_barriers: Vec::new(),
    }
}

fn execution_barrier(source_stage: u64, destination_stage: u64) -> MemoryBarrier {
    MemoryBarrier {
        source_stage,
        source_access: 0,
        destination_stage,
        destination_access: 0,
    }
}

unsafe fn viewport_slice<'a>(viewports: *const vk::Viewport, count: u32) -> &'a [vk::Viewport] {
    if count == 0 {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(viewports, count as usize) }
}

unsafe fn scissor_slice<'a>(scissors: *const vk::Rect2D, count: u32) -> &'a [vk::Rect2D] {
    if count == 0 {
        return &[];
    }
    unsafe { std::slice::from_raw_parts(scissors, count as usize) }
}

fn attachment(info: &vk::RenderingAttachmentInfo<'_>, depth_stencil: bool) -> Attachment {
    warn_unmodeled_chain("a rendering attachment", info.p_next);
    let resolve_view = if info.resolve_image_view.is_null() {
        None
    } else {
        Some(state::object_id_of(
            ObjectKind::ImageView,
            handle_of(info.resolve_image_view),
        ))
    };
    let view = state::object_id_of(ObjectKind::ImageView, handle_of(info.image_view));
    let clear = if depth_stencil {
        ClearValue::DepthStencil {
            depth: unsafe { info.clear_value.depth_stencil.depth },
            stencil: unsafe { info.clear_value.depth_stencil.stencil },
        }
    } else {
        let color = unsafe { info.clear_value.color };
        typed_color_clear(view_pixel_format(view), &color)
    };
    Attachment {
        view,
        resolve_view,
        resolve_mode: info.resolve_mode.as_raw(),
        resolve_layout: info.resolve_image_layout.as_raw() as u32,
        layout: info.image_layout.as_raw() as u32,
        load_op: info.load_op.as_raw() as u32,
        store_op: info.store_op.as_raw() as u32,
        clear,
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
    let capturing = state::tables().capturing();
    let info = unsafe { &*allocate_info };
    let count = info.command_buffer_count as usize;
    let level = info.level.as_raw() as u32;
    let pool = handle_of(info.command_pool);
    let created = unsafe { std::slice::from_raw_parts(command_buffers, count) };
    for command_buffer in created {
        let id = if capturing {
            state::register_object_shared(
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

fn record_begin_render_pass(
    entry: &crate::state::RecordingEntry,
    begin_info: &vk::RenderPassBeginInfo<'_>,
    contents: vk::SubpassContents,
) {
    let framebuffer =
        state::object_id_of(ObjectKind::Framebuffer, handle_of(begin_info.framebuffer));
    let render_pass =
        state::object_id_of(ObjectKind::RenderPass, handle_of(begin_info.render_pass));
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
            .map(|index| {
                state::render_pass_clear(render_pass, index as u32, unsafe {
                    &*begin_info.p_clear_values.add(index)
                })
            })
            .collect()
    };
    let attachments = unsafe {
        crate::ffi::chain_find::<vk::RenderPassAttachmentBeginInfo<'_>>(
            begin_info.p_next,
            vk::StructureType::RENDER_PASS_ATTACHMENT_BEGIN_INFO.as_raw(),
        )
    }
    .map(|pointer| {
        let info = unsafe { &*pointer };
        if info.p_attachments.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(info.p_attachments, info.attachment_count as usize)
            }
            .iter()
            .map(|view| state::object_id_of(ObjectKind::ImageView, handle_of(*view)))
            .collect()
        }
    })
    .unwrap_or_default();
    let sample_locations = unsafe {
        crate::ffi::chain_find::<vk::RenderPassSampleLocationsBeginInfoEXT<'_>>(
            begin_info.p_next,
            vk::StructureType::RENDER_PASS_SAMPLE_LOCATIONS_BEGIN_INFO_EXT.as_raw(),
        )
    }
    .map(|pointer| {
        let info = unsafe { &*pointer };
        if info.p_post_subpass_sample_locations.is_null() {
            Vec::new()
        } else {
            unsafe {
                std::slice::from_raw_parts(
                    info.p_post_subpass_sample_locations,
                    info.post_subpass_sample_locations_count as usize,
                )
            }
            .iter()
            .map(|subpass| {
                let locations = if subpass.sample_locations_info.p_sample_locations.is_null() {
                    Vec::new()
                } else {
                    unsafe {
                        std::slice::from_raw_parts(
                            subpass.sample_locations_info.p_sample_locations,
                            subpass.sample_locations_info.sample_locations_count as usize,
                        )
                    }
                    .iter()
                    .map(|location| lampas_model::vulkan::SampleLocation {
                        x: location.x,
                        y: location.y,
                    })
                    .collect()
                };
                lampas_model::vulkan::PassSampleLocations {
                    subpass: subpass.subpass_index,
                    samples: subpass
                        .sample_locations_info
                        .sample_locations_per_pixel
                        .as_raw(),
                    grid: [
                        subpass
                            .sample_locations_info
                            .sample_location_grid_size
                            .width,
                        subpass
                            .sample_locations_info
                            .sample_location_grid_size
                            .height,
                    ],
                    locations,
                }
            })
            .collect()
        }
    })
    .unwrap_or_default();
    crate::frame::record_command(
        entry,
        Command::BeginRenderPass {
            framebuffer,
            render_pass,
            render_area,
            subpass_contents: contents.as_raw() as u32,
            clear_values,
            attachments,
            sample_locations,
        },
    );
}

fn record_next_subpass(entry: &crate::state::RecordingEntry, contents: vk::SubpassContents) {
    crate::frame::record_command(
        entry,
        Command::NextSubpass {
            subpass_contents: contents.as_raw() as u32,
        },
    );
}

fn record_end_render_pass(entry: &crate::state::RecordingEntry) {
    crate::frame::record_command(entry, Command::EndRenderPass);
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
            record_begin_render_pass(entry, unsafe { &*begin_info }, contents);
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
            record_begin_render_pass(entry, unsafe { &*begin_info }, contents);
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
            if !state::tables().capturing() {
                return;
            }
            record_next_subpass(entry, contents);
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
            record_next_subpass(entry, unsafe { (*subpass_info).contents });
        },
        || {},
    );
}

pub unsafe extern "system" fn end_render_pass(command_buffer: vk::CommandBuffer) {
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe { (next.cmd_end_render_pass)(command_buffer) };
            if !state::tables().capturing() {
                return;
            }
            record_end_render_pass(entry);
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
            if !state::tables().capturing() {
                return;
            }
            record_end_render_pass(entry);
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
            let shading_rate = unsafe {
                crate::ffi::chain_find::<vk::RenderingFragmentShadingRateAttachmentInfoKHR<'_>>(
                    info.p_next,
                    vk::StructureType::RENDERING_FRAGMENT_SHADING_RATE_ATTACHMENT_INFO_KHR.as_raw(),
                )
            }
            .and_then(|pointer| {
                let rate = unsafe { &*pointer };
                if rate.image_view.is_null() {
                    return None;
                }
                Some(lampas_model::vulkan::ShadingRateAttachment {
                    view: state::object_id_of(ObjectKind::ImageView, handle_of(rate.image_view)),
                    layout: rate.image_layout.as_raw() as u32,
                    texel_size: [
                        rate.shading_rate_attachment_texel_size.width,
                        rate.shading_rate_attachment_texel_size.height,
                    ],
                })
            });
            let density_map = unsafe {
                crate::ffi::chain_find::<vk::RenderingFragmentDensityMapAttachmentInfoEXT<'_>>(
                    info.p_next,
                    vk::StructureType::RENDERING_FRAGMENT_DENSITY_MAP_ATTACHMENT_INFO_EXT.as_raw(),
                )
            }
            .and_then(|pointer| {
                let density = unsafe { &*pointer };
                if density.image_view.is_null() {
                    return None;
                }
                Some(lampas_model::vulkan::RateAttachment {
                    view: state::object_id_of(ObjectKind::ImageView, handle_of(density.image_view)),
                    layout: density.image_layout.as_raw() as u32,
                })
            });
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
                .map(|color| attachment(color, false))
                .collect()
            };
            let depth = if info.p_depth_attachment.is_null() {
                None
            } else {
                Some(attachment(unsafe { &*info.p_depth_attachment }, true))
            };
            let stencil = if info.p_stencil_attachment.is_null() {
                None
            } else {
                Some(attachment(unsafe { &*info.p_stencil_attachment }, true))
            };
            let area = rect(
                [info.render_area.offset.x, info.render_area.offset.y],
                [
                    info.render_area.extent.width,
                    info.render_area.extent.height,
                ],
            );
            crate::frame::record_command(
                entry,
                Command::BeginRendering {
                    flags: info.flags.as_raw(),
                    layer_count: info.layer_count,
                    area,
                    view_mask: info.view_mask,
                    colors,
                    depth,
                    stencil,
                    shading_rate,
                    density_map,
                },
            );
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
            record_end_rendering(entry);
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
            record_end_rendering(entry);
        },
        || {},
    );
}

fn record_end_rendering(entry: &crate::state::RecordingEntry) {
    if !state::tables().capturing() {
        return;
    }
    crate::frame::record_command(entry, Command::EndRendering);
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
            if !state::tables().capturing() {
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
            crate::frame::record_command(
                entry,
                Command::BindPipeline {
                    bind_point: bind_point.as_raw() as u32,
                    pipeline,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let layout = state::object_id_of(ObjectKind::PipelineLayout, handle_of(layout));
            let sets = if set_count == 0 || descriptor_sets.is_null() {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(descriptor_sets, set_count as usize) }
                    .iter()
                    .map(|set| state::object_id_of(ObjectKind::DescriptorSet, handle_of(*set)))
                    .collect()
            };
            let offsets = if dynamic_offset_count == 0 || dynamic_offsets.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(dynamic_offsets, dynamic_offset_count as usize)
                }
                .to_vec()
            };
            crate::frame::record_command(
                entry,
                Command::BindDescriptorSets {
                    bind_point: bind_point.as_raw() as u32,
                    layout,
                    first_set,
                    sets,
                    dynamic_offsets: offsets,
                },
            );
        },
        || {},
    );
}

fn bind_points_for_stage_mask(stage_mask: vk::ShaderStageFlags) -> Vec<vk::PipelineBindPoint> {
    let graphics_stages = vk::ShaderStageFlags::ALL_GRAPHICS
        | vk::ShaderStageFlags::TASK_EXT
        | vk::ShaderStageFlags::MESH_EXT;
    let mut bind_points = Vec::with_capacity(2);
    if stage_mask.intersects(graphics_stages) {
        bind_points.push(vk::PipelineBindPoint::GRAPHICS);
    }
    if stage_mask.contains(vk::ShaderStageFlags::COMPUTE) {
        bind_points.push(vk::PipelineBindPoint::COMPUTE);
    }
    bind_points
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
            let info = unsafe { &*info };
            if !state::tables().capturing() {
                return;
            }
            let layout = state::object_id_of(ObjectKind::PipelineLayout, handle_of(info.layout));
            let sets = if info.descriptor_set_count == 0 || info.p_descriptor_sets.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        info.p_descriptor_sets,
                        info.descriptor_set_count as usize,
                    )
                }
                .iter()
                .map(|set| state::object_id_of(ObjectKind::DescriptorSet, handle_of(*set)))
                .collect()
            };
            let offsets = if info.dynamic_offset_count == 0 || info.p_dynamic_offsets.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        info.p_dynamic_offsets,
                        info.dynamic_offset_count as usize,
                    )
                }
                .to_vec()
            };
            let bind_points = bind_points_for_stage_mask(info.stage_flags);
            if bind_points.is_empty() {
                state::warning_now(format!(
                    "vkCmdBindDescriptorSets2KHR used stage flags 0x{:x}, which match no pipeline bind point",
                    info.stage_flags.as_raw()
                ));
                return;
            }
            for bind_point in bind_points {
                crate::frame::record_command(
                    entry,
                    Command::BindDescriptorSets {
                        bind_point: bind_point.as_raw() as u32,
                        layout,
                        first_set: info.first_set,
                        sets: sets.clone(),
                        dynamic_offsets: offsets.clone(),
                    },
                );
            }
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
            if !state::tables().capturing() {
                return;
            }
            let mut buffers = Vec::with_capacity(buffer_count as usize);
            let infos = unsafe { std::slice::from_raw_parts(infos, buffer_count as usize) };
            for info in infos {
                match state::buffer_at_address(info.address) {
                    Some((buffer, offset)) => buffers.push(DescriptorBufferBinding {
                        buffer,
                        offset,
                        usage: info.usage.as_raw(),
                    }),
                    None => {
                        state::warning_now(format!(
                            "vkCmdBindDescriptorBuffersEXT bound device address {:#x}, which belongs to no captured buffer",
                            info.address
                        ));
                        buffers.push(DescriptorBufferBinding {
                            buffer: lampas_core::ObjectId::NONE,
                            offset: 0,
                            usage: info.usage.as_raw(),
                        });
                    }
                }
            }
            crate::frame::set_descriptor_buffers_shared(command_buffer, buffers.clone());
            crate::frame::record_command(entry, Command::BindDescriptorBuffers { buffers });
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
            if !state::tables().capturing() {
                return;
            }
            let layout_id = state::object_id_of(ObjectKind::PipelineLayout, handle_of(layout));
            let set_layouts = state::pipeline_layout_sets(layout_id);
            let bound = crate::frame::command_buffer_descriptor_buffers_shared(command_buffer);
            let indices = unsafe { std::slice::from_raw_parts(buffer_indices, set_count as usize) };
            let offsets = unsafe { std::slice::from_raw_parts(offsets, set_count as usize) };
            let mut sets = Vec::with_capacity(set_count as usize);
            for (index, (buffer_index, offset)) in indices.iter().zip(offsets.iter()).enumerate() {
                let set = first_set.saturating_add(index as u32);
                let Some(set_layout) = set_layouts.get(set as usize).copied() else {
                    state::blocker_now(format!(
                        "vkCmdSetDescriptorBufferOffsetsEXT bound set {set}, which pipeline layout #{layout_id} does not declare"
                    ));
                    continue;
                };
                let Some(binding) = bound.get(*buffer_index as usize) else {
                    state::blocker_now(format!(
                        "vkCmdSetDescriptorBufferOffsetsEXT bound set {set} to descriptor buffer {buffer_index}, which the command buffer never bound"
                    ));
                    continue;
                };
                sets.push(DescriptorBufferSet {
                    set,
                    buffer: binding.buffer,
                    offset: binding.offset.saturating_add(*offset),
                    layout: set_layout,
                });
            }
            crate::frame::record_command(
                entry,
                Command::SetDescriptorBufferOffsets {
                    bind_point: bind_point.as_raw() as u32,
                    layout: layout_id,
                    sets,
                },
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
            record_push_descriptor_set(entry, &[bind_point], layout, set, writes, write_count);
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
            let info = unsafe { &*info };
            let bind_points = bind_points_for_stage_mask(info.stage_flags);
            if bind_points.is_empty() {
                if !state::tables().capturing() {
                    return;
                }
                state::warning_now(format!(
                    "vkCmdPushDescriptorSet2KHR used stage flags 0x{:x}, which match no pipeline bind point, so the push descriptor writes were not recorded",
                    info.stage_flags.as_raw()
                ));
                return;
            }
            record_push_descriptor_set(
                entry,
                &bind_points,
                info.layout,
                info.set,
                info.p_descriptor_writes,
                info.descriptor_write_count,
            );
        },
        || {},
    );
}

fn record_push_descriptor_set(
    entry: &crate::state::RecordingEntry,
    bind_points: &[vk::PipelineBindPoint],
    layout: vk::PipelineLayout,
    set: u32,
    writes: *const vk::WriteDescriptorSet<'_>,
    write_count: u32,
) {
    if !state::tables().capturing() {
        return;
    }
    let layout = state::object_id_of(ObjectKind::PipelineLayout, handle_of(layout));
    let mut bindings = Vec::new();
    if !writes.is_null() && write_count > 0 {
        let writes = unsafe { std::slice::from_raw_parts(writes, write_count as usize) };
        for write in writes {
            bindings.extend(crate::object::push_descriptor_writes(layout, set, write));
        }
    }
    for bind_point in bind_points {
        crate::frame::record_command(
            entry,
            Command::PushDescriptorSet {
                bind_point: bind_point.as_raw() as u32,
                layout,
                set,
                bindings: bindings.clone(),
            },
        );
    }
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
            record_push_descriptor_template(entry, template, layout, set, data);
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
            record_push_descriptor_template(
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

fn record_push_descriptor_template(
    entry: &crate::state::RecordingEntry,
    template: vk::DescriptorUpdateTemplate,
    layout: vk::PipelineLayout,
    set: u32,
    data: *const std::ffi::c_void,
) {
    if !state::tables().capturing() {
        return;
    }
    let Some(template_data) = state::update_template_of(handle_of(template)) else {
        state::warning_now(format!(
            "push descriptor template 0x{:x} was never captured",
            template.as_raw()
        ));
        return;
    };
    let layout = state::object_id_of(ObjectKind::PipelineLayout, handle_of(layout));
    let bind_point = template_data.bind_point;
    let bindings = crate::object::template_bindings(&template_data, data);
    crate::frame::record_command(
        entry,
        Command::PushDescriptorSet {
            bind_point,
            layout,
            set,
            bindings,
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
            if !state::tables().capturing() || binding_count == 0 || buffers.is_null() {
                return;
            }
            let buffer_slice =
                unsafe { std::slice::from_raw_parts(buffers, binding_count as usize) };
            let offset_slice = if offsets.is_null() {
                vec![0; binding_count as usize]
            } else {
                unsafe { std::slice::from_raw_parts(offsets, binding_count as usize) }.to_vec()
            };
            let bindings = buffer_slice
                .iter()
                .zip(offset_slice)
                .map(|(buffer, offset)| VertexBufferBinding {
                    buffer: state::object_id_of(ObjectKind::Buffer, handle_of(*buffer)),
                    offset,
                    size: None,
                    stride: None,
                })
                .collect();
            crate::frame::record_command(
                entry,
                Command::BindVertexBuffers {
                    first_binding,
                    buffers: bindings,
                },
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
            if !state::tables().capturing() || binding_count == 0 || buffers.is_null() {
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
            let bindings = buffer_slice
                .iter()
                .enumerate()
                .map(|(index, buffer)| VertexBufferBinding {
                    buffer: state::object_id_of(ObjectKind::Buffer, handle_of(*buffer)),
                    offset: offset_slice[index],
                    size: size_slice.as_ref().map(|sizes| sizes[index]),
                    stride: stride_slice.as_ref().map(|strides| strides[index]),
                })
                .collect();
            crate::frame::record_command(
                entry,
                Command::BindVertexBuffers {
                    first_binding,
                    buffers: bindings,
                },
            );
        },
        || {},
    );
}

fn record_bind_index_buffer(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: u64,
    size: Option<u64>,
    index_type: vk::IndexType,
) {
    if !state::tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    crate::frame::record_command(
        entry,
        Command::BindIndexBuffer {
            buffer,
            offset,
            index_type: index_type.as_raw() as u32,
            size,
        },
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
            record_bind_index_buffer(entry, buffer, offset, None, index_type);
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
            record_bind_index_buffer(entry, buffer, offset, Some(size), index_type);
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
            record_push_constants(entry, layout, stages.as_raw(), offset, size, values);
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
            record_push_constants(
                entry,
                info.layout,
                info.stage_flags.as_raw(),
                info.offset,
                info.size,
                info.p_values,
            );
        },
        || {},
    );
}

fn record_push_constants(
    entry: &crate::state::RecordingEntry,
    layout: vk::PipelineLayout,
    stages: u32,
    offset: u32,
    size: u32,
    values: *const std::ffi::c_void,
) {
    if !state::tables().capturing() {
        return;
    }
    let data = if values.is_null() || size == 0 {
        Vec::new()
    } else {
        unsafe { std::slice::from_raw_parts(values.cast::<u8>(), size as usize) }.to_vec()
    };
    let layout = state::object_id_of(ObjectKind::PipelineLayout, handle_of(layout));
    crate::frame::record_command(
        entry,
        Command::PushConstants {
            layout,
            stages,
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_set_viewport)(command_buffer, first_viewport, viewport_count, viewports)
            };
            if !state::tables().capturing() {
                return;
            }
            if viewports.is_null() && viewport_count != 0 {
                return;
            }
            let values: Vec<Viewport> = unsafe { viewport_slice(viewports, viewport_count) }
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
            crate::frame::record_command(
                entry,
                Command::SetViewport {
                    first: first_viewport,
                    viewports: values,
                    counted: false,
                },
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
            record_scissor(entry, first_scissor, scissor_count, scissors, false);
        },
        || {},
    );
}

pub fn record_scissor(
    entry: &crate::state::RecordingEntry,
    first_scissor: u32,
    scissor_count: u32,
    scissors: *const vk::Rect2D,
    counted: bool,
) {
    if scissors.is_null() && scissor_count != 0 {
        return;
    }
    if !state::tables().capturing() {
        return;
    }
    let values: Vec<Rect> = unsafe { scissor_slice(scissors, scissor_count) }
        .iter()
        .map(|scissor| {
            rect(
                [scissor.offset.x, scissor.offset.y],
                [scissor.extent.width, scissor.extent.height],
            )
        })
        .collect();
    crate::frame::record_command(
        entry,
        Command::SetScissor {
            first: first_scissor,
            scissors: values,
            counted,
        },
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
            if !state::tables().capturing() {
                return;
            }
            if viewports.is_null() && viewport_count != 0 {
                return;
            }
            let values: Vec<Viewport> = unsafe { viewport_slice(viewports, viewport_count) }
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
            crate::frame::record_command(
                entry,
                Command::SetViewport {
                    first: 0,
                    viewports: values,
                    counted: true,
                },
            );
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
            record_scissor(entry, 0, scissor_count, scissors, true);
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
            crate::frame::record_command(
                entry,
                Command::Draw {
                    vertex_count,
                    instance_count,
                    first_vertex,
                    first_instance,
                },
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
            crate::frame::record_command(
                entry,
                Command::DrawIndexed {
                    index_count,
                    instance_count,
                    first_index,
                    vertex_offset,
                    first_instance,
                },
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
            if !state::tables().capturing() {
                return;
            }
            let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
            crate::frame::record_command(
                entry,
                Command::DrawIndirect {
                    buffer,
                    offset,
                    draw_count,
                    stride,
                    indexed: false,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
            crate::frame::record_command(
                entry,
                Command::DrawIndirect {
                    buffer,
                    offset,
                    draw_count,
                    stride,
                    indexed: true,
                },
            );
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
            record_draw_indirect_count(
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
            record_draw_indirect_count(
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

fn record_draw_indirect_count(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    count_buffer: vk::Buffer,
    count_offset: vk::DeviceSize,
    max_draw_count: u32,
    stride: u32,
    indexed: bool,
) {
    if !state::tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    let count_buffer = state::object_id_of(ObjectKind::Buffer, handle_of(count_buffer));
    crate::frame::record_command(
        entry,
        Command::DrawIndirectCount {
            buffer,
            offset,
            count_buffer,
            count_offset,
            max_draw_count,
            stride,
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
    state::with_command_buffer(
        command_buffer,
        |next, entry| {
            unsafe {
                (next.cmd_dispatch)(command_buffer, group_count_x, group_count_y, group_count_z)
            };
            crate::frame::record_command(
                entry,
                Command::Dispatch {
                    x: group_count_x,
                    y: group_count_y,
                    z: group_count_z,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
            crate::frame::record_command(entry, Command::DispatchIndirect { buffer, offset });
        },
        || {},
    );
}

fn buffer_copy_regions(count: u32, regions: *const vk::BufferCopy) -> Vec<BufferCopy> {
    if regions.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, count as usize) }
        .iter()
        .map(|region| BufferCopy {
            source_offset: region.src_offset,
            destination_offset: region.dst_offset,
            size: region.size,
        })
        .collect()
}

fn buffer_copy_regions2(count: u32, regions: *const vk::BufferCopy2<'_>) -> Vec<BufferCopy> {
    if regions.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, count as usize) }
        .iter()
        .map(|region| BufferCopy {
            source_offset: region.src_offset,
            destination_offset: region.dst_offset,
            size: region.size,
        })
        .collect()
}

fn image_copy_regions(count: u32, regions: *const vk::ImageCopy) -> Vec<ImageCopy> {
    if regions.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, count as usize) }
        .iter()
        .map(image_copy)
        .collect()
}

fn image_copy(region: &vk::ImageCopy) -> ImageCopy {
    ImageCopy {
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
    }
}

fn image_copy_regions2(count: u32, regions: *const vk::ImageCopy2<'_>) -> Vec<ImageCopy> {
    if regions.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, count as usize) }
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

fn image_blit_regions(count: u32, regions: *const vk::ImageBlit) -> Vec<ImageBlit> {
    if regions.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, count as usize) }
        .iter()
        .map(image_blit)
        .collect()
}

fn image_blit(region: &vk::ImageBlit) -> ImageBlit {
    ImageBlit {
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
    }
}

fn image_blit_regions2(count: u32, regions: *const vk::ImageBlit2<'_>) -> Vec<ImageBlit> {
    if regions.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, count as usize) }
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
}

fn image_resolve_regions(count: u32, regions: *const vk::ImageResolve) -> Vec<ImageResolve> {
    if regions.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, count as usize) }
        .iter()
        .map(image_resolve)
        .collect()
}

fn image_resolve(region: &vk::ImageResolve) -> ImageResolve {
    ImageResolve {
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
    }
}

fn image_resolve_regions2(count: u32, regions: *const vk::ImageResolve2<'_>) -> Vec<ImageResolve> {
    if regions.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, count as usize) }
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
}

fn buffer_image_copy_regions(
    count: u32,
    regions: *const vk::BufferImageCopy,
) -> Vec<BufferImageCopy> {
    if regions.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, count as usize) }
        .iter()
        .map(buffer_image_copy)
        .collect()
}

fn buffer_image_copy(region: &vk::BufferImageCopy) -> BufferImageCopy {
    BufferImageCopy {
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
    }
}

fn buffer_image_copy_regions2(
    count: u32,
    regions: *const vk::BufferImageCopy2<'_>,
) -> Vec<BufferImageCopy> {
    if regions.is_null() || count == 0 {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(regions, count as usize) }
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

fn record_copy_buffer(
    entry: &crate::state::RecordingEntry,
    source: vk::Buffer,
    destination: vk::Buffer,
    regions: Vec<BufferCopy>,
) {
    let source = state::object_id_of(ObjectKind::Buffer, handle_of(source));
    let destination = state::object_id_of(ObjectKind::Buffer, handle_of(destination));
    crate::frame::record_command(
        entry,
        Command::CopyBuffer {
            source,
            destination,
            regions,
        },
    );
}

fn record_copy_image(
    entry: &crate::state::RecordingEntry,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    regions: Vec<ImageCopy>,
) {
    let source = state::object_id_of(ObjectKind::Image, handle_of(source));
    let destination = state::object_id_of(ObjectKind::Image, handle_of(destination));
    crate::frame::record_command(
        entry,
        Command::CopyImage {
            source,
            destination,
            source_layout: source_layout.as_raw() as u32,
            destination_layout: destination_layout.as_raw() as u32,
            regions,
        },
    );
}

fn record_blit_image(
    entry: &crate::state::RecordingEntry,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    filter: vk::Filter,
    regions: Vec<ImageBlit>,
) {
    let source = state::object_id_of(ObjectKind::Image, handle_of(source));
    let destination = state::object_id_of(ObjectKind::Image, handle_of(destination));
    crate::frame::record_command(
        entry,
        Command::BlitImage {
            source,
            destination,
            source_layout: source_layout.as_raw() as u32,
            destination_layout: destination_layout.as_raw() as u32,
            filter: filter.as_raw() as u32,
            regions,
        },
    );
}

fn record_resolve_image(
    entry: &crate::state::RecordingEntry,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    regions: Vec<ImageResolve>,
) {
    let source = state::object_id_of(ObjectKind::Image, handle_of(source));
    let destination = state::object_id_of(ObjectKind::Image, handle_of(destination));
    crate::frame::record_command(
        entry,
        Command::ResolveImage {
            source,
            destination,
            source_layout: source_layout.as_raw() as u32,
            destination_layout: destination_layout.as_raw() as u32,
            regions,
        },
    );
}

fn record_copy_buffer_image(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    to_image: bool,
    regions: Vec<BufferImageCopy>,
) {
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    let image = state::object_id_of(ObjectKind::Image, handle_of(image));
    crate::frame::record_command(
        entry,
        Command::CopyBufferImage {
            buffer,
            image,
            layout: layout.as_raw() as u32,
            to_image,
            regions,
        },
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
            if !state::tables().capturing() {
                return;
            }
            record_copy_buffer(
                entry,
                source,
                destination,
                buffer_copy_regions(region_count, regions),
            );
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
            if !state::tables().capturing() {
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
            record_copy_buffer(
                entry,
                info.src_buffer,
                info.dst_buffer,
                buffer_copy_regions2(info.region_count, info.p_regions),
            );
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
            if !state::tables().capturing() {
                return;
            }
            record_copy_image(
                entry,
                source,
                source_layout,
                destination,
                destination_layout,
                image_copy_regions(region_count, regions),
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
            if !state::tables().capturing() {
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
            record_copy_image(
                entry,
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                image_copy_regions2(info.region_count, info.p_regions),
            );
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
            if !state::tables().capturing() {
                return;
            }
            record_blit_image(
                entry,
                source,
                source_layout,
                destination,
                destination_layout,
                filter,
                image_blit_regions(region_count, regions),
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
            if !state::tables().capturing() {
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
            record_blit_image(
                entry,
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                info.filter,
                image_blit_regions2(info.region_count, info.p_regions),
            );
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
            if !state::tables().capturing() {
                return;
            }
            record_resolve_image(
                entry,
                source,
                source_layout,
                destination,
                destination_layout,
                image_resolve_regions(region_count, regions),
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
            if !state::tables().capturing() {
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
            record_resolve_image(
                entry,
                info.src_image,
                info.src_image_layout,
                info.dst_image,
                info.dst_image_layout,
                image_resolve_regions2(info.region_count, info.p_regions),
            );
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
            if !state::tables().capturing() {
                return;
            }
            let id = state::object_id_of(ObjectKind::Image, handle_of(image));
            let format = match state::tables().resources_read().get(&id) {
                Some(crate::state::ResourceEntry::Image { pixel_format, .. }) => *pixel_format,
                _ => None,
            };
            let clear = if value.is_null() {
                ClearValue::ZERO
            } else {
                typed_color_clear(format, unsafe { &*value })
            };
            crate::frame::record_command(
                entry,
                Command::ClearColorImage {
                    image: id,
                    layout: layout.as_raw() as u32,
                    value: clear,
                    ranges: subresource_ranges(range_count, ranges),
                },
            );
        },
        || {},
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
            if !state::tables().capturing() {
                return;
            }
            let id = state::object_id_of(ObjectKind::Image, handle_of(image));
            let (depth, stencil) = if value.is_null() {
                (0.0, 0)
            } else {
                let value = unsafe { &*value };
                (value.depth, value.stencil)
            };
            crate::frame::record_command(
                entry,
                Command::ClearDepthStencilImage {
                    image: id,
                    layout: layout.as_raw() as u32,
                    depth,
                    stencil,
                    ranges: subresource_ranges(range_count, ranges),
                },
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
            if !state::tables().capturing() {
                return;
            }
            let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
            crate::frame::record_command(
                entry,
                Command::FillBuffer {
                    buffer,
                    offset,
                    size,
                    data,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let contents = if data.is_null() || size == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size as usize) }.to_vec()
            };
            let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
            crate::frame::record_command(
                entry,
                Command::UpdateBuffer {
                    buffer,
                    offset,
                    data: contents,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            record_copy_buffer_image(
                entry,
                buffer,
                image,
                layout,
                true,
                buffer_image_copy_regions(region_count, regions),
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
            if !state::tables().capturing() {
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
            record_copy_buffer_image(
                entry,
                info.src_buffer,
                info.dst_image,
                info.dst_image_layout,
                true,
                buffer_image_copy_regions2(info.region_count, info.p_regions),
            );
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
            if !state::tables().capturing() {
                return;
            }
            record_copy_buffer_image(
                entry,
                buffer,
                image,
                layout,
                false,
                buffer_image_copy_regions(region_count, regions),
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
            if !state::tables().capturing() {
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
            record_copy_buffer_image(
                entry,
                info.dst_buffer,
                info.src_image,
                info.src_image_layout,
                false,
                buffer_image_copy_regions2(info.region_count, info.p_regions),
            );
        },
        || {},
    );
}

enum ColorAttachmentSource {
    Absent,
    Views(Vec<lampas_core::ObjectId>),
    RenderPass {
        render_pass: lampas_core::ObjectId,
        subpass: u32,
    },
    InheritedFormats(Vec<u32>),
}

fn color_attachment_source(command_buffer: vk::CommandBuffer) -> ColorAttachmentSource {
    let Some(recording) = crate::frame::recording_of_shared(command_buffer) else {
        return ColorAttachmentSource::Absent;
    };
    let colors = {
        let recordings = state::tables().recordings_read();
        let Some(entry) = recordings.get(&recording.recording) else {
            return ColorAttachmentSource::Absent;
        };
        state::lock_recording(entry).colors.clone()
    };
    match colors {
        crate::state::ColorState::Absent => ColorAttachmentSource::Absent,
        crate::state::ColorState::Views(views) => ColorAttachmentSource::Views(views),
        crate::state::ColorState::RenderPass {
            render_pass,
            subpass,
        } => ColorAttachmentSource::RenderPass {
            render_pass,
            subpass,
        },
        crate::state::ColorState::InheritedFormats(formats) => {
            ColorAttachmentSource::InheritedFormats(formats)
        }
    }
}

fn render_pass_color_formats(
    render_pass: lampas_core::ObjectId,
    subpass: u32,
) -> Vec<Option<lampas_image::PixelFormat>> {
    let Some(pass) = state::render_pass_of(render_pass) else {
        return Vec::new();
    };
    let Some(described) = pass.subpasses.get(subpass as usize) else {
        return Vec::new();
    };
    described
        .colors
        .iter()
        .map(|reference| {
            pass.attachments
                .get(reference.attachment as usize)
                .and_then(|attachment| {
                    lampas_image::PixelFormat::from_vulkan_raw(attachment.format)
                })
        })
        .collect()
}

fn color_attachment_formats(
    command_buffer: vk::CommandBuffer,
) -> Vec<Option<lampas_image::PixelFormat>> {
    match color_attachment_source(command_buffer) {
        ColorAttachmentSource::Absent => Vec::new(),
        ColorAttachmentSource::Views(views) => {
            views.iter().map(|view| view_pixel_format(*view)).collect()
        }
        ColorAttachmentSource::InheritedFormats(formats) => formats
            .iter()
            .map(|format| lampas_image::PixelFormat::from_vulkan_raw(*format))
            .collect(),
        ColorAttachmentSource::RenderPass {
            render_pass,
            subpass,
        } => render_pass_color_formats(render_pass, subpass),
    }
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
            if !state::tables().capturing() {
                return;
            }
            let attachments = if attachments.is_null() || attachment_count == 0 {
                Vec::new()
            } else {
                let formats = color_attachment_formats(command_buffer);
                let source =
                    unsafe { std::slice::from_raw_parts(attachments, attachment_count as usize) };
                let mut recorded = Vec::with_capacity(source.len());
                for attachment in source {
                    let depth_stencil = attachment
                        .aspect_mask
                        .intersects(vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
                    let format = formats
                        .get(attachment.color_attachment as usize)
                        .copied()
                        .flatten();
                    if !depth_stencil
                        && format
                            .and_then(lampas_image::PixelFormat::numeric_class)
                            .is_none()
                    {
                        state::warning_now(format!(
                            "vkCmdClearAttachments cleared color attachment {} but lampas does not know its format, so the clear value was recorded as float",
                            attachment.color_attachment
                        ));
                    }
                    recorded.push(lampas_model::vulkan::ClearAttachment {
                        aspect: attachment.aspect_mask.as_raw(),
                        color_attachment: attachment.color_attachment,
                        value: clear_attachment_value(
                            &attachment.clear_value,
                            attachment.aspect_mask,
                            format,
                        ),
                    });
                }
                recorded
            };
            let rects = if rects.is_null() || rect_count == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(rects, rect_count as usize) }
                    .iter()
                    .map(|clear| lampas_model::vulkan::ClearRect {
                        rect: rect(
                            [clear.rect.offset.x, clear.rect.offset.y],
                            [clear.rect.extent.width, clear.rect.extent.height],
                        ),
                        base_array_layer: clear.base_array_layer,
                        layer_count: clear.layer_count,
                    })
                    .collect()
            };
            crate::frame::record_command(entry, Command::ClearAttachments { attachments, rects });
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
            if !state::tables().capturing() {
                return;
            }
            crate::frame::record_command(
                entry,
                Command::DispatchBase {
                    base_x,
                    base_y,
                    base_z,
                    group_count_x,
                    group_count_y,
                    group_count_z,
                },
            );
        },
        || {},
    );
}

fn record_dynamic(entry: &crate::state::RecordingEntry, state: lampas_model::vulkan::DynamicState) {
    if !state::tables().capturing() {
        return;
    }
    crate::frame::record_command(entry, Command::SetDynamic(state));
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::CullMode(cull_mode.as_raw()),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::FrontFace(front_face.as_raw() as u32),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::PrimitiveTopology(topology.as_raw() as u32),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::PrimitiveRestartEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthTestEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthWriteEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthCompareOp(compare_op.as_raw() as u32),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthBoundsTestEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthBias {
                    constant: constant_factor,
                    clamp,
                    slope: slope_factor,
                },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthBiasEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::StencilTestEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::StencilOp {
                    faces: face.as_raw(),
                    fail_op: fail_op.as_raw() as u32,
                    pass_op: pass_op.as_raw() as u32,
                    depth_fail_op: depth_fail_op.as_raw() as u32,
                    compare_op: compare_op.as_raw() as u32,
                },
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::StencilCompareMask {
                    faces: face.as_raw(),
                    mask: compare_mask,
                },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::StencilWriteMask {
                    faces: face.as_raw(),
                    mask: write_mask,
                },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::StencilReference {
                    faces: face.as_raw(),
                    reference,
                },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::RasterizerDiscardEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthBounds {
                    min: min_depth_bounds,
                    max: max_depth_bounds,
                },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::BlendConstants(unsafe { *constants }),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::LogicOp(logic_op.as_raw() as u32),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::LineWidth(line_width),
            );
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
            if enables.is_null() || attachment_count == 0 {
                return;
            }
            let enables = unsafe { std::slice::from_raw_parts(enables, attachment_count as usize) };
            let enables: Vec<u32> = enables
                .iter()
                .map(|enable| u32::from(*enable != 0))
                .collect();
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ColorWriteEnable { enables },
            );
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
            if !state::tables().capturing() {
                return;
            }
            crate::frame::record_command(
                entry,
                Command::DrawMeshTasks {
                    group_count_x,
                    group_count_y,
                    group_count_z,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            crate::frame::record_command(
                entry,
                Command::DrawMeshTasksNv {
                    task_count,
                    first_task,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
            crate::frame::record_command(
                entry,
                Command::DrawMeshTasksIndirect {
                    buffer,
                    offset,
                    draw_count,
                    stride,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
            let count_buffer = state::object_id_of(ObjectKind::Buffer, handle_of(count_buffer));
            crate::frame::record_command(
                entry,
                Command::DrawMeshTasksIndirectCount {
                    buffer,
                    offset,
                    count_buffer,
                    count_offset,
                    max_draw_count,
                    stride,
                },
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
            if !state::tables().capturing() {
                return;
            }
            let raygen = sbt_region(raygen);
            let miss = sbt_region(miss);
            let hit = sbt_region(hit);
            let callable = sbt_region(callable);
            crate::frame::record_command(
                entry,
                Command::TraceRays {
                    raygen,
                    miss,
                    hit,
                    callable,
                    width,
                    height,
                    depth,
                },
            );
        },
        || {},
    );
}

fn sbt_region(region: *const vk::StridedDeviceAddressRegionKHR) -> SbtRegion {
    let Some(region) = (unsafe { region.as_ref() }) else {
        return SbtRegion {
            buffer: lampas_core::ObjectId::NONE,
            offset: 0,
            stride: 0,
            size: 0,
        };
    };
    let empty = SbtRegion {
        buffer: lampas_core::ObjectId::NONE,
        offset: 0,
        stride: region.stride,
        size: region.size,
    };
    if region.device_address == 0 || region.size == 0 {
        return empty;
    }
    let Some((buffer, offset)) = state::buffer_at_address(region.device_address) else {
        state::blocker_now(format!(
            "a shader binding table region at device address 0x{:x} does not belong to a buffer whose address the capture saw, so the table cannot be rebuilt",
            region.device_address
        ));
        return empty;
    };
    SbtRegion {
        buffer,
        offset,
        stride: region.stride,
        size: region.size,
    }
}

fn buffer_slice(address: vk::DeviceAddress, subject: &str) -> Option<BufferSlice> {
    if address == 0 {
        return None;
    }
    let Some((buffer, offset)) = state::buffer_at_address(address) else {
        state::blocker_now(format!(
            "{subject} uses device address 0x{address:x}, which does not belong to a buffer whose address the capture saw, so the build cannot be replayed"
        ));
        return Some(BufferSlice {
            buffer: lampas_core::ObjectId::NONE,
            offset: 0,
        });
    };
    Some(BufferSlice { buffer, offset })
}

fn build_geometry(geometry: &vk::AccelerationStructureGeometryKHR<'_>) -> Option<BuildGeometry> {
    let flags = geometry.flags.as_raw();
    Some(match geometry.geometry_type {
        vk::GeometryTypeKHR::TRIANGLES => {
            let triangles = unsafe { geometry.geometry.triangles };
            BuildGeometry::Triangles {
                flags,
                vertex: buffer_slice(
                    unsafe { triangles.vertex_data.device_address },
                    "acceleration structure triangle vertices",
                )
                .unwrap_or(BufferSlice {
                    buffer: lampas_core::ObjectId::NONE,
                    offset: 0,
                }),
                vertex_format: triangles.vertex_format.as_raw() as u32,
                vertex_stride: triangles.vertex_stride,
                max_vertex: triangles.max_vertex,
                index: buffer_slice(
                    unsafe { triangles.index_data.device_address },
                    "acceleration structure triangle indices",
                ),
                index_type: triangles.index_type.as_raw() as u32,
                transform: buffer_slice(
                    unsafe { triangles.transform_data.device_address },
                    "acceleration structure triangle transforms",
                ),
            }
        }
        vk::GeometryTypeKHR::AABBS => {
            let aabbs = unsafe { geometry.geometry.aabbs };
            BuildGeometry::Aabbs {
                flags,
                aabbs: buffer_slice(
                    unsafe { aabbs.data.device_address },
                    "acceleration structure bounding boxes",
                )
                .unwrap_or(BufferSlice {
                    buffer: lampas_core::ObjectId::NONE,
                    offset: 0,
                }),
                stride: aabbs.stride,
            }
        }
        vk::GeometryTypeKHR::INSTANCES => {
            let instances = unsafe { geometry.geometry.instances };
            if instances.array_of_pointers == vk::TRUE {
                state::blocker_now(
                    "an acceleration structure instance geometry addressed its instances through an array of pointers, which lampas does not model"
                        .to_owned(),
                );
            }
            BuildGeometry::Instances {
                flags,
                instances: buffer_slice(
                    unsafe { instances.data.device_address },
                    "acceleration structure instances",
                )
                .unwrap_or(BufferSlice {
                    buffer: lampas_core::ObjectId::NONE,
                    offset: 0,
                }),
            }
        }
        other => {
            state::blocker_now(format!(
                "an acceleration structure build used geometry type {}, which lampas does not model",
                other.as_raw()
            ));
            return None;
        }
    })
}

fn acceleration_structure_build(
    info: &vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
) -> AccelerationStructureBuild {
    let destination = state::object_id_of(
        ObjectKind::AccelerationStructure,
        handle_of(info.dst_acceleration_structure),
    );
    let source = if info.src_acceleration_structure.is_null() {
        None
    } else {
        Some(state::object_id_of(
            ObjectKind::AccelerationStructure,
            handle_of(info.src_acceleration_structure),
        ))
    };
    let geometries = if !info.p_geometries.is_null() {
        unsafe { std::slice::from_raw_parts(info.p_geometries, info.geometry_count as usize) }
            .iter()
            .map(|geometry| geometry as *const vk::AccelerationStructureGeometryKHR<'_>)
            .collect::<Vec<_>>()
    } else if !info.pp_geometries.is_null() {
        unsafe {
            std::slice::from_raw_parts(info.pp_geometries, info.geometry_count as usize).to_vec()
        }
    } else {
        Vec::new()
    };
    if !info.p_next.is_null() {
        state::blocker_now(
            "an acceleration structure build carried pNext structures, which lampas does not model"
                .to_owned(),
        );
    }
    let geometries = geometries
        .iter()
        .filter_map(|geometry| {
            let geometry = unsafe { geometry.as_ref() }?;
            if !geometry.p_next.is_null() {
                state::blocker_now(
                    "an acceleration structure geometry carried pNext structures, which lampas does not model"
                        .to_owned(),
                );
            }
            build_geometry(geometry)
        })
        .collect();
    let scratch = buffer_slice(
        unsafe { info.scratch_data.device_address },
        "acceleration structure build scratch memory",
    )
    .unwrap_or(BufferSlice {
        buffer: lampas_core::ObjectId::NONE,
        offset: 0,
    });
    AccelerationStructureBuild {
        destination,
        source,
        flags: info.flags.as_raw(),
        mode: info.mode.as_raw() as u32,
        geometries,
        ranges: BuildRanges::Direct(Vec::new()),
        scratch,
    }
}

fn build_range_of(range: &vk::AccelerationStructureBuildRangeInfoKHR) -> BuildRange {
    BuildRange {
        primitive_count: range.primitive_count,
        primitive_offset: range.primitive_offset,
        first_vertex: range.first_vertex,
        transform_offset: range.transform_offset,
    }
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
            if !state::tables().capturing() {
                return;
            }
            if build_infos.is_null() {
                state::warning_now(
            "vkCmdBuildAccelerationStructuresKHR was recorded with no build infos, so nothing was captured"
                .to_owned(),
        );
                return;
            }
            let infos = unsafe { std::slice::from_raw_parts(build_infos, build_count as usize) };
            let range_pointers = if ranges.is_null() {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(ranges, build_count as usize) }.to_vec()
            };
            let builds: Vec<AccelerationStructureBuild> = infos
        .iter()
        .enumerate()
        .map(|(index, info)| {
            let range = range_pointers
                .get(index)
                .copied()
                .unwrap_or(std::ptr::null());
            let mut build = acceleration_structure_build(info);
            let ranges = if range.is_null() {
                state::blocker_now(
                    "a vkCmdBuildAccelerationStructuresKHR build omitted its range info, so the build cannot be replayed"
                        .to_owned(),
                );
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(range, info.geometry_count as usize) }
                    .iter()
                    .map(build_range_of)
                    .collect()
            };
            build.ranges = BuildRanges::Direct(ranges);
            build
        })
        .collect();
            for build in &builds {
                state::note_acceleration_build(build);
            }
            crate::frame::record_command(entry, Command::BuildAccelerationStructures { builds });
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
            if !state::tables().capturing() {
                return;
            }
            if build_infos.is_null() {
                state::warning_now(
            "vkCmdBuildAccelerationStructuresIndirectKHR was recorded with no build infos, so nothing was captured"
                .to_owned(),
        );
                return;
            }
            if addresses.is_null() || strides.is_null() || counts.is_null() {
                state::blocker_now(
            "vkCmdBuildAccelerationStructuresIndirectKHR was recorded without its indirect addresses, strides or primitive counts, so the build cannot be replayed"
                .to_owned(),
        );
                return;
            }
            let infos = unsafe { std::slice::from_raw_parts(build_infos, build_count as usize) };
            let addresses = unsafe { std::slice::from_raw_parts(addresses, build_count as usize) };
            let strides = unsafe { std::slice::from_raw_parts(strides, build_count as usize) };
            let counts = unsafe { std::slice::from_raw_parts(counts, build_count as usize) };
            let mut builds = Vec::with_capacity(infos.len());
            for (index, info) in infos.iter().enumerate() {
                let mut build = acceleration_structure_build(info);
                let address = addresses[index];
                let count = counts[index];
                if count.is_null() {
                    state::blocker_now(
                "vkCmdBuildAccelerationStructuresIndirectKHR carried no primitive count bound, so the build cannot be replayed"
                    .to_owned(),
            );
                    return;
                }
                let max_primitive_counts = unsafe {
                    std::slice::from_raw_parts(count, info.geometry_count as usize).to_vec()
                };
                let address = buffer_slice(
                    address,
                    "vkCmdBuildAccelerationStructuresIndirectKHR build range",
                )
                .unwrap_or(BufferSlice {
                    buffer: lampas_core::ObjectId::NONE,
                    offset: 0,
                });
                build.ranges = BuildRanges::Indirect {
                    indirect: IndirectBuild {
                        address,
                        stride: strides[index],
                        geometry_count: info.geometry_count,
                    },
                    max_primitive_counts,
                };
                builds.push(build);
            }
            for build in &builds {
                state::note_acceleration_build(build);
            }
            crate::frame::record_command(entry, Command::BuildAccelerationStructures { builds });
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
            if !state::tables().capturing() {
                return;
            }
            let Some(info) = (unsafe { info.as_ref() }) else {
                return;
            };
            let source =
                state::object_id_of(ObjectKind::AccelerationStructure, handle_of(info.src));
            let destination =
                state::object_id_of(ObjectKind::AccelerationStructure, handle_of(info.dst));
            if info.mode == vk::CopyAccelerationStructureModeKHR::CLONE
                || info.mode == vk::CopyAccelerationStructureModeKHR::COMPACT
            {
                state::note_acceleration_clone(source, destination);
            }
            crate::frame::record_command(
                entry,
                Command::CopyAccelerationStructure {
                    source,
                    destination,
                    mode: info.mode.as_raw() as u32,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let dispatch = buffer_slice(address, "vkCmdTraceRaysIndirectKHR dispatch").unwrap_or(
                BufferSlice {
                    buffer: lampas_core::ObjectId::NONE,
                    offset: 0,
                },
            );
            let command = Command::TraceRaysIndirect {
                raygen: sbt_region(raygen),
                miss: sbt_region(miss),
                hit: sbt_region(hit),
                callable: sbt_region(callable),
                dispatch,
            };
            crate::frame::record_command(entry, command);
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
            if !state::tables().capturing() {
                return;
            }
            let Some(dispatch) = buffer_slice(address, "vkCmdTraceRaysIndirect2KHR dispatch")
            else {
                state::blocker_now(
            "vkCmdTraceRaysIndirect2KHR read its dispatch size and shader binding table addresses from a null device address, so the call cannot be replayed"
                .to_owned(),
        );
                return;
            };
            crate::frame::record_command(entry, Command::TraceRaysIndirect2 { dispatch });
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
            if !state::tables().capturing() {
                return;
            }
            let source_stage = u64::from(source_stage.as_raw());
            let destination_stage = u64::from(destination_stage.as_raw());
            let mut memories: Vec<MemoryBarrier> = if memory_barriers.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(memory_barriers, memory_barrier_count as usize)
                }
                .iter()
                .map(|barrier| MemoryBarrier {
                    source_stage,
                    source_access: u64::from(barrier.src_access_mask.as_raw()),
                    destination_stage,
                    destination_access: u64::from(barrier.dst_access_mask.as_raw()),
                })
                .collect()
            };
            let buffers: Vec<BufferBarrier> = if buffer_barriers.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(buffer_barriers, buffer_barrier_count as usize)
                }
                .iter()
                .map(|barrier| buffer_barrier_one(barrier, source_stage, destination_stage))
                .collect()
            };
            let images: Vec<ImageBarrier> = if image_barriers.is_null() {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(image_barriers, image_barrier_count as usize) }
                    .iter()
                    .map(|barrier| image_barrier_one(barrier, source_stage, destination_stage))
                    .collect()
            };
            if memories.is_empty() && buffers.is_empty() && images.is_empty() {
                memories.push(execution_barrier(source_stage, destination_stage));
            }
            crate::frame::record_command(
                entry,
                Command::Barrier {
                    dependency_flags: dependency_flags.as_raw(),
                    memory_barriers: memories,
                    buffer_barriers: buffers,
                    image_barriers: images,
                    sync2: false,
                },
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
            let info = unsafe { &*dependency_info };
            let memories: Vec<MemoryBarrier> = if info.p_memory_barriers.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        info.p_memory_barriers,
                        info.memory_barrier_count as usize,
                    )
                }
                .iter()
                .map(|barrier| MemoryBarrier {
                    source_stage: barrier.src_stage_mask.as_raw(),
                    source_access: barrier.src_access_mask.as_raw(),
                    destination_stage: barrier.dst_stage_mask.as_raw(),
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
                .map(|barrier| buffer_barrier_two(barrier))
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
                .map(|barrier| image_barrier_two(barrier))
                .collect()
            };
            crate::frame::record_command(
                entry,
                Command::Barrier {
                    dependency_flags: info.dependency_flags.as_raw(),
                    memory_barriers: memories,
                    buffer_barriers: buffers,
                    image_barriers: images,
                    sync2: true,
                },
            );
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
            crate::frame::record_command(entry, Command::MarkerBegin { name, color });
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
            crate::frame::record_command(entry, Command::MarkerEnd);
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
            crate::frame::record_command(entry, Command::InsertLabel { name });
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
            crate::frame::record_command(entry, Command::MarkerBegin { name, color });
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
            crate::frame::record_command(entry, Command::MarkerEnd);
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
            crate::frame::record_command(entry, Command::InsertLabel { name });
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
            if command_buffers.is_null() {
                return;
            }
            if !state::tables().capturing() {
                return;
            }
            let handles: Vec<vk::CommandBuffer> =
                unsafe { std::slice::from_raw_parts(command_buffers, count as usize) }.to_vec();
            let mut children = Vec::with_capacity(handles.len());
            for child in handles {
                match crate::frame::recording_of_shared(child) {
                    Some(recording) => children.push(recording),
                    None => {
                        state::warning_now(
                            "capture executed a command buffer that was never recorded".to_owned(),
                        );
                        children.push(lampas_model::vulkan::Recording {
                            buffer: state::object_id_of(
                                ObjectKind::CommandBuffer,
                                handle_of(child),
                            ),
                            recording: 0,
                        });
                    }
                }
            }
            crate::frame::record_command(
                entry,
                Command::ExecuteCommands {
                    command_buffers: children,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
            crate::frame::record_command(entry, Command::ResetQueryPool { pool, first, count });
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
            record_query_begin(entry, query_pool, query, flags, 0);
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
            record_query_begin(entry, query_pool, query, flags, index);
        },
        || {},
    );
}

fn record_query_begin(
    entry: &crate::state::RecordingEntry,
    query_pool: vk::QueryPool,
    query: u32,
    flags: vk::QueryControlFlags,
    index: u32,
) {
    if !state::tables().capturing() {
        return;
    }
    let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    crate::frame::record_command(
        entry,
        Command::BeginQuery {
            pool,
            query,
            flags: flags.as_raw(),
            index,
        },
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
            record_query_end(entry, query_pool, query, 0);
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
            record_query_end(entry, query_pool, query, index);
        },
        || {},
    );
}

fn record_query_end(
    entry: &crate::state::RecordingEntry,
    query_pool: vk::QueryPool,
    query: u32,
    index: u32,
) {
    if !state::tables().capturing() {
        return;
    }
    let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    crate::frame::record_command(entry, Command::EndQuery { pool, query, index });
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
            record_timestamp(entry, stage.as_raw() as u64, query_pool, query, false);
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
            record_timestamp(entry, stage.as_raw(), query_pool, query, true);
        },
        || {},
    );
}

fn record_timestamp(
    entry: &crate::state::RecordingEntry,
    stage: u64,
    query_pool: vk::QueryPool,
    query: u32,
    sync2: bool,
) {
    if !state::tables().capturing() {
        return;
    }
    let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    crate::frame::record_command(
        entry,
        Command::WriteTimestamp {
            stage,
            pool,
            query,
            sync2,
        },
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
            if !state::tables().capturing() {
                return;
            }
            let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
            let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(destination));
            crate::frame::record_command(
                entry,
                Command::CopyQueryPoolResults {
                    pool,
                    first,
                    count,
                    destination: buffer,
                    offset,
                    stride,
                    flags: flags.as_raw(),
                },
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
            if !state::tables().capturing() {
                return;
            }
            let event = state::object_id_of(ObjectKind::Event, handle_of(event));
            let dependency = execution_dependency(stage.as_raw() as u64, 0);
            crate::frame::record_command(
                entry,
                Command::SetEvent {
                    event,
                    dependency,
                    sync2: false,
                },
            );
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
            if !state::tables().capturing() || dependency_info.is_null() {
                return;
            }
            let event = state::object_id_of(ObjectKind::Event, handle_of(event));
            let dependency = dependency(unsafe { &*dependency_info });
            crate::frame::record_command(
                entry,
                Command::SetEvent {
                    event,
                    dependency,
                    sync2: true,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let event = state::object_id_of(ObjectKind::Event, handle_of(event));
            crate::frame::record_command(
                entry,
                Command::ResetEvent {
                    event,
                    stage: stage.as_raw() as u64,
                    sync2: false,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let event = state::object_id_of(ObjectKind::Event, handle_of(event));
            crate::frame::record_command(
                entry,
                Command::ResetEvent {
                    event,
                    stage: stage.as_raw(),
                    sync2: true,
                },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let events: Vec<lampas_core::ObjectId> = if events.is_null() || event_count == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(events, event_count as usize) }
                    .iter()
                    .map(|event| state::object_id_of(ObjectKind::Event, handle_of(*event)))
                    .collect()
            };
            let source = source_stage.as_raw() as u64;
            let destination = destination_stage.as_raw() as u64;
            let dependency = EventDependency {
                dependency_flags: 0,
                source_stage: source,
                destination_stage: destination,
                memory_barriers: memory_barriers_one(
                    memory_barrier_count,
                    memory_barriers,
                    source,
                    destination,
                ),
                buffer_barriers: buffer_barriers_one_staged(
                    buffer_barrier_count,
                    buffer_barriers,
                    source,
                    destination,
                ),
                image_barriers: image_barriers_one_staged(
                    image_barrier_count,
                    image_barriers,
                    source,
                    destination,
                ),
            };
            crate::frame::record_command(
                entry,
                Command::WaitEvents {
                    events,
                    dependencies: vec![dependency],
                    sync2: false,
                },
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
            if !state::tables().capturing()
                || events.is_null()
                || event_count == 0
                || dependencies.is_null()
            {
                return;
            }
            let events: Vec<lampas_core::ObjectId> =
                unsafe { std::slice::from_raw_parts(events, event_count as usize) }
                    .iter()
                    .map(|event| state::object_id_of(ObjectKind::Event, handle_of(*event)))
                    .collect();
            let dependencies: Vec<EventDependency> =
                unsafe { std::slice::from_raw_parts(dependencies, event_count as usize) }
                    .iter()
                    .map(|info| dependency(info))
                    .collect();
            crate::frame::record_command(
                entry,
                Command::WaitEvents {
                    events,
                    dependencies,
                    sync2: true,
                },
            );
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
            let info = unsafe { &*bias_info };
            let representation = unsafe {
                crate::ffi::chain_find::<vk::DepthBiasRepresentationInfoEXT>(
                    info.p_next,
                    vk::StructureType::DEPTH_BIAS_REPRESENTATION_INFO_EXT.as_raw(),
                )
            };
            let (representation, exact) = match representation {
                Some(pointer) => {
                    let data = unsafe { &*pointer };
                    (
                        data.depth_bias_representation.as_raw() as u32,
                        data.depth_bias_exact != 0,
                    )
                }
                None => (0, false),
            };
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthBias2 {
                    constant: info.depth_bias_constant_factor,
                    clamp: info.depth_bias_clamp,
                    slope: info.depth_bias_slope_factor,
                    representation,
                    exact,
                },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::AlphaToCoverageEnable(enable != 0),
            );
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
            if enables.is_null() || count == 0 {
                return;
            }
            let masks = unsafe { std::slice::from_raw_parts(enables, count as usize) }
                .iter()
                .map(|value| u32::from(*value != 0))
                .collect();
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ColorBlendEnable { first, masks },
            );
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
            if equations.is_null() || count == 0 {
                return;
            }
            let values = unsafe { std::slice::from_raw_parts(equations, count as usize) }
                .iter()
                .map(|equation| lampas_model::vulkan::ColorBlendEquation {
                    source_color: equation.src_color_blend_factor.as_raw() as u32,
                    destination_color: equation.dst_color_blend_factor.as_raw() as u32,
                    color_op: equation.color_blend_op.as_raw() as u32,
                    source_alpha: equation.src_alpha_blend_factor.as_raw() as u32,
                    destination_alpha: equation.dst_alpha_blend_factor.as_raw() as u32,
                    alpha_op: equation.alpha_blend_op.as_raw() as u32,
                })
                .collect();
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ColorBlendEquation {
                    first,
                    equations: values,
                },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::LogicOpEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::PatchControlPoints(points),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::TessellationDomainOrigin(origin.as_raw() as u32),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthClipEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthClipNegativeOneToOne(
                    negative_one_to_one != 0,
                ),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::LineStipple { factor, pattern },
            );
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
            if !state::tables().capturing() {
                return;
            }
            let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(begin.buffer));
            crate::frame::record_command(
                entry,
                Command::ConditionalRenderingBegin {
                    buffer,
                    offset: begin.offset,
                    flags: begin.flags.as_raw(),
                },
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
            if !state::tables().capturing() {
                return;
            }
            crate::frame::record_command(entry, Command::ConditionalRenderingEnd);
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::PolygonMode(mode.as_raw() as u32),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::RasterizationSamples(samples.as_raw()),
            );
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
            let count = samples.as_raw().div_ceil(32) as usize;
            let masks = if sample_mask.is_null() {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(sample_mask, count) }.to_vec()
            };
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::SampleMask {
                    samples: samples.as_raw(),
                    masks,
                },
            );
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
            let masks = if masks.is_null() || count == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(masks, count as usize) }
                    .iter()
                    .map(|mask| mask.as_raw())
                    .collect()
            };
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ColorWriteMask { first, masks },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::AlphaToOneEnable(enable != 0),
            );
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
            let bindings = if bindings.is_null() || binding_count == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(bindings, binding_count as usize) }
                    .iter()
                    .map(|binding| lampas_model::vulkan::VertexBinding {
                        binding: binding.binding,
                        stride: binding.stride,
                        input_rate: binding.input_rate.as_raw() as u32,
                        divisor: binding.divisor,
                    })
                    .collect()
            };
            let attributes = if attributes.is_null() || attribute_count == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(attributes, attribute_count as usize) }
                    .iter()
                    .map(|attribute| lampas_model::vulkan::VertexAttribute {
                        location: attribute.location,
                        binding: attribute.binding,
                        format: attribute.format.as_raw() as u32,
                        offset: attribute.offset,
                    })
                    .collect()
            };
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::VertexInput {
                    bindings,
                    attributes,
                },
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ProvokingVertexMode(mode.as_raw() as u32),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::LineRasterizationMode(mode.as_raw() as u32),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::LineStippleEnable(enable != 0),
            );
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
            if !state::tables().capturing() || stage_count == 0 {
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
            crate::frame::record_command(
                entry,
                Command::BindShaders {
                    stages: recorded_stages,
                    shaders: recorded_shaders,
                },
            );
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
            let info = unsafe { &*info };
            let locations = if info.p_sample_locations.is_null() || info.sample_locations_count == 0
            {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        info.p_sample_locations,
                        info.sample_locations_count as usize,
                    )
                }
                .iter()
                .map(|location| lampas_model::vulkan::SampleLocation {
                    x: location.x,
                    y: location.y,
                })
                .collect()
            };
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::SampleLocations {
                    samples: info.sample_locations_per_pixel.as_raw(),
                    grid: [
                        info.sample_location_grid_size.width,
                        info.sample_location_grid_size.height,
                    ],
                    locations,
                },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::FragmentShadingRate {
                    extent: [fragment_size.width, fragment_size.height],
                    combiner_ops: [
                        combiner_ops[0].as_raw() as u32,
                        combiner_ops[1].as_raw() as u32,
                    ],
                },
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
            if !state::tables().capturing() {
                return;
            }
            crate::frame::record_command(entry, Command::SetDeviceMask { mask });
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
            let info = unsafe { &*info };
            let locations = if info.p_color_attachment_locations.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        info.p_color_attachment_locations,
                        info.color_attachment_count as usize,
                    )
                }
                .to_vec()
            };
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::RenderingAttachmentLocations(locations),
            );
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
            let info = unsafe { &*info };
            let color = if info.p_color_attachment_input_indices.is_null() {
                Vec::new()
            } else {
                unsafe {
                    std::slice::from_raw_parts(
                        info.p_color_attachment_input_indices,
                        info.color_attachment_count as usize,
                    )
                }
                .to_vec()
            };
            let depth = unsafe { info.p_depth_input_attachment_index.as_ref() }.copied();
            let stencil = unsafe { info.p_stencil_input_attachment_index.as_ref() }.copied();
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::RenderingInputAttachmentIndices {
                    color,
                    depth,
                    stencil,
                },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DepthClampEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::RasterizationStream(stream),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ConservativeRasterizationMode(
                    mode.as_raw() as u32
                ),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ExtraPrimitiveOverestimationSize(size),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::SampleLocationsEnable(enable != 0),
            );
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
            let states = if states.is_null() || count == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(states, count as usize) }
                    .iter()
                    .map(|state| lampas_model::vulkan::ColorBlendAdvanced {
                        src_premultiplied: state.src_premultiplied != 0,
                        dst_premultiplied: state.dst_premultiplied != 0,
                        advanced_blend_op: state.advanced_blend_op.as_raw() as u32,
                        blend_overlap: state.blend_overlap.as_raw() as u32,
                        clamp_results: state.clamp_results != 0,
                    })
                    .collect()
            };
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ColorBlendAdvanced { first, states },
            );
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
            if vertex_info.is_null() || draw_count == 0 {
                return;
            }
            let step = if stride == 0 {
                std::mem::size_of::<vk::MultiDrawInfoEXT>()
            } else {
                stride as usize
            };
            let base = vertex_info.cast::<u8>();
            let mut draws = Vec::with_capacity(draw_count as usize);
            for index in 0..draw_count as usize {
                let element = unsafe { &*base.add(index * step).cast::<vk::MultiDrawInfoEXT>() };
                draws.push(lampas_model::vulkan::MultiDraw {
                    first: element.first_vertex,
                    count: element.vertex_count,
                });
            }
            if !state::tables().capturing() {
                return;
            }
            crate::frame::record_command(
                entry,
                Command::DrawMulti {
                    draws,
                    instances: instance_count,
                    first_instance,
                },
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
            if index_info.is_null() || draw_count == 0 {
                return;
            }
            let step = if stride == 0 {
                std::mem::size_of::<vk::MultiDrawIndexedInfoEXT>()
            } else {
                stride as usize
            };
            let base = index_info.cast::<u8>();
            let mut draws = Vec::with_capacity(draw_count as usize);
            for index in 0..draw_count as usize {
                let element =
                    unsafe { &*base.add(index * step).cast::<vk::MultiDrawIndexedInfoEXT>() };
                draws.push(lampas_model::vulkan::MultiDrawIndexed {
                    first_index: element.first_index,
                    index_count: element.index_count,
                    vertex_offset: element.vertex_offset,
                });
            }
            let vertex_offset = unsafe { vertex_offset.as_ref() }.copied();
            if !state::tables().capturing() {
                return;
            }
            crate::frame::record_command(
                entry,
                Command::DrawMultiIndexed {
                    draws,
                    instances: instance_count,
                    first_instance,
                    vertex_offset,
                },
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
            if !state::tables().capturing() {
                return;
            }
            let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
            crate::frame::record_command(
                entry,
                Command::WriteBufferMarker {
                    stage: stage.as_raw(),
                    buffer,
                    offset,
                    marker,
                },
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
            if rectangles.is_null() || count == 0 {
                return;
            }
            let rectangles = unsafe { std::slice::from_raw_parts(rectangles, count as usize) }
                .iter()
                .map(|rectangle| Rect {
                    offset: [rectangle.offset.x, rectangle.offset.y],
                    extent: [rectangle.extent.width, rectangle.extent.height],
                })
                .collect();
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DiscardRectangle { first, rectangles },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DiscardRectangleEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::DiscardRectangleMode(mode.as_raw() as u32),
            );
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
            if rectangles.is_null() || count == 0 {
                return;
            }
            let rectangles = unsafe { std::slice::from_raw_parts(rectangles, count as usize) }
                .iter()
                .map(|rectangle| Rect {
                    offset: [rectangle.offset.x, rectangle.offset.y],
                    extent: [rectangle.extent.width, rectangle.extent.height],
                })
                .collect();
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ExclusiveScissor { first, rectangles },
            );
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
            if enables.is_null() || count == 0 {
                return;
            }
            let enables = unsafe { std::slice::from_raw_parts(enables, count as usize) }
                .iter()
                .map(|enable| u32::from(*enable != 0))
                .collect();
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ExclusiveScissorEnable { first, enables },
            );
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
            if scalings.is_null() || count == 0 {
                return;
            }
            let scalings = unsafe { std::slice::from_raw_parts(scalings, count as usize) }
                .iter()
                .map(|scaling| lampas_model::vulkan::ViewportWScaling {
                    xcoeff: scaling.xcoeff,
                    ycoeff: scaling.ycoeff,
                })
                .collect();
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ViewportWScaling { first, scalings },
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::ViewportWScalingEnable(enable != 0),
            );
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
            let customs = if customs.is_null() || count == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(customs, count as usize) }
                    .iter()
                    .map(|custom| {
                        let locations = if custom.p_sample_locations.is_null()
                            || custom.sample_location_count == 0
                        {
                            Vec::new()
                        } else {
                            unsafe {
                                std::slice::from_raw_parts(
                                    custom.p_sample_locations,
                                    custom.sample_location_count as usize,
                                )
                            }
                            .iter()
                            .map(|location| lampas_model::vulkan::CoarseSampleLocation {
                                pixel_x: location.pixel_x,
                                pixel_y: location.pixel_y,
                                sample: location.sample,
                            })
                            .collect()
                        };
                        lampas_model::vulkan::CoarseSampleOrder {
                            shading_rate: custom.shading_rate.as_raw() as u32,
                            sample_count: custom.sample_count,
                            locations,
                        }
                    })
                    .collect()
            };
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::CoarseSampleOrder {
                    order_type: order_type.as_raw() as u32,
                    customs,
                },
            );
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
            let table = if table.is_null() || count == 0 {
                Vec::new()
            } else {
                unsafe { std::slice::from_raw_parts(table, count as usize) }.to_vec()
            };
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::CoverageModulationTable(table),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::CoverageModulationMode(mode.as_raw() as u32),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::CoverageModulationTableEnable(enable != 0),
            );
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
            record_dynamic(
                entry,
                lampas_model::vulkan::DynamicState::CoverageReductionMode(mode.as_raw() as u32),
            );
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
            if !state::tables().capturing() {
                return;
            }
            crate::frame::record_command(entry, Command::SetRayTracingPipelineStackSize { size });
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
            if !state::tables().capturing() {
                return;
            }
            let handles = if structures.is_null() {
                &[][..]
            } else {
                unsafe { std::slice::from_raw_parts(structures, count as usize) }
            };
            let structures = handles
                .iter()
                .map(|structure| {
                    state::object_id_of(ObjectKind::AccelerationStructure, handle_of(*structure))
                })
                .collect();
            let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
            crate::frame::record_command(
                entry,
                Command::WriteAccelerationStructuresProperties {
                    structures,
                    query_type: query_type.as_raw() as u32,
                    pool,
                    first,
                },
            );
        },
        || {},
    );
}
