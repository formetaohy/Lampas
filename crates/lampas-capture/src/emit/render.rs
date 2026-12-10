use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_image::ClearValue;
use lampas_model::codec::put_clear;
use lampas_model::vulkan::command::{
    put_attachment, put_object, put_optional_attachment, put_optional_rate,
    put_optional_shading_rate, put_pass_locations, put_rect, tag,
};
use lampas_model::vulkan::{Attachment, Object, PassSampleLocations, Rect, SampleLocation};

use crate::emit::{
    emit_command, framebuffer_views_shared, handle_of, stencil_range, view_range_shared,
};
use crate::state::{self, ColorState, RecordingState, RecordingUpdate, tables};

pub fn rect(offset: [i32; 2], extent: [u32; 2]) -> Rect {
    Rect { offset, extent }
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

fn view_pixel_format(view: ObjectId) -> Option<lampas_image::PixelFormat> {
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

pub fn attachment(info: &vk::RenderingAttachmentInfo<'_>, depth_stencil: bool) -> Attachment {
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

fn note_rendering_attachment(state: &mut RecordingState, attachment: &Attachment) {
    let written = attachment.store_op == vk::AttachmentStoreOp::STORE.as_raw() as u32
        || attachment.store_op == vk::AttachmentStoreOp::NONE.as_raw() as u32
        || attachment.load_op == vk::AttachmentLoadOp::CLEAR.as_raw() as u32;
    if written {
        if let Some((image, range)) = view_range_shared(attachment.view) {
            state
                .transfer_writes
                .push(crate::state::WriteNote::image(image, range));
        }
        if let Some(resolve) = attachment.resolve_view
            && let Some((image, range)) = view_range_shared(resolve)
        {
            state
                .transfer_writes
                .push(crate::state::WriteNote::image(image, range));
        }
    }
    if let Some((image, range)) = view_range_shared(attachment.view) {
        state.updates.push(RecordingUpdate::Layout {
            image,
            range,
            layout: attachment.layout,
        });
    }
    if let Some(resolve) = attachment.resolve_view
        && let Some((image, range)) = view_range_shared(resolve)
    {
        let layout = if attachment.resolve_layout != 0 {
            attachment.resolve_layout
        } else {
            attachment.layout
        };
        state.updates.push(RecordingUpdate::Layout {
            image,
            range,
            layout,
        });
    }
}

pub fn begin_rendering(entry: &crate::state::RecordingEntry, info: &vk::RenderingInfo<'_>) {
    if !tables().capturing() {
        return;
    }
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
    let flags = info.flags.as_raw();
    let layer_count = info.layer_count;
    let view_mask = info.view_mask;
    let area = rect(
        [info.render_area.offset.x, info.render_area.offset.y],
        [
            info.render_area.extent.width,
            info.render_area.extent.height,
        ],
    );
    let colors: &[vk::RenderingAttachmentInfo<'_>] = if info.p_color_attachments.is_null() {
        &[]
    } else {
        unsafe {
            std::slice::from_raw_parts(
                info.p_color_attachments,
                info.color_attachment_count as usize,
            )
        }
    };
    let depth = unsafe { info.p_depth_attachment.as_ref() };
    let stencil = unsafe { info.p_stencil_attachment.as_ref() };
    emit_command(entry, |state, writer| {
        writer.u8(tag::BEGIN_RENDERING);
        writer.u32(flags);
        writer.u32(layer_count);
        put_rect(writer, &area);
        writer.u32(view_mask);
        writer.count(colors.len()).expect("lampas color count fits");
        let mut color_views = Vec::with_capacity(colors.len());
        for color in colors {
            let attachment = attachment(color, false);
            put_attachment(writer, &attachment);
            note_rendering_attachment(state, &attachment);
            if let Some(image) = crate::emit::image_of_view_shared(attachment.view) {
                state.use_resource(image);
            }
            if let Some(resolve) = attachment.resolve_view
                && let Some(image) = crate::emit::image_of_view_shared(resolve)
            {
                state.use_resource(image);
            }
            color_views.push(attachment.view);
        }
        let depth_attachment = depth.map(|info| attachment(info, true));
        put_optional_attachment(writer, &depth_attachment);
        if let Some(attachment) = &depth_attachment {
            note_rendering_attachment(state, attachment);
            crate::emit::note_attachment_resources(state, attachment);
        }
        let stencil_attachment = stencil.map(|info| attachment(info, true));
        put_optional_attachment(writer, &stencil_attachment);
        if let Some(attachment) = &stencil_attachment {
            note_rendering_attachment(state, attachment);
            crate::emit::note_attachment_resources(state, attachment);
        }
        put_optional_shading_rate(writer, &shading_rate);
        if let Some(rate) = &shading_rate
            && let Some(image) = crate::emit::image_of_view_shared(rate.view)
        {
            state.use_resource(image);
        }
        put_optional_rate(writer, &density_map);
        if let Some(rate) = &density_map
            && let Some(image) = crate::emit::image_of_view_shared(rate.view)
        {
            state.use_resource(image);
        }
        state.colors = ColorState::Views(color_views);
    });
}

pub fn end_rendering(entry: &crate::state::RecordingEntry) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::END_RENDERING);
        state.colors = ColorState::Absent;
    });
}

fn sample_location_chain(
    next: *const std::ffi::c_void,
) -> Vec<(u32, u32, [u32; 2], Vec<SampleLocation>)> {
    let Some(pointer) = (unsafe {
        crate::ffi::chain_find::<vk::RenderPassSampleLocationsBeginInfoEXT<'_>>(
            next,
            vk::StructureType::RENDER_PASS_SAMPLE_LOCATIONS_BEGIN_INFO_EXT.as_raw(),
        )
    }) else {
        return Vec::new();
    };
    let info = unsafe { &*pointer };
    if info.p_post_subpass_sample_locations.is_null() {
        return Vec::new();
    }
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
            .map(|location| SampleLocation {
                x: location.x,
                y: location.y,
            })
            .collect()
        };
        (
            subpass.subpass_index,
            subpass
                .sample_locations_info
                .sample_locations_per_pixel
                .as_raw(),
            [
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
        )
    })
    .collect()
}

fn written_attachment_indices(render_pass: ObjectId) -> Option<std::collections::BTreeSet<u32>> {
    let pass = state::render_pass_of(render_pass)?;
    if pass.subpasses.is_empty() {
        return None;
    }
    let unused = vk::ATTACHMENT_UNUSED;
    let load_op_clear = vk::AttachmentLoadOp::CLEAR.as_raw() as u32;
    let mut written = std::collections::BTreeSet::new();
    for (index, attachment) in pass.attachments.iter().enumerate() {
        if attachment.load_op == load_op_clear || attachment.stencil_load_op == load_op_clear {
            written.insert(index as u32);
        }
    }
    for subpass in &pass.subpasses {
        for reference in &subpass.colors {
            if reference.attachment != unused {
                written.insert(reference.attachment);
            }
        }
        for reference in &subpass.resolves {
            if reference.attachment != unused {
                written.insert(reference.attachment);
            }
        }
        if let Some(reference) = subpass.depth_stencil
            && reference.attachment != unused
        {
            written.insert(reference.attachment);
        }
        if let Some(resolve) = subpass.depth_stencil_resolve
            && resolve.reference.attachment != unused
        {
            written.insert(resolve.reference.attachment);
        }
    }
    Some(written)
}

fn attachment_chain(next: *const std::ffi::c_void) -> Vec<ObjectId> {
    let Some(pointer) = (unsafe {
        crate::ffi::chain_find::<vk::RenderPassAttachmentBeginInfo<'_>>(
            next,
            vk::StructureType::RENDER_PASS_ATTACHMENT_BEGIN_INFO.as_raw(),
        )
    }) else {
        return Vec::new();
    };
    let info = unsafe { &*pointer };
    if info.p_attachments.is_null() {
        return Vec::new();
    }
    unsafe { std::slice::from_raw_parts(info.p_attachments, info.attachment_count as usize) }
        .iter()
        .map(|view| state::object_id_of(ObjectKind::ImageView, handle_of(*view)))
        .collect()
}

pub fn begin_render_pass(
    entry: &crate::state::RecordingEntry,
    info: &vk::RenderPassBeginInfo<'_>,
    contents: vk::SubpassContents,
) {
    if !tables().capturing() {
        return;
    }
    let framebuffer = state::object_id_of(ObjectKind::Framebuffer, handle_of(info.framebuffer));
    let render_pass = state::object_id_of(ObjectKind::RenderPass, handle_of(info.render_pass));
    let area = rect(
        [info.render_area.offset.x, info.render_area.offset.y],
        [
            info.render_area.extent.width,
            info.render_area.extent.height,
        ],
    );
    let subpass_contents = contents.as_raw() as u32;
    let clear_values: &[vk::ClearValue] = if info.p_clear_values.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(info.p_clear_values, info.clear_value_count as usize) }
    };
    let attachments = attachment_chain(info.p_next);
    let sample_locations = sample_location_chain(info.p_next);
    emit_command(entry, |state, writer| {
        writer.u8(tag::BEGIN_RENDER_PASS);
        put_object(writer, framebuffer);
        put_object(writer, render_pass);
        put_rect(writer, &area);
        writer.u32(subpass_contents);
        writer
            .count(clear_values.len())
            .expect("lampas clear count fits");
        for (index, value) in clear_values.iter().enumerate() {
            put_clear(
                writer,
                state::render_pass_clear(render_pass, index as u32, value),
            );
        }
        writer
            .count(attachments.len())
            .expect("lampas attachment count fits");
        for view in &attachments {
            put_object(writer, *view);
        }
        writer
            .count(sample_locations.len())
            .expect("lampas sample location count fits");
        for (subpass, samples, grid, locations) in &sample_locations {
            put_pass_locations(
                writer,
                &PassSampleLocations {
                    subpass: *subpass,

                    samples: *samples,
                    grid: *grid,
                    locations: locations.clone(),
                },
            )
            .expect("lampas pass locations fit the capture format");
        }
        let views = framebuffer_views_shared(framebuffer, &attachments);
        if views.is_empty() {
            crate::state::warning_now(format!(
                "render pass {} was begun through framebuffer {}, which carries no attachment view in the capture, so its attachments stay unreached and their content is left out",
                render_pass, framebuffer
            ));
        }
        let written_attachments = written_attachment_indices(render_pass);
        let pass_layouts = {
            let pending = tables().pending_read();
            match pending.get(&render_pass).map(|entry| &entry.object) {
                Some(Object::RenderPass(pass)) => pass
                    .attachments
                    .iter()
                    .map(|attachment| crate::state::AttachmentLayouts {
                        color: attachment.initial_layout,
                        stencil: attachment.stencil_initial_layout,
                    })
                    .collect::<Vec<crate::state::AttachmentLayouts>>(),
                _ => Vec::new(),
            }
        };
        for (index, view) in views.iter().enumerate() {
            let Some(initial) = pass_layouts.get(index).copied() else {
                continue;
            };
            if let Some((image, range)) = view_range_shared(*view) {
                state.updates.push(RecordingUpdate::Layout {
                    image,
                    range,
                    layout: initial.color,
                });
                if let Some(stencil) = initial.stencil {
                    state.updates.push(RecordingUpdate::Layout {
                        image,
                        range: stencil_range(&range),
                        layout: stencil,
                    });
                }
            }
        }
        for (index, view) in views.iter().enumerate() {
            let written = written_attachments
                .as_ref()
                .map(|set| set.contains(&(index as u32)))
                .unwrap_or(true);
            if let Some((image, range)) = view_range_shared(*view) {
                state.use_resource(image);
                if written {
                    state
                        .transfer_writes
                        .push(crate::state::WriteNote::image(image, range));
                }
            } else if let Some(image) = crate::emit::image_of_view_shared(*view) {
                state.use_resource(image);
                if written {
                    state
                        .transfer_writes
                        .push(crate::state::WriteNote::whole_image(image));
                }
            }
        }
        state
            .passes
            .push((framebuffer, render_pass, attachments.clone()));
        state.colors = ColorState::RenderPass {
            render_pass,
            subpass: 0,
        };
    });
}

pub fn clear_attachments(
    entry: &crate::state::RecordingEntry,
    command_buffer: vk::CommandBuffer,
    attachment_count: u32,
    attachments: *const vk::ClearAttachment,
    rect_count: u32,
    rects: *const vk::ClearRect,
) {
    if !tables().capturing() {
        return;
    }
    let sources: &[vk::ClearAttachment] = if attachments.is_null() || attachment_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(attachments, attachment_count as usize) }
    };
    let formats = if sources.is_empty() {
        Vec::new()
    } else {
        color_attachment_formats(command_buffer)
    };
    let rectangles: &[vk::ClearRect] = if rects.is_null() || rect_count == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(rects, rect_count as usize) }
    };
    emit_command(entry, |state, writer| {
        if let ColorState::Views(views) = &state.colors {
            for view in views {
                if let Some((image, range)) = view_range_shared(*view) {
                    state
                        .transfer_writes
                        .push(crate::state::WriteNote::image(image, range));
                }
            }
        }
        writer.u8(tag::CLEAR_ATTACHMENTS);
        writer
            .count(sources.len())
            .expect("lampas attachment count fits the capture format");
        for attachment in sources {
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
                crate::state::warning_now(format!(
                    "vkCmdClearAttachments cleared color attachment {} but lampas does not know its format, so the clear value was recorded as float",
                    attachment.color_attachment
                ));
            }
            writer.u32(attachment.aspect_mask.as_raw());
            writer.u32(attachment.color_attachment);
            if depth_stencil {
                let value = unsafe { attachment.clear_value.depth_stencil };
                lampas_model::codec::put_clear(
                    writer,
                    lampas_image::ClearValue::DepthStencil {
                        depth: value.depth,
                        stencil: value.stencil,
                    },
                );
            } else {
                let color = unsafe { attachment.clear_value.color };
                lampas_model::codec::put_clear(
                    writer,
                    crate::emit::typed_color_clear(format, &color),
                );
            }
        }
        writer
            .count(rectangles.len())
            .expect("lampas rect count fits the capture format");
        for clear in rectangles {
            lampas_model::vulkan::command::put_rect(
                writer,
                &lampas_model::vulkan::Rect {
                    offset: [clear.rect.offset.x, clear.rect.offset.y],
                    extent: [clear.rect.extent.width, clear.rect.extent.height],
                },
            );
            writer.u32(clear.base_array_layer);
            writer.u32(clear.layer_count);
        }
    });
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
        state::lock_recording(entry).state.colors.clone()
    };
    match colors {
        ColorState::Absent => ColorAttachmentSource::Absent,
        ColorState::Views(views) => ColorAttachmentSource::Views(views),
        ColorState::RenderPass {
            render_pass,
            subpass,
        } => ColorAttachmentSource::RenderPass {
            render_pass,
            subpass,
        },
        ColorState::InheritedFormats(formats) => ColorAttachmentSource::InheritedFormats(formats),
    }
}

enum ColorAttachmentSource {
    Absent,
    Views(Vec<ObjectId>),
    RenderPass { render_pass: ObjectId, subpass: u32 },
    InheritedFormats(Vec<u32>),
}

fn render_pass_color_formats(
    render_pass: ObjectId,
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
        ColorAttachmentSource::Views(views) => views
            .iter()
            .map(|view| crate::emit::view_pixel_format(*view))
            .collect(),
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

pub fn next_subpass(entry: &crate::state::RecordingEntry, contents: vk::SubpassContents) {
    if !tables().capturing() {
        return;
    }
    let contents = contents.as_raw() as u32;
    emit_command(entry, |state, writer| {
        writer.u8(tag::NEXT_SUBPASS);
        writer.u32(contents);
        if let ColorState::RenderPass { subpass, .. } = &mut state.colors {
            *subpass = subpass.saturating_add(1);
        }
    });
}

pub fn end_render_pass(entry: &crate::state::RecordingEntry) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::END_RENDER_PASS);
        state.colors = ColorState::Absent;
        if let Some((framebuffer, render_pass, attachments)) = state.passes.pop() {
            let views = framebuffer_views_shared(framebuffer, &attachments);
            let ranges: Vec<Option<(ObjectId, lampas_model::vulkan::SubresourceRange)>> =
                views.iter().map(|view| view_range_shared(*view)).collect();
            let layouts = tables()
                .render_pass_final_layouts
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get(&render_pass)
                .cloned()
                .unwrap_or_default();
            for (resolved, layout) in ranges.iter().zip(layouts.iter()) {
                if let Some((image, range)) = resolved {
                    state.updates.push(RecordingUpdate::Layout {
                        image: *image,
                        range: *range,
                        layout: layout.color,
                    });
                    if let Some(stencil) = layout.stencil {
                        state.updates.push(RecordingUpdate::Layout {
                            image: *image,
                            range: stencil_range(range),
                            layout: stencil,
                        });
                    }
                }
            }
        }
    });
}
