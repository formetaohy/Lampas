use ash::vk::{self, Handle};
use lampas_core::ObjectId;
use lampas_image::ClearValue;
use lampas_model::vulkan::{Object, SubresourceRange};

use crate::state::{self, RecordingState, RecordingUpdate, tables};

pub mod descriptor;
pub mod draw;
pub mod dynamic;
pub mod marker;
pub mod render;
pub mod rt;
pub mod sync;
pub mod transfer;

pub fn subresource_range(range: &vk::ImageSubresourceRange) -> SubresourceRange {
    SubresourceRange {
        aspect: range.aspect_mask.as_raw(),
        base_mip_level: range.base_mip_level,
        level_count: range.level_count,
        base_array_layer: range.base_array_layer,
        layer_count: range.layer_count,
    }
}

pub fn subresource_layers(
    layers: &vk::ImageSubresourceLayers,
) -> lampas_model::vulkan::SubresourceLayers {
    lampas_model::vulkan::SubresourceLayers {
        aspect: layers.aspect_mask.as_raw(),
        mip_level: layers.mip_level,
        base_array_layer: layers.base_array_layer,
        layer_count: layers.layer_count,
    }
}

pub fn handle_of<H: Handle>(handle: H) -> usize {
    handle.as_raw() as usize
}

pub fn emit_command(
    entry: &crate::state::RecordingEntry,
    write: impl FnOnce(&mut RecordingState, &mut lampas_core::binary::Writer),
) {
    if !tables().capturing() {
        return;
    }
    crate::clock::prime_flush_guard();
    let clock = crate::clock::RecordClock::begin();
    let Some(entry) = entry else {
        crate::state::warning_now(
            "capture recorded a command on an unrecorded command buffer".to_owned(),
        );
        clock.charge();
        return;
    };
    let mut buffer = crate::state::lock_recording(entry);
    if buffer.submitted {
        drop(buffer);
        crate::state::warning_now(
            "capture recorded a command on a command buffer that was already submitted".to_owned(),
        );
        clock.charge();
        return;
    }
    buffer.emit(write);
    drop(buffer);
    clock.charge();
}

pub fn stencil_range(range: &SubresourceRange) -> SubresourceRange {
    SubresourceRange {
        aspect: lampas_model::vulkan::layout::ASPECT_STENCIL,
        ..*range
    }
}

pub fn view_range_shared(view: ObjectId) -> Option<(ObjectId, SubresourceRange)> {
    let pending = tables().pending_read();
    match pending.get(&view).map(|entry| &entry.object) {
        Some(Object::ImageView(image_view)) => Some((
            image_view.image,
            SubresourceRange {
                aspect: image_view.aspects,
                base_mip_level: image_view.base_mip_level,
                level_count: image_view.level_count,
                base_array_layer: image_view.base_array_layer,
                layer_count: image_view.layer_count,
            },
        )),
        _ => None,
    }
}

pub fn framebuffer_views_shared(framebuffer: ObjectId, attachments: &[ObjectId]) -> Vec<ObjectId> {
    if attachments.is_empty() {
        let pending = tables().pending_read();
        return match pending.get(&framebuffer).map(|entry| &entry.object) {
            Some(Object::Framebuffer(framebuffer)) => framebuffer.attachments.clone(),
            _ => Vec::new(),
        };
    }
    attachments.to_vec()
}

pub fn image_of_view_shared(view: ObjectId) -> Option<ObjectId> {
    match tables().resources_read().get(&view) {
        Some(crate::state::ResourceEntry::View { image }) => Some(*image),
        _ => None,
    }
}

pub fn buffer_of_view_shared(view: ObjectId) -> Option<ObjectId> {
    match tables().resources_read().get(&view) {
        Some(crate::state::ResourceEntry::BufferView { buffer }) => Some(*buffer),
        _ => None,
    }
}

pub fn note_attachment_resources(
    state: &mut RecordingState,
    attachment: &lampas_model::vulkan::Attachment,
) {
    if let Some(image) = image_of_view_shared(attachment.view) {
        state.use_resource(image);
    }
    if let Some(resolve) = attachment.resolve_view
        && let Some(image) = image_of_view_shared(resolve)
    {
        state.use_resource(image);
    }
}

pub fn note_binding_resources(
    state: &mut RecordingState,
    bindings: &[lampas_model::vulkan::DescriptorBindingContent],
) {
    for binding in bindings {
        match &binding.content {
            lampas_model::vulkan::DescriptorContent::Buffer { buffer, .. } => {
                state.use_resource(*buffer);
            }
            lampas_model::vulkan::DescriptorContent::Image { view, .. } => {
                if let Some(image) = image_of_view_shared(*view) {
                    state.use_resource(image);
                }
            }
            lampas_model::vulkan::DescriptorContent::TexelBuffer { view } => {
                if let Some(buffer) = buffer_of_view_shared(*view) {
                    state.use_resource(buffer);
                }
            }
            lampas_model::vulkan::DescriptorContent::TexelBufferRange { buffer, .. } => {
                state.use_resource(*buffer);
            }
            lampas_model::vulkan::DescriptorContent::AccelerationStructure {
                acceleration_structure,
            } => {
                state.use_resource(*acceleration_structure);
            }
            lampas_model::vulkan::DescriptorContent::InlineUniform { .. }
            | lampas_model::vulkan::DescriptorContent::Unused => {}
        }
    }
}

pub fn note_layout_transfer(
    state: &mut RecordingState,
    resource: Option<ObjectId>,
    source: u32,
    destination: u32,
) {
    let destination = (destination != vk::QUEUE_FAMILY_IGNORED).then_some(destination);
    let source = (source != vk::QUEUE_FAMILY_IGNORED).then_some(source);
    if destination.is_none() && source.is_none() {
        return;
    }
    let Some(resource) = resource.filter(|resource| !resource.is_none()) else {
        return;
    };
    state.updates.push(RecordingUpdate::Transfer {
        resource,
        source,
        destination,
    });
}

pub fn note_query(
    state: &mut RecordingState,
    pool: ObjectId,
    indices: impl IntoIterator<Item = u32>,
) {
    if pool.is_none() {
        return;
    }
    state.queries.entry(pool).or_default().extend(indices);
}

pub fn reset_queries(state: &mut RecordingState, pool: ObjectId, first: u32, count: u32) {
    if !pool.is_none()
        && let Some(indices) = state.queries.get_mut(&pool)
    {
        let end = first.saturating_add(count);
        indices.retain(|index| *index < first || *index >= end);
    }
}

pub fn view_pixel_format(view: ObjectId) -> Option<lampas_image::PixelFormat> {
    if let Some(Object::ImageView(image_view)) = state::object_clone_of(view) {
        return lampas_image::PixelFormat::from_vulkan_raw(image_view.format);
    }
    state::pixel_format_of_view(view)
}

pub fn typed_color_clear(
    format: Option<lampas_image::PixelFormat>,
    value: &vk::ClearColorValue,
) -> ClearValue {
    match format.and_then(lampas_image::PixelFormat::numeric_class) {
        Some(lampas_image::NumericClass::Uint) => ClearValue::Uint(unsafe { value.uint32 }),
        Some(lampas_image::NumericClass::Sint) => ClearValue::Sint(unsafe { value.int32 }),
        Some(lampas_image::NumericClass::Float) | None => {
            ClearValue::Float(unsafe { value.float32 })
        }
    }
}

pub fn collect_storage_targets(
    bindings: &[lampas_model::vulkan::DescriptorBindingContent],
    targets: &mut std::collections::BTreeSet<ObjectId>,
) {
    use lampas_model::vulkan::{DescriptorContent, DescriptorKind};
    for binding in bindings {
        let writable = matches!(
            binding.descriptor_type,
            DescriptorKind::StorageImage
                | DescriptorKind::StorageTexelBuffer
                | DescriptorKind::StorageBuffer
                | DescriptorKind::StorageBufferDynamic
        );
        if !writable {
            continue;
        }
        match &binding.content {
            DescriptorContent::Buffer { buffer, .. } => {
                targets.insert(*buffer);
            }
            DescriptorContent::Image { view, .. } => {
                if let Some(image) = image_of_view_shared(*view) {
                    targets.insert(image);
                }
            }
            DescriptorContent::TexelBuffer { view } => {
                if let Some(buffer) = buffer_of_view_shared(*view) {
                    targets.insert(buffer);
                }
            }
            DescriptorContent::TexelBufferRange { buffer, .. } => {
                targets.insert(*buffer);
            }
            _ => {}
        }
    }
}

pub fn collect_binding_resources(
    bindings: &[lampas_model::vulkan::DescriptorBindingContent],
    used: &mut Vec<ObjectId>,
) {
    for binding in bindings {
        match &binding.content {
            lampas_model::vulkan::DescriptorContent::Buffer { buffer, .. } => {
                used.push(*buffer);
            }
            lampas_model::vulkan::DescriptorContent::Image { view, .. } => {
                if let Some(image) = image_of_view_shared(*view) {
                    used.push(image);
                }
            }
            lampas_model::vulkan::DescriptorContent::TexelBuffer { view } => {
                if let Some(buffer) = buffer_of_view_shared(*view) {
                    used.push(buffer);
                }
            }
            lampas_model::vulkan::DescriptorContent::TexelBufferRange { buffer, .. } => {
                used.push(*buffer);
            }
            lampas_model::vulkan::DescriptorContent::AccelerationStructure {
                acceleration_structure,
            } => {
                used.push(*acceleration_structure);
            }
            lampas_model::vulkan::DescriptorContent::InlineUniform { .. }
            | lampas_model::vulkan::DescriptorContent::Unused => {}
        }
    }
}

pub fn note_geometry_resources(
    state: &mut RecordingState,
    geometry: &lampas_model::vulkan::BuildGeometry,
) {
    match geometry {
        lampas_model::vulkan::BuildGeometry::Triangles {
            vertex,
            index,
            transform,
            ..
        } => {
            for slice in [Some(*vertex), *index, *transform].into_iter().flatten() {
                if !slice.buffer.is_none() {
                    state.use_resource(slice.buffer);
                }
            }
        }
        lampas_model::vulkan::BuildGeometry::Aabbs { aabbs, .. } => {
            if !aabbs.buffer.is_none() {
                state.use_resource(aabbs.buffer);
            }
        }
        lampas_model::vulkan::BuildGeometry::Instances { instances, .. } => {
            if !instances.buffer.is_none() {
                state.use_resource(instances.buffer);
            }
        }
    }
}
