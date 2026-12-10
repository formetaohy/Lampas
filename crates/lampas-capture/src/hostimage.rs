use crate::state::{self, tables};
use ash::vk::{self, Handle};
use lampas_core::ObjectId;
use lampas_core::ObjectKind;
use lampas_model::vulkan::{HostImageEvent, HostImageOp, ImageCopyRegion, ImageWrite};
fn handle_of<H: Handle>(handle: H) -> usize {
    handle.as_raw() as usize
}
fn subresource_range(range: &vk::ImageSubresourceRange) -> lampas_model::vulkan::SubresourceRange {
    lampas_model::vulkan::SubresourceRange {
        aspect: range.aspect_mask.as_raw(),
        base_mip_level: range.base_mip_level,
        level_count: range.level_count,
        base_array_layer: range.base_array_layer,
        layer_count: range.layer_count,
    }
}
fn subresource_layers(
    layers: &vk::ImageSubresourceLayers,
) -> lampas_model::vulkan::SubresourceLayers {
    lampas_model::vulkan::SubresourceLayers {
        aspect: layers.aspect_mask.as_raw(),
        mip_level: layers.mip_level,
        base_array_layer: layers.base_array_layer,
        layer_count: layers.layer_count,
    }
}
fn format_of(image: ObjectId) -> Option<lampas_image::PixelFormat> {
    match tables().resources_read().get(&image) {
        Some(crate::state::ResourceEntry::Image { pixel_format, .. }) => *pixel_format,
        _ => None,
    }
}
fn host_region_extent(region: &vk::ImageToMemoryCopyEXT<'_>) -> [u32; 3] {
    [
        region.image_extent.width,
        region.image_extent.height,
        region.image_extent.depth,
    ]
}
fn copy_destination_range(
    layers: &vk::ImageSubresourceLayers,
) -> lampas_model::vulkan::SubresourceRange {
    lampas_model::vulkan::SubresourceRange {
        aspect: layers.aspect_mask.as_raw(),
        base_mip_level: layers.mip_level,
        level_count: 1,
        base_array_layer: layers.base_array_layer,
        layer_count: layers.layer_count,
    }
}
fn aspect_of(mask: u32) -> Option<lampas_image::ImageAspect> {
    let flag =
        |aspect: lampas_image::ImageAspect| lampas_model::vulkan::layout::aspect_flag(aspect);
    [
        lampas_image::ImageAspect::Color,
        lampas_image::ImageAspect::Depth,
        lampas_image::ImageAspect::Stencil,
        lampas_image::ImageAspect::Plane0,
        lampas_image::ImageAspect::Plane1,
        lampas_image::ImageAspect::Plane2,
    ]
    .into_iter()
    .find(|aspect| mask & flag(*aspect) != 0)
}

fn region_bytes(
    format: lampas_image::PixelFormat,
    aspect: lampas_image::ImageAspect,
    row_length: u32,
    image_height: u32,
    extent: [u32; 3],
    layer_count: u32,
) -> Option<u64> {
    let layout = format.aspect_layout(aspect)?;
    let block = format.block();
    let (block_width, block_height) =
        if aspect == lampas_image::ImageAspect::Color && format.is_compressed() {
            (block.width.max(1), block.height.max(1))
        } else {
            (1, 1)
        };
    let row_elements = if row_length == 0 {
        extent[0]
    } else {
        row_length
    };
    let rows = if image_height == 0 {
        extent[1]
    } else {
        image_height
    };
    let block_rows = rows.div_ceil(block_height).max(1);
    let content_columns = extent[0].div_ceil(block_width).max(1);
    let row_bytes = u64::from(row_elements.div_ceil(block_width).max(1))
        .checked_mul(u64::from(layout.element_bytes))?;
    let last_row_bytes = u64::from(content_columns).checked_mul(u64::from(layout.element_bytes))?;
    let slice_bytes = row_bytes
        .checked_mul(u64::from(block_rows.saturating_sub(1)))?
        .checked_add(last_row_bytes)?;
    slice_bytes
        .checked_mul(u64::from(extent[2].max(1)))?
        .checked_mul(u64::from(layer_count.max(1)))
}
pub unsafe extern "system" fn transition_image_layout(
    device: vk::Device,
    count: u32,
    transitions: *const vk::HostImageLayoutTransitionInfoEXT<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(call) = next.transition_image_layout else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { call(device, count, transitions) };
    if result != vk::Result::SUCCESS || transitions.is_null() || count == 0 {
        return result;
    }
    if !tables().capturing() {
        return result;
    }
    let entries = unsafe { std::slice::from_raw_parts(transitions, count as usize) };
    let mut modelled = Vec::with_capacity(entries.len());
    for entry in entries {
        let image = state::object_id_of(ObjectKind::Image, handle_of(entry.image));
        if image.is_none() {
            continue;
        }
        modelled.push(lampas_model::vulkan::HostLayoutTransition {
            image,
            old_layout: entry.old_layout.as_raw() as u32,
            new_layout: entry.new_layout.as_raw() as u32,
            range: subresource_range(&entry.subresource_range),
        });
    }
    if modelled.is_empty() {
        return result;
    }
    for transition in &modelled {
        state::set_image_layouts_shared(transition.image, &transition.range, transition.new_layout);
    }
    state::record_host_image(HostImageEvent {
        sequence: 0,
        frame_index: 0,
        op: HostImageOp::Transition(modelled),
    });
    result
}
fn note_memory_upload(info: &vk::CopyMemoryToImageInfoEXT<'_>) {
    let image = state::object_id_of(ObjectKind::Image, handle_of(info.dst_image));
    if image.is_none() || info.p_regions.is_null() || info.region_count == 0 {
        return;
    }
    let regions = unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) };
    for region in regions {
        if region.p_host_pointer.is_null() {
            continue;
        }
        crate::dirty::note_image_write(image, &copy_destination_range(&region.image_subresource));
    }
}

fn note_image_copy(info: &vk::CopyImageToImageInfoEXT<'_>) {
    let destination = state::object_id_of(ObjectKind::Image, handle_of(info.dst_image));
    if destination.is_none() || info.p_regions.is_null() || info.region_count == 0 {
        return;
    }
    let regions = unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) };
    for region in regions {
        crate::dirty::note_image_write(
            destination,
            &copy_destination_range(&region.dst_subresource),
        );
    }
}

pub unsafe extern "system" fn copy_memory_to_image(
    device: vk::Device,
    info: *const vk::CopyMemoryToImageInfoEXT<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(call) = next.copy_memory_to_image else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let capturing = !info.is_null() && tables().capturing();
    let result = if capturing {
        let _order = crate::order::submission_order();
        note_memory_upload(unsafe { &*info });
        unsafe { call(device, info) }
    } else {
        unsafe { call(device, info) }
    };
    if result != vk::Result::SUCCESS || info.is_null() {
        return result;
    }
    if !tables().capturing() {
        return result;
    }
    let copy = unsafe { &*info };
    let image = state::object_id_of(ObjectKind::Image, handle_of(copy.dst_image));
    if image.is_none() {
        return result;
    }
    let Some(format) = format_of(image) else {
        return result;
    };
    if copy.p_regions.is_null() || copy.region_count == 0 {
        return result;
    }
    let regions = unsafe { std::slice::from_raw_parts(copy.p_regions, copy.region_count as usize) };
    let mut writes = Vec::with_capacity(regions.len());
    for region in regions {
        if region.p_host_pointer.is_null() {
            continue;
        }
        let extent = [
            region.image_extent.width,
            region.image_extent.height,
            region.image_extent.depth,
        ];
        let Some(aspect) = aspect_of(region.image_subresource.aspect_mask.as_raw()) else {
            state::warning_now(format!(
                "host image copy into image #{image} uses an aspect lampas cannot model, so that region was not captured"
            ));
            continue;
        };
        let Some(bytes) = region_bytes(
            format,
            aspect,
            region.memory_row_length,
            region.memory_image_height,
            extent,
            region.image_subresource.layer_count,
        ) else {
            state::warning_now(format!(
                "host image copy into image #{image} covers an aspect its format does not carry, so that region was not captured"
            ));
            continue;
        };
        let Ok(length) = usize::try_from(bytes) else {
            continue;
        };
        let data =
            unsafe { std::slice::from_raw_parts(region.p_host_pointer.cast::<u8>(), length) }
                .to_vec();
        writes.push(ImageWrite {
            image,
            layout: copy.dst_image_layout.as_raw() as u32,
            row_length: region.memory_row_length,
            image_height: region.memory_image_height,
            subresource: subresource_layers(&region.image_subresource),
            offset: [
                region.image_offset.x,
                region.image_offset.y,
                region.image_offset.z,
            ],
            extent,
            data,
        });
    }
    if writes.is_empty() {
        return result;
    }
    state::record_host_image(HostImageEvent {
        sequence: 0,
        frame_index: 0,
        op: HostImageOp::Upload(writes),
    });
    result
}
pub unsafe extern "system" fn copy_image_to_memory(
    device: vk::Device,
    info: *const vk::CopyImageToMemoryInfoEXT<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(call) = next.copy_image_to_memory else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let result = unsafe { call(device, info) };
    if result != vk::Result::SUCCESS || info.is_null() {
        return result;
    }
    if !tables().capturing() {
        return result;
    }
    let copy = unsafe { &*info };
    let image = state::object_id_of(ObjectKind::Image, handle_of(copy.src_image));
    if image.is_none() {
        return result;
    }
    if copy.p_regions.is_null() || copy.region_count == 0 {
        return result;
    }
    let regions = unsafe { std::slice::from_raw_parts(copy.p_regions, copy.region_count as usize) };
    let ranges: Vec<lampas_model::vulkan::host::DownloadRange> = regions
        .iter()
        .filter(|region| !region.p_host_pointer.is_null())
        .map(|region| lampas_model::vulkan::host::DownloadRange {
            image,
            layout: copy.src_image_layout.as_raw() as u32,
            subresource: subresource_layers(&region.image_subresource),
            offset: [
                region.image_offset.x,
                region.image_offset.y,
                region.image_offset.z,
            ],
            extent: host_region_extent(region),
        })
        .collect();
    if ranges.is_empty() {
        return result;
    }
    state::record_host_image(HostImageEvent {
        sequence: 0,
        frame_index: 0,
        op: HostImageOp::Download(ranges),
    });
    result
}
pub unsafe extern "system" fn copy_image_to_image(
    device: vk::Device,
    info: *const vk::CopyImageToImageInfoEXT<'_>,
) -> vk::Result {
    let Some(next) = state::device_next(device) else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    let Some(call) = next.copy_image_to_image else {
        return vk::Result::ERROR_EXTENSION_NOT_PRESENT;
    };
    let capturing = !info.is_null() && tables().capturing();
    let result = if capturing {
        let _order = crate::order::submission_order();
        note_image_copy(unsafe { &*info });
        unsafe { call(device, info) }
    } else {
        unsafe { call(device, info) }
    };
    if result != vk::Result::SUCCESS || info.is_null() {
        return result;
    }
    if !tables().capturing() {
        return result;
    }
    let copy = unsafe { &*info };
    let source = state::object_id_of(ObjectKind::Image, handle_of(copy.src_image));
    let destination = state::object_id_of(ObjectKind::Image, handle_of(copy.dst_image));
    if source.is_none() || destination.is_none() {
        return result;
    }
    if copy.p_regions.is_null() || copy.region_count == 0 {
        return result;
    }
    let regions = unsafe { std::slice::from_raw_parts(copy.p_regions, copy.region_count as usize) };
    let modelled: Vec<ImageCopyRegion> = regions
        .iter()
        .map(|region| ImageCopyRegion {
            source,
            destination,
            source_layout: copy.src_image_layout.as_raw() as u32,
            destination_layout: copy.dst_image_layout.as_raw() as u32,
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
        .collect();
    if modelled.is_empty() {
        return result;
    }
    state::record_host_image(HostImageEvent {
        sequence: 0,
        frame_index: 0,
        op: HostImageOp::Copy(modelled),
    });
    result
}
