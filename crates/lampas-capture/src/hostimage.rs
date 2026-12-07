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
fn region_bytes(
    format: lampas_image::PixelFormat,
    row_length: u32,
    image_height: u32,
    extent: [u32; 3],
) -> Option<u64> {
    let aspect = lampas_image::ImageAspect::Color;
    let block_bytes = format.aspect_bytes(aspect)?;
    let element = block_bytes as u64;
    let row_pixels = if row_length == 0 {
        extent[0]
    } else {
        row_length
    };
    let rows = if image_height == 0 {
        extent[1].max(1)
    } else {
        image_height
    };
    let row_bytes = (row_pixels as u64).checked_mul(element)?;
    row_bytes
        .checked_mul(rows as u64)?
        .checked_mul(extent[2].max(1) as u64)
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
        op: HostImageOp::Transition(modelled),
    });
    result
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
    let result = unsafe { call(device, info) };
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
        let Some(bytes) = region_bytes(
            format,
            region.memory_row_length,
            region.memory_image_height,
            extent,
        ) else {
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
    let result = unsafe { call(device, info) };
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
        op: HostImageOp::Copy(modelled),
    });
    result
}
