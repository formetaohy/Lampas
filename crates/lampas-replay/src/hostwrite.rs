use ash::vk;
use lampas_core::ObjectId;
use lampas_model::vulkan::{SubresourceLayers, SubresourceMemory};

use crate::error::Error;

pub struct ImageFootprint<'a> {
    pub object: &'a lampas_model::vulkan::Image,
    pub memory: &'a lampas_model::vulkan::LinearImageMemory,
    pub format: lampas_image::PixelFormat,
}

pub struct Region {
    pub layers: SubresourceLayers,
    pub offset: [i32; 3],
    pub extent: [u32; 3],
    pub data_offset: u64,
}

fn aspect_of(flag: u32) -> Option<lampas_image::ImageAspect> {
    [
        lampas_image::ImageAspect::Color,
        lampas_image::ImageAspect::Depth,
        lampas_image::ImageAspect::Stencil,
        lampas_image::ImageAspect::Plane0,
        lampas_image::ImageAspect::Plane1,
        lampas_image::ImageAspect::Plane2,
    ]
    .into_iter()
    .find(|aspect| flag & lampas_model::vulkan::layout::aspect_flag(*aspect) != 0)
}

pub fn decompose(
    footprint: &ImageFootprint<'_>,
    start: u64,
    end: u64,
) -> Result<Vec<Region>, Error> {
    let mut regions = Vec::new();
    for subresource in &footprint.memory.subresources {
        decompose_subresource(footprint, subresource, start, end, &mut regions);
    }
    Ok(regions)
}

fn decompose_subresource(
    footprint: &ImageFootprint<'_>,
    subresource: &SubresourceMemory,
    start: u64,
    end: u64,
    regions: &mut Vec<Region>,
) {
    let Some(aspect) = aspect_of(subresource.aspect) else {
        return;
    };
    let Some(layout) = footprint.format.aspect_layout(aspect) else {
        return;
    };
    let geometry = layout.geometry(footprint.object.extent, subresource.mip_level);
    let unit_bytes = u64::from(layout.element_bytes);
    let compressed = aspect == lampas_image::ImageAspect::Color && footprint.format.is_compressed();
    let block = footprint.format.block();
    let (unit_width, unit_height) = if compressed {
        (block.width.max(1), block.height.max(1))
    } else {
        (1, 1)
    };
    if unit_bytes == 0 {
        return;
    }
    let row_content =
        u64::from(geometry.copy_extent[0].div_ceil(unit_width).max(1)).saturating_mul(unit_bytes);
    let block_rows = geometry.copy_extent[1].div_ceil(unit_height).max(1);
    let row_pitch = subresource.row_pitch.max(row_content);
    if row_content == 0 {
        return;
    }
    let fallback_depth_pitch = row_pitch.saturating_mul(u64::from(block_rows));
    let depth_pitch = match subresource.depth_pitch {
        0 => fallback_depth_pitch,
        pitch => pitch,
    };
    let subresource_end = subresource.offset.saturating_add(subresource.size);
    let lower = start.max(subresource.offset);
    let upper = end.min(subresource_end);
    if upper <= lower {
        return;
    }
    for slice in 0..geometry.copy_extent[2] {
        let slice_start = subresource
            .offset
            .saturating_add(u64::from(slice).saturating_mul(depth_pitch));
        for row in 0..block_rows {
            let row_start = slice_start.saturating_add(u64::from(row).saturating_mul(row_pitch));
            let row_end = row_start.saturating_add(row_content);
            let segment_start = lower.max(row_start);
            let segment_end = upper.min(row_end);
            if segment_end <= segment_start {
                continue;
            }
            let first_block = ((segment_start - row_start) / unit_bytes) as u32;
            let last_block = ((segment_end - row_start - 1) / unit_bytes) as u32;
            let blocks = last_block - first_block + 1;
            let x = first_block * unit_width;
            let width = (blocks * unit_width).min(geometry.copy_extent[0].saturating_sub(x));
            let y = row * unit_height;
            let height = unit_height.min(geometry.copy_extent[1].saturating_sub(y));
            regions.push(Region {
                layers: SubresourceLayers {
                    aspect: subresource.aspect,
                    mip_level: subresource.mip_level,
                    base_array_layer: subresource.array_layer,
                    layer_count: 1,
                },
                offset: [x as i32, y as i32, slice as i32],
                extent: [width.max(1), height.max(1), 1],
                data_offset: segment_start - start,
            });
        }
    }
}

pub fn copy_region(region: &Region, staged_offset: u64) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(staged_offset + region.data_offset)
        .buffer_row_length(0)
        .buffer_image_height(0)
        .image_subresource(
            vk::ImageSubresourceLayers::default()
                .aspect_mask(vk::ImageAspectFlags::from_raw(region.layers.aspect))
                .mip_level(region.layers.mip_level)
                .base_array_layer(region.layers.base_array_layer)
                .layer_count(region.layers.layer_count),
        )
        .image_offset(vk::Offset3D {
            x: region.offset[0],
            y: region.offset[1],
            z: region.offset[2],
        })
        .image_extent(vk::Extent3D {
            width: region.extent[0],
            height: region.extent[1],
            depth: region.extent[2],
        })
}

pub fn scope(regions: &[Region]) -> Vec<lampas_model::vulkan::SubresourceRange> {
    let mut ranges: Vec<lampas_model::vulkan::SubresourceRange> = Vec::new();
    for region in regions {
        let key = (
            region.layers.aspect,
            region.layers.mip_level,
            region.layers.base_array_layer,
        );
        if ranges.iter().any(|range| {
            range.aspect == key.0
                && range.base_mip_level == key.1
                && range.level_count == 1
                && range.base_array_layer == key.2
                && range.layer_count == 1
        }) {
            continue;
        }
        ranges.push(lampas_model::vulkan::SubresourceRange {
            aspect: key.0,
            base_mip_level: key.1,
            level_count: 1,
            base_array_layer: key.2,
            layer_count: 1,
        });
    }
    ranges
}

pub fn lookup<'a>(
    capture: &'a lampas_frame::Capture,
    image: ObjectId,
) -> Option<ImageFootprint<'a>> {
    let memory = capture.linear_image(image)?;
    let object = capture.image(image)?;
    let format = lampas_image::PixelFormat::from_vulkan_code(object.format)?;
    Some(ImageFootprint {
        object,
        memory,
        format,
    })
}
