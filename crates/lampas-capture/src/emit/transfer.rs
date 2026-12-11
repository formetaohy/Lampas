use ash::vk;
use lampas_core::{ObjectId, ObjectKind};
use lampas_image::ClearValue;
use lampas_model::codec::put_clear;
use lampas_model::vulkan::command::{
    put_buffer_copy, put_buffer_image_copy, put_buffer_slice, put_image_blit, put_image_copy,
    put_image_resolve, put_memory_copy, put_memory_image_copy, put_object, put_range, tag,
};
use lampas_model::vulkan::{
    BufferCopy, BufferImageCopy, BufferSlice, ImageBlit, ImageCopy, ImageResolve, MemoryCopy,
    MemoryImageCopy,
};

use crate::emit::{emit_command, handle_of, subresource_layers, subresource_range};
use crate::state::{self, RecordingState, tables};

pub fn copy_buffer(
    entry: &crate::state::RecordingEntry,
    source: vk::Buffer,
    destination: vk::Buffer,
    region_count: u32,
    regions: *const vk::BufferCopy,
) {
    if !tables().capturing() {
        return;
    }
    let source = state::object_id_of(ObjectKind::Buffer, handle_of(source));
    let destination = state::object_id_of(ObjectKind::Buffer, handle_of(destination));
    let regions: &[vk::BufferCopy] = if regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
    };
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_BUFFER);
        put_object(writer, source);
        put_object(writer, destination);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in regions {
            let translated = BufferCopy {
                source_offset: region.src_offset,
                destination_offset: region.dst_offset,
                size: region.size,
            };
            put_buffer_copy(writer, &translated);
            if !destination.is_none() {
                state.transfer_writes.push(crate::state::WriteNote::bytes(
                    destination,
                    translated.destination_offset,
                    translated
                        .destination_offset
                        .saturating_add(translated.size),
                ));
            }
        }
        state.use_resource(source);
        state.use_resource(destination);
    });
}

pub fn copy_buffer2(entry: &crate::state::RecordingEntry, info: &vk::CopyBufferInfo2<'_>) {
    if !tables().capturing() {
        return;
    }
    let source = state::object_id_of(ObjectKind::Buffer, handle_of(info.src_buffer));
    let destination = state::object_id_of(ObjectKind::Buffer, handle_of(info.dst_buffer));
    let regions: &[vk::BufferCopy2<'_>] = if info.p_regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) }
    };
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_BUFFER);
        put_object(writer, source);
        put_object(writer, destination);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in regions {
            let translated = BufferCopy {
                source_offset: region.src_offset,
                destination_offset: region.dst_offset,
                size: region.size,
            };
            put_buffer_copy(writer, &translated);
            if !destination.is_none() {
                state.transfer_writes.push(crate::state::WriteNote::bytes(
                    destination,
                    translated.destination_offset,
                    translated
                        .destination_offset
                        .saturating_add(translated.size),
                ));
            }
        }
        state.use_resource(source);
        state.use_resource(destination);
    });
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

fn image_copy_two(region: &vk::ImageCopy2<'_>) -> ImageCopy {
    image_copy(&vk::ImageCopy {
        src_subresource: region.src_subresource,
        src_offset: region.src_offset,
        dst_subresource: region.dst_subresource,
        dst_offset: region.dst_offset,
        extent: region.extent,
    })
}

fn note_image_copy(
    state: &mut RecordingState,
    source: ObjectId,
    destination: ObjectId,
    destination_ranges: impl IntoIterator<Item = lampas_model::vulkan::SubresourceRange>,
) {
    if !destination.is_none() {
        for range in destination_ranges {
            state
                .transfer_writes
                .push(crate::state::WriteNote::image(destination, range));
        }
    }
    state.use_resource(source);
    state.use_resource(destination);
}

fn copy_destination_range(
    layers: &vk::ImageSubresourceLayers,
) -> lampas_model::vulkan::SubresourceRange {
    let layers = subresource_layers(layers);
    lampas_model::vulkan::SubresourceRange {
        aspect: layers.aspect,
        base_mip_level: layers.mip_level,
        level_count: 1,
        base_array_layer: layers.base_array_layer,
        layer_count: layers.layer_count,
    }
}

fn copy_image_vk(
    entry: &crate::state::RecordingEntry,
    source: ObjectId,
    destination: ObjectId,
    source_layout: u32,
    destination_layout: u32,
    regions: &[vk::ImageCopy],
) {
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_IMAGE);
        put_object(writer, source);
        put_object(writer, destination);
        writer.u32(source_layout);
        writer.u32(destination_layout);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in regions {
            put_image_copy(writer, &image_copy(region));
        }
        note_image_copy(
            state,
            source,
            destination,
            regions
                .iter()
                .map(|region| copy_destination_range(&region.dst_subresource)),
        );
    });
}

fn copy_image_two_vk(
    entry: &crate::state::RecordingEntry,
    source: ObjectId,
    destination: ObjectId,
    source_layout: u32,
    destination_layout: u32,
    regions: &[vk::ImageCopy2<'_>],
) {
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_IMAGE);
        put_object(writer, source);
        put_object(writer, destination);
        writer.u32(source_layout);
        writer.u32(destination_layout);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in regions {
            put_image_copy(writer, &image_copy_two(region));
        }
        note_image_copy(
            state,
            source,
            destination,
            regions
                .iter()
                .map(|region| copy_destination_range(&region.dst_subresource)),
        );
    });
}

pub fn copy_image(
    entry: &crate::state::RecordingEntry,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    region_count: u32,
    regions: *const vk::ImageCopy,
) {
    if !tables().capturing() {
        return;
    }
    let source = state::object_id_of(ObjectKind::Image, handle_of(source));
    let destination = state::object_id_of(ObjectKind::Image, handle_of(destination));
    let regions: &[vk::ImageCopy] = if regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
    };
    copy_image_vk(
        entry,
        source,
        destination,
        source_layout.as_raw() as u32,
        destination_layout.as_raw() as u32,
        regions,
    );
}

pub fn copy_image2(entry: &crate::state::RecordingEntry, info: &vk::CopyImageInfo2<'_>) {
    if !tables().capturing() {
        return;
    }
    let source = state::object_id_of(ObjectKind::Image, handle_of(info.src_image));
    let destination = state::object_id_of(ObjectKind::Image, handle_of(info.dst_image));
    let regions: &[vk::ImageCopy2<'_>] = if info.p_regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) }
    };
    copy_image_two_vk(
        entry,
        source,
        destination,
        info.src_image_layout.as_raw() as u32,
        info.dst_image_layout.as_raw() as u32,
        regions,
    );
}

fn image_blit(region: &vk::ImageBlit) -> ImageBlit {
    let offsets = |offsets: [vk::Offset3D; 2]| -> [[i32; 3]; 2] {
        offsets.map(|offset| [offset.x, offset.y, offset.z])
    };
    ImageBlit {
        source_subresource: subresource_layers(&region.src_subresource),
        source_offsets: offsets(region.src_offsets),
        destination_subresource: subresource_layers(&region.dst_subresource),
        destination_offsets: offsets(region.dst_offsets),
    }
}

fn image_blit_two(region: &vk::ImageBlit2<'_>) -> ImageBlit {
    image_blit(&vk::ImageBlit {
        src_subresource: region.src_subresource,
        src_offsets: region.src_offsets,
        dst_subresource: region.dst_subresource,
        dst_offsets: region.dst_offsets,
    })
}

fn blit_image_vk(
    entry: &crate::state::RecordingEntry,
    source: ObjectId,
    destination: ObjectId,
    source_layout: u32,
    destination_layout: u32,
    filter: u32,
    regions: &[vk::ImageBlit],
) {
    emit_command(entry, |state, writer| {
        writer.u8(tag::BLIT_IMAGE);
        put_object(writer, source);
        put_object(writer, destination);
        writer.u32(source_layout);
        writer.u32(destination_layout);
        writer.u32(filter);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in regions {
            put_image_blit(writer, &image_blit(region));
        }
        note_image_copy(
            state,
            source,
            destination,
            regions
                .iter()
                .map(|region| copy_destination_range(&region.dst_subresource)),
        );
    });
}

fn blit_image_two_vk(
    entry: &crate::state::RecordingEntry,
    source: ObjectId,
    destination: ObjectId,
    source_layout: u32,
    destination_layout: u32,
    filter: u32,
    regions: &[vk::ImageBlit2<'_>],
) {
    emit_command(entry, |state, writer| {
        writer.u8(tag::BLIT_IMAGE);
        put_object(writer, source);
        put_object(writer, destination);
        writer.u32(source_layout);
        writer.u32(destination_layout);
        writer.u32(filter);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in regions {
            put_image_blit(writer, &image_blit_two(region));
        }
        note_image_copy(
            state,
            source,
            destination,
            regions
                .iter()
                .map(|region| copy_destination_range(&region.dst_subresource)),
        );
    });
}

pub fn blit_image(
    entry: &crate::state::RecordingEntry,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    filter: vk::Filter,
    region_count: u32,
    regions: *const vk::ImageBlit,
) {
    if !tables().capturing() {
        return;
    }
    let source = state::object_id_of(ObjectKind::Image, handle_of(source));
    let destination = state::object_id_of(ObjectKind::Image, handle_of(destination));
    let regions: &[vk::ImageBlit] = if regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
    };
    blit_image_vk(
        entry,
        source,
        destination,
        source_layout.as_raw() as u32,
        destination_layout.as_raw() as u32,
        filter.as_raw() as u32,
        regions,
    );
}

pub fn blit_image2(entry: &crate::state::RecordingEntry, info: &vk::BlitImageInfo2<'_>) {
    if !tables().capturing() {
        return;
    }
    let source = state::object_id_of(ObjectKind::Image, handle_of(info.src_image));
    let destination = state::object_id_of(ObjectKind::Image, handle_of(info.dst_image));
    let regions: &[vk::ImageBlit2<'_>] = if info.p_regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) }
    };
    blit_image_two_vk(
        entry,
        source,
        destination,
        info.src_image_layout.as_raw() as u32,
        info.dst_image_layout.as_raw() as u32,
        info.filter.as_raw() as u32,
        regions,
    );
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

fn image_resolve_two(region: &vk::ImageResolve2<'_>) -> ImageResolve {
    image_resolve(&vk::ImageResolve {
        src_subresource: region.src_subresource,
        src_offset: region.src_offset,
        dst_subresource: region.dst_subresource,
        dst_offset: region.dst_offset,
        extent: region.extent,
    })
}

fn resolve_image_vk(
    entry: &crate::state::RecordingEntry,
    source: ObjectId,
    destination: ObjectId,
    source_layout: u32,
    destination_layout: u32,
    regions: &[vk::ImageResolve],
) {
    emit_command(entry, |state, writer| {
        writer.u8(tag::RESOLVE_IMAGE);
        put_object(writer, source);
        put_object(writer, destination);
        writer.u32(source_layout);
        writer.u32(destination_layout);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in regions {
            put_image_resolve(writer, &image_resolve(region));
        }
        note_image_copy(
            state,
            source,
            destination,
            regions
                .iter()
                .map(|region| copy_destination_range(&region.dst_subresource)),
        );
    });
}

fn resolve_image_two_vk(
    entry: &crate::state::RecordingEntry,
    source: ObjectId,
    destination: ObjectId,
    source_layout: u32,
    destination_layout: u32,
    regions: &[vk::ImageResolve2<'_>],
) {
    emit_command(entry, |state, writer| {
        writer.u8(tag::RESOLVE_IMAGE);
        put_object(writer, source);
        put_object(writer, destination);
        writer.u32(source_layout);
        writer.u32(destination_layout);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in regions {
            put_image_resolve(writer, &image_resolve_two(region));
        }
        note_image_copy(
            state,
            source,
            destination,
            regions
                .iter()
                .map(|region| copy_destination_range(&region.dst_subresource)),
        );
    });
}

pub fn resolve_image(
    entry: &crate::state::RecordingEntry,
    source: vk::Image,
    source_layout: vk::ImageLayout,
    destination: vk::Image,
    destination_layout: vk::ImageLayout,
    region_count: u32,
    regions: *const vk::ImageResolve,
) {
    if !tables().capturing() {
        return;
    }
    let source = state::object_id_of(ObjectKind::Image, handle_of(source));
    let destination = state::object_id_of(ObjectKind::Image, handle_of(destination));
    let regions: &[vk::ImageResolve] = if regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
    };
    resolve_image_vk(
        entry,
        source,
        destination,
        source_layout.as_raw() as u32,
        destination_layout.as_raw() as u32,
        regions,
    );
}

pub fn resolve_image2(entry: &crate::state::RecordingEntry, info: &vk::ResolveImageInfo2<'_>) {
    if !tables().capturing() {
        return;
    }
    let source = state::object_id_of(ObjectKind::Image, handle_of(info.src_image));
    let destination = state::object_id_of(ObjectKind::Image, handle_of(info.dst_image));
    let regions: &[vk::ImageResolve2<'_>] = if info.p_regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) }
    };
    resolve_image_two_vk(
        entry,
        source,
        destination,
        info.src_image_layout.as_raw() as u32,
        info.dst_image_layout.as_raw() as u32,
        regions,
    );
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

fn buffer_image_copy_two(region: &vk::BufferImageCopy2<'_>) -> BufferImageCopy {
    buffer_image_copy(&vk::BufferImageCopy {
        buffer_offset: region.buffer_offset,
        buffer_row_length: region.buffer_row_length,
        buffer_image_height: region.buffer_image_height,
        image_subresource: region.image_subresource,
        image_offset: region.image_offset,
        image_extent: region.image_extent,
    })
}

fn copy_buffer_image_vk(
    entry: &crate::state::RecordingEntry,
    buffer: ObjectId,
    image: ObjectId,
    layout: u32,
    to_image: bool,
    regions: &[vk::BufferImageCopy],
) {
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_BUFFER_IMAGE);
        put_object(writer, buffer);
        put_object(writer, image);
        writer.u32(layout);
        writer.bool(to_image);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in regions {
            put_buffer_image_copy(writer, &buffer_image_copy(region));
        }
        note_buffer_image_copy(
            state,
            buffer,
            image,
            to_image,
            regions
                .iter()
                .map(|region| copy_destination_range(&region.image_subresource)),
        );
    });
}

fn copy_buffer_image_two_vk(
    entry: &crate::state::RecordingEntry,
    buffer: ObjectId,
    image: ObjectId,
    layout: u32,
    to_image: bool,
    regions: &[vk::BufferImageCopy2<'_>],
) {
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_BUFFER_IMAGE);
        put_object(writer, buffer);
        put_object(writer, image);
        writer.u32(layout);
        writer.bool(to_image);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in regions {
            put_buffer_image_copy(writer, &buffer_image_copy_two(region));
        }
        note_buffer_image_copy(
            state,
            buffer,
            image,
            to_image,
            regions
                .iter()
                .map(|region| copy_destination_range(&region.image_subresource)),
        );
    });
}

fn note_buffer_image_copy(
    state: &mut RecordingState,
    buffer: ObjectId,
    image: ObjectId,
    to_image: bool,
    image_ranges: impl IntoIterator<Item = lampas_model::vulkan::SubresourceRange>,
) {
    if to_image {
        if !image.is_none() {
            for range in image_ranges {
                state
                    .transfer_writes
                    .push(crate::state::WriteNote::image(image, range));
            }
        }
    } else if !buffer.is_none() {
        state
            .transfer_writes
            .push(crate::state::WriteNote::bytes(buffer, 0, u64::MAX));
    }
    state.use_resource(buffer);
    state.use_resource(image);
}

pub fn copy_buffer_to_image(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    image: vk::Image,
    layout: vk::ImageLayout,
    region_count: u32,
    regions: *const vk::BufferImageCopy,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    let image = state::object_id_of(ObjectKind::Image, handle_of(image));
    let regions: &[vk::BufferImageCopy] = if regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
    };
    copy_buffer_image_vk(entry, buffer, image, layout.as_raw() as u32, true, regions);
}

pub fn copy_buffer_to_image2(
    entry: &crate::state::RecordingEntry,
    info: &vk::CopyBufferToImageInfo2<'_>,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(info.src_buffer));
    let image = state::object_id_of(ObjectKind::Image, handle_of(info.dst_image));
    let regions: &[vk::BufferImageCopy2<'_>] = if info.p_regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) }
    };
    copy_buffer_image_two_vk(
        entry,
        buffer,
        image,
        info.dst_image_layout.as_raw() as u32,
        true,
        regions,
    );
}

pub fn copy_image_to_buffer(
    entry: &crate::state::RecordingEntry,
    image: vk::Image,
    layout: vk::ImageLayout,
    buffer: vk::Buffer,
    region_count: u32,
    regions: *const vk::BufferImageCopy,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    let image = state::object_id_of(ObjectKind::Image, handle_of(image));
    let regions: &[vk::BufferImageCopy] = if regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(regions, region_count as usize) }
    };
    copy_buffer_image_vk(entry, buffer, image, layout.as_raw() as u32, false, regions);
}

pub fn copy_image_to_buffer2(
    entry: &crate::state::RecordingEntry,
    info: &vk::CopyImageToBufferInfo2<'_>,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(info.dst_buffer));
    let image = state::object_id_of(ObjectKind::Image, handle_of(info.src_image));
    let regions: &[vk::BufferImageCopy2<'_>] = if info.p_regions.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(info.p_regions, info.region_count as usize) }
    };
    copy_buffer_image_two_vk(
        entry,
        buffer,
        image,
        info.src_image_layout.as_raw() as u32,
        false,
        regions,
    );
}

pub fn clear_color_image(
    entry: &crate::state::RecordingEntry,
    image: vk::Image,
    layout: vk::ImageLayout,
    color: *const vk::ClearColorValue,
    range_count: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    if !tables().capturing() {
        return;
    }
    let image = state::object_id_of(ObjectKind::Image, handle_of(image));
    let format = match state::tables().resources_read().get(&image) {
        Some(crate::state::ResourceEntry::Image { pixel_format, .. }) => *pixel_format,
        _ => None,
    };
    let value = if color.is_null() {
        ClearValue::ZERO
    } else {
        crate::emit::typed_color_clear(format, unsafe { &*color })
    };
    let ranges: &[vk::ImageSubresourceRange] = if ranges.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ranges, range_count as usize) }
    };
    emit_command(entry, |state, writer| {
        writer.u8(tag::CLEAR_COLOR_IMAGE);
        put_object(writer, image);
        writer.u32(layout.as_raw() as u32);
        put_clear(writer, value);
        writer
            .count(ranges.len())
            .expect("lampas range count fits the capture format");
        for range in ranges {
            put_range(writer, &subresource_range(range));
        }
        if !image.is_none() {
            for range in ranges {
                state.transfer_writes.push(crate::state::WriteNote::image(
                    image,
                    subresource_range(range),
                ));
            }
        }
        state.use_resource(image);
    });
}

pub fn clear_depth_stencil_image(
    entry: &crate::state::RecordingEntry,
    image: vk::Image,
    layout: vk::ImageLayout,
    value: *const vk::ClearDepthStencilValue,
    range_count: u32,
    ranges: *const vk::ImageSubresourceRange,
) {
    if !tables().capturing() {
        return;
    }
    let image = state::object_id_of(ObjectKind::Image, handle_of(image));
    let (depth, stencil) = if value.is_null() {
        (0.0, 0)
    } else {
        let value = unsafe { &*value };
        (value.depth, value.stencil)
    };
    let ranges: &[vk::ImageSubresourceRange] = if ranges.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(ranges, range_count as usize) }
    };
    emit_command(entry, |state, writer| {
        writer.u8(tag::CLEAR_DEPTH_STENCIL_IMAGE);
        put_object(writer, image);
        writer.u32(layout.as_raw() as u32);
        writer.f32(depth);
        writer.u32(stencil);
        writer
            .count(ranges.len())
            .expect("lampas range count fits the capture format");
        for range in ranges {
            put_range(writer, &subresource_range(range));
        }
        if !image.is_none() {
            for range in ranges {
                state.transfer_writes.push(crate::state::WriteNote::image(
                    image,
                    subresource_range(range),
                ));
            }
        }
        state.use_resource(image);
    });
}

pub fn fill_buffer(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    data: u32,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    emit_command(entry, |state, writer| {
        writer.u8(tag::FILL_BUFFER);
        put_object(writer, buffer);
        writer.u64(offset);
        writer.u64(size);
        writer.u32(data);
        if !buffer.is_none() {
            state.transfer_writes.push(crate::state::WriteNote::bytes(
                buffer,
                offset,
                offset.saturating_add(size),
            ));
        }
        state.use_resource(buffer);
    });
}

pub fn update_buffer(
    entry: &crate::state::RecordingEntry,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    size: vk::DeviceSize,
    data: *const std::ffi::c_void,
) {
    if !tables().capturing() {
        return;
    }
    let contents: &[u8] = if data.is_null() || size == 0 {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(data.cast::<u8>(), size as usize) }
    };
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    emit_command(entry, |state, writer| {
        writer.u8(tag::UPDATE_BUFFER);
        put_object(writer, buffer);
        writer.u64(offset);
        writer
            .count(contents.len())
            .expect("lampas data size fits the capture format");
        writer.bytes(contents);
        if !buffer.is_none() {
            state.transfer_writes.push(crate::state::WriteNote::bytes(
                buffer,
                offset,
                offset.saturating_add(contents.len() as u64),
            ));
        }
        state.use_resource(buffer);
    });
}

pub fn resolve_slice(address: u64, subject: &str) -> Option<BufferSlice> {
    if address == 0 {
        return None;
    }
    let Some((buffer, offset)) = state::buffer_at_address(address) else {
        state::blocker_now(format!(
            "{subject} uses device address 0x{address:x}, which does not belong to a buffer whose address the capture saw, so the command cannot be replayed"
        ));
        return Some(BufferSlice {
            buffer: ObjectId::NONE,
            offset: 0,
        });
    };
    Some(BufferSlice { buffer, offset })
}

pub fn copy_memory(entry: &crate::state::RecordingEntry, regions: Vec<MemoryCopy>) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_MEMORY);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in &regions {
            put_memory_copy(writer, region);
            if !region.destination.buffer.is_none() {
                let size = region.source_size.min(region.destination_size);
                let end = region.destination.offset.saturating_add(size);
                state.transfer_writes.push(crate::state::WriteNote::bytes(
                    region.destination.buffer,
                    region.destination.offset,
                    end,
                ));
            }
        }
        for region in &regions {
            state.use_resource(region.source.buffer);
            state.use_resource(region.destination.buffer);
        }
    });
}

pub fn copy_memory_image(
    entry: &crate::state::RecordingEntry,
    image: ObjectId,
    to_image: bool,
    regions: Vec<MemoryImageCopy>,
) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_MEMORY_IMAGE);
        put_object(writer, image);
        writer.bool(to_image);
        writer
            .count(regions.len())
            .expect("lampas region count fits the capture format");
        for region in &regions {
            put_memory_image_copy(writer, region);
        }
        if to_image {
            if !image.is_none() {
                for region in &regions {
                    state.transfer_writes.push(crate::state::WriteNote::image(
                        image,
                        lampas_model::vulkan::SubresourceRange::of_layers(region.image_subresource),
                    ));
                }
            }
        } else {
            for region in &regions {
                if !region.buffer.buffer.is_none() {
                    state.transfer_writes.push(crate::state::WriteNote::bytes(
                        region.buffer.buffer,
                        region.buffer.offset,
                        region.buffer.offset.saturating_add(region.size),
                    ));
                }
            }
        }
        for region in &regions {
            state.use_resource(region.buffer.buffer);
        }
        state.use_resource(image);
    });
}

pub fn fill_memory(
    entry: &crate::state::RecordingEntry,
    destination: BufferSlice,
    size: u64,
    data: u32,
) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::FILL_MEMORY);
        put_buffer_slice(writer, &destination);
        writer.u64(size);
        writer.u32(data);
        if !destination.buffer.is_none() {
            state.transfer_writes.push(crate::state::WriteNote::bytes(
                destination.buffer,
                destination.offset,
                destination.offset.saturating_add(size),
            ));
        }
        state.use_resource(destination.buffer);
    });
}

pub fn update_memory(
    entry: &crate::state::RecordingEntry,
    destination: BufferSlice,
    contents: &[u8],
) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::UPDATE_MEMORY);
        put_buffer_slice(writer, &destination);
        writer
            .count(contents.len())
            .expect("lampas data size fits the capture format");
        writer.bytes(contents);
        if !destination.buffer.is_none() {
            state.transfer_writes.push(crate::state::WriteNote::bytes(
                destination.buffer,
                destination.offset,
                destination.offset.saturating_add(contents.len() as u64),
            ));
        }
        state.use_resource(destination.buffer);
    });
}

pub fn write_memory_marker(
    entry: &crate::state::RecordingEntry,
    stage: u64,
    destination: BufferSlice,
    marker: u32,
) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |state, writer| {
        writer.u8(tag::WRITE_MEMORY_MARKER);
        writer.u64(stage);
        put_buffer_slice(writer, &destination);
        writer.u32(marker);
        if !destination.buffer.is_none() {
            state.transfer_writes.push(crate::state::WriteNote::bytes(
                destination.buffer,
                destination.offset,
                destination.offset.saturating_add(4),
            ));
        }
        state.use_resource(destination.buffer);
    });
}

pub fn write_buffer_marker(
    entry: &crate::state::RecordingEntry,
    stage: vk::PipelineStageFlags,
    buffer: vk::Buffer,
    offset: vk::DeviceSize,
    marker: u32,
) {
    if !tables().capturing() {
        return;
    }
    let buffer = state::object_id_of(ObjectKind::Buffer, handle_of(buffer));
    emit_command(entry, |state, writer| {
        writer.u8(tag::WRITE_BUFFER_MARKER);
        writer.u32(stage.as_raw());
        writer.u32(buffer.raw());
        writer.u64(offset);
        writer.u32(marker);
        if !buffer.is_none() {
            state.transfer_writes.push(crate::state::WriteNote::bytes(
                buffer,
                offset,
                offset.saturating_add(4),
            ));
        }
        state.use_resource(buffer);
    });
}
