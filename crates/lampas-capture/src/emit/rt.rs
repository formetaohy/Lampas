use ash::vk::{self, Handle};
use lampas_core::{ObjectId, ObjectKind};
use lampas_model::vulkan::command::{
    put_buffer_slice, put_build_ranges, put_geometry, put_object, put_optional_object,
    put_sbt_region, tag,
};
use lampas_model::vulkan::{
    AccelerationStructureBuild, BufferSlice, BuildGeometry, BuildRange, BuildRanges, IndirectBuild,
    SbtRegion,
};

use crate::emit::{emit_command, handle_of, note_geometry_resources, note_query};
use crate::state::{self, tables};

fn buffer_slice(address: vk::DeviceAddress, subject: &str) -> Option<BufferSlice> {
    if address == 0 {
        return None;
    }
    let Some((buffer, offset)) = state::buffer_at_address(address) else {
        state::blocker_now(format!(
            "{subject} uses device address 0x{address:x}, which does not belong to a buffer whose address the capture saw, so the build cannot be replayed"
        ));
        return Some(BufferSlice {
            buffer: ObjectId::NONE,
            offset: 0,
        });
    };
    Some(BufferSlice { buffer, offset })
}

fn sbt_region(region: *const vk::StridedDeviceAddressRegionKHR) -> SbtRegion {
    let Some(region) = (unsafe { region.as_ref() }) else {
        return SbtRegion {
            buffer: ObjectId::NONE,
            offset: 0,
            stride: 0,
            size: 0,
        };
    };
    let empty = SbtRegion {
        buffer: ObjectId::NONE,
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
                    buffer: ObjectId::NONE,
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
                    buffer: ObjectId::NONE,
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
                    buffer: ObjectId::NONE,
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
        buffer: ObjectId::NONE,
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

fn write_build(writer: &mut lampas_core::binary::Writer, build: &AccelerationStructureBuild) {
    put_object(writer, build.destination);
    put_optional_object(writer, build.source);
    writer.u32(build.flags);
    writer.u32(build.mode);
    writer
        .count(build.geometries.len())
        .expect("lampas geometry count fits the capture format");
    for geometry in &build.geometries {
        put_geometry(writer, geometry);
    }
    put_buffer_slice(writer, &build.scratch);
    put_build_ranges(writer, &build.ranges).expect("lampas build ranges fit the capture format");
}

fn note_build_resources(
    state: &mut crate::state::RecordingState,
    build: &AccelerationStructureBuild,
) {
    if !build.destination.is_none() {
        state.use_resource(build.destination);
    }
    if let Some(source) = build.source.filter(|source| !source.is_none()) {
        state.use_resource(source);
    }
    for geometry in &build.geometries {
        note_geometry_resources(state, geometry);
    }
    if let Some((indirect, _)) = build.ranges.indirect()
        && !indirect.address.buffer.is_none()
    {
        state.use_resource(indirect.address.buffer);
    }
}

fn emit_build_acceleration_structures(
    entry: &crate::state::RecordingEntry,
    builds: &[AccelerationStructureBuild],
) {
    emit_command(entry, |state, writer| {
        writer.u8(tag::BUILD_ACCELERATION_STRUCTURES);
        writer
            .count(builds.len())
            .expect("lampas build count fits the capture format");
        for build in builds {
            write_build(writer, build);
        }
        for build in builds {
            if let Some((indirect, _)) = build.ranges.indirect()
                && !indirect.address.buffer.is_none()
            {
                let size =
                    u64::from(indirect.geometry_count).saturating_mul(u64::from(indirect.stride));
                state
                    .range_arrays
                    .push((indirect.address.buffer, indirect.address.offset, size));
            }
        }
        for build in builds {
            note_build_resources(state, build);
            if !build.scratch.buffer.is_none() {
                state.transfer_writes.push(crate::state::WriteNote::bytes(
                    build.scratch.buffer,
                    0,
                    u64::MAX,
                ));
            }
            if let Some((backing, backing_offset)) =
                crate::state::acceleration_backing(build.destination)
            {
                state.transfer_writes.push(crate::state::WriteNote::bytes(
                    backing,
                    backing_offset,
                    u64::MAX,
                ));
            }
        }
    });
}

pub fn build_acceleration_structures(
    entry: &crate::state::RecordingEntry,
    build_count: u32,
    build_infos: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    ranges: *const *const vk::AccelerationStructureBuildRangeInfoKHR,
) {
    if !tables().capturing() {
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
    emit_build_acceleration_structures(entry, &builds);
}

fn build_range_of(range: &vk::AccelerationStructureBuildRangeInfoKHR) -> BuildRange {
    BuildRange {
        primitive_count: range.primitive_count,
        primitive_offset: range.primitive_offset,
        first_vertex: range.first_vertex,
        transform_offset: range.transform_offset,
    }
}

pub fn build_acceleration_structures_indirect(
    entry: &crate::state::RecordingEntry,
    build_count: u32,
    build_infos: *const vk::AccelerationStructureBuildGeometryInfoKHR<'_>,
    addresses: *const vk::DeviceAddress,
    strides: *const u32,
    counts: *const *const u32,
) {
    if !tables().capturing() {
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
        let max_primitive_counts =
            unsafe { std::slice::from_raw_parts(count, info.geometry_count as usize).to_vec() };
        let address = buffer_slice(
            address,
            "vkCmdBuildAccelerationStructuresIndirectKHR build range",
        )
        .unwrap_or(BufferSlice {
            buffer: ObjectId::NONE,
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
    emit_build_acceleration_structures(entry, &builds);
}

pub fn copy_acceleration_structure(
    entry: &crate::state::RecordingEntry,
    info: &vk::CopyAccelerationStructureInfoKHR<'_>,
) {
    if !tables().capturing() {
        return;
    }
    let source = state::object_id_of(ObjectKind::AccelerationStructure, handle_of(info.src));
    let destination = state::object_id_of(ObjectKind::AccelerationStructure, handle_of(info.dst));
    if info.mode == vk::CopyAccelerationStructureModeKHR::CLONE
        || info.mode == vk::CopyAccelerationStructureModeKHR::COMPACT
    {
        state::note_acceleration_clone(source, destination);
    }
    let mode = info.mode.as_raw() as u32;
    emit_command(entry, |state, writer| {
        writer.u8(tag::COPY_ACCELERATION_STRUCTURE);
        put_object(writer, source);
        put_object(writer, destination);
        writer.u32(mode);
        state.use_resource(source);
        state.use_resource(destination);
        if let Some((backing, backing_offset)) = crate::state::acceleration_backing(destination) {
            state.transfer_writes.push(crate::state::WriteNote::bytes(
                backing,
                backing_offset,
                u64::MAX,
            ));
        }
    });
}

pub fn trace_rays(
    entry: &crate::state::RecordingEntry,
    raygen: *const vk::StridedDeviceAddressRegionKHR,
    miss: *const vk::StridedDeviceAddressRegionKHR,
    hit: *const vk::StridedDeviceAddressRegionKHR,
    callable: *const vk::StridedDeviceAddressRegionKHR,
    width: u32,
    height: u32,
    depth: u32,
) {
    if !tables().capturing() {
        return;
    }
    let raygen = sbt_region(raygen);
    let miss = sbt_region(miss);
    let hit = sbt_region(hit);
    let callable = sbt_region(callable);
    emit_command(entry, |state, writer| {
        writer.u8(tag::TRACE_RAYS);
        put_sbt_region(writer, &raygen);
        put_sbt_region(writer, &miss);
        put_sbt_region(writer, &hit);
        put_sbt_region(writer, &callable);
        writer.u32(width);
        writer.u32(height);
        writer.u32(depth);
        for region in [&raygen, &miss, &hit, &callable] {
            if !region.buffer.is_none() {
                state.use_resource(region.buffer);
            }
        }
        state.shader_writes = true;
    });
}

pub fn trace_rays_indirect(
    entry: &crate::state::RecordingEntry,
    raygen: *const vk::StridedDeviceAddressRegionKHR,
    miss: *const vk::StridedDeviceAddressRegionKHR,
    hit: *const vk::StridedDeviceAddressRegionKHR,
    callable: *const vk::StridedDeviceAddressRegionKHR,
    address: vk::DeviceAddress,
) {
    if !tables().capturing() {
        return;
    }
    let dispatch =
        buffer_slice(address, "vkCmdTraceRaysIndirectKHR dispatch").unwrap_or(BufferSlice {
            buffer: ObjectId::NONE,
            offset: 0,
        });
    let raygen = sbt_region(raygen);
    let miss = sbt_region(miss);
    let hit = sbt_region(hit);
    let callable = sbt_region(callable);
    emit_command(entry, |state, writer| {
        writer.u8(tag::TRACE_RAYS_INDIRECT);
        put_sbt_region(writer, &raygen);
        put_sbt_region(writer, &miss);
        put_sbt_region(writer, &hit);
        put_sbt_region(writer, &callable);
        put_buffer_slice(writer, &dispatch);
        if !dispatch.buffer.is_none() {
            state.use_resource(dispatch.buffer);
        }
        for region in [&raygen, &miss, &hit, &callable] {
            if !region.buffer.is_none() {
                state.use_resource(region.buffer);
            }
        }
        state.shader_writes = true;
    });
}

pub fn trace_rays_indirect2(entry: &crate::state::RecordingEntry, address: vk::DeviceAddress) {
    if !tables().capturing() {
        return;
    }
    let Some(dispatch) = buffer_slice(address, "vkCmdTraceRaysIndirect2KHR dispatch") else {
        state::blocker_now(
            "vkCmdTraceRaysIndirect2KHR read its dispatch size and shader binding table addresses from a null device address, so the call cannot be replayed"
                .to_owned(),
        );
        return;
    };
    emit_command(entry, |state, writer| {
        writer.u8(tag::TRACE_RAYS_INDIRECT2);
        put_buffer_slice(writer, &dispatch);
        if !dispatch.buffer.is_none() {
            state.indirect2.push((state.commands, dispatch));
        }
        if !dispatch.buffer.is_none() {
            state.use_resource(dispatch.buffer);
        }
        state.shader_writes = true;
    });
}

pub fn set_ray_tracing_pipeline_stack_size(entry: &crate::state::RecordingEntry, size: u32) {
    if !tables().capturing() {
        return;
    }
    emit_command(entry, |_state, writer| {
        writer.u8(tag::SET_RAY_TRACING_PIPELINE_STACK_SIZE);
        writer.u32(size);
    });
}

pub fn write_acceleration_structures_properties(
    entry: &crate::state::RecordingEntry,
    count: u32,
    structures: *const vk::AccelerationStructureKHR,
    query_type: vk::QueryType,
    query_pool: vk::QueryPool,
    first: u32,
) {
    if !tables().capturing() {
        return;
    }
    let handles: &[vk::AccelerationStructureKHR] = if structures.is_null() {
        &[]
    } else {
        unsafe { std::slice::from_raw_parts(structures, count as usize) }
    };
    let structures: Vec<ObjectId> = handles
        .iter()
        .map(|structure| {
            state::object_id_of(ObjectKind::AccelerationStructure, handle_of(*structure))
        })
        .collect();
    let pool = state::object_id_of(ObjectKind::QueryPool, handle_of(query_pool));
    let query_type = query_type.as_raw() as u32;
    emit_command(entry, |state, writer| {
        writer.u8(tag::WRITE_ACCELERATION_STRUCTURES_PROPERTIES);
        writer
            .count(structures.len())
            .expect("lampas structure count fits the capture format");
        for structure in &structures {
            writer.u32(structure.raw());
        }
        writer.u32(query_type);
        put_object(writer, pool);
        writer.u32(first);
        for structure in structures.iter().copied().filter(|id| !id.is_none()) {
            state.use_resource(structure);
        }
        state.use_resource(pool);
        let end = first.saturating_add(structures.len() as u32);
        note_query(state, pool, first..end);
    });
}
