use std::ffi::c_void;

use ash::vk;

pub const STRUCTURE_TYPE_MEMORY_RANGE_BARRIERS_INFO: i32 = 1_000_318_004;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DeviceAddressRange {
    pub address: vk::DeviceAddress,
    pub size: vk::DeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct StridedDeviceAddressRange {
    pub address: vk::DeviceAddress,
    pub size: vk::DeviceSize,
    pub stride: vk::DeviceSize,
}

#[repr(C)]
pub struct BindIndexBuffer3Info {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub address_range: DeviceAddressRange,
    pub address_flags: u32,
    pub index_type: vk::IndexType,
}

#[repr(C)]
pub struct BindVertexBuffer3Info {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub set_stride: vk::Bool32,
    pub address_range: StridedDeviceAddressRange,
    pub address_flags: u32,
}

#[repr(C)]
pub struct DeviceMemoryCopy {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub src_range: DeviceAddressRange,
    pub src_flags: u32,
    pub dst_range: DeviceAddressRange,
    pub dst_flags: u32,
}

#[repr(C)]
pub struct CopyDeviceMemoryInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub region_count: u32,
    pub p_regions: *const DeviceMemoryCopy,
}

#[repr(C)]
pub struct DeviceMemoryImageCopy {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub address_range: DeviceAddressRange,
    pub address_flags: u32,
    pub address_row_length: u32,
    pub address_image_height: u32,
    pub image_subresource: vk::ImageSubresourceLayers,
    pub image_layout: vk::ImageLayout,
    pub image_offset: vk::Offset3D,
    pub image_extent: vk::Extent3D,
}

#[repr(C)]
pub struct CopyDeviceMemoryImageInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub image: vk::Image,
    pub region_count: u32,
    pub p_regions: *const DeviceMemoryImageCopy,
}

#[repr(C)]
pub struct DrawIndirect2Info {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub address_range: StridedDeviceAddressRange,
    pub address_flags: u32,
    pub draw_count: u32,
}

#[repr(C)]
pub struct DrawIndirectCount2Info {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub address_range: StridedDeviceAddressRange,
    pub address_flags: u32,
    pub count_address_range: DeviceAddressRange,
    pub count_address_flags: u32,
    pub max_draw_count: u32,
}

#[repr(C)]
pub struct DispatchIndirect2Info {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub address_range: DeviceAddressRange,
    pub address_flags: u32,
}

#[repr(C)]
pub struct ConditionalRenderingBeginInfo2 {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub address_range: DeviceAddressRange,
    pub address_flags: u32,
    pub flags: vk::ConditionalRenderingFlagsEXT,
}

#[repr(C)]
pub struct MemoryMarkerInfoAmd {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub stage: vk::PipelineStageFlags2,
    pub dst_range: DeviceAddressRange,
    pub dst_flags: u32,
    pub marker: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct MemoryRangeBarrier {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub src_stage_mask: vk::PipelineStageFlags2,
    pub src_access_mask: vk::AccessFlags2,
    pub dst_stage_mask: vk::PipelineStageFlags2,
    pub dst_access_mask: vk::AccessFlags2,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub address_range: DeviceAddressRange,
    pub address_flags: u32,
}

#[repr(C)]
pub struct MemoryRangeBarriersInfo {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub memory_range_barrier_count: u32,
    pub p_memory_range_barriers: *const MemoryRangeBarrier,
}

#[repr(C)]
pub struct AccelerationStructureCreateInfo2 {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub create_flags: vk::AccelerationStructureCreateFlagsKHR,
    pub address_range: DeviceAddressRange,
    pub address_flags: u32,
    pub ty: vk::AccelerationStructureTypeKHR,
}

pub type FnCmdBindIndexBuffer3 =
    unsafe extern "system" fn(vk::CommandBuffer, *const BindIndexBuffer3Info);
pub type FnCmdBindVertexBuffers3 =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const BindVertexBuffer3Info);
pub type FnCmdCopyMemory =
    unsafe extern "system" fn(vk::CommandBuffer, *const CopyDeviceMemoryInfo);
pub type FnCmdCopyMemoryToImage =
    unsafe extern "system" fn(vk::CommandBuffer, *const CopyDeviceMemoryImageInfo);
pub type FnCmdCopyImageToMemory =
    unsafe extern "system" fn(vk::CommandBuffer, *const CopyDeviceMemoryImageInfo);
pub type FnCmdCopyQueryPoolResultsToMemory = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::QueryPool,
    u32,
    u32,
    *const StridedDeviceAddressRange,
    u32,
    vk::QueryResultFlags,
);
pub type FnCmdDispatchIndirect2 =
    unsafe extern "system" fn(vk::CommandBuffer, *const DispatchIndirect2Info);
pub type FnCmdDrawIndexedIndirect2 =
    unsafe extern "system" fn(vk::CommandBuffer, *const DrawIndirect2Info);
pub type FnCmdDrawIndirect2 =
    unsafe extern "system" fn(vk::CommandBuffer, *const DrawIndirect2Info);
pub type FnCmdDrawIndexedIndirectCount2 =
    unsafe extern "system" fn(vk::CommandBuffer, *const DrawIndirectCount2Info);
pub type FnCmdDrawIndirectCount2 =
    unsafe extern "system" fn(vk::CommandBuffer, *const DrawIndirectCount2Info);
pub type FnCmdDrawMeshTasksIndirect2 =
    unsafe extern "system" fn(vk::CommandBuffer, *const DrawIndirect2Info);
pub type FnCmdDrawMeshTasksIndirectCount2 =
    unsafe extern "system" fn(vk::CommandBuffer, *const DrawIndirectCount2Info);
pub type FnCmdFillMemory =
    unsafe extern "system" fn(vk::CommandBuffer, *const DeviceAddressRange, u32, u32);
pub type FnCmdUpdateMemory = unsafe extern "system" fn(
    vk::CommandBuffer,
    *const DeviceAddressRange,
    u32,
    vk::DeviceSize,
    *const c_void,
);
pub type FnCmdBeginConditionalRendering2 =
    unsafe extern "system" fn(vk::CommandBuffer, *const ConditionalRenderingBeginInfo2);
pub type FnCmdWriteMarkerToMemoryAmd =
    unsafe extern "system" fn(vk::CommandBuffer, *const MemoryMarkerInfoAmd);
pub type FnCreateAccelerationStructure2 = unsafe extern "system" fn(
    vk::Device,
    *const AccelerationStructureCreateInfo2,
    *const vk::AllocationCallbacks<'_>,
    *mut vk::AccelerationStructureKHR,
) -> vk::Result;
