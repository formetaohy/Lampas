use std::ffi::c_void;

use ash::vk;

pub const STRUCTURE_TYPE_DEVICE_MEMORY_COPY: i32 = 1_000_318_000;
pub const STRUCTURE_TYPE_COPY_DEVICE_MEMORY_INFO: i32 = 1_000_318_001;
pub const STRUCTURE_TYPE_DEVICE_MEMORY_IMAGE_COPY: i32 = 1_000_318_002;
pub const STRUCTURE_TYPE_COPY_DEVICE_MEMORY_IMAGE_INFO: i32 = 1_000_318_003;
pub const STRUCTURE_TYPE_MEMORY_MARKER_INFO_AMD: i32 = 1_000_318_014;

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct DeviceAddressRange {
    pub address: vk::DeviceAddress,
    pub size: vk::DeviceSize,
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
pub struct MemoryMarkerInfoAmd {
    pub s_type: i32,
    pub p_next: *const c_void,
    pub stage: vk::PipelineStageFlags2,
    pub dst_range: DeviceAddressRange,
    pub dst_flags: u32,
    pub marker: u32,
}

pub type FnCmdCopyMemory =
    unsafe extern "system" fn(vk::CommandBuffer, *const CopyDeviceMemoryInfo);
pub type FnCmdCopyMemoryToImage =
    unsafe extern "system" fn(vk::CommandBuffer, *const CopyDeviceMemoryImageInfo);
pub type FnCmdCopyImageToMemory =
    unsafe extern "system" fn(vk::CommandBuffer, *const CopyDeviceMemoryImageInfo);
pub type FnCmdWriteMarkerToMemoryAmd =
    unsafe extern "system" fn(vk::CommandBuffer, *const MemoryMarkerInfoAmd);
