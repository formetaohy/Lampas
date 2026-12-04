use std::ffi::c_void;
use std::sync::Arc;

use ash::vk::{self, Handle};
use lampas_core::ObjectId;
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::vulkan::{Content, ContentLayer, ContentStage};

use crate::ffi::{DeviceNext, InstanceNext};

pub const CONTENT_BUDGET: u64 = lampas_capture::MAX_CHUNK_BYTES - 4096;
const SUBRESOURCE_ALIGNMENT: u64 = 16;
const FENCE_TIMEOUT_NANOSECONDS: u64 = 10_000_000_000;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Execution {
    Done,
    Failed,
    Unsafe,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferRequest {
    pub id: ObjectId,
    pub buffer: vk::Buffer,
    pub size: u64,
}

#[derive(Clone, Copy, Debug)]
pub struct ImageRequest {
    pub id: ObjectId,
    pub image: vk::Image,
    pub format: PixelFormat,
    pub aspect: ImageAspect,
    pub extent: [u32; 3],
    pub mip_levels: u32,
    pub array_layers: u32,
    pub layout: u32,
}

pub struct Snapshot {
    pub device: vk::Device,
    pub next: Arc<DeviceNext>,
    pub instance: InstanceNext,
    pub physical_device: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pub family: u32,
    pub set_device_loader_data: Option<crate::ffi::SetDeviceLoaderData>,
    pub buffers: Vec<BufferRequest>,
    pub images: Vec<ImageRequest>,
}

pub struct CaptureJob {
    pub snapshots: Vec<Snapshot>,
    pub warnings: Vec<String>,
    pub stage: ContentStage,
    pub layouts: std::collections::BTreeMap<ObjectId, u32>,
}

impl CaptureJob {
    pub fn execute(&self) -> (Vec<Content>, Vec<String>) {
        let mut warnings = self.warnings.clone();
        let mut contents = Vec::new();
        for snapshot in &self.snapshots {
            contents.extend(snapshot.execute(&mut warnings));
        }
        (contents, warnings)
    }
}

#[derive(Clone, Copy)]
struct Placement<T> {
    request: T,
    mip_level: u32,
    array_layer: u32,
    offset: u64,
    size: u64,
}

struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    host_coherent: bool,
}

impl Snapshot {
    fn execute(&self, warnings: &mut Vec<String>) -> Vec<Content> {
        let (buffers, images, total) = self.plan();
        if total == 0 {
            return Vec::new();
        }
        let device = unsafe {
            ash::Device::load_with(
                |name| {
                    let pointer = (self.next.get_device_proc_addr)(self.device, name.as_ptr());
                    pointer.map_or(std::ptr::null(), |function| function as *const c_void)
                },
                self.device,
            )
        };
        let Some(staging) = Staging::create(&device, self, total, warnings) else {
            return Vec::new();
        };
        let executed = self.record(&device, staging.buffer, &buffers, &images, warnings);
        let contents = match executed {
            Execution::Done => self.read(&device, &staging, total, &buffers, &images, warnings),
            Execution::Failed => {
                warnings.push(format!(
                    "content snapshot on vk device 0x{:x} failed to execute",
                    self.device.as_raw()
                ));
                Vec::new()
            }
            Execution::Unsafe => {
                warnings.push(format!(
                    "content snapshot on vk device 0x{:x} left its staging resources allocated because the queue did not drain",
                    self.device.as_raw()
                ));
                return Vec::new();
            }
        };
        unsafe {
            device.destroy_buffer(staging.buffer, None);
            device.free_memory(staging.memory, None);
        }
        contents
    }

    fn plan(
        &self,
    ) -> (
        Vec<Placement<BufferRequest>>,
        Vec<Placement<ImageRequest>>,
        u64,
    ) {
        let mut offset = 0u64;
        let mut buffers = Vec::with_capacity(self.buffers.len());
        for request in &self.buffers {
            let size = request.size;
            buffers.push(Placement {
                request: *request,
                mip_level: 0,
                array_layer: 0,
                offset,
                size,
            });
            offset = align(offset + size);
        }
        let mut images = Vec::new();
        for request in &self.images {
            for mip_level in 0..request.mip_levels {
                let size = request
                    .format
                    .aspect_size_of_extent(
                        mip_extent(request.extent, mip_level),
                        1,
                        1,
                        request.aspect,
                    )
                    .expect("lampas image request uses a supported aspect");
                for array_layer in 0..request.array_layers {
                    images.push(Placement {
                        request: *request,
                        mip_level,
                        array_layer,
                        offset,
                        size,
                    });
                    offset = align(offset + size);
                }
            }
        }
        (buffers, images, offset)
    }

    fn record(
        &self,
        device: &ash::Device,
        staging: vk::Buffer,
        buffers: &[Placement<BufferRequest>],
        images: &[Placement<ImageRequest>],
        warnings: &mut Vec<String>,
    ) -> Execution {
        let pool_info = vk::CommandPoolCreateInfo::default()
            .queue_family_index(self.family)
            .flags(vk::CommandPoolCreateFlags::TRANSIENT);
        let pool = match unsafe { device.create_command_pool(&pool_info, None) } {
            Ok(pool) => pool,
            Err(_) => return Execution::Failed,
        };
        let allocate_info = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let command_buffers = match unsafe { device.allocate_command_buffers(&allocate_info) } {
            Ok(command_buffers) => command_buffers,
            Err(_) => {
                unsafe { device.destroy_command_pool(pool, None) };
                return Execution::Failed;
            }
        };
        let command_buffer = command_buffers[0];
        if !self.adopt_dispatch(command_buffer, warnings) {
            unsafe {
                device.free_command_buffers(pool, &command_buffers);
                device.destroy_command_pool(pool, None);
            }
            return Execution::Failed;
        }
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        let mut recorded = unsafe { device.begin_command_buffer(command_buffer, &begin) }.is_ok();
        if recorded {
            Self::record_availability(device, command_buffer);
            for placement in buffers {
                let region = vk::BufferCopy::default()
                    .src_offset(0)
                    .dst_offset(placement.offset)
                    .size(placement.size);
                unsafe {
                    device.cmd_copy_buffer(
                        command_buffer,
                        placement.request.buffer,
                        staging,
                        &[region],
                    )
                };
            }
            self.record_image_layouts(device, command_buffer, images, true);
            for placement in images {
                self.record_image_copy(device, command_buffer, staging, placement);
            }
            self.record_image_layouts(device, command_buffer, images, false);
            recorded = unsafe { device.end_command_buffer(command_buffer) }.is_ok();
        }
        let mut execution = Execution::Done;
        if recorded {
            let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
            if let Ok(fence) = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }
            {
                let submitted =
                    unsafe { device.queue_submit(self.queue, &[submit], fence) }.is_ok();
                let drained = !submitted
                    || unsafe { device.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NANOSECONDS) }
                        .is_ok();
                if !drained {
                    warnings.push(
                        "content snapshot did not reach its fence and was abandoned".to_owned(),
                    );
                    execution = if unsafe { device.queue_wait_idle(self.queue) }.is_ok() {
                        Execution::Failed
                    } else {
                        Execution::Unsafe
                    };
                }
                unsafe { device.destroy_fence(fence, None) };
            }
        }
        unsafe {
            device.free_command_buffers(pool, &command_buffers);
            device.destroy_command_pool(pool, None);
        }
        execution
    }

    fn record_availability(device: &ash::Device, command_buffer: vk::CommandBuffer) {
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        unsafe {
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[barrier],
                &[],
                &[],
            )
        };
    }

    fn adopt_dispatch(
        &self,
        command_buffer: vk::CommandBuffer,
        warnings: &mut Vec<String>,
    ) -> bool {
        let object = command_buffer.as_raw() as *mut c_void;
        match self.set_device_loader_data {
            Some(callback) => {
                let result = unsafe { callback(self.device, object) };
                if result != vk::Result::SUCCESS {
                    warnings.push(format!(
                        "content snapshot could not attach loader dispatch to its command buffer: {result:?}"
                    ));
                    return false;
                }
                true
            }
            None => {
                let dispatch = unsafe { *(self.device.as_raw() as *const usize) };
                unsafe { *(object as *mut usize) = dispatch };
                true
            }
        }
    }

    fn record_image_layouts(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        images: &[Placement<ImageRequest>],
        forward: bool,
    ) {
        let mut start = 0usize;
        while start < images.len() {
            let request = images[start].request;
            let mut end = start + 1;
            while end < images.len() && images[end].request.id == request.id {
                end += 1;
            }
            start = end;
            let aspects = if request.format.aspect_bytes(ImageAspect::Depth).is_some()
                && request.format.aspect_bytes(ImageAspect::Stencil).is_some()
            {
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
            } else {
                aspect_flags(request.aspect)
            };
            let range = vk::ImageSubresourceRange::default()
                .aspect_mask(aspects)
                .base_mip_level(0)
                .level_count(vk::REMAINING_MIP_LEVELS)
                .base_array_layer(0)
                .layer_count(vk::REMAINING_ARRAY_LAYERS);
            let capture_layout = vk::ImageLayout::from_raw(request.layout as i32);
            let transfer = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
            let (old, new, source_access, destination_access) = if forward {
                (
                    capture_layout,
                    transfer,
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                )
            } else {
                (
                    transfer,
                    capture_layout,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                )
            };
            let barrier = vk::ImageMemoryBarrier::default()
                .old_layout(old)
                .new_layout(new)
                .src_access_mask(source_access)
                .dst_access_mask(destination_access)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(request.image)
                .subresource_range(range);
            let (source_scope, destination_scope) = if forward {
                (
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::PipelineStageFlags::TRANSFER,
                )
            } else {
                (
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                )
            };
            unsafe {
                device.cmd_pipeline_barrier(
                    command_buffer,
                    source_scope,
                    destination_scope,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    &[barrier],
                )
            };
        }
    }

    fn record_image_copy(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        staging: vk::Buffer,
        placement: &Placement<ImageRequest>,
    ) {
        let request = placement.request;
        let aspect = aspect_flags(request.aspect);
        let extent = mip_extent(request.extent, placement.mip_level);
        let region = vk::BufferImageCopy::default()
            .buffer_offset(placement.offset)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect)
                    .mip_level(placement.mip_level)
                    .base_array_layer(placement.array_layer)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: extent[0],
                height: extent[1],
                depth: extent[2],
            });
        unsafe {
            device.cmd_copy_image_to_buffer(
                command_buffer,
                request.image,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                staging,
                &[region],
            )
        };
    }

    fn read(
        &self,
        device: &ash::Device,
        staging: &Staging,
        total: u64,
        buffers: &[Placement<BufferRequest>],
        images: &[Placement<ImageRequest>],
        warnings: &mut Vec<String>,
    ) -> Vec<Content> {
        let memory = staging.memory;
        if let Err(error) = unsafe { device.queue_wait_idle(self.queue) } {
            warnings.push(format!("content snapshot queue wait failed: {error}"));
            return Vec::new();
        }
        let pointer =
            match unsafe { device.map_memory(memory, 0, total, vk::MemoryMapFlags::empty()) } {
                Ok(pointer) => pointer,
                Err(error) => {
                    warnings.push(format!("content snapshot staging map failed: {error}"));
                    return Vec::new();
                }
            };
        if !staging.host_coherent {
            let range = vk::MappedMemoryRange::default()
                .memory(memory)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            if let Err(error) = unsafe { device.invalidate_mapped_memory_ranges(&[range]) } {
                warnings.push(format!(
                    "content snapshot staging invalidate failed: {error}"
                ));
            }
        }
        let contents = collect(pointer, buffers, images);
        unsafe { device.unmap_memory(memory) };
        contents
    }
}

impl Staging {
    fn create(
        device: &ash::Device,
        snapshot: &Snapshot,
        total: u64,
        warnings: &mut Vec<String>,
    ) -> Option<Staging> {
        let buffer_info = vk::BufferCreateInfo::default()
            .size(total)
            .usage(vk::BufferUsageFlags::TRANSFER_DST)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = match unsafe { device.create_buffer(&buffer_info, None) } {
            Ok(buffer) => buffer,
            Err(error) => {
                warnings.push(format!("content snapshot staging buffer failed: {error}"));
                return None;
            }
        };
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let properties = snapshot.memory_properties();
        let selected = properties.memory_types[..properties.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(index, _)| requirements.memory_type_bits & (1 << index) != 0)
            .find(|(_, memory_type)| {
                memory_type
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::HOST_VISIBLE)
            })
            .map(|(index, memory_type)| {
                (
                    index as u32,
                    memory_type
                        .property_flags
                        .contains(vk::MemoryPropertyFlags::HOST_COHERENT),
                )
            });
        let Some((memory_type_index, host_coherent)) = selected else {
            warnings.push(
                "content snapshot found no host visible memory for its staging buffer".to_owned(),
            );
            unsafe { device.destroy_buffer(buffer, None) };
            return None;
        };
        let allocate_info = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size)
            .memory_type_index(memory_type_index);
        let memory = match unsafe { device.allocate_memory(&allocate_info, None) } {
            Ok(memory) => memory,
            Err(error) => {
                warnings.push(format!("content snapshot staging memory failed: {error}"));
                unsafe { device.destroy_buffer(buffer, None) };
                return None;
            }
        };
        match unsafe { device.bind_buffer_memory(buffer, memory, 0) } {
            Ok(()) => Some(Staging {
                buffer,
                memory,
                host_coherent,
            }),
            Err(error) => {
                warnings.push(format!("content snapshot staging bind failed: {error}"));
                unsafe {
                    device.free_memory(memory, None);
                    device.destroy_buffer(buffer, None);
                }
                None
            }
        }
    }
}

impl Snapshot {
    fn memory_properties(&self) -> vk::PhysicalDeviceMemoryProperties {
        let mut properties = vk::PhysicalDeviceMemoryProperties::default();
        unsafe {
            (self.instance.get_physical_device_memory_properties)(
                self.physical_device,
                &mut properties,
            )
        };
        properties
    }
}

fn collect(
    pointer: *mut c_void,
    buffers: &[Placement<BufferRequest>],
    images: &[Placement<ImageRequest>],
) -> Vec<Content> {
    let base = pointer.cast::<u8>();
    let mut contents = Vec::with_capacity(buffers.len() + images.len());
    for placement in buffers {
        let data = unsafe {
            std::slice::from_raw_parts(base.add(placement.offset as usize), placement.size as usize)
        };
        contents.push(Content::Buffer {
            buffer: placement.request.id,
            data: data.to_vec(),
        });
    }
    let mut start = 0usize;
    while start < images.len() {
        let request = images[start].request;
        let mut end = start + 1;
        while end < images.len() && images[end].request.id == request.id {
            end += 1;
        }
        let mut layers = Vec::with_capacity(end - start);
        for placement in &images[start..end] {
            let data = unsafe {
                std::slice::from_raw_parts(
                    base.add(placement.offset as usize),
                    placement.size as usize,
                )
            };
            let extent = mip_extent(request.extent, placement.mip_level);
            layers.push(ContentLayer {
                mip_level: placement.mip_level,
                array_layer: placement.array_layer,
                aspect: placement.request.aspect,
                row_pitch: placement
                    .request
                    .format
                    .aspect_row_pitch(extent[0], placement.request.aspect)
                    .expect("lampas image request uses a supported aspect"),
                data: data.to_vec(),
            });
        }
        contents.push(Content::Image {
            image: request.id,
            format: request.format,
            extent: request.extent,
            layers,
        });
        start = end;
    }
    contents
}

pub fn mip_extent(extent: [u32; 3], mip_level: u32) -> [u32; 3] {
    let shift = |value: u32| (value >> mip_level).max(1);
    [shift(extent[0]), shift(extent[1]), shift(extent[2])]
}

fn align(value: u64) -> u64 {
    value.div_ceil(SUBRESOURCE_ALIGNMENT) * SUBRESOURCE_ALIGNMENT
}

fn aspect_flags(aspect: ImageAspect) -> vk::ImageAspectFlags {
    match aspect {
        ImageAspect::Color => vk::ImageAspectFlags::COLOR,
        ImageAspect::Depth => vk::ImageAspectFlags::DEPTH,
        ImageAspect::Stencil => vk::ImageAspectFlags::STENCIL,
    }
}
