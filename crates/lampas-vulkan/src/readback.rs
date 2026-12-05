use std::collections::{BTreeMap, BTreeSet};
use std::ffi::c_void;
use std::sync::Arc;

use ash::vk::{self, Handle};
use lampas_core::ObjectId;
use lampas_image::{ImageAspect, PixelFormat};
use lampas_model::vulkan::layout::{
    LayoutRange, REMAINING_ARRAY_LAYERS, REMAINING_MIP_LEVELS, UNDEFINED_LAYOUT,
};
use lampas_model::vulkan::{
    Content, ContentLayer, ContentSamples, ContentStage, ResolveMode, SubresourceRange,
};

use crate::ffi::{DeviceNext, InstanceNext};
use crate::memory::HostMemory;
use crate::state::DeviceFeatures;

const SUBRESOURCE_ALIGNMENT: u64 = 16;
const STAGING_BLOCK_BYTES: u64 = 256 * 1024 * 1024;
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

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Route {
    Device,
    Host,
}

#[derive(Clone)]
pub struct ImageRequest {
    pub id: ObjectId,
    pub image: vk::Image,
    pub vk_format: vk::Format,
    pub format: PixelFormat,
    pub aspect: ImageAspect,
    pub extent: [u32; 3],
    pub mip_levels: u32,
    pub array_layers: u32,
    pub samples: u32,
    pub device: Vec<LayoutRange>,
    pub host: Vec<LayoutRange>,
    pub memory: Option<HostMemory>,
    pub subresources: Option<Arc<lampas_model::vulkan::LinearImageMemory>>,
}

impl ImageRequest {
    fn content_layouts(&self) -> impl Iterator<Item = LayoutRange> + '_ {
        self.device.iter().chain(self.host.iter()).copied()
    }
}

pub struct Snapshot {
    pub device: vk::Device,
    pub next: Arc<DeviceNext>,
    pub instance: InstanceNext,
    pub physical_device: vk::PhysicalDevice,
    pub queue: vk::Queue,
    pub family: u32,
    pub set_device_loader_data: Option<crate::ffi::SetDeviceLoaderData>,
    pub features: DeviceFeatures,
    pub buffers: Vec<BufferRequest>,
    pub images: Vec<ImageRequest>,
}

pub struct Captured {
    pub content: Content,
    pub layouts: Vec<LayoutRange>,
    pub complete: bool,
}

pub struct CaptureJob {
    pub snapshots: Vec<Snapshot>,
    pub warnings: Vec<String>,
    pub stage: ContentStage,
}

impl CaptureJob {
    pub fn execute(&self) -> (Vec<Captured>, Vec<String>) {
        let mut warnings = self.warnings.clone();
        let mut captured = Vec::new();
        for snapshot in &self.snapshots {
            captured.extend(snapshot.execute(&mut warnings));
        }
        (captured, warnings)
    }
}

#[derive(Clone, Copy)]
struct Placement<T> {
    request: T,
    route: Route,
    mip_level: u32,
    array_layer: u32,
    offset: u64,
    size: u64,
    block: usize,
    block_offset: u64,
}

struct ImageGroup<'a> {
    request: &'a ImageRequest,
    placements: Vec<&'a Placement<ImageRequest>>,
    aspects: Vec<ImageAspect>,
    device: Vec<LayoutRange>,
    host: Vec<LayoutRange>,
}

impl ImageGroup<'_> {
    fn has_device(&self) -> bool {
        !self.device.is_empty()
    }

    fn route(&self, route: Route) -> impl Iterator<Item = &Placement<ImageRequest>> {
        self.placements
            .iter()
            .filter(move |placement| placement.route == route)
            .copied()
    }

    fn contents(&self) -> Vec<LayoutRange> {
        let mut layouts: Vec<LayoutRange> = self
            .placements
            .iter()
            .flat_map(|placement| placement.request.content_layouts())
            .collect();
        layouts.sort_by_key(layout_key);
        layouts.dedup();
        layouts
    }
}

fn layout_key(layout: &LayoutRange) -> (u32, u32, u32) {
    (
        layout.range.aspect,
        layout.range.base_mip_level,
        layout.range.base_array_layer,
    )
}

struct Staging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    host_coherent: bool,
    size: u64,
}

struct ResolveTarget {
    image: vk::Image,
    memory: vk::DeviceMemory,
    views: BTreeMap<(u32, u32), (vk::ImageView, vk::ImageView)>,
    depth: bool,
}

impl Snapshot {
    fn execute(&self, warnings: &mut Vec<String>) -> Vec<Captured> {
        let (mut buffers, mut images, total) = self.plan();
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
        let mut packer = Packer::default();
        packer.assign(buffers.iter_mut());
        packer.assign(
            images
                .iter_mut()
                .filter(|placement| placement.route == Route::Device),
        );
        let groups = group_images(&images);
        let mut targets = BTreeMap::new();
        for (id, group) in &groups {
            if group.request.samples <= 1 || !group.has_device() {
                continue;
            }
            match self.create_resolve_target(&device, group, warnings) {
                Some(target) => {
                    targets.insert(*id, target);
                }
                None => {
                    warnings.push(format!(
                        "image #{id} is multisampled with {samples} samples and lampas could not create a resolve target for it",
                        samples = group.request.samples
                    ));
                }
            }
        }
        let mut image_data: BTreeMap<(ObjectId, usize), Vec<u8>> = BTreeMap::new();
        let mut recorded = BTreeSet::new();
        let Some(buffer_data) = self.device_content(
            &device,
            &packer.blocks,
            &buffers,
            &groups,
            &targets,
            &mut image_data,
            &mut recorded,
            warnings,
        ) else {
            for target in targets.into_values() {
                self.destroy_resolve_target(&device, target);
            }
            return Vec::new();
        };
        self.host_content(&device, &groups, &mut image_data, warnings);
        let captured = collect(
            buffer_data,
            image_data,
            &buffers,
            &groups,
            &targets,
            self.features,
        );
        for target in targets.into_values() {
            self.destroy_resolve_target(&device, target);
        }
        captured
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
                route: Route::Device,
                mip_level: 0,
                array_layer: 0,
                offset,
                size,
                block: 0,
                block_offset: 0,
            });
            offset = align(offset + size);
        }
        let mut images = Vec::new();
        for request in &self.images {
            let routes = [
                (Route::Device, request.device.as_slice()),
                (Route::Host, request.host.as_slice()),
            ];
            for (route, layouts) in routes {
                for layout in layouts {
                    let mip_end = resolve_count(
                        layout.range.base_mip_level,
                        layout.range.level_count,
                        request.mip_levels,
                        REMAINING_MIP_LEVELS,
                    );
                    let layer_end = resolve_count(
                        layout.range.base_array_layer,
                        layout.range.layer_count,
                        request.array_layers,
                        REMAINING_ARRAY_LAYERS,
                    );
                    for mip_level in layout.range.base_mip_level..mip_end {
                        let size = request
                            .format
                            .aspect_size_of_extent(
                                mip_extent(request.extent, mip_level),
                                1,
                                1,
                                request.aspect,
                            )
                            .expect("lampas image request uses a supported aspect");
                        for array_layer in layout.range.base_array_layer..layer_end {
                            images.push(Placement {
                                request: request.clone(),
                                route,
                                mip_level,
                                array_layer,
                                offset,
                                size,
                                block: 0,
                                block_offset: 0,
                            });
                            offset = align(offset + size);
                        }
                    }
                }
            }
        }
        (buffers, images, offset)
    }

    fn device_content(
        &self,
        device: &ash::Device,
        blocks: &[Block],
        buffers: &[Placement<BufferRequest>],
        groups: &BTreeMap<ObjectId, ImageGroup<'_>>,
        targets: &BTreeMap<ObjectId, ResolveTarget>,
        image_data: &mut BTreeMap<(ObjectId, usize), Vec<u8>>,
        recorded: &mut BTreeSet<(ObjectId, usize)>,
        warnings: &mut Vec<String>,
    ) -> Option<Vec<Vec<u8>>> {
        let stagings = Staging::create_all(device, self, blocks, warnings)?;
        let execution = self.record_device(
            device, &stagings, buffers, groups, targets, recorded, warnings,
        );
        let buffer_data = match execution {
            Execution::Done => {
                let read = self.read_device(
                    device, &stagings, buffers, groups, recorded, image_data, warnings,
                );
                for staging in stagings {
                    unsafe {
                        device.destroy_buffer(staging.buffer, None);
                        device.free_memory(staging.memory, None);
                    }
                }
                read?
            }
            Execution::Failed => {
                warnings.push(format!(
                    "content snapshot on vk device 0x{:x} failed to execute",
                    self.device.as_raw()
                ));
                for staging in stagings {
                    unsafe {
                        device.destroy_buffer(staging.buffer, None);
                        device.free_memory(staging.memory, None);
                    }
                }
                return None;
            }
            Execution::Unsafe => {
                warnings.push(format!(
                    "content snapshot on vk device 0x{:x} left its staging resources allocated because the queue did not drain",
                    self.device.as_raw()
                ));
                return None;
            }
        };
        Some(buffer_data)
    }

    fn record_device(
        &self,
        device: &ash::Device,
        stagings: &[Staging],
        buffers: &[Placement<BufferRequest>],
        groups: &BTreeMap<ObjectId, ImageGroup<'_>>,
        targets: &BTreeMap<ObjectId, ResolveTarget>,
        copied: &mut BTreeSet<(ObjectId, usize)>,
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
                    .dst_offset(placement.block_offset)
                    .size(placement.size);
                unsafe {
                    device.cmd_copy_buffer(
                        command_buffer,
                        placement.request.buffer,
                        stagings[placement.block].buffer,
                        &[region],
                    )
                };
            }
            for (id, group) in groups {
                if !group.has_device() {
                    continue;
                }
                if group.request.samples <= 1 {
                    self.record_single_sample(device, command_buffer, stagings, group);
                    record_placements(copied, *id, group, Route::Device);
                } else if let Some(target) = targets.get(id) {
                    self.record_resolve(device, command_buffer, stagings, group, target, warnings);
                    record_placements(copied, *id, group, Route::Device);
                } else {
                    warnings.push(format!(
                        "image #{id} is multisampled and its content was not captured because lampas could not build a resolve target for it"
                    ));
                }
            }
            recorded = unsafe { device.end_command_buffer(command_buffer) }.is_ok();
        }
        let mut execution = Execution::Done;
        if recorded {
            let submit = vk::SubmitInfo::default().command_buffers(&command_buffers);
            let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) };
            match fence {
                Ok(fence) => {
                    let submitted =
                        unsafe { device.queue_submit(self.queue, &[submit], fence) }.is_ok();
                    if !submitted {
                        warnings.push("content snapshot could not be submitted".to_owned());
                        execution = Execution::Failed;
                    } else if unsafe {
                        device.wait_for_fences(&[fence], true, FENCE_TIMEOUT_NANOSECONDS)
                    }
                    .is_err()
                    {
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
                Err(error) => {
                    warnings.push(format!("content snapshot fence failed: {error}"));
                    execution = if unsafe { device.queue_wait_idle(self.queue) }.is_ok() {
                        Execution::Failed
                    } else {
                        Execution::Unsafe
                    };
                }
            }
        } else {
            warnings.push("content snapshot command buffer could not be recorded".to_owned());
            execution = Execution::Failed;
        }
        if execution != Execution::Unsafe {
            unsafe {
                device.free_command_buffers(pool, &command_buffers);
                device.destroy_command_pool(pool, None);
            }
        }
        execution
    }

    fn record_single_sample(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        stagings: &[Staging],
        group: &ImageGroup<'_>,
    ) {
        self.record_group_layouts(
            device,
            command_buffer,
            group,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            true,
        );
        for placement in group.route(Route::Device) {
            self.record_image_copy(device, command_buffer, stagings, placement);
        }
        self.record_group_layouts(
            device,
            command_buffer,
            group,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            false,
        );
    }

    fn record_resolve(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        stagings: &[Staging],
        group: &ImageGroup<'_>,
        target: &ResolveTarget,
        warnings: &mut Vec<String>,
    ) {
        let request = group.request;
        let source_layout = if target.depth {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL
        };
        self.record_group_layouts(device, command_buffer, group, source_layout, true);
        let target_layout = if target.depth {
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL
        } else {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL
        };
        barrier(
            device,
            command_buffer,
            target.image,
            vk::ImageLayout::UNDEFINED,
            target_layout,
            full_range(
                aspect_bits(&group.aspects),
                request.mip_levels,
                request.array_layers,
            ),
            vk::AccessFlags::empty(),
            vk::AccessFlags::MEMORY_WRITE,
        );
        if target.depth {
            for placement in group.route(Route::Device) {
                self.record_depth_resolve(command_buffer, group, target, placement, warnings);
            }
        } else {
            for placement in group.route(Route::Device) {
                let extent = mip_extent(request.extent, placement.mip_level);
                let region = vk::ImageResolve::default()
                    .src_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(placement.mip_level)
                            .base_array_layer(placement.array_layer)
                            .layer_count(1),
                    )
                    .src_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                    .dst_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::COLOR)
                            .mip_level(placement.mip_level)
                            .base_array_layer(placement.array_layer)
                            .layer_count(1),
                    )
                    .dst_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                    .extent(vk::Extent3D {
                        width: extent[0],
                        height: extent[1],
                        depth: extent[2],
                    });
                unsafe {
                    device.cmd_resolve_image(
                        command_buffer,
                        request.image,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        target.image,
                        vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                        &[region],
                    );
                }
            }
        }
        barrier(
            device,
            command_buffer,
            target.image,
            target_layout,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            full_range(
                aspect_bits(&group.aspects),
                request.mip_levels,
                request.array_layers,
            ),
            vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::TRANSFER_READ,
        );
        for placement in group.route(Route::Device) {
            let mut resolved = (*placement).clone();
            resolved.request.image = target.image;
            self.record_image_copy(device, command_buffer, stagings, &resolved);
        }
        self.record_group_layouts(device, command_buffer, group, source_layout, false);
    }

    fn record_depth_resolve(
        &self,
        command_buffer: vk::CommandBuffer,
        group: &ImageGroup<'_>,
        target: &ResolveTarget,
        placement: &Placement<ImageRequest>,
        warnings: &mut Vec<String>,
    ) {
        let (Some(begin_rendering), Some(end_rendering)) =
            (self.next.cmd_begin_rendering, self.next.cmd_end_rendering)
        else {
            warnings.push(
                "depth stencil resolve needs vkCmdBeginRendering, which this device does not provide"
                    .to_owned(),
            );
            return;
        };
        let request = group.request;
        let extent = mip_extent(request.extent, placement.mip_level);
        let Some((source_view, target_view)) = target
            .views
            .get(&(placement.mip_level, placement.array_layer))
        else {
            return;
        };
        let resolve_mode = supported_resolve_mode(
            if group.aspects.contains(&ImageAspect::Depth) {
                ImageAspect::Depth
            } else {
                ImageAspect::Stencil
            },
            target_modes(self, &group.aspects),
        );
        let aspect_mask = vk::ImageAspectFlags::from_raw(aspect_bits(&group.aspects));
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(*source_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .resolve_image_view(*target_view)
            .resolve_image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .resolve_mode(vk::ResolveModeFlags::from_raw(resolve_mode.code().into()))
            .load_op(vk::AttachmentLoadOp::LOAD)
            .store_op(vk::AttachmentStoreOp::STORE);
        let mut info = vk::RenderingInfo::default()
            .render_area(vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: extent[0],
                    height: extent[1],
                },
            })
            .layer_count(1)
            .depth_attachment(&attachment);
        if aspect_mask.contains(vk::ImageAspectFlags::STENCIL) {
            info = info.stencil_attachment(&attachment);
        }
        unsafe {
            begin_rendering(command_buffer, &info);
            end_rendering(command_buffer);
        }
    }

    fn record_group_layouts(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        group: &ImageGroup<'_>,
        target: vk::ImageLayout,
        forward: bool,
    ) {
        let request = group.request;
        let aspects = aspect_bits(&group.aspects);
        let combined = !self.features.separate_depth_stencil_layouts
            && aspects == aspect_flag(ImageAspect::Depth) | aspect_flag(ImageAspect::Stencil);
        let ranges = &group.device;
        for layout in ranges {
            let mut range = layout.range;
            if combined {
                if range.aspect != aspect_flag(ImageAspect::Depth) {
                    continue;
                }
                range.aspect = aspects;
            }
            let recorded = image_layout(layout.layout);
            let (old, new, source_access, destination_access) = if forward {
                (
                    recorded,
                    target,
                    vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::MEMORY_WRITE,
                )
            } else {
                (
                    target,
                    recorded,
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                )
            };
            barrier(
                device,
                command_buffer,
                request.image,
                old,
                new,
                concrete_range(&range, request.mip_levels, request.array_layers),
                source_access,
                destination_access,
            );
        }
    }

    fn record_image_copy(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        stagings: &[Staging],
        placement: &Placement<ImageRequest>,
    ) {
        let request = placement.request.clone();
        let extent = mip_extent(request.extent, placement.mip_level);
        let region = vk::BufferImageCopy::default()
            .buffer_offset(placement.block_offset)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(aspect_flags(request.aspect))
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
                stagings[placement.block].buffer,
                &[region],
            )
        };
    }

    fn create_resolve_target(
        &self,
        device: &ash::Device,
        group: &ImageGroup<'_>,
        warnings: &mut Vec<String>,
    ) -> Option<ResolveTarget> {
        let request = group.request;
        let depth = group
            .aspects
            .iter()
            .any(|aspect| *aspect != ImageAspect::Color);
        if depth {
            if !self.features.supports_depth_resolve() {
                warnings.push(format!(
                    "image #{} is a multisampled depth or stencil attachment and the device reports no depth stencil resolve support",
                    request.id
                ));
                return None;
            }
            let needs_depth = group.aspects.contains(&ImageAspect::Depth);
            let needs_stencil = group.aspects.contains(&ImageAspect::Stencil);
            if target_modes(self, &group.aspects).empty(needs_depth, needs_stencil) {
                warnings.push(format!(
                    "image #{} is a multisampled depth or stencil attachment and the device reports no matching resolve mode",
                    request.id
                ));
                return None;
            }
        }
        let usage = if depth {
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC
        } else {
            vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC
        };
        let create = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(request.vk_format)
            .extent(vk::Extent3D {
                width: request.extent[0],
                height: request.extent[1],
                depth: request.extent[2],
            })
            .mip_levels(request.mip_levels)
            .array_layers(request.array_layers)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = match unsafe { device.create_image(&create, None) } {
            Ok(image) => image,
            Err(error) => {
                warnings.push(format!(
                    "image #{} resolve target creation failed: {error}",
                    request.id
                ));
                return None;
            }
        };
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let properties = self.memory_properties();
        let memory_type = properties.memory_types[..properties.memory_type_count as usize]
            .iter()
            .enumerate()
            .filter(|(index, _)| requirements.memory_type_bits & (1 << index) != 0)
            .find(|(_, memory_type)| {
                memory_type
                    .property_flags
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            })
            .map(|(index, _)| index as u32);
        let Some(memory_type) = memory_type else {
            warnings.push(format!(
                "image #{} resolve target found no device local memory",
                request.id
            ));
            unsafe { device.destroy_image(image, None) };
            return None;
        };
        let allocate = vk::MemoryAllocateInfo::default()
            .allocation_size(requirements.size.max(1))
            .memory_type_index(memory_type);
        let memory = match unsafe { device.allocate_memory(&allocate, None) } {
            Ok(memory) => memory,
            Err(error) => {
                warnings.push(format!(
                    "image #{} resolve target memory failed: {error}",
                    request.id
                ));
                unsafe { device.destroy_image(image, None) };
                return None;
            }
        };
        if let Err(error) = unsafe { device.bind_image_memory(image, memory, 0) } {
            warnings.push(format!(
                "image #{} resolve target bind failed: {error}",
                request.id
            ));
            unsafe {
                device.free_memory(memory, None);
                device.destroy_image(image, None);
            }
            return None;
        }
        let mut views = BTreeMap::new();
        if depth {
            let aspect_mask = vk::ImageAspectFlags::from_raw(aspect_bits(&group.aspects));
            for placement in &group.placements {
                let key = (placement.mip_level, placement.array_layer);
                if views.contains_key(&key) {
                    continue;
                }
                let source = create_view(
                    device,
                    request.image,
                    request.vk_format,
                    aspect_mask,
                    placement.mip_level,
                    placement.array_layer,
                );
                let target = create_view(
                    device,
                    image,
                    request.vk_format,
                    aspect_mask,
                    placement.mip_level,
                    placement.array_layer,
                );
                match (source, target) {
                    (Ok(source), Ok(target)) => {
                        views.insert(key, (source, target));
                    }
                    _ => {
                        warnings.push(format!(
                            "image #{} resolve views could not be created",
                            request.id
                        ));
                        for (source, target) in views.into_values() {
                            unsafe {
                                device.destroy_image_view(source, None);
                                device.destroy_image_view(target, None);
                            }
                        }
                        unsafe {
                            device.free_memory(memory, None);
                            device.destroy_image(image, None);
                        }
                        return None;
                    }
                }
            }
        }
        Some(ResolveTarget {
            image,
            memory,
            views,
            depth,
        })
    }

    fn destroy_resolve_target(&self, device: &ash::Device, target: ResolveTarget) {
        unsafe {
            for (source, resolved) in target.views.into_values() {
                device.destroy_image_view(source, None);
                device.destroy_image_view(resolved, None);
            }
            device.destroy_image(target.image, None);
            device.free_memory(target.memory, None);
        }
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

    fn read_device(
        &self,
        device: &ash::Device,
        stagings: &[Staging],
        buffers: &[Placement<BufferRequest>],
        groups: &BTreeMap<ObjectId, ImageGroup<'_>>,
        copied: &BTreeSet<(ObjectId, usize)>,
        image_data: &mut BTreeMap<(ObjectId, usize), Vec<u8>>,
        warnings: &mut Vec<String>,
    ) -> Option<Vec<Vec<u8>>> {
        let mut buffer_data: Vec<Vec<u8>> = buffers.iter().map(|_| Vec::new()).collect();
        for (block, staging) in stagings.iter().enumerate() {
            let pointer = match unsafe {
                device.map_memory(staging.memory, 0, staging.size, vk::MemoryMapFlags::empty())
            } {
                Ok(pointer) => pointer,
                Err(error) => {
                    warnings.push(format!("content snapshot staging map failed: {error}"));
                    return None;
                }
            };
            if !staging.host_coherent {
                let range = vk::MappedMemoryRange::default()
                    .memory(staging.memory)
                    .offset(0)
                    .size(vk::WHOLE_SIZE);
                if let Err(error) = unsafe { device.invalidate_mapped_memory_ranges(&[range]) } {
                    warnings.push(format!(
                        "content snapshot staging invalidate failed: {error}"
                    ));
                }
            }
            let base = pointer.cast::<u8>();
            for (index, placement) in buffers.iter().enumerate() {
                if placement.block != block {
                    continue;
                }
                buffer_data[index] = read_bytes(base, placement.block_offset, placement.size);
            }
            for (id, group) in groups {
                for (index, placement) in group.placements.iter().enumerate() {
                    if placement.route != Route::Device
                        || placement.block != block
                        || !copied.contains(&(*id, index))
                    {
                        continue;
                    }
                    image_data.insert(
                        (*id, index),
                        read_bytes(base, placement.block_offset, placement.size),
                    );
                }
            }
            unsafe { device.unmap_memory(staging.memory) };
        }
        Some(buffer_data)
    }

    fn host_content(
        &self,
        device: &ash::Device,
        groups: &BTreeMap<ObjectId, ImageGroup<'_>>,
        image_data: &mut BTreeMap<(ObjectId, usize), Vec<u8>>,
        warnings: &mut Vec<String>,
    ) {
        for (id, group) in groups {
            if group.host.is_empty() {
                continue;
            }
            let Some(host) = group.request.memory else {
                warnings.push(format!(
                    "image #{id} has no device layout yet and its memory is not host visible, so its content could not be captured"
                ));
                continue;
            };
            let Some((view, owned)) = self.map_host(device, &host, group, warnings, *id) else {
                continue;
            };
            for (index, placement) in group.placements.iter().enumerate() {
                if placement.route != Route::Host {
                    continue;
                }
                match read_host_placement(&view, &host, placement) {
                    Some(data) => {
                        image_data.insert((*id, index), data);
                    }
                    None => warnings.push(format!(
                        "image #{id} subresource mip {} layer {} could not be read from host memory",
                        placement.mip_level, placement.array_layer
                    )),
                }
            }
            if owned {
                unsafe { device.unmap_memory(host.memory) };
            }
        }
    }

    fn map_host(
        &self,
        device: &ash::Device,
        host: &HostMemory,
        group: &ImageGroup<'_>,
        warnings: &mut Vec<String>,
        id: ObjectId,
    ) -> Option<(HostView, bool)> {
        let end = group
            .placements
            .iter()
            .filter(|placement| placement.route == Route::Host)
            .filter_map(|placement| {
                let memory = placement.request.subresources.as_ref()?;
                let entry = memory.find(
                    aspect_flag(placement.request.aspect),
                    placement.mip_level,
                    placement.array_layer,
                )?;
                Some(
                    host.offset
                        .saturating_add(entry.offset)
                        .saturating_add(entry.size),
                )
            })
            .max()?;
        let start = host.offset;
        let (view, owned) = match host.mapping {
            Some(mapping) if mapping.covers(start, end.saturating_sub(start)) => (
                HostView {
                    pointer: mapping.pointer_at(start),
                    start,
                    end,
                },
                false,
            ),
            Some(_) => {
                warnings.push(format!(
                    "image #{id} lives in memory the application mapped over a range that does not cover it, so its content could not be captured"
                ));
                return None;
            }
            None => {
                let pointer = match unsafe {
                    device.map_memory(host.memory, 0, host.size, vk::MemoryMapFlags::empty())
                } {
                    Ok(pointer) => pointer,
                    Err(error) => {
                        warnings.push(format!(
                            "image #{id} host memory could not be mapped: {error}"
                        ));
                        return None;
                    }
                };
                (
                    HostView {
                        pointer: pointer.cast::<u8>(),
                        start: 0,
                        end: host.size,
                    },
                    true,
                )
            }
        };
        if !host.coherent {
            let range = vk::MappedMemoryRange::default()
                .memory(host.memory)
                .offset(0)
                .size(vk::WHOLE_SIZE);
            if let Err(error) = unsafe { device.invalidate_mapped_memory_ranges(&[range]) } {
                warnings.push(format!(
                    "image #{id} host memory invalidate failed: {error}"
                ));
            }
        }
        Some((view, owned))
    }
}

fn read_bytes(base: *const u8, offset: u64, size: u64) -> Vec<u8> {
    unsafe { std::slice::from_raw_parts(base.add(offset as usize), size as usize) }.to_vec()
}

fn record_placements(
    copied: &mut BTreeSet<(ObjectId, usize)>,
    id: ObjectId,
    group: &ImageGroup<'_>,
    route: Route,
) {
    for (index, placement) in group.placements.iter().enumerate() {
        if placement.route == route {
            copied.insert((id, index));
        }
    }
}

struct HostView {
    pointer: *const u8,
    start: u64,
    end: u64,
}

impl HostView {
    fn bytes(&self, offset: u64, size: u64) -> Option<&[u8]> {
        if offset < self.start || offset.saturating_add(size) > self.end {
            return None;
        }
        let delta = usize::try_from(offset - self.start).ok()?;
        let length = usize::try_from(size).ok()?;
        Some(unsafe { std::slice::from_raw_parts(self.pointer.add(delta), length) })
    }
}

fn read_host_placement(
    view: &HostView,
    host: &HostMemory,
    placement: &Placement<ImageRequest>,
) -> Option<Vec<u8>> {
    let request = &placement.request;
    let memory = request.subresources.as_ref()?;
    let entry = memory.find(
        aspect_flag(request.aspect),
        placement.mip_level,
        placement.array_layer,
    )?;
    let extent = mip_extent(request.extent, placement.mip_level);
    let block = request.format.block();
    let pitch = u64::from(request.format.aspect_row_pitch(extent[0], request.aspect)?);
    let rows = u64::from(extent[1].div_ceil(block.height));
    let slices = u64::from(extent[2]);
    let mut data = Vec::with_capacity(usize::try_from(pitch * rows * slices).ok()?);
    for slice in 0..slices {
        for row in 0..rows {
            let offset = host
                .offset
                .saturating_add(entry.offset)
                .saturating_add(slice.saturating_mul(entry.depth_pitch))
                .saturating_add(row.saturating_mul(entry.row_pitch));
            data.extend_from_slice(view.bytes(offset, pitch)?);
        }
    }
    Some(data)
}

#[derive(Clone, Copy, Default)]
struct Block {
    base: u64,
    size: u64,
}

#[derive(Default)]
struct Packer {
    blocks: Vec<Block>,
}

impl Packer {
    fn assign<'a, T: 'a>(&mut self, placements: impl Iterator<Item = &'a mut Placement<T>>) {
        for placement in placements {
            let overflow = self
                .blocks
                .last()
                .is_some_and(|block| block.size + placement.size > STAGING_BLOCK_BYTES);
            if self.blocks.is_empty() || overflow {
                self.blocks.push(Block {
                    base: placement.offset,
                    size: 0,
                });
            }
            let block_index = self.blocks.len() - 1;
            let block = self.blocks.last_mut().expect("lampas staging block exists");
            placement.block = block_index;
            placement.block_offset = placement.offset - block.base;
            block.size = placement.block_offset + placement.size;
        }
    }
}

fn create_view(
    device: &ash::Device,
    image: vk::Image,
    format: vk::Format,
    aspects: vk::ImageAspectFlags,
    mip_level: u32,
    array_layer: u32,
) -> Result<vk::ImageView, vk::Result> {
    unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(format)
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(aspects)
                        .base_mip_level(mip_level)
                        .level_count(1)
                        .base_array_layer(array_layer)
                        .layer_count(1),
                ),
            None,
        )
    }
}

impl Staging {
    fn create_all(
        device: &ash::Device,
        snapshot: &Snapshot,
        blocks: &[Block],
        warnings: &mut Vec<String>,
    ) -> Option<Vec<Staging>> {
        let mut stagings = Vec::with_capacity(blocks.len());
        for block in blocks {
            match Staging::create(device, snapshot, block, warnings) {
                Some(staging) => stagings.push(staging),
                None => {
                    for staging in stagings {
                        unsafe {
                            device.destroy_buffer(staging.buffer, None);
                            device.free_memory(staging.memory, None);
                        }
                    }
                    return None;
                }
            }
        }
        Some(stagings)
    }

    fn create(
        device: &ash::Device,
        snapshot: &Snapshot,
        block: &Block,
        warnings: &mut Vec<String>,
    ) -> Option<Staging> {
        let buffer_info = vk::BufferCreateInfo::default()
            .size(block.size.max(1))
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
                size: block.size.max(1),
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

fn group_images<'a>(
    placements: &'a [Placement<ImageRequest>],
) -> BTreeMap<ObjectId, ImageGroup<'a>> {
    let mut groups: BTreeMap<ObjectId, ImageGroup<'a>> = BTreeMap::new();
    for placement in placements {
        let group = groups
            .entry(placement.request.id)
            .or_insert_with(|| ImageGroup {
                request: &placement.request,
                placements: Vec::new(),
                aspects: Vec::new(),
                device: Vec::new(),
                host: Vec::new(),
            });
        if !group.aspects.contains(&placement.request.aspect) {
            group.aspects.push(placement.request.aspect);
        }
        for layout in &placement.request.device {
            if !group.device.contains(layout) {
                group.device.push(*layout);
            }
        }
        for layout in &placement.request.host {
            if !group.host.contains(layout) {
                group.host.push(*layout);
            }
        }
        group.placements.push(placement);
    }
    for group in groups.values_mut() {
        group.device.sort_by_key(layout_key);
        group.host.sort_by_key(layout_key);
    }
    groups
}

fn collect(
    buffer_data: Vec<Vec<u8>>,
    mut image_data: BTreeMap<(ObjectId, usize), Vec<u8>>,
    buffers: &[Placement<BufferRequest>],
    groups: &BTreeMap<ObjectId, ImageGroup<'_>>,
    targets: &BTreeMap<ObjectId, ResolveTarget>,
    features: DeviceFeatures,
) -> Vec<Captured> {
    let mut captured = Vec::with_capacity(buffers.len() + groups.len());
    for (placement, data) in buffers.iter().zip(buffer_data) {
        captured.push(Captured {
            complete: data.len() as u64 == placement.size,
            content: Content::Buffer {
                buffer: placement.request.id,
                data,
            },
            layouts: Vec::new(),
        });
    }
    for (id, group) in groups {
        let request = group.request;
        let complete = group
            .placements
            .iter()
            .enumerate()
            .all(|(index, _)| image_data.contains_key(&(*id, index)));
        let mut layers = Vec::with_capacity(group.placements.len());
        for (index, placement) in group.placements.iter().enumerate() {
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
                data: image_data.remove(&(*id, index)).unwrap_or_default(),
            });
        }
        let resolved = targets.contains_key(id);
        let samples = if !resolved {
            if request.samples <= 1 {
                ContentSamples::Single
            } else {
                ContentSamples::Sampled {
                    samples: request.samples,
                }
            }
        } else {
            ContentSamples::Resolved(resolve_mode_for(
                request.aspect,
                request.samples,
                ResolveModes::of(features, &group.aspects),
            ))
        };
        captured.push(Captured {
            content: Content::Image {
                image: *id,
                format: request.format,
                extent: request.extent,
                source_samples: request.samples,
                samples,
                layers,
            },
            layouts: group.contents(),
            complete,
        });
    }
    captured
}

pub fn mip_extent(extent: [u32; 3], mip_level: u32) -> [u32; 3] {
    let shift = |value: u32| (value >> mip_level).max(1);
    [shift(extent[0]), shift(extent[1]), shift(extent[2])]
}

fn target_modes(snapshot: &Snapshot, aspects: &[ImageAspect]) -> ResolveModes {
    ResolveModes::of(snapshot.features, aspects)
}

struct ResolveModes {
    depth: Option<u32>,
    stencil: Option<u32>,
}

impl ResolveModes {
    fn of(features: DeviceFeatures, aspects: &[ImageAspect]) -> Self {
        Self {
            depth: aspects
                .contains(&ImageAspect::Depth)
                .then_some(features.depth_resolve_modes),
            stencil: aspects
                .contains(&ImageAspect::Stencil)
                .then_some(features.stencil_resolve_modes),
        }
    }

    fn empty(self, needs_depth: bool, needs_stencil: bool) -> bool {
        (needs_depth && self.depth.unwrap_or(0) == 0)
            || (needs_stencil && self.stencil.unwrap_or(0) == 0)
    }
}

fn resolve_mode_for(aspect: ImageAspect, samples: u32, modes: ResolveModes) -> ResolveMode {
    match aspect {
        ImageAspect::Color => {
            if samples > 1 {
                ResolveMode::Average
            } else {
                ResolveMode::SampleZero
            }
        }
        ImageAspect::Depth | ImageAspect::Stencil => supported_resolve_mode(aspect, modes),
    }
}

fn supported_resolve_mode(aspect: ImageAspect, modes: ResolveModes) -> ResolveMode {
    let available = match aspect {
        ImageAspect::Depth => modes.depth,
        ImageAspect::Stencil => modes.stencil,
        ImageAspect::Color => None,
    }
    .unwrap_or(0);
    for (flag, mode) in [
        (vk::ResolveModeFlags::MIN, ResolveMode::Minimum),
        (vk::ResolveModeFlags::MAX, ResolveMode::Maximum),
        (vk::ResolveModeFlags::SAMPLE_ZERO, ResolveMode::SampleZero),
        (vk::ResolveModeFlags::AVERAGE, ResolveMode::Average),
    ] {
        if available & flag.as_raw() != 0 {
            return mode;
        }
    }
    ResolveMode::SampleZero
}

fn resolve_count(base: u32, count: u32, limit: u32, remaining: u32) -> u32 {
    if count == remaining {
        limit
    } else {
        base.saturating_add(count).min(limit)
    }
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

fn aspect_flag(aspect: ImageAspect) -> u32 {
    lampas_model::vulkan::layout::aspect_flag(aspect)
}

fn aspect_bits(aspects: &[ImageAspect]) -> u32 {
    aspects.iter().map(|aspect| aspect_flag(*aspect)).sum()
}

fn image_layout(layout: u32) -> vk::ImageLayout {
    if layout == UNDEFINED_LAYOUT {
        vk::ImageLayout::UNDEFINED
    } else {
        vk::ImageLayout::from_raw(layout as i32)
    }
}

fn full_range(aspects: u32, mip_levels: u32, array_layers: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::from_raw(aspects))
        .base_mip_level(0)
        .level_count(mip_levels)
        .base_array_layer(0)
        .layer_count(array_layers)
}

fn concrete_range(
    range: &SubresourceRange,
    mip_levels: u32,
    array_layers: u32,
) -> vk::ImageSubresourceRange {
    let base_mip_level = range.base_mip_level.min(mip_levels.max(1) - 1);
    let base_array_layer = range.base_array_layer.min(array_layers.max(1) - 1);
    let mip_end = resolve_count(
        base_mip_level,
        range.level_count,
        mip_levels,
        REMAINING_MIP_LEVELS,
    )
    .max(base_mip_level + 1)
    .min(mip_levels.max(1));
    let layer_end = resolve_count(
        base_array_layer,
        range.layer_count,
        array_layers,
        REMAINING_ARRAY_LAYERS,
    )
    .max(base_array_layer + 1)
    .min(array_layers.max(1));
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::from_raw(range.aspect))
        .base_mip_level(base_mip_level)
        .level_count(mip_end - base_mip_level)
        .base_array_layer(base_array_layer)
        .layer_count(layer_end - base_array_layer)
}

fn barrier(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    range: vk::ImageSubresourceRange,
    source_access: vk::AccessFlags,
    destination_access: vk::AccessFlags,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_access_mask(source_access)
        .dst_access_mask(destination_access)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range);
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        )
    };
}
