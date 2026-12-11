use std::collections::{BTreeMap, HashMap, HashSet};

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::layout::{ALL_ASPECTS, aspect_mask, single_aspect_layout};
use lampas_model::vulkan::{
    Command, Content, ContentSnapshot, LayoutTransition, Object, SubresourceLayouts,
    SubresourceRange,
};

use crate::context::{Context, image_layout};
use crate::error::{Error, check};

const ARENA_BLOCK_BYTES: u64 = 64 * 1024 * 1024;
const ARENA_ALIGNMENT: u64 = 256;

const STORE_OP_STORE: u32 = 0;
const STORE_OP_DONT_CARE: u32 = 1;
const STORE_OP_NONE: u32 = 1_000_400_000;

pub fn preserved_store(op: u32) -> u32 {
    match op {
        STORE_OP_DONT_CARE | STORE_OP_NONE => STORE_OP_STORE,
        other => other,
    }
}
const PORTABLE: vk::MemoryPropertyFlags = vk::MemoryPropertyFlags::from_raw(
    vk::MemoryPropertyFlags::DEVICE_LOCAL.as_raw()
        | vk::MemoryPropertyFlags::HOST_VISIBLE.as_raw()
        | vk::MemoryPropertyFlags::HOST_COHERENT.as_raw()
        | vk::MemoryPropertyFlags::HOST_CACHED.as_raw()
        | vk::MemoryPropertyFlags::LAZILY_ALLOCATED.as_raw()
        | vk::MemoryPropertyFlags::PROTECTED.as_raw(),
);

fn portable_requirements(
    context: &Context,
    bits: u32,
    captured: vk::MemoryPropertyFlags,
) -> vk::MemoryPropertyFlags {
    let types = &context.memory_properties.memory_types
        [..context.memory_properties.memory_type_count as usize];
    let mut required = vk::MemoryPropertyFlags::empty();
    for candidate in [
        vk::MemoryPropertyFlags::PROTECTED,
        vk::MemoryPropertyFlags::LAZILY_ALLOCATED,
        vk::MemoryPropertyFlags::HOST_VISIBLE,
        vk::MemoryPropertyFlags::HOST_COHERENT,
        vk::MemoryPropertyFlags::HOST_CACHED,
        vk::MemoryPropertyFlags::DEVICE_LOCAL,
    ] {
        if !captured.contains(candidate) {
            continue;
        }
        let widened = required | candidate;
        if types.iter().enumerate().any(|(index, memory)| {
            bits & (1 << index) != 0 && memory.property_flags.contains(widened)
        }) {
            required = widened;
        }
    }
    required
}

struct ArenaBlock {
    memory: vk::DeviceMemory,
    cursor: u64,
    size: u64,
    linear: Option<bool>,
}

#[derive(Default)]
struct Arena {
    blocks: BTreeMap<(u32, bool), Vec<ArenaBlock>>,
}

impl Arena {
    fn allocate(
        &mut self,
        context: &Context,
        bits: u32,
        size: u64,
        alignment: u64,
        linear: bool,
        device_address: bool,
    ) -> Result<(vk::DeviceMemory, u64), Error> {
        let memory_type = context
            .find_memory_type(
                bits,
                vk::MemoryPropertyFlags::empty(),
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .ok_or(Error::MemoryType)?;
        let blocks = self
            .blocks
            .entry((memory_type, device_address))
            .or_default();
        let available = match blocks.last() {
            Some(block) => {
                let mut alignment = alignment.max(ARENA_ALIGNMENT);
                if block.linear.is_some_and(|previous| previous != linear) {
                    alignment = alignment.max(context.buffer_image_granularity);
                }
                let offset = align_up(block.cursor, alignment);
                (offset + size <= block.size).then_some(offset)
            }
            None => None,
        };
        match available {
            Some(offset) => {
                let block = blocks.last_mut().expect("lampas arena block exists");
                block.cursor = offset + size;
                block.linear = Some(linear);
                Ok((block.memory, offset))
            }
            None => {
                let block_size = size.max(ARENA_BLOCK_BYTES);
                let memory =
                    context.allocate_memory(block_size, memory_type, None, device_address)?;
                blocks.push(ArenaBlock {
                    memory,
                    cursor: size,
                    size: block_size,
                    linear: Some(linear),
                });
                Ok((memory, 0))
            }
        }
    }

    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            for block in std::mem::take(&mut self.blocks).into_values().flatten() {
                device.free_memory(block.memory, None);
            }
        }
    }
}

fn align_up(value: u64, alignment: u64) -> u64 {
    value.div_ceil(alignment) * alignment
}

#[derive(Clone, Copy)]
struct CapturedMemory {
    handle: vk::DeviceMemory,
    size: u64,
    memory_type: u32,
}

struct ResourceRequirement {
    requirements: vk::MemoryRequirements,
    offset: u64,
}

struct CapturedMemoryType {
    bits: u32,
    required: vk::MemoryPropertyFlags,
    captured_flags: vk::MemoryPropertyFlags,
    preferred: vk::MemoryPropertyFlags,
}

#[derive(Clone, Copy)]
enum Resource {
    Buffer(vk::Buffer),
    Image(vk::Image),
}

fn buffer_requirements(context: &Context, handle: vk::Buffer) -> (vk::MemoryRequirements, bool) {
    if !context.memory_requirements2 {
        let requirements = unsafe { context.device.get_buffer_memory_requirements(handle) };
        return (requirements, false);
    }
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut requirements = vk::MemoryRequirements2::default();
    requirements = requirements.push_next(&mut dedicated);
    let query = vk::BufferMemoryRequirementsInfo2::default().buffer(handle);
    unsafe {
        context
            .device
            .get_buffer_memory_requirements2(&query, &mut requirements)
    };
    (
        requirements.memory_requirements,
        dedicated.requires_dedicated_allocation == vk::TRUE,
    )
}

fn image_requirements(context: &Context, handle: vk::Image) -> (vk::MemoryRequirements, bool) {
    if !context.memory_requirements2 {
        let requirements = unsafe { context.device.get_image_memory_requirements(handle) };
        return (requirements, false);
    }
    let mut dedicated = vk::MemoryDedicatedRequirements::default();
    let mut requirements = vk::MemoryRequirements2::default();
    requirements = requirements.push_next(&mut dedicated);
    let query = vk::ImageMemoryRequirementsInfo2::default().image(handle);
    unsafe {
        context
            .device
            .get_image_memory_requirements2(&query, &mut requirements)
    };
    (
        requirements.memory_requirements,
        dedicated.requires_dedicated_allocation == vk::TRUE,
    )
}

fn allocate_dedicated(
    context: &Context,
    requirements: &vk::MemoryRequirements,
    resource: Resource,
    device_address: bool,
) -> Result<(vk::DeviceMemory, u64), Error> {
    let memory_type = context
        .find_memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::empty(),
            vk::MemoryPropertyFlags::DEVICE_LOCAL,
        )
        .ok_or(Error::MemoryType)?;
    let memory = match resource {
        Resource::Buffer(buffer) => {
            let dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
            context.allocate_memory(
                requirements.size.max(1),
                memory_type,
                Some(dedicated),
                device_address,
            )?
        }
        Resource::Image(image) => {
            let dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
            context.allocate_memory(
                requirements.size.max(1),
                memory_type,
                Some(dedicated),
                device_address,
            )?
        }
    };
    Ok((memory, 0))
}

pub struct AccelerationStructureResources {
    pub handle: vk::AccelerationStructureKHR,
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub size: u64,
    pub address: vk::DeviceAddress,
}

pub struct ScratchBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
    pub address: vk::DeviceAddress,
    pub capacity: u64,
    pub used: u64,
}

const SCRATCH_ALIGN: u64 = 256;

pub(crate) const fn scratch_align(value: u64) -> u64 {
    value.div_ceil(SCRATCH_ALIGN) * SCRATCH_ALIGN
}

pub struct Scene {
    devices: Vec<ash::Device>,
    accelerations: Vec<ash::khr::acceleration_structure::Device>,
    ray_tracings: Vec<ash::khr::ray_tracing_pipeline::Device>,
    owners: HashMap<ObjectId, usize>,
    capture_devices: Vec<Option<lampas_model::vulkan::PhysicalDeviceInfo>>,
    shader_object_destroys: Vec<Option<crate::context::FnDestroyShader>>,
    pub(crate) descriptor_pools: Vec<Vec<vk::DescriptorPool>>,
    scratch: Vec<Option<ScratchBuffer>>,
    temporary: Vec<Vec<AccelerationStructureResources>>,
    arenas: Vec<Arena>,
    pub dummies: Vec<DummyResources>,
    pub buffers: HashMap<ObjectId, vk::Buffer>,
    pub buffer_sizes: HashMap<ObjectId, u64>,
    pub buffer_addresses: HashMap<ObjectId, vk::DeviceAddress>,
    pub acceleration_structures: HashMap<ObjectId, AccelerationStructureResources>,
    pub ray_tracing_pipelines: HashMap<ObjectId, vk::Pipeline>,
    pub ray_tracing_handles: HashMap<ObjectId, RayTracingHandles>,
    pub texel_views: HashMap<ObjectId, vk::BufferView>,
    pub images: HashMap<ObjectId, vk::Image>,
    pub image_samples: HashMap<ObjectId, vk::SampleCountFlags>,
    pub views: HashMap<ObjectId, vk::ImageView>,
    pub view_formats: HashMap<ObjectId, vk::Format>,
    pub view_images: HashMap<ObjectId, ObjectId>,
    pub view_ranges: HashMap<ObjectId, SubresourceRange>,
    pub samplers: HashMap<ObjectId, vk::Sampler>,
    pub ycbcr_conversions: HashMap<ObjectId, vk::SamplerYcbcrConversion>,
    pub shaders: HashMap<ObjectId, vk::ShaderModule>,
    pub render_passes: HashMap<ObjectId, vk::RenderPass>,
    pub framebuffers: HashMap<ObjectId, vk::Framebuffer>,
    pub set_layouts: HashMap<ObjectId, vk::DescriptorSetLayout>,
    pub pipeline_layouts: HashMap<ObjectId, vk::PipelineLayout>,
    pub graphics_pipelines: HashMap<ObjectId, vk::Pipeline>,
    pub graphics_pipeline_variants:
        HashMap<(ObjectId, lampas_frame::history::VariantKind), vk::Pipeline>,
    pub compute_pipelines: HashMap<ObjectId, vk::Pipeline>,
    pub descriptor_sets: HashMap<(ObjectId, u64), vk::DescriptorSet>,
    pub descriptor_buffer_sets: BTreeMap<(ObjectId, u64, ObjectId, u64), vk::DescriptorSet>,
    pub descriptor_views: HashMap<(ObjectId, u64, u64, u32), vk::BufferView>,
    pub descriptor_sequences: HashMap<ObjectId, Vec<u64>>,
    pub semaphores: HashMap<ObjectId, vk::Semaphore>,
    pub query_pools: HashMap<ObjectId, Option<vk::QueryPool>>,
    pub shader_objects: HashMap<ObjectId, vk::ShaderEXT>,
    pub events: HashMap<ObjectId, vk::Event>,
    pub start_contents: BTreeMap<ObjectId, ContentSnapshot>,
    pub layouts: HashMap<ObjectId, SubresourceLayouts>,
    pub concurrent_resources: HashSet<ObjectId>,
    memories: HashMap<ObjectId, CapturedMemory>,
    timelines: HashSet<ObjectId>,
    requirements: HashMap<ObjectId, ResourceRequirement>,
    memory_resources: HashMap<ObjectId, Vec<ObjectId>>,
    dedicated_resources: HashMap<ObjectId, ObjectId>,
    owned: HashMap<ObjectId, vk::DeviceMemory>,
    reallocated_captured_memory: bool,
}

#[derive(Default)]
pub struct DummyResources {
    pub buffer: vk::Buffer,
    pub uniform_view: vk::BufferView,
    pub storage_view: vk::BufferView,
    pub image: vk::Image,
    pub image_view: vk::ImageView,
    pub sampler: vk::Sampler,
}

impl Scene {
    pub fn create(
        federation: &crate::federation::Federation,
        capture: &Capture,
        frame: u32,
        warnings: &mut Vec<String>,
    ) -> Result<Self, Error> {
        let realm_count = federation.realms.len();
        let capture_devices: Vec<Option<lampas_model::vulkan::PhysicalDeviceInfo>> = capture
            .devices
            .iter()
            .map(|device| {
                capture
                    .physical_devices
                    .get(device.physical_device as usize)
                    .cloned()
            })
            .collect();
        let mut scene = Self {
            devices: federation
                .realms
                .iter()
                .map(|realm| realm.device.clone())
                .collect(),
            accelerations: federation
                .realms
                .iter()
                .map(|realm| realm.acceleration.clone())
                .collect(),
            ray_tracings: federation
                .realms
                .iter()
                .map(|realm| realm.ray_tracing.clone())
                .collect(),
            owners: HashMap::new(),
            capture_devices,
            shader_object_destroys: federation
                .realms
                .iter()
                .map(|realm| realm.optional.destroy_shader)
                .collect(),
            descriptor_pools: (0..realm_count).map(|_| Vec::new()).collect(),
            scratch: (0..realm_count).map(|_| None).collect(),
            temporary: (0..realm_count).map(|_| Vec::new()).collect(),
            arenas: (0..realm_count).map(|_| Arena::default()).collect(),
            dummies: (0..realm_count)
                .map(|_| DummyResources::default())
                .collect(),
            buffers: HashMap::new(),
            buffer_sizes: HashMap::new(),
            texel_views: HashMap::new(),
            images: HashMap::new(),
            image_samples: HashMap::new(),
            buffer_addresses: HashMap::new(),
            acceleration_structures: HashMap::new(),
            ray_tracing_pipelines: HashMap::new(),
            ray_tracing_handles: HashMap::new(),
            views: HashMap::new(),
            view_formats: HashMap::new(),
            view_images: HashMap::new(),
            view_ranges: HashMap::new(),
            samplers: HashMap::new(),
            ycbcr_conversions: HashMap::new(),
            shaders: HashMap::new(),
            render_passes: HashMap::new(),
            framebuffers: HashMap::new(),
            set_layouts: HashMap::new(),
            pipeline_layouts: HashMap::new(),
            graphics_pipelines: HashMap::new(),
            graphics_pipeline_variants: HashMap::new(),
            compute_pipelines: HashMap::new(),
            descriptor_sets: HashMap::new(),
            descriptor_buffer_sets: BTreeMap::new(),
            descriptor_views: HashMap::new(),
            descriptor_sequences: HashMap::new(),
            semaphores: HashMap::new(),
            query_pools: HashMap::new(),
            shader_objects: HashMap::new(),
            events: HashMap::new(),
            start_contents: BTreeMap::new(),
            layouts: HashMap::new(),
            concurrent_resources: HashSet::new(),
            memories: HashMap::new(),
            timelines: HashSet::new(),
            requirements: HashMap::new(),
            memory_resources: HashMap::new(),
            dedicated_resources: HashMap::new(),
            owned: HashMap::new(),
            reallocated_captured_memory: false,
        };
        for entry in capture.objects.iter() {
            scene.owners.insert(
                entry.id,
                entry
                    .device
                    .map(|device| device as usize)
                    .filter(|index| *index < realm_count)
                    .unwrap_or(0),
            );
        }
        for (index, realm) in federation.realms.iter().enumerate() {
            scene.create_dummies(realm, index)?;
        }
        for entry in capture.objects.iter() {
            let context = federation.object_realm(capture, entry.id);
            match &entry.object {
                Object::Buffer(buffer) => {
                    scene.create_buffer(context, entry.id, buffer)?;
                }
                Object::Image(image) => {
                    scene.create_image(context, entry.id, image)?;
                }
                _ => {}
            }
        }
        scene.validate_sparse_images(federation, capture)?;
        let mut device_address_memories: std::collections::BTreeSet<ObjectId> =
            std::collections::BTreeSet::new();
        for entry in capture.objects.iter() {
            let Object::Buffer(buffer) = &entry.object else {
                continue;
            };
            let usage = vk::BufferUsageFlags::from_raw(buffer.usage);
            if usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS)
                && let Some(memory) = buffer.memory.memory
            {
                device_address_memories.insert(memory);
            }
        }
        scene.collect_requirements(federation, capture)?;
        for entry in capture.objects.iter() {
            let Object::Memory(memory) = &entry.object else {
                continue;
            };
            let dedicated_address = match &memory.dedicated {
                Some(lampas_model::vulkan::DedicatedMemory::Buffer(resource)) => capture
                    .objects
                    .get(*resource)
                    .is_some_and(|entry| match &entry.object {
                        Object::Buffer(buffer) => vk::BufferUsageFlags::from_raw(buffer.usage)
                            .contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS),
                        _ => false,
                    }),
                _ => false,
            };
            let device_address = device_address_memories.contains(&entry.id) || dedicated_address;
            scene.create_memory(
                federation.object_realm(capture, entry.id),
                entry.id,
                memory,
                device_address,
                warnings,
            )?;
        }
        for entry in capture.objects.iter() {
            let context = federation.object_realm(capture, entry.id);
            match &entry.object {
                Object::Buffer(buffer) => {
                    scene.bind_buffer(context, entry.id, buffer, warnings)?;
                }
                Object::Image(image) => {
                    scene.bind_image(context, entry.id, image, warnings)?;
                }
                _ => {}
            }
        }
        for entry in capture.objects.iter() {
            if let Object::Buffer(buffer) = &entry.object {
                scene.register_buffer_address(
                    federation.object_realm(capture, entry.id),
                    entry.id,
                    buffer,
                )?;
            }
        }
        for entry in capture.objects.iter() {
            if let Object::AccelerationStructure(structure) = &entry.object {
                scene.create_acceleration_structure(
                    federation.object_realm(capture, entry.id),
                    capture,
                    entry.id,
                    structure,
                )?;
            }
        }
        for entry in capture.objects.iter() {
            let context = federation.object_realm(capture, entry.id);
            match &entry.object {
                Object::Semaphore(semaphore) => {
                    scene.create_semaphore(context, entry.id, semaphore)?;
                }
                Object::QueryPool(pool) => {
                    scene.create_query_pool(context, entry.id, pool, warnings)?;
                }
                Object::Event(event) => {
                    scene.create_event(context, entry.id, event)?;
                }
                _ => {}
            }
        }
        for entry in capture.objects.iter() {
            if let Object::SamplerYcbcrConversion(conversion) = &entry.object {
                scene.create_ycbcr_conversion(
                    federation.object_realm(capture, entry.id),
                    entry.id,
                    conversion,
                )?;
            }
        }
        for entry in capture.objects.iter() {
            let context = federation.object_realm(capture, entry.id);
            match &entry.object {
                Object::BufferView(view) => {
                    scene.create_buffer_view(context, entry.id, view)?;
                }
                Object::ImageView(view) => {
                    scene.create_view(context, entry.id, view)?;
                }
                Object::Sampler(sampler) => {
                    scene.create_sampler(context, entry.id, sampler)?;
                }
                Object::Shader(shader) => {
                    scene.create_shader(context, entry.id, shader)?;
                }
                _ => {}
            }
        }
        for entry in capture.objects.iter() {
            if let Object::RenderPass(render_pass) = &entry.object {
                let handle = scene
                    .create_render_pass(federation.object_realm(capture, entry.id), render_pass)?;
                scene.render_passes.insert(entry.id, handle);
            }
        }
        for entry in capture.objects.iter() {
            if let Object::Framebuffer(framebuffer) = &entry.object {
                scene.create_framebuffer(
                    federation.object_realm(capture, entry.id),
                    entry.id,
                    framebuffer,
                )?;
            }
        }
        for entry in capture.objects.iter() {
            if let Object::DescriptorSetLayout(layout) = &entry.object {
                scene.create_set_layout(
                    federation.object_realm(capture, entry.id),
                    entry.id,
                    layout,
                )?;
            }
        }
        for entry in capture.objects.iter() {
            if let Object::PipelineLayout(layout) = &entry.object {
                scene.create_pipeline_layout(
                    federation.object_realm(capture, entry.id),
                    entry.id,
                    layout,
                )?;
            }
        }
        for entry in capture.objects.iter() {
            if let Object::ShaderObject(shader) = &entry.object {
                scene.create_shader_object(
                    federation.object_realm(capture, entry.id),
                    entry.id,
                    shader,
                )?;
            }
        }
        for (content_frame, id) in capture.contents.keys().copied() {
            if content_frame == frame
                && let Some(content) = capture.resource_content(frame, id)
                && let Some(start) = content.start.as_ref()
            {
                scene.start_contents.insert(id, start.clone());
            }
        }

        Ok(scene)
    }

    fn collect_requirements(
        &mut self,
        federation: &crate::federation::Federation,
        capture: &Capture,
    ) -> Result<(), Error> {
        for entry in capture.objects.iter() {
            let context = federation.object_realm(capture, entry.id);
            let (id, binding, requirement) = match &entry.object {
                Object::Buffer(buffer) => {
                    let handle = self.buffer(entry.id)?;
                    let (requirement, _) = buffer_requirements(context, handle);
                    (entry.id, buffer.memory, requirement)
                }
                Object::Image(image) => {
                    let handle = self.image(entry.id)?;
                    let (requirement, _) = image_requirements(context, handle);
                    (entry.id, image.memory, requirement)
                }
                _ => continue,
            };
            self.requirements.insert(
                id,
                ResourceRequirement {
                    requirements: requirement,
                    offset: binding.offset,
                },
            );
            if let Some(memory) = binding.memory {
                self.memory_resources.entry(memory).or_default().push(id);
            }
        }
        Ok(())
    }

    fn validate_sparse_images(
        &self,
        federation: &crate::federation::Federation,
        capture: &Capture,
    ) -> Result<(), Error> {
        for entry in capture.objects.iter() {
            let Object::Image(image) = &entry.object else {
                continue;
            };
            let context = federation.object_realm(capture, entry.id);
            if !image.sparse() {
                continue;
            }
            let captured = capture
                .sparse_images
                .get(&entry.id)
                .ok_or(Error::MissingSparseGeometry(entry.id))?;
            let handle = self.image(entry.id)?;
            let requirements = unsafe { context.device.get_image_memory_requirements(handle) };
            let replay = unsafe { context.device.get_image_sparse_memory_requirements(handle) };
            let block_bytes = requirements.alignment;
            let same = block_bytes == captured.block_bytes
                && replay.len() == captured.aspects.len()
                && captured.aspects.iter().all(|aspect| {
                    replay
                        .iter()
                        .find(|candidate| {
                            candidate.format_properties.aspect_mask.as_raw() == aspect.aspect
                        })
                        .is_some_and(|candidate| {
                            candidate.format_properties.image_granularity.width
                                == aspect.granularity[0]
                                && candidate.format_properties.image_granularity.height
                                    == aspect.granularity[1]
                                && candidate.format_properties.image_granularity.depth
                                    == aspect.granularity[2]
                                && candidate.format_properties.flags.as_raw() == aspect.flags
                                && candidate.image_mip_tail_first_lod == aspect.mip_tail_first_lod
                                && candidate.image_mip_tail_size == aspect.mip_tail_size
                                && candidate.image_mip_tail_offset == aspect.mip_tail_offset
                                && candidate.image_mip_tail_stride == aspect.mip_tail_stride
                        })
                });
            if !same {
                return Err(Error::SparseGeometry {
                    image: entry.id,
                    captured: captured_sparse_geometry(captured),
                    replay: replay_sparse_geometry(block_bytes, &replay),
                });
            }
        }
        Ok(())
    }

    fn register_buffer_address(
        &mut self,
        context: &Context,
        id: ObjectId,
        buffer: &lampas_model::vulkan::Buffer,
    ) -> Result<(), Error> {
        let usage = vk::BufferUsageFlags::from_raw(buffer.usage);
        if !usage.contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS) {
            return Ok(());
        }
        let handle = self.buffer(id)?;
        let info = vk::BufferDeviceAddressInfo::default().buffer(handle);
        let address = context.buffer_address(&info)?;
        self.buffer_addresses.insert(id, address);
        Ok(())
    }

    pub fn buffer_address(&self, id: ObjectId) -> Result<vk::DeviceAddress, Error> {
        self.buffer_addresses
            .get(&id)
            .copied()
            .ok_or(Error::MissingBufferAddress(id))
    }

    pub fn acceleration_structure(
        &self,
        id: ObjectId,
    ) -> Result<&AccelerationStructureResources, Error> {
        self.acceleration_structures
            .get(&id)
            .ok_or(Error::MissingObject(id.raw()))
    }

    fn create_acceleration_structure(
        &mut self,
        context: &Context,
        capture: &Capture,
        id: ObjectId,
        structure: &lampas_model::vulkan::AccelerationStructure,
    ) -> Result<(), Error> {
        let size = match structure.size {
            0 => self.acceleration_structure_size(capture, id)?,
            size => size,
        };
        let resources = self.allocate_acceleration_structure(
            context,
            self.owner(id),
            vk::AccelerationStructureTypeKHR::from_raw(structure.kind as i32),
            vk::AccelerationStructureCreateFlagsKHR::from_raw(structure.flags),
            size,
        )?;
        self.acceleration_structures.insert(id, resources);
        Ok(())
    }

    pub fn temporary_acceleration_structure(
        &mut self,
        context: &Context,
        realm: usize,
        kind: vk::AccelerationStructureTypeKHR,
        size: u64,
    ) -> Result<vk::AccelerationStructureKHR, Error> {
        let resources = self.allocate_acceleration_structure(
            context,
            realm,
            kind,
            vk::AccelerationStructureCreateFlagsKHR::empty(),
            size,
        )?;
        let handle = resources.handle;
        self.temporary[realm].push(resources);
        Ok(handle)
    }

    fn allocate_acceleration_structure(
        &mut self,
        context: &Context,
        realm: usize,
        kind: vk::AccelerationStructureTypeKHR,
        flags: vk::AccelerationStructureCreateFlagsKHR,
        size: u64,
    ) -> Result<AccelerationStructureResources, Error> {
        let usage = vk::BufferUsageFlags::ACCELERATION_STRUCTURE_STORAGE_KHR
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        let buffer = check("vkCreateBuffer", unsafe {
            context.device.create_buffer(&info, None)
        })?;
        let requirements = unsafe { context.device.get_buffer_memory_requirements(buffer) };
        let memory_type = context
            .find_memory_type(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .ok_or(Error::MemoryType)?;
        let memory = context.allocate_memory(requirements.size.max(1), memory_type, None, true)?;
        check("vkBindBufferMemory", unsafe {
            context.device.bind_buffer_memory(buffer, memory, 0)
        })?;
        let create = vk::AccelerationStructureCreateInfoKHR::default()
            .create_flags(
                flags & !vk::AccelerationStructureCreateFlagsKHR::DEVICE_ADDRESS_CAPTURE_REPLAY,
            )
            .buffer(buffer)
            .offset(0)
            .size(size)
            .ty(kind);
        let handle = check("vkCreateAccelerationStructureKHR", unsafe {
            self.accelerations[realm].create_acceleration_structure(&create, None)
        })?;
        let address_info =
            vk::AccelerationStructureDeviceAddressInfoKHR::default().acceleration_structure(handle);
        let address = unsafe {
            self.accelerations[realm].get_acceleration_structure_device_address(&address_info)
        };
        Ok(AccelerationStructureResources {
            handle,
            buffer,
            memory,
            size,
            address,
        })
    }

    fn acceleration_structure_size(&self, capture: &Capture, id: ObjectId) -> Result<u64, Error> {
        for recording in capture.command_runs.keys() {
            let mut stream = capture.command_stream(*recording)?;
            while let Some(command) = stream.next_command() {
                let command = command?;
                let Command::BuildAccelerationStructures { builds } = &*command else {
                    continue;
                };
                let Some(build) = builds.iter().find(|build| build.destination == id) else {
                    continue;
                };
                let kind = capture_acceleration_structure_kind(capture, id)?;
                let geometries = self.build_geometry_infos(&build.geometries)?;
                let counts = build.ranges.counts();
                let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
                    .ty(kind)
                    .geometries(&geometries);
                let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
                unsafe {
                    self.accelerations[self.owner(id)].get_acceleration_structure_build_sizes(
                        vk::AccelerationStructureBuildTypeKHR::DEVICE,
                        &info,
                        &counts,
                        &mut sizes,
                    )
                };
                return Ok(sizes.acceleration_structure_size.max(1));
            }
        }
        Err(Error::MissingAccelerationStructureSize(id))
    }

    pub fn build_geometry_infos(
        &self,
        geometries: &[lampas_model::vulkan::BuildGeometry],
    ) -> Result<Vec<vk::AccelerationStructureGeometryKHR<'static>>, Error> {
        geometries
            .iter()
            .map(|geometry| self.build_geometry_info(geometry))
            .collect()
    }

    fn build_geometry_info(
        &self,
        geometry: &lampas_model::vulkan::BuildGeometry,
    ) -> Result<vk::AccelerationStructureGeometryKHR<'static>, Error> {
        use lampas_model::vulkan::BuildGeometry;
        let mut info = vk::AccelerationStructureGeometryKHR::default();
        match geometry {
            BuildGeometry::Triangles {
                flags,
                vertex,
                vertex_format,
                vertex_stride,
                max_vertex,
                index,
                index_type,
                transform,
            } => {
                let mut triangles = vk::AccelerationStructureGeometryTrianglesDataKHR::default()
                    .vertex_format(vk::Format::from_raw(*vertex_format as i32))
                    .vertex_data(vk::DeviceOrHostAddressConstKHR {
                        device_address: self.slice_address(vertex)?,
                    })
                    .vertex_stride(*vertex_stride)
                    .max_vertex(*max_vertex)
                    .index_type(vk::IndexType::from_raw(*index_type as i32));
                if let Some(index) = index {
                    triangles = triangles.index_data(vk::DeviceOrHostAddressConstKHR {
                        device_address: self.slice_address(index)?,
                    });
                }
                if let Some(transform) = transform {
                    triangles = triangles.transform_data(vk::DeviceOrHostAddressConstKHR {
                        device_address: self.slice_address(transform)?,
                    });
                }
                info = info
                    .flags(vk::GeometryFlagsKHR::from_raw(*flags))
                    .geometry_type(vk::GeometryTypeKHR::TRIANGLES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { triangles });
            }
            BuildGeometry::Aabbs {
                flags,
                aabbs,
                stride,
            } => {
                let boxes = vk::AccelerationStructureGeometryAabbsDataKHR::default()
                    .data(vk::DeviceOrHostAddressConstKHR {
                        device_address: self.slice_address(aabbs)?,
                    })
                    .stride(*stride);
                info = info
                    .flags(vk::GeometryFlagsKHR::from_raw(*flags))
                    .geometry_type(vk::GeometryTypeKHR::AABBS)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { aabbs: boxes });
            }
            BuildGeometry::Instances { flags, instances } => {
                let array = vk::AccelerationStructureGeometryInstancesDataKHR::default()
                    .array_of_pointers(false)
                    .data(vk::DeviceOrHostAddressConstKHR {
                        device_address: self.slice_address(instances)?,
                    });
                info = info
                    .flags(vk::GeometryFlagsKHR::from_raw(*flags))
                    .geometry_type(vk::GeometryTypeKHR::INSTANCES)
                    .geometry(vk::AccelerationStructureGeometryDataKHR { instances: array });
            }
        }
        Ok(info)
    }

    pub fn slice_address(&self, slice: &lampas_model::vulkan::BufferSlice) -> Result<u64, Error> {
        Ok(self.buffer_address(slice.buffer)? + slice.offset)
    }

    pub fn reserve_scratch(
        &mut self,
        context: &Context,
        realm: usize,
        size: u64,
    ) -> Result<(), Error> {
        let size = scratch_align(size).max(1);
        if let Some(scratch) = &self.scratch[realm]
            && scratch.capacity >= size
        {
            return Ok(());
        }
        if let Some(scratch) = self.scratch[realm].take() {
            unsafe {
                context.device.destroy_buffer(scratch.buffer, None);
                context.device.free_memory(scratch.memory, None);
            }
        }
        let usage =
            vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS;
        let info = vk::BufferCreateInfo::default().size(size).usage(usage);
        let buffer = check("vkCreateBuffer", unsafe {
            context.device.create_buffer(&info, None)
        })?;
        let requirements = unsafe { context.device.get_buffer_memory_requirements(buffer) };
        let memory_type = context
            .find_memory_type(
                requirements.memory_type_bits,
                vk::MemoryPropertyFlags::empty(),
                vk::MemoryPropertyFlags::DEVICE_LOCAL,
            )
            .ok_or(Error::MemoryType)?;
        let memory = context.allocate_memory(requirements.size.max(1), memory_type, None, true)?;
        check("vkBindBufferMemory", unsafe {
            context.device.bind_buffer_memory(buffer, memory, 0)
        })?;
        let address_info = vk::BufferDeviceAddressInfo::default().buffer(buffer);
        let address = context.buffer_address(&address_info)?;
        self.scratch[realm] = Some(ScratchBuffer {
            buffer,
            memory,
            address,
            capacity: size,
            used: 0,
        });
        Ok(())
    }

    pub fn scratch(&self, realm: usize) -> Result<&ScratchBuffer, Error> {
        self.scratch[realm].as_ref().ok_or(Error::MissingScratch)
    }

    pub fn scratch_allocate(
        &mut self,
        realm: usize,
        size: u64,
    ) -> Result<vk::DeviceAddress, Error> {
        let scratch = self.scratch[realm].as_mut().ok_or(Error::MissingScratch)?;
        let offset = scratch_align(scratch.used);
        let needed = offset
            .checked_add(size.max(1))
            .ok_or(Error::ScratchTooSmall {
                needed: u64::MAX,
                available: scratch.capacity,
            })?;
        if needed > scratch.capacity {
            return Err(Error::ScratchTooSmall {
                needed,
                available: scratch.capacity,
            });
        }
        scratch.used = needed;
        Ok(scratch.address + offset)
    }

    pub fn scratch_release(&mut self, realm: usize) {
        if let Some(scratch) = self.scratch[realm].as_mut() {
            scratch.used = 0;
        }
    }

    pub fn scratch_mark(&self, realm: usize) -> u64 {
        self.scratch[realm]
            .as_ref()
            .map(|scratch| scratch.used)
            .unwrap_or(0)
    }

    pub fn scratch_rewind(&mut self, realm: usize, mark: u64) {
        if let Some(scratch) = self.scratch[realm].as_mut() {
            scratch.used = scratch.used.min(mark);
        }
    }

    pub fn barrier_builds(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        realm: usize,
    ) -> Result<(), Error> {
        self.scratch(realm)?;
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::from_raw(
                vk::AccessFlags2::ACCELERATION_STRUCTURE_WRITE_KHR.as_raw() as u32,
            ))
            .dst_access_mask(vk::AccessFlags::from_raw(
                vk::AccessFlags2::ACCELERATION_STRUCTURE_READ_KHR.as_raw() as u32,
            ));
        let stage = vk::PipelineStageFlags::from_raw(
            vk::PipelineStageFlags2::ACCELERATION_STRUCTURE_BUILD_KHR.as_raw() as u32,
        );
        unsafe {
            device.cmd_pipeline_barrier(
                command_buffer,
                stage,
                stage,
                vk::DependencyFlags::empty(),
                std::slice::from_ref(&barrier),
                &[],
                &[],
            );
        }
        Ok(())
    }

    fn create_buffer(
        &mut self,
        context: &Context,
        id: ObjectId,
        buffer: &lampas_model::vulkan::Buffer,
    ) -> Result<(), Error> {
        let sharing = vk::SharingMode::from_raw(buffer.sharing_mode as i32);
        let info = vk::BufferCreateInfo::default()
            .flags(vk::BufferCreateFlags::from_raw(buffer.flags))
            .size(buffer.size)
            .usage(vk::BufferUsageFlags::from_raw(buffer.usage))
            .sharing_mode(sharing)
            .queue_family_indices(&buffer.queue_families);
        let handle = check("vkCreateBuffer", unsafe {
            context.device.create_buffer(&info, None)
        })?;
        if sharing == vk::SharingMode::CONCURRENT {
            self.concurrent_resources.insert(id);
        }
        self.buffer_sizes.insert(id, buffer.size);
        self.buffers.insert(id, handle);
        Ok(())
    }

    fn bind_buffer(
        &mut self,
        context: &Context,
        id: ObjectId,
        buffer: &lampas_model::vulkan::Buffer,
        warnings: &mut Vec<String>,
    ) -> Result<(), Error> {
        if buffer.sparse() {
            return Ok(());
        }
        let handle = self.buffer(id)?;
        let (requirements, requires_dedicated) = buffer_requirements(context, handle);
        let device_address = vk::BufferUsageFlags::from_raw(buffer.usage)
            .contains(vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS);
        let (memory, offset) = self.memory_for(
            context,
            id,
            &buffer.memory,
            &requirements,
            requires_dedicated,
            Resource::Buffer(handle),
            true,
            device_address,
            warnings,
        )?;
        check("vkBindBufferMemory", unsafe {
            context.device.bind_buffer_memory(handle, memory, offset)
        })?;
        Ok(())
    }

    fn create_memory(
        &mut self,
        context: &Context,
        id: ObjectId,
        memory: &lampas_model::vulkan::Memory,
        device_address: bool,
        warnings: &mut Vec<String>,
    ) -> Result<(), Error> {
        let (size, memory_type) = self.memory_allocation(context, id, memory, warnings)?;
        let handle = match memory.dedicated {
            Some(lampas_model::vulkan::DedicatedMemory::Buffer(resource)) => {
                let buffer = self.buffer(resource)?;
                let dedicated = vk::MemoryDedicatedAllocateInfo::default().buffer(buffer);
                context.allocate_memory(size, memory_type, Some(dedicated), device_address)?
            }
            Some(lampas_model::vulkan::DedicatedMemory::Image(resource)) => {
                let image = self.image(resource)?;
                let dedicated = vk::MemoryDedicatedAllocateInfo::default().image(image);
                context.allocate_memory(size, memory_type, Some(dedicated), device_address)?
            }
            None => context.allocate_memory(size, memory_type, None, device_address)?,
        };
        if memory.dedicated.is_some() && memory.allocation_size == 0 {
            warnings.push(format!(
                "memory #{id} recorded a dedicated allocation without a size"
            ));
        }
        self.memories.insert(
            id,
            CapturedMemory {
                handle,
                size,
                memory_type,
            },
        );
        if let Some(dedicated) = memory.dedicated {
            self.dedicated_resources.insert(dedicated.resource(), id);
        }
        Ok(())
    }

    fn memory_allocation(
        &self,
        context: &Context,
        id: ObjectId,
        memory: &lampas_model::vulkan::Memory,
        warnings: &mut Vec<String>,
    ) -> Result<(u64, u32), Error> {
        let captured =
            self.captured_memory_type(context, id, memory.memory_type_index, warnings)?;
        let mut size = memory.allocation_size.max(1);
        let mut bits = captured.bits;
        for resource in self.memory_resources.get(&id).into_iter().flatten() {
            let Some(requirement) = self.requirements.get(resource) else {
                continue;
            };
            size = size.max(
                requirement
                    .offset
                    .saturating_add(requirement.requirements.size),
            );
            bits &= requirement.requirements.memory_type_bits;
        }
        if bits == 0 {
            bits = captured.bits;
        }
        let memory_type = context
            .find_memory_type(bits, captured.required, captured.preferred)
            .or_else(|| {
                context.find_memory_type(
                    bits,
                    portable_requirements(context, bits, captured.captured_flags),
                    captured.preferred,
                )
            })
            .or_else(|| {
                context.find_memory_type(bits, vk::MemoryPropertyFlags::empty(), captured.preferred)
            })
            .ok_or(Error::MemoryType)?;
        if memory_type != memory.memory_type_index {
            warnings.push(format!(
                "captured memory #{id} used type {}; replay used type {memory_type}, so anything that read the captured allocation directly is rebuilt",
                memory.memory_type_index
            ));
        }
        Ok((size, memory_type))
    }

    fn captured_memory_type(
        &self,
        context: &Context,
        id: ObjectId,
        index: u32,
        warnings: &mut Vec<String>,
    ) -> Result<CapturedMemoryType, Error> {
        let device = self.capture_devices[self.owner(id)]
            .as_ref()
            .ok_or(Error::NoDevice)?;
        let Some(recorded) = device.memory_types.get(index as usize) else {
            return Err(Error::MemoryTypeIndex {
                memory: id.raw(),
                index,
                available: device.memory_types.len() as u32,
            });
        };
        let flags = vk::MemoryPropertyFlags::from_raw(recorded.flags);
        let local = device
            .memory_heaps
            .get(recorded.heap as usize)
            .is_some_and(|heap| heap.device_local);
        let required = flags & PORTABLE;
        if !context.has_memory_type(index) || !context.memory_type_flags(index).contains(required) {
            warnings.push(format!(
                "captured memory #{id} used type {index}, which this device cannot reproduce, so replay reallocates it"
            ));
        }
        Ok(CapturedMemoryType {
            bits: u32::MAX,
            required,
            captured_flags: flags,
            preferred: if local {
                vk::MemoryPropertyFlags::DEVICE_LOCAL
            } else {
                vk::MemoryPropertyFlags::empty()
            },
        })
    }

    pub fn owner(&self, id: ObjectId) -> usize {
        self.owners.get(&id).copied().unwrap_or(0)
    }

    pub fn acceleration_loader(&self, realm: usize) -> &ash::khr::acceleration_structure::Device {
        &self.accelerations[realm]
    }

    pub fn ray_tracing_loader(&self, realm: usize) -> &ash::khr::ray_tracing_pipeline::Device {
        &self.ray_tracings[realm]
    }

    pub fn register_owner(&mut self, id: ObjectId, realm: usize) {
        self.owners.insert(id, realm);
    }

    pub fn sharing_is_concurrent(&self, id: ObjectId) -> bool {
        self.concurrent_resources.contains(&id)
    }

    pub fn query_pool(&self, id: ObjectId) -> Result<Option<vk::QueryPool>, Error> {
        self.query_pools
            .get(&id)
            .copied()
            .ok_or(Error::MissingObject(id.raw()))
    }

    pub fn event(&self, id: ObjectId) -> Result<vk::Event, Error> {
        self.events
            .get(&id)
            .copied()
            .ok_or(Error::MissingObject(id.raw()))
    }

    fn memory_for(
        &mut self,
        context: &Context,
        id: ObjectId,
        binding: &lampas_model::vulkan::MemoryBinding,
        requirements: &vk::MemoryRequirements,
        requires_dedicated: bool,
        resource: Resource,
        linear: bool,
        device_address: bool,
        warnings: &mut Vec<String>,
    ) -> Result<(vk::DeviceMemory, u64), Error> {
        if let Some(memory_id) = binding.memory {
            let dedicated_to_self = self.dedicated_resources.get(&id) == Some(&memory_id);
            match self.memories.get(&memory_id).copied() {
                Some(captured) => {
                    let end = binding.offset.saturating_add(requirements.size);
                    if requires_dedicated && !dedicated_to_self {
                        warnings.push(format!(
                            "resource #{id} needs a dedicated allocation on this device, so its captured memory #{memory_id} was not reused"
                        ));
                    } else if end <= captured.size
                        && requirements.memory_type_bits & (1 << captured.memory_type) != 0
                        && (requirements.alignment == 0
                            || binding.offset.is_multiple_of(requirements.alignment.max(1)))
                    {
                        return Ok((captured.handle, binding.offset));
                    } else {
                        self.note_captured_memory_reallocation(warnings);
                    }
                }
                None => warnings.push(format!(
                    "resource #{id} was captured on memory #{memory_id}, which the capture does not describe, so replay allocated its own memory"
                )),
            }
        }
        if requires_dedicated {
            let (memory, offset) =
                allocate_dedicated(context, requirements, resource, device_address)?;
            self.owned.insert(id, memory);
            return Ok((memory, offset));
        }
        let realm = self.owner(id);
        self.arenas[realm].allocate(
            context,
            requirements.memory_type_bits,
            requirements.size.max(1),
            requirements.alignment,
            linear,
            device_address,
        )
    }

    fn note_captured_memory_reallocation(&mut self, warnings: &mut Vec<String>) {
        if self.reallocated_captured_memory {
            return;
        }
        self.reallocated_captured_memory = true;
        warnings.push(
            "the captured memory type is not compatible with this device, so replay could not reuse the captured allocations and allocated device-local memory for the affected resources"
                .to_owned(),
        );
    }

    fn bind_image(
        &mut self,
        context: &Context,
        id: ObjectId,
        image: &lampas_model::vulkan::Image,
        warnings: &mut Vec<String>,
    ) -> Result<(), Error> {
        if image.sparse() {
            return Ok(());
        }
        let handle = self.image(id)?;
        let (requirements, requires_dedicated) = image_requirements(context, handle);
        let (memory, offset) = self.memory_for(
            context,
            id,
            &image.memory,
            &requirements,
            requires_dedicated,
            Resource::Image(handle),
            image.tiling == vk::ImageTiling::LINEAR.as_raw() as u32,
            false,
            warnings,
        )?;
        check("vkBindImageMemory", unsafe {
            context.device.bind_image_memory(handle, memory, offset)
        })?;
        Ok(())
    }

    fn create_buffer_view(
        &mut self,
        context: &Context,
        id: ObjectId,
        view: &lampas_model::vulkan::BufferView,
    ) -> Result<(), Error> {
        let buffer = *self
            .buffers
            .get(&view.buffer)
            .ok_or(Error::MissingObject(view.buffer.raw()))?;
        let info = vk::BufferViewCreateInfo::default()
            .buffer(buffer)
            .format(vk::Format::from_raw(view.format as i32))
            .offset(view.offset)
            .range(view.size);
        let handle = check("vkCreateBufferView", unsafe {
            context.device.create_buffer_view(&info, None)
        })?;
        self.texel_views.insert(id, handle);
        Ok(())
    }

    fn create_image(
        &mut self,
        context: &Context,
        id: ObjectId,
        image: &lampas_model::vulkan::Image,
    ) -> Result<(), Error> {
        let sharing = vk::SharingMode::from_raw(image.sharing_mode as i32);
        let flags = vk::ImageCreateFlags::from_raw(image.flags);
        let usage = vk::ImageUsageFlags::from_raw(image.usage);
        let mut create = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::from_raw(image.image_type as i32))
            .format(vk::Format::from_raw(image.format as i32))
            .extent(vk::Extent3D {
                width: image.extent[0],
                height: image.extent[1],
                depth: image.extent[2],
            })
            .mip_levels(image.mip_levels)
            .array_layers(image.array_layers)
            .samples(vk::SampleCountFlags::from_raw(image.samples))
            .flags(flags)
            .tiling(vk::ImageTiling::from_raw(image.tiling as i32))
            .usage(usage)
            .sharing_mode(sharing)
            .queue_family_indices(&image.queue_families)
            .initial_layout(vk::ImageLayout::from_raw(image.initial_layout as i32));
        let view_formats: Vec<vk::Format> = image
            .view_formats
            .iter()
            .map(|format| vk::Format::from_raw(*format as i32))
            .collect();
        let mut format_list = vk::ImageFormatListCreateInfo::default().view_formats(&view_formats);
        let mut stencil_usage = vk::ImageStencilUsageCreateInfo::default();
        if !view_formats.is_empty() {
            create = create.push_next(&mut format_list);
        }
        if let Some(aspect_usage) = image.stencil_usage {
            stencil_usage =
                stencil_usage.stencil_usage(vk::ImageUsageFlags::from_raw(aspect_usage));
            create = create.push_next(&mut stencil_usage);
        }
        let handle = check("vkCreateImage", unsafe {
            context.device.create_image(&create, None)
        })?;

        self.images.insert(id, handle);
        self.image_samples
            .insert(id, vk::SampleCountFlags::from_raw(image.samples));
        if sharing == vk::SharingMode::CONCURRENT {
            self.concurrent_resources.insert(id);
        }
        let aspects = lampas_image::PixelFormat::from_vulkan_raw(image.format)
            .map_or(ALL_ASPECTS, aspect_mask);
        let joint = !context.separate_depth_stencil_layouts
            && lampas_image::PixelFormat::from_vulkan_raw(image.format)
                .is_some_and(lampas_image::PixelFormat::combines_depth_stencil);
        self.layouts.insert(
            id,
            SubresourceLayouts::new(
                image.mip_levels,
                image.array_layers,
                aspects,
                image.initial_layout,
                joint,
            )?,
        );
        Ok(())
    }

    fn create_view(
        &mut self,
        context: &Context,
        id: ObjectId,
        view: &lampas_model::vulkan::ImageView,
    ) -> Result<(), Error> {
        let image = *self
            .images
            .get(&view.image)
            .ok_or(Error::MissingObject(view.image.raw()))?;
        let format = vk::Format::from_raw(view.format as i32);
        let aspects = vk::ImageAspectFlags::from_raw(if view.aspects == 0 {
            lampas_image::PixelFormat::from_vulkan_raw(format.as_raw() as u32)
                .map_or(vk::ImageAspectFlags::COLOR.as_raw(), aspect_mask)
        } else {
            view.aspects
        });
        let range = vk::ImageSubresourceRange::default()
            .aspect_mask(aspects)
            .base_mip_level(view.base_mip_level)
            .level_count(view.level_count.max(1))
            .base_array_layer(view.base_array_layer)
            .layer_count(view.layer_count.max(1));
        let components = vk::ComponentMapping {
            r: vk::ComponentSwizzle::from_raw(view.components[0] as i32),
            g: vk::ComponentSwizzle::from_raw(view.components[1] as i32),
            b: vk::ComponentSwizzle::from_raw(view.components[2] as i32),
            a: vk::ComponentSwizzle::from_raw(view.components[3] as i32),
        };
        let mut usage_info = view.usage.map(|usage| {
            vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::from_raw(usage))
        });
        let mut min_lod = view
            .min_lod
            .map(|value| vk::ImageViewMinLodCreateInfoEXT::default().min_lod(value));
        let mut sliced = view.slice.map(|slice| {
            vk::ImageViewSlicedCreateInfoEXT::default()
                .slice_offset(slice[0])
                .slice_count(slice[1])
        });
        let mut ycbcr = match view.ycbcr_conversion {
            Some(conversion) => {
                let handle = *self
                    .ycbcr_conversions
                    .get(&conversion)
                    .ok_or(Error::MissingObject(conversion.raw()))?;
                Some(vk::SamplerYcbcrConversionInfo::default().conversion(handle))
            }
            None => None,
        };
        let mut info = vk::ImageViewCreateInfo::default()
            .flags(vk::ImageViewCreateFlags::from_raw(view.flags))
            .image(image)
            .view_type(vk::ImageViewType::from_raw(view.view_type as i32))
            .format(format)
            .components(components)
            .subresource_range(range);
        if let Some(usage) = usage_info.as_mut() {
            info = info.push_next(usage);
        }
        if let Some(min_lod) = min_lod.as_mut() {
            info = info.push_next(min_lod);
        }
        if let Some(sliced) = sliced.as_mut() {
            info = info.push_next(sliced);
        }
        if let Some(ycbcr) = ycbcr.as_mut() {
            info = info.push_next(ycbcr);
        }
        let handle = check("vkCreateImageView", unsafe {
            context.device.create_image_view(&info, None)
        })?;
        self.views.insert(id, handle);
        self.view_formats.insert(id, format);
        self.view_images.insert(id, view.image);
        self.view_ranges.insert(
            id,
            SubresourceRange {
                aspect: aspects.as_raw(),
                base_mip_level: view.base_mip_level,
                level_count: view.level_count.max(1),
                base_array_layer: view.base_array_layer,
                layer_count: view.layer_count.max(1),
            },
        );
        Ok(())
    }

    fn create_sampler(
        &mut self,
        context: &Context,
        id: ObjectId,
        sampler: &lampas_model::vulkan::Sampler,
    ) -> Result<(), Error> {
        let mut info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::from_raw(sampler.mag_filter as i32))
            .min_filter(vk::Filter::from_raw(sampler.min_filter as i32))
            .mipmap_mode(vk::SamplerMipmapMode::from_raw(sampler.mipmap_mode as i32))
            .address_mode_u(vk::SamplerAddressMode::from_raw(sampler.address_u as i32))
            .address_mode_v(vk::SamplerAddressMode::from_raw(sampler.address_v as i32))
            .address_mode_w(vk::SamplerAddressMode::from_raw(sampler.address_w as i32))
            .anisotropy_enable(sampler.anisotropy_enable)
            .max_anisotropy(sampler.anisotropy.max(1.0))
            .compare_enable(sampler.compare_enable)
            .compare_op(vk::CompareOp::from_raw(sampler.compare as i32))
            .mip_lod_bias(sampler.mip_lod_bias)
            .min_lod(sampler.min_lod)
            .max_lod(sampler.max_lod)
            .border_color(vk::BorderColor::from_raw(sampler.border_color as i32))
            .unnormalized_coordinates(sampler.unnormalized);
        let mut custom_border = sampler.custom_border_color.as_ref().map(|custom| {
            vk::SamplerCustomBorderColorCreateInfoEXT::default()
                .custom_border_color(vk::ClearColorValue {
                    uint32: custom.color,
                })
                .format(vk::Format::from_raw(custom.format as i32))
        });
        let mut reduction = sampler.reduction_mode.map(|mode| {
            vk::SamplerReductionModeCreateInfo::default()
                .reduction_mode(vk::SamplerReductionMode::from_raw(mode as i32))
        });
        let mut ycbcr = match sampler.ycbcr_conversion {
            Some(conversion) => {
                let handle = *self
                    .ycbcr_conversions
                    .get(&conversion)
                    .ok_or(Error::MissingObject(conversion.raw()))?;
                Some(vk::SamplerYcbcrConversionInfo::default().conversion(handle))
            }
            None => None,
        };
        if let Some(custom) = custom_border.as_mut() {
            info = info.push_next(custom);
        }
        if let Some(reduction) = reduction.as_mut() {
            info = info.push_next(reduction);
        }
        if let Some(ycbcr) = ycbcr.as_mut() {
            info = info.push_next(ycbcr);
        }
        let handle = check("vkCreateSampler", unsafe {
            context.device.create_sampler(&info, None)
        })?;
        self.samplers.insert(id, handle);
        Ok(())
    }

    fn create_ycbcr_conversion(
        &mut self,
        context: &Context,
        id: ObjectId,
        conversion: &lampas_model::vulkan::SamplerYcbcrConversion,
    ) -> Result<(), Error> {
        let mut info = vk::SamplerYcbcrConversionCreateInfo::default()
            .format(vk::Format::from_raw(conversion.format as i32))
            .ycbcr_model(vk::SamplerYcbcrModelConversion::from_raw(
                conversion.model as i32,
            ))
            .ycbcr_range(vk::SamplerYcbcrRange::from_raw(conversion.range as i32))
            .components(vk::ComponentMapping {
                r: vk::ComponentSwizzle::from_raw(conversion.components[0] as i32),
                g: vk::ComponentSwizzle::from_raw(conversion.components[1] as i32),
                b: vk::ComponentSwizzle::from_raw(conversion.components[2] as i32),
                a: vk::ComponentSwizzle::from_raw(conversion.components[3] as i32),
            })
            .x_chroma_offset(vk::ChromaLocation::from_raw(
                conversion.x_chroma_offset as i32,
            ))
            .y_chroma_offset(vk::ChromaLocation::from_raw(
                conversion.y_chroma_offset as i32,
            ))
            .chroma_filter(vk::Filter::from_raw(conversion.chroma_filter as i32))
            .force_explicit_reconstruction(conversion.force_explicit_reconstruction);
        let mut external = conversion
            .external_format
            .map(|format| vk::ExternalFormatANDROID::default().external_format(format));
        if let Some(external) = external.as_mut() {
            info = info.push_next(external);
        }
        let handle = check("vkCreateSamplerYcbcrConversion", unsafe {
            context.device.create_sampler_ycbcr_conversion(&info, None)
        })?;
        self.ycbcr_conversions.insert(id, handle);
        Ok(())
    }

    fn create_shader(
        &mut self,
        context: &Context,
        id: ObjectId,
        shader: &lampas_model::vulkan::Shader,
    ) -> Result<(), Error> {
        if shader.code.is_empty() {
            return Err(Error::MissingShaderCode(id));
        }
        let info = vk::ShaderModuleCreateInfo::default().code(&shader.code);
        let handle = check("vkCreateShaderModule", unsafe {
            context.device.create_shader_module(&info, None)
        })?;
        self.shaders.insert(id, handle);
        Ok(())
    }

    fn create_semaphore(
        &mut self,
        context: &Context,
        id: ObjectId,
        semaphore: &lampas_model::vulkan::Semaphore,
    ) -> Result<(), Error> {
        let info = vk::SemaphoreCreateInfo::default();
        let handle = if semaphore.timeline {
            let mut timeline = vk::SemaphoreTypeCreateInfo::default()
                .semaphore_type(vk::SemaphoreType::TIMELINE)
                .initial_value(semaphore.initial_value);
            let info = info.push_next(&mut timeline);
            check("vkCreateSemaphore", unsafe {
                context.device.create_semaphore(&info, None)
            })?
        } else {
            check("vkCreateSemaphore", unsafe {
                context.device.create_semaphore(&info, None)
            })?
        };
        if semaphore.timeline {
            self.timelines.insert(id);
        }
        self.semaphores.insert(id, handle);
        Ok(())
    }

    fn create_event(
        &mut self,
        context: &Context,
        id: ObjectId,
        event: &lampas_model::vulkan::EventObject,
    ) -> Result<(), Error> {
        let info =
            vk::EventCreateInfo::default().flags(vk::EventCreateFlags::from_raw(event.flags));
        let handle = check("vkCreateEvent", unsafe {
            context.device.create_event(&info, None)
        })?;
        self.events.insert(id, handle);
        Ok(())
    }

    fn create_query_pool(
        &mut self,
        context: &Context,
        id: ObjectId,
        pool: &lampas_model::vulkan::QueryPool,
        warnings: &mut Vec<String>,
    ) -> Result<(), Error> {
        let query_type = match pool.kind {
            lampas_model::vulkan::QueryKind::Occlusion => vk::QueryType::OCCLUSION,
            lampas_model::vulkan::QueryKind::PipelineStatistics => {
                vk::QueryType::PIPELINE_STATISTICS
            }
            lampas_model::vulkan::QueryKind::Timestamp => vk::QueryType::TIMESTAMP,
            lampas_model::vulkan::QueryKind::TransformFeedback => {
                vk::QueryType::TRANSFORM_FEEDBACK_STREAM_EXT
            }
            lampas_model::vulkan::QueryKind::Other => {
                vk::QueryType::from_raw(pool.query_type as i32)
            }
            lampas_model::vulkan::QueryKind::Performance => {
                warnings.push(format!(
                    "query pool #{id} holds performance counters, which replay cannot record without the profiling lock, so replay skips its queries",
                    id = id.raw()
                ));
                self.query_pools.insert(id, None);
                return Ok(());
            }
        };
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(query_type)
            .query_count(pool.count)
            .pipeline_statistics(vk::QueryPipelineStatisticFlags::from_raw(pool.statistics));
        let handle = check("vkCreateQueryPool", unsafe {
            context.device.create_query_pool(&info, None)
        })?;
        self.query_pools.insert(id, Some(handle));
        Ok(())
    }

    fn create_shader_object(
        &mut self,
        context: &Context,
        id: ObjectId,
        shader: &lampas_model::vulkan::ShaderObject,
    ) -> Result<(), Error> {
        let create = context
            .optional
            .create_shaders
            .ok_or(Error::UnsupportedCommand("shader objects"))?;
        let set_layouts: Vec<vk::DescriptorSetLayout> = shader
            .set_layouts
            .iter()
            .map(|layout| {
                self.set_layouts
                    .get(layout)
                    .copied()
                    .ok_or(Error::MissingObject(layout.raw()))
            })
            .collect::<Result<_, _>>()?;
        let push_constants: Vec<vk::PushConstantRange> = shader
            .push_constants
            .iter()
            .map(|range| {
                vk::PushConstantRange::default()
                    .stage_flags(vk::ShaderStageFlags::from_raw(range.stages))
                    .offset(range.offset)
                    .size(range.size)
            })
            .collect();
        let map_entries: Vec<vk::SpecializationMapEntry> = shader
            .specialization
            .constants
            .iter()
            .map(|constant| {
                vk::SpecializationMapEntry::default()
                    .constant_id(constant.id)
                    .offset(constant.offset)
                    .size(constant.size as usize)
            })
            .collect();
        let mut specialization = vk::SpecializationInfo::default()
            .map_entries(&map_entries)
            .data(&shader.specialization.data);
        let mut subgroup = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
            .required_subgroup_size(shader.required_subgroup_size.unwrap_or(0));
        let entry_point = std::ffi::CString::new(shader.entry_point.as_bytes())
            .map_err(|_| Error::UnsupportedCommand("shader object entry point"))?;
        let mut info = vk::ShaderCreateInfoEXT::default()
            .flags(vk::ShaderCreateFlagsEXT::from_raw(shader.flags))
            .stage(vk::ShaderStageFlags::from_raw(shader.stage))
            .next_stage(vk::ShaderStageFlags::from_raw(shader.next_stage))
            .code_type(vk::ShaderCodeTypeEXT::from_raw(shader.code_type as i32))
            .code(&shader.code)
            .name(&entry_point)
            .set_layouts(&set_layouts)
            .push_constant_ranges(&push_constants);
        if !shader.specialization.data.is_empty() {
            info = info.specialization_info(&specialization);
        } else {
            specialization = vk::SpecializationInfo::default();
            info = info.specialization_info(&specialization);
        }
        if shader.required_subgroup_size.is_some() {
            info = info.push_next(&mut subgroup);
        }
        let mut created = vk::ShaderEXT::null();
        let result = unsafe {
            create(
                context.device.handle(),
                1,
                &info,
                std::ptr::null(),
                &mut created,
            )
        };
        if result != vk::Result::SUCCESS {
            return Err(Error::Vulkan {
                call: "vkCreateShadersEXT",
                source: result,
            });
        }
        self.shader_objects.insert(id, created);
        Ok(())
    }

    fn create_render_pass(
        &mut self,
        context: &Context,
        render_pass: &lampas_model::vulkan::RenderPass,
    ) -> Result<vk::RenderPass, Error> {
        if !context.render_pass2 {
            return self.create_render_pass_one(context, render_pass);
        }
        let mut stencil_layouts: Vec<Option<vk::AttachmentDescriptionStencilLayout<'_>>> =
            render_pass
                .attachments
                .iter()
                .map(|attachment| {
                    attachment.stencil_initial_layout.map(|initial| {
                        vk::AttachmentDescriptionStencilLayout::default()
                            .stencil_initial_layout(image_layout(initial))
                            .stencil_final_layout(image_layout(
                                attachment
                                    .stencil_final_layout
                                    .unwrap_or(attachment.final_layout),
                            ))
                    })
                })
                .collect();
        let attachments: Vec<vk::AttachmentDescription2<'_>> = render_pass
            .attachments
            .iter()
            .zip(stencil_layouts.iter_mut())
            .map(|(attachment, stencil)| {
                let description = vk::AttachmentDescription2::default()
                    .flags(vk::AttachmentDescriptionFlags::from_raw(attachment.flags))
                    .format(vk::Format::from_raw(attachment.format as i32))
                    .samples(vk::SampleCountFlags::from_raw(attachment.samples))
                    .load_op(vk::AttachmentLoadOp::from_raw(attachment.load_op as i32))
                    .store_op(vk::AttachmentStoreOp::from_raw(
                        preserved_store(attachment.store_op) as i32,
                    ))
                    .stencil_load_op(vk::AttachmentLoadOp::from_raw(
                        attachment.stencil_load_op as i32,
                    ))
                    .stencil_store_op(vk::AttachmentStoreOp::from_raw(preserved_store(
                        attachment.stencil_store_op,
                    )
                        as i32))
                    .initial_layout(image_layout(attachment.initial_layout))
                    .final_layout(image_layout(attachment.final_layout));
                match stencil {
                    Some(stencil) => description.push_next(stencil),
                    None => description,
                }
            })
            .collect();
        struct Build {
            view_mask: u32,
            input: Vec<vk::AttachmentReference2<'static>>,
            colors: Vec<vk::AttachmentReference2<'static>>,
            depth: Option<vk::AttachmentReference2<'static>>,
            resolve_depth: Option<vk::AttachmentReference2<'static>>,
            resolve_modes: Option<(u32, u32)>,
            resolves: Vec<vk::AttachmentReference2<'static>>,
            preserve: Vec<u32>,
            shading_rate: Option<(vk::AttachmentReference2<'static>, [u32; 2])>,
        }
        let builds: Vec<Build> = render_pass
            .subpasses
            .iter()
            .map(|subpass| Build {
                view_mask: subpass.view_mask,
                input: subpass
                    .input
                    .iter()
                    .map(|reference| {
                        vk::AttachmentReference2::default()
                            .attachment(reference.attachment)
                            .layout(image_layout(reference.layout))
                            .aspect_mask(vk::ImageAspectFlags::from_raw(reference.aspect))
                    })
                    .collect(),
                colors: subpass
                    .colors
                    .iter()
                    .map(|reference| {
                        vk::AttachmentReference2::default()
                            .attachment(reference.attachment)
                            .layout(image_layout(reference.layout))
                            .aspect_mask(vk::ImageAspectFlags::from_raw(reference.aspect))
                    })
                    .collect(),
                depth: subpass.depth_stencil.map(|reference| {
                    vk::AttachmentReference2::default()
                        .attachment(reference.attachment)
                        .layout(image_layout(reference.layout))
                        .aspect_mask(vk::ImageAspectFlags::from_raw(reference.aspect))
                }),
                resolve_depth: subpass.depth_stencil_resolve.map(|resolve| {
                    vk::AttachmentReference2::default()
                        .attachment(resolve.reference.attachment)
                        .layout(image_layout(resolve.reference.layout))
                        .aspect_mask(vk::ImageAspectFlags::from_raw(resolve.reference.aspect))
                }),
                resolve_modes: subpass
                    .depth_stencil_resolve
                    .map(|resolve| (resolve.depth_mode, resolve.stencil_mode)),
                resolves: subpass
                    .resolves
                    .iter()
                    .map(|reference| {
                        vk::AttachmentReference2::default()
                            .attachment(reference.attachment)
                            .layout(image_layout(reference.layout))
                            .aspect_mask(vk::ImageAspectFlags::from_raw(reference.aspect))
                    })
                    .collect(),
                preserve: subpass.preserve.clone(),
                shading_rate: subpass.shading_rate.map(|rate| {
                    (
                        vk::AttachmentReference2::default()
                            .attachment(rate.reference.attachment)
                            .layout(image_layout(rate.reference.layout))
                            .aspect_mask(vk::ImageAspectFlags::from_raw(rate.reference.aspect)),
                        rate.texel_size,
                    )
                }),
            })
            .collect();
        let mut chains: Vec<Option<vk::SubpassDescriptionDepthStencilResolve<'_>>> = builds
            .iter()
            .map(|build| {
                let (depth_mode, stencil_mode) = build.resolve_modes?;
                let reference = build.resolve_depth.as_ref()?;
                Some(
                    vk::SubpassDescriptionDepthStencilResolve::default()
                        .depth_resolve_mode(vk::ResolveModeFlags::from_raw(depth_mode))
                        .stencil_resolve_mode(vk::ResolveModeFlags::from_raw(stencil_mode))
                        .depth_stencil_resolve_attachment(reference),
                )
            })
            .collect();
        let mut rate_chains: Vec<Option<vk::FragmentShadingRateAttachmentInfoKHR<'_>>> = builds
            .iter()
            .map(|build| {
                build.shading_rate.as_ref().map(|(reference, texel_size)| {
                    vk::FragmentShadingRateAttachmentInfoKHR::default()
                        .fragment_shading_rate_attachment(reference)
                        .shading_rate_attachment_texel_size(vk::Extent2D {
                            width: texel_size[0],
                            height: texel_size[1],
                        })
                })
            })
            .collect();
        let mut descriptions: Vec<vk::SubpassDescription2<'_>> = builds
            .iter()
            .map(|build| vk::SubpassDescription2 {
                pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
                view_mask: build.view_mask,
                input_attachment_count: build.input.len() as u32,
                p_input_attachments: build.input.as_ptr(),
                color_attachment_count: build.colors.len() as u32,
                p_color_attachments: build.colors.as_ptr(),
                p_resolve_attachments: if build.resolves.is_empty() {
                    std::ptr::null()
                } else {
                    build.resolves.as_ptr()
                },
                p_depth_stencil_attachment: build
                    .depth
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                preserve_attachment_count: build.preserve.len() as u32,
                p_preserve_attachments: build.preserve.as_ptr(),
                ..Default::default()
            })
            .collect();
        for ((description, chain), rate_chain) in descriptions
            .iter_mut()
            .zip(chains.iter_mut())
            .zip(rate_chains.iter_mut())
        {
            let mut head: *mut std::ffi::c_void = std::ptr::null_mut();
            if let Some(rate) = rate_chain {
                head = std::ptr::from_mut(rate).cast();
            }
            if let Some(chain) = chain {
                chain.p_next = head;
                head = std::ptr::from_mut(chain).cast();
            }
            description.p_next = head.cast_const();
        }
        let mut wide_barriers: Vec<vk::MemoryBarrier2<'static>> = render_pass
            .dependencies
            .iter()
            .map(|dependency| {
                vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(dependency.source_stage))
                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(
                        dependency.destination_stage,
                    ))
                    .src_access_mask(vk::AccessFlags2::from_raw(dependency.source_access))
                    .dst_access_mask(vk::AccessFlags2::from_raw(dependency.destination_access))
            })
            .collect();
        let dependencies: Vec<vk::SubpassDependency2<'_>> = render_pass
            .dependencies
            .iter()
            .zip(wide_barriers.iter_mut())
            .map(|(dependency, wide)| {
                let beyond = dependency.source_stage > u64::from(u32::MAX)
                    || dependency.destination_stage > u64::from(u32::MAX)
                    || dependency.source_access > u64::from(u32::MAX)
                    || dependency.destination_access > u64::from(u32::MAX);
                let entry = vk::SubpassDependency2::default()
                    .src_subpass(dependency.source_subpass)
                    .dst_subpass(dependency.destination_subpass)
                    .src_stage_mask(vk::PipelineStageFlags::from_raw(
                        dependency.source_stage as u32,
                    ))
                    .dst_stage_mask(vk::PipelineStageFlags::from_raw(
                        dependency.destination_stage as u32,
                    ))
                    .src_access_mask(vk::AccessFlags::from_raw(dependency.source_access as u32))
                    .dst_access_mask(vk::AccessFlags::from_raw(
                        dependency.destination_access as u32,
                    ))
                    .dependency_flags(vk::DependencyFlags::from_raw(dependency.dependency_flags))
                    .view_offset(dependency.view_offset);
                if beyond { entry.push_next(wide) } else { entry }
            })
            .collect();
        let mut density_map = render_pass.density_map.map(|reference| {
            vk::RenderPassFragmentDensityMapCreateInfoEXT::default()
                .fragment_density_map_attachment(vk::AttachmentReference {
                    attachment: reference.attachment,
                    layout: image_layout(reference.layout),
                })
        });
        let mut info = vk::RenderPassCreateInfo2::default()
            .flags(vk::RenderPassCreateFlags::from_raw(render_pass.flags))
            .attachments(&attachments)
            .subpasses(&descriptions)
            .dependencies(&dependencies)
            .correlated_view_masks(&render_pass.correlation_masks);
        if let Some(density) = density_map.as_mut() {
            info = info.push_next(density);
        }
        let handle = check("vkCreateRenderPass2", unsafe {
            context.device.create_render_pass2(&info, None)
        })?;
        Ok(handle)
    }

    fn create_render_pass_one(
        &mut self,
        context: &Context,
        render_pass: &lampas_model::vulkan::RenderPass,
    ) -> Result<vk::RenderPass, Error> {
        for attachment in &render_pass.attachments {
            if attachment.stencil_initial_layout.is_some()
                || attachment.stencil_final_layout.is_some()
            {
                return Err(Error::UnsupportedCapture(
                    "the captured render pass keeps separate depth and stencil layouts, which needs a Vulkan 1.2 device".to_owned(),
                ));
            }
        }
        for subpass in &render_pass.subpasses {
            if subpass.depth_stencil_resolve.is_some() {
                return Err(Error::UnsupportedCapture(
                    "the captured render pass resolves depth or stencil, which needs a Vulkan 1.2 device"
                        .to_owned(),
                ));
            }
            if subpass.shading_rate.is_some() {
                return Err(Error::UnsupportedCapture(
                    "the captured render pass reads a fragment shading rate attachment, which needs a Vulkan 1.2 device"
                        .to_owned(),
                ));
            }
        }
        for dependency in &render_pass.dependencies {
            let wide = dependency.source_stage > u64::from(u32::MAX)
                || dependency.destination_stage > u64::from(u32::MAX)
                || dependency.source_access > u64::from(u32::MAX)
                || dependency.destination_access > u64::from(u32::MAX);
            if wide {
                return Err(Error::UnsupportedCapture(
                    "the captured render pass orders subpasses with synchronization2 masks beyond 32 bits, which needs a Vulkan 1.2 device".to_owned(),
                ));
            }
        }
        let attachments: Vec<vk::AttachmentDescription> = render_pass
            .attachments
            .iter()
            .map(|attachment| {
                vk::AttachmentDescription::default()
                    .flags(vk::AttachmentDescriptionFlags::from_raw(attachment.flags))
                    .format(vk::Format::from_raw(attachment.format as i32))
                    .samples(vk::SampleCountFlags::from_raw(attachment.samples))
                    .load_op(vk::AttachmentLoadOp::from_raw(attachment.load_op as i32))
                    .store_op(vk::AttachmentStoreOp::from_raw(
                        preserved_store(attachment.store_op) as i32,
                    ))
                    .stencil_load_op(vk::AttachmentLoadOp::from_raw(
                        attachment.stencil_load_op as i32,
                    ))
                    .stencil_store_op(vk::AttachmentStoreOp::from_raw(preserved_store(
                        attachment.stencil_store_op,
                    )
                        as i32))
                    .initial_layout(image_layout(attachment.initial_layout))
                    .final_layout(image_layout(attachment.final_layout))
            })
            .collect();
        let reference = |entry: &lampas_model::vulkan::AttachmentReference| {
            vk::AttachmentReference::default()
                .attachment(entry.attachment)
                .layout(image_layout(entry.layout))
        };
        struct Build {
            input: Vec<vk::AttachmentReference>,
            colors: Vec<vk::AttachmentReference>,
            depth: Option<vk::AttachmentReference>,
            resolves: Vec<vk::AttachmentReference>,
            preserve: Vec<u32>,
        }
        let builds: Vec<Build> = render_pass
            .subpasses
            .iter()
            .map(|subpass| Build {
                input: subpass.input.iter().map(reference).collect(),
                colors: subpass.colors.iter().map(reference).collect(),
                depth: subpass.depth_stencil.as_ref().map(reference),
                resolves: subpass.resolves.iter().map(reference).collect(),
                preserve: subpass.preserve.clone(),
            })
            .collect();
        let descriptions: Vec<vk::SubpassDescription> = builds
            .iter()
            .map(|build| vk::SubpassDescription {
                pipeline_bind_point: vk::PipelineBindPoint::GRAPHICS,
                input_attachment_count: build.input.len() as u32,
                p_input_attachments: build.input.as_ptr(),
                color_attachment_count: build.colors.len() as u32,
                p_color_attachments: build.colors.as_ptr(),
                p_resolve_attachments: if build.resolves.is_empty() {
                    std::ptr::null()
                } else {
                    build.resolves.as_ptr()
                },
                p_depth_stencil_attachment: build
                    .depth
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref),
                preserve_attachment_count: build.preserve.len() as u32,
                p_preserve_attachments: build.preserve.as_ptr(),
                ..Default::default()
            })
            .collect();
        let dependencies: Vec<vk::SubpassDependency> = render_pass
            .dependencies
            .iter()
            .map(|dependency| {
                vk::SubpassDependency::default()
                    .src_subpass(dependency.source_subpass)
                    .dst_subpass(dependency.destination_subpass)
                    .src_stage_mask(vk::PipelineStageFlags::from_raw(
                        dependency.source_stage as u32,
                    ))
                    .dst_stage_mask(vk::PipelineStageFlags::from_raw(
                        dependency.destination_stage as u32,
                    ))
                    .src_access_mask(vk::AccessFlags::from_raw(dependency.source_access as u32))
                    .dst_access_mask(vk::AccessFlags::from_raw(
                        dependency.destination_access as u32,
                    ))
                    .dependency_flags(vk::DependencyFlags::from_raw(dependency.dependency_flags))
            })
            .collect();
        let view_masks: Vec<u32> = render_pass
            .subpasses
            .iter()
            .map(|subpass| subpass.view_mask)
            .collect();
        let view_offsets: Vec<i32> = render_pass
            .dependencies
            .iter()
            .map(|dependency| dependency.view_offset)
            .collect();
        let multiview = view_masks.iter().any(|mask| *mask != 0)
            || !render_pass.correlation_masks.is_empty()
            || view_offsets.iter().any(|offset| *offset != 0);
        let mut multiview_info = vk::RenderPassMultiviewCreateInfo::default()
            .view_masks(&view_masks)
            .view_offsets(&view_offsets)
            .correlation_masks(&render_pass.correlation_masks);
        let mut density_map = render_pass.density_map.map(|entry| {
            vk::RenderPassFragmentDensityMapCreateInfoEXT::default()
                .fragment_density_map_attachment(reference(&entry))
        });
        let mut info = vk::RenderPassCreateInfo::default()
            .flags(vk::RenderPassCreateFlags::from_raw(render_pass.flags))
            .attachments(&attachments)
            .subpasses(&descriptions)
            .dependencies(&dependencies);
        if multiview {
            info = info.push_next(&mut multiview_info);
        }
        if let Some(density) = density_map.as_mut() {
            info = info.push_next(density);
        }
        check("vkCreateRenderPass", unsafe {
            context.device.create_render_pass(&info, None)
        })
    }

    fn create_framebuffer(
        &mut self,
        context: &Context,
        id: ObjectId,
        framebuffer: &lampas_model::vulkan::Framebuffer,
    ) -> Result<(), Error> {
        let render_pass = *self
            .render_passes
            .get(&framebuffer.render_pass)
            .ok_or(Error::MissingObject(framebuffer.render_pass.raw()))?;
        let imageless = framebuffer.flags & vk::FramebufferCreateFlags::IMAGELESS.as_raw() != 0;
        let view_formats: Vec<Vec<vk::Format>> = framebuffer
            .attachment_images
            .iter()
            .map(|image| {
                image
                    .view_formats
                    .iter()
                    .map(|format| vk::Format::from_raw(*format as i32))
                    .collect()
            })
            .collect();
        let attachment_infos: Vec<vk::FramebufferAttachmentImageInfo<'_>> = framebuffer
            .attachment_images
            .iter()
            .zip(view_formats.iter())
            .map(|(image, formats)| {
                vk::FramebufferAttachmentImageInfo::default()
                    .usage(vk::ImageUsageFlags::from_raw(image.usage))
                    .width(image.extent[0])
                    .height(image.extent[1])
                    .layer_count(image.layers)
                    .view_formats(formats)
            })
            .collect();
        let mut attachments_create = vk::FramebufferAttachmentsCreateInfo::default()
            .attachment_image_infos(&attachment_infos);
        let attachments: Vec<vk::ImageView> = framebuffer
            .attachments
            .iter()
            .map(|view| {
                self.views
                    .get(view)
                    .copied()
                    .ok_or(Error::MissingObject(view.raw()))
            })
            .collect::<Result<_, _>>()?;
        let mut info = vk::FramebufferCreateInfo::default()
            .flags(vk::FramebufferCreateFlags::from_raw(framebuffer.flags))
            .render_pass(render_pass)
            .width(framebuffer.extent[0])
            .height(framebuffer.extent[1])
            .layers(framebuffer.layers.max(1));
        if imageless {
            info = info.attachment_count(attachment_infos.len() as u32);
            if !attachment_infos.is_empty() {
                info = info.push_next(&mut attachments_create);
            }
        } else {
            info = info.attachments(&attachments);
        }
        let handle = check("vkCreateFramebuffer", unsafe {
            context.device.create_framebuffer(&info, None)
        })?;
        self.framebuffers.insert(id, handle);
        Ok(())
    }

    pub fn render_pass(&self, id: ObjectId) -> Result<vk::RenderPass, Error> {
        self.render_passes
            .get(&id)
            .copied()
            .ok_or(Error::MissingObject(id.raw()))
    }

    pub fn image(&self, id: ObjectId) -> Result<vk::Image, Error> {
        self.images
            .get(&id)
            .copied()
            .ok_or(Error::MissingObject(id.raw()))
    }

    pub fn ensure_layout(
        &mut self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        image: ObjectId,
        range: &SubresourceRange,
        layout: u32,
    ) -> Result<(), Error> {
        if layout == vk::ImageLayout::UNDEFINED.as_raw() as u32
            || layout == vk::ImageLayout::PREINITIALIZED.as_raw() as u32
        {
            return Ok(());
        }
        let handle = self.image(image)?;
        let transitions = self.transitions(image, range, layout)?;
        let target = image_layout(layout);
        for transition in &transitions {
            barrier(
                device,
                command_buffer,
                handle,
                image_layout(transition.from),
                target,
                &transition.range,
            );
        }
        if let Some(layouts) = self.layouts.get_mut(&image) {
            for transition in transitions {
                layouts.set(&transition.range, layout);
            }
        }
        Ok(())
    }

    pub fn transitions(
        &self,
        image: ObjectId,
        range: &SubresourceRange,
        layout: u32,
    ) -> Result<Vec<LayoutTransition>, Error> {
        let layouts = self
            .layouts
            .get(&image)
            .ok_or(Error::MissingObject(image.raw()))?;
        Ok(layouts.transitions(range, layout)?)
    }

    pub fn layout_of(&self, image: ObjectId, range: &SubresourceRange) -> u32 {
        let Some(layouts) = self.layouts.get(&image) else {
            return vk::ImageLayout::UNDEFINED.as_raw() as u32;
        };
        layouts
            .ranges()
            .iter()
            .find(|entry| {
                entry.range.aspect & range.aspect != 0
                    && entry.range.base_mip_level == range.base_mip_level
                    && entry.range.base_array_layer == range.base_array_layer
            })
            .map(|entry| entry.layout)
            .unwrap_or(vk::ImageLayout::UNDEFINED.as_raw() as u32)
    }

    pub fn set_layout(&mut self, image: ObjectId, range: &SubresourceRange, layout: u32) {
        let Some(layouts) = self.layouts.get_mut(&image) else {
            return;
        };
        let tracked = layouts.aspects();
        let mut scope = *range;
        scope.aspect &= tracked;
        if let Some(single) = single_aspect_layout(layout) {
            scope.aspect &= single;
        }
        layouts.set(&scope, layout);
    }

    pub fn apply_layout(&mut self, image: ObjectId, range: &SubresourceRange, layout: u32) {
        if let Some(layouts) = self.layouts.get_mut(&image) {
            layouts.set(range, layout);
        }
    }

    pub fn set_render_pass_layout(
        &mut self,
        image: ObjectId,
        range: &SubresourceRange,
        final_layout: u32,
        stencil_final_layout: Option<u32>,
        separate_depth_stencil: bool,
    ) {
        if let (Some(stencil), true) = (stencil_final_layout, separate_depth_stencil) {
            let mut depth = *range;
            depth.aspect &= !lampas_model::vulkan::layout::ASPECT_STENCIL;
            if depth.aspect != 0 {
                self.set_layout(image, &depth, final_layout);
            }
            let mut stencil_range = *range;
            stencil_range.aspect &= lampas_model::vulkan::layout::ASPECT_STENCIL;
            if stencil_range.aspect != 0 {
                self.set_layout(image, &stencil_range, stencil);
            }
            return;
        }
        self.set_layout(image, range, final_layout);
    }

    pub fn view_range(&self, view: ObjectId) -> Option<(ObjectId, SubresourceRange)> {
        let image = self.view_images.get(&view).copied()?;
        let range = self.view_ranges.get(&view).copied()?;
        Some((image, range))
    }

    pub fn buffer(&self, id: ObjectId) -> Result<vk::Buffer, Error> {
        self.buffers
            .get(&id)
            .copied()
            .ok_or(Error::MissingObject(id.raw()))
    }

    pub fn memory(&self, id: ObjectId) -> Result<vk::DeviceMemory, Error> {
        self.memories
            .get(&id)
            .map(|memory| memory.handle)
            .ok_or(Error::MissingObject(id.raw()))
    }

    pub fn memory_size(&self, id: ObjectId) -> Result<u64, Error> {
        self.memories
            .get(&id)
            .map(|memory| memory.size)
            .ok_or(Error::MissingObject(id.raw()))
    }

    pub fn timeline(&self, id: ObjectId) -> bool {
        self.timelines.contains(&id)
    }

    pub fn image_of_view(&self, view: ObjectId) -> Option<ObjectId> {
        self.view_images.get(&view).copied()
    }

    pub fn image_content(&self, id: ObjectId) -> Option<&ContentSnapshot> {
        self.start_contents
            .get(&id)
            .filter(|snapshot| matches!(snapshot.content, Content::Image { .. }))
    }

    pub fn descriptor_set(&self, set: ObjectId, sequence: u64) -> Result<vk::DescriptorSet, Error> {
        let sequences = self
            .descriptor_sequences
            .get(&set)
            .ok_or(Error::MissingDescriptorSnapshot(set))?;
        let index = sequences.partition_point(|candidate| *candidate <= sequence);
        if index == 0 {
            return Err(Error::MissingDescriptorSnapshot(set));
        }
        self.descriptor_sets
            .get(&(set, sequences[index - 1]))
            .copied()
            .ok_or(Error::MissingDescriptorSnapshot(set))
    }

    pub fn descriptor_buffer_set(
        &self,
        buffer: ObjectId,
        offset: u64,
        layout: ObjectId,
        sequence: u64,
    ) -> Result<vk::DescriptorSet, Error> {
        self.descriptor_buffer_sets
            .range((buffer, offset, layout, 0)..=(buffer, offset, layout, sequence))
            .next_back()
            .map(|(_, set)| *set)
            .ok_or(Error::MissingDescriptorSnapshot(layout))
    }

    fn create_dummies(&mut self, context: &Context, realm: usize) -> Result<(), Error> {
        const SIZE: u64 = 256;
        let device = &context.device;
        let buffer_info = vk::BufferCreateInfo::default()
            .size(SIZE)
            .usage(
                vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER
                    | vk::BufferUsageFlags::STORAGE_TEXEL_BUFFER
                    | vk::BufferUsageFlags::UNIFORM_BUFFER
                    | vk::BufferUsageFlags::STORAGE_BUFFER,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buffer = check("vkCreateBuffer", unsafe {
            device.create_buffer(&buffer_info, None)
        })?;
        self.dummies[realm].buffer = buffer;
        let requirements = unsafe { device.get_buffer_memory_requirements(buffer) };
        let (memory, offset) = self.arenas[realm].allocate(
            context,
            requirements.memory_type_bits,
            requirements.size.max(1),
            requirements.alignment,
            true,
            false,
        )?;
        check("vkBindBufferMemory", unsafe {
            device.bind_buffer_memory(buffer, memory, offset)
        })?;
        let view = |format: vk::Format| {
            let info = vk::BufferViewCreateInfo::default()
                .buffer(buffer)
                .format(format)
                .offset(0)
                .range(SIZE);
            check("vkCreateBufferView", unsafe {
                device.create_buffer_view(&info, None)
            })
        };
        self.dummies[realm].uniform_view = view(vk::Format::R8G8B8A8_UNORM)?;
        self.dummies[realm].storage_view = view(vk::Format::R32_UINT)?;
        let image_info = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .extent(vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            })
            .mip_levels(1)
            .array_layers(1)
            .samples(vk::SampleCountFlags::TYPE_1)
            .tiling(vk::ImageTiling::OPTIMAL)
            .usage(
                vk::ImageUsageFlags::SAMPLED
                    | vk::ImageUsageFlags::STORAGE
                    | vk::ImageUsageFlags::COLOR_ATTACHMENT
                    | vk::ImageUsageFlags::INPUT_ATTACHMENT,
            )
            .sharing_mode(vk::SharingMode::EXCLUSIVE)
            .initial_layout(vk::ImageLayout::UNDEFINED);
        let image = check("vkCreateImage", unsafe {
            device.create_image(&image_info, None)
        })?;
        self.dummies[realm].image = image;
        let requirements = unsafe { device.get_image_memory_requirements(image) };
        let (memory, offset) = self.arenas[realm].allocate(
            context,
            requirements.memory_type_bits,
            requirements.size.max(1),
            requirements.alignment,
            false,
            false,
        )?;
        check("vkBindImageMemory", unsafe {
            device.bind_image_memory(image, memory, offset)
        })?;
        let view_info = vk::ImageViewCreateInfo::default()
            .image(image)
            .view_type(vk::ImageViewType::TYPE_2D)
            .format(vk::Format::R8G8B8A8_UNORM)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        self.dummies[realm].image_view = check("vkCreateImageView", unsafe {
            device.create_image_view(&view_info, None)
        })?;
        self.dummies[realm].sampler = check("vkCreateSampler", unsafe {
            device.create_sampler(&vk::SamplerCreateInfo::default(), None)
        })?;
        Ok(())
    }

    pub fn transition_dummy(
        &self,
        device: &ash::Device,
        command_buffer: vk::CommandBuffer,
        realm: usize,
    ) {
        let barrier = vk::ImageMemoryBarrier::default()
            .old_layout(vk::ImageLayout::UNDEFINED)
            .new_layout(vk::ImageLayout::GENERAL)
            .src_access_mask(vk::AccessFlags::empty())
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .image(self.dummies[realm].image)
            .subresource_range(
                vk::ImageSubresourceRange::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .base_mip_level(0)
                    .level_count(1)
                    .base_array_layer(0)
                    .layer_count(1),
            );
        unsafe {
            device.cmd_pipeline_barrier(
                command_buffer,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                &[barrier],
            )
        };
    }

    pub fn destroy(&mut self) {
        let devices = std::mem::take(&mut self.devices);
        let accelerations = std::mem::take(&mut self.accelerations);
        let _ = std::mem::take(&mut self.ray_tracings);
        let owners = std::mem::take(&mut self.owners);
        let device_of = |id: ObjectId| &devices[owners.get(&id).copied().unwrap_or(0)];
        unsafe {
            for (id, shader) in std::mem::take(&mut self.shader_objects) {
                let realm = owners.get(&id).copied().unwrap_or(0);
                if let Some(destroy) = self.shader_object_destroys[realm] {
                    destroy(devices[realm].handle(), shader, std::ptr::null());
                }
            }
            for realm in 0..devices.len() {
                let device = &devices[realm];
                let dummy = &mut self.dummies[realm];
                if dummy.sampler != vk::Sampler::null() {
                    device.destroy_sampler(dummy.sampler, None);
                    dummy.sampler = vk::Sampler::null();
                }
                if dummy.image_view != vk::ImageView::null() {
                    device.destroy_image_view(dummy.image_view, None);
                    dummy.image_view = vk::ImageView::null();
                }
                if dummy.image != vk::Image::null() {
                    device.destroy_image(dummy.image, None);
                    dummy.image = vk::Image::null();
                }
                for view in [dummy.uniform_view, dummy.storage_view] {
                    if view != vk::BufferView::null() {
                        device.destroy_buffer_view(view, None);
                    }
                }
                dummy.uniform_view = vk::BufferView::null();
                dummy.storage_view = vk::BufferView::null();
                if dummy.buffer != vk::Buffer::null() {
                    device.destroy_buffer(dummy.buffer, None);
                    dummy.buffer = vk::Buffer::null();
                }
            }
            for (realm, pools) in std::mem::take(&mut self.descriptor_pools)
                .into_iter()
                .enumerate()
            {
                for pool in pools {
                    devices[realm].destroy_descriptor_pool(pool, None);
                }
            }
            for (id, semaphore) in std::mem::take(&mut self.semaphores) {
                device_of(id).destroy_semaphore(semaphore, None);
            }
            for (id, pool) in std::mem::take(&mut self.query_pools) {
                if let Some(pool) = pool {
                    device_of(id).destroy_query_pool(pool, None);
                }
            }
            for (id, event) in std::mem::take(&mut self.events) {
                device_of(id).destroy_event(event, None);
            }
            for (id, pipeline) in std::mem::take(&mut self.graphics_pipelines) {
                device_of(id).destroy_pipeline(pipeline, None);
            }
            for ((id, _), pipeline) in std::mem::take(&mut self.graphics_pipeline_variants) {
                device_of(id).destroy_pipeline(pipeline, None);
            }
            for (id, pipeline) in std::mem::take(&mut self.ray_tracing_pipelines) {
                device_of(id).destroy_pipeline(pipeline, None);
            }
            for (id, pipeline) in std::mem::take(&mut self.compute_pipelines) {
                device_of(id).destroy_pipeline(pipeline, None);
            }
            for (realm, scratch) in std::mem::take(&mut self.scratch).into_iter().enumerate() {
                if let Some(scratch) = scratch {
                    devices[realm].destroy_buffer(scratch.buffer, None);
                    devices[realm].free_memory(scratch.memory, None);
                }
            }
            for (id, layout) in std::mem::take(&mut self.pipeline_layouts) {
                device_of(id).destroy_pipeline_layout(layout, None);
            }
            for (id, framebuffer) in std::mem::take(&mut self.framebuffers) {
                device_of(id).destroy_framebuffer(framebuffer, None);
            }
            for (id, render_pass) in std::mem::take(&mut self.render_passes) {
                device_of(id).destroy_render_pass(render_pass, None);
            }
            for (id, layout) in std::mem::take(&mut self.set_layouts) {
                device_of(id).destroy_descriptor_set_layout(layout, None);
            }
            for (id, view) in std::mem::take(&mut self.texel_views) {
                device_of(id).destroy_buffer_view(view, None);
            }
            for ((set, _, _, _), view) in std::mem::take(&mut self.descriptor_views) {
                device_of(set).destroy_buffer_view(view, None);
            }
            for (id, view) in std::mem::take(&mut self.views) {
                device_of(id).destroy_image_view(view, None);
            }
            for (id, sampler) in std::mem::take(&mut self.samplers) {
                device_of(id).destroy_sampler(sampler, None);
            }
            for (id, conversion) in std::mem::take(&mut self.ycbcr_conversions) {
                device_of(id).destroy_sampler_ycbcr_conversion(conversion, None);
            }
            for (id, shader) in std::mem::take(&mut self.shaders) {
                device_of(id).destroy_shader_module(shader, None);
            }
            for (id, image) in std::mem::take(&mut self.images) {
                device_of(id).destroy_image(image, None);
            }
            for (realm, temporary) in std::mem::take(&mut self.temporary).into_iter().enumerate() {
                for structure in temporary {
                    accelerations[realm].destroy_acceleration_structure(structure.handle, None);
                    devices[realm].destroy_buffer(structure.buffer, None);
                    devices[realm].free_memory(structure.memory, None);
                }
            }
            for (id, structure) in std::mem::take(&mut self.acceleration_structures) {
                let realm = owners.get(&id).copied().unwrap_or(0);
                accelerations[realm].destroy_acceleration_structure(structure.handle, None);
                devices[realm].destroy_buffer(structure.buffer, None);
                devices[realm].free_memory(structure.memory, None);
            }
            for (id, buffer) in std::mem::take(&mut self.buffers) {
                device_of(id).destroy_buffer(buffer, None);
            }
            for (realm, mut arena) in std::mem::take(&mut self.arenas).into_iter().enumerate() {
                arena.destroy(&devices[realm]);
            }
            for (id, memory) in std::mem::take(&mut self.owned) {
                device_of(id).free_memory(memory, None);
            }
            for (id, memory) in std::mem::take(&mut self.memories) {
                device_of(id).free_memory(memory.handle, None);
            }
        }
        self.descriptor_sets.clear();
        self.descriptor_sequences.clear();
    }
}

impl Drop for Scene {
    fn drop(&mut self) {
        self.destroy();
    }
}

fn barrier(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: vk::Image,
    old_layout: vk::ImageLayout,
    new_layout: vk::ImageLayout,
    range: &SubresourceRange,
) {
    let barrier = vk::ImageMemoryBarrier::default()
        .old_layout(old_layout)
        .new_layout(new_layout)
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(
            vk::ImageSubresourceRange::default()
                .aspect_mask(vk::ImageAspectFlags::from_raw(range.aspect))
                .base_mip_level(range.base_mip_level)
                .level_count(range.level_count)
                .base_array_layer(range.base_array_layer)
                .layer_count(range.layer_count),
        )
        .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[],
            &[],
            &[barrier],
        );
    }
}

fn capture_acceleration_structure_kind(
    capture: &Capture,
    id: ObjectId,
) -> Result<vk::AccelerationStructureTypeKHR, Error> {
    match capture.objects.get(id).map(|entry| &entry.object) {
        Some(Object::AccelerationStructure(structure)) => Ok(
            vk::AccelerationStructureTypeKHR::from_raw(structure.kind as i32),
        ),
        _ => Err(Error::MissingObject(id.raw())),
    }
}

fn captured_sparse_geometry(memory: &lampas_model::vulkan::SparseImageMemory) -> String {
    let aspects = memory
        .aspects
        .iter()
        .map(|aspect| {
            format!(
                "0x{:x} {}x{}x{}, mip tail lod {} size {} offset {} stride {}",
                aspect.aspect,
                aspect.granularity[0],
                aspect.granularity[1],
                aspect.granularity[2],
                aspect.mip_tail_first_lod,
                aspect.mip_tail_size,
                aspect.mip_tail_offset,
                aspect.mip_tail_stride
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    format!("blocks of {} bytes ({aspects})", memory.block_bytes)
}

fn replay_sparse_geometry(
    block_bytes: u64,
    requirements: &[vk::SparseImageMemoryRequirements],
) -> String {
    let aspects = requirements
        .iter()
        .map(|requirement| {
            format!(
                "0x{:x} {}x{}x{}, mip tail lod {} size {} offset {} stride {}",
                requirement.format_properties.aspect_mask.as_raw(),
                requirement.format_properties.image_granularity.width,
                requirement.format_properties.image_granularity.height,
                requirement.format_properties.image_granularity.depth,
                requirement.image_mip_tail_first_lod,
                requirement.image_mip_tail_size,
                requirement.image_mip_tail_offset,
                requirement.image_mip_tail_stride
            )
        })
        .collect::<Vec<_>>()
        .join("; ");
    format!("blocks of {block_bytes} bytes ({aspects})")
}

#[derive(Clone, Debug)]
pub struct RayTracingHandles {
    pub captured: Vec<u8>,
    pub replay: Vec<u8>,
    pub handle_size: usize,
}
