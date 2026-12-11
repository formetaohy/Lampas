use std::collections::{BTreeMap, BTreeSet};

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{
    DescriptorBinding, DescriptorBindingContent, DescriptorContent, DescriptorCounts,
    DescriptorKind, DescriptorSetLayout, Object,
};

use crate::context::{Context, image_layout};
use crate::error::{Error, check};
use crate::object::Scene;

const SUPPORTED: [vk::DescriptorType; 14] = [
    vk::DescriptorType::SAMPLER,
    vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
    vk::DescriptorType::SAMPLED_IMAGE,
    vk::DescriptorType::STORAGE_IMAGE,
    vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
    vk::DescriptorType::STORAGE_TEXEL_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER,
    vk::DescriptorType::STORAGE_BUFFER,
    vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
    vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
    vk::DescriptorType::INPUT_ATTACHMENT,
    vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
    vk::DescriptorType::INLINE_UNIFORM_BLOCK,
    vk::DescriptorType::MUTABLE_EXT,
];

const INLINE_UNIFORM_BLOCK_TYPE: u32 = 1_000_138_000;
const VARIABLE_COUNT: u32 = vk::DescriptorBindingFlags::VARIABLE_DESCRIPTOR_COUNT.as_raw();
const UPDATE_AFTER_BIND: u32 = vk::DescriptorBindingFlags::UPDATE_AFTER_BIND.as_raw();
const UPDATE_AFTER_BIND_POOL: u32 =
    vk::DescriptorSetLayoutCreateFlags::UPDATE_AFTER_BIND_POOL.as_raw();

pub fn descriptor_type(raw: u32) -> Option<vk::DescriptorType> {
    SUPPORTED
        .into_iter()
        .find(|candidate| candidate.as_raw() as u32 == raw)
}

fn descriptor_layout(capture: &Capture, id: ObjectId) -> Result<&DescriptorSetLayout, Error> {
    match capture.objects.get(id).map(|entry| &entry.object) {
        Some(Object::DescriptorSetLayout(layout)) => Ok(layout),
        _ => Err(Error::MissingObject(id.raw())),
    }
}

fn binding_of(layout: &DescriptorSetLayout, binding: u32) -> Result<&DescriptorBinding, Error> {
    layout
        .bindings
        .iter()
        .find(|candidate| candidate.binding == binding)
        .ok_or(Error::MissingObject(binding))
}

pub fn binding_count(counts: &DescriptorCounts, binding: &DescriptorBinding) -> Result<u32, Error> {
    counts
        .get(binding.binding)
        .ok_or(Error::MissingDescriptorCount(binding.binding))
}

enum SnapshotSource {
    Set(ObjectId, u64),
    Buffer(ObjectId, u64, ObjectId, u64),
}

struct Snapshot {
    source: SnapshotSource,
    layout: ObjectId,
    counts: DescriptorCounts,
    bindings: Vec<DescriptorBindingContent>,
    update_after_bind: bool,
}

pub fn create_descriptors(
    scene: &mut Scene,
    federation: &crate::federation::Federation,
    capture: &Capture,
) -> Result<(), Error> {
    let mut snapshots = Vec::new();
    for ((set, sequence), bindings) in &capture.descriptor_snapshots {
        let Some(Object::DescriptorSet(descriptor_set)) =
            capture.objects.get(*set).map(|entry| &entry.object)
        else {
            return Err(Error::MissingObject(set.raw()));
        };
        snapshots.push(snapshot(
            capture,
            SnapshotSource::Set(*set, *sequence),
            descriptor_set.layout,
            descriptor_set.counts.clone(),
            bindings.clone(),
        )?);
    }
    for ((buffer, offset, layout, sequence), set) in &capture.descriptor_buffer_sets {
        snapshots.push(snapshot(
            capture,
            SnapshotSource::Buffer(*buffer, *offset, *layout, *sequence),
            *layout,
            set.counts.clone(),
            set.bindings.clone(),
        )?);
    }
    if snapshots.is_empty() {
        return Ok(());
    }
    let snapshot_realms: Vec<usize> = snapshots
        .iter()
        .map(|snapshot| match snapshot.source {
            SnapshotSource::Set(set, _) => scene.owner(set),
            SnapshotSource::Buffer(buffer, _, _, _) => scene.owner(buffer),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let realm_count = federation.realms.len();
    let mut realm_pools: Vec<[Option<vk::DescriptorPool>; 2]> = Vec::new();
    for realm in 0..realm_count {
        let context = federation.realm(realm);
        let mut pools = [None; 2];
        for update_after_bind in [false, true] {
            let selected: Vec<&Snapshot> = snapshots
                .iter()
                .zip(snapshot_realms.iter())
                .filter(|(snapshot, snapshot_realm)| {
                    snapshot.update_after_bind == update_after_bind && **snapshot_realm == realm
                })
                .map(|(snapshot, _)| snapshot)
                .collect();
            if selected.is_empty() {
                continue;
            }
            let mut sizes: BTreeMap<u32, u32> = BTreeMap::new();
            let mut inline_bindings = 0u32;
            for snapshot in &selected {
                let layout = descriptor_layout(capture, snapshot.layout)?;
                count_sizes(&mut sizes, layout, &snapshot.counts)?;
                inline_bindings += layout
                    .bindings
                    .iter()
                    .filter(|binding| binding.descriptor_type == INLINE_UNIFORM_BLOCK_TYPE)
                    .count() as u32;
            }
            let pool_sizes: Vec<vk::DescriptorPoolSize> = sizes
                .into_iter()
                .map(|(raw, count)| {
                    vk::DescriptorPoolSize::default()
                        .ty(vk::DescriptorType::from_raw(raw as i32))
                        .descriptor_count(count)
                })
                .collect();
            let mut inline_pool = vk::DescriptorPoolInlineUniformBlockCreateInfo::default()
                .max_inline_uniform_block_bindings(inline_bindings);
            let mut pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(selected.len() as u32)
                .pool_sizes(&pool_sizes);
            if inline_bindings != 0 {
                pool_info = pool_info.push_next(&mut inline_pool);
            }
            if update_after_bind {
                pool_info = pool_info.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
            }
            let pool = check("vkCreateDescriptorPool", unsafe {
                context.device.create_descriptor_pool(&pool_info, None)
            })?;
            pools[usize::from(update_after_bind)] = Some(pool);
        }
        realm_pools.push(pools);
    }
    for (realm, pools) in realm_pools.iter().enumerate() {
        scene.descriptor_pools[realm] = pools.iter().flatten().copied().collect();
    }
    create_descriptor_views(scene, federation, capture, &snapshots)?;
    for (snapshot, &realm) in snapshots.iter().zip(snapshot_realms.iter()) {
        let context = federation.realm(realm);
        let pool = realm_pools[realm][usize::from(snapshot.update_after_bind)]
            .ok_or(Error::MissingObject(snapshot.layout.raw()))?;
        let handle = allocate_set(
            scene,
            context,
            capture,
            pool,
            snapshot.layout,
            &snapshot.counts,
        )?;
        match snapshot.source {
            SnapshotSource::Set(set, sequence) => {
                scene
                    .descriptor_sequences
                    .entry(set)
                    .or_default()
                    .push(sequence);
                scene.descriptor_sets.insert((set, sequence), handle);
            }
            SnapshotSource::Buffer(buffer, offset, layout, sequence) => {
                scene
                    .descriptor_buffer_sets
                    .insert((buffer, offset, layout, sequence), handle);
            }
        }
        write_set(
            context,
            scene,
            capture,
            handle,
            snapshot.layout,
            &snapshot.counts,
            &snapshot.bindings,
            realm,
        )?;
    }
    for sequences in scene.descriptor_sequences.values_mut() {
        sequences.sort_unstable();
    }
    Ok(())
}

fn create_descriptor_views(
    scene: &mut Scene,
    federation: &crate::federation::Federation,
    capture: &Capture,
    snapshots: &[Snapshot],
) -> Result<(), Error> {
    let mut wanted: BTreeSet<(ObjectId, u64, u64, u32)> = BTreeSet::new();
    for snapshot in snapshots {
        for binding in &snapshot.bindings {
            if let DescriptorContent::TexelBufferRange {
                buffer,
                offset,
                size,
                format,
            } = &binding.content
            {
                wanted.insert((*buffer, *offset, *size, *format));
            }
        }
    }
    for (buffer, offset, size, format) in wanted {
        let handle = *scene
            .buffers
            .get(&buffer)
            .ok_or(Error::MissingObject(buffer.raw()))?;
        let declared = match capture.objects.get(buffer).map(|entry| &entry.object) {
            Some(Object::Buffer(buffer)) => buffer.size,
            _ => return Err(Error::MissingObject(buffer.raw())),
        };
        let range = if size == 0 || size == u64::MAX {
            vk::WHOLE_SIZE
        } else {
            let end = offset.saturating_add(size);
            if end > declared {
                return Err(Error::DescriptorRange {
                    id: buffer.raw(),
                    offset,
                    size,
                    limit: declared,
                });
            }
            size
        };
        let info = vk::BufferViewCreateInfo::default()
            .buffer(handle)
            .format(vk::Format::from_raw(format as i32))
            .offset(offset)
            .range(range);
        let context = federation.object_realm(capture, buffer)?;
        let view = check("vkCreateBufferView", unsafe {
            context.device.create_buffer_view(&info, None)
        })?;
        scene
            .descriptor_views
            .insert((buffer, offset, size, format), view);
    }
    Ok(())
}

fn snapshot(
    capture: &Capture,
    source: SnapshotSource,
    layout: ObjectId,
    counts: DescriptorCounts,
    bindings: Vec<DescriptorBindingContent>,
) -> Result<Snapshot, Error> {
    let layout_object = descriptor_layout(capture, layout)?;
    let update_after_bind = layout_object.flags & UPDATE_AFTER_BIND_POOL != 0
        || layout_object
            .bindings
            .iter()
            .any(|binding| binding.flags & UPDATE_AFTER_BIND != 0);
    Ok(Snapshot {
        source,
        layout,
        counts,
        bindings,
        update_after_bind,
    })
}

fn allocate_set(
    scene: &Scene,
    context: &Context,
    capture: &Capture,
    pool: vk::DescriptorPool,
    layout_id: ObjectId,
    counts: &DescriptorCounts,
) -> Result<vk::DescriptorSet, Error> {
    let layout = scene
        .set_layouts
        .get(&layout_id)
        .copied()
        .ok_or(Error::MissingObject(layout_id.raw()))?;
    let variable = descriptor_layout(capture, layout_id)?
        .bindings
        .iter()
        .find(|binding| binding.flags & VARIABLE_COUNT != 0)
        .map(|binding| binding_count(counts, binding))
        .transpose()?;
    let mut allocate = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(std::slice::from_ref(&layout));
    let mut variable_counts = variable.map(|count| [count]);
    let mut variable_info = vk::DescriptorSetVariableDescriptorCountAllocateInfo::default();
    if let Some(counts) = variable_counts.as_mut() {
        variable_info = variable_info.descriptor_counts(counts);
        allocate = allocate.push_next(&mut variable_info);
    }
    let allocated = check("vkAllocateDescriptorSets", unsafe {
        context.device.allocate_descriptor_sets(&allocate)
    })?;
    Ok(allocated[0])
}

fn count_sizes(
    sizes: &mut BTreeMap<u32, u32>,
    layout: &DescriptorSetLayout,
    counts: &DescriptorCounts,
) -> Result<(), Error> {
    for binding in &layout.bindings {
        *sizes.entry(binding.descriptor_type).or_default() += binding_count(counts, binding)?;
    }
    Ok(())
}

pub fn push_descriptors(
    scene: &Scene,
    context: &Context,
    capture: &Capture,
    buffer: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    layout_id: ObjectId,
    set: u32,
    bindings: &[DescriptorBindingContent],
) -> Result<(), Error> {
    let push = context
        .optional
        .push_descriptor_set
        .ok_or(Error::MissingExtension(
            "push descriptors, which the capture uses",
        ))?;
    let layout = *scene
        .pipeline_layouts
        .get(&layout_id)
        .ok_or(Error::MissingObject(layout_id.raw()))?;
    let Some(Object::PipelineLayout(pipeline_layout)) =
        capture.objects.get(layout_id).map(|entry| &entry.object)
    else {
        return Err(Error::MissingObject(layout_id.raw()));
    };
    let set_layout = pipeline_layout
        .set_layouts
        .get(set as usize)
        .copied()
        .ok_or(Error::MissingPushDescriptorSet(set))?;
    let written = Writes::build(scene, descriptor_layout(capture, set_layout)?, bindings)?;
    if !written.extension.is_empty() {
        return Err(Error::UnsupportedCommand(
            "push descriptor of an acceleration structure or inline uniform block",
        ));
    }
    let writes = written.writes();
    if writes.is_empty() {
        return Ok(());
    }
    unsafe {
        push(
            buffer,
            bind_point,
            layout,
            set,
            writes.len() as u32,
            writes.as_ptr(),
        )
    };
    Ok(())
}

fn write_set(
    context: &Context,
    scene: &Scene,
    capture: &Capture,
    set: vk::DescriptorSet,
    layout_id: ObjectId,
    counts: &DescriptorCounts,
    bindings: &[DescriptorBindingContent],
    realm: usize,
) -> Result<(), Error> {
    let layout = descriptor_layout(capture, layout_id)?;
    let written = Writes::build(scene, layout, bindings)?;
    let mut writes = written.writes();
    for write in &mut writes {
        *write = write.dst_set(set);
    }
    if !writes.is_empty() {
        unsafe { context.device.update_descriptor_sets(&writes, &[]) };
    }
    write_extension_descriptors(context, set, &written.extension)?;
    fill_unwritten(
        context,
        scene,
        layout,
        set,
        counts,
        &written.produced,
        realm,
    )?;
    Ok(())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InfoKind {
    Buffer,
    Image,
    Texel,
}

struct Plan {
    binding: u32,
    array_index: u32,
    descriptor_type: vk::DescriptorType,
    kind: InfoKind,
    first: usize,
    count: u32,
}

pub struct Writes {
    buffers: Vec<vk::DescriptorBufferInfo>,
    images: Vec<vk::DescriptorImageInfo>,
    texels: Vec<vk::BufferView>,
    plans: Vec<Plan>,
    pub produced: Vec<(u32, u32)>,
    pub extension: Vec<ExtensionWrite>,
}

pub enum ExtensionWrite {
    AccelerationStructure {
        binding: u32,
        array_index: u32,
        structure: vk::AccelerationStructureKHR,
    },
    InlineUniform {
        binding: u32,
        offset: u32,
        bytes: Vec<u8>,
    },
}

impl Writes {
    pub fn build(
        scene: &Scene,
        layout: &DescriptorSetLayout,
        bindings: &[DescriptorBindingContent],
    ) -> Result<Self, Error> {
        let mut ordered: Vec<&DescriptorBindingContent> = bindings.iter().collect();
        ordered.sort_by_key(|binding| (binding.binding, binding.array_index));
        let mut writes = Self {
            buffers: Vec::new(),
            images: Vec::new(),
            texels: Vec::new(),
            plans: Vec::new(),
            produced: Vec::new(),
            extension: Vec::new(),
        };
        for binding in ordered {
            let descriptor = binding_of(layout, binding.binding)?;
            if matches!(binding.content, DescriptorContent::Unused) {
                continue;
            }
            match &binding.content {
                DescriptorContent::AccelerationStructure {
                    acceleration_structure,
                } => {
                    let structure = if acceleration_structure.is_none() {
                        vk::AccelerationStructureKHR::null()
                    } else {
                        scene
                            .acceleration_structure(*acceleration_structure)?
                            .handle
                    };
                    writes
                        .extension
                        .push(ExtensionWrite::AccelerationStructure {
                            binding: binding.binding,
                            array_index: binding.array_index,
                            structure,
                        });
                    writes.produced.push((binding.binding, binding.array_index));
                    continue;
                }
                DescriptorContent::InlineUniform { bytes } => {
                    writes.extension.push(ExtensionWrite::InlineUniform {
                        binding: binding.binding,
                        offset: binding.array_index,
                        bytes: bytes.clone(),
                    });
                    writes.produced.push((binding.binding, binding.array_index));
                    continue;
                }
                _ => {}
            }
            let declared = descriptor_type(descriptor.descriptor_type)
                .ok_or(Error::UnsupportedDescriptorType(descriptor.descriptor_type))?;
            let descriptor_type = if declared == vk::DescriptorType::MUTABLE_EXT {
                descriptor_kind_type(binding.descriptor_type)
                    .ok_or(Error::UnsupportedDescriptorType(descriptor.descriptor_type))?
            } else {
                declared
            };
            if !descriptor.immutable_samplers.is_empty()
                && descriptor_type == vk::DescriptorType::SAMPLER
            {
                continue;
            }
            let (kind, first) = match &binding.content {
                DescriptorContent::Unused
                | DescriptorContent::AccelerationStructure { .. }
                | DescriptorContent::InlineUniform { .. } => continue,
                DescriptorContent::Buffer {
                    buffer,
                    offset,
                    size,
                } => {
                    let handle = if buffer.is_none() {
                        vk::Buffer::null()
                    } else {
                        *scene
                            .buffers
                            .get(buffer)
                            .ok_or(Error::MissingObject(buffer.raw()))?
                    };
                    writes.buffers.push(
                        vk::DescriptorBufferInfo::default()
                            .buffer(handle)
                            .offset(*offset)
                            .range(if *size == 0 || handle == vk::Buffer::null() {
                                vk::WHOLE_SIZE
                            } else {
                                *size
                            }),
                    );
                    (InfoKind::Buffer, writes.buffers.len() - 1)
                }
                DescriptorContent::Image {
                    view,
                    sampler,
                    layout: recorded,
                } => {
                    let image_view = if view.is_none() {
                        vk::ImageView::null()
                    } else {
                        *scene
                            .views
                            .get(view)
                            .ok_or(Error::MissingObject(view.raw()))?
                    };
                    let sampler = match sampler {
                        Some(_) if !descriptor.immutable_samplers.is_empty() => vk::Sampler::null(),
                        Some(sampler) => *scene
                            .samplers
                            .get(sampler)
                            .ok_or(Error::MissingObject(sampler.raw()))?,
                        None => vk::Sampler::null(),
                    };
                    writes.images.push(
                        vk::DescriptorImageInfo::default()
                            .image_view(image_view)
                            .sampler(sampler)
                            .image_layout(image_layout(*recorded)),
                    );
                    (InfoKind::Image, writes.images.len() - 1)
                }
                DescriptorContent::TexelBuffer { view } => {
                    let buffer_view = if view.is_none() {
                        vk::BufferView::null()
                    } else {
                        *scene
                            .texel_views
                            .get(view)
                            .ok_or(Error::MissingObject(view.raw()))?
                    };
                    writes.texels.push(buffer_view);
                    (InfoKind::Texel, writes.texels.len() - 1)
                }
                DescriptorContent::TexelBufferRange {
                    buffer,
                    offset,
                    size,
                    format,
                } => {
                    let buffer_view = *scene
                        .descriptor_views
                        .get(&(*buffer, *offset, *size, *format))
                        .ok_or(Error::MissingObject(buffer.raw()))?;
                    writes.texels.push(buffer_view);
                    (InfoKind::Texel, writes.texels.len() - 1)
                }
            };
            writes.plan(binding, descriptor_type, kind, first);
            writes.produced.push((binding.binding, binding.array_index));
        }
        Ok(writes)
    }

    fn plan(
        &mut self,
        binding: &DescriptorBindingContent,
        descriptor_type: vk::DescriptorType,
        kind: InfoKind,
        first: usize,
    ) {
        if let Some(last) = self.plans.last_mut()
            && last.binding == binding.binding
            && last.kind == kind
            && last.first + last.count as usize == first
            && last.array_index + last.count == binding.array_index
        {
            last.count += 1;
            return;
        }
        self.plans.push(Plan {
            binding: binding.binding,
            array_index: binding.array_index,
            descriptor_type,
            kind,
            first,
            count: 1,
        });
    }

    pub fn writes(&self) -> Vec<vk::WriteDescriptorSet<'_>> {
        self.plans
            .iter()
            .map(|plan| {
                let range = plan.first..plan.first + plan.count as usize;
                let write = vk::WriteDescriptorSet::default()
                    .dst_binding(plan.binding)
                    .dst_array_element(plan.array_index)
                    .descriptor_type(plan.descriptor_type)
                    .descriptor_count(plan.count);
                match plan.kind {
                    InfoKind::Buffer => write.buffer_info(&self.buffers[range]),
                    InfoKind::Image => write.image_info(&self.images[range]),
                    InfoKind::Texel => write.texel_buffer_view(&self.texels[range]),
                }
            })
            .collect()
    }
}

fn write_extension_descriptors(
    context: &Context,
    set: vk::DescriptorSet,
    extension: &[ExtensionWrite],
) -> Result<(), Error> {
    for write in extension {
        match write {
            ExtensionWrite::AccelerationStructure {
                binding,
                array_index,
                structure,
            } => {
                let structures = [*structure];
                let mut info = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                    .acceleration_structures(&structures);
                let descriptor = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(*binding)
                    .dst_array_element(*array_index)
                    .descriptor_type(vk::DescriptorType::ACCELERATION_STRUCTURE_KHR)
                    .descriptor_count(1)
                    .push_next(&mut info);
                unsafe { context.device.update_descriptor_sets(&[descriptor], &[]) };
            }
            ExtensionWrite::InlineUniform {
                binding,
                offset,
                bytes,
            } => {
                let mut inline = vk::WriteDescriptorSetInlineUniformBlock::default().data(bytes);
                let descriptor = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(*binding)
                    .dst_array_element(*offset)
                    .descriptor_type(vk::DescriptorType::INLINE_UNIFORM_BLOCK)
                    .descriptor_count(bytes.len() as u32)
                    .push_next(&mut inline);
                unsafe { context.device.update_descriptor_sets(&[descriptor], &[]) };
            }
        }
    }
    Ok(())
}

fn fill_unwritten(
    context: &Context,
    scene: &Scene,
    layout: &DescriptorSetLayout,
    set: vk::DescriptorSet,
    counts: &DescriptorCounts,
    produced: &[(u32, u32)],
    realm: usize,
) -> Result<(), Error> {
    for descriptor in &layout.bindings {
        let Some(layout_type) = descriptor_type(descriptor.descriptor_type) else {
            continue;
        };
        if !descriptor.immutable_samplers.is_empty() && layout_type == vk::DescriptorType::SAMPLER {
            continue;
        }
        let count = binding_count(counts, descriptor)?;
        let resolved_type = if layout_type == vk::DescriptorType::MUTABLE_EXT {
            let Some(first) = descriptor.mutable_types.first() else {
                continue;
            };
            let Some(resolved) = descriptor_type(*first) else {
                continue;
            };
            resolved
        } else {
            layout_type
        };
        if resolved_type == vk::DescriptorType::INLINE_UNIFORM_BLOCK {
            if produced
                .iter()
                .any(|(binding, _)| *binding == descriptor.binding)
            {
                continue;
            }
            let bytes = vec![0u8; count as usize];
            let mut inline = vk::WriteDescriptorSetInlineUniformBlock::default().data(&bytes);
            let write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(descriptor.binding)
                .dst_array_element(0)
                .descriptor_type(resolved_type)
                .descriptor_count(bytes.len() as u32)
                .push_next(&mut inline);
            unsafe { context.device.update_descriptor_sets(&[write], &[]) };
            continue;
        }
        if resolved_type == vk::DescriptorType::ACCELERATION_STRUCTURE_KHR {
            for element in
                (0..count).filter(|index| !produced.contains(&(descriptor.binding, *index)))
            {
                let structures = [vk::AccelerationStructureKHR::null()];
                let mut info = vk::WriteDescriptorSetAccelerationStructureKHR::default()
                    .acceleration_structures(&structures);
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(descriptor.binding)
                    .dst_array_element(element)
                    .descriptor_type(resolved_type)
                    .descriptor_count(1)
                    .push_next(&mut info);
                unsafe { context.device.update_descriptor_sets(&[write], &[]) };
            }
            continue;
        }
        let missing: Vec<u32> = (0..count)
            .filter(|index| !produced.contains(&(descriptor.binding, *index)))
            .collect();
        if missing.is_empty() {
            continue;
        }
        let info = vk::DescriptorBufferInfo::default()
            .buffer(scene.dummies[realm].buffer)
            .offset(0)
            .range(vk::WHOLE_SIZE);
        let sampler = vk::DescriptorImageInfo::default()
            .image_view(vk::ImageView::null())
            .sampler(scene.dummies[realm].sampler)
            .image_layout(vk::ImageLayout::GENERAL);
        let image = vk::DescriptorImageInfo::default()
            .image_view(scene.dummies[realm].image_view)
            .sampler(vk::Sampler::null())
            .image_layout(vk::ImageLayout::GENERAL);
        let combined = vk::DescriptorImageInfo::default()
            .image_view(scene.dummies[realm].image_view)
            .sampler(scene.dummies[realm].sampler)
            .image_layout(vk::ImageLayout::GENERAL);
        for element in missing {
            let mut write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(descriptor.binding)
                .dst_array_element(element)
                .descriptor_type(resolved_type)
                .descriptor_count(1);
            write = match resolved_type {
                vk::DescriptorType::SAMPLER => write.image_info(std::slice::from_ref(&sampler)),
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                    let info = if descriptor.immutable_samplers.is_empty() {
                        &combined
                    } else {
                        &image
                    };
                    write.image_info(std::slice::from_ref(info))
                }
                vk::DescriptorType::SAMPLED_IMAGE
                | vk::DescriptorType::STORAGE_IMAGE
                | vk::DescriptorType::INPUT_ATTACHMENT => {
                    write.image_info(std::slice::from_ref(&image))
                }
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER => write
                    .texel_buffer_view(std::slice::from_ref(&scene.dummies[realm].uniform_view)),
                vk::DescriptorType::STORAGE_TEXEL_BUFFER => write
                    .texel_buffer_view(std::slice::from_ref(&scene.dummies[realm].storage_view)),
                vk::DescriptorType::UNIFORM_BUFFER
                | vk::DescriptorType::STORAGE_BUFFER
                | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
                | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => {
                    write.buffer_info(std::slice::from_ref(&info))
                }
                _ => continue,
            };
            unsafe { context.device.update_descriptor_sets(&[write], &[]) };
        }
    }
    Ok(())
}

fn descriptor_kind_type(kind: DescriptorKind) -> Option<vk::DescriptorType> {
    Some(match kind {
        DescriptorKind::Sampler => vk::DescriptorType::SAMPLER,
        DescriptorKind::CombinedImageSampler => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        DescriptorKind::SampledImage => vk::DescriptorType::SAMPLED_IMAGE,
        DescriptorKind::StorageImage => vk::DescriptorType::STORAGE_IMAGE,
        DescriptorKind::UniformTexelBuffer => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        DescriptorKind::StorageTexelBuffer => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        DescriptorKind::UniformBuffer => vk::DescriptorType::UNIFORM_BUFFER,
        DescriptorKind::StorageBuffer => vk::DescriptorType::STORAGE_BUFFER,
        DescriptorKind::UniformBufferDynamic => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        DescriptorKind::StorageBufferDynamic => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        DescriptorKind::InputAttachment => vk::DescriptorType::INPUT_ATTACHMENT,
        DescriptorKind::InlineUniformBlock => vk::DescriptorType::INLINE_UNIFORM_BLOCK,
        DescriptorKind::AccelerationStructure => vk::DescriptorType::ACCELERATION_STRUCTURE_KHR,
        DescriptorKind::Mutable => return None,
    })
}
