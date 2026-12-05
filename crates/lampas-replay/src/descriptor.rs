use std::collections::BTreeMap;

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{Command, DescriptorBindingContent, DescriptorContent, Object};

use crate::context::{Context, image_layout};
use crate::error::{Error, check};
use crate::object::Scene;

const SUPPORTED: [vk::DescriptorType; 11] = [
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
];

fn descriptor_type(raw: u32) -> Result<vk::DescriptorType, Error> {
    SUPPORTED
        .into_iter()
        .find(|candidate| candidate.as_raw() as u32 == raw)
        .ok_or(Error::UnsupportedDescriptorType(raw))
}

pub fn create_descriptors(
    scene: &mut Scene,
    context: &Context,
    capture: &Capture,
) -> Result<(), Error> {
    let mut sizes: BTreeMap<u32, u32> = BTreeMap::new();
    let mut max_sets = 0u32;
    let mut mutable = false;
    let mut snapshots = Vec::new();
    for ((set, sequence), bindings) in &capture.descriptor_snapshots {
        let layout_id = match capture.objects.get(*set).map(|entry| &entry.object) {
            Some(Object::DescriptorSet(descriptor_set)) => descriptor_set.layout,
            _ => return Err(Error::MissingObject(set.raw())),
        };
        max_sets += 1;
        mutable |= count_sizes(&mut sizes, capture, layout_id)?;
        snapshots.push(((*set, *sequence), layout_id, bindings.as_slice()));
    }
    let push_entries = push_entries(capture)?;
    for (_, layout_id, _) in &push_entries {
        max_sets += 1;
        mutable |= count_sizes(&mut sizes, capture, *layout_id)?;
    }
    if max_sets == 0 {
        return Ok(());
    }
    let pool_sizes: Vec<vk::DescriptorPoolSize> = sizes
        .into_iter()
        .map(|(raw, count)| {
            Ok(vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::from_raw(raw as i32))
                .descriptor_count(count))
        })
        .collect::<Result<_, Error>>()?;
    let mut pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(max_sets)
        .pool_sizes(&pool_sizes);
    if mutable {
        pool_info = pool_info.flags(vk::DescriptorPoolCreateFlags::UPDATE_AFTER_BIND);
    }
    let pool = check("vkCreateDescriptorPool", unsafe {
        context.device.create_descriptor_pool(&pool_info, None)
    })?;
    scene.descriptor_pool = Some(pool);
    let mut allocated = Vec::with_capacity(snapshots.len());
    for (key, layout_id, bindings) in &snapshots {
        let handle = allocate_set(context, scene, pool, *layout_id)?;
        if let Some(sequences) = scene.descriptor_sequences.get_mut(&key.0) {
            sequences.push(key.1);
        } else {
            scene.descriptor_sequences.insert(key.0, vec![key.1]);
        }
        scene.descriptor_sets.insert(*key, handle);
        allocated.push((handle, *layout_id, bindings.to_vec()));
    }
    for (key, layout_id, bindings) in push_entries {
        let handle = allocate_set(context, scene, pool, layout_id)?;
        scene.push_sets.insert(key, handle);
        scene.push_bindings.insert(key, bindings.clone());
        allocated.push((handle, layout_id, bindings));
    }
    for sequences in scene.descriptor_sequences.values_mut() {
        sequences.sort_unstable();
    }
    for (handle, layout_id, bindings) in allocated {
        write_set(context, scene, capture, handle, layout_id, &bindings)?;
    }
    Ok(())
}

fn allocate_set(
    context: &Context,
    scene: &Scene,
    pool: vk::DescriptorPool,
    layout_id: ObjectId,
) -> Result<vk::DescriptorSet, Error> {
    let layout = scene
        .set_layouts
        .get(&layout_id)
        .copied()
        .ok_or(Error::MissingObject(layout_id.raw()))?;
    let allocate = vk::DescriptorSetAllocateInfo::default()
        .descriptor_pool(pool)
        .set_layouts(std::slice::from_ref(&layout));
    let allocated = check("vkAllocateDescriptorSets", unsafe {
        context.device.allocate_descriptor_sets(&allocate)
    })?;
    Ok(allocated[0])
}

fn count_sizes(
    sizes: &mut BTreeMap<u32, u32>,
    capture: &Capture,
    layout_id: ObjectId,
) -> Result<bool, Error> {
    let layout = descriptor_layout(capture, layout_id)?;
    let mut mutable = false;
    for binding in &layout.bindings {
        if binding.flags & vk::DescriptorBindingFlags::UPDATE_AFTER_BIND.as_raw() != 0 {
            mutable = true;
        }
        descriptor_type(binding.descriptor_type)?;
        *sizes.entry(binding.descriptor_type).or_default() += binding.count.max(1);
    }
    Ok(mutable)
}

type PushEntry = ((u32, usize), ObjectId, Vec<DescriptorBindingContent>);

fn push_entries(capture: &Capture) -> Result<Vec<PushEntry>, Error> {
    let mut entries: Vec<PushEntry> = Vec::new();
    for recording in capture.recordings.keys() {
        let Some(commands) = capture.commands(*recording) else {
            continue;
        };
        for (index, command) in commands.iter().enumerate() {
            let Command::PushDescriptorSet {
                layout,
                set: set_index,
                bindings,
                ..
            } = command
            else {
                continue;
            };
            let Some(Object::PipelineLayout(layout)) =
                capture.objects.get(*layout).map(|entry| &entry.object)
            else {
                return Err(Error::MissingObject(layout.raw()));
            };
            let layout_id = layout
                .set_layouts
                .get(*set_index as usize)
                .copied()
                .ok_or(Error::MissingPushDescriptorSet(*set_index))?;
            entries.push(((*recording, index), layout_id, bindings.clone()));
        }
    }
    Ok(entries)
}

fn descriptor_layout(
    capture: &Capture,
    id: ObjectId,
) -> Result<&lampas_model::vulkan::DescriptorSetLayout, Error> {
    match capture.objects.get(id).map(|entry| &entry.object) {
        Some(Object::DescriptorSetLayout(layout)) => Ok(layout),
        _ => Err(Error::MissingObject(id.raw())),
    }
}

fn write_set(
    context: &Context,
    scene: &Scene,
    capture: &Capture,
    set: vk::DescriptorSet,
    layout_id: ObjectId,
    bindings: &[DescriptorBindingContent],
) -> Result<(), Error> {
    let layout = descriptor_layout(capture, layout_id)?;
    let mut produced: Vec<(u32, u32)> = Vec::new();
    for binding in bindings {
        let descriptor = layout
            .bindings
            .iter()
            .find(|candidate| candidate.binding == binding.binding)
            .ok_or(Error::MissingObject(layout_id.raw()))?;
        if !descriptor.immutable_samplers.is_empty()
            && !matches!(&binding.content, DescriptorContent::Image { .. })
        {
            continue;
        }
        if binding.array_index >= descriptor.count.max(1) {
            return Err(Error::MissingObject(binding.binding));
        }
        let descriptor_type = descriptor_type(descriptor.descriptor_type)?;
        produced.push((binding.binding, binding.array_index));
        match &binding.content {
            DescriptorContent::Unused => {}
            DescriptorContent::Buffer {
                buffer,
                offset,
                size,
            } => {
                let handle = scene
                    .buffers
                    .get(buffer)
                    .copied()
                    .ok_or(Error::MissingObject(buffer.raw()))?;
                let info = vk::DescriptorBufferInfo::default()
                    .buffer(handle)
                    .offset(*offset)
                    .range(if *size == 0 { vk::WHOLE_SIZE } else { *size });
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding.binding)
                    .dst_array_element(binding.array_index)
                    .descriptor_type(descriptor_type)
                    .descriptor_count(1)
                    .buffer_info(std::slice::from_ref(&info));
                unsafe { context.device.update_descriptor_sets(&[write], &[]) };
            }
            DescriptorContent::Image {
                view,
                sampler,
                layout,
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
                    Some(sampler) => *scene
                        .samplers
                        .get(sampler)
                        .ok_or(Error::MissingObject(sampler.raw()))?,
                    None => vk::Sampler::null(),
                };
                let info = vk::DescriptorImageInfo::default()
                    .image_view(image_view)
                    .sampler(sampler)
                    .image_layout(image_layout(*layout));
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding.binding)
                    .dst_array_element(binding.array_index)
                    .descriptor_type(descriptor_type)
                    .descriptor_count(1)
                    .image_info(std::slice::from_ref(&info));
                unsafe { context.device.update_descriptor_sets(&[write], &[]) };
            }
            DescriptorContent::TexelBuffer { view } => {
                let buffer_view = *scene
                    .texel_views
                    .get(view)
                    .ok_or(Error::MissingObject(view.raw()))?;
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding.binding)
                    .dst_array_element(binding.array_index)
                    .descriptor_type(descriptor_type)
                    .descriptor_count(1)
                    .texel_buffer_view(std::slice::from_ref(&buffer_view));
                unsafe { context.device.update_descriptor_sets(&[write], &[]) };
            }
        }
    }
    fill_unwritten(context, scene, layout, set, &produced)?;
    Ok(())
}
fn fill_unwritten(
    context: &Context,
    scene: &Scene,
    layout: &lampas_model::vulkan::DescriptorSetLayout,
    set: vk::DescriptorSet,
    produced: &[(u32, u32)],
) -> Result<(), Error> {
    for descriptor in &layout.bindings {
        if !descriptor.immutable_samplers.is_empty() {
            continue;
        }
        let descriptor_type = descriptor_type(descriptor.descriptor_type)?;
        let missing: Vec<u32> = (0..descriptor.count.max(1))
            .filter(|index| !produced.contains(&(descriptor.binding, *index)))
            .collect();
        if missing.is_empty() {
            continue;
        }
        let info = vk::DescriptorBufferInfo::default()
            .buffer(scene.dummy.buffer)
            .offset(0)
            .range(256);
        let sampler = vk::DescriptorImageInfo::default()
            .image_view(vk::ImageView::null())
            .sampler(scene.dummy.sampler)
            .image_layout(vk::ImageLayout::GENERAL);
        let image = vk::DescriptorImageInfo::default()
            .image_view(scene.dummy.image_view)
            .sampler(vk::Sampler::null())
            .image_layout(vk::ImageLayout::GENERAL);
        let combined = vk::DescriptorImageInfo::default()
            .image_view(scene.dummy.image_view)
            .sampler(scene.dummy.sampler)
            .image_layout(vk::ImageLayout::GENERAL);
        for element in missing {
            let mut write = vk::WriteDescriptorSet::default()
                .dst_set(set)
                .dst_binding(descriptor.binding)
                .dst_array_element(element)
                .descriptor_type(descriptor_type)
                .descriptor_count(1);
            write = match descriptor_type {
                vk::DescriptorType::SAMPLER => write.image_info(std::slice::from_ref(&sampler)),
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER => {
                    write.image_info(std::slice::from_ref(&combined))
                }
                vk::DescriptorType::SAMPLED_IMAGE
                | vk::DescriptorType::STORAGE_IMAGE
                | vk::DescriptorType::INPUT_ATTACHMENT => {
                    write.image_info(std::slice::from_ref(&image))
                }
                vk::DescriptorType::UNIFORM_TEXEL_BUFFER => {
                    write.texel_buffer_view(std::slice::from_ref(&scene.dummy.uniform_view))
                }
                vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
                    write.texel_buffer_view(std::slice::from_ref(&scene.dummy.storage_view))
                }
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
