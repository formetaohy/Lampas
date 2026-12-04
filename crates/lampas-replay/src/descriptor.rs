use std::collections::BTreeMap;

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{Command, DescriptorBindingContent, DescriptorContent, Object};

use crate::context::{Context, image_layout};
use crate::error::{Error, check};
use crate::object::Scene;

pub fn create_descriptors(
    scene: &mut Scene,
    context: &Context,
    capture: &Capture,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    let mut sizes: BTreeMap<u32, u32> = BTreeMap::new();
    let mut max_sets = 0u32;
    let mut snapshots = Vec::new();
    for ((set, sequence), bindings) in &capture.descriptor_snapshots {
        let layout_id = match capture.objects.get(*set).map(|entry| &entry.object) {
            Some(Object::DescriptorSet(descriptor_set)) => descriptor_set.layout,
            _ => return Err(Error::MissingObject(set.raw())),
        };
        max_sets += 1;
        count_sizes(&mut sizes, capture, layout_id)?;
        snapshots.push(((*set, *sequence), layout_id, bindings.as_slice()));
    }
    let push_entries = push_entries(capture, warnings)?;
    for (_, layout_id, _) in &push_entries {
        max_sets += 1;
        count_sizes(&mut sizes, capture, *layout_id)?;
    }
    if max_sets == 0 {
        return Ok(());
    }
    let pool_sizes: Vec<vk::DescriptorPoolSize> = sizes
        .into_iter()
        .map(|(raw, count)| {
            Ok(vk::DescriptorPoolSize::default()
                .ty(pool_descriptor_type(raw)?)
                .descriptor_count(count))
        })
        .collect::<Result<_, Error>>()?;
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(max_sets)
        .pool_sizes(&pool_sizes);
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
        write_set(
            context, scene, capture, handle, layout_id, &bindings, warnings,
        )?;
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
) -> Result<(), Error> {
    let layout = descriptor_layout(capture, layout_id)?;
    for binding in &layout.bindings {
        *sizes.entry(binding.descriptor_type).or_default() += binding.count.max(1);
    }
    Ok(())
}

type PushEntry = ((u32, usize), ObjectId, Vec<DescriptorBindingContent>);

fn push_entries(capture: &Capture, warnings: &mut Vec<String>) -> Result<Vec<PushEntry>, Error> {
    let mut entries = Vec::new();
    for recording in capture.recordings.keys() {
        let Some(commands) = capture.commands(*recording) else {
            continue;
        };
        let mut states: BTreeMap<u32, Vec<DescriptorBindingContent>> = BTreeMap::new();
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
            let Some(layout_id) = layout.set_layouts.get(*set_index as usize).copied() else {
                warnings.push(format!(
                    "push descriptor set {set_index} has no pipeline layout entry and was skipped"
                ));
                continue;
            };
            let state = states.entry(*set_index).or_default();
            for write in bindings {
                match state.iter_mut().find(|existing| {
                    existing.binding == write.binding && existing.array_index == write.array_index
                }) {
                    Some(existing) => existing.content = write.content.clone(),
                    None => state.push(write.clone()),
                }
            }
            entries.push(((*recording, index), layout_id, state.clone()));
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
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    let layout = descriptor_layout(capture, layout_id)?;
    for binding in bindings {
        let Some(descriptor) = layout
            .bindings
            .iter()
            .find(|candidate| candidate.binding == binding.binding)
        else {
            warnings.push(format!(
                "descriptor set layout #{} has no binding {}",
                layout_id.raw(),
                binding.binding
            ));
            continue;
        };
        if !descriptor.immutable_samplers.is_empty() {
            continue;
        }
        let descriptor_type = pool_descriptor_type(descriptor.descriptor_type)
            .map_err(|_| Error::UnsupportedDescriptorType(descriptor.descriptor_type))?;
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
    Ok(())
}

fn pool_descriptor_type(raw: u32) -> Result<vk::DescriptorType, Error> {
    Ok(match raw {
        0 => vk::DescriptorType::SAMPLER,
        1 => vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
        2 => vk::DescriptorType::SAMPLED_IMAGE,
        3 => vk::DescriptorType::STORAGE_IMAGE,
        4 => vk::DescriptorType::UNIFORM_TEXEL_BUFFER,
        5 => vk::DescriptorType::STORAGE_TEXEL_BUFFER,
        6 => vk::DescriptorType::UNIFORM_BUFFER,
        7 => vk::DescriptorType::STORAGE_BUFFER,
        8 => vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC,
        9 => vk::DescriptorType::STORAGE_BUFFER_DYNAMIC,
        10 => vk::DescriptorType::INPUT_ATTACHMENT,
        value => return Err(Error::UnsupportedDescriptorType(value)),
    })
}
