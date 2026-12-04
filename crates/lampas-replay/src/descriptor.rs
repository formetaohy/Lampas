use std::collections::{BTreeMap, BTreeSet};

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::{
    Command, DescriptorBindingContent, DescriptorContent, Object, Submission,
};

use crate::context::Context;
use crate::error::{Error, check};
use crate::object::Scene;

type PushEntry = ((u32, usize), ObjectId);

pub fn create_descriptors(
    scene: &mut Scene,
    context: &Context,
    capture: &Capture,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    let mut sizes: BTreeMap<u32, u32> = BTreeMap::new();
    let mut max_sets = 0u32;
    for entry in capture.objects.iter() {
        if let Object::DescriptorSet(set) = &entry.object {
            max_sets += 1;
            let layout = descriptor_layout(capture, set.layout)?;
            for binding in &layout.bindings {
                *sizes.entry(binding.descriptor_type).or_default() += binding.count.max(1);
            }
        }
    }
    let push_entries = push_entries(capture)?;
    for (_, layout_id) in &push_entries {
        max_sets += 1;
        let layout = descriptor_layout(capture, *layout_id)?;
        for binding in &layout.bindings {
            *sizes.entry(binding.descriptor_type).or_default() += binding.count.max(1);
        }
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
    for entry in capture.objects.iter() {
        let Object::DescriptorSet(set) = &entry.object else {
            continue;
        };
        let layout = scene
            .set_layouts
            .get(&set.layout)
            .copied()
            .ok_or(Error::MissingObject(set.layout.raw()))?;
        let allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(pool)
            .set_layouts(std::slice::from_ref(&layout));
        let allocated = check("vkAllocateDescriptorSets", unsafe {
            context.device.allocate_descriptor_sets(&allocate)
        })?;
        scene.descriptor_sets.insert(entry.id, allocated[0]);
    }
    for ((recording, index), layout_id) in push_entries {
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
        scene.push_sets.insert((recording, index), allocated[0]);
        scene.push_layouts.insert((recording, index), layout_id);
        if let Some(command) = capture
            .commands(recording)
            .and_then(|commands| commands.get(index))
            && let Command::PushDescriptorSet { bindings, .. } = command
        {
            write_set(
                context,
                scene,
                capture,
                allocated[0],
                layout_id,
                bindings,
                warnings,
            )?;
        }
    }
    Ok(())
}

pub fn write_submission_sets(
    context: &Context,
    scene: &Scene,
    capture: &Capture,
    submission: &Submission,
    warnings: &mut Vec<String>,
) -> Result<(), Error> {
    if submission.descriptor_sequence == 0 {
        return Ok(());
    }
    for entry in capture.objects.iter() {
        let Object::DescriptorSet(set) = &entry.object else {
            continue;
        };
        let Some(handle) = scene.descriptor_sets.get(&entry.id).copied() else {
            continue;
        };
        let Some(bindings) = capture.descriptor_bindings(entry.id, submission.descriptor_sequence)
        else {
            continue;
        };
        write_set(
            context, scene, capture, handle, set.layout, bindings, warnings,
        )?;
    }
    Ok(())
}

fn push_entries(capture: &Capture) -> Result<Vec<PushEntry>, Error> {
    let mut entries = Vec::new();
    for recording in capture.recordings.keys() {
        let Some(commands) = capture.commands(*recording) else {
            continue;
        };
        for (index, command) in commands.iter().enumerate() {
            if let Command::PushDescriptorSet {
                layout,
                set: set_index,
                ..
            } = command
            {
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
                entries.push(((*recording, index), layout_id));
            }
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
                    .image_layout(vk::ImageLayout::from_raw(*layout as i32));
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding.binding)
                    .dst_array_element(binding.array_index)
                    .descriptor_type(descriptor_type)
                    .descriptor_count(1)
                    .image_info(std::slice::from_ref(&info));
                unsafe { context.device.update_descriptor_sets(&[write], &[]) };
            }
            DescriptorContent::TexelBuffer { .. } => {
                warnings.push(format!(
                    "descriptor binding {}.{} is a texel buffer, which replay cannot bind",
                    binding.binding, binding.array_index
                ));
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

pub fn bound_descriptor_sets(capture: &Capture, recording: u32) -> BTreeSet<ObjectId> {
    let mut sets = BTreeSet::new();
    collect_bound_sets(capture, recording, &mut sets, &mut BTreeSet::new());
    sets
}

fn collect_bound_sets(
    capture: &Capture,
    recording: u32,
    sets: &mut BTreeSet<ObjectId>,
    visited: &mut BTreeSet<u32>,
) {
    if !visited.insert(recording) {
        return;
    }
    let Some(commands) = capture.commands(recording) else {
        return;
    };
    for command in commands {
        match command {
            Command::BindDescriptorSets { sets: bound, .. } => {
                sets.extend(bound.iter().copied().filter(|set| !set.is_none()));
            }
            Command::ExecuteCommands { command_buffers } => {
                for child in command_buffers {
                    collect_bound_sets(capture, child.recording, sets, visited);
                }
            }
            _ => {}
        }
    }
}
