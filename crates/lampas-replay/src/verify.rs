use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_image::{ImageAspect, PixelFormat, mip_extent};
use lampas_model::vulkan::{Content, ContentLayer, ContentSamples, SubresourceRange};

use crate::context::{Context, image_layout};
use crate::error::{Error, check};
use crate::object::Scene;
use crate::patch::Span;
use crate::replay::{
    ReadbackBuffer, barrier, create_extraction_buffer, create_readback_buffer, subresource_range,
};

#[derive(Clone, Copy, Debug)]
pub struct Difference {
    pub resource: ObjectId,
    pub differing: u64,
    pub compared: u64,
    pub max_difference: u8,
}

#[derive(Clone, Debug, Default)]
pub struct Totals {
    pub compared: u64,
    pub differing: u64,
    pub unreadable: u64,
    pub unverified: u64,
    pub discarded: u64,
    pub relocated: u64,
    pub max_difference: u8,
    pub first_difference: Option<u64>,
    pub resources: usize,
    pub unordered: Vec<ObjectId>,
    pub differences: Vec<Difference>,
}

impl Totals {
    pub fn add(&mut self, other: &Totals) {
        self.resources += other.resources;
        self.compared = self.compared.saturating_add(other.compared);
        self.differing = self.differing.saturating_add(other.differing);
        self.unreadable = self.unreadable.saturating_add(other.unreadable);
        self.unverified = self.unverified.saturating_add(other.unverified);
        self.discarded = self.discarded.saturating_add(other.discarded);
        self.relocated = self.relocated.saturating_add(other.relocated);
        self.max_difference = self.max_difference.max(other.max_difference);
        if self.first_difference.is_none() {
            self.first_difference = other.first_difference;
        }
        for resource in &other.unordered {
            if !self.unordered.contains(resource) {
                self.unordered.push(*resource);
            }
        }
        self.differences.extend(other.differences.iter().copied());
    }

    fn bytes(&mut self, expected: &[u8], actual: &[u8]) {
        for (left, right) in expected.iter().zip(actual.iter()) {
            self.compared += 1;
            if left != right {
                self.differing += 1;
                self.max_difference = self.max_difference.max(left.abs_diff(*right));
                if self.first_difference.is_none() {
                    self.first_difference = Some(self.compared - 1);
                }
            }
        }
        if actual.len() < expected.len() {
            let missing = (expected.len() - actual.len()) as u64;
            self.compared += missing;
            self.differing += missing;
        }
    }

    fn relocated_bytes(&mut self, expected: &[u8], actual: &[u8], spans: &[Span]) {
        if spans.is_empty() {
            self.bytes(expected, actual);
            return;
        }
        let limit = expected.len().min(actual.len()) as u64;
        let mut index = 0u64;
        for span in spans {
            let start = span.offset.max(index);
            let end = span.offset.saturating_add(span.width).min(limit);
            if start >= end {
                continue;
            }
            self.bytes(
                &expected[index as usize..start as usize],
                &actual[index as usize..start as usize],
            );
            self.relocated = self.relocated.saturating_add(end - start);
            index = end;
        }
        if index < limit {
            self.bytes(
                &expected[index as usize..limit as usize],
                &actual[index as usize..limit as usize],
            );
        }
        if (actual.len() as u64) < expected.len() as u64 {
            self.bytes(&expected[actual.len()..], &[]);
        }
    }

    fn unreadable(&mut self, bytes: u64) {
        self.unreadable = self.unreadable.saturating_add(bytes);
    }
}

struct Reader<'a> {
    scene: &'a Scene,
    context: &'a Context,
    queue: vk::Queue,
    family: u32,
    extraction: Option<Extraction>,
}

struct Extraction {
    extractor: lampas_multisample::Extractor,
    pool: vk::DescriptorPool,
}

struct SamplePlan<'a> {
    layer: &'a ContentLayer,
    packing: lampas_multisample::SamplePacking,
    extent: [u32; 3],
    size: u64,
    offset: u64,
    view: vk::ImageView,
    set: vk::DescriptorSet,
}

const SAMPLE_ALIGNMENT: u64 = 16;

fn align(value: u64) -> u64 {
    value.div_ceil(SAMPLE_ALIGNMENT) * SAMPLE_ALIGNMENT
}

impl Extraction {
    fn create(context: &Context) -> Result<Self, Error> {
        let extractor = lampas_multisample::Extractor::create(&context.device)
            .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(4096),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(4096),
        ];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(4096)
            .pool_sizes(&sizes);
        let pool = check("vkCreateDescriptorPool", unsafe {
            context.device.create_descriptor_pool(&info, None)
        })?;
        Ok(Self { extractor, pool })
    }
}

impl Drop for Reader<'_> {
    fn drop(&mut self) {
        let Some(extraction) = self.extraction.take() else {
            return;
        };
        unsafe {
            self.context
                .device
                .destroy_descriptor_pool(extraction.pool, None);
        }
        extraction.extractor.destroy(&self.context.device);
    }
}

fn read_layout(aspect: ImageAspect) -> vk::ImageLayout {
    if aspect == ImageAspect::Color {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    }
}

impl Reader<'_> {
    fn extraction(&mut self) -> Result<&Extraction, Error> {
        if self.extraction.is_none() {
            self.extraction = Some(Extraction::create(self.context)?);
        }
        Ok(self
            .extraction
            .as_ref()
            .expect("lampas extraction is created before it is used"))
    }

    fn samples(
        &mut self,
        id: ObjectId,
        format: PixelFormat,
        extent: [u32; 3],
        layers: &[ContentLayer],
    ) -> Result<Vec<Vec<u8>>, Error> {
        let context = self.context;
        let device = &context.device;
        let scene = self.scene;
        let queue = self.queue;
        let family = self.family;
        let image = scene.image(id)?;
        let mut plans: Vec<SamplePlan<'_>> = Vec::with_capacity(layers.len());
        let mut total = 0u64;
        for layer in layers {
            let Some(packing) = lampas_multisample::SamplePacking::of(format, layer.aspect) else {
                return Err(Error::UnreadableSample {
                    id,
                    format: format.name(),
                    aspect: layer.aspect.name(),
                });
            };
            let mip = mip_extent(extent, layer.mip_level);
            let size = packing.padded_plane_bytes(mip[0], mip[1]);
            let offset = align(total);
            plans.push(SamplePlan {
                layer,
                packing,
                extent: mip,
                size,
                offset,
                view: vk::ImageView::null(),
                set: vk::DescriptorSet::null(),
            });
            total = offset.saturating_add(size.max(1));
        }
        let staging = create_extraction_buffer(context, total.max(4))?;
        let extraction = self.extraction()?;
        unsafe {
            device.reset_descriptor_pool(extraction.pool, vk::DescriptorPoolResetFlags::empty())
        }
        .map_err(|source| Error::Vulkan {
            call: "vkResetDescriptorPool",
            source,
        })?;
        let set_layouts = [extraction.extractor.set_layout()];
        for plan in &mut plans {
            let Some(view_format) = lampas_multisample::sample_view_format(
                format,
                plan.layer.aspect,
                format.vulkan_code(),
            ) else {
                return Err(Error::UnreadableSample {
                    id,
                    format: format.name(),
                    aspect: plan.layer.aspect.name(),
                });
            };
            let view = check("vkCreateImageView", unsafe {
                device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .format(vk::Format::from_raw(view_format as i32))
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(vk::ImageAspectFlags::from_raw(
                                    lampas_model::vulkan::layout::aspect_flag(plan.layer.aspect),
                                ))
                                .base_mip_level(plan.layer.mip_level)
                                .level_count(1)
                                .base_array_layer(plan.layer.array_layer)
                                .layer_count(1),
                        ),
                    None,
                )
            })?;
            plan.view = view;
            let sets = check("vkAllocateDescriptorSets", unsafe {
                device.allocate_descriptor_sets(
                    &vk::DescriptorSetAllocateInfo::default()
                        .descriptor_pool(extraction.pool)
                        .set_layouts(&set_layouts),
                )
            })?;
            plan.set = sets[0];
            let mut image_info = vk::DescriptorImageInfo::default();
            let mut buffer_info = vk::DescriptorBufferInfo::default();
            let writes = lampas_multisample::extract_descriptor_writes(
                plan.set,
                view,
                read_layout(plan.layer.aspect),
                staging.buffer,
                &mut image_info,
                &mut buffer_info,
            );
            unsafe { device.update_descriptor_sets(&writes, &[]) };
        }
        let mut transitions: Vec<(SubresourceRange, vk::ImageLayout, vk::ImageLayout)> = Vec::new();
        for plan in &plans {
            let range = SubresourceRange {
                aspect: lampas_model::vulkan::layout::aspect_flag(plan.layer.aspect),
                base_mip_level: plan.layer.mip_level,
                level_count: 1,
                base_array_layer: plan.layer.array_layer,
                layer_count: 1,
            };
            let target = read_layout(plan.layer.aspect);
            for transition in
                lampas_model::vulkan::merge_depth_stencil(scene.transitions(id, &range, target)?)
            {
                let entry = (transition.range, image_layout(transition.from), target);
                if transitions.contains(&entry) {
                    continue;
                }
                transitions.push(entry);
            }
        }
        let recorded = context.one_shot(queue, family, |buffer| {
            for (range, current, target) in &transitions {
                barrier(
                    device,
                    buffer,
                    image,
                    *current,
                    *target,
                    subresource_range(range),
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::SHADER_READ,
                );
            }
            for plan in &plans {
                extraction.extractor.record(
                    device,
                    buffer,
                    plan.set,
                    plan.packing,
                    [0, 0],
                    plan.extent[0],
                    plan.extent[1],
                    plan.layer.sample,
                    plan.offset,
                );
            }
            let visible = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::HOST_READ);
            unsafe {
                device.cmd_pipeline_barrier(
                    buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[visible],
                    &[],
                    &[],
                )
            };
            for (range, current, target) in transitions.iter().rev() {
                if *current == vk::ImageLayout::UNDEFINED {
                    continue;
                }
                barrier(
                    device,
                    buffer,
                    image,
                    *target,
                    *current,
                    subresource_range(range),
                    vk::AccessFlags::SHADER_READ,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                );
            }
            Ok::<(), Error>(())
        });
        for plan in &plans {
            unsafe { device.destroy_image_view(plan.view, None) };
        }
        if let Err(error) = recorded? {
            unsafe {
                device.destroy_buffer(staging.buffer, None);
                device.free_memory(staging.memory, None);
            }
            return Err(error);
        }
        let data = self.copy_samples(&staging, &plans, total);
        unsafe {
            device.destroy_buffer(staging.buffer, None);
            device.free_memory(staging.memory, None);
        }
        data
    }

    fn copy_samples(
        &self,
        staging: &ReadbackBuffer,
        plans: &[SamplePlan<'_>],
        total: u64,
    ) -> Result<Vec<Vec<u8>>, Error> {
        if total == 0 {
            return Ok(plans.iter().map(|_| Vec::new()).collect());
        }
        let device = &self.context.device;
        let pointer = check("vkMapMemory", unsafe {
            device.map_memory(staging.memory, 0, total, vk::MemoryMapFlags::empty())
        })?;
        let bytes = unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), total as usize) };
        let data = plans
            .iter()
            .map(|plan| {
                let start = plan.offset as usize;
                bytes[start..start + plan.size as usize].to_vec()
            })
            .collect();
        unsafe { device.unmap_memory(staging.memory) };
        Ok(data)
    }
}

impl Reader<'_> {
    fn buffer(&self, id: ObjectId, size: u64) -> Result<Vec<u8>, Error> {
        if size == 0 {
            return Ok(Vec::new());
        }
        let source = self.scene.buffer(id)?;
        let staging = create_readback_buffer(self.context, size)?;
        let device = &self.context.device;
        unsafe {
            self.context.one_shot(self.queue, self.family, |buffer| {
                let region = vk::BufferCopy::default().src_offset(0).size(size);
                device.cmd_copy_buffer(buffer, source, staging.buffer, &[region]);
                Ok::<(), Error>(())
            })??;
        }
        self.copy_out(&staging, size)
    }

    fn image(
        &self,
        id: ObjectId,
        layer: &ContentLayer,
        format: lampas_image::PixelFormat,
        extent: [u32; 3],
    ) -> Result<Vec<u8>, Error> {
        let size = layer.data.len() as u64;
        if size == 0 {
            return Ok(Vec::new());
        }
        let layout = format
            .aspect_layout(layer.aspect)
            .ok_or(Error::MissingContent(id))?;
        let geometry = layout.geometry(extent, layer.mip_level);
        if geometry.bytes() != size || geometry.row_bytes != layer.row_pitch {
            return Err(Error::ContentGeometry {
                id,
                mip_level: layer.mip_level,
                array_layer: layer.array_layer,
                aspect: layer.aspect.name(),
            });
        }
        let aspect_extent = geometry.copy_extent;
        let source = self.scene.image(id)?;
        let staging = create_readback_buffer(self.context, size)?;
        let range = SubresourceRange {
            aspect: lampas_model::vulkan::layout::aspect_flag(layer.aspect),
            base_mip_level: layer.mip_level,
            level_count: 1,
            base_array_layer: layer.array_layer,
            layer_count: 1,
        };
        let transitions =
            self.scene
                .transitions(id, &range, vk::ImageLayout::TRANSFER_SRC_OPTIMAL)?;
        let mut merged: Vec<(SubresourceRange, vk::ImageLayout)> = Vec::new();
        for transition in lampas_model::vulkan::merge_depth_stencil(transitions) {
            let entry = (transition.range, image_layout(transition.from));
            if !merged.contains(&entry) {
                merged.push(entry);
            }
        }
        let device = &self.context.device;
        unsafe {
            self.context.one_shot(self.queue, self.family, |buffer| {
                for (range, current) in &merged {
                    barrier(
                        device,
                        buffer,
                        source,
                        *current,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        subresource_range(range),
                        vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                }
                let copy = vk::BufferImageCopy::default()
                    .buffer_offset(0)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::from_raw(
                                lampas_model::vulkan::layout::aspect_flag(layer.aspect),
                            ))
                            .mip_level(layer.mip_level)
                            .base_array_layer(layer.array_layer)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                    .image_extent(vk::Extent3D {
                        width: aspect_extent[0],
                        height: aspect_extent[1],
                        depth: aspect_extent[2],
                    });
                device.cmd_copy_image_to_buffer(
                    buffer,
                    source,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    staging.buffer,
                    &[copy],
                );
                for (range, current) in merged.iter().rev() {
                    if *current == vk::ImageLayout::UNDEFINED {
                        continue;
                    }
                    barrier(
                        device,
                        buffer,
                        source,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        *current,
                        subresource_range(range),
                        vk::AccessFlags::TRANSFER_READ,
                        vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                    );
                }
                Ok::<(), Error>(())
            })??;
        }
        self.copy_out(&staging, size)
    }

    fn memory(&self, id: ObjectId, offset: u64, size: u64) -> Result<Vec<u8>, Error> {
        if size == 0 {
            return Ok(Vec::new());
        }
        let handle = self.scene.memory(id)?;
        let allocation = self.scene.memory_size(id)?;
        let (alias, pad) = crate::content::bind_alias(
            &self.context.device,
            id,
            handle,
            offset,
            size,
            allocation,
            vk::BufferUsageFlags::TRANSFER_SRC,
        )?;
        let result = self.copy_alias(alias, pad, size);
        unsafe { self.context.device.destroy_buffer(alias, None) };
        result
    }

    fn copy_alias(&self, alias: vk::Buffer, pad: u64, size: u64) -> Result<Vec<u8>, Error> {
        let staging = create_readback_buffer(self.context, size)?;
        let device = &self.context.device;
        unsafe {
            self.context.one_shot(self.queue, self.family, |buffer| {
                let region = vk::BufferCopy::default().src_offset(pad).size(size);
                device.cmd_copy_buffer(buffer, alias, staging.buffer, &[region]);
                Ok::<(), Error>(())
            })??;
        }
        self.copy_out(&staging, size)
    }

    fn copy_out(&self, staging: &ReadbackBuffer, size: u64) -> Result<Vec<u8>, Error> {
        let device = &self.context.device;
        let pointer = check("vkMapMemory", unsafe {
            device.map_memory(staging.memory, 0, size, vk::MemoryMapFlags::empty())
        })?;
        let data =
            unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), size as usize) }.to_vec();
        unsafe {
            device.unmap_memory(staging.memory);
            device.destroy_buffer(staging.buffer, None);
            device.free_memory(staging.memory, None);
        }
        Ok(data)
    }
}

pub fn run(
    scene: &Scene,
    context: &Context,
    capture: &Capture,
    frame: u32,
    excluded: &[ObjectId],
    discarded: &std::collections::BTreeSet<(ObjectId, lampas_image::ImageAspect)>,
    relocated: &std::collections::BTreeMap<ObjectId, Vec<Span>>,
) -> Result<Totals, Error> {
    let (queue, family) = context.upload_queue(capture, frame)?;
    let mut reader = Reader {
        scene,
        context,
        queue,
        family,
        extraction: None,
    };
    let mut totals = Totals {
        unordered: excluded.to_vec(),
        ..Totals::default()
    };
    let ids: Vec<ObjectId> = capture
        .contents
        .keys()
        .filter_map(|(content_frame, id)| (*content_frame == frame).then_some(*id))
        .filter(|id| !excluded.contains(id))
        .collect();
    for id in ids {
        let Some(content) = capture.resource_content(frame, id) else {
            continue;
        };
        let (Some(start), Some(end)) = (content.start.as_ref(), content.end.as_ref()) else {
            continue;
        };
        if !start.complete || !end.complete {
            continue;
        }
        let mut resource = Totals::default();
        let empty: Vec<Span> = Vec::new();
        compare(
            &mut reader,
            id,
            &start.content,
            &end.content,
            discarded,
            relocated.get(&id).map_or(&empty, Vec::as_slice),
            &mut resource,
        )?;
        if resource.differing != 0 {
            resource.differences.push(Difference {
                resource: id,
                differing: resource.differing,
                compared: resource.compared,
                max_difference: resource.max_difference,
            });
            crate::replay::trace(&format!(
                "resource #{id} differs in {} of {} compared bytes, max {}",
                resource.differing, resource.compared, resource.max_difference
            ));
        }
        crate::replay::trace(&format!(
            "resource #{id} compared {} bytes, unreadable {}, unverified {}, discarded {}, relocated {}",
            resource.compared,
            resource.unreadable,
            resource.unverified,
            resource.discarded,
            resource.relocated
        ));
        resource.resources = 1;
        totals.add(&resource);
    }
    check("vkDeviceWaitIdle", unsafe {
        context.device.device_wait_idle()
    })?;
    Ok(totals)
}

fn compare(
    reader: &mut Reader<'_>,
    id: ObjectId,
    start: &Content,
    end: &Content,
    discarded: &std::collections::BTreeSet<(ObjectId, lampas_image::ImageAspect)>,
    spans: &[Span],
    totals: &mut Totals,
) -> Result<(), Error> {
    match (start, end) {
        (Content::Buffer { data: before, .. }, Content::Buffer { data: after, .. }) => {
            if after.len() != before.len() {
                totals.unreadable(after.len() as u64);
                return Ok(());
            }
            let actual = reader.buffer(id, after.len() as u64)?;
            totals.relocated_bytes(after, &actual, spans);
        }
        (Content::Memory { ranges: before, .. }, Content::Memory { ranges: after, .. }) => {
            for (index, range) in after.iter().enumerate() {
                let matching = before.get(index).filter(|expected| {
                    expected.offset == range.offset && expected.data.len() == range.data.len()
                });
                let Some(expected) = matching else {
                    totals.unreadable(range.data.len() as u64);
                    continue;
                };
                let actual = reader.memory(id, range.offset, range.data.len() as u64)?;
                debug_assert_eq!(expected.offset, range.offset);
                totals.bytes(&range.data, &actual);
            }
        }
        (
            Content::Image {
                format,
                extent,
                layers: before,
                samples,
                source_samples,
                ..
            },
            Content::Image { layers: after, .. },
        ) => {
            if samples.stored_samples() > 1 || *source_samples > 1 {
                compare_samples(
                    reader,
                    SampleRequest {
                        id,
                        format: *format,
                        extent: *extent,
                        before,
                        after,
                        samples: *samples,
                        source_samples: *source_samples,
                    },
                    discarded,
                    totals,
                )?;
                return Ok(());
            }
            for layer in after {
                if discarded.contains(&(id, layer.aspect)) {
                    totals.discarded = totals.discarded.saturating_add(layer.data.len() as u64);
                    continue;
                }
                let matching = before.iter().find(|candidate| {
                    candidate.mip_level == layer.mip_level
                        && candidate.array_layer == layer.array_layer
                        && candidate.sample == layer.sample
                        && candidate.aspect == layer.aspect
                        && candidate.data.len() == layer.data.len()
                });
                if matching.is_none() {
                    totals.unreadable(layer.data.len() as u64);
                    continue;
                }
                let actual = reader.image(id, layer, *format, *extent)?;
                totals.bytes(&layer.data, &actual);
            }
        }
        _ => totals.unreadable(end.byte_len()),
    }
    Ok(())
}

struct SampleRequest<'a> {
    id: ObjectId,
    format: PixelFormat,
    extent: [u32; 3],
    before: &'a [ContentLayer],
    after: &'a [ContentLayer],
    samples: ContentSamples,
    source_samples: u32,
}

fn compare_samples(
    reader: &mut Reader<'_>,
    request: SampleRequest<'_>,
    discarded: &std::collections::BTreeSet<(ObjectId, lampas_image::ImageAspect)>,
    totals: &mut Totals,
) -> Result<(), Error> {
    let SampleRequest {
        id,
        format,
        extent,
        before,
        after,
        samples,
        source_samples,
    } = request;
    let actual = reader.samples(id, format, extent, after)?;
    let mut groups = std::collections::BTreeSet::new();
    for (layer, read) in after.iter().zip(&actual) {
        groups.insert((layer.mip_level, layer.array_layer, layer.aspect));
        if discarded.contains(&(id, layer.aspect)) {
            totals.discarded = totals.discarded.saturating_add(layer.data.len() as u64);
            continue;
        }
        let matching = before.iter().any(|candidate| {
            candidate.mip_level == layer.mip_level
                && candidate.array_layer == layer.array_layer
                && candidate.sample == layer.sample
                && candidate.aspect == layer.aspect
                && candidate.data.len() == layer.data.len()
        });
        if !matching {
            totals.unreadable(layer.data.len() as u64);
            continue;
        }
        totals.bytes(&layer.data, read);
    }
    let stored = samples.stored_samples();
    if stored < source_samples {
        for layer in after {
            if !groups.contains(&(layer.mip_level, layer.array_layer, layer.aspect)) {
                continue;
            }
            totals.unverified = totals.unverified.saturating_add(
                layer.data.len() as u64 * u64::from(source_samples.saturating_sub(stored)),
            );
        }
    }
    Ok(())
}
