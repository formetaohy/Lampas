use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::{Capture, ResourceSpan, UnorderedSpan};
use lampas_image::{ImageAspect, PixelFormat, mip_extent};
use lampas_model::vulkan::{
    Content, ContentLayer, ContentSamples, ContentSnapshot, SubresourceRange,
};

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
    pub first_difference: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    Relocated,
    Nondeterministic,
    Unordered,
    Unproven,
}

impl Skip {
    const fn rank(self) -> u8 {
        match self {
            Self::Relocated => 0,
            Self::Nondeterministic => 1,
            Self::Unordered => 2,
            Self::Unproven => 3,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Totals {
    pub compared: u64,
    pub differing: u64,
    pub unreadable: u64,
    pub unverified: u64,
    pub unproven: u64,
    pub discarded: u64,
    pub relocated: u64,
    pub nondeterministic: u64,
    pub unordered_bytes: u64,
    pub uncovered: usize,
    pub uncovered_bytes: u64,
    pub uncaptured: usize,
    pub uncaptured_bytes: u64,
    pub end_only: usize,
    pub end_only_bytes: u64,
    pub max_difference: u8,
    pub first_difference: Option<u64>,
    pub resources: usize,
    pub unordered: Vec<UnorderedSpan>,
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
        self.nondeterministic = self.nondeterministic.saturating_add(other.nondeterministic);
        self.unordered_bytes = self.unordered_bytes.saturating_add(other.unordered_bytes);
        self.uncovered += other.uncovered;
        self.uncovered_bytes = self.uncovered_bytes.saturating_add(other.uncovered_bytes);
        self.uncaptured += other.uncaptured;
        self.uncaptured_bytes = self.uncaptured_bytes.saturating_add(other.uncaptured_bytes);
        self.end_only += other.end_only;
        self.end_only_bytes = self.end_only_bytes.saturating_add(other.end_only_bytes);
        self.max_difference = self.max_difference.max(other.max_difference);
        if self.first_difference.is_none() {
            self.first_difference = other.first_difference;
        }
        for span in &other.unordered {
            if !self.unordered.contains(span) {
                self.unordered.push(*span);
            }
        }
        self.differences.extend(other.differences.iter().copied());
    }

    fn bytes(&mut self, base: u64, expected: &[u8], actual: &[u8]) {
        let expected_len = expected.len();
        let actual_len = actual.len();
        let shared = expected_len.min(actual_len);
        let mut differing = 0u64;
        let mut widest = 0u8;
        for (left, right) in expected[..shared].iter().zip(actual[..shared].iter()) {
            differing += u64::from(left != right);
            widest = widest.max(left.abs_diff(*right));
        }
        self.compared = self.compared.saturating_add(shared as u64);
        self.differing = self.differing.saturating_add(differing);
        self.max_difference = self.max_difference.max(widest);
        if differing > 0 && self.first_difference.is_none() {
            let first = expected[..shared]
                .iter()
                .zip(actual[..shared].iter())
                .position(|(left, right)| left != right)
                .unwrap_or(0);
            self.first_difference = Some(base.saturating_add(first as u64));
        }
        if actual_len < expected_len {
            let missing = (expected_len - actual_len) as u64;
            self.compared = self.compared.saturating_add(missing);
            self.differing = self.differing.saturating_add(missing);
            if self.first_difference.is_none() {
                self.first_difference = Some(base.saturating_add(actual_len as u64));
            }
        }
    }

    fn excluded_bytes(&mut self, base: u64, expected: &[u8], actual: &[u8], skips: &[SkipSpan]) {
        if skips.is_empty() {
            self.bytes(base, expected, actual);
            return;
        }
        let limit = expected.len().min(actual.len()) as u64;
        let mut index = 0u64;
        for span in skips {
            let start = span.offset.max(index);
            let end = span.offset.saturating_add(span.width).min(limit);
            if start >= end {
                continue;
            }
            self.bytes(
                base.saturating_add(index),
                &expected[index as usize..start as usize],
                &actual[index as usize..start as usize],
            );
            let width = end - start;
            match span.kind {
                Skip::Relocated => self.relocated = self.relocated.saturating_add(width),
                Skip::Nondeterministic => {
                    self.nondeterministic = self.nondeterministic.saturating_add(width);
                }
                Skip::Unordered => {
                    self.unordered_bytes = self.unordered_bytes.saturating_add(width);
                }
                Skip::Unproven => {
                    self.unproven = self.unproven.saturating_add(width);
                }
            }
            index = end;
        }
        if index < limit {
            self.bytes(
                base.saturating_add(index),
                &expected[index as usize..limit as usize],
                &actual[index as usize..limit as usize],
            );
        }
        if (actual.len() as u64) < expected.len() as u64 {
            self.bytes(
                base.saturating_add(actual.len() as u64),
                &expected[actual.len()..],
                &[],
            );
        }
    }

    fn unreadable(&mut self, bytes: u64) {
        self.unreadable = self.unreadable.saturating_add(bytes);
    }
}

#[derive(Clone, Copy, Debug)]
pub struct SkipSpan {
    pub offset: u64,
    pub width: u64,
    pub kind: Skip,
}

#[derive(Clone, Debug, Default)]
pub struct Coverage {
    pub bytes: Vec<(u64, u64)>,
    pub subresources: Vec<(u32, u32, u32)>,
}

impl Coverage {
    fn cover_bytes(&mut self, offset: u64, size: u64) {
        self.bytes.push((offset, offset.saturating_add(size)));
    }

    fn cover_span(&mut self, span: &ResourceSpan) {
        match span {
            ResourceSpan::Bytes { offset, size } => self.cover_bytes(*offset, *size),
            ResourceSpan::Subresource(range) => {
                for mip in range.base_mip_level
                    ..range
                        .base_mip_level
                        .saturating_add(range.level_count.max(1))
                {
                    for layer in range.base_array_layer
                        ..range
                            .base_array_layer
                            .saturating_add(range.layer_count.max(1))
                    {
                        let mut aspect = range.aspect;
                        while aspect != 0 {
                            let flag = aspect.isolate_lowest_one();
                            aspect &= aspect - 1;
                            self.subresources.push((flag, mip, layer));
                        }
                    }
                }
            }
            ResourceSpan::Whole => {}
        }
    }

    fn bytes_covered(&self, offset: u64, size: u64) -> Vec<(u64, u64)> {
        let end = offset.saturating_add(size);
        let mut spans: Vec<(u64, u64)> = self
            .bytes
            .iter()
            .filter(|(start, last)| *start < end && *last > offset)
            .map(|(start, last)| ((*start).max(offset), (*last).min(end)))
            .collect();
        spans.sort_unstable();
        spans.dedup();
        spans
    }

    fn covers_subresource(&self, aspect: u32, mip_level: u32, array_layer: u32) -> bool {
        self.subresources
            .iter()
            .any(|(flag, mip, layer)| *flag == aspect && *mip == mip_level && *layer == array_layer)
    }
}

pub fn write_coverage(
    frame: &lampas_frame::Frame,
) -> std::collections::BTreeMap<ObjectId, Coverage> {
    let mut coverage: std::collections::BTreeMap<ObjectId, Coverage> =
        std::collections::BTreeMap::new();
    for event in &frame.events {
        match event.kind {
            lampas_frame::EventKind::Copy
            | lampas_frame::EventKind::Clear
            | lampas_frame::EventKind::HostWrite
            | lampas_frame::EventKind::HostImage => {
                for edge in &event.edges {
                    if !edge.access.writes() {
                        continue;
                    }
                    coverage
                        .entry(edge.resource)
                        .or_default()
                        .cover_span(&edge.span);
                }
            }
            lampas_frame::EventKind::Pass => {
                for attachment in &event.attachments {
                    if attachment.image.is_none() {
                        continue;
                    }
                    let Some(subresource) = attachment.subresource else {
                        continue;
                    };
                    let mut aspects = subresource.aspect;
                    while aspects != 0 {
                        let flag = aspects.isolate_lowest_one();
                        aspects &= aspects - 1;
                        let clear = if flag == lampas_model::vulkan::layout::ASPECT_STENCIL {
                            attachment.stencil_load_op == 1
                        } else {
                            attachment.load_op == 1
                        };
                        if !clear {
                            continue;
                        }
                        for mip in subresource.base_mip_level
                            ..subresource
                                .base_mip_level
                                .saturating_add(subresource.level_count.max(1))
                        {
                            for layer in subresource.base_array_layer
                                ..subresource
                                    .base_array_layer
                                    .saturating_add(subresource.layer_count.max(1))
                            {
                                coverage
                                    .entry(attachment.image)
                                    .or_default()
                                    .subresources
                                    .push((flag, mip, layer));
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    coverage
}

fn skip_spans(
    relocated: &[Span],
    nondeterministic: &[Span],
    unordered: &[(u64, u64)],
) -> Vec<SkipSpan> {
    let mut spans: Vec<SkipSpan> = Vec::with_capacity(relocated.len() + nondeterministic.len());
    spans.extend(relocated.iter().map(|span| SkipSpan {
        offset: span.offset,
        width: span.width,
        kind: Skip::Relocated,
    }));
    spans.extend(nondeterministic.iter().map(|span| SkipSpan {
        offset: span.offset,
        width: span.width,
        kind: Skip::Nondeterministic,
    }));
    spans.extend(unordered.iter().map(|(start, end)| SkipSpan {
        offset: *start,
        width: end.saturating_sub(*start),
        kind: Skip::Unordered,
    }));
    spans.sort_unstable_by_key(|span| (span.offset, span.width));
    let mut merged: Vec<SkipSpan> = Vec::with_capacity(spans.len());
    for span in spans {
        match merged.last_mut() {
            Some(last) if span.offset < last.offset.saturating_add(last.width) => {
                let end = last
                    .offset
                    .saturating_add(last.width)
                    .max(span.offset + span.width);
                last.width = end - last.offset;
                if span.kind.rank() > last.kind.rank() {
                    last.kind = span.kind;
                }
            }
            _ => merged.push(span),
        }
    }
    merged
}

fn merge_ranges(ranges: &mut Vec<(u64, u64)>) {
    ranges.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::with_capacity(ranges.len());
    for &(start, end) in ranges.iter() {
        match merged.last_mut() {
            Some(last) if start <= last.1 => {
                last.1 = last.1.max(end);
            }
            _ => merged.push((start, end)),
        }
    }
    *ranges = merged;
}

fn buffer_exclusions(spans: &[ResourceSpan]) -> Vec<(u64, u64)> {
    let mut intervals = Vec::new();
    for span in spans {
        match span {
            ResourceSpan::Bytes { offset, size } => {
                if *size > 0 {
                    intervals.push((*offset, offset.saturating_add(*size)));
                }
            }
            ResourceSpan::Whole => intervals.push((0, u64::MAX)),
            ResourceSpan::Subresource(_) => {}
        }
    }
    intervals
}

fn unordered_layer(spans: &[ResourceSpan], layer: &ContentLayer) -> bool {
    spans.iter().any(|span| match span {
        ResourceSpan::Whole => true,
        ResourceSpan::Subresource(range) => range.covers(
            lampas_model::vulkan::layout::aspect_flag(layer.aspect),
            layer.mip_level,
            layer.array_layer,
        ),
        ResourceSpan::Bytes { .. } => false,
    })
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
    model: &lampas_frame::Frame,
    unproven: &[UnorderedSpan],
    discarded: &std::collections::BTreeSet<(ObjectId, lampas_image::ImageAspect, u32, u32)>,
    relocated: &std::collections::BTreeMap<ObjectId, Vec<Span>>,
    nondeterministic: &std::collections::BTreeMap<ObjectId, Vec<Span>>,
    frame_resources: &std::collections::BTreeSet<ObjectId>,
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
        unordered: unproven.to_vec(),
        ..Totals::default()
    };
    let mut spans: std::collections::BTreeMap<ObjectId, Vec<ResourceSpan>> =
        std::collections::BTreeMap::new();
    for span in unproven {
        spans.entry(span.resource).or_default().push(span.span);
    }
    let mut memory_unordered: std::collections::BTreeMap<ObjectId, Vec<(u64, u64)>> =
        std::collections::BTreeMap::new();
    for (resource, resource_spans) in &spans {
        if capture.sparse_images.contains_key(resource)
            && resource_spans
                .iter()
                .any(|span| matches!(span, ResourceSpan::Bytes { .. }))
        {
            crate::replay::trace(&format!(
                "resource #{resource} is a sparse image touched without any ordering the frame proves through host byte coordinates, so replay cannot map those bytes onto backing memory and leaves them out of the unordered accounting"
            ));
        }
        let segments = lampas_frame::unordered_memory_spans(
            capture,
            frame,
            *resource,
            resource_spans.as_slice(),
        );
        let mut by_memory: std::collections::BTreeMap<ObjectId, u64> =
            std::collections::BTreeMap::new();
        for &(memory, offset, size) in &segments {
            memory_unordered
                .entry(memory)
                .or_default()
                .push((offset, offset.saturating_add(size)));
            *by_memory.entry(memory).or_insert(0) += size;
        }
        for (memory, bytes) in by_memory {
            crate::replay::trace(&format!(
                "resource #{resource} is a sparse resource touched without any ordering the frame proves, so the unordered spans are mapped onto memory object #{memory} and {bytes} byte(s) are left out of the comparison"
            ));
        }
    }
    for segments in memory_unordered.values_mut() {
        merge_ranges(segments);
    }
    let mut opaque: std::collections::BTreeMap<ObjectId, Vec<Span>> = nondeterministic.clone();
    for (structure, builds) in &capture.acceleration_builds {
        if let Some(entry) = capture.objects.get(*structure)
            && let lampas_model::vulkan::Object::AccelerationStructure(object) = &entry.object
            && let Some(backing) = object.backing.filter(|id| !id.is_none())
        {
            opaque.entry(backing).or_default().push(Span {
                offset: object.backing_offset,
                width: object.size.max(1),
            });
        }
        for build in builds {
            if build.scratch.buffer.is_none() {
                continue;
            }
            let width = crate::replay::build_scratch_size(scene, context, capture, build)
                .unwrap_or(0)
                .max(1);
            opaque.entry(build.scratch.buffer).or_default().push(Span {
                offset: build.scratch.offset,
                width,
            });
        }
    }
    let nondeterministic = &opaque;
    let coverages = write_coverage(model);
    let residency = lampas_frame::residency(capture, frame);
    let mut ids: std::collections::BTreeSet<ObjectId> = capture
        .contents
        .keys()
        .filter_map(|(content_frame, id)| (*content_frame == frame).then_some(*id))
        .collect();
    ids.extend(frame_resources.iter().copied());
    let empty: Vec<Span> = Vec::new();
    let none: Vec<ResourceSpan> = Vec::new();
    let mut gap_ranges: std::collections::BTreeSet<(ObjectId, u64, u64)> =
        std::collections::BTreeSet::new();
    for id in ids {
        let content = capture.resource_content(frame, id);
        let Some(content) = content else {
            if let Some(sparse) = residency.get(&id) {
                let mut gap_bytes: u64 = 0;
                for &(memory, offset, size) in &sparse.memory_ranges {
                    let backing = capture.resource_content(frame, memory);
                    let covered = backing.is_some_and(|backing| {
                        backing
                            .end
                            .as_ref()
                            .is_some_and(ContentSnapshot::is_complete)
                    });
                    if covered {
                        continue;
                    }
                    if !gap_ranges.insert((memory, offset, size)) {
                        continue;
                    }
                    gap_bytes = gap_bytes.saturating_add(size);
                }
                let compared_bytes = sparse.resident_bytes.saturating_sub(gap_bytes);
                if gap_bytes != 0 {
                    totals.uncaptured += 1;
                    totals.uncaptured_bytes = totals.uncaptured_bytes.saturating_add(gap_bytes);
                    crate::replay::trace(&format!(
                        "resource #{id} is a sparse resource whose bindings reach memory the capture holds no complete content for, so {gap_bytes} byte(s) cannot be compared"
                    ));
                } else if compared_bytes != 0 {
                    crate::replay::trace(&format!(
                        "resource #{id} is a sparse resource; its {compared_bytes} resident byte(s) are compared through the memory objects backing its bindings"
                    ));
                }
                continue;
            }
            if comparable_resource(capture, id) {
                totals.uncaptured += 1;
                totals.uncaptured_bytes = totals
                    .uncaptured_bytes
                    .saturating_add(resource_bytes(capture, id));
                crate::replay::trace(&format!(
                    "resource #{id} is used by frame {frame} but the capture holds no content for it"
                ));
            }
            continue;
        };
        let Some(expected) = content.end.as_ref() else {
            totals.uncovered += 1;
            totals.uncovered_bytes = totals
                .uncovered_bytes
                .saturating_add(content.start.as_ref().map_or(0, ContentSnapshot::byte_len));
            crate::replay::trace(&format!(
                "resource #{id} holds no frame end content, so replay cannot compare it"
            ));
            continue;
        };
        if !expected.is_complete() {
            totals.uncovered += 1;
            totals.uncovered_bytes = totals.uncovered_bytes.saturating_add(expected.byte_len());
            let reasons = expected
                .completeness
                .gaps
                .iter()
                .map(|gap| gap.describe())
                .collect::<Vec<_>>()
                .join("; ");
            crate::replay::trace(&format!(
                "resource #{id} holds incomplete frame end content because {reasons}, so replay cannot compare it"
            ));
            continue;
        }
        let restored = content
            .start
            .as_ref()
            .filter(|snapshot| snapshot.is_complete())
            .map(|snapshot| &snapshot.content);
        let memory_backed = matches!(
            expected.content,
            lampas_model::vulkan::Content::Memory { .. }
        );
        if restored.is_none() && !memory_backed && !frame_resources.contains(&id) {
            totals.end_only += 1;
            totals.end_only_bytes = totals.end_only_bytes.saturating_add(expected.byte_len());
            crate::replay::trace(&format!(
                "resource #{id} holds no frame start content and the frame never uses it, so replay did not restore it and left it out of the comparison"
            ));
            continue;
        }
        let resource_spans = spans.get(&id).map_or(none.as_slice(), Vec::as_slice);
        if resource_spans
            .iter()
            .any(|span| matches!(span, ResourceSpan::Whole))
        {
            totals.unordered_bytes = totals.unordered_bytes.saturating_add(expected.byte_len());
            crate::replay::trace(&format!(
                "resource #{id} is touched without any ordering the frame proves, so replay left it out of the comparison"
            ));
            continue;
        }
        let proven_coverage = if restored.is_none() && !memory_backed {
            match coverages.get(&id) {
                Some(coverage) => Some(coverage),
                None => {
                    totals.unproven = totals.unproven.saturating_add(expected.byte_len());
                    crate::replay::trace(&format!(
                        "resource #{id} holds no frame start content and no frame write replay can prove covers it, so replay left it out of the comparison"
                    ));
                    continue;
                }
            }
        } else {
            None
        };
        let mut resource = Totals::default();
        let mut exclusions = buffer_exclusions(resource_spans);
        if let Some(segments) = memory_unordered.get(&id) {
            exclusions.extend(segments.iter().copied());
        }
        let skips = skip_spans(
            relocated.get(&id).map_or(&empty, Vec::as_slice),
            nondeterministic.get(&id).map_or(&empty, Vec::as_slice),
            &exclusions,
        );
        compare(
            &mut reader,
            id,
            &expected.content,
            restored,
            discarded,
            &skips,
            resource_spans,
            proven_coverage,
            &mut resource,
        )?;
        if resource.differing != 0 {
            resource.differences.push(Difference {
                resource: id,
                differing: resource.differing,
                compared: resource.compared,
                max_difference: resource.max_difference,
                first_difference: resource.first_difference.unwrap_or(0),
            });
            crate::replay::trace(&format!(
                "resource #{id} differs in {} of {} compared bytes, max {}",
                resource.differing, resource.compared, resource.max_difference
            ));
        }
        crate::replay::trace(&format!(
            "resource #{id} compared {} bytes, unreadable {}, unverified {}, discarded {}, relocated {}, nondeterministic {}",
            resource.compared,
            resource.unreadable,
            resource.unverified,
            resource.discarded,
            resource.relocated,
            resource.nondeterministic
        ));
        resource.resources = 1;
        totals.add(&resource);
    }
    check("vkDeviceWaitIdle", unsafe {
        context.device.device_wait_idle()
    })?;
    Ok(totals)
}

fn comparable_resource(capture: &Capture, id: ObjectId) -> bool {
    matches!(
        capture.objects.get(id).map(|entry| &entry.object),
        Some(lampas_model::vulkan::Object::Buffer(_) | lampas_model::vulkan::Object::Image(_))
    )
}

fn resource_bytes(capture: &Capture, id: ObjectId) -> u64 {
    match capture.objects.get(id).map(|entry| &entry.object) {
        Some(lampas_model::vulkan::Object::Buffer(buffer)) => buffer.size,
        Some(lampas_model::vulkan::Object::Image(image)) => {
            PixelFormat::from_vulkan_raw(image.format).map_or(0, |format| {
                let mut total: u64 = 0;
                for aspect in ImageAspect::ALL {
                    if let Some(layout) = format.aspect_layout(aspect) {
                        total = total.saturating_add(layout.size_of_extent(
                            image.extent,
                            image.mip_levels,
                            image.array_layers,
                        ));
                    }
                }
                total
            })
        }
        _ => 0,
    }
}

struct MemorySegment {
    offset: u64,
    data: Vec<u8>,
    source: usize,
    source_end: u64,
}

fn memory_final_segments(
    ranges: &[lampas_model::vulkan::MemoryContentRange],
) -> Vec<MemorySegment> {
    let mut boundaries: std::collections::BTreeSet<u64> = std::collections::BTreeSet::new();
    for range in ranges {
        if range.data.is_empty() {
            continue;
        }
        boundaries.insert(range.offset);
        boundaries.insert(range.offset.saturating_add(range.data.len() as u64));
    }
    let points: Vec<u64> = boundaries.iter().copied().collect();
    let mut segments: Vec<MemorySegment> = Vec::new();
    for pair in points.windows(2) {
        let (start, end) = (pair[0], pair[1]);
        if start >= end {
            continue;
        }
        let mut selected: Option<usize> = None;
        for (index, range) in ranges.iter().enumerate() {
            let range_end = range.offset.saturating_add(range.data.len() as u64);
            if range.offset <= start && end <= range_end {
                selected = Some(index);
            }
        }
        let Some(index) = selected else {
            continue;
        };
        let range = &ranges[index];
        let lower = usize::try_from(start - range.offset).unwrap_or(0);
        let upper = usize::try_from(end - range.offset).unwrap_or(0);
        if upper <= lower || upper > range.data.len() {
            continue;
        }
        let bytes = &range.data[lower..upper];
        let adjacent = segments.last().is_some_and(|last| {
            last.source == index
                && last.source_end == start
                && last.offset.saturating_add(last.data.len() as u64) == start
        });
        if adjacent && let Some(last) = segments.last_mut() {
            last.data.extend_from_slice(bytes);
            last.source_end = end;
            continue;
        }
        segments.push(MemorySegment {
            offset: start,
            data: bytes.to_vec(),
            source: index,
            source_end: end,
        });
    }
    segments
}

fn combine_skips(base: &[SkipSpan], extra: Vec<SkipSpan>) -> Vec<SkipSpan> {
    let mut spans: Vec<SkipSpan> = base.to_vec();
    spans.extend(extra);
    spans.sort_unstable_by_key(|span| (span.offset, span.width));
    let mut merged: Vec<SkipSpan> = Vec::with_capacity(spans.len());
    for span in spans {
        match merged.last_mut() {
            Some(last) if span.offset < last.offset.saturating_add(last.width) => {
                let end = last
                    .offset
                    .saturating_add(last.width)
                    .max(span.offset + span.width);
                last.width = end - last.offset;
                if span.kind.rank() > last.kind.rank() {
                    last.kind = span.kind;
                }
            }
            _ => merged.push(span),
        }
    }
    merged
}

fn unproven_gaps(coverage: &Coverage, size: u64) -> Vec<SkipSpan> {
    let mut gaps = Vec::new();
    let mut cursor = 0u64;
    for (start, end) in coverage.bytes_covered(0, size) {
        if start > cursor {
            gaps.push(SkipSpan {
                offset: cursor,
                width: start - cursor,
                kind: Skip::Unproven,
            });
        }
        cursor = cursor.max(end);
    }
    if cursor < size {
        gaps.push(SkipSpan {
            offset: cursor,
            width: size - cursor,
            kind: Skip::Unproven,
        });
    }
    gaps
}

fn compare(
    reader: &mut Reader<'_>,
    id: ObjectId,
    expected: &Content,
    restored: Option<&Content>,
    discarded: &std::collections::BTreeSet<(ObjectId, lampas_image::ImageAspect, u32, u32)>,
    skips: &[SkipSpan],
    spans: &[ResourceSpan],
    coverage: Option<&Coverage>,
    totals: &mut Totals,
) -> Result<(), Error> {
    match (expected, restored) {
        (Content::Buffer { data: after, .. }, restored) => {
            if let Some(Content::Buffer { data: before, .. }) = restored
                && before.len() != after.len()
            {
                totals.unreadable(after.len() as u64);
                return Ok(());
            }
            let actual = reader.buffer(id, after.len() as u64)?;
            let skips = match coverage {
                Some(coverage) => combine_skips(skips, unproven_gaps(coverage, after.len() as u64)),
                None => skips.to_vec(),
            };
            totals.excluded_bytes(0, after, &actual, &skips);
        }
        (Content::Memory { ranges: after, .. }, _) => {
            for segment in memory_final_segments(after) {
                let actual = reader.memory(id, segment.offset, segment.data.len() as u64)?;
                totals.excluded_bytes(segment.offset, &segment.data, &actual, skips);
            }
        }
        (
            Content::Image {
                format,
                extent,
                layers: after,
                samples,
                source_samples,
                ..
            },
            restored,
        ) => {
            let before = match restored {
                Some(Content::Image { layers, .. }) => Some(layers.as_slice()),
                _ => None,
            };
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
                    skips,
                    spans,
                    coverage,
                    totals,
                )?;
                return Ok(());
            }
            for layer in after {
                if unordered_layer(spans, layer) {
                    totals.unordered_bytes = totals
                        .unordered_bytes
                        .saturating_add(layer.data.len() as u64);
                    continue;
                }
                if discarded.contains(&(id, layer.aspect, layer.mip_level, layer.array_layer)) {
                    totals.discarded = totals.discarded.saturating_add(layer.data.len() as u64);
                    continue;
                }
                if coverage.is_some_and(|coverage| {
                    !coverage.covers_subresource(
                        lampas_model::vulkan::layout::aspect_flag(layer.aspect),
                        layer.mip_level,
                        layer.array_layer,
                    )
                }) {
                    totals.unproven = totals.unproven.saturating_add(layer.data.len() as u64);
                    continue;
                }
                let matching = before.is_none_or(|before| {
                    before.iter().any(|candidate| {
                        candidate.mip_level == layer.mip_level
                            && candidate.array_layer == layer.array_layer
                            && candidate.sample == layer.sample
                            && candidate.aspect == layer.aspect
                            && candidate.data.len() == layer.data.len()
                    })
                });
                if !matching {
                    totals.unreadable(layer.data.len() as u64);
                    continue;
                }
                let actual = reader.image(id, layer, *format, *extent)?;
                totals.excluded_bytes(0, &layer.data, &actual, skips);
            }
        }
    }
    Ok(())
}

struct SampleRequest<'a> {
    id: ObjectId,
    format: PixelFormat,
    extent: [u32; 3],
    before: Option<&'a [ContentLayer]>,
    after: &'a [ContentLayer],
    samples: ContentSamples,
    source_samples: u32,
}

fn compare_samples(
    reader: &mut Reader<'_>,
    request: SampleRequest<'_>,
    discarded: &std::collections::BTreeSet<(ObjectId, lampas_image::ImageAspect, u32, u32)>,
    skips: &[SkipSpan],
    spans: &[ResourceSpan],
    coverage: Option<&Coverage>,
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
    let mut groups: std::collections::BTreeMap<(u32, u32, lampas_image::ImageAspect), u64> =
        std::collections::BTreeMap::new();
    for (layer, read) in after.iter().zip(&actual) {
        groups
            .entry((layer.mip_level, layer.array_layer, layer.aspect))
            .or_insert(layer.data.len() as u64);
        if unordered_layer(spans, layer) {
            totals.unordered_bytes = totals
                .unordered_bytes
                .saturating_add(layer.data.len() as u64);
            continue;
        }
        if discarded.contains(&(id, layer.aspect, layer.mip_level, layer.array_layer)) {
            totals.discarded = totals.discarded.saturating_add(layer.data.len() as u64);
            continue;
        }
        if coverage.is_some_and(|coverage| {
            !coverage.covers_subresource(
                lampas_model::vulkan::layout::aspect_flag(layer.aspect),
                layer.mip_level,
                layer.array_layer,
            )
        }) {
            totals.unproven = totals.unproven.saturating_add(layer.data.len() as u64);
            continue;
        }
        let matching = before.is_none_or(|before| {
            before.iter().any(|candidate| {
                candidate.mip_level == layer.mip_level
                    && candidate.array_layer == layer.array_layer
                    && candidate.sample == layer.sample
                    && candidate.aspect == layer.aspect
                    && candidate.data.len() == layer.data.len()
            })
        });
        if !matching {
            totals.unreadable(layer.data.len() as u64);
            continue;
        }
        totals.excluded_bytes(0, &layer.data, read, skips);
    }
    let missing = source_samples.saturating_sub(samples.stored_samples());
    if missing != 0 {
        for len in groups.values() {
            totals.unverified = totals
                .unverified
                .saturating_add(len.saturating_mul(u64::from(missing)));
        }
    }
    Ok(())
}
