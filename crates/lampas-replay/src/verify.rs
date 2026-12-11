use std::collections::VecDeque;

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::{Capture, ResourceSpan, UnorderedSpan};
use lampas_image::{ImageAspect, PixelFormat, mip_extent};
use lampas_model::vulkan::{Content, ContentLayer, ContentSnapshot, SubresourceRange};

use crate::context::{Context, image_layout};
use crate::error::{Error, check};
use crate::object::Scene;
use crate::patch::Span;
use crate::replay::{barrier, subresource_range};
use crate::transfer::{Garbage, Lease, Transfer};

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

const SAMPLE_ALIGNMENT: u64 = 16;
const RING_CHUNK_BYTES: u64 = 64 << 20;

fn align(value: u64) -> u64 {
    value.div_ceil(SAMPLE_ALIGNMENT) * SAMPLE_ALIGNMENT
}

fn read_layout(aspect: ImageAspect) -> vk::ImageLayout {
    if aspect == ImageAspect::Color {
        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
    } else {
        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
    }
}

struct Extraction {
    extractor: lampas_multisample::Extractor,
}

impl Extraction {
    fn create(device: &ash::Device) -> Result<Self, Error> {
        let extractor = lampas_multisample::Extractor::create(device)
            .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
        Ok(Self { extractor })
    }

    fn create_pool(device: &ash::Device, sets: u32) -> Result<vk::DescriptorPool, Error> {
        let count = sets.max(1);
        let sizes = [
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(count),
            vk::DescriptorPoolSize::default()
                .ty(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(count),
        ];
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(count)
            .pool_sizes(&sizes);
        check("vkCreateDescriptorPool", unsafe {
            device.create_descriptor_pool(&info, None)
        })
    }
}

enum CopyKind {
    Buffer {
        source: vk::Buffer,
    },
    Memory {
        memory: ObjectId,
        handle: vk::DeviceMemory,
        allocation: u64,
        offset: u64,
    },
    Image {
        image: vk::Image,
        aspect: ImageAspect,
        mip_level: u32,
        array_layer: u32,
        extent: [u32; 3],
        transitions: Vec<(SubresourceRange, vk::ImageLayout)>,
    },
    Extraction {
        image: vk::Image,
        aspect: ImageAspect,
        mip_level: u32,
        array_layer: u32,
        sample: u32,
        view_format: u32,
        packing: lampas_multisample::SamplePacking,
        extent: [u32; 2],
        transitions: Vec<(SubresourceRange, vk::ImageLayout, vk::ImageLayout)>,
    },
}

enum Expected<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl Expected<'_> {
    fn bytes(&self) -> &[u8] {
        match self {
            Self::Borrowed(bytes) => bytes,
            Self::Owned(bytes) => bytes,
        }
    }
}

struct Compare<'a> {
    base: u64,
    expected: Expected<'a>,
    skips: Vec<SkipSpan>,
}

struct Item<'a> {
    read: usize,
    copy: Option<(CopyKind, u64)>,
    splittable: bool,
    compare: Compare<'a>,
}

struct Read {
    resource: ObjectId,
    size: u64,
    result: Vec<u8>,
}

struct Piece {
    read: usize,
    result_offset: u64,
    size: u64,
    source: PieceSource,
}

enum PieceSource {
    Buffer {
        source: vk::Buffer,
        offset: u64,
    },
    Memory {
        memory: ObjectId,
        handle: vk::DeviceMemory,
        allocation: u64,
        offset: u64,
    },
}

struct Pending {
    value: u64,
    pieces: Vec<(Piece, u64)>,
    items: Vec<(u64, usize)>,
}

struct ResourceWork {
    id: ObjectId,
    totals: Totals,
    reads: Vec<usize>,
}

struct Planner<'s, 'a> {
    scene: &'s Scene,
    items: Vec<Item<'a>>,
    reads: Vec<Read>,
}

impl<'s, 'a> Planner<'s, 'a> {
    fn push(&mut self, resource: ObjectId, copy: Option<(CopyKind, u64)>, compare: Compare<'a>) {
        let index = self.reads.len();
        let size = copy.as_ref().map_or(0, |(_, size)| *size);
        self.reads.push(Read {
            resource,
            size,
            result: Vec::new(),
        });
        let splittable = matches!(
            copy.as_ref().map(|(kind, _)| kind),
            Some(CopyKind::Buffer { .. } | CopyKind::Memory { .. })
        );
        self.items.push(Item {
            read: index,
            copy,
            splittable,
            compare,
        });
    }

    fn buffer(
        &mut self,
        id: ObjectId,
        expected: &'a [u8],
        skips: Vec<SkipSpan>,
    ) -> Result<(), Error> {
        let copy = match expected.is_empty() {
            true => None,
            false => {
                let source = self.scene.buffer(id)?;
                Some((CopyKind::Buffer { source }, expected.len() as u64))
            }
        };
        self.push(
            id,
            copy,
            Compare {
                base: 0,
                expected: Expected::Borrowed(expected),
                skips,
            },
        );
        Ok(())
    }

    fn memory(
        &mut self,
        id: ObjectId,
        offset: u64,
        expected: Vec<u8>,
        skips: Vec<SkipSpan>,
    ) -> Result<(), Error> {
        let size = expected.len() as u64;
        let copy = match expected.is_empty() {
            true => None,
            false => {
                let handle = self.scene.memory(id)?;
                let allocation = self.scene.memory_size(id)?;
                Some((
                    CopyKind::Memory {
                        memory: id,
                        handle,
                        allocation,
                        offset,
                    },
                    size,
                ))
            }
        };
        self.push(
            id,
            copy,
            Compare {
                base: offset,
                expected: Expected::Owned(expected),
                skips,
            },
        );
        Ok(())
    }

    fn image(
        &mut self,
        id: ObjectId,
        layer: &'a ContentLayer,
        format: PixelFormat,
        extent: [u32; 3],
        skips: Vec<SkipSpan>,
    ) -> Result<(), Error> {
        let size = layer.data.len() as u64;
        if size == 0 {
            self.push(
                id,
                None,
                Compare {
                    base: 0,
                    expected: Expected::Borrowed(&layer.data),
                    skips,
                },
            );
            return Ok(());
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
        let image = self.scene.image(id)?;
        let range = SubresourceRange {
            aspect: lampas_model::vulkan::layout::aspect_flag(layer.aspect),
            base_mip_level: layer.mip_level,
            level_count: 1,
            base_array_layer: layer.array_layer,
            layer_count: 1,
        };
        let transitions = self.scene.transitions(
            id,
            &range,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL.as_raw() as u32,
        )?;
        let mut merged: Vec<(SubresourceRange, vk::ImageLayout)> = Vec::new();
        for transition in lampas_model::vulkan::merge_depth_stencil(transitions) {
            let entry = (transition.range, image_layout(transition.from));
            if !merged.contains(&entry) {
                merged.push(entry);
            }
        }
        self.push(
            id,
            Some((
                CopyKind::Image {
                    image,
                    aspect: layer.aspect,
                    mip_level: layer.mip_level,
                    array_layer: layer.array_layer,
                    extent: geometry.copy_extent,
                    transitions: merged,
                },
                size,
            )),
            Compare {
                base: 0,
                expected: Expected::Borrowed(&layer.data),
                skips,
            },
        );
        Ok(())
    }

    fn extraction(
        &mut self,
        id: ObjectId,
        layer: &'a ContentLayer,
        format: PixelFormat,
        extent: [u32; 3],
        skips: Vec<SkipSpan>,
    ) -> Result<(), Error> {
        let packing = lampas_multisample::SamplePacking::of(format, layer.aspect).ok_or(
            Error::UnreadableSample {
                id,
                format: format.name(),
                aspect: layer.aspect.name(),
            },
        )?;
        let mip = mip_extent(extent, layer.mip_level);
        let size = packing.padded_plane_bytes(mip[0], mip[1]);
        if size == 0 {
            self.push(
                id,
                None,
                Compare {
                    base: 0,
                    expected: Expected::Borrowed(&layer.data),
                    skips,
                },
            );
            return Ok(());
        }
        let view_format =
            lampas_multisample::sample_view_format(format, layer.aspect, format.vulkan_code())
                .ok_or(Error::UnreadableSample {
                    id,
                    format: format.name(),
                    aspect: layer.aspect.name(),
                })?;
        let image = self.scene.image(id)?;
        let range = SubresourceRange {
            aspect: lampas_model::vulkan::layout::aspect_flag(layer.aspect),
            base_mip_level: layer.mip_level,
            level_count: 1,
            base_array_layer: layer.array_layer,
            layer_count: 1,
        };
        let target = read_layout(layer.aspect);
        let mut transitions: Vec<(SubresourceRange, vk::ImageLayout, vk::ImageLayout)> = Vec::new();
        for transition in lampas_model::vulkan::merge_depth_stencil(self.scene.transitions(
            id,
            &range,
            target.as_raw() as u32,
        )?) {
            let entry = (transition.range, image_layout(transition.from), target);
            if !transitions.contains(&entry) {
                transitions.push(entry);
            }
        }
        self.push(
            id,
            Some((
                CopyKind::Extraction {
                    image,
                    aspect: layer.aspect,
                    mip_level: layer.mip_level,
                    array_layer: layer.array_layer,
                    sample: layer.sample,
                    view_format,
                    packing,
                    extent: [mip[0], mip[1]],
                    transitions,
                },
                size,
            )),
            Compare {
                base: 0,
                expected: Expected::Borrowed(&layer.data),
                skips,
            },
        );
        Ok(())
    }
}

fn record_piece(
    device: &ash::Device,
    lease: &mut Lease<'_>,
    piece: &Piece,
    destination: u64,
) -> Result<(), Error> {
    match &piece.source {
        PieceSource::Buffer { source, offset } => {
            let region = vk::BufferCopy::default()
                .src_offset(*offset)
                .dst_offset(destination)
                .size(piece.size);
            unsafe {
                device.cmd_copy_buffer(lease.command(), *source, lease.buffer(), &[region]);
            }
        }
        PieceSource::Memory {
            memory,
            handle,
            allocation,
            offset,
        } => {
            let (alias, pad) = crate::content::bind_alias(
                device,
                *memory,
                *handle,
                *offset,
                piece.size,
                *allocation,
                vk::BufferUsageFlags::TRANSFER_SRC,
            )?;
            lease.defer(Garbage::Buffer(alias));
            let region = vk::BufferCopy::default()
                .src_offset(pad)
                .dst_offset(destination)
                .size(piece.size);
            unsafe {
                device.cmd_copy_buffer(lease.command(), alias, lease.buffer(), &[region]);
            }
        }
    }
    Ok(())
}

fn record_extraction(
    device: &ash::Device,
    lease: &mut Lease<'_>,
    extraction: &Extraction,
    pool: vk::DescriptorPool,
    image: vk::Image,
    aspect: ImageAspect,
    mip_level: u32,
    array_layer: u32,
    sample: u32,
    view_format: u32,
    packing: lampas_multisample::SamplePacking,
    extent: [u32; 2],
    transitions: &[(SubresourceRange, vk::ImageLayout, vk::ImageLayout)],
    destination: u64,
) -> Result<(), Error> {
    let command = lease.command();
    for (range, current, target) in transitions {
        barrier(
            device,
            command,
            image,
            *current,
            *target,
            subresource_range(range),
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            vk::AccessFlags::SHADER_READ,
        );
    }
    let view = check("vkCreateImageView", unsafe {
        device.create_image_view(
            &vk::ImageViewCreateInfo::default()
                .image(image)
                .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                .format(vk::Format::from_raw(view_format as i32))
                .subresource_range(
                    vk::ImageSubresourceRange::default()
                        .aspect_mask(vk::ImageAspectFlags::from_raw(
                            lampas_model::vulkan::layout::aspect_flag(aspect),
                        ))
                        .base_mip_level(mip_level)
                        .level_count(1)
                        .base_array_layer(array_layer)
                        .layer_count(1),
                ),
            None,
        )
    })?;
    lease.defer(Garbage::ImageView(view));
    let set_layouts = [extraction.extractor.set_layout()];
    let set = check("vkAllocateDescriptorSets", unsafe {
        device.allocate_descriptor_sets(
            &vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&set_layouts),
        )
    })?[0];
    let mut image_info = vk::DescriptorImageInfo::default();
    let mut buffer_info = vk::DescriptorBufferInfo::default();
    let writes = lampas_multisample::extract_descriptor_writes(
        set,
        view,
        read_layout(aspect),
        lease.buffer(),
        &mut image_info,
        &mut buffer_info,
    );
    unsafe { device.update_descriptor_sets(&writes, &[]) };
    extraction
        .extractor
        .record(
            device,
            command,
            set,
            packing,
            [0, 0],
            extent[0],
            extent[1],
            sample,
            destination,
        )
        .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
    let visible = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
        .dst_access_mask(vk::AccessFlags::HOST_READ);
    unsafe {
        device.cmd_pipeline_barrier(
            command,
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
            command,
            image,
            *target,
            *current,
            subresource_range(range),
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
        );
    }
    Ok(())
}

fn record_item(
    device: &ash::Device,
    lease: &mut Lease<'_>,
    extraction: Option<&Extraction>,
    pool: Option<vk::DescriptorPool>,
    item: &Item<'_>,
    destination: u64,
) -> Result<(), Error> {
    let Some((kind, _)) = &item.copy else {
        return Ok(());
    };
    match kind {
        CopyKind::Buffer { .. } | CopyKind::Memory { .. } => Ok(()),
        CopyKind::Image {
            image,
            aspect,
            mip_level,
            array_layer,
            extent,
            transitions,
        } => {
            let command = lease.command();
            for (range, current) in transitions {
                barrier(
                    device,
                    command,
                    *image,
                    *current,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    subresource_range(range),
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                    vk::AccessFlags::TRANSFER_READ,
                );
            }
            let copy = vk::BufferImageCopy::default()
                .buffer_offset(destination)
                .buffer_row_length(0)
                .buffer_image_height(0)
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::from_raw(
                            lampas_model::vulkan::layout::aspect_flag(*aspect),
                        ))
                        .mip_level(*mip_level)
                        .base_array_layer(*array_layer)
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
                    command,
                    *image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    lease.buffer(),
                    &[copy],
                );
            }
            for (range, current) in transitions.iter().rev() {
                if *current == vk::ImageLayout::UNDEFINED {
                    continue;
                }
                barrier(
                    device,
                    command,
                    *image,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    *current,
                    subresource_range(range),
                    vk::AccessFlags::TRANSFER_READ,
                    vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                );
            }
            Ok(())
        }
        CopyKind::Extraction {
            image,
            aspect,
            mip_level,
            array_layer,
            sample,
            view_format,
            packing,
            extent,
            transitions,
        } => {
            let extraction = extraction.expect("lampas extraction exists for an extraction item");
            let pool = pool.expect("lampas extraction pool exists for an extraction item");
            record_extraction(
                device,
                lease,
                extraction,
                pool,
                *image,
                *aspect,
                *mip_level,
                *array_layer,
                *sample,
                *view_format,
                *packing,
                *extent,
                transitions,
                destination,
            )
        }
    }
}

fn drain(transfer: &Transfer, pending: Pending, reads: &mut [Read]) -> Result<(), Error> {
    transfer.wait_value(pending.value)?;
    let base = transfer.mapped(pending.value);
    for (piece, destination) in pending.pieces {
        let read = &mut reads[piece.read];
        if read.result.len() != read.size as usize {
            read.result.resize(read.size as usize, 0);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                base.add(destination as usize),
                read.result.as_mut_ptr().add(piece.result_offset as usize),
                piece.size as usize,
            );
        }
    }
    for (destination, index) in pending.items {
        let read = &mut reads[index];
        if read.result.len() != read.size as usize {
            read.result.resize(read.size as usize, 0);
        }
        unsafe {
            std::ptr::copy_nonoverlapping(
                base.add(destination as usize),
                read.result.as_mut_ptr(),
                read.size as usize,
            );
        }
    }
    Ok(())
}

struct BatchDriver<'a> {
    transfer: Transfer,
    pending: VecDeque<Pending>,
    extraction: Option<Extraction>,
    items: &'a [Item<'a>],
    cursor: u64,
    pieces: Vec<(Piece, u64)>,
    batch_items: Vec<(u64, usize, usize)>,
}

impl<'a> BatchDriver<'a> {
    fn create(
        context: &Context,
        capture: &Capture,
        frame: u32,
        items: &'a [Item<'a>],
        capacity: u64,
    ) -> Result<Self, Error> {
        let (queue, family) = context.upload_queue(capture, frame)?;
        let transfer = Transfer::create(
            context,
            queue,
            family,
            capacity,
            vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER,
            false,
        )?;
        Ok(Self {
            transfer,
            pending: VecDeque::new(),
            extraction: None,
            items,
            cursor: 0,
            pieces: Vec::new(),
            batch_items: Vec::new(),
        })
    }

    fn submit_batch(&mut self, device: &ash::Device, reads: &mut [Read]) -> Result<(), Error> {
        if self.pieces.is_empty() && self.batch_items.is_empty() {
            return Ok(());
        }
        while let Some(entry) = self.pending.pop_front_if(|front| {
            self.transfer.slot_index_of(front.value) == self.transfer.next_slot_index()
        }) {
            drain(&self.transfer, entry, reads)?;
        }
        let mut lease = self.transfer.acquire()?;
        let extraction_items = self
            .batch_items
            .iter()
            .filter(|(_, _, index)| {
                matches!(
                    self.items[*index].copy.as_ref().map(|(kind, _)| kind),
                    Some(CopyKind::Extraction { .. })
                )
            })
            .count() as u32;
        let mut pool: Option<vk::DescriptorPool> = None;
        if extraction_items != 0 {
            if self.extraction.is_none() {
                self.extraction = Some(Extraction::create(device)?);
            }
            let created = Extraction::create_pool(device, extraction_items)?;
            lease.defer(Garbage::DescriptorPool(created));
            pool = Some(created);
        }
        for (piece, destination) in self.pieces.iter() {
            record_piece(device, &mut lease, piece, *destination)?;
        }
        for (destination, _, item_index) in self.batch_items.iter() {
            let item = &self.items[*item_index];
            record_item(
                device,
                &mut lease,
                self.extraction.as_ref(),
                pool,
                item,
                *destination,
            )?;
        }
        let value = lease.submit()?;
        self.pending.push_back(Pending {
            value,
            pieces: std::mem::take(&mut self.pieces),
            items: std::mem::take(&mut self.batch_items)
                .into_iter()
                .map(|(destination, read, _)| (destination, read))
                .collect(),
        });
        self.cursor = 0;
        Ok(())
    }

    fn finish(mut self, device: &ash::Device, reads: &mut [Read]) -> Result<(), Error> {
        self.transfer.wait_all()?;
        while let Some(entry) = self.pending.pop_front() {
            drain(&self.transfer, entry, reads)?;
        }
        if let Some(extraction) = self.extraction.take() {
            extraction.extractor.destroy(device);
        }
        Ok(())
    }
}

fn execute_readbacks(
    scene: &Scene,
    federation: &crate::federation::Federation,
    capture: &Capture,
    frame: u32,
    items: &[Item<'_>],
    reads: &mut [Read],
) -> Result<(), Error> {
    let mut realms: std::collections::BTreeMap<usize, Vec<usize>> =
        std::collections::BTreeMap::new();
    for (index, item) in items.iter().enumerate() {
        if item.copy.is_none() {
            continue;
        }
        realms
            .entry(scene.owner(reads[item.read].resource)?)
            .or_default()
            .push(index);
    }
    for (realm, indices) in realms {
        let context = federation.realm(realm);
        let device = &context.device;
        let mut total = 0u64;
        let mut largest = 0u64;
        for index in &indices {
            let item = &items[*index];
            let Some((_, size)) = &item.copy else {
                continue;
            };
            total = total.saturating_add(align(*size));
            if !item.splittable {
                largest = largest.max(align(*size));
            }
        }
        if total == 0 {
            continue;
        }
        let capacity = align(largest.max(total.min(RING_CHUNK_BYTES)).max(16));
        let mut driver = BatchDriver::create(context, capture, frame, items, capacity)?;
        let mut position = 0usize;
        let mut consumed = 0u64;
        while position < indices.len() {
            let index = indices[position];
            let item = &items[index];
            let (kind, size) = item
                .copy
                .as_ref()
                .expect("lampas batched readbacks always copy");
            let size = *size;
            let room = capacity - driver.cursor;
            if item.splittable {
                if room == 0 {
                    driver.submit_batch(device, reads)?;
                    continue;
                }
                let take = (size - consumed).min(room);
                let piece_source = match kind {
                    CopyKind::Buffer { source } => PieceSource::Buffer {
                        source: *source,
                        offset: consumed,
                    },
                    CopyKind::Memory {
                        memory,
                        handle,
                        allocation,
                        offset,
                    } => PieceSource::Memory {
                        memory: *memory,
                        handle: *handle,
                        allocation: *allocation,
                        offset: offset + consumed,
                    },
                    CopyKind::Image { .. } | CopyKind::Extraction { .. } => {
                        return Err(Error::UnsupportedCommand(
                            "an image or extraction readback is never splittable",
                        ));
                    }
                };
                driver.pieces.push((
                    Piece {
                        read: item.read,
                        result_offset: consumed,
                        size: take,
                        source: piece_source,
                    },
                    driver.cursor,
                ));
                consumed += take;
                driver.cursor = align(driver.cursor + take).min(capacity);
                if consumed == size {
                    position += 1;
                    consumed = 0;
                }
            } else {
                if align(size) > room {
                    driver.submit_batch(device, reads)?;
                    continue;
                }
                driver.batch_items.push((driver.cursor, item.read, index));
                driver.cursor = align(driver.cursor + size).min(capacity);
                position += 1;
            }
        }
        driver.submit_batch(device, reads)?;
        driver.finish(device, reads)?;
    }
    Ok(())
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

fn plan_resource<'a>(
    planner: &mut Planner<'_, 'a>,
    id: ObjectId,
    expected: &'a Content,
    restored: Option<&'a Content>,
    discarded: &std::collections::BTreeSet<(ObjectId, lampas_image::ImageAspect, u32, u32)>,
    skips: &[SkipSpan],
    spans: &[ResourceSpan],
    coverage: Option<&Coverage>,
    totals: &mut Totals,
    reads: &mut Vec<usize>,
) -> Result<(), Error> {
    match (expected, restored) {
        (Content::Buffer { data: after, .. }, restored) => {
            if let Some(Content::Buffer { data: before, .. }) = restored
                && before.len() != after.len()
            {
                totals.unreadable(after.len() as u64);
                return Ok(());
            }
            let combined = match coverage {
                Some(coverage) => combine_skips(skips, unproven_gaps(coverage, after.len() as u64)),
                None => skips.to_vec(),
            };
            let base = planner.items.len();
            planner.buffer(id, after, combined)?;
            reads.extend(base..planner.items.len());
        }
        (Content::Memory { ranges: after, .. }, _) => {
            for segment in memory_final_segments(after) {
                let base = planner.items.len();
                planner.memory(id, segment.offset, segment.data, skips.to_vec())?;
                reads.extend(base..planner.items.len());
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
                return plan_samples(
                    planner,
                    SamplePlan {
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
                    reads,
                );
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
                let base = planner.items.len();
                planner.image(id, layer, *format, *extent, skips.to_vec())?;
                reads.extend(base..planner.items.len());
            }
        }
    }
    Ok(())
}

struct SamplePlan<'a> {
    id: ObjectId,
    format: PixelFormat,
    extent: [u32; 3],
    before: Option<&'a [ContentLayer]>,
    after: &'a [ContentLayer],
    samples: lampas_model::vulkan::ContentSamples,
    source_samples: u32,
}

fn plan_samples<'a>(
    planner: &mut Planner<'_, 'a>,
    request: SamplePlan<'a>,
    discarded: &std::collections::BTreeSet<(ObjectId, lampas_image::ImageAspect, u32, u32)>,
    skips: &[SkipSpan],
    spans: &[ResourceSpan],
    coverage: Option<&Coverage>,
    totals: &mut Totals,
    reads: &mut Vec<usize>,
) -> Result<(), Error> {
    let SamplePlan {
        id,
        format,
        extent,
        before,
        after,
        samples,
        source_samples,
    } = request;
    let mut groups: std::collections::BTreeMap<(u32, u32, lampas_image::ImageAspect), u64> =
        std::collections::BTreeMap::new();
    for layer in after {
        groups
            .entry((layer.mip_level, layer.array_layer, layer.aspect))
            .or_insert(layer.data.len() as u64);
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
        let base = planner.items.len();
        planner.extraction(id, layer, format, extent, skips.to_vec())?;
        reads.extend(base..planner.items.len());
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

pub fn run(
    scene: &Scene,
    federation: &crate::federation::Federation,
    capture: &Capture,
    frame: u32,
    model: &lampas_frame::Frame,
    unproven: &[UnorderedSpan],
    discarded: &std::collections::BTreeSet<(ObjectId, lampas_image::ImageAspect, u32, u32)>,
    relocated: &std::collections::BTreeMap<ObjectId, Vec<Span>>,
    nondeterministic: &std::collections::BTreeMap<ObjectId, Vec<Span>>,
    frame_resources: &std::collections::BTreeSet<ObjectId>,
) -> Result<Totals, Error> {
    let context = federation.realm(0);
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
    let mut planner = Planner {
        scene,
        items: Vec::new(),
        reads: Vec::new(),
    };
    let mut works: Vec<ResourceWork> = Vec::new();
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
        let mut read_indices = Vec::new();
        plan_resource(
            &mut planner,
            id,
            &expected.content,
            restored,
            discarded,
            &skips,
            resource_spans,
            proven_coverage,
            &mut resource,
            &mut read_indices,
        )?;
        works.push(ResourceWork {
            id,
            totals: resource,
            reads: read_indices,
        });
    }
    execute_readbacks(
        scene,
        federation,
        capture,
        frame,
        &planner.items,
        &mut planner.reads,
    )?;
    for work in works {
        let mut resource = work.totals;
        for index in &work.reads {
            let item = &planner.items[*index];
            let read = &planner.reads[item.read];
            resource.excluded_bytes(
                item.compare.base,
                item.compare.expected.bytes(),
                &read.result,
                &item.compare.skips,
            );
        }
        let id = work.id;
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
