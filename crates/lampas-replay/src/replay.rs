use std::collections::{BTreeMap, BTreeSet, HashMap};

use ash::vk;
use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_image::PixelFormat;
use lampas_model::vulkan::layout::aspect_flag;
use lampas_model::vulkan::{
    AccelerationStructureBuild, Attachment, BufferBarrier, BuildGeometry, BuildRange, BuildRanges,
    Command, Content, DescriptorBindingContent, DescriptorContent, DynamicState, ImageBarrier,
    MemoryBarrier, Object, SbtRegion, SemaphoreSignal, Submission, SubmissionKind,
    SubresourceRange,
};

use crate::context::{Context, image_layout, raw_clear};
use crate::descriptor;
use crate::error::{Error, check};
use crate::object::Scene;

#[derive(Clone, Debug)]
pub struct Options {
    pub compare: bool,
    pub validate: bool,
    pub profile: bool,
    pub boundary: Option<Boundary>,
    pub target: Option<ObjectId>,
    pub frame: Option<u32>,
    pub variant: Option<Variant>,
}

#[derive(Clone, Copy, Debug)]
pub struct Variant {
    pub event: u32,
    pub kind: lampas_frame::history::VariantKind,
}

#[derive(Clone, Copy, Debug)]
pub struct Boundary {
    pub event: u32,
    pub depth: u32,
    pub resource: Option<ObjectId>,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            compare: true,
            validate: false,
            profile: false,
            boundary: None,
            target: None,
            frame: None,
            variant: None,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct Comparison {
    pub identical: bool,
    pub proven: bool,
    pub total_bytes: u64,
    pub differing_bytes: u64,
    pub unreadable_bytes: u64,
    pub unverified_bytes: u64,
    pub discarded_bytes: u64,
    pub relocated_bytes: u64,
    pub nondeterministic_bytes: u64,
    pub unordered_bytes: u64,
    pub uncovered_resources: usize,
    pub uncovered_bytes: u64,
    pub uncaptured_resources: usize,
    pub uncaptured_bytes: u64,
    pub end_only_resources: usize,
    pub end_only_bytes: u64,
    pub compared_resources: usize,
    pub max_difference: u8,
    pub first_difference: Option<(ObjectId, u64)>,
    pub unordered: Vec<lampas_frame::UnorderedSpan>,
    pub differences: Vec<crate::verify::Difference>,
}

#[derive(Clone, Debug)]
pub struct ValidationReport {
    pub messages: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ProfileSpan {
    pub event: u32,
    pub kind: lampas_frame::EventKind,
    pub depth: u32,
    pub pass: Option<u32>,
    pub label: String,
    pub nanos: Option<f64>,
}

#[derive(Clone, Debug)]
pub struct Profile {
    pub spans: Vec<ProfileSpan>,
    pub total_nanos: f64,
    pub measured: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferRange {
    pub buffer: ObjectId,
    pub offset: u64,
    pub size: u64,
}

#[derive(Clone, Debug)]
pub struct BufferRead {
    pub buffer: ObjectId,
    pub offset: u64,
    pub data: Vec<u8>,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub device: String,
    pub image: ObjectId,
    pub width: u32,
    pub height: u32,
    pub format: PixelFormat,
    pub aspect: lampas_image::ImageAspect,
    pub pixels: Vec<u8>,
    pub comparison: Option<Comparison>,
    pub queries: QueryComparison,
    pub warnings: Vec<String>,
    pub submissions: usize,
    pub command_buffers: usize,
    pub boundary: Option<u32>,
    pub validation: Option<ValidationReport>,
    pub profile: Option<Profile>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct QueryComparison {
    pub verified: usize,
    pub mismatched: usize,
    pub unavailable: usize,
    pub superseded: usize,
    pub not_reproducible: usize,
    pub skipped_commands: usize,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum QueryProvenance {
    Compared,
    NotReproducible,
}

pub fn replay(capture: &Capture, options: &Options) -> Result<Report, Error> {
    let (mut replayer, model) = execute(capture, options, None)?;
    let frame = model.frame;
    let unordered = model.unordered.clone();
    trace("queries");
    let mut queries = replayer.verify_queries(capture, frame)?;
    queries.skipped_commands = replayer.skipped_query_commands;
    trace("readback");
    let target = options
        .target
        .or_else(|| options.boundary.and_then(|boundary| boundary.resource));
    let readback = replayer.readback(capture, frame, target)?;
    let mut comparison = match options.compare && replayer.remaining.is_none() {
        true => replayer.verify_resources(capture, frame, &unordered)?,
        false => None,
    };
    if let Some(comparison) = comparison.as_mut()
        && !comparison.unordered.is_empty()
    {
        comparison.identical = false;
        comparison.proven = false;
        replayer.warnings.push(format!(
            "the capture leaves {} span(s) of resource(s) accessed without any semaphore chain, barrier or host synchronization ordering the accesses, so replay reproduced the interleaving the capture happened to observe and cannot prove those spans: {}",
            comparison.unordered.len(),
            comparison
                .unordered
                .iter()
                .take(8)
                .map(|span| span.describe())
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    if !unordered.is_empty() && comparison.is_none() {
        replayer.warnings.push(format!(
            "the capture leaves {} span(s) of resource(s) accessed without any semaphore chain, barrier or host synchronization ordering the accesses, so replay reproduced the interleaving the capture happened to observe: {}",
            unordered.len(),
            unordered
                .iter()
                .take(8)
                .map(|span| span.describe())
                .collect::<Vec<_>>()
                .join(",")
        ));
    }
    let profile = replayer
        .profile_data
        .take()
        .map(|data| profile_report(&model, data));
    trace("report");
    let validation = replayer
        .context
        .validation
        .as_ref()
        .map(|validation| ValidationReport {
            messages: validation.messages(),
        });
    let report = Report {
        device: replayer.context.name.clone(),
        image: readback.image,
        width: readback.width,
        height: readback.height,
        format: readback.format,
        aspect: readback.aspect,
        pixels: readback.pixels,
        comparison,
        queries,
        warnings: std::mem::take(&mut replayer.warnings),
        submissions: capture
            .frame_ops_for(frame)
            .filter(|operation| matches!(operation, lampas_frame::FrameOp::Submit(_)))
            .count(),
        command_buffers: replayer.command_buffer_count,
        boundary: options.boundary.map(|boundary| boundary.event),
        validation,
        profile,
    };
    Ok(report)
}

pub fn read_buffers(
    capture: &Capture,
    options: &Options,
    ranges: &[BufferRange],
) -> Result<Vec<BufferRead>, Error> {
    let (mut replayer, model) = execute(capture, options, None)?;
    let errors = replayer
        .context
        .validation
        .as_ref()
        .map(|validation| {
            validation
                .messages()
                .iter()
                .filter(|message| message.starts_with("error"))
                .count()
        })
        .unwrap_or(0);
    if errors > 0 {
        return Err(Error::Validation { count: errors });
    }
    replayer.read_buffers(capture, model.frame, ranges)
}

#[derive(Clone, Copy, Debug)]
pub struct PixelProbe {
    pub image: ObjectId,
    pub x: u32,
    pub y: u32,
    pub mip_level: u32,
    pub array_layer: u32,
    pub aspect: lampas_image::ImageAspect,
}

#[derive(Clone, Debug)]
pub struct PixelValue {
    pub probe: PixelProbe,
    pub window: lampas_image::TexelWindow,
    pub bytes: Vec<u8>,
}

pub fn read_pixels(
    capture: &Capture,
    options: &Options,
    probes: &[PixelProbe],
) -> Result<Vec<PixelValue>, Error> {
    let (mut replayer, model) = execute(capture, options, None)?;
    let errors = replayer
        .context
        .validation
        .as_ref()
        .map(|validation| {
            validation
                .messages()
                .iter()
                .filter(|message| message.starts_with("error"))
                .count()
        })
        .unwrap_or(0);
    if errors > 0 {
        return Err(Error::Validation { count: errors });
    }
    replayer.read_pixels(capture, model.frame, probes)
}

pub fn probe_stops(
    capture: &Capture,
    options: &Options,
    plan: &crate::probe::Plan,
) -> Result<crate::probe::Values, Error> {
    let (mut replayer, _) = execute(capture, options, Some(plan))?;
    let errors = replayer
        .context
        .validation
        .as_ref()
        .map(|validation| {
            validation
                .messages()
                .iter()
                .filter(|message| message.starts_with("error"))
                .count()
        })
        .unwrap_or(0);
    if errors > 0 {
        if let Some(validation) = replayer.context.validation.as_ref() {
            for message in validation.messages() {
                eprintln!("v {message}");
            }
        }
        return Err(Error::Validation { count: errors });
    }
    replayer
        .probe_values()
        .map(|values| values.unwrap_or_default())
}

pub fn profile_frame(
    capture: &Capture,
    options: &Options,
) -> Result<(Profile, Vec<String>), Error> {
    let (mut replayer, model) = execute(capture, options, None)?;
    let data = replayer.profile_data.take().ok_or_else(|| {
        Error::ProfileUnsupported("profiling was not requested for this replay".to_owned())
    })?;
    let messages = replayer
        .context
        .validation
        .as_ref()
        .map(|validation| validation.messages())
        .unwrap_or_default();
    Ok((profile_report(&model, data), messages))
}

fn execute(
    capture: &Capture,
    options: &Options,
    probes: Option<&crate::probe::Plan>,
) -> Result<(Replayer, lampas_frame::Frame), Error> {
    if !capture.blockers.is_empty() {
        return Err(Error::UnsupportedCapture(capture.blockers.join("; ")));
    }
    let unknown_features = capture.unknown_features();
    if !unknown_features.is_empty() {
        return Err(Error::UnsupportedCapture(format!(
            "the captured device was created with feature structure type(s) {}, which lampas cannot rebuild, so replay cannot reproduce the device",
            unknown_features
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join(" ")
        )));
    }
    let frame = capture
        .selected_frame(options.frame)
        .ok_or(match options.frame {
            Some(frame) => Error::MissingFrame { frame },
            None => Error::NoFrames,
        })?;
    let scan = crate::scan::FrameScan::load(capture, frame)?;
    let model = lampas_frame::Frame::build(capture, frame)?;
    verify_acceleration_structures(capture, &scan)?;
    trace("create context");
    let context = Context::create(capture, options.validate)?;
    trace("create scene");
    let mut warnings = capture.warnings.clone();
    warnings.extend(context.warnings.iter().cloned());
    let probe_images = probes.map(crate::probe::Plan::images).unwrap_or_default();
    let mut scene = Scene::create(&context, capture, frame, &mut warnings, &probe_images)?;
    let (upload_queue, upload_family) = context.upload_queue(capture, frame)?;
    context.one_shot(upload_queue, upload_family, |command_buffer| {
        scene.transition_dummy(&context.device, command_buffer);
        Ok::<(), Error>(())
    })??;
    let mut patcher = crate::patch::Patcher::build(capture, frame, &scene, scan.recordings())?;
    trace("create descriptors");
    descriptor::create_descriptors(&mut scene, &context, capture)?;
    trace("upload contents");
    crate::content::upload(
        &mut scene,
        &context,
        upload_queue,
        upload_family,
        &mut warnings,
        &mut patcher,
    )?;
    trace("upload host image copies");
    let pending_host_images: Vec<lampas_model::vulkan::HostImageEvent> = capture
        .frame_ops_for(frame)
        .filter_map(|operation| match operation {
            lampas_frame::FrameOp::HostImage(event) => Some(event.clone()),
            _ => None,
        })
        .collect();
    let (upload_queue, upload_family) = context.upload_queue(capture, frame)?;
    let remaining = options
        .boundary
        .map(|boundary| locate(&model, boundary))
        .transpose()?;
    let variant = options
        .variant
        .map(|variant| variant_window(&model, variant))
        .transpose()?;
    trace("reserve acceleration scratch");
    let prestate = prestate_order(capture, &scan.built(), &scan)?;
    if let Some(scratch) = scratch_requirement(&scene, &context, capture, &prestate, &scan)? {
        scene.reserve_scratch(&context, scratch)?;
    }
    let probe = probes
        .map(|plan| ProbeState::create(&context, capture, plan))
        .transpose()?;
    let mut replayer = Replayer {
        scene,
        context,
        warnings,
        bound_layouts: HashMap::new(),
        bind_points: HashMap::new(),
        bound_pipelines: HashMap::new(),
        secondaries: Vec::new(),
        command_buffer_count: 0,
        descriptor_sequence: 0,
        remaining,
        variant,
        truncated: false,
        patcher,
        active_attachments: BTreeSet::new(),
        in_rendering: false,
        suspended: None,
        open_queries: Vec::new(),
        skipped_query_commands: 0,
        builds: collect_builds(capture, &scan)?,
        scratch_mark: 0,
        pending_host_images,
        host_image_queue: (upload_queue, upload_family),
        host_write_staging: Vec::new(),
        ordinal: 0,
        profile: None,
        profile_events: BTreeMap::new(),
        profile_data: None,
        probe,
        discarded: model.discarded_subresources(),
        nondeterministic: BTreeMap::new(),
        frame_resources: frame_resources(&model),
    };
    trace("acceleration prestate");
    replayer.execute_prestate(capture, frame, &prestate)?;
    trace("load sparse binds");
    let sparse_binds = sparse_binds(capture, frame);
    trace("execute");
    replayer.execute(capture, frame, &sparse_binds, &model, options.profile)?;
    Ok((replayer, model))
}

fn frame_resources(model: &lampas_frame::Frame) -> BTreeSet<ObjectId> {
    let mut resources = BTreeSet::new();
    for event in &model.events {
        for edge in &event.edges {
            if !edge.resource.is_none() {
                resources.insert(edge.resource);
            }
        }
        for attachment in &event.attachments {
            if !attachment.image.is_none() {
                resources.insert(attachment.image);
            }
        }
        if let Some(target) = event.depth_target
            && !target.is_none()
        {
            resources.insert(target);
        }
        for target in &event.targets {
            if !target.is_none() {
                resources.insert(*target);
            }
        }
    }
    resources
}
fn profile_events(model: &lampas_frame::Frame) -> BTreeMap<u32, ProfileEvent> {
    let mut events = BTreeMap::new();
    for event in &model.events {
        if event.command_end == 0 {
            continue;
        }
        if !matches!(
            event.kind,
            lampas_frame::EventKind::Pass
                | lampas_frame::EventKind::Draw
                | lampas_frame::EventKind::Dispatch
                | lampas_frame::EventKind::Copy
                | lampas_frame::EventKind::Clear
        ) {
            continue;
        }
        events.insert(
            event.command_end - 1,
            ProfileEvent {
                event: event.id.raw(),
                kind: event.kind,
                views: event.view_mask.count_ones().max(1),
            },
        );
    }
    events
}

fn profile_report(model: &lampas_frame::Frame, data: crate::profile::ProfileData) -> Profile {
    let samples: BTreeMap<u32, Option<f64>> = data
        .samples
        .into_iter()
        .map(|sample| (sample.event, sample.nanos))
        .collect();
    let mut pass_of: Vec<Option<u32>> = vec![None; model.events.len()];
    let mut stack: Vec<(u32, u32)> = Vec::new();
    for (index, event) in model.events.iter().enumerate() {
        while stack.last().is_some_and(|(depth, _)| *depth >= event.depth) {
            stack.pop();
        }
        pass_of[index] = stack.last().map(|(_, id)| *id);
        if event.kind == lampas_frame::EventKind::Pass {
            stack.push((event.depth, event.id.raw()));
        }
    }
    let mut spans = Vec::new();
    let mut total_nanos = 0.0f64;
    let mut measured = 0usize;
    for (index, event) in model.events.iter().enumerate() {
        if event.command_end == 0 {
            continue;
        }
        if !matches!(
            event.kind,
            lampas_frame::EventKind::Pass
                | lampas_frame::EventKind::Draw
                | lampas_frame::EventKind::Dispatch
                | lampas_frame::EventKind::Copy
                | lampas_frame::EventKind::Clear
        ) {
            continue;
        }
        let nanos = samples.get(&event.id.raw()).copied().flatten();
        if let Some(value) = nanos {
            measured += 1;
            if pass_of[index].is_none() {
                total_nanos += value;
            }
        }
        spans.push(ProfileSpan {
            event: event.id.raw(),
            kind: event.kind,
            depth: event.depth,
            pass: pass_of[index],
            label: event.label.clone(),
            nanos,
        });
    }
    Profile {
        spans,
        total_nanos,
        measured,
    }
}

#[derive(Clone, Copy, Debug)]
struct VariantWindow {
    kind: lampas_frame::history::VariantKind,
    start: u32,
    end: u32,
    bound: Option<ObjectId>,
}

fn variant_window(model: &lampas_frame::Frame, variant: Variant) -> Result<VariantWindow, Error> {
    let index = model
        .events
        .iter()
        .position(|event| event.id.raw() == variant.event)
        .ok_or(Error::MissingEvent(variant.event))?;
    let end = model.events[index].command_end;
    let start = model.events[..index]
        .iter()
        .map(|event| event.command_end)
        .max()
        .unwrap_or(0)
        .min(end);
    if start == end {
        return Err(Error::UnsupportedCommand(
            "a pipeline variant of an event whose commands the frame model does not cover",
        ));
    }
    Ok(VariantWindow {
        kind: variant.kind,
        start,
        end,
        bound: None,
    })
}

fn locate(model: &lampas_frame::Frame, boundary: Boundary) -> Result<Remaining, Error> {
    let event = model
        .events
        .iter()
        .find(|event| event.id.raw() == boundary.event)
        .ok_or(Error::MissingEvent(boundary.event))?;
    if event.depth != boundary.depth {
        return Err(Error::BoundaryDepth {
            event: boundary.event,
            expected: event.depth,
            given: boundary.depth,
        });
    }
    Ok(Remaining {
        commands: event.command_end as usize,
    })
}

fn sparse_binds(capture: &Capture, frame: u32) -> Vec<lampas_model::vulkan::SparseBind> {
    capture
        .frame_ops_for(frame)
        .filter_map(|operation| match operation {
            lampas_frame::FrameOp::SparseBind(bind) => Some(bind.clone()),
            _ => None,
        })
        .collect()
}

struct Replayer {
    scene: Scene,
    context: Context,
    warnings: Vec<String>,
    bound_layouts: HashMap<vk::CommandBuffer, vk::PipelineLayout>,
    bind_points: HashMap<vk::CommandBuffer, vk::PipelineBindPoint>,
    bound_pipelines: HashMap<vk::CommandBuffer, ObjectId>,
    secondaries: Vec<(u32, vk::CommandBuffer)>,
    command_buffer_count: usize,
    descriptor_sequence: u64,
    remaining: Option<Remaining>,
    variant: Option<VariantWindow>,
    truncated: bool,
    patcher: crate::patch::Patcher,
    active_attachments: BTreeSet<ObjectId>,
    in_rendering: bool,
    suspended: Option<SuspendedInstance>,
    open_queries: Vec<(vk::QueryPool, u32)>,
    skipped_query_commands: usize,
    builds: HashMap<ObjectId, AccelerationStructureBuild>,
    scratch_mark: u64,
    pending_host_images: Vec<lampas_model::vulkan::HostImageEvent>,
    host_image_queue: (vk::Queue, u32),
    host_write_staging: Vec<HostWriteStaging>,
    ordinal: u32,
    profile: Option<crate::profile::Profiler>,
    profile_events: BTreeMap<u32, ProfileEvent>,
    profile_data: Option<crate::profile::ProfileData>,
    probe: Option<ProbeState>,
    discarded: BTreeSet<(ObjectId, lampas_image::ImageAspect, u32, u32)>,
    nondeterministic: BTreeMap<ObjectId, Vec<crate::patch::Span>>,
    frame_resources: BTreeSet<ObjectId>,
}

struct SuspendedInstance {
    begin: Box<Command>,
}

struct HostWriteStaging {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    placements: Vec<HostWritePlacement>,
}

struct HostWritePlacement {
    target: ObjectId,
    offset: u64,
    staged_offset: u64,
    size: u64,
}

const HOST_WRITE_ALIGNMENT: u64 = 4;

fn align_host_write(offset: u64) -> u64 {
    offset.div_ceil(HOST_WRITE_ALIGNMENT) * HOST_WRITE_ALIGNMENT
}

fn record_host_write_copies(
    device: &ash::Device,
    scene: &mut Scene,
    command_buffer: vk::CommandBuffer,
    staging: &HostWriteStaging,
    capture: &Capture,
) -> Result<(), Error> {
    if staging.placements.is_empty() {
        return Ok(());
    }
    for placement in &staging.placements {
        if scene.buffer(placement.target).is_ok() {
            let target = scene.buffer(placement.target)?;
            let copy = vk::BufferCopy::default()
                .src_offset(placement.staged_offset)
                .dst_offset(placement.offset)
                .size(placement.size);
            unsafe {
                device.cmd_copy_buffer(command_buffer, staging.buffer, target, &[copy]);
            }
            continue;
        }
        record_host_write_image(device, scene, command_buffer, staging, placement, capture)?;
    }
    let barrier = vk::MemoryBarrier::default()
        .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
        .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE);
    unsafe {
        device.cmd_pipeline_barrier(
            command_buffer,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
    Ok(())
}

fn record_host_write_image(
    device: &ash::Device,
    scene: &mut Scene,
    command_buffer: vk::CommandBuffer,
    staging: &HostWriteStaging,
    placement: &HostWritePlacement,
    capture: &Capture,
) -> Result<(), Error> {
    let Some(footprint) = crate::hostwrite::lookup(capture, placement.target) else {
        return Err(Error::MissingObject(placement.target.raw()));
    };
    let start = placement.offset;
    let end = placement.offset.saturating_add(placement.size);
    let regions = crate::hostwrite::decompose(&footprint, start, end)?;
    if regions.is_empty() {
        return Ok(());
    }
    let handle = scene.image(placement.target)?;
    let scopes = crate::hostwrite::scope(&regions);
    let previous: Vec<(lampas_model::vulkan::SubresourceRange, u32)> = scopes
        .iter()
        .map(|range| (*range, scene.layout_of(placement.target, range)))
        .collect();
    for range in &scopes {
        scene.ensure_layout(
            device,
            command_buffer,
            placement.target,
            range,
            vk::ImageLayout::TRANSFER_DST_OPTIMAL,
        )?;
    }
    for region in &regions {
        let copy = crate::hostwrite::copy_region(region, placement.staged_offset);
        unsafe {
            device.cmd_copy_buffer_to_image(
                command_buffer,
                staging.buffer,
                handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                &[copy],
            );
        }
    }
    for (range, layout) in &previous {
        scene.ensure_layout(
            device,
            command_buffer,
            placement.target,
            range,
            crate::context::image_layout(*layout),
        )?;
    }
    Ok(())
}

struct ProbeState {
    schedule: BTreeMap<u32, usize>,
    slots: crate::probe::Slots,
    buffer: ReadbackBuffer,
    extractor: Option<lampas_multisample::Extractor>,
    pool: vk::DescriptorPool,
    views: BTreeMap<crate::probe::Source, vk::ImageView>,
    sets: BTreeMap<crate::probe::Source, vk::DescriptorSet>,
    done: Vec<bool>,
}

impl ProbeState {
    fn create(
        context: &Context,
        capture: &Capture,
        plan: &crate::probe::Plan,
    ) -> Result<Self, Error> {
        let slots = plan.slots(capture)?;
        let buffer = create_extraction_buffer(context, slots.total.max(1))?;
        let sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 64,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 64,
            },
        ];
        let pool = check("vkCreateDescriptorPool", unsafe {
            context.device.create_descriptor_pool(
                &vk::DescriptorPoolCreateInfo::default()
                    .max_sets(64)
                    .pool_sizes(&sizes),
                None,
            )
        })?;
        Ok(Self {
            schedule: plan.schedule(),
            done: vec![false; plan.stops.len()],
            slots,
            buffer,
            extractor: None,
            pool,
            views: BTreeMap::new(),
            sets: BTreeMap::new(),
        })
    }

    fn release(&mut self, device: &ash::Device) {
        if let Some(extractor) = self.extractor.take() {
            extractor.destroy(device);
        }
        for view in std::mem::take(&mut self.views).into_values() {
            unsafe { device.destroy_image_view(view, None) };
        }
        self.sets.clear();
        if self.pool != vk::DescriptorPool::null() {
            unsafe { device.destroy_descriptor_pool(self.pool, None) };
            self.pool = vk::DescriptorPool::null();
        }
        if self.buffer.buffer != vk::Buffer::null() {
            unsafe {
                device.destroy_buffer(self.buffer.buffer, None);
                device.free_memory(self.buffer.memory, None);
            }
            self.buffer = ReadbackBuffer {
                buffer: vk::Buffer::null(),
                memory: vk::DeviceMemory::null(),
            };
        }
    }
}

#[derive(Clone, Copy)]
struct ProfileEvent {
    event: u32,
    kind: lampas_frame::EventKind,
    views: u32,
}

#[derive(Clone, Copy, Debug)]
struct Remaining {
    commands: usize,
}

struct DependencyBarriers {
    memory: Vec<vk::MemoryBarrier2<'static>>,
    buffers: Vec<vk::BufferMemoryBarrier2<'static>>,
    images: Vec<vk::ImageMemoryBarrier2<'static>>,
}

impl DependencyBarriers {
    fn info(&self, dependency_flags: u32) -> vk::DependencyInfo<'_> {
        vk::DependencyInfo::default()
            .dependency_flags(vk::DependencyFlags::from_raw(dependency_flags))
            .memory_barriers(&self.memory)
            .buffer_memory_barriers(&self.buffers)
            .image_memory_barriers(&self.images)
    }

    fn legacy(&self, dependency_flags: u32) -> Result<LegacyBarriers<'_>, Error> {
        let memory: Vec<vk::MemoryBarrier<'_>> = self
            .memory
            .iter()
            .map(|barrier| {
                vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::from_raw(
                        barrier.src_access_mask.as_raw() as u32
                    ))
                    .dst_access_mask(vk::AccessFlags::from_raw(
                        barrier.dst_access_mask.as_raw() as u32
                    ))
            })
            .collect();
        let buffers: Vec<vk::BufferMemoryBarrier<'_>> = self
            .buffers
            .iter()
            .map(|barrier| {
                vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::from_raw(
                        barrier.src_access_mask.as_raw() as u32
                    ))
                    .dst_access_mask(vk::AccessFlags::from_raw(
                        barrier.dst_access_mask.as_raw() as u32
                    ))
                    .src_queue_family_index(barrier.src_queue_family_index)
                    .dst_queue_family_index(barrier.dst_queue_family_index)
                    .buffer(barrier.buffer)
                    .offset(barrier.offset)
                    .size(barrier.size)
            })
            .collect();
        let images: Vec<vk::ImageMemoryBarrier<'_>> = self
            .images
            .iter()
            .map(|barrier| {
                vk::ImageMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::from_raw(
                        barrier.src_access_mask.as_raw() as u32
                    ))
                    .dst_access_mask(vk::AccessFlags::from_raw(
                        barrier.dst_access_mask.as_raw() as u32
                    ))
                    .old_layout(barrier.old_layout)
                    .new_layout(barrier.new_layout)
                    .src_queue_family_index(barrier.src_queue_family_index)
                    .dst_queue_family_index(barrier.dst_queue_family_index)
                    .image(barrier.image)
                    .subresource_range(barrier.subresource_range)
            })
            .collect();
        let mut stages: Vec<(vk::PipelineStageFlags, vk::PipelineStageFlags)> = Vec::new();
        for barrier in &self.memory {
            let source = legacy_stage(barrier.src_stage_mask);
            let destination = legacy_stage(barrier.dst_stage_mask);
            if !stages.contains(&(source, destination)) {
                stages.push((source, destination));
            }
        }
        for barrier in &self.buffers {
            let source = legacy_stage(barrier.src_stage_mask);
            let destination = legacy_stage(barrier.dst_stage_mask);
            if !stages.contains(&(source, destination)) {
                stages.push((source, destination));
            }
        }
        for barrier in &self.images {
            let source = legacy_stage(barrier.src_stage_mask);
            let destination = legacy_stage(barrier.dst_stage_mask);
            if !stages.contains(&(source, destination)) {
                stages.push((source, destination));
            }
        }
        let Some((source, destination)) = stages.first().copied() else {
            return Ok(LegacyBarriers {
                source: vk::PipelineStageFlags::empty(),
                destination: vk::PipelineStageFlags::empty(),
                flags: vk::DependencyFlags::from_raw(dependency_flags),
                memory,
                buffers,
                images,
            });
        };
        if stages.iter().any(|entry| *entry != (source, destination)) {
            return Err(Error::UnsupportedCapture(
                "the capture records a vkCmdPipelineBarrier whose barriers use different stage masks"
                    .to_owned(),
            ));
        }
        Ok(LegacyBarriers {
            source,
            destination,
            flags: vk::DependencyFlags::from_raw(dependency_flags),
            memory,
            buffers,
            images,
        })
    }
}

fn legacy_stage(mask: vk::PipelineStageFlags2) -> vk::PipelineStageFlags {
    vk::PipelineStageFlags::from_raw(mask.as_raw() as u32)
}

struct LegacyBarriers<'a> {
    source: vk::PipelineStageFlags,
    destination: vk::PipelineStageFlags,
    flags: vk::DependencyFlags,
    memory: Vec<vk::MemoryBarrier<'a>>,
    buffers: Vec<vk::BufferMemoryBarrier<'a>>,
    images: Vec<vk::ImageMemoryBarrier<'a>>,
}

#[derive(Clone)]
enum PassState {
    RenderPass {
        render_pass: vk::RenderPass,
        framebuffer: vk::Framebuffer,
        subpass: u32,
        render_pass_id: ObjectId,
        views: Vec<ObjectId>,
        begin: Box<Command>,
        subpass_contents: u32,
        profile: Option<crate::profile::Mark>,
    },
    DynamicRendering {
        flags: vk::RenderingFlags,
        view_mask: u32,
        colors: Vec<vk::Format>,
        depth: vk::Format,
        stencil: vk::Format,
        samples: vk::SampleCountFlags,
        begin: Box<Command>,
        profile: Option<crate::profile::Mark>,
    },
}

const LOAD_OP_LOAD: u32 = 0;
const LOAD_OP_CLEAR: u32 = 1;
const LOAD_OP_DONT_CARE: u32 = 2;
const STORE_OP_STORE: u32 = 0;
const STORE_OP_DONT_CARE: u32 = 1;

fn resumable_load(op: u32) -> u32 {
    match op {
        LOAD_OP_CLEAR | LOAD_OP_DONT_CARE => LOAD_OP_LOAD,
        other => other,
    }
}

fn preserved_store(op: u32) -> u32 {
    match op {
        STORE_OP_DONT_CARE => STORE_OP_STORE,
        other => other,
    }
}

impl PassState {
    fn profile(&self) -> Option<crate::profile::Mark> {
        match self {
            Self::RenderPass { profile, .. } | Self::DynamicRendering { profile, .. } => *profile,
        }
    }

    fn profile_mut(&mut self) -> &mut Option<crate::profile::Mark> {
        match self {
            Self::RenderPass { profile, .. } | Self::DynamicRendering { profile, .. } => profile,
        }
    }
}

impl Replayer {
    fn record_primary(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        recording: u32,
        family: u32,
    ) -> Result<(), Error> {
        let info = capture
            .recordings
            .get(&recording)
            .cloned()
            .ok_or(Error::MissingObject(recording))?;
        if info.level != vk::CommandBufferLevel::PRIMARY.as_raw() as u32 {
            return Err(Error::UnsupportedCommand(
                "primary submission of a secondary",
            ));
        }
        let begin = capture.recording_begin(recording).unwrap_or_default();
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::from_raw(begin.usage));
        if self.suspended.is_none() {
            self.active_attachments.clear();
        }
        self.scratch_mark = self.scene.scratch_mark();
        check("vkBeginCommandBuffer", unsafe {
            self.context
                .device
                .begin_command_buffer(buffer, &begin_info)
        })?;
        let mut visited = BTreeSet::new();
        let mut passes = Vec::new();
        self.record_recording(
            capture,
            buffer,
            recording,
            &mut visited,
            &mut passes,
            family,
            false,
        )?;
        check("vkEndCommandBuffer", unsafe {
            self.context.device.end_command_buffer(buffer)
        })
    }

    fn record_recording(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        recording: u32,
        visited: &mut BTreeSet<u32>,
        passes: &mut Vec<PassState>,
        family: u32,
        secondary: bool,
    ) -> Result<(), Error> {
        if !visited.insert(recording) {
            self.warnings.push(format!(
                "recording {recording} executes itself recursively and was inlined once"
            ));
            return Ok(());
        }
        let query_mark = self.open_queries.len();
        let mut commands = capture.command_stream(recording)?;
        let mut cut = false;
        for command in &mut commands {
            if self
                .remaining
                .is_some_and(|remaining| remaining.commands == 0)
            {
                cut = true;
                break;
            }
            let command = command?;
            let ordinal = self.ordinal;
            self.ordinal = self.ordinal.saturating_add(1);
            let opened = self.open_profile(buffer, ordinal, family)?;
            self.record_command(
                capture, buffer, recording, &command, visited, passes, family, ordinal,
            )?;
            let probe = self
                .probe
                .as_ref()
                .and_then(|state| state.schedule.get(&self.ordinal))
                .copied();
            if let Some(index) = probe
                && !secondary
            {
                self.probe_stop(capture, buffer, passes, index)?;
            }
            match opened {
                Some((mark, true)) => {
                    if let Some(state) = passes.last_mut() {
                        *state.profile_mut() = Some(mark);
                    }
                }
                Some((mark, false)) => self.end_profile(buffer, Some(mark)),
                None => {}
            }
            if let Some(remaining) = self.remaining.as_mut()
                && remaining.commands > 0
            {
                remaining.commands -= 1;
            }
        }
        if cut
            || self
                .remaining
                .is_some_and(|remaining| remaining.commands == 0)
        {
            if cut {
                self.truncated = true;
            }
            if secondary {
                while self.open_queries.len() > query_mark {
                    if let Some((pool, query)) = self.open_queries.pop() {
                        unsafe { self.context.device.cmd_end_query(buffer, pool, query) };
                    }
                }
                passes.clear();
            } else {
                if self.suspended.is_some() {
                    return Err(Error::SuspendedBoundary);
                }
                self.close_passes(capture, &buffer, passes)?;
            }
        }
        visited.remove(&recording);
        Ok(())
    }

    fn close_passes(
        &mut self,
        capture: &Capture,
        buffer: &vk::CommandBuffer,
        passes: &mut Vec<PassState>,
    ) -> Result<(), Error> {
        for (pool, query) in std::mem::take(&mut self.open_queries) {
            unsafe { self.context.device.cmd_end_query(*buffer, pool, query) };
        }
        while let Some(state) = passes.pop() {
            let mark = state.profile();
            match state {
                PassState::RenderPass {
                    render_pass_id,
                    views,
                    ..
                } => {
                    unsafe { self.context.device.cmd_end_render_pass(*buffer) };
                    self.finish_render_pass_layouts(capture, render_pass_id, &views);
                }
                PassState::DynamicRendering { flags, .. } => {
                    if flags.contains(vk::RenderingFlags::SUSPENDING) {
                        return Err(Error::SuspendedBoundary);
                    }
                    unsafe { self.context.device.cmd_end_rendering(*buffer) };
                }
            }
            self.end_profile(*buffer, mark);
        }
        Ok(())
    }

    fn end_profile(&self, buffer: vk::CommandBuffer, mark: Option<crate::profile::Mark>) {
        let Some((profiler, mark)) = self.profile.as_ref().zip(mark) else {
            return;
        };
        profiler.end(&self.context.device, buffer, mark);
    }

    fn open_profile(
        &mut self,
        buffer: vk::CommandBuffer,
        ordinal: u32,
        family: u32,
    ) -> Result<Option<(crate::profile::Mark, bool)>, Error> {
        if self.profile.is_none() {
            return Ok(None);
        }
        let Some(event) = self.profile_events.get(&ordinal).copied() else {
            return Ok(None);
        };
        let bits = self
            .context
            .timestamp_valid_bits
            .get(&family)
            .copied()
            .unwrap_or(0);
        if bits == 0 {
            return Err(Error::ProfileUnsupported(format!(
                "queue family {family} reports no timestamp bits"
            )));
        }
        let pass = event.kind == lampas_frame::EventKind::Pass;
        let count = if pass { 1 } else { event.views };
        let profiler = self
            .profile
            .as_mut()
            .expect("lampas profile is present when its events are indexed");
        let mark = profiler.take(&self.context.device, event.event, count)?;
        profiler.begin(&self.context.device, buffer, mark);
        Ok(Some((mark, pass)))
    }

    fn record_secondary(
        &mut self,
        capture: &Capture,
        recording: u32,
        visited: &mut BTreeSet<u32>,
        passes: &[PassState],
        family: u32,
    ) -> Result<vk::CommandBuffer, Error> {
        let outer_mark = self.scratch_mark;
        let pool = self.context.pool(family)?;
        let allocate = vk::CommandBufferAllocateInfo::default()
            .command_pool(pool)
            .level(vk::CommandBufferLevel::SECONDARY)
            .command_buffer_count(1);
        let buffers = check("vkAllocateCommandBuffers", unsafe {
            self.context.device.allocate_command_buffers(&allocate)
        })?;
        let buffer = buffers[0];
        self.secondaries.push((family, buffer));
        self.command_buffer_count += 1;
        let mut colors = Vec::new();
        let mut rendering = vk::CommandBufferInheritanceRenderingInfo::default();
        let mut inheritance = vk::CommandBufferInheritanceInfo::default();
        let mut flags = vk::CommandBufferUsageFlags::empty();
        let recorded = capture
            .recording_begin(recording)
            .and_then(|begin| begin.inheritance);
        match recorded {
            Some(recorded) => {
                if recorded.render_pass.raw() != 0 {
                    let render_pass = self
                        .scene
                        .render_passes
                        .get(&recorded.render_pass)
                        .copied()
                        .ok_or(Error::MissingObject(recorded.render_pass.raw()))?;
                    inheritance = inheritance
                        .render_pass(render_pass)
                        .subpass(recorded.subpass);
                    if recorded.framebuffer.raw() != 0 {
                        let framebuffer = self
                            .scene
                            .framebuffers
                            .get(&recorded.framebuffer)
                            .copied()
                            .ok_or(Error::MissingObject(recorded.framebuffer.raw()))?;
                        inheritance = inheritance.framebuffer(framebuffer);
                    }
                    flags |= vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE;
                } else if let Some(recorded) = &recorded.rendering {
                    colors.extend(
                        recorded
                            .color_formats
                            .iter()
                            .map(|format| vk::Format::from_raw(*format as i32)),
                    );
                    rendering = rendering
                        .flags(
                            vk::RenderingFlags::from_raw(recorded.flags)
                                & !(vk::RenderingFlags::SUSPENDING
                                    | vk::RenderingFlags::RESUMING
                                    | vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS),
                        )
                        .view_mask(recorded.view_mask)
                        .color_attachment_formats(&colors)
                        .depth_attachment_format(vk::Format::from_raw(recorded.depth_format as i32))
                        .stencil_attachment_format(vk::Format::from_raw(
                            recorded.stencil_format as i32,
                        ))
                        .rasterization_samples(vk::SampleCountFlags::from_raw(
                            recorded.rasterization_samples,
                        ));
                    inheritance = inheritance.push_next(&mut rendering);
                    flags |= vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE;
                }
                inheritance = inheritance
                    .occlusion_query_enable(recorded.occlusion_query)
                    .query_flags(vk::QueryControlFlags::from_raw(recorded.query_flags))
                    .pipeline_statistics(vk::QueryPipelineStatisticFlags::from_raw(
                        recorded.pipeline_statistics,
                    ));
            }
            None => match passes.last().cloned() {
                Some(PassState::RenderPass {
                    render_pass,
                    framebuffer,
                    subpass,
                    ..
                }) => {
                    inheritance = inheritance
                        .render_pass(render_pass)
                        .subpass(subpass)
                        .framebuffer(framebuffer);
                    flags |= vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE;
                }
                Some(PassState::DynamicRendering {
                    flags: rendering_flags,
                    view_mask,
                    colors: formats,
                    depth,
                    stencil,
                    samples,
                    ..
                }) => {
                    colors.extend(formats);
                    rendering = rendering
                        .flags(
                            rendering_flags
                                & !(vk::RenderingFlags::SUSPENDING
                                    | vk::RenderingFlags::RESUMING
                                    | vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS),
                        )
                        .view_mask(view_mask)
                        .color_attachment_formats(&colors)
                        .depth_attachment_format(depth)
                        .stencil_attachment_format(stencil)
                        .rasterization_samples(samples);
                    inheritance = inheritance.push_next(&mut rendering);
                    flags |= vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE;
                }
                None => {}
            },
        }
        let begin = vk::CommandBufferBeginInfo::default()
            .flags(flags)
            .inheritance_info(&inheritance);
        self.scratch_mark = self.scene.scratch_mark();
        check("vkBeginCommandBuffer", unsafe {
            self.context.device.begin_command_buffer(buffer, &begin)
        })?;
        let mut child_passes = passes.to_vec();
        self.record_recording(
            capture,
            buffer,
            recording,
            visited,
            &mut child_passes,
            family,
            true,
        )?;
        check("vkEndCommandBuffer", unsafe {
            self.context.device.end_command_buffer(buffer)
        })?;
        self.scratch_mark = outer_mark;
        Ok(buffer)
    }

    fn apply_variant(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        ordinal: u32,
    ) -> Result<(), Error> {
        let Some(variant) = self.variant else {
            return Ok(());
        };
        if ordinal == variant.start
            && let Some(pipeline) = self.bound_pipelines.get(&buffer).copied()
        {
            if let Some(handle) = self.scene.create_graphics_pipeline_variant(
                &self.context,
                capture,
                pipeline,
                variant.kind,
            )? {
                unsafe {
                    self.context.device.cmd_bind_pipeline(
                        buffer,
                        vk::PipelineBindPoint::GRAPHICS,
                        handle,
                    )
                };
                self.variant = Some(VariantWindow {
                    bound: Some(pipeline),
                    ..variant
                });
            }
            return Ok(());
        }
        if ordinal == variant.end
            && let Some(pipeline) = variant.bound
        {
            let handle = self
                .scene
                .graphics_pipelines
                .get(&pipeline)
                .copied()
                .ok_or(Error::MissingObject(pipeline.raw()))?;
            unsafe {
                self.context.device.cmd_bind_pipeline(
                    buffer,
                    vk::PipelineBindPoint::GRAPHICS,
                    handle,
                )
            };
            self.variant = Some(VariantWindow {
                bound: None,
                ..variant
            });
        }
        Ok(())
    }

    fn variant_pipeline_in_window(
        &mut self,
        capture: &Capture,
        pipeline: ObjectId,
        ordinal: u32,
    ) -> Result<Option<vk::Pipeline>, Error> {
        let Some(variant) = self.variant else {
            return Ok(None);
        };
        if ordinal < variant.start || ordinal >= variant.end {
            return Ok(None);
        }
        let Some(handle) = self.scene.create_graphics_pipeline_variant(
            &self.context,
            capture,
            pipeline,
            variant.kind,
        )?
        else {
            return Ok(None);
        };
        self.variant = Some(VariantWindow {
            bound: Some(pipeline),
            ..variant
        });
        Ok(Some(handle))
    }

    fn record_command(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        recording: u32,
        command: &Command,
        visited: &mut BTreeSet<u32>,
        passes: &mut Vec<PassState>,
        family: u32,
        ordinal: u32,
    ) -> Result<(), Error> {
        self.apply_variant(capture, buffer, ordinal)?;
        if self.suspended.is_some()
            && !matches!(
                command,
                Command::BeginRendering { flags, .. }
                    if vk::RenderingFlags::from_raw(*flags).contains(vk::RenderingFlags::RESUMING)
            )
        {
            return Err(Error::SuspendedSequence);
        }
        match command {
            Command::BeginRenderPass { .. } => {
                self.begin_render_pass(capture, buffer, command, passes, None)?;
            }
            Command::NextSubpass { subpass_contents } => {
                unsafe {
                    self.context.device.cmd_next_subpass(
                        buffer,
                        vk::SubpassContents::from_raw(*subpass_contents as i32),
                    )
                };
                if let Some(PassState::RenderPass {
                    subpass,
                    render_pass_id,
                    views,
                    subpass_contents: recorded,
                    ..
                }) = passes.last_mut()
                {
                    *recorded = *subpass_contents;
                    *subpass = subpass.saturating_add(1);
                    let current = *subpass;
                    let render_pass_id = *render_pass_id;
                    let views = views.clone();
                    self.enter_subpass_layouts(capture, render_pass_id, &views, current);
                }
            }
            Command::EndRenderPass => {
                unsafe { self.context.device.cmd_end_render_pass(buffer) };
                self.active_attachments.clear();
                if let Some(state) = passes.pop() {
                    let mark = state.profile();
                    if let PassState::RenderPass {
                        render_pass_id,
                        views,
                        ..
                    } = state
                    {
                        self.finish_render_pass_layouts(capture, render_pass_id, &views);
                    }
                    self.end_profile(buffer, mark);
                }
            }
            Command::BeginRendering { flags, .. } => {
                let flags = vk::RenderingFlags::from_raw(*flags);
                if let Some(suspended) = self.suspended.take() {
                    if !same_rendering_instance(&suspended.begin, command) {
                        return Err(Error::RenderingMismatch);
                    }
                    self.begin_rendering(buffer, command, passes, false)?;
                } else if flags.contains(vk::RenderingFlags::RESUMING) {
                    return Err(Error::ResumeWithoutSuspension);
                } else {
                    if flags.contains(vk::RenderingFlags::SUSPENDING) && self.profile.is_some() {
                        return Err(Error::ProfileUnsupported(
                            "the frame suspends a render pass instance, and profiling cannot place a timestamp between a suspended and a resumed instance"
                                .to_owned(),
                        ));
                    }
                    self.begin_rendering(buffer, command, passes, false)?;
                }
            }
            Command::EndRendering => {
                unsafe { self.context.device.cmd_end_rendering(buffer) };
                let state = passes.pop();
                if let Some(state) = state {
                    self.end_profile(buffer, state.profile());
                    if let PassState::DynamicRendering { flags, begin, .. } = state
                        && flags.contains(vk::RenderingFlags::SUSPENDING)
                    {
                        self.suspended = Some(SuspendedInstance { begin });
                        return Ok(());
                    }
                }
                self.in_rendering = false;
                self.active_attachments.clear();
            }
            Command::BindPipeline {
                bind_point,
                pipeline,
            } => {
                let handle = if *bind_point == vk::PipelineBindPoint::GRAPHICS.as_raw() as u32 {
                    match self.variant_pipeline_in_window(capture, *pipeline, ordinal)? {
                        Some(handle) => handle,
                        None => *self
                            .scene
                            .graphics_pipelines
                            .get(pipeline)
                            .ok_or(Error::MissingObject(pipeline.raw()))?,
                    }
                } else if *bind_point == vk::PipelineBindPoint::COMPUTE.as_raw() as u32 {
                    *self
                        .scene
                        .compute_pipelines
                        .get(pipeline)
                        .ok_or(Error::MissingObject(pipeline.raw()))?
                } else if *bind_point == vk::PipelineBindPoint::RAY_TRACING_KHR.as_raw() as u32 {
                    *self
                        .scene
                        .ray_tracing_pipelines
                        .get(pipeline)
                        .ok_or(Error::MissingObject(pipeline.raw()))?
                } else {
                    return Err(Error::UnsupportedCommand("pipeline bind point"));
                };
                let layout = self.pipeline_layout_of(capture, *pipeline)?;
                self.bound_layouts.insert(buffer, layout);
                self.bound_pipelines.insert(buffer, *pipeline);
                self.bind_points
                    .insert(buffer, vk::PipelineBindPoint::from_raw(*bind_point as i32));
                unsafe {
                    self.context.device.cmd_bind_pipeline(
                        buffer,
                        vk::PipelineBindPoint::from_raw(*bind_point as i32),
                        handle,
                    )
                };
            }
            Command::BindDescriptorSets {
                bind_point,
                layout,
                first_set,
                sets,
                dynamic_offsets,
            } => {
                let layout = *self
                    .scene
                    .pipeline_layouts
                    .get(layout)
                    .ok_or(Error::MissingObject(layout.raw()))?;
                let handles: Vec<vk::DescriptorSet> = sets
                    .iter()
                    .map(|set| self.scene.descriptor_set(*set, self.descriptor_sequence))
                    .collect::<Result<_, _>>()?;
                self.ensure_descriptor_layouts(capture, buffer, sets)?;
                unsafe {
                    self.context.device.cmd_bind_descriptor_sets(
                        buffer,
                        vk::PipelineBindPoint::from_raw(*bind_point as i32),
                        layout,
                        *first_set,
                        &handles,
                        dynamic_offsets,
                    )
                };
            }
            Command::SetDescriptorBufferOffsets {
                bind_point,
                layout,
                sets,
            } => {
                let layout = *self
                    .scene
                    .pipeline_layouts
                    .get(layout)
                    .ok_or(Error::MissingObject(layout.raw()))?;
                let point = vk::PipelineBindPoint::from_raw(*bind_point as i32);
                for set in sets {
                    let handle = self.scene.descriptor_buffer_set(
                        set.buffer,
                        set.offset,
                        set.layout,
                        self.descriptor_sequence,
                    )?;

                    if let Some(set_content) = capture.descriptor_buffer_bindings(
                        set.buffer,
                        set.offset,
                        set.layout,
                        self.descriptor_sequence,
                    ) {
                        self.ensure_binding_layouts(buffer, &set_content.bindings)?;
                    }
                    unsafe {
                        self.context.device.cmd_bind_descriptor_sets(
                            buffer,
                            point,
                            layout,
                            set.set,
                            std::slice::from_ref(&handle),
                            &[],
                        )
                    };
                }
            }
            Command::BindDescriptorBuffers { .. } => {}
            Command::BindShaders { stages, shaders } => {
                let bind = self
                    .context
                    .optional
                    .bind_shaders
                    .ok_or(Error::UnsupportedCommand("shader object binding"))?;
                let stages: Vec<vk::ShaderStageFlags> = stages
                    .iter()
                    .map(|stage| vk::ShaderStageFlags::from_raw(*stage))
                    .collect();
                let shaders: Vec<vk::ShaderEXT> = shaders
                    .iter()
                    .map(|id| {
                        if id.is_none() {
                            Ok(vk::ShaderEXT::null())
                        } else {
                            self.scene
                                .shader_objects
                                .get(id)
                                .copied()
                                .ok_or(Error::MissingObject(id.raw()))
                        }
                    })
                    .collect::<Result<_, _>>()?;
                unsafe {
                    bind(
                        buffer,
                        stages.len() as u32,
                        stages.as_ptr(),
                        shaders.as_ptr(),
                    )
                };
            }
            Command::PushDescriptorSet {
                bind_point,
                layout,
                set,
                bindings,
            } => {
                self.ensure_binding_layouts(buffer, bindings)?;
                let point = vk::PipelineBindPoint::from_raw(*bind_point as i32);
                crate::descriptor::push_descriptors(
                    &self.scene,
                    &self.context,
                    capture,
                    buffer,
                    point,
                    *layout,
                    *set,
                    bindings,
                )?;
            }
            Command::BindVertexBuffers {
                first_binding,
                buffers: vertex_bindings,
            } => {
                let handles = vertex_bindings
                    .iter()
                    .map(|binding| self.scene.buffer(binding.buffer))
                    .collect::<Result<Vec<_>, _>>()?;
                let offsets: Vec<u64> = vertex_bindings
                    .iter()
                    .map(|binding| binding.offset)
                    .collect();
                let sizes = optional_column(vertex_bindings.iter().map(|binding| binding.size))?;
                let strides =
                    optional_column(vertex_bindings.iter().map(|binding| binding.stride))?;
                unsafe {
                    self.context.device.cmd_bind_vertex_buffers2(
                        buffer,
                        *first_binding,
                        &handles,
                        &offsets,
                        sizes.as_deref(),
                        strides.as_deref(),
                    )
                };
            }
            Command::BindIndexBuffer {
                buffer: index,
                offset,
                index_type,
                size,
            } => {
                let handle = self.scene.buffer(*index)?;
                match (size, self.context.optional.bind_index_buffer2) {
                    (Some(size), Some(bind)) => unsafe {
                        bind(
                            buffer,
                            handle,
                            *offset,
                            *size,
                            vk::IndexType::from_raw(*index_type as i32),
                        )
                    },
                    (Some(_), None) => {
                        return Err(Error::MissingExtension(
                            "vkCmdBindIndexBuffer2, which the capture binds an explicit index range with",
                        ));
                    }
                    (None, _) => unsafe {
                        self.context.device.cmd_bind_index_buffer(
                            buffer,
                            handle,
                            *offset,
                            vk::IndexType::from_raw(*index_type as i32),
                        )
                    },
                };
            }
            Command::PushConstants {
                layout,
                stages,
                offset,
                data,
            } => {
                let Some(handle) = self.scene.pipeline_layouts.get(layout).copied() else {
                    return Err(Error::MissingObject(layout.raw()));
                };
                unsafe {
                    self.context.device.cmd_push_constants(
                        buffer,
                        handle,
                        vk::ShaderStageFlags::from_raw(*stages),
                        *offset,
                        data,
                    )
                };
            }
            Command::SetViewport {
                first,
                viewports,
                counted,
            } => {
                let values: Vec<vk::Viewport> = viewports.iter().map(viewport).collect();
                if *counted {
                    match self.context.optional.set_viewport_with_count {
                        Some(set) => unsafe { set(buffer, values.len() as u32, values.as_ptr()) },
                        None => {
                            return Err(Error::UnsupportedCommand("vkCmdSetViewportWithCount"));
                        }
                    }
                } else {
                    unsafe {
                        self.context
                            .device
                            .cmd_set_viewport(buffer, *first, &values)
                    }
                };
            }
            Command::SetScissor {
                first,
                scissors,
                counted,
            } => {
                let values: Vec<vk::Rect2D> = scissors.iter().map(scissor).collect();
                if *counted {
                    match self.context.optional.set_scissor_with_count {
                        Some(set) => unsafe { set(buffer, values.len() as u32, values.as_ptr()) },
                        None => {
                            return Err(Error::UnsupportedCommand("vkCmdSetScissorWithCount"));
                        }
                    }
                } else {
                    unsafe { self.context.device.cmd_set_scissor(buffer, *first, &values) };
                }
            }
            Command::SetDeviceMask { mask } => unsafe {
                self.context.device.cmd_set_device_mask(buffer, *mask);
            },
            Command::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => unsafe {
                self.context.device.cmd_draw(
                    buffer,
                    *vertex_count,
                    *instance_count,
                    *first_vertex,
                    *first_instance,
                )
            },
            Command::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => unsafe {
                self.context.device.cmd_draw_indexed(
                    buffer,
                    *index_count,
                    *instance_count,
                    *first_index,
                    *vertex_offset,
                    *first_instance,
                )
            },
            Command::DrawIndirect {
                buffer: args,
                offset,
                draw_count,
                stride,
                indexed,
            } => {
                let handle = self.scene.buffer(*args)?;
                if *indexed {
                    unsafe {
                        self.context.device.cmd_draw_indexed_indirect(
                            buffer,
                            handle,
                            *offset,
                            *draw_count,
                            *stride,
                        )
                    };
                } else {
                    unsafe {
                        self.context.device.cmd_draw_indirect(
                            buffer,
                            handle,
                            *offset,
                            *draw_count,
                            *stride,
                        )
                    };
                }
            }
            Command::DrawMulti {
                draws,
                instances,
                first_instance,
            } => {
                let Some(call) = self.context.optional.draw_multi else {
                    return Err(Error::UnsupportedCommand("multi draw"));
                };
                let values: Vec<vk::MultiDrawInfoEXT> = draws
                    .iter()
                    .map(|draw| vk::MultiDrawInfoEXT {
                        first_vertex: draw.first,
                        vertex_count: draw.count,
                    })
                    .collect();
                unsafe {
                    call(
                        buffer,
                        values.len() as u32,
                        values.as_ptr(),
                        *instances,
                        *first_instance,
                        std::mem::size_of::<vk::MultiDrawInfoEXT>() as u32,
                    )
                };
            }
            Command::DrawMultiIndexed {
                draws,
                instances,
                first_instance,
                vertex_offset,
            } => {
                let Some(call) = self.context.optional.draw_multi_indexed else {
                    return Err(Error::UnsupportedCommand("multi draw indexed"));
                };
                let values: Vec<vk::MultiDrawIndexedInfoEXT> = draws
                    .iter()
                    .map(|draw| vk::MultiDrawIndexedInfoEXT {
                        first_index: draw.first_index,
                        index_count: draw.index_count,
                        vertex_offset: draw.vertex_offset,
                    })
                    .collect();
                let offset = vertex_offset
                    .as_ref()
                    .map_or(std::ptr::null(), std::ptr::from_ref);
                unsafe {
                    call(
                        buffer,
                        values.len() as u32,
                        values.as_ptr(),
                        *instances,
                        *first_instance,
                        std::mem::size_of::<vk::MultiDrawIndexedInfoEXT>() as u32,
                        offset,
                    )
                };
            }
            Command::WriteBufferMarker {
                stage,
                buffer: target,
                offset,
                marker,
            } => {
                let Some(call) = self.context.optional.write_buffer_marker else {
                    return Err(Error::UnsupportedCommand("buffer marker"));
                };
                let handle = self.scene.buffer(*target)?;
                unsafe {
                    call(
                        buffer,
                        vk::PipelineStageFlags::from_raw(*stage),
                        handle,
                        *offset,
                        *marker,
                    )
                };
            }
            Command::DrawIndirectCount {
                buffer: args,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
                indexed,
            } => {
                let args = self.scene.buffer(*args)?;
                let count = self.scene.buffer(*count_buffer)?;
                if *indexed {
                    unsafe {
                        self.context.device.cmd_draw_indexed_indirect_count(
                            buffer,
                            args,
                            *offset,
                            count,
                            *count_offset,
                            *max_draw_count,
                            *stride,
                        )
                    };
                } else {
                    unsafe {
                        self.context.device.cmd_draw_indirect_count(
                            buffer,
                            args,
                            *offset,
                            count,
                            *count_offset,
                            *max_draw_count,
                            *stride,
                        )
                    };
                }
            }
            Command::Dispatch { x, y, z } => unsafe {
                self.context.device.cmd_dispatch(buffer, *x, *y, *z)
            },
            Command::DispatchIndirect {
                buffer: args,
                offset,
            } => {
                let handle = self.scene.buffer(*args)?;
                unsafe {
                    self.context
                        .device
                        .cmd_dispatch_indirect(buffer, handle, *offset)
                };
            }
            Command::CopyBuffer {
                source,
                destination,
                regions,
            } => {
                let source = self.scene.buffer(*source)?;
                let destination = self.scene.buffer(*destination)?;
                let regions: Vec<vk::BufferCopy> = regions
                    .iter()
                    .map(|region| {
                        vk::BufferCopy::default()
                            .src_offset(region.source_offset)
                            .dst_offset(region.destination_offset)
                            .size(region.size)
                    })
                    .collect();
                unsafe {
                    self.context
                        .device
                        .cmd_copy_buffer(buffer, source, destination, &regions)
                };
            }
            Command::CopyBufferImage {
                buffer: source,
                image,
                layout,
                to_image,
                regions,
            } => {
                let source = self.scene.buffer(*source)?;
                let image_id = *image;
                let image = self.scene.image(image_id)?;
                for region in regions {
                    self.ensure_image_layout(
                        buffer,
                        image_id,
                        &Self::subresource_layout_range(&region.image_subresource),
                        image_layout(*layout),
                    )?;
                }
                let regions: Vec<vk::BufferImageCopy> =
                    regions.iter().map(buffer_image_copy).collect();
                if *to_image {
                    unsafe {
                        self.context.device.cmd_copy_buffer_to_image(
                            buffer,
                            source,
                            image,
                            image_layout(*layout),
                            &regions,
                        )
                    };
                } else {
                    unsafe {
                        self.context.device.cmd_copy_image_to_buffer(
                            buffer,
                            image,
                            image_layout(*layout),
                            source,
                            &regions,
                        )
                    };
                }
            }
            Command::CopyImage {
                source,
                destination,
                source_layout,
                destination_layout,
                regions,
            } => {
                let source_id = *source;
                let destination_id = *destination;
                let source = self.scene.image(source_id)?;
                let destination = self.scene.image(destination_id)?;
                for region in regions {
                    self.ensure_image_layout(
                        buffer,
                        source_id,
                        &Self::subresource_layout_range(&region.source_subresource),
                        image_layout(*source_layout),
                    )?;
                    self.ensure_image_layout(
                        buffer,
                        destination_id,
                        &Self::subresource_layout_range(&region.destination_subresource),
                        image_layout(*destination_layout),
                    )?;
                }
                let regions: Vec<vk::ImageCopy> = regions.iter().map(image_copy).collect();
                unsafe {
                    self.context.device.cmd_copy_image(
                        buffer,
                        source,
                        image_layout(*source_layout),
                        destination,
                        image_layout(*destination_layout),
                        &regions,
                    )
                };
            }
            Command::BlitImage {
                source,
                destination,
                source_layout,
                destination_layout,
                filter,
                regions,
            } => {
                let source_id = *source;
                let destination_id = *destination;
                let source = self.scene.image(source_id)?;
                let destination = self.scene.image(destination_id)?;
                for region in regions {
                    self.ensure_image_layout(
                        buffer,
                        source_id,
                        &Self::subresource_layout_range(&region.source_subresource),
                        image_layout(*source_layout),
                    )?;
                    self.ensure_image_layout(
                        buffer,
                        destination_id,
                        &Self::subresource_layout_range(&region.destination_subresource),
                        image_layout(*destination_layout),
                    )?;
                }
                let regions: Vec<vk::ImageBlit> = regions.iter().map(image_blit).collect();
                unsafe {
                    self.context.device.cmd_blit_image(
                        buffer,
                        source,
                        image_layout(*source_layout),
                        destination,
                        image_layout(*destination_layout),
                        &regions,
                        vk::Filter::from_raw(*filter as i32),
                    )
                };
            }
            Command::ResolveImage {
                source,
                destination,
                source_layout,
                destination_layout,
                regions,
            } => {
                let source_id = *source;
                let destination_id = *destination;
                let source = self.scene.image(source_id)?;
                let destination = self.scene.image(destination_id)?;
                for region in regions {
                    self.ensure_image_layout(
                        buffer,
                        source_id,
                        &Self::subresource_layout_range(&region.source_subresource),
                        image_layout(*source_layout),
                    )?;
                    self.ensure_image_layout(
                        buffer,
                        destination_id,
                        &Self::subresource_layout_range(&region.destination_subresource),
                        image_layout(*destination_layout),
                    )?;
                }
                let regions: Vec<vk::ImageResolve> = regions.iter().map(image_resolve).collect();
                unsafe {
                    self.context.device.cmd_resolve_image(
                        buffer,
                        source,
                        image_layout(*source_layout),
                        destination,
                        image_layout(*destination_layout),
                        &regions,
                    )
                };
            }
            Command::ClearColorImage {
                image,
                layout,
                value,
                ranges,
            } => {
                let handle = self.scene.image(*image)?;
                for range in ranges {
                    self.ensure_image_layout(buffer, *image, range, image_layout(*layout))?;
                }
                let ranges: Vec<vk::ImageSubresourceRange> =
                    ranges.iter().map(subresource_range).collect();
                let clear = raw_clear(*value);
                unsafe {
                    self.context.device.cmd_clear_color_image(
                        buffer,
                        handle,
                        image_layout(*layout),
                        &clear.color,
                        &ranges,
                    )
                };
            }
            Command::ClearDepthStencilImage {
                image,
                layout,
                depth,
                stencil,
                ranges,
            } => {
                let handle = self.scene.image(*image)?;
                for range in ranges {
                    self.ensure_image_layout(buffer, *image, range, image_layout(*layout))?;
                }
                let ranges: Vec<vk::ImageSubresourceRange> =
                    ranges.iter().map(subresource_range).collect();
                let value = vk::ClearDepthStencilValue {
                    depth: *depth,
                    stencil: *stencil,
                };
                unsafe {
                    self.context.device.cmd_clear_depth_stencil_image(
                        buffer,
                        handle,
                        image_layout(*layout),
                        &value,
                        &ranges,
                    )
                };
            }
            Command::FillBuffer {
                buffer: target,
                offset,
                size,
                data,
            } => {
                let handle = self.scene.buffer(*target)?;
                unsafe {
                    self.context
                        .device
                        .cmd_fill_buffer(buffer, handle, *offset, *size, *data)
                };
            }
            Command::UpdateBuffer {
                buffer: target,
                offset,
                data,
            } => {
                let handle = self.scene.buffer(*target)?;
                let mut patched = data.clone();
                self.patcher.patch_bytes(*target, *offset, &mut patched)?;
                unsafe {
                    self.context
                        .device
                        .cmd_update_buffer(buffer, handle, *offset, &patched)
                };
            }
            Command::Barrier {
                dependency_flags,
                memory_barriers,
                buffer_barriers,
                image_barriers,
                sync2,
            } => {
                self.record_barrier(
                    buffer,
                    *dependency_flags,
                    memory_barriers,
                    buffer_barriers,
                    image_barriers,
                    *sync2,
                )?;
                if crate::scan::orders_builds(memory_barriers, buffer_barriers, image_barriers) {
                    let mark = self.scratch_mark;
                    self.scene.scratch_rewind(mark);
                }
            }
            Command::MarkerBegin { .. } | Command::MarkerEnd | Command::InsertLabel { .. } => {}
            Command::ExecuteCommands { command_buffers } => {
                if self.probe.is_some() {
                    for child in command_buffers {
                        if !capture.recordings.contains_key(&child.recording) {
                            self.warnings.push(format!(
                                "recording {recording} executes sub-recording {} which the capture does not contain",
                                child.recording
                            ));
                            continue;
                        }
                        self.record_recording(
                            capture,
                            buffer,
                            child.recording,
                            visited,
                            passes,
                            family,
                            false,
                        )?;
                    }
                    return Ok(());
                }
                let mut children = Vec::with_capacity(command_buffers.len());
                for child in command_buffers {
                    if !capture.recordings.contains_key(&child.recording) {
                        self.warnings.push(format!(
                            "recording {} executes sub-recording {} which the capture does not contain",
                            recording, child.recording
                        ));
                        continue;
                    }
                    children.push(self.record_secondary(
                        capture,
                        child.recording,
                        visited,
                        passes,
                        family,
                    )?);
                }
                if !children.is_empty() {
                    unsafe {
                        self.context.device.cmd_execute_commands(buffer, &children);
                    }
                }
            }
            Command::SetDynamic(state) => {
                self.record_dynamic(buffer, state.clone(), ordinal)?;
            }
            Command::ClearAttachments { attachments, rects } => {
                let attachments: Vec<vk::ClearAttachment> = attachments
                    .iter()
                    .map(|attachment| {
                        vk::ClearAttachment::default()
                            .aspect_mask(vk::ImageAspectFlags::from_raw(attachment.aspect))
                            .color_attachment(attachment.color_attachment)
                            .clear_value(raw_clear(attachment.value))
                    })
                    .collect();
                let rects: Vec<vk::ClearRect> = rects
                    .iter()
                    .map(|rect| vk::ClearRect {
                        rect: self::rect(&rect.rect),
                        base_array_layer: rect.base_array_layer,
                        layer_count: rect.layer_count,
                    })
                    .collect();
                unsafe {
                    self.context
                        .device
                        .cmd_clear_attachments(buffer, &attachments, &rects)
                };
            }
            Command::DrawMeshTasks {
                group_count_x,
                group_count_y,
                group_count_z,
            } => match self.context.optional.draw_mesh_tasks {
                Some(draw) => unsafe {
                    draw(buffer, *group_count_x, *group_count_y, *group_count_z)
                },
                None => {
                    return Err(Error::UnsupportedCommand(
                        "mesh shader draw without VK_EXT_mesh_shader",
                    ));
                }
            },
            Command::DrawMeshTasksNv {
                task_count,
                first_task,
            } => match self.context.optional.draw_mesh_tasks_nv {
                Some(draw) => unsafe { draw(buffer, *task_count, *first_task) },
                None => {
                    return Err(Error::UnsupportedCommand(
                        "mesh shader draw without VK_NV_mesh_shader",
                    ));
                }
            },
            Command::DrawMeshTasksIndirect {
                buffer: indirect,
                offset,
                draw_count,
                stride,
            } => match self.context.optional.draw_mesh_tasks_indirect {
                Some(draw) => {
                    let handle = self.scene.buffer(*indirect)?;
                    unsafe { draw(buffer, handle, *offset, *draw_count, *stride) };
                }
                None => {
                    return Err(Error::UnsupportedCommand(
                        "mesh shader indirect draw without VK_EXT_mesh_shader",
                    ));
                }
            },
            Command::DrawMeshTasksIndirectCount {
                buffer: indirect,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
            } => match self.context.optional.draw_mesh_tasks_indirect_count {
                Some(draw) => {
                    let handle = self.scene.buffer(*indirect)?;
                    let count = self.scene.buffer(*count_buffer)?;
                    unsafe {
                        draw(
                            buffer,
                            handle,
                            *offset,
                            count,
                            *count_offset,
                            *max_draw_count,
                            *stride,
                        );
                    }
                }
                None => {
                    return Err(Error::UnsupportedCommand(
                        "mesh shader indirect count draw without VK_EXT_mesh_shader",
                    ));
                }
            },
            Command::DispatchBase {
                base_x,
                base_y,
                base_z,
                group_count_x,
                group_count_y,
                group_count_z,
            } => unsafe {
                self.context.device.cmd_dispatch_base(
                    buffer,
                    *base_x,
                    *base_y,
                    *base_z,
                    *group_count_x,
                    *group_count_y,
                    *group_count_z,
                )
            },
            Command::TraceRays {
                raygen,
                miss,
                hit,
                callable,
                width,
                height,
                depth,
            } => {
                let raygen = self.stride_region(raygen)?;
                let miss = self.stride_region(miss)?;
                let hit = self.stride_region(hit)?;
                let callable = self.stride_region(callable)?;
                if let Some(pipeline) = self.bound_pipelines.get(&buffer)
                    && !self.scene.ray_tracing_handles.contains_key(pipeline)
                {
                    return Err(Error::MissingShaderGroupHandles(*pipeline));
                }
                unsafe {
                    self.context.ray_tracing.cmd_trace_rays(
                        buffer, &raygen, &miss, &hit, &callable, *width, *height, *depth,
                    )
                };
            }
            Command::TraceRaysIndirect {
                raygen,
                miss,
                hit,
                callable,
                dispatch,
            } => {
                let raygen = self.stride_region(raygen)?;
                let miss = self.stride_region(miss)?;
                let hit = self.stride_region(hit)?;
                let callable = self.stride_region(callable)?;
                if let Some(pipeline) = self.bound_pipelines.get(&buffer)
                    && !self.scene.ray_tracing_handles.contains_key(pipeline)
                {
                    return Err(Error::MissingShaderGroupHandles(*pipeline));
                }
                let address = self.scene.buffer_address(dispatch.buffer)? + dispatch.offset;
                unsafe {
                    self.context
                        .ray_tracing
                        .cmd_trace_rays_indirect(buffer, &raygen, &miss, &hit, &callable, address)
                };
            }
            Command::TraceRaysIndirect2 { dispatch } => {
                if let Some(pipeline) = self.bound_pipelines.get(&buffer)
                    && !self.scene.ray_tracing_handles.contains_key(pipeline)
                {
                    return Err(Error::MissingShaderGroupHandles(*pipeline));
                }
                let trace = self
                    .context
                    .optional
                    .cmd_trace_rays_indirect2
                    .ok_or(Error::MissingExtension("VK_KHR_ray_tracing_maintenance1"))?;
                let address = self.scene.buffer_address(dispatch.buffer)? + dispatch.offset;
                unsafe { trace(buffer, address) };
            }
            Command::BuildAccelerationStructures { builds } => {
                for build in builds {
                    self.build_acceleration_structure(buffer, capture, build)?;
                }
            }
            Command::SetRayTracingPipelineStackSize { size } => {
                let Some(set) = self.context.optional.set_ray_tracing_pipeline_stack_size else {
                    return Err(Error::UnsupportedCommand("ray tracing pipeline stack size"));
                };
                unsafe { set(buffer, *size) };
            }
            Command::WriteAccelerationStructuresProperties {
                structures,
                query_type,
                pool,
                first,
            } => {
                let Some(write) = self
                    .context
                    .optional
                    .write_acceleration_structures_properties
                else {
                    return Err(Error::UnsupportedCommand(
                        "acceleration structure property query",
                    ));
                };
                if let Some(query_pool) = self.scene.query_pool(*pool)? {
                    let handles = structures
                        .iter()
                        .map(|structure| self.scene.acceleration_structure(*structure))
                        .collect::<Result<Vec<_>, _>>()?
                        .into_iter()
                        .map(|structure| structure.handle)
                        .collect::<Vec<_>>();
                    unsafe {
                        write(
                            buffer,
                            handles.len() as u32,
                            handles.as_ptr(),
                            vk::QueryType::from_raw(*query_type as i32),
                            query_pool,
                            *first,
                        )
                    };
                } else {
                    self.skipped_query_commands += 1;
                }
            }
            Command::CopyAccelerationStructure {
                source,
                destination,
                mode,
            } => {
                if *mode == vk::CopyAccelerationStructureModeKHR::COMPACT.as_raw() as u32 {
                    return self.record_compaction(buffer, capture, *source, *destination);
                }
                if *mode != vk::CopyAccelerationStructureModeKHR::CLONE.as_raw() as u32 {
                    return Err(Error::UnsupportedCommand(
                        "acceleration structure serialization copy",
                    ));
                }
                let source = self.scene.acceleration_structure(*source)?.handle;
                let destination = self.scene.acceleration_structure(*destination)?.handle;
                let info = vk::CopyAccelerationStructureInfoKHR::default()
                    .src(source)
                    .dst(destination)
                    .mode(vk::CopyAccelerationStructureModeKHR::CLONE);
                unsafe {
                    self.context
                        .acceleration
                        .cmd_copy_acceleration_structure(buffer, &info)
                };
            }
            Command::ResetQueryPool { pool, first, count } => {
                if let Some(handle) = self.scene.query_pool(*pool)? {
                    unsafe {
                        self.context
                            .device
                            .cmd_reset_query_pool(buffer, handle, *first, *count)
                    };
                } else {
                    self.skipped_query_commands += 1;
                }
            }
            Command::BeginQuery {
                pool,
                query,
                flags,
                index,
            } => {
                if let Some(handle) = self.scene.query_pool(*pool)? {
                    let flags = vk::QueryControlFlags::from_raw(*flags);
                    if *index == 0 {
                        unsafe {
                            self.context
                                .device
                                .cmd_begin_query(buffer, handle, *query, flags)
                        };
                    } else {
                        let Some(begin) = self.context.optional.begin_query_indexed else {
                            return Err(Error::UnsupportedCommand("indexed query begin"));
                        };
                        unsafe { begin(buffer, handle, *query, flags, *index) };
                    }
                    self.open_queries.push((handle, *query));
                } else {
                    self.skipped_query_commands += 1;
                }
            }
            Command::EndQuery { pool, query, index } => {
                if let Some(handle) = self.scene.query_pool(*pool)? {
                    if *index == 0 {
                        unsafe { self.context.device.cmd_end_query(buffer, handle, *query) };
                    } else {
                        let Some(end) = self.context.optional.end_query_indexed else {
                            return Err(Error::UnsupportedCommand("indexed query end"));
                        };
                        unsafe { end(buffer, handle, *query, *index) };
                    }
                    if let Some(position) = self
                        .open_queries
                        .iter()
                        .position(|(candidate, index)| *candidate == handle && *index == *query)
                    {
                        self.open_queries.remove(position);
                    }
                } else {
                    self.skipped_query_commands += 1;
                }
            }
            Command::WriteTimestamp {
                stage,
                pool,
                query,
                sync2,
            } => {
                if let Some(handle) = self.scene.query_pool(*pool)? {
                    if *sync2 {
                        unsafe {
                            self.context.device.cmd_write_timestamp2(
                                buffer,
                                vk::PipelineStageFlags2::from_raw(*stage),
                                handle,
                                *query,
                            )
                        };
                    } else {
                        unsafe {
                            self.context.device.cmd_write_timestamp(
                                buffer,
                                vk::PipelineStageFlags::from_raw(*stage as u32),
                                handle,
                                *query,
                            )
                        };
                    }
                } else {
                    self.skipped_query_commands += 1;
                }
            }
            Command::CopyQueryPoolResults {
                pool,
                first,
                count,
                destination,
                offset,
                stride,
                flags,
            } => {
                self.note_query_result_spans(
                    capture,
                    *pool,
                    *count,
                    *destination,
                    *offset,
                    *stride,
                    *flags,
                );
                if let Some(handle) = self.scene.query_pool(*pool)? {
                    let target = *self
                        .scene
                        .buffers
                        .get(destination)
                        .ok_or(Error::MissingObject(destination.raw()))?;
                    unsafe {
                        self.context.device.cmd_copy_query_pool_results(
                            buffer,
                            handle,
                            *first,
                            *count,
                            target,
                            *offset,
                            *stride,
                            vk::QueryResultFlags::from_raw(*flags),
                        )
                    };
                } else {
                    self.skipped_query_commands += 1;
                }
            }
            Command::SetEvent {
                event,
                dependency,
                sync2,
            } => {
                let handle = self.scene.event(*event)?;
                if *sync2 {
                    let mut unused = Vec::new();
                    let barriers = self.dependency_barriers(
                        &dependency.memory_barriers,
                        &dependency.buffer_barriers,
                        &dependency.image_barriers,
                        &mut unused,
                    )?;
                    let info = barriers.info(dependency.dependency_flags);
                    unsafe {
                        self.context.device.cmd_set_event2(buffer, handle, &info);
                    }
                } else {
                    unsafe {
                        self.context.device.cmd_set_event(
                            buffer,
                            handle,
                            vk::PipelineStageFlags::from_raw(dependency.source_stage as u32),
                        );
                    }
                }
            }
            Command::ResetEvent {
                event,
                stage,
                sync2,
            } => {
                let handle = self.scene.event(*event)?;
                if *sync2 {
                    unsafe {
                        self.context.device.cmd_reset_event2(
                            buffer,
                            handle,
                            vk::PipelineStageFlags2::from_raw(*stage),
                        );
                    }
                } else {
                    unsafe {
                        self.context.device.cmd_reset_event(
                            buffer,
                            handle,
                            vk::PipelineStageFlags::from_raw(*stage as u32),
                        );
                    }
                }
            }
            Command::WaitEvents {
                events,
                dependencies,
                sync2,
            } => {
                let handles: Vec<vk::Event> = events
                    .iter()
                    .map(|event| self.scene.event(*event))
                    .collect::<Result<_, _>>()?;
                if *sync2 {
                    if dependencies.len() != handles.len() {
                        return Err(Error::UnsupportedCommand(
                            "wait events without one dependency per event",
                        ));
                    }
                    let mut updates = Vec::new();
                    let mut sets = Vec::with_capacity(dependencies.len());
                    for dependency in dependencies {
                        sets.push(self.dependency_barriers(
                            &dependency.memory_barriers,
                            &dependency.buffer_barriers,
                            &dependency.image_barriers,
                            &mut updates,
                        )?);
                    }
                    let infos: Vec<vk::DependencyInfo<'_>> = sets
                        .iter()
                        .zip(dependencies)
                        .map(|(barriers, dependency)| barriers.info(dependency.dependency_flags))
                        .collect();
                    unsafe {
                        self.context
                            .device
                            .cmd_wait_events2(buffer, &handles, &infos);
                    }
                    for (image, range, layout) in updates {
                        self.scene.apply_layout(image, &range, layout);
                    }
                } else {
                    let Some(dependency) = dependencies.first() else {
                        return Err(Error::UnsupportedCommand(
                            "wait events without a dependency",
                        ));
                    };
                    let memory: Vec<vk::MemoryBarrier> = dependency
                        .memory_barriers
                        .iter()
                        .map(|barrier| {
                            vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::from_raw(
                                    barrier.source_access as u32,
                                ))
                                .dst_access_mask(vk::AccessFlags::from_raw(
                                    barrier.destination_access as u32,
                                ))
                        })
                        .collect();
                    let mut buffers: Vec<vk::BufferMemoryBarrier> =
                        Vec::with_capacity(dependency.buffer_barriers.len());
                    for barrier in &dependency.buffer_barriers {
                        let Some(id) = barrier.buffer else {
                            return Err(Error::UnsupportedCommand(
                                "wait events barrier without an object",
                            ));
                        };
                        buffers.push(
                            vk::BufferMemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::from_raw(
                                    barrier.source_access as u32,
                                ))
                                .dst_access_mask(vk::AccessFlags::from_raw(
                                    barrier.destination_access as u32,
                                ))
                                .buffer(self.scene.buffer(id)?)
                                .offset(barrier.offset)
                                .size(barrier.size),
                        );
                    }
                    let mut images: Vec<vk::ImageMemoryBarrier> =
                        Vec::with_capacity(dependency.image_barriers.len());
                    let mut updates: Vec<(ObjectId, SubresourceRange, u32)> = Vec::new();
                    for barrier in &dependency.image_barriers {
                        let Some(image) = barrier.image else {
                            return Err(Error::UnsupportedCommand(
                                "wait events barrier without an object",
                            ));
                        };
                        let handle = self.scene.image(image)?;
                        let concurrent = self.scene.sharing_is_concurrent(image);
                        let runs = self
                            .scene
                            .layouts
                            .get(&image)
                            .map(|layouts| {
                                layouts.runs(
                                    barrier.range.aspect,
                                    barrier.range.base_mip_level,
                                    barrier.range.level_count,
                                    barrier.range.base_array_layer,
                                    barrier.range.layer_count,
                                )
                            })
                            .unwrap_or_default();
                        let transitions: Vec<lampas_model::vulkan::LayoutTransition> =
                            if runs.is_empty() {
                                vec![lampas_model::vulkan::LayoutTransition {
                                    range: barrier.range,
                                    from: barrier.old_layout,
                                }]
                            } else {
                                runs.iter()
                                    .map(|run| lampas_model::vulkan::LayoutTransition {
                                        range: run.range,
                                        from: run.layout,
                                    })
                                    .collect()
                            };
                        let transitions =
                            match lampas_model::vulkan::single_aspect_layout(barrier.new_layout) {
                                Some(_) => transitions,
                                None => lampas_model::vulkan::merge_depth_stencil(transitions),
                            };
                        for transition in transitions {
                            images.push(
                                vk::ImageMemoryBarrier::default()
                                    .src_access_mask(vk::AccessFlags::from_raw(
                                        barrier.source_access as u32,
                                    ))
                                    .dst_access_mask(vk::AccessFlags::from_raw(
                                        barrier.destination_access as u32,
                                    ))
                                    .old_layout(image_layout(transition.from))
                                    .new_layout(image_layout(barrier.new_layout))
                                    .src_queue_family_index(if concurrent {
                                        vk::QUEUE_FAMILY_IGNORED
                                    } else {
                                        barrier.source_queue_family
                                    })
                                    .dst_queue_family_index(if concurrent {
                                        vk::QUEUE_FAMILY_IGNORED
                                    } else {
                                        barrier.destination_queue_family
                                    })
                                    .image(handle)
                                    .subresource_range(subresource_range(&transition.range)),
                            );
                            updates.push((image, transition.range, barrier.new_layout));
                        }
                    }
                    unsafe {
                        self.context.device.cmd_wait_events(
                            buffer,
                            &handles,
                            vk::PipelineStageFlags::from_raw(dependency.source_stage as u32),
                            vk::PipelineStageFlags::from_raw(dependency.destination_stage as u32),
                            &memory,
                            &buffers,
                            &images,
                        );
                    }
                    for (image, range, layout) in updates {
                        self.scene.apply_layout(image, &range, layout);
                    }
                }
            }
            Command::ConditionalRenderingBegin {
                buffer: condition,
                offset,
                flags,
            } => {
                let Some(begin) = self.context.optional.begin_conditional_rendering else {
                    return Err(Error::UnsupportedCommand("conditional rendering"));
                };
                let handle = self.scene.buffer(*condition)?;
                let info = vk::ConditionalRenderingBeginInfoEXT::default()
                    .buffer(handle)
                    .offset(*offset)
                    .flags(vk::ConditionalRenderingFlagsEXT::from_raw(*flags));
                unsafe { begin(buffer, &info) };
            }
            Command::ConditionalRenderingEnd => {
                let Some(end) = self.context.optional.end_conditional_rendering else {
                    return Err(Error::UnsupportedCommand("conditional rendering"));
                };
                unsafe { end(buffer) };
            }
        }
        Ok(())
    }

    fn probe_stop(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        passes: &mut Vec<PassState>,
        index: usize,
    ) -> Result<(), Error> {
        if self.suspended.is_some() {
            return Err(Error::SuspendedBoundary);
        }
        let Some(mut state) = self.probe.take() else {
            return Ok(());
        };
        state.done[index] = true;
        let targets = state.slots.stops.get(index).cloned().unwrap_or_default();
        let suspended = std::mem::take(passes);
        for pass in &suspended {
            if let PassState::DynamicRendering { flags, .. } = pass
                && flags.contains(vk::RenderingFlags::SUSPENDING)
            {
                return Err(Error::SuspendedBoundary);
            }
        }
        for pass in suspended.iter().rev() {
            self.end_pass(capture, buffer, pass);
        }
        let result = (|| {
            for target in targets {
                self.probe_target(buffer, &mut state, target)?;
            }
            for pass in &suspended {
                match pass {
                    PassState::RenderPass { begin, subpass, .. } => {
                        self.begin_render_pass(capture, buffer, begin, passes, Some(*subpass))?;
                    }
                    PassState::DynamicRendering { begin, .. } => {
                        self.begin_rendering(buffer, begin, passes, true)?;
                    }
                }
            }
            Ok(())
        })();
        self.probe = Some(state);
        result
    }

    fn end_pass(&mut self, capture: &Capture, buffer: vk::CommandBuffer, pass: &PassState) {
        match pass {
            PassState::RenderPass {
                render_pass_id,
                views,
                ..
            } => {
                unsafe { self.context.device.cmd_end_render_pass(buffer) };
                self.finish_render_pass_layouts(capture, *render_pass_id, views);
            }
            PassState::DynamicRendering { .. } => {
                unsafe { self.context.device.cmd_end_rendering(buffer) };
            }
        }
        self.active_attachments.clear();
        self.in_rendering = false;
    }

    fn probe_target(
        &mut self,
        buffer: vk::CommandBuffer,
        state: &mut ProbeState,
        target: crate::probe::Target,
    ) -> Result<(), Error> {
        let source = target.source;
        let image = self.scene.image(source.image)?;
        let range = SubresourceRange {
            aspect: aspect_flag(source.aspect),
            base_mip_level: source.mip_level,
            level_count: 1,
            base_array_layer: source.array_layer,
            layer_count: 1,
        };
        let (layout, access) = match target.packing {
            Some(lampas_multisample::SamplePacking::Color { .. }) => (
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
                vk::AccessFlags::SHADER_READ,
            ),
            Some(_) => (
                vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
                vk::AccessFlags::SHADER_READ,
            ),
            None => (
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                vk::AccessFlags::TRANSFER_READ,
            ),
        };
        let transitions = self.scene.transitions(source.image, &range, layout)?;
        let mut merged: Vec<(SubresourceRange, vk::ImageLayout)> = Vec::new();
        for transition in lampas_model::vulkan::merge_depth_stencil(transitions) {
            let entry = (transition.range, image_layout(transition.from));
            if merged.contains(&entry) {
                continue;
            }
            merged.push(entry);
        }
        for (range, current) in &merged {
            barrier(
                &self.context.device,
                buffer,
                image,
                *current,
                layout,
                subresource_range(range),
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                access,
            );
            self.scene
                .apply_layout(source.image, range, layout.as_raw() as u32);
        }
        match target.packing {
            None => {
                let copy = vk::BufferImageCopy::default()
                    .buffer_offset(target.offset)
                    .buffer_row_length(0)
                    .buffer_image_height(0)
                    .image_subresource(
                        vk::ImageSubresourceLayers::default()
                            .aspect_mask(vk::ImageAspectFlags::from_raw(aspect_flag(source.aspect)))
                            .mip_level(source.mip_level)
                            .base_array_layer(source.array_layer)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D {
                        x: target.window.offset[0] as i32,
                        y: target.window.offset[1] as i32,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width: target.window.extent[0],
                        height: target.window.extent[1],
                        depth: 1,
                    });
                unsafe {
                    self.context.device.cmd_copy_image_to_buffer(
                        buffer,
                        image,
                        layout,
                        state.buffer.buffer,
                        &[copy],
                    )
                };
            }
            Some(packing) => self.probe_extract(buffer, state, target, packing)?,
        }
        for (range, current) in merged.iter().rev() {
            barrier(
                &self.context.device,
                buffer,
                image,
                layout,
                *current,
                subresource_range(range),
                access,
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
            );
            self.scene
                .apply_layout(source.image, range, current.as_raw() as u32);
        }
        Ok(())
    }

    fn probe_extract(
        &mut self,
        buffer: vk::CommandBuffer,
        state: &mut ProbeState,
        target: crate::probe::Target,
        packing: lampas_multisample::SamplePacking,
    ) -> Result<(), Error> {
        let source = target.source;
        let device = &self.context.device;
        let image = self.scene.image(source.image)?;
        let view = match state.views.get(&source) {
            Some(view) => *view,
            None => {
                let view = check("vkCreateImageView", unsafe {
                    device.create_image_view(
                        &vk::ImageViewCreateInfo::default()
                            .image(image)
                            .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                            .format(vk::Format::from_raw(target.view_format as i32))
                            .subresource_range(
                                vk::ImageSubresourceRange::default()
                                    .aspect_mask(vk::ImageAspectFlags::from_raw(aspect_flag(
                                        source.aspect,
                                    )))
                                    .base_mip_level(source.mip_level)
                                    .level_count(1)
                                    .base_array_layer(source.array_layer)
                                    .layer_count(1),
                            ),
                        None,
                    )
                })?;
                state.views.insert(source, view);
                view
            }
        };
        let set = match state.sets.get(&source) {
            Some(set) => *set,
            None => {
                let extractor = match state.extractor.as_ref() {
                    Some(extractor) => extractor,
                    None => {
                        let extractor = lampas_multisample::Extractor::create(device)
                            .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
                        state.extractor.insert(extractor)
                    }
                };
                let layouts = [extractor.set_layout()];
                let set = check("vkAllocateDescriptorSets", unsafe {
                    device.allocate_descriptor_sets(
                        &vk::DescriptorSetAllocateInfo::default()
                            .descriptor_pool(state.pool)
                            .set_layouts(&layouts),
                    )
                })?[0];
                let mut image_info = vk::DescriptorImageInfo::default();
                let mut buffer_info = vk::DescriptorBufferInfo::default();
                let writes = lampas_multisample::extract_descriptor_writes(
                    set,
                    view,
                    if source.aspect == lampas_image::ImageAspect::Color {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    },
                    state.buffer.buffer,
                    &mut image_info,
                    &mut buffer_info,
                );
                unsafe { device.update_descriptor_sets(&writes, &[]) };
                state.sets.insert(source, set);
                set
            }
        };
        let stride = packing.padded_plane_bytes(1, 1).max(4);
        let extractor = state
            .extractor
            .as_ref()
            .expect("lampas probe extraction allocates its extractor before recording");
        for sample in 0..target.samples {
            extractor.record(
                device,
                buffer,
                set,
                packing,
                [target.window.offset[0], target.window.offset[1]],
                target.window.extent[0],
                target.window.extent[1],
                sample,
                target.offset + u64::from(sample) * stride,
            );
        }
        let write_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::HOST_READ);
        unsafe {
            device.cmd_pipeline_barrier(
                buffer,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[write_barrier],
                &[],
                &[],
            )
        };
        Ok(())
    }

    fn probe_values(&mut self) -> Result<Option<crate::probe::Values>, Error> {
        let Some(mut state) = self.probe.take() else {
            return Ok(None);
        };
        let mut values = crate::probe::Values {
            stops: vec![Vec::new(); state.slots.stops.len()],
        };
        if state.slots.total > 0 {
            let device = &self.context.device;
            let pointer = check("vkMapMemory", unsafe {
                device.map_memory(
                    state.buffer.memory,
                    0,
                    state.slots.total,
                    vk::MemoryMapFlags::empty(),
                )
            })?;
            let data = unsafe {
                std::slice::from_raw_parts(pointer.cast::<u8>(), state.slots.total as usize)
            };
            for (index, targets) in state.slots.stops.iter().enumerate() {
                if !state.done.get(index).copied().unwrap_or(false) {
                    continue;
                }
                let mut readings = Vec::with_capacity(targets.len());
                for target in targets {
                    let stride = match target.packing {
                        Some(packing) => packing.padded_plane_bytes(1, 1).max(4),
                        None => target.slot_bytes(),
                    };
                    let texel = target.window.element_bytes as usize;
                    let mut samples = Vec::with_capacity(target.samples as usize);
                    for sample in 0..target.samples {
                        let start = target.offset + u64::from(sample) * stride;
                        let end = start + texel as u64;
                        if end > state.slots.total {
                            continue;
                        }
                        samples.push(data[start as usize..end as usize].to_vec());
                    }
                    readings.push(crate::probe::Reading {
                        source: target.source,
                        window: target.window,
                        samples,
                    });
                }
                values.stops[index] = readings;
            }
            unsafe { device.unmap_memory(state.buffer.memory) };
        }
        state.release(&self.context.device);
        Ok(Some(values))
    }

    fn begin_render_pass(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        command: &Command,
        passes: &mut Vec<PassState>,
        resumed: Option<u32>,
    ) -> Result<(), Error> {
        let Command::BeginRenderPass {
            framebuffer,
            render_pass,
            render_area,
            subpass_contents,
            clear_values,
            attachments,
            sample_locations,
        } = command
        else {
            unreachable!("render pass begin requires a begin render pass command");
        };
        if !passes.is_empty() {
            return Err(Error::UnsupportedCommand("nested render pass"));
        }
        let framebuffer_handle = *self
            .scene
            .framebuffers
            .get(framebuffer)
            .ok_or(Error::MissingObject(framebuffer.raw()))?;
        let render_pass_object = capture
            .render_pass(*render_pass)
            .ok_or(Error::MissingObject(render_pass.raw()))?;
        let framebuffer_object = capture.framebuffer(*framebuffer);
        let views: Vec<ObjectId> = match framebuffer_object {
            Some(_) if !attachments.is_empty() => attachments.clone(),
            Some(framebuffer) => framebuffer.attachments.clone(),
            None => attachments.clone(),
        };
        for (index, view) in views.iter().enumerate() {
            if let Some(attachment) = render_pass_object.attachments.get(index)
                && let Some((image, range)) = self.view_layout(*view)
            {
                let resuming = resumed.is_some();
                let initial = if resuming {
                    crate::object::probe_initial_layout(render_pass_object, index)
                } else {
                    attachment.initial_layout
                };
                let stencil = attachment.stencil_initial_layout.map(|recorded| {
                    if resuming {
                        crate::object::probe_initial_layout(render_pass_object, index)
                    } else {
                        recorded
                    }
                });
                self.ensure_attachment_layouts(buffer, image, &range, initial, stencil)?;
            }
        }
        let area = rect(render_area);
        let clears: Vec<vk::ClearValue> = clear_values.iter().copied().map(raw_clear).collect();
        let render_pass_handle = match (self.probe.is_some(), resumed) {
            (_, Some(_)) => self.scene.probe_render_pass(*render_pass, true)?,
            (true, None) => self.scene.probe_render_pass(*render_pass, false)?,
            (false, None) => *self
                .scene
                .render_passes
                .get(render_pass)
                .ok_or(Error::MissingObject(render_pass.raw()))?,
        };
        let mut info = vk::RenderPassBeginInfo::default()
            .render_pass(render_pass_handle)
            .framebuffer(framebuffer_handle)
            .render_area(area)
            .clear_values(&clears);
        let attachment_handles: Vec<vk::ImageView> = attachments
            .iter()
            .map(|view| {
                self.scene
                    .views
                    .get(view)
                    .copied()
                    .ok_or(Error::MissingObject(view.raw()))
            })
            .collect::<Result<_, _>>()?;
        let imageless = framebuffer_object.is_some_and(|framebuffer| {
            framebuffer.flags & vk::FramebufferCreateFlags::IMAGELESS.as_raw() != 0
        });
        let mut begin_attachments =
            vk::RenderPassAttachmentBeginInfo::default().attachments(&attachment_handles);
        if imageless {
            info = info.push_next(&mut begin_attachments);
        }
        let mut location_tables: Vec<Vec<vk::SampleLocationEXT>> = sample_locations
            .iter()
            .map(|locations| {
                locations
                    .locations
                    .iter()
                    .map(|location| vk::SampleLocationEXT {
                        x: location.x,
                        y: location.y,
                    })
                    .collect()
            })
            .collect();
        let location_infos: Vec<vk::SampleLocationsInfoEXT> = sample_locations
            .iter()
            .zip(location_tables.iter_mut())
            .map(|(locations, table)| {
                vk::SampleLocationsInfoEXT::default()
                    .sample_locations_per_pixel(vk::SampleCountFlags::from_raw(locations.samples))
                    .sample_location_grid_size(vk::Extent2D {
                        width: locations.grid[0],
                        height: locations.grid[1],
                    })
                    .sample_locations(table)
            })
            .collect();
        let subpass_locations: Vec<vk::SubpassSampleLocationsEXT> = sample_locations
            .iter()
            .zip(location_infos.iter())
            .map(|(locations, info)| {
                vk::SubpassSampleLocationsEXT::default()
                    .subpass_index(locations.subpass)
                    .sample_locations_info(*info)
            })
            .collect();
        let mut begin_locations = if sample_locations.is_empty() {
            None
        } else {
            Some(
                vk::RenderPassSampleLocationsBeginInfoEXT::default()
                    .post_subpass_sample_locations(&subpass_locations),
            )
        };
        if let Some(locations) = begin_locations.as_mut() {
            info = info.push_next(locations);
        }
        unsafe {
            self.context.device.cmd_begin_render_pass(
                buffer,
                &info,
                vk::SubpassContents::from_raw(*subpass_contents as i32),
            )
        };
        passes.push(PassState::RenderPass {
            render_pass: render_pass_handle,
            framebuffer: framebuffer_handle,
            subpass: 0,
            render_pass_id: *render_pass,
            views: views.clone(),
            begin: Box::new(command.clone()),
            subpass_contents: *subpass_contents,
            profile: None,
        });
        self.enter_subpass_layouts(capture, *render_pass, &views, 0);
        if let Some(target) = resumed {
            for subpass in 1..=target {
                unsafe {
                    self.context.device.cmd_next_subpass(
                        buffer,
                        vk::SubpassContents::from_raw(*subpass_contents as i32),
                    )
                };
                self.enter_subpass_layouts(capture, *render_pass, &views, subpass);
            }
            if let Some(PassState::RenderPass { subpass, .. }) = passes.last_mut() {
                *subpass = target;
            }
        }
        self.enter_attachments(&views);
        Ok(())
    }

    fn enter_attachments(&mut self, views: &[ObjectId]) {
        self.active_attachments.clear();
        for view in views {
            if let Some((image, _)) = self.scene.view_range(*view) {
                self.active_attachments.insert(image);
            }
        }
    }

    fn begin_rendering(
        &mut self,
        buffer: vk::CommandBuffer,
        command: &Command,
        passes: &mut Vec<PassState>,
        resumed: bool,
    ) -> Result<(), Error> {
        let Command::BeginRendering {
            flags,
            layer_count,
            area,
            view_mask,
            colors,
            depth,
            stencil,
            shading_rate,
            density_map,
        } = command
        else {
            unreachable!("dynamic rendering begin requires a begin rendering command");
        };
        let force = |attachment: &lampas_model::vulkan::Attachment| {
            let mut attachment = attachment.clone();
            if resumed {
                attachment.load_op = resumable_load(attachment.load_op);
            }
            attachment.store_op = preserved_store(attachment.store_op);
            attachment
        };
        let colors: Vec<lampas_model::vulkan::Attachment> = colors.iter().map(force).collect();
        let depth = depth.as_ref().map(force);
        let stencil = stencil.as_ref().map(force);
        for attachment in colors.iter().chain(depth.iter()).chain(stencil.iter()) {
            self.ensure_rendering_attachment(buffer, attachment)?;
        }
        let rate_layouts: Vec<(ObjectId, u32)> = shading_rate
            .iter()
            .map(|rate| (rate.view, rate.layout))
            .chain(density_map.iter().map(|rate| (rate.view, rate.layout)))
            .collect();
        for (view, layout) in rate_layouts {
            if let Some((image, range)) = self.view_layout(view) {
                self.ensure_image_layout(buffer, image, &range, image_layout(layout))?;
            }
        }
        let views: Vec<ObjectId> = colors
            .iter()
            .chain(depth.iter())
            .chain(stencil.iter())
            .flat_map(|attachment| [Some(attachment.view), attachment.resolve_view])
            .flatten()
            .collect();
        let color_infos: Vec<vk::RenderingAttachmentInfo> = colors
            .iter()
            .map(|attachment| self.rendering_attachment(attachment))
            .collect::<Result<_, _>>()?;
        let depth_info = depth
            .as_ref()
            .map(|attachment| self.rendering_attachment(attachment))
            .transpose()?;
        let stencil_info = stencil
            .as_ref()
            .map(|attachment| self.rendering_attachment(attachment))
            .transpose()?;
        let mut shading_rate_info = shading_rate
            .map(|rate| {
                let view = *self
                    .scene
                    .views
                    .get(&rate.view)
                    .ok_or(Error::MissingObject(rate.view.raw()))?;
                Ok::<_, Error>(
                    vk::RenderingFragmentShadingRateAttachmentInfoKHR::default()
                        .image_view(view)
                        .image_layout(image_layout(rate.layout))
                        .shading_rate_attachment_texel_size(vk::Extent2D {
                            width: rate.texel_size[0],
                            height: rate.texel_size[1],
                        }),
                )
            })
            .transpose()?;
        let mut density_map_info = density_map
            .map(|rate| {
                let view = *self
                    .scene
                    .views
                    .get(&rate.view)
                    .ok_or(Error::MissingObject(rate.view.raw()))?;
                Ok::<_, Error>(
                    vk::RenderingFragmentDensityMapAttachmentInfoEXT::default()
                        .image_view(view)
                        .image_layout(image_layout(rate.layout)),
                )
            })
            .transpose()?;
        let mut info = vk::RenderingInfo::default()
            .flags(vk::RenderingFlags::from_raw(*flags))
            .render_area(rect(area))
            .layer_count(*layer_count)
            .view_mask(*view_mask)
            .color_attachments(&color_infos);
        if let Some(depth) = depth_info.as_ref() {
            info = info.depth_attachment(depth);
        }
        if let Some(stencil) = stencil_info.as_ref() {
            info = info.stencil_attachment(stencil);
        }
        if let Some(rate) = shading_rate_info.as_mut() {
            info = info.push_next(rate);
        }
        if let Some(density) = density_map_info.as_mut() {
            info = info.push_next(density);
        }
        unsafe { self.context.device.cmd_begin_rendering(buffer, &info) };
        self.in_rendering = true;
        passes.push(self.dynamic_pass_state(*flags, *view_mask, command));
        self.enter_attachments(&views);
        Ok(())
    }

    fn dynamic_pass_state(&self, flags: u32, view_mask: u32, command: &Command) -> PassState {
        let Command::BeginRendering {
            colors,
            depth,
            stencil,
            ..
        } = command
        else {
            unreachable!("dynamic pass state requires a begin rendering command");
        };
        let mut formats = Vec::with_capacity(colors.len());
        let mut samples = vk::SampleCountFlags::TYPE_1;
        for attachment in colors {
            formats.push(
                self.scene
                    .view_formats
                    .get(&attachment.view)
                    .copied()
                    .unwrap_or(vk::Format::UNDEFINED),
            );
            samples = samples.max(self.attachment_samples(attachment));
        }
        let depth_format = depth
            .as_ref()
            .and_then(|attachment| self.scene.view_formats.get(&attachment.view).copied())
            .unwrap_or(vk::Format::UNDEFINED);
        let stencil_format = stencil
            .as_ref()
            .and_then(|attachment| self.scene.view_formats.get(&attachment.view).copied())
            .unwrap_or(vk::Format::UNDEFINED);
        PassState::DynamicRendering {
            flags: vk::RenderingFlags::from_raw(flags),
            view_mask,
            colors: formats,
            depth: depth_format,
            stencil: stencil_format,
            samples,
            begin: Box::new(command.clone()),
            profile: None,
        }
    }

    fn attachment_samples(&self, attachment: &Attachment) -> vk::SampleCountFlags {
        self.scene
            .view_images
            .get(&attachment.view)
            .and_then(|image| self.scene.image_samples.get(image))
            .copied()
            .unwrap_or(vk::SampleCountFlags::TYPE_1)
    }

    fn stride_region(
        &self,
        region: &SbtRegion,
    ) -> Result<vk::StridedDeviceAddressRegionKHR, Error> {
        if region.buffer.is_none() {
            return Ok(vk::StridedDeviceAddressRegionKHR {
                device_address: 0,
                stride: 0,
                size: 0,
            });
        }
        Ok(vk::StridedDeviceAddressRegionKHR {
            device_address: self.scene.buffer_address(region.buffer)? + region.offset,
            stride: region.stride,
            size: region.size,
        })
    }

    fn acceleration_structure_kind(
        &self,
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

    fn build_acceleration_structure(
        &mut self,
        buffer: vk::CommandBuffer,
        capture: &Capture,
        build: &AccelerationStructureBuild,
    ) -> Result<(), Error> {
        let destination = self.scene.acceleration_structure(build.destination)?.handle;
        record_acceleration_build(
            &mut self.scene,
            &self.context,
            capture,
            buffer,
            build,
            destination,
        )
    }

    fn execute_acceleration_build(
        &mut self,
        buffer: vk::CommandBuffer,
        capture: &Capture,
        build: &AccelerationStructureBuild,
        destination: vk::AccelerationStructureKHR,
    ) -> Result<(), Error> {
        record_acceleration_build(
            &mut self.scene,
            &self.context,
            capture,
            buffer,
            build,
            destination,
        )
    }

    fn record_dynamic(
        &self,
        buffer: vk::CommandBuffer,
        state: DynamicState,
        ordinal: u32,
    ) -> Result<(), Error> {
        let mut state = state;
        if let Some(variant) = self.variant
            && ordinal >= variant.start
            && ordinal < variant.end
        {
            if variant.kind.suppresses(&state) {
                return Ok(());
            }
            if let Some(rewritten) = variant.kind.rewrites(&state) {
                state = rewritten;
            }
        }
        let device = &self.context.device;
        unsafe {
            match state {
                DynamicState::CullMode(value) => {
                    device.cmd_set_cull_mode(buffer, vk::CullModeFlags::from_raw(value))
                }
                DynamicState::FrontFace(value) => {
                    device.cmd_set_front_face(buffer, vk::FrontFace::from_raw(value as i32))
                }
                DynamicState::PrimitiveTopology(value) => device.cmd_set_primitive_topology(
                    buffer,
                    vk::PrimitiveTopology::from_raw(value as i32),
                ),
                DynamicState::PrimitiveRestartEnable(value) => {
                    device.cmd_set_primitive_restart_enable(buffer, value)
                }
                DynamicState::DepthTestEnable(value) => {
                    device.cmd_set_depth_test_enable(buffer, value)
                }
                DynamicState::DepthWriteEnable(value) => {
                    device.cmd_set_depth_write_enable(buffer, value)
                }
                DynamicState::DepthCompareOp(value) => {
                    device.cmd_set_depth_compare_op(buffer, vk::CompareOp::from_raw(value as i32))
                }
                DynamicState::DepthBoundsTestEnable(value) => {
                    device.cmd_set_depth_bounds_test_enable(buffer, value)
                }
                DynamicState::DepthBias {
                    constant,
                    clamp,
                    slope,
                } => device.cmd_set_depth_bias(buffer, constant, clamp, slope),
                DynamicState::DepthBiasEnable(value) => {
                    device.cmd_set_depth_bias_enable(buffer, value)
                }
                DynamicState::StencilTestEnable(value) => {
                    device.cmd_set_stencil_test_enable(buffer, value)
                }
                DynamicState::StencilOp {
                    faces,
                    fail_op,
                    pass_op,
                    depth_fail_op,
                    compare_op,
                } => device.cmd_set_stencil_op(
                    buffer,
                    vk::StencilFaceFlags::from_raw(faces),
                    vk::StencilOp::from_raw(fail_op as i32),
                    vk::StencilOp::from_raw(pass_op as i32),
                    vk::StencilOp::from_raw(depth_fail_op as i32),
                    vk::CompareOp::from_raw(compare_op as i32),
                ),
                DynamicState::StencilCompareMask { faces, mask } => device
                    .cmd_set_stencil_compare_mask(
                        buffer,
                        vk::StencilFaceFlags::from_raw(faces),
                        mask,
                    ),
                DynamicState::StencilWriteMask { faces, mask } => device
                    .cmd_set_stencil_write_mask(
                        buffer,
                        vk::StencilFaceFlags::from_raw(faces),
                        mask,
                    ),
                DynamicState::StencilReference { faces, reference } => device
                    .cmd_set_stencil_reference(
                        buffer,
                        vk::StencilFaceFlags::from_raw(faces),
                        reference,
                    ),
                DynamicState::RasterizerDiscardEnable(value) => {
                    device.cmd_set_rasterizer_discard_enable(buffer, value)
                }
                DynamicState::BlendConstants(values) => {
                    device.cmd_set_blend_constants(buffer, &values)
                }
                DynamicState::LogicOp(value) => {
                    let Some(set) = self.context.optional.set_logic_op else {
                        return Err(Error::UnsupportedCommand("dynamic logic op"));
                    };
                    set(buffer, vk::LogicOp::from_raw(value as i32))
                }
                DynamicState::LineWidth(value) => device.cmd_set_line_width(buffer, value),
                DynamicState::ColorWriteEnable { enables } => {
                    let Some(set) = self.context.optional.set_color_write_enable else {
                        return Err(Error::UnsupportedCommand("dynamic color write enable"));
                    };
                    let values: Vec<vk::Bool32> = enables
                        .iter()
                        .map(|enable| vk::Bool32::from(*enable != 0))
                        .collect();
                    set(buffer, values.len() as u32, values.as_ptr())
                }
                DynamicState::DepthBounds { min, max } => {
                    device.cmd_set_depth_bounds(buffer, min, max)
                }
                DynamicState::DepthBias2 {
                    constant,
                    clamp,
                    slope,
                    representation,
                    exact,
                } => {
                    let Some(set) = self.context.optional.set_depth_bias2 else {
                        return Err(Error::UnsupportedCommand("dynamic depth bias 2"));
                    };
                    let mut representation_info = vk::DepthBiasRepresentationInfoEXT::default()
                        .depth_bias_representation(vk::DepthBiasRepresentationEXT::from_raw(
                            representation as i32,
                        ))
                        .depth_bias_exact(exact);
                    let info = vk::DepthBiasInfoEXT::default()
                        .depth_bias_constant_factor(constant)
                        .depth_bias_clamp(clamp)
                        .depth_bias_slope_factor(slope)
                        .push_next(&mut representation_info);
                    set(buffer, &info);
                }
                DynamicState::AlphaToCoverageEnable(value) => {
                    let Some(set) = self.context.optional.set_alpha_to_coverage_enable else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic alpha to coverage enable",
                        ));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::ColorBlendEnable { first, masks } => {
                    let Some(set) = self.context.optional.set_color_blend_enable else {
                        return Err(Error::UnsupportedCommand("dynamic color blend enable"));
                    };
                    let enables: Vec<vk::Bool32> = masks
                        .iter()
                        .map(|mask| vk::Bool32::from(*mask != 0))
                        .collect();
                    set(buffer, first, enables.len() as u32, enables.as_ptr());
                }
                DynamicState::ColorBlendEquation { first, equations } => {
                    let Some(set) = self.context.optional.set_color_blend_equation else {
                        return Err(Error::UnsupportedCommand("dynamic color blend equation"));
                    };
                    let values: Vec<vk::ColorBlendEquationEXT> = equations
                        .iter()
                        .map(|equation| {
                            vk::ColorBlendEquationEXT::default()
                                .src_color_blend_factor(vk::BlendFactor::from_raw(
                                    equation.source_color as i32,
                                ))
                                .dst_color_blend_factor(vk::BlendFactor::from_raw(
                                    equation.destination_color as i32,
                                ))
                                .color_blend_op(vk::BlendOp::from_raw(equation.color_op as i32))
                                .src_alpha_blend_factor(vk::BlendFactor::from_raw(
                                    equation.source_alpha as i32,
                                ))
                                .dst_alpha_blend_factor(vk::BlendFactor::from_raw(
                                    equation.destination_alpha as i32,
                                ))
                                .alpha_blend_op(vk::BlendOp::from_raw(equation.alpha_op as i32))
                        })
                        .collect();
                    set(buffer, first, values.len() as u32, values.as_ptr());
                }
                DynamicState::LogicOpEnable(value) => {
                    let Some(set) = self.context.optional.set_logic_op_enable else {
                        return Err(Error::UnsupportedCommand("dynamic logic op enable"));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::PatchControlPoints(value) => {
                    let Some(set) = self.context.optional.set_patch_control_points else {
                        return Err(Error::UnsupportedCommand("dynamic patch control points"));
                    };
                    set(buffer, value);
                }
                DynamicState::TessellationDomainOrigin(value) => {
                    let Some(set) = self.context.optional.set_tessellation_domain_origin else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic tessellation domain origin",
                        ));
                    };
                    set(buffer, vk::TessellationDomainOrigin::from_raw(value as i32));
                }
                DynamicState::DepthClipEnable(value) => {
                    let Some(set) = self.context.optional.set_depth_clip_enable else {
                        return Err(Error::UnsupportedCommand("dynamic depth clip enable"));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::DepthClipNegativeOneToOne(value) => {
                    let Some(set) = self.context.optional.set_depth_clip_negative_one_to_one else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic depth clip negative one to one",
                        ));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::LineStipple { factor, pattern } => {
                    let Some(set) = self.context.optional.set_line_stipple else {
                        return Err(Error::UnsupportedCommand("dynamic line stipple"));
                    };
                    set(buffer, factor, pattern);
                }
                DynamicState::SampleLocations {
                    samples,
                    grid,
                    locations,
                } => {
                    let Some(set) = self.context.optional.set_sample_locations else {
                        return Err(Error::UnsupportedCommand("dynamic sample locations"));
                    };
                    let entries: Vec<vk::SampleLocationEXT> = locations
                        .iter()
                        .map(|location| {
                            vk::SampleLocationEXT::default().x(location.x).y(location.y)
                        })
                        .collect();
                    let info = vk::SampleLocationsInfoEXT::default()
                        .sample_locations_per_pixel(vk::SampleCountFlags::from_raw(samples))
                        .sample_location_grid_size(vk::Extent2D {
                            width: grid[0],
                            height: grid[1],
                        })
                        .sample_locations(&entries);
                    set(buffer, &info);
                }
                DynamicState::RenderingAttachmentLocations(locations) => {
                    let Some(set) = self.context.optional.set_rendering_attachment_locations else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic rendering attachment locations",
                        ));
                    };
                    let info = vk::RenderingAttachmentLocationInfoKHR::default()
                        .color_attachment_locations(locations.as_slice());
                    set(buffer, &info);
                }
                DynamicState::PolygonMode(value) => {
                    let Some(set) = self.context.optional.set_polygon_mode else {
                        return Err(Error::UnsupportedCommand("dynamic polygon mode"));
                    };
                    set(buffer, vk::PolygonMode::from_raw(value as i32));
                }
                DynamicState::RasterizationSamples(value) => {
                    let Some(set) = self.context.optional.set_rasterization_samples else {
                        return Err(Error::UnsupportedCommand("dynamic rasterization samples"));
                    };
                    set(buffer, vk::SampleCountFlags::from_raw(value));
                }
                DynamicState::SampleMask { samples, masks } => {
                    let Some(set) = self.context.optional.set_sample_mask else {
                        return Err(Error::UnsupportedCommand("dynamic sample mask"));
                    };
                    let needed = samples.div_ceil(32).max(1) as usize;
                    if masks.len() != needed {
                        return Err(Error::UnsupportedCommand("dynamic sample mask count"));
                    }
                    set(
                        buffer,
                        vk::SampleCountFlags::from_raw(samples),
                        masks.as_ptr(),
                    );
                }
                DynamicState::ColorWriteMask { first, masks } => {
                    let Some(set) = self.context.optional.set_color_write_mask else {
                        return Err(Error::UnsupportedCommand("dynamic color write mask"));
                    };
                    let flags: Vec<vk::ColorComponentFlags> = masks
                        .iter()
                        .map(|mask| vk::ColorComponentFlags::from_raw(*mask))
                        .collect();
                    set(buffer, first, flags.len() as u32, flags.as_ptr());
                }
                DynamicState::AlphaToOneEnable(value) => {
                    let Some(set) = self.context.optional.set_alpha_to_one_enable else {
                        return Err(Error::UnsupportedCommand("dynamic alpha to one enable"));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::VertexInput {
                    bindings,
                    attributes,
                } => {
                    let Some(set) = self.context.optional.set_vertex_input else {
                        return Err(Error::UnsupportedCommand("dynamic vertex input"));
                    };
                    let binding_values: Vec<vk::VertexInputBindingDescription2EXT> = bindings
                        .iter()
                        .map(|binding| {
                            vk::VertexInputBindingDescription2EXT::default()
                                .binding(binding.binding)
                                .stride(binding.stride)
                                .input_rate(vk::VertexInputRate::from_raw(
                                    binding.input_rate as i32,
                                ))
                                .divisor(binding.divisor)
                        })
                        .collect();
                    let attribute_values: Vec<vk::VertexInputAttributeDescription2EXT> = attributes
                        .iter()
                        .map(|attribute| {
                            vk::VertexInputAttributeDescription2EXT::default()
                                .location(attribute.location)
                                .binding(attribute.binding)
                                .format(vk::Format::from_raw(attribute.format as i32))
                                .offset(attribute.offset)
                        })
                        .collect();
                    set(
                        buffer,
                        binding_values.len() as u32,
                        binding_values.as_ptr(),
                        attribute_values.len() as u32,
                        attribute_values.as_ptr(),
                    );
                }
                DynamicState::ProvokingVertexMode(value) => {
                    let Some(set) = self.context.optional.set_provoking_vertex_mode else {
                        return Err(Error::UnsupportedCommand("dynamic provoking vertex mode"));
                    };
                    set(buffer, vk::ProvokingVertexModeEXT::from_raw(value as i32));
                }
                DynamicState::LineRasterizationMode(value) => {
                    let Some(set) = self.context.optional.set_line_rasterization_mode else {
                        return Err(Error::UnsupportedCommand("dynamic line rasterization mode"));
                    };
                    set(buffer, vk::LineRasterizationModeKHR::from_raw(value as i32));
                }
                DynamicState::LineStippleEnable(value) => {
                    let Some(set) = self.context.optional.set_line_stipple_enable else {
                        return Err(Error::UnsupportedCommand("dynamic line stipple enable"));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::RenderingInputAttachmentIndices {
                    color,
                    depth,
                    stencil,
                } => {
                    let Some(set) = self.context.optional.set_rendering_input_attachment_indices
                    else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic rendering input attachment indices",
                        ));
                    };
                    let mut info = vk::RenderingInputAttachmentIndexInfoKHR::default()
                        .color_attachment_input_indices(color.as_slice());
                    if let Some(depth) = depth.as_ref() {
                        info = info.depth_input_attachment_index(depth);
                    }
                    if let Some(stencil) = stencil.as_ref() {
                        info = info.stencil_input_attachment_index(stencil);
                    }
                    set(buffer, &info);
                }
                DynamicState::DepthClampEnable(value) => {
                    let Some(set) = self.context.optional.set_depth_clamp_enable else {
                        return Err(Error::UnsupportedCommand("dynamic depth clamp enable"));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::RasterizationStream(value) => {
                    let Some(set) = self.context.optional.set_rasterization_stream else {
                        return Err(Error::UnsupportedCommand("dynamic rasterization stream"));
                    };
                    set(buffer, value);
                }
                DynamicState::ConservativeRasterizationMode(value) => {
                    let Some(set) = self.context.optional.set_conservative_rasterization_mode
                    else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic conservative rasterization mode",
                        ));
                    };
                    set(
                        buffer,
                        vk::ConservativeRasterizationModeEXT::from_raw(value as i32),
                    );
                }
                DynamicState::ExtraPrimitiveOverestimationSize(value) => {
                    let Some(set) = self
                        .context
                        .optional
                        .set_extra_primitive_overestimation_size
                    else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic extra primitive overestimation size",
                        ));
                    };
                    set(buffer, value);
                }
                DynamicState::SampleLocationsEnable(value) => {
                    let Some(set) = self.context.optional.set_sample_locations_enable else {
                        return Err(Error::UnsupportedCommand("dynamic sample locations enable"));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::ColorBlendAdvanced { first, states } => {
                    let Some(set) = self.context.optional.set_color_blend_advanced else {
                        return Err(Error::UnsupportedCommand("dynamic color blend advanced"));
                    };
                    let values: Vec<vk::ColorBlendAdvancedEXT> = states
                        .iter()
                        .map(|state| {
                            vk::ColorBlendAdvancedEXT::default()
                                .advanced_blend_op(vk::BlendOp::from_raw(
                                    state.advanced_blend_op as i32,
                                ))
                                .blend_overlap(vk::BlendOverlapEXT::from_raw(
                                    state.blend_overlap as i32,
                                ))
                                .src_premultiplied(state.src_premultiplied)
                                .dst_premultiplied(state.dst_premultiplied)
                                .clamp_results(state.clamp_results)
                        })
                        .collect();
                    set(buffer, first, values.len() as u32, values.as_ptr());
                }
                DynamicState::FragmentShadingRate {
                    extent,
                    combiner_ops,
                } => {
                    let Some(set) = self.context.optional.set_fragment_shading_rate else {
                        return Err(Error::MissingExtension(
                            "VK_KHR_fragment_shading_rate, which the capture sets a fragment shading rate with",
                        ));
                    };
                    let size = vk::Extent2D {
                        width: extent[0],
                        height: extent[1],
                    };
                    let ops = [
                        vk::FragmentShadingRateCombinerOpKHR::from_raw(combiner_ops[0] as i32),
                        vk::FragmentShadingRateCombinerOpKHR::from_raw(combiner_ops[1] as i32),
                    ];
                    set(buffer, &size, &ops);
                }
                DynamicState::DiscardRectangle { first, rectangles } => {
                    let Some(set) = self.context.optional.set_discard_rectangle else {
                        return Err(Error::UnsupportedCommand("dynamic discard rectangle"));
                    };
                    let values: Vec<vk::Rect2D> = rectangles.iter().map(scissor).collect();
                    set(buffer, first, values.len() as u32, values.as_ptr());
                }
                DynamicState::DiscardRectangleEnable(value) => {
                    let Some(set) = self.context.optional.set_discard_rectangle_enable else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic discard rectangle enable",
                        ));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::DiscardRectangleMode(value) => {
                    let Some(set) = self.context.optional.set_discard_rectangle_mode else {
                        return Err(Error::UnsupportedCommand("dynamic discard rectangle mode"));
                    };
                    set(buffer, vk::DiscardRectangleModeEXT::from_raw(value as i32));
                }
                DynamicState::ExclusiveScissor { first, rectangles } => {
                    let Some(set) = self.context.optional.set_exclusive_scissor else {
                        return Err(Error::UnsupportedCommand("dynamic exclusive scissor"));
                    };
                    let values: Vec<vk::Rect2D> = rectangles.iter().map(scissor).collect();
                    set(buffer, first, values.len() as u32, values.as_ptr());
                }
                DynamicState::ExclusiveScissorEnable { first, enables } => {
                    let Some(set) = self.context.optional.set_exclusive_scissor_enable else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic exclusive scissor enable",
                        ));
                    };
                    let values: Vec<vk::Bool32> = enables
                        .iter()
                        .map(|enable| vk::Bool32::from(*enable != 0))
                        .collect();
                    set(buffer, first, values.len() as u32, values.as_ptr());
                }
                DynamicState::ViewportWScaling { first, scalings } => {
                    let Some(set) = self.context.optional.set_viewport_w_scaling else {
                        return Err(Error::UnsupportedCommand("dynamic viewport w scaling"));
                    };
                    let values: Vec<vk::ViewportWScalingNV> = scalings
                        .iter()
                        .map(|scaling| vk::ViewportWScalingNV {
                            xcoeff: scaling.xcoeff,
                            ycoeff: scaling.ycoeff,
                        })
                        .collect();
                    set(buffer, first, values.len() as u32, values.as_ptr());
                }
                DynamicState::ViewportWScalingEnable(value) => {
                    let Some(set) = self.context.optional.set_viewport_w_scaling_enable else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic viewport w scaling enable",
                        ));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::CoarseSampleOrder {
                    order_type,
                    customs,
                } => {
                    let Some(set) = self.context.optional.set_coarse_sample_order else {
                        return Err(Error::UnsupportedCommand("dynamic coarse sample order"));
                    };
                    let locations: Vec<Vec<vk::CoarseSampleLocationNV>> = customs
                        .iter()
                        .map(|custom| {
                            custom
                                .locations
                                .iter()
                                .map(|location| vk::CoarseSampleLocationNV {
                                    pixel_x: location.pixel_x,
                                    pixel_y: location.pixel_y,
                                    sample: location.sample,
                                })
                                .collect()
                        })
                        .collect();
                    let values: Vec<vk::CoarseSampleOrderCustomNV<'_>> = customs
                        .iter()
                        .zip(locations.iter())
                        .map(|(custom, locations)| vk::CoarseSampleOrderCustomNV {
                            shading_rate: vk::ShadingRatePaletteEntryNV::from_raw(
                                custom.shading_rate as i32,
                            ),
                            sample_count: custom.sample_count,
                            sample_location_count: locations.len() as u32,
                            p_sample_locations: locations.as_ptr(),
                            _marker: std::marker::PhantomData,
                        })
                        .collect();
                    set(
                        buffer,
                        vk::CoarseSampleOrderTypeNV::from_raw(order_type as i32),
                        values.len() as u32,
                        values.as_ptr(),
                    );
                }
                DynamicState::CoverageModulationTable(table) => {
                    let Some(set) = self.context.optional.set_coverage_modulation_table else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic coverage modulation table",
                        ));
                    };
                    set(buffer, table.len() as u32, table.as_ptr());
                }
                DynamicState::CoverageModulationMode(value) => {
                    let Some(set) = self.context.optional.set_coverage_modulation_mode else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic coverage modulation mode",
                        ));
                    };
                    set(buffer, vk::CoverageModulationModeNV::from_raw(value as i32));
                }
                DynamicState::CoverageModulationTableEnable(value) => {
                    let Some(set) = self.context.optional.set_coverage_modulation_table_enable
                    else {
                        return Err(Error::UnsupportedCommand(
                            "dynamic coverage modulation table enable",
                        ));
                    };
                    set(buffer, vk::Bool32::from(value));
                }
                DynamicState::CoverageReductionMode(value) => {
                    let Some(set) = self.context.optional.set_coverage_reduction_mode else {
                        return Err(Error::UnsupportedCommand("dynamic coverage reduction mode"));
                    };
                    set(buffer, vk::CoverageReductionModeNV::from_raw(value as i32));
                }
            }
        }
        Ok(())
    }

    fn ensure_descriptor_layouts(
        &mut self,
        capture: &Capture,
        buffer: vk::CommandBuffer,
        sets: &[ObjectId],
    ) -> Result<(), Error> {
        let mut layouts = Vec::new();
        for set in sets {
            let Some(bindings) = capture.descriptor_bindings(*set, self.descriptor_sequence) else {
                continue;
            };
            for binding in bindings {
                if let lampas_model::vulkan::DescriptorContent::Image { view, layout, .. } =
                    &binding.content
                    && let Some((image, range)) = self.view_layout(*view)
                {
                    layouts.push((image, range, *layout));
                }
            }
        }
        for (image, range, layout) in layouts {
            self.ensure_image_layout(buffer, image, &range, image_layout(layout))?;
        }
        Ok(())
    }

    fn ensure_binding_layouts(
        &mut self,
        buffer: vk::CommandBuffer,
        bindings: &[DescriptorBindingContent],
    ) -> Result<(), Error> {
        let mut layouts = Vec::new();
        for binding in bindings {
            if let lampas_model::vulkan::DescriptorContent::Image { view, layout, .. } =
                &binding.content
                && let Some((image, range)) = self.view_layout(*view)
            {
                layouts.push((image, range, *layout));
            }
        }
        for (image, range, layout) in layouts {
            self.ensure_image_layout(buffer, image, &range, image_layout(layout))?;
        }
        Ok(())
    }

    fn ensure_rendering_attachment(
        &mut self,
        buffer: vk::CommandBuffer,
        attachment: &Attachment,
    ) -> Result<(), Error> {
        if let Some((image, range)) = self.view_layout(attachment.view) {
            self.ensure_image_layout(buffer, image, &range, image_layout(attachment.layout))?;
        }
        if let Some(resolve) = attachment.resolve_view
            && let Some((image, range)) = self.view_layout(resolve)
        {
            self.ensure_image_layout(
                buffer,
                image,
                &range,
                if attachment.resolve_layout == 0 {
                    vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
                } else {
                    image_layout(attachment.resolve_layout)
                },
            )?;
        }
        Ok(())
    }

    fn rendering_attachment(
        &self,
        attachment: &Attachment,
    ) -> Result<vk::RenderingAttachmentInfo<'_>, Error> {
        let view = *self
            .scene
            .views
            .get(&attachment.view)
            .ok_or(Error::MissingObject(attachment.view.raw()))?;
        let resolve = match attachment.resolve_view {
            Some(view) => *self
                .scene
                .views
                .get(&view)
                .ok_or(Error::MissingObject(view.raw()))?,
            None => vk::ImageView::null(),
        };
        Ok(vk::RenderingAttachmentInfo::default()
            .image_view(view)
            .image_layout(image_layout(attachment.layout))
            .resolve_image_view(resolve)
            .resolve_image_layout(if attachment.resolve_layout == 0 {
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL
            } else {
                image_layout(attachment.resolve_layout)
            })
            .resolve_mode(vk::ResolveModeFlags::from_raw(attachment.resolve_mode))
            .load_op(vk::AttachmentLoadOp::from_raw(attachment.load_op as i32))
            .store_op(vk::AttachmentStoreOp::from_raw(attachment.store_op as i32))
            .clear_value(raw_clear(attachment.clear)))
    }

    fn view_layout(&self, view: ObjectId) -> Option<(ObjectId, SubresourceRange)> {
        self.scene.view_range(view)
    }

    fn subresource_layout_range(
        layers: &lampas_model::vulkan::SubresourceLayers,
    ) -> SubresourceRange {
        SubresourceRange {
            aspect: layers.aspect,
            base_mip_level: layers.mip_level,
            level_count: 1,
            base_array_layer: layers.base_array_layer,
            layer_count: layers.layer_count,
        }
    }

    fn enter_subpass_layouts(
        &mut self,
        capture: &Capture,
        render_pass: ObjectId,
        views: &[ObjectId],
        subpass: u32,
    ) {
        let Some(pass) = capture.render_pass(render_pass) else {
            return;
        };
        let Some(subpass) = pass.subpasses.get(subpass as usize) else {
            return;
        };
        let references = subpass
            .input
            .iter()
            .chain(subpass.colors.iter())
            .chain(subpass.depth_stencil.iter())
            .chain(subpass.resolves.iter());
        for reference in references {
            if reference.attachment == u32::MAX {
                continue;
            }
            let Some(view) = views.get(reference.attachment as usize) else {
                continue;
            };
            let Some((image, mut range)) = self.scene.view_range(*view) else {
                continue;
            };
            if reference.aspect != 0 {
                range.aspect &= reference.aspect;
            }
            self.scene.set_layout(image, &range, reference.layout);
        }
    }

    fn active_pass_attachment(&self, image: ObjectId) -> bool {
        self.active_attachments.contains(&image)
    }

    fn record_compaction(
        &mut self,
        buffer: vk::CommandBuffer,
        capture: &Capture,
        source: ObjectId,
        destination: ObjectId,
    ) -> Result<(), Error> {
        let Some(build) = self.builds.get(&source).cloned() else {
            return Err(Error::UnsupportedCommand(
                "compacted acceleration structure copy without a captured build",
            ));
        };
        let kind = self.acceleration_structure_kind(capture, source)?;
        let (geometries, counts) = (
            self.scene.build_geometry_infos(&build.geometries)?,
            build.ranges.counts(),
        );
        let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
            .ty(kind)
            .geometries(&geometries);
        let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
        unsafe {
            self.context
                .acceleration
                .get_acceleration_structure_build_sizes(
                    vk::AccelerationStructureBuildTypeKHR::DEVICE,
                    &info,
                    &counts,
                    &mut sizes,
                )
        };
        let temporary = self.scene.temporary_acceleration_structure(
            &self.context,
            kind,
            sizes.acceleration_structure_size.max(1),
        )?;
        self.execute_acceleration_build(buffer, capture, &build, temporary)?;
        let destination = self.scene.acceleration_structure(destination)?.handle;
        let copy = vk::CopyAccelerationStructureInfoKHR::default()
            .src(temporary)
            .dst(destination)
            .mode(vk::CopyAccelerationStructureModeKHR::COMPACT);
        unsafe {
            self.context
                .acceleration
                .cmd_copy_acceleration_structure(buffer, &copy)
        };
        Ok(())
    }

    fn ensure_image_layout(
        &mut self,
        buffer: vk::CommandBuffer,
        image: ObjectId,
        range: &SubresourceRange,
        layout: vk::ImageLayout,
    ) -> Result<(), Error> {
        if self.active_pass_attachment(image) {
            let held = self
                .scene
                .layouts
                .get(&image)
                .map(|layouts| {
                    layouts
                        .runs(
                            range.aspect,
                            range.base_mip_level,
                            range.level_count,
                            range.base_array_layer,
                            range.layer_count,
                        )
                        .iter()
                        .all(|entry| entry.layout == layout.as_raw() as u32)
                })
                .unwrap_or(false);
            if held {
                return Ok(());
            }
            return Err(Error::AttachmentLayout {
                image: image.raw(),
                layout: layout.as_raw() as u32,
            });
        }
        if self.in_rendering {
            let held = self
                .scene
                .layouts
                .get(&image)
                .map(|layouts| {
                    layouts
                        .runs(
                            range.aspect,
                            range.base_mip_level,
                            range.level_count,
                            range.base_array_layer,
                            range.layer_count,
                        )
                        .iter()
                        .all(|entry| entry.layout == layout.as_raw() as u32)
                })
                .unwrap_or(false);
            if held {
                return Ok(());
            }
            return Err(Error::RenderingLayout {
                image: image.raw(),
                layout: layout.as_raw() as u32,
            });
        }
        self.scene
            .ensure_layout(&self.context.device, buffer, image, range, layout)
    }

    fn ensure_attachment_layouts(
        &mut self,
        buffer: vk::CommandBuffer,
        image: ObjectId,
        range: &SubresourceRange,
        color_or_depth: u32,
        stencil: Option<u32>,
    ) -> Result<(), Error> {
        let (stencil_range, depth_range) = match stencil {
            Some(_) => (
                SubresourceRange {
                    aspect: aspect_flag(lampas_image::ImageAspect::Stencil),
                    ..*range
                },
                SubresourceRange {
                    aspect: aspect_flag(lampas_image::ImageAspect::Depth),
                    ..*range
                },
            ),
            None => (*range, *range),
        };
        self.ensure_image_layout(buffer, image, &depth_range, image_layout(color_or_depth))?;
        if let Some(stencil) = stencil {
            self.ensure_image_layout(buffer, image, &stencil_range, image_layout(stencil))?;
        }
        Ok(())
    }

    fn finish_render_pass_layouts(
        &mut self,
        capture: &Capture,
        render_pass: ObjectId,
        views: &[ObjectId],
    ) {
        let Some(render_pass_object) = capture.render_pass(render_pass) else {
            return;
        };
        for (index, view) in views.iter().enumerate() {
            let Some(attachment) = render_pass_object.attachments.get(index) else {
                continue;
            };
            let Some((image, range)) = self.scene.view_range(*view) else {
                continue;
            };
            self.scene.set_render_pass_layout(
                image,
                &range,
                attachment.final_layout,
                attachment.stencil_final_layout,
            );
        }
    }

    fn record_barrier(
        &mut self,
        buffer: vk::CommandBuffer,
        dependency_flags: u32,
        memory_barriers: &[MemoryBarrier],
        buffer_barriers: &[BufferBarrier],
        image_barriers: &[ImageBarrier],
        sync2: bool,
    ) -> Result<(), Error> {
        let mut updates = Vec::new();
        let barriers = self.dependency_barriers(
            memory_barriers,
            buffer_barriers,
            image_barriers,
            &mut updates,
        )?;
        if sync2 {
            let info = barriers.info(dependency_flags);
            unsafe { self.context.device.cmd_pipeline_barrier2(buffer, &info) };
        } else {
            let legacy = barriers.legacy(dependency_flags)?;
            unsafe {
                self.context.device.cmd_pipeline_barrier(
                    buffer,
                    legacy.source,
                    legacy.destination,
                    legacy.flags,
                    &legacy.memory,
                    &legacy.buffers,
                    &legacy.images,
                )
            };
        }
        for (image, range, layout) in updates {
            self.scene.apply_layout(image, &range, layout);
        }
        Ok(())
    }

    fn dependency_barriers(
        &self,
        memory_barriers: &[MemoryBarrier],
        buffer_barriers: &[BufferBarrier],
        image_barriers: &[ImageBarrier],
        updates: &mut Vec<(ObjectId, SubresourceRange, u32)>,
    ) -> Result<DependencyBarriers, Error> {
        let memories: Vec<vk::MemoryBarrier2<'_>> = memory_barriers
            .iter()
            .map(|barrier| {
                vk::MemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.source_stage))
                    .src_access_mask(vk::AccessFlags2::from_raw(barrier.source_access))
                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.destination_stage))
                    .dst_access_mask(vk::AccessFlags2::from_raw(barrier.destination_access))
            })
            .collect();
        let mut buffers: Vec<vk::BufferMemoryBarrier2<'_>> = Vec::new();
        for barrier in buffer_barriers {
            let Some(id) = barrier.buffer else {
                continue;
            };
            let handle = self.scene.buffer(id)?;
            let concurrent = self.scene.sharing_is_concurrent(id);
            buffers.push(
                vk::BufferMemoryBarrier2::default()
                    .src_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.source_stage))
                    .src_access_mask(vk::AccessFlags2::from_raw(barrier.source_access))
                    .dst_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.destination_stage))
                    .dst_access_mask(vk::AccessFlags2::from_raw(barrier.destination_access))
                    .src_queue_family_index(if concurrent {
                        vk::QUEUE_FAMILY_IGNORED
                    } else {
                        barrier.source_queue_family
                    })
                    .dst_queue_family_index(if concurrent {
                        vk::QUEUE_FAMILY_IGNORED
                    } else {
                        barrier.destination_queue_family
                    })
                    .buffer(handle)
                    .offset(barrier.offset)
                    .size(if barrier.size == 0 {
                        vk::WHOLE_SIZE
                    } else {
                        barrier.size
                    }),
            );
        }
        let mut images: Vec<vk::ImageMemoryBarrier2<'_>> = Vec::new();
        for barrier in image_barriers {
            let Some(image) = barrier.image else {
                continue;
            };
            let concurrent = self.scene.sharing_is_concurrent(image);
            let runs = self
                .scene
                .layouts
                .get(&image)
                .map(|layouts| {
                    layouts.runs(
                        barrier.range.aspect,
                        barrier.range.base_mip_level,
                        barrier.range.level_count,
                        barrier.range.base_array_layer,
                        barrier.range.layer_count,
                    )
                })
                .unwrap_or_default();
            let recorded_old = image_layout(barrier.old_layout);
            if runs.is_empty() {
                images.push(self.image_barrier(
                    barrier,
                    &barrier.range,
                    recorded_old,
                    concurrent,
                )?);
                updates.push((image, barrier.range, barrier.new_layout));
                continue;
            }
            let transitions: Vec<lampas_model::vulkan::LayoutTransition> = runs
                .iter()
                .map(|run| lampas_model::vulkan::LayoutTransition {
                    range: run.range,
                    from: run.layout,
                })
                .collect();
            let transitions = match lampas_model::vulkan::single_aspect_layout(barrier.new_layout) {
                Some(_) => transitions,
                None => lampas_model::vulkan::merge_depth_stencil(transitions),
            };
            for transition in transitions {
                images.push(self.image_barrier(
                    barrier,
                    &transition.range,
                    image_layout(transition.from),
                    concurrent,
                )?);
                updates.push((image, transition.range, barrier.new_layout));
            }
        }
        Ok(DependencyBarriers {
            memory: memories,
            buffers,
            images,
        })
    }

    fn image_barrier(
        &self,
        barrier: &ImageBarrier,
        range: &SubresourceRange,
        old_layout: vk::ImageLayout,
        concurrent: bool,
    ) -> Result<vk::ImageMemoryBarrier2<'static>, Error> {
        let image = barrier.image.ok_or(Error::MissingObject(0))?;
        let handle = self.scene.image(image)?;
        Ok(vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.source_stage))
            .src_access_mask(vk::AccessFlags2::from_raw(barrier.source_access))
            .dst_stage_mask(vk::PipelineStageFlags2::from_raw(barrier.destination_stage))
            .dst_access_mask(vk::AccessFlags2::from_raw(barrier.destination_access))
            .old_layout(old_layout)
            .new_layout(image_layout(barrier.new_layout))
            .src_queue_family_index(if concurrent {
                vk::QUEUE_FAMILY_IGNORED
            } else {
                barrier.source_queue_family
            })
            .dst_queue_family_index(if concurrent {
                vk::QUEUE_FAMILY_IGNORED
            } else {
                barrier.destination_queue_family
            })
            .image(handle)
            .subresource_range(subresource_range(range)))
    }

    fn pipeline_layout_of(
        &self,
        capture: &Capture,
        pipeline: ObjectId,
    ) -> Result<vk::PipelineLayout, Error> {
        let entry = capture
            .objects
            .get(pipeline)
            .ok_or(Error::MissingObject(pipeline.raw()))?;
        let layout = match &entry.object {
            lampas_model::vulkan::Object::GraphicsPipeline(pipeline) => pipeline.layout,
            lampas_model::vulkan::Object::ComputePipeline(pipeline) => pipeline.layout,
            lampas_model::vulkan::Object::RayTracingPipeline(pipeline) => pipeline.layout,
            _ => {
                return Err(Error::UnsupportedObject {
                    id: pipeline.raw(),
                    operation: "pipeline layout",
                });
            }
        };
        self.scene
            .pipeline_layouts
            .get(&layout)
            .copied()
            .ok_or(Error::MissingObject(layout.raw()))
    }

    fn apply_host_event(&self, event: &lampas_model::vulkan::HostEvent) -> Result<(), Error> {
        let lampas_model::vulkan::HostEventKind::Event { event: target, set } = &event.kind else {
            return Ok(());
        };
        let handle = self.scene.event(*target)?;
        if *set {
            check("vkSetEvent", unsafe {
                self.context.device.set_event(handle)
            })?;
        } else {
            check("vkResetEvent", unsafe {
                self.context.device.reset_event(handle)
            })?;
        }
        Ok(())
    }

    fn apply_host_op(&self, operation: &HostOp) -> Result<(), Error> {
        match operation {
            HostOp::Event(event) => self.apply_host_event(event),
            HostOp::QueryReset(reset) => self.apply_query_pool_reset(reset),
        }
    }

    fn apply_query_pool_reset(
        &self,
        reset: &lampas_model::vulkan::QueryPoolReset,
    ) -> Result<(), Error> {
        let Some(handle) = self.scene.query_pool(reset.pool)? else {
            return Ok(());
        };
        unsafe {
            self.context
                .device
                .reset_query_pool(handle, reset.first, reset.count)
        };
        Ok(())
    }

    fn execute_prestate(
        &mut self,
        capture: &Capture,
        frame: u32,
        prestate: &[(ObjectId, Vec<AccelerationStructureBuild>)],
    ) -> Result<(), Error> {
        if prestate.is_empty() {
            return Ok(());
        }
        let (queue, family) = self.context.upload_queue(capture, frame)?;
        let Replayer {
            scene,
            context,
            warnings,
            ..
        } = self;
        let recorded = context.one_shot(queue, family, |buffer| {
            for (_, chain) in prestate {
                for build in chain {
                    scene.scratch_release();
                    let destination = scene.acceleration_structure(build.destination)?.handle;
                    record_acceleration_build(scene, context, capture, buffer, build, destination)?;
                    scene.barrier_builds(&context.device, buffer)?;
                }
            }
            Ok::<(), Error>(())
        });
        recorded??;
        warnings.push(format!(
            "rebuilt {} acceleration structure(s) that the capture built before its frame",
            prestate.len()
        ));
        Ok(())
    }

    fn execute(
        &mut self,
        capture: &Capture,
        frame: u32,
        sparse_binds: &[lampas_model::vulkan::SparseBind],
        model: &lampas_frame::Frame,
        profile: bool,
    ) -> Result<(), Error> {
        if profile {
            self.profile = Some(crate::profile::Profiler::new(self.context.timestamp_period));
            self.profile_events = profile_events(model);
        }
        let submissions: Vec<&Submission> = capture
            .frame_ops_for(frame)
            .filter_map(|operation| match operation {
                lampas_frame::FrameOp::Submit(submission) => Some(submission),
                _ => None,
            })
            .collect();
        let mut operations: Vec<crate::schedule::Operation<'_>> = submissions
            .iter()
            .map(|submission| crate::schedule::Operation::Submit(submission))
            .collect();
        operations.extend(
            sparse_binds
                .iter()
                .map(crate::schedule::Operation::SparseBind),
        );
        operations.sort_by_key(crate::schedule::Operation::sequence);
        let plan = crate::schedule::plan(capture, frame, &operations)?;
        let mut before_frame_semaphores: BTreeSet<ObjectId> = BTreeSet::new();
        let mut before_frame_waits = 0usize;
        for waits in &plan.external {
            for (wait, source, _) in waits {
                if *source != crate::schedule::ExternalSource::SignaledBeforeFrame {
                    continue;
                }
                before_frame_waits = before_frame_waits.saturating_add(1);
                before_frame_semaphores.insert(wait.semaphore);
            }
        }
        if before_frame_waits > 0 {
            self.warnings.push(format!(
                "{before_frame_waits} wait(s) on semaphore(s) {} that the capture signals before frame {frame} were treated as satisfied, because replay starts from the content the capture holds for that moment",
                before_frame_semaphores
                    .iter()
                    .map(|semaphore| format!("#{}", semaphore.raw()))
                    .collect::<Vec<_>>()
                    .join(" ")
            ));
        }
        let mut pending_writes: Vec<lampas_model::vulkan::HostWrite> = capture
            .frame_ops_for(frame)
            .filter_map(|operation| match operation {
                lampas_frame::FrameOp::HostWrite(write) => Some(write.clone()),
                _ => None,
            })
            .collect();
        pending_writes.sort_by_key(|write| write.sequence);
        let ordered = if pending_writes.is_empty() {
            plan.order.clone()
        } else {
            if plan.order != (0..operations.len()).collect::<Vec<usize>>() {
                self.warnings.push(
                    "the frame holds host writes to mapped memory, so replay executed its submissions in the order the capture recorded them"
                        .to_owned(),
                );
            }
            (0..operations.len()).collect()
        };
        let mut recorded: Vec<Option<Recorded<'_>>> = Vec::with_capacity(operations.len());
        for operation in &operations {
            let crate::schedule::Operation::Submit(submission) = operation else {
                recorded.push(None);
                continue;
            };
            let count = submission.command_buffers.len() as u32;
            let family = self.family_of(capture, submission.queue)?;
            let pool = self.context.pool(family)?;
            self.descriptor_sequence = submission.descriptor_sequence;
            let pending =
                pending_writes.partition_point(|write| write.sequence < submission.sequence);
            let batch: Vec<lampas_model::vulkan::HostWrite> =
                pending_writes.drain(..pending).collect();
            let staging = if batch.is_empty() {
                None
            } else {
                self.stage_host_writes(&batch)?
            };
            let lead = u32::from(staging.is_some());
            let total = count + lead;
            let buffers = if total == 0 {
                Vec::new()
            } else {
                let allocate = vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(total);
                let buffers = check("vkAllocateCommandBuffers", unsafe {
                    self.context.device.allocate_command_buffers(&allocate)
                })?;
                self.command_buffer_count += buffers.len();
                buffers
            };
            if let Some(index) = staging {
                let copies = &self.host_write_staging[index];
                let begin_info = vk::CommandBufferBeginInfo::default();
                check("vkBeginCommandBuffer", unsafe {
                    self.context
                        .device
                        .begin_command_buffer(buffers[0], &begin_info)
                })?;
                record_host_write_copies(
                    &self.context.device,
                    &mut self.scene,
                    buffers[0],
                    copies,
                    capture,
                )?;
                check("vkEndCommandBuffer", unsafe {
                    self.context.device.end_command_buffer(buffers[0])
                })?;
            }
            for (buffer, recording) in buffers
                .iter()
                .skip(lead as usize)
                .zip(submission.command_buffers.iter())
            {
                self.record_primary(capture, *buffer, recording.recording, family)?;
            }
            if self.suspended.is_some() {
                return Err(Error::UnresumedRendering);
            }
            recorded.push(Some(Recorded {
                submission,
                pool,
                buffers,
                host_writes: staging.is_some(),
            }));
            trace(&format!("recorded {count} command buffers"));
        }
        if let Some(profiler) = self.profile.as_ref() {
            let (queue, family) = self.context.upload_queue(capture, frame)?;
            self.context.one_shot(queue, family, |command_buffer| {
                profiler.reset(&self.context.device, command_buffer);
                Ok::<(), Error>(())
            })??;
        }
        let mut host_ops: Vec<HostOp> = capture
            .frame_ops_for(frame)
            .filter_map(|operation| match operation {
                lampas_frame::FrameOp::HostEvent(event) => Some(HostOp::Event(event.clone())),
                lampas_frame::FrameOp::QueryPoolReset(reset) => Some(HostOp::QueryReset(*reset)),
                _ => None,
            })
            .collect();
        host_ops.sort_by_key(HostOp::sequence);
        let mut pending_host_ops = host_ops.as_slice();
        for index in &ordered {
            let sequence = operations[*index].sequence();
            while let Some((operation, rest)) = pending_host_ops.split_first()
                && operation.sequence() < sequence
            {
                self.apply_host_op(operation)?;
                pending_host_ops = rest;
            }
            while let Some((event, rest)) = self.pending_host_images.split_first()
                && event.sequence < sequence
            {
                let event = event.clone();
                self.pending_host_images = rest.to_vec();
                self.apply_host_image(&event)?;
            }
            match operations[*index] {
                crate::schedule::Operation::Submit(_) => {
                    let item = recorded[*index]
                        .as_ref()
                        .expect("lampas recorded operation matches its submission");
                    if item.host_writes {
                        self.drain_device()?;
                    }
                    self.submit(item, &plan.waits[*index])?;
                }
                crate::schedule::Operation::SparseBind(bind) => {
                    self.bind_sparse(bind, &plan.waits[*index])?;
                }
            }
        }
        for operation in pending_host_ops {
            self.apply_host_op(operation)?;
        }
        for event in std::mem::take(&mut self.pending_host_images) {
            self.apply_host_image(&event)?;
        }
        if !pending_writes.is_empty() {
            let batch = std::mem::take(&mut pending_writes);
            self.apply_trailing_host_writes(capture, frame, &batch)?;
        }
        check("vkDeviceWaitIdle", unsafe {
            self.context.device.device_wait_idle()
        })?;
        for staging in std::mem::take(&mut self.host_write_staging) {
            unsafe {
                self.context.device.destroy_buffer(staging.buffer, None);
                self.context.device.free_memory(staging.memory, None);
            }
        }
        if let Some(profiler) = self.profile.take() {
            self.profile_data = Some(profiler.finish(&self.context.device)?);
        }
        for item in recorded.into_iter().flatten() {
            if !item.buffers.is_empty() {
                unsafe {
                    self.context
                        .device
                        .free_command_buffers(item.pool, &item.buffers);
                }
            }
        }
        for (family, buffer) in std::mem::take(&mut self.secondaries) {
            let pool = self.context.pool(family)?;
            unsafe {
                self.context.device.free_command_buffers(pool, &[buffer]);
            }
        }
        trace("submissions complete");
        Ok(())
    }

    fn stage_host_writes(
        &mut self,
        writes: &[lampas_model::vulkan::HostWrite],
    ) -> Result<Option<usize>, Error> {
        let mut placed: Vec<(usize, u64)> = Vec::with_capacity(writes.len());
        let mut total = 0u64;
        for (index, write) in writes.iter().enumerate() {
            if write.data.is_empty() {
                continue;
            }
            placed.push((index, total));
            total = align_host_write(total.saturating_add(write.data.len() as u64));
        }
        if total == 0 {
            return Ok(None);
        }
        let staging = crate::content::create_staging(&self.context, total)?;
        let pointer = check("vkMapMemory", unsafe {
            self.context
                .device
                .map_memory(staging.memory, 0, total, vk::MemoryMapFlags::empty())
        })?;
        for (index, offset) in &placed {
            let write = &writes[*index];
            let mut data = write.data.clone();
            self.patcher
                .patch_bytes(write.resource, write.offset, &mut data)?;
            let Ok(offset) = usize::try_from(*offset) else {
                continue;
            };
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    pointer.cast::<u8>().add(offset),
                    data.len(),
                );
            }
        }
        unsafe { self.context.device.unmap_memory(staging.memory) };
        let placements = placed
            .into_iter()
            .map(|(index, staged_offset)| HostWritePlacement {
                target: writes[index].resource,
                offset: writes[index].offset,
                staged_offset,
                size: writes[index].data.len() as u64,
            })
            .collect();
        self.host_write_staging.push(HostWriteStaging {
            buffer: staging.buffer,
            memory: staging.memory,
            placements,
        });
        Ok(Some(self.host_write_staging.len() - 1))
    }

    fn apply_trailing_host_writes(
        &mut self,
        capture: &Capture,
        frame: u32,
        writes: &[lampas_model::vulkan::HostWrite],
    ) -> Result<(), Error> {
        let Some(index) = self.stage_host_writes(writes)? else {
            return Ok(());
        };
        self.drain_device()?;
        let (queue, family) = self.context.upload_queue(capture, frame)?;
        let staging = &self.host_write_staging[index];
        let device = &self.context.device;
        let scene = &mut self.scene;
        self.context.one_shot(queue, family, |command_buffer| {
            record_host_write_copies(device, scene, command_buffer, staging, capture)
        })??;
        Ok(())
    }

    fn apply_host_image(
        &mut self,
        event: &lampas_model::vulkan::HostImageEvent,
    ) -> Result<(), Error> {
        self.drain_device()?;
        let (queue, family) = self.host_image_queue;
        crate::hostimage::apply_one(&mut self.scene, &self.context, queue, family, event)?;
        self.drain_device()
    }

    fn drain_device(&self) -> Result<(), Error> {
        check("vkDeviceWaitIdle", unsafe {
            self.context.device.device_wait_idle()
        })
    }

    fn bind_sparse(
        &self,
        bind: &lampas_model::vulkan::SparseBind,
        waits: &[SemaphoreSignal],
    ) -> Result<(), Error> {
        let queue = self.context.queue(bind.queue)?;
        let buffer_binds: Vec<Vec<vk::SparseMemoryBind>> = bind
            .buffers
            .iter()
            .map(|batch| {
                batch
                    .binds
                    .iter()
                    .map(|entry| self.sparse_memory_bind(entry))
                    .collect::<Result<_, _>>()
            })
            .collect::<Result<_, Error>>()?;
        let opaque_binds: Vec<Vec<vk::SparseMemoryBind>> = bind
            .opaque_images
            .iter()
            .map(|batch| {
                batch
                    .binds
                    .iter()
                    .map(|entry| self.sparse_memory_bind(entry))
                    .collect::<Result<_, _>>()
            })
            .collect::<Result<_, Error>>()?;
        let image_binds: Vec<Vec<vk::SparseImageMemoryBind>> = bind
            .images
            .iter()
            .map(|batch| {
                batch
                    .binds
                    .iter()
                    .map(|entry| self.sparse_image_bind(entry))
                    .collect::<Result<_, _>>()
            })
            .collect::<Result<_, Error>>()?;
        let buffer_infos: Vec<vk::SparseBufferMemoryBindInfo<'_>> = bind
            .buffers
            .iter()
            .zip(buffer_binds.iter())
            .map(|(batch, entries)| {
                Ok::<_, Error>(
                    vk::SparseBufferMemoryBindInfo::default()
                        .buffer(self.scene.buffer(batch.resource)?)
                        .binds(entries),
                )
            })
            .collect::<Result<_, _>>()?;
        let opaque_infos: Vec<vk::SparseImageOpaqueMemoryBindInfo<'_>> = bind
            .opaque_images
            .iter()
            .zip(opaque_binds.iter())
            .map(|(batch, entries)| {
                Ok::<_, Error>(
                    vk::SparseImageOpaqueMemoryBindInfo::default()
                        .image(self.scene.image(batch.resource)?)
                        .binds(entries),
                )
            })
            .collect::<Result<_, _>>()?;
        let image_infos: Vec<vk::SparseImageMemoryBindInfo<'_>> = bind
            .images
            .iter()
            .zip(image_binds.iter())
            .map(|(batch, entries)| {
                Ok::<_, Error>(
                    vk::SparseImageMemoryBindInfo::default()
                        .image(self.scene.image(batch.resource)?)
                        .binds(entries),
                )
            })
            .collect::<Result<_, _>>()?;
        let wait_semaphores: Vec<vk::Semaphore> = waits
            .iter()
            .map(|wait| self.sparse_semaphore(wait))
            .collect::<Result<_, _>>()?;
        let signal_semaphores: Vec<vk::Semaphore> = bind
            .signals
            .iter()
            .map(|signal| self.sparse_semaphore(signal))
            .collect::<Result<_, _>>()?;
        let mut info = vk::BindSparseInfo::default()
            .wait_semaphores(&wait_semaphores)
            .buffer_binds(&buffer_infos)
            .image_opaque_binds(&opaque_infos)
            .image_binds(&image_infos)
            .signal_semaphores(&signal_semaphores);
        let wait_values: Vec<u64> = waits.iter().map(|wait| wait.value).collect();
        let signal_values: Vec<u64> = bind.signals.iter().map(|signal| signal.value).collect();
        let timeline = waits
            .iter()
            .chain(bind.signals.iter())
            .any(|signal| self.scene.timeline(signal.semaphore));
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&wait_values)
            .signal_semaphore_values(&signal_values);
        if timeline {
            info = info.push_next(&mut timeline_info);
        }
        check("vkQueueBindSparse", unsafe {
            self.context.device.queue_bind_sparse(
                queue,
                std::slice::from_ref(&info),
                vk::Fence::null(),
            )
        })?;
        trace(&format!(
            "bound sparse memory for sequence {}",
            bind.sequence
        ));
        Ok(())
    }

    fn sparse_memory_bind(
        &self,
        entry: &lampas_model::vulkan::SparseMemoryBind,
    ) -> Result<vk::SparseMemoryBind, Error> {
        Ok(vk::SparseMemoryBind::default()
            .resource_offset(entry.resource_offset)
            .size(entry.size)
            .memory(self.sparse_memory(entry.memory)?)
            .memory_offset(entry.memory_offset))
    }

    fn sparse_image_bind(
        &self,
        entry: &lampas_model::vulkan::SparseImageBind,
    ) -> Result<vk::SparseImageMemoryBind, Error> {
        let subresource = vk::ImageSubresource::default()
            .aspect_mask(vk::ImageAspectFlags::from_raw(entry.aspect))
            .mip_level(entry.mip_level)
            .array_layer(entry.array_layer);
        let flags = if entry.metadata {
            vk::SparseMemoryBindFlags::METADATA
        } else {
            vk::SparseMemoryBindFlags::empty()
        };
        Ok(vk::SparseImageMemoryBind::default()
            .subresource(subresource)
            .offset(vk::Offset3D {
                x: entry.offset[0],
                y: entry.offset[1],
                z: entry.offset[2],
            })
            .extent(vk::Extent3D {
                width: entry.extent[0],
                height: entry.extent[1],
                depth: entry.extent[2],
            })
            .memory(self.sparse_memory(entry.memory)?)
            .memory_offset(entry.memory_offset)
            .flags(flags))
    }

    fn sparse_memory(&self, id: Option<ObjectId>) -> Result<vk::DeviceMemory, Error> {
        match id {
            Some(id) => self.scene.memory(id),
            None => Ok(vk::DeviceMemory::null()),
        }
    }

    fn sparse_semaphore(&self, signal: &SemaphoreSignal) -> Result<vk::Semaphore, Error> {
        self.scene
            .semaphores
            .get(&signal.semaphore)
            .copied()
            .ok_or(Error::MissingObject(signal.semaphore.raw()))
    }

    fn verify_queries(&mut self, capture: &Capture, frame: u32) -> Result<QueryComparison, Error> {
        let mut comparison = QueryComparison::default();
        if self.truncated {
            for result in &capture.query_results {
                if result.frame_index == frame {
                    comparison.not_reproducible += result.count as usize;
                }
            }
            self.warnings.push(
                "the replay stopped at a boundary before the frame finished, so replay did not reproduce the queries the capture read and left them unproven"
                    .to_owned(),
            );
            return Ok(comparison);
        }
        let latest = latest_query_results(capture, frame);
        for result in &capture.query_results {
            if result.frame_index != frame {
                continue;
            }
            let entry = capture
                .objects
                .get(result.pool)
                .ok_or(Error::MissingObject(result.pool.raw()))?;
            let Object::QueryPool(pool) = &entry.object else {
                return Err(Error::MissingObject(result.pool.raw()));
            };
            match self.query_provenance(pool.kind) {
                QueryProvenance::NotReproducible => {
                    for offset in 0..result.count {
                        let query = result.first + offset;
                        if !result.available(query) {
                            continue;
                        }
                        if latest.get(&(result.pool, query)).copied() != Some(result.sequence) {
                            continue;
                        }
                        comparison.not_reproducible += 1;
                    }
                    continue;
                }
                QueryProvenance::Compared => {}
            }
            let Some(handle) = self.scene.query_pool(result.pool)? else {
                comparison.not_reproducible += result.count as usize;
                continue;
            };
            let counters = result.counters.max(1) as usize;
            let slot = counters + 1;
            let stride = slot * 8;
            let mut data = vec![0u64; result.count as usize * slot];
            let read = self.context.device.fp_v1_0().get_query_pool_results;
            let status = unsafe {
                read(
                    self.context.device.handle(),
                    handle,
                    result.first,
                    result.count,
                    data.len() * 8,
                    data.as_mut_ptr().cast(),
                    stride as u64,
                    vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WITH_AVAILABILITY,
                )
            };
            if status != vk::Result::SUCCESS && status != vk::Result::NOT_READY {
                return Err(Error::Vulkan {
                    call: "vkGetQueryPoolResults",
                    source: status,
                });
            }
            let mask = result.mask();
            for offset in 0..result.count {
                let query = result.first + offset;
                if !result.available(query) {
                    comparison.unavailable += 1;
                    continue;
                }
                if latest.get(&(result.pool, query)).copied() != Some(result.sequence) {
                    comparison.superseded += 1;
                    continue;
                }
                let base = offset as usize * slot;
                if data[base + counters] == 0 {
                    comparison.unavailable += 1;
                    continue;
                }
                let mut recorded = None;
                let mut compared = 0u32;
                for counter in 0..counters {
                    let replayed = data[base + counter] & mask;
                    let Some(expected) = result
                        .value(query, counter as u32)
                        .map(|value| value & mask)
                    else {
                        continue;
                    };
                    compared += 1;
                    if replayed != expected {
                        recorded = Some((counter, expected, replayed));
                        break;
                    }
                }
                if compared == 0 {
                    comparison.unavailable += 1;
                    continue;
                }
                match recorded {
                    Some((counter, expected, replayed)) => {
                        comparison.mismatched += 1;
                        self.warnings.push(format!(
                            "query {query} counter {counter} of pool #{} replayed {replayed} but the capture recorded {expected}",
                            result.pool.raw()
                        ));
                    }
                    None => comparison.verified += 1,
                }
            }
        }
        if comparison.not_reproducible > 0 {
            self.warnings.push(format!(
                "{} captured query value(s) belong to timestamp, performance or vendor counter pools, whose readings replay cannot reproduce on another device, so replay reported them without comparing them",
                comparison.not_reproducible
            ));
        }
        Ok(comparison)
    }

    fn query_provenance(&self, kind: lampas_model::vulkan::QueryKind) -> QueryProvenance {
        match kind {
            lampas_model::vulkan::QueryKind::Occlusion
            | lampas_model::vulkan::QueryKind::TransformFeedback
            | lampas_model::vulkan::QueryKind::PipelineStatistics => QueryProvenance::Compared,
            lampas_model::vulkan::QueryKind::Timestamp
            | lampas_model::vulkan::QueryKind::Performance
            | lampas_model::vulkan::QueryKind::Other => QueryProvenance::NotReproducible,
        }
    }

    fn note_query_result_spans(
        &mut self,
        capture: &Capture,
        pool: ObjectId,
        count: u32,
        destination: ObjectId,
        offset: u64,
        stride: u64,
        flags: u32,
    ) {
        let Some(Object::QueryPool(query_pool)) =
            capture.objects.get(pool).map(|entry| &entry.object)
        else {
            return;
        };
        if self.query_provenance(query_pool.kind) == QueryProvenance::Compared {
            return;
        }
        let result = vk::QueryResultFlags::from_raw(flags);
        let element = match result.contains(vk::QueryResultFlags::TYPE_64) {
            true => 8,
            false => 4,
        };
        let counters = u64::from(query_pool.counters().max(1));
        let availability = result.contains(vk::QueryResultFlags::WITH_AVAILABILITY);
        let packed = counters
            .saturating_add(u64::from(availability))
            .saturating_mul(element);
        let stride = match stride {
            0 => packed,
            value => value,
        };
        let spans = self.nondeterministic.entry(destination).or_default();
        for index in 0..u64::from(count) {
            spans.push(crate::patch::Span {
                offset: offset.saturating_add(index.saturating_mul(stride)),
                width: packed,
            });
        }
    }

    fn family_of(&self, capture: &Capture, queue: u32) -> Result<u32, Error> {
        capture
            .queues
            .get(&queue)
            .map(|info| info.family)
            .ok_or(Error::MissingQueue(queue))
    }

    fn submit(&self, item: &Recorded<'_>, waits: &[SemaphoreSignal]) -> Result<(), Error> {
        let submission = item.submission;
        let queue = self.context.queue(submission.queue)?;
        let result = match submission.kind {
            SubmissionKind::Submit2 => {
                let wait_infos: Vec<vk::SemaphoreSubmitInfo<'_>> = waits
                    .iter()
                    .map(|wait| self.semaphore_submit(wait))
                    .collect::<Result<_, _>>()?;
                let signal_infos: Vec<vk::SemaphoreSubmitInfo<'_>> = submission
                    .signals
                    .iter()
                    .map(|signal| self.semaphore_submit(signal))
                    .collect::<Result<_, _>>()?;
                let buffers: Vec<vk::CommandBufferSubmitInfo<'_>> = item
                    .buffers
                    .iter()
                    .map(|buffer| vk::CommandBufferSubmitInfo::default().command_buffer(*buffer))
                    .collect();
                let info = vk::SubmitInfo2::default()
                    .command_buffer_infos(&buffers)
                    .wait_semaphore_infos(&wait_infos)
                    .signal_semaphore_infos(&signal_infos);
                unsafe {
                    self.context
                        .device
                        .queue_submit2(queue, &[info], vk::Fence::null())
                }
            }
            SubmissionKind::Submit => {
                let wait_semaphores: Vec<vk::Semaphore> = waits
                    .iter()
                    .map(|wait| self.semaphore_handle(wait))
                    .collect::<Result<_, _>>()?;
                let signal_semaphores: Vec<vk::Semaphore> = submission
                    .signals
                    .iter()
                    .map(|signal| self.semaphore_handle(signal))
                    .collect::<Result<_, _>>()?;
                let stages: Vec<vk::PipelineStageFlags> = waits
                    .iter()
                    .map(|wait| vk::PipelineStageFlags::from_raw(wait.stage_mask as u32))
                    .collect();
                let wait_values: Vec<u64> = waits.iter().map(|wait| wait.value).collect();
                let signal_values: Vec<u64> = submission
                    .signals
                    .iter()
                    .map(|signal| signal.value)
                    .collect();
                let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default()
                    .wait_semaphore_values(&wait_values)
                    .signal_semaphore_values(&signal_values);
                let mut info = vk::SubmitInfo::default()
                    .command_buffers(&item.buffers)
                    .wait_semaphores(&wait_semaphores)
                    .wait_dst_stage_mask(&stages)
                    .signal_semaphores(&signal_semaphores);
                let timeline = waits
                    .iter()
                    .chain(submission.signals.iter())
                    .any(|signal| self.scene.timeline(signal.semaphore));
                if timeline {
                    info = info.push_next(&mut timeline_info);
                }
                unsafe {
                    self.context
                        .device
                        .queue_submit(queue, &[info], vk::Fence::null())
                }
            }
        };
        if let Err(source) = result {
            return Err(Error::Submission {
                sequence: submission.sequence,
                queue: submission.queue,
                source,
            });
        }
        trace(&format!("submitted {} command buffers", item.buffers.len()));
        Ok(())
    }

    fn semaphore_handle(&self, signal: &SemaphoreSignal) -> Result<vk::Semaphore, Error> {
        self.scene
            .semaphores
            .get(&signal.semaphore)
            .copied()
            .ok_or(Error::MissingObject(signal.semaphore.raw()))
    }

    fn semaphore_submit(
        &self,
        signal: &SemaphoreSignal,
    ) -> Result<vk::SemaphoreSubmitInfo<'static>, Error> {
        let handle = *self
            .scene
            .semaphores
            .get(&signal.semaphore)
            .ok_or(Error::MissingObject(signal.semaphore.raw()))?;
        Ok(vk::SemaphoreSubmitInfo::default()
            .semaphore(handle)
            .value(signal.value)
            .stage_mask(vk::PipelineStageFlags2::from_raw(signal.stage_mask)))
    }

    fn read_buffers(
        &mut self,
        capture: &Capture,
        frame: u32,
        ranges: &[BufferRange],
    ) -> Result<Vec<BufferRead>, Error> {
        let mut offsets = Vec::with_capacity(ranges.len());
        let mut total = 0u64;
        for range in ranges {
            let limit = self
                .scene
                .buffer_sizes
                .get(&range.buffer)
                .copied()
                .ok_or(Error::MissingObject(range.buffer.raw()))?;
            let end = range
                .offset
                .checked_add(range.size)
                .ok_or(Error::BufferRange {
                    id: range.buffer.raw(),
                    offset: range.offset,
                    size: range.size,
                    limit,
                })?;
            if end > limit {
                return Err(Error::BufferRange {
                    id: range.buffer.raw(),
                    offset: range.offset,
                    size: range.size,
                    limit,
                });
            }
            offsets.push(total);
            total = align(total + range.size);
        }
        if total == 0 {
            return Ok(ranges
                .iter()
                .map(|range| BufferRead {
                    buffer: range.buffer,
                    offset: range.offset,
                    data: Vec::new(),
                })
                .collect());
        }
        let staging = create_readback_buffer(&self.context, total)?;
        let device = &self.context.device;
        let (queue, family) = self.context.upload_queue(capture, frame)?;
        unsafe {
            self.context.one_shot(queue, family, |command_buffer| {
                for (range, offset) in ranges.iter().zip(offsets.iter()) {
                    if range.size == 0 {
                        continue;
                    }
                    let source = self.scene.buffer(range.buffer)?;
                    let region = vk::BufferCopy::default()
                        .src_offset(range.offset)
                        .dst_offset(*offset)
                        .size(range.size);
                    device.cmd_copy_buffer(command_buffer, source, staging.buffer, &[region]);
                }
                Ok::<(), Error>(())
            })??;
        }
        let pointer = check("vkMapMemory", unsafe {
            device.map_memory(staging.memory, 0, total, vk::MemoryMapFlags::empty())
        })?;
        let data = unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), total as usize) };
        let reads = ranges
            .iter()
            .zip(offsets.iter())
            .map(|(range, offset)| BufferRead {
                buffer: range.buffer,
                offset: range.offset,
                data: data[*offset as usize..*offset as usize + range.size as usize].to_vec(),
            })
            .collect();
        unsafe {
            device.unmap_memory(staging.memory);
            device.destroy_buffer(staging.buffer, None);
            device.free_memory(staging.memory, None);
        }
        Ok(reads)
    }

    fn read_pixels(
        &mut self,
        capture: &Capture,
        frame: u32,
        probes: &[PixelProbe],
    ) -> Result<Vec<PixelValue>, Error> {
        let mut values = Vec::with_capacity(probes.len());
        for probe in probes {
            let Some(Object::Image(image)) =
                capture.objects.get(probe.image).map(|entry| &entry.object)
            else {
                return Err(Error::UnreadablePixel(probe.image));
            };
            let format = PixelFormat::from_vulkan_code(image.format)
                .ok_or(Error::UnreadablePixel(probe.image))?;
            let layout = format
                .aspect_layout(probe.aspect)
                .ok_or(Error::UnreadablePixel(probe.image))?;
            let extent = lampas_image::mip_extent(image.extent, probe.mip_level);
            let window = layout
                .texel_window(probe.aspect, extent, probe.x, probe.y)
                .ok_or(Error::UnreadablePixel(probe.image))?;
            let total = window.bytes();
            let staging = create_readback_buffer(&self.context, total)?;
            let handle = self.scene.image(probe.image)?;
            let range = SubresourceRange {
                aspect: aspect_flag(probe.aspect),
                base_mip_level: probe.mip_level,
                level_count: 1,
                base_array_layer: probe.array_layer,
                layer_count: 1,
            };
            let transitions = self.scene.transitions(
                probe.image,
                &range,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?;
            let mut merged: Vec<(SubresourceRange, vk::ImageLayout)> = Vec::new();
            for transition in lampas_model::vulkan::merge_depth_stencil(transitions) {
                let entry = (transition.range, image_layout(transition.from));
                if merged.contains(&entry) {
                    continue;
                }
                merged.push(entry);
            }
            let (queue, family) = self.context.upload_queue(capture, frame)?;
            self.context.one_shot(queue, family, |command_buffer| {
                for (range, current) in &merged {
                    barrier(
                        &self.context.device,
                        command_buffer,
                        handle,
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
                            .aspect_mask(vk::ImageAspectFlags::from_raw(aspect_flag(probe.aspect)))
                            .mip_level(probe.mip_level)
                            .base_array_layer(probe.array_layer)
                            .layer_count(1),
                    )
                    .image_offset(vk::Offset3D {
                        x: window.offset[0] as i32,
                        y: window.offset[1] as i32,
                        z: 0,
                    })
                    .image_extent(vk::Extent3D {
                        width: window.extent[0],
                        height: window.extent[1],
                        depth: 1,
                    });
                unsafe {
                    self.context.device.cmd_copy_image_to_buffer(
                        command_buffer,
                        handle,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        staging.buffer,
                        &[copy],
                    );
                }
                Ok::<(), Error>(())
            })??;
            let pointer = check("vkMapMemory", unsafe {
                self.context.device.map_memory(
                    staging.memory,
                    0,
                    total,
                    vk::MemoryMapFlags::empty(),
                )
            })?;
            let bytes = unsafe {
                std::slice::from_raw_parts(pointer.cast::<u8>(), total as usize).to_vec()
            };
            unsafe {
                self.context.device.unmap_memory(staging.memory);
                self.context.device.destroy_buffer(staging.buffer, None);
                self.context.device.free_memory(staging.memory, None);
            }
            values.push(PixelValue {
                probe: *probe,
                window,
                bytes,
            });
        }
        Ok(values)
    }

    fn readback(
        &mut self,
        capture: &Capture,
        frame: u32,
        target: Option<ObjectId>,
    ) -> Result<Readback, Error> {
        let image = match target {
            Some(image) => image,
            None => capture
                .presented_image(frame)
                .ok_or(Error::NoPresentedImage)?,
        };
        let snapshot = capture
            .content_at(frame, image, lampas_model::vulkan::ContentStage::End)
            .ok_or(Error::MissingContent(image))?;
        if !snapshot.is_complete() {
            return Err(Error::IncompleteContent(image));
        }
        let Content::Image {
            format,
            extent,
            layers,
            samples,
            source_samples,
            ..
        } = &snapshot.content
        else {
            return Err(Error::MissingContent(image));
        };
        let replayed_samples = self
            .scene
            .image_samples
            .get(&image)
            .copied()
            .unwrap_or(vk::SampleCountFlags::TYPE_1);
        let multisampled = replayed_samples != vk::SampleCountFlags::TYPE_1 || *source_samples > 1;
        if multisampled {
            if *source_samples > samples.stored_samples() {
                return Err(Error::MultisampledReadback(image));
            }
            return self.readback_multisample(capture, frame, image, format, extent, layers);
        }
        let mut offsets = Vec::with_capacity(layers.len());
        let mut total = 0u64;
        for layer in layers {
            offsets.push(total);
            total = align(total + layer.data.len() as u64);
        }
        let buffer = create_readback_buffer(&self.context, total.max(1))?;
        let handle = self.scene.image(image)?;
        let mut transitions = Vec::new();
        for layer in layers {
            let scope = SubresourceRange {
                aspect: aspect_flag(layer.aspect),
                base_mip_level: layer.mip_level,
                level_count: 1,
                base_array_layer: layer.array_layer,
                layer_count: 1,
            };
            transitions.extend(self.scene.transitions(
                image,
                &scope,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            )?);
        }
        let mut merged: Vec<(SubresourceRange, vk::ImageLayout)> = Vec::new();
        for transition in lampas_model::vulkan::merge_depth_stencil(transitions) {
            let entry = (transition.range, image_layout(transition.from));
            if merged.contains(&entry) {
                continue;
            }
            merged.push(entry);
        }
        let transitions = merged;
        let (queue, family) = self.context.upload_queue(capture, frame)?;
        unsafe {
            self.context.one_shot(queue, family, |command_buffer| {
                for (range, current) in &transitions {
                    barrier(
                        &self.context.device,
                        command_buffer,
                        handle,
                        *current,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        subresource_range(range),
                        vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        vk::AccessFlags::TRANSFER_READ,
                    );
                }
                for (layer, offset) in layers.iter().zip(offsets.iter()) {
                    let layout =
                        format
                            .aspect_layout(layer.aspect)
                            .ok_or(Error::UnreadableFormat {
                                id: image,
                                format: format.name(),
                            })?;
                    let geometry = layout.geometry(*extent, layer.mip_level);
                    let copy = vk::BufferImageCopy::default()
                        .buffer_offset(*offset)
                        .buffer_row_length(0)
                        .buffer_image_height(0)
                        .image_subresource(
                            vk::ImageSubresourceLayers::default()
                                .aspect_mask(vk::ImageAspectFlags::from_raw(aspect_flag(
                                    layer.aspect,
                                )))
                                .mip_level(layer.mip_level)
                                .base_array_layer(layer.array_layer)
                                .layer_count(1),
                        )
                        .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
                        .image_extent(vk::Extent3D {
                            width: geometry.copy_extent[0],
                            height: geometry.copy_extent[1],
                            depth: geometry.copy_extent[2],
                        });
                    self.context.device.cmd_copy_image_to_buffer(
                        command_buffer,
                        handle,
                        vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                        buffer.buffer,
                        &[copy],
                    );
                }
                for (range, current) in transitions.iter().rev() {
                    if *current == vk::ImageLayout::UNDEFINED {
                        continue;
                    }
                    barrier(
                        &self.context.device,
                        command_buffer,
                        handle,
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
        let pointer = check("vkMapMemory", unsafe {
            self.context.device.map_memory(
                buffer.memory,
                0,
                total.max(1),
                vk::MemoryMapFlags::empty(),
            )
        })?;
        let data =
            unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), total as usize).to_vec() };
        unsafe {
            self.context.device.unmap_memory(buffer.memory);
            self.context.device.destroy_buffer(buffer.buffer, None);
            self.context.device.free_memory(buffer.memory, None);
        }
        let first = layers.first().ok_or(Error::MissingContent(image))?;
        let mip = lampas_image::mip_extent(*extent, first.mip_level);
        Ok(Readback {
            image,
            width: mip[0],
            height: mip[1],
            format: *format,
            aspect: first.aspect,
            pixels: data[offsets[0] as usize..offsets[0] as usize + first.data.len()].to_vec(),
        })
    }

    fn verify_resources(
        &mut self,
        capture: &Capture,
        frame: u32,
        unordered: &[lampas_frame::UnorderedSpan],
    ) -> Result<Option<Comparison>, Error> {
        let totals = crate::verify::run(
            &self.scene,
            &self.context,
            capture,
            frame,
            unordered,
            &self.discarded,
            self.patcher.relocated(),
            &self.nondeterministic,
            &self.frame_resources,
        )?;
        if totals.resources == 0
            && totals.unordered.is_empty()
            && totals.uncovered == 0
            && totals.uncaptured == 0
        {
            return Ok(None);
        }
        let proven = totals.differing == 0
            && totals.unreadable == 0
            && totals.unverified == 0
            && totals.uncovered == 0
            && totals.uncaptured == 0
            && totals.unordered.is_empty();
        Ok(Some(Comparison {
            identical: totals.differing == 0 && totals.unreadable == 0,
            proven,
            total_bytes: totals.compared,
            differing_bytes: totals.differing,
            unreadable_bytes: totals.unreadable,
            unverified_bytes: totals.unverified,
            discarded_bytes: totals.discarded,
            relocated_bytes: totals.relocated,
            nondeterministic_bytes: totals.nondeterministic,
            unordered_bytes: totals.unordered_bytes,
            uncovered_resources: totals.uncovered,
            uncovered_bytes: totals.uncovered_bytes,
            uncaptured_resources: totals.uncaptured,
            uncaptured_bytes: totals.uncaptured_bytes,
            end_only_resources: totals.end_only,
            end_only_bytes: totals.end_only_bytes,
            compared_resources: totals.resources,
            differences: totals.differences.clone(),
            max_difference: totals.max_difference,
            first_difference: totals
                .differences
                .first()
                .map(|difference| (difference.resource, difference.first_difference)),
            unordered: totals.unordered.clone(),
        }))
    }

    fn readback_multisample(
        &mut self,
        capture: &Capture,
        frame: u32,
        image: ObjectId,
        format: &PixelFormat,
        extent: &[u32; 3],
        layers: &[lampas_model::vulkan::ContentLayer],
    ) -> Result<Readback, Error> {
        let width = extent[0].max(1);
        let height = extent[1].max(1);
        let mut offsets = Vec::with_capacity(layers.len());
        let mut total = 0u64;
        for layer in layers {
            offsets.push(total);
            total = align(total + layer.data.len() as u64);
        }
        let buffer = create_extraction_buffer(&self.context, total.max(1))?;
        let handle = self.scene.image(image)?;
        let extractor = lampas_multisample::Extractor::create(&self.context.device)
            .map_err(|error| Error::MultisampleRestore(error.to_string()))?;
        let pool_sizes = [
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::SAMPLED_IMAGE,
                descriptor_count: 512,
            },
            vk::DescriptorPoolSize {
                ty: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 512,
            },
        ];
        let create_pool = vk::DescriptorPoolCreateInfo::default()
            .max_sets(512)
            .pool_sizes(&pool_sizes);
        let pool = check("vkCreateDescriptorPool", unsafe {
            self.context
                .device
                .create_descriptor_pool(&create_pool, None)
        })?;
        let mut views: Vec<vk::ImageView> = Vec::new();
        let mut sets: Vec<vk::DescriptorSet> = Vec::new();
        let mut recordable = Vec::new();
        for (index, layer) in layers.iter().enumerate() {
            let Some(packing) = lampas_multisample::SamplePacking::of(*format, layer.aspect) else {
                return Err(Error::UnreadableSample {
                    id: image,
                    format: format.name(),
                    aspect: layer.aspect.name(),
                });
            };
            let aspect_flags = vk::ImageAspectFlags::from_raw(aspect_flag(layer.aspect));
            let view_format = match packing {
                lampas_multisample::SamplePacking::Color { texel_bytes } => {
                    match lampas_multisample::color_view_format(texel_bytes) {
                        Some(bits) => vk::Format::from_raw(bits as i32),
                        None => {
                            return Err(Error::UnreadableSample {
                                id: image,
                                format: format.name(),
                                aspect: layer.aspect.name(),
                            });
                        }
                    }
                }
                _ => vk::Format::from_raw(format.vulkan_code() as i32),
            };
            let view = check("vkCreateImageView", unsafe {
                self.context.device.create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(handle)
                        .view_type(vk::ImageViewType::TYPE_2D_ARRAY)
                        .format(view_format)
                        .subresource_range(
                            vk::ImageSubresourceRange::default()
                                .aspect_mask(aspect_flags)
                                .base_mip_level(layer.mip_level)
                                .level_count(1)
                                .base_array_layer(layer.array_layer)
                                .layer_count(1),
                        ),
                    None,
                )
            })?;
            views.push(view);
            let layouts = [extractor.set_layout()];
            let allocate = vk::DescriptorSetAllocateInfo::default()
                .descriptor_pool(pool)
                .set_layouts(&layouts);
            let set = check("vkAllocateDescriptorSets", unsafe {
                self.context.device.allocate_descriptor_sets(&allocate)
            })?[0];
            sets.push(set);
            recordable.push((index, layer, packing, view, set));
        }
        let mut transitions = Vec::new();
        for layer in layers {
            let scope = SubresourceRange {
                aspect: aspect_flag(layer.aspect),
                base_mip_level: layer.mip_level,
                level_count: 1,
                base_array_layer: layer.array_layer,
                layer_count: 1,
            };
            transitions.extend(self.scene.transitions(
                image,
                &scope,
                vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            )?);
        }
        let mut merged: Vec<(SubresourceRange, vk::ImageLayout)> = Vec::new();
        for transition in lampas_model::vulkan::merge_depth_stencil(transitions) {
            let entry = (transition.range, image_layout(transition.from));
            if merged.contains(&entry) {
                continue;
            }
            merged.push(entry);
        }
        let transitions = merged;
        let (queue, family) = self.context.upload_queue(capture, frame)?;
        let device = &self.context.device;
        let recorded = unsafe {
            self.context.one_shot(queue, family, |command_buffer| {
                for (range, current) in &transitions {
                    let target = if range.aspect == vk::ImageAspectFlags::COLOR.as_raw() {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    };
                    barrier(
                        device,
                        command_buffer,
                        handle,
                        *current,
                        target,
                        subresource_range(range),
                        vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                        vk::AccessFlags::SHADER_READ,
                    );
                }
                for (index, layer, packing, view, set) in &recordable {
                    let mut image_info = vk::DescriptorImageInfo::default();
                    let mut buffer_info = vk::DescriptorBufferInfo::default();
                    let writes = lampas_multisample::extract_descriptor_writes(
                        *set,
                        *view,
                        if layer.aspect == lampas_image::ImageAspect::Color {
                            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                        } else {
                            vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                        },
                        buffer.buffer,
                        &mut image_info,
                        &mut buffer_info,
                    );
                    device.update_descriptor_sets(&writes, &[]);
                    let mip = lampas_image::mip_extent(*extent, layer.mip_level);
                    extractor.record(
                        device,
                        command_buffer,
                        *set,
                        *packing,
                        [0, 0],
                        mip[0].max(1),
                        mip[1].max(1),
                        layer.sample,
                        offsets[*index],
                    );
                    let write_barrier = vk::MemoryBarrier::default()
                        .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                        .dst_access_mask(
                            vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::HOST_READ,
                        );
                    device.cmd_pipeline_barrier(
                        command_buffer,
                        vk::PipelineStageFlags::COMPUTE_SHADER,
                        vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
                        vk::DependencyFlags::empty(),
                        &[write_barrier],
                        &[],
                        &[],
                    );
                }
                for (range, current) in transitions.iter().rev() {
                    if *current == vk::ImageLayout::UNDEFINED {
                        continue;
                    }
                    let source = if range.aspect == vk::ImageAspectFlags::COLOR.as_raw() {
                        vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL
                    } else {
                        vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL
                    };
                    barrier(
                        device,
                        command_buffer,
                        handle,
                        source,
                        *current,
                        subresource_range(range),
                        vk::AccessFlags::SHADER_READ,
                        vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE,
                    );
                }
                Ok::<(), Error>(())
            })?
        };
        for view in views {
            unsafe { device.destroy_image_view(view, None) };
        }
        unsafe { device.destroy_descriptor_pool(pool, None) };
        extractor.destroy(device);
        recorded?;
        let pointer = check("vkMapMemory", unsafe {
            device.map_memory(buffer.memory, 0, total.max(1), vk::MemoryMapFlags::empty())
        })?;
        let data =
            unsafe { std::slice::from_raw_parts(pointer.cast::<u8>(), total as usize).to_vec() };
        unsafe {
            device.unmap_memory(buffer.memory);
            device.destroy_buffer(buffer.buffer, None);
            device.free_memory(buffer.memory, None);
        }
        let first = layers.first().ok_or(Error::MissingContent(image))?;
        Ok(Readback {
            image,
            width,
            height,
            format: *format,
            aspect: first.aspect,
            pixels: data[offsets[0] as usize..offsets[0] as usize + first.data.len()].to_vec(),
        })
    }
}

pub(crate) fn create_extraction_buffer(
    context: &Context,
    size: u64,
) -> Result<ReadbackBuffer, Error> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = check("vkCreateBuffer", unsafe {
        context.device.create_buffer(&info, None)
    })?;
    let requirements = unsafe { context.device.get_buffer_memory_requirements(buffer) };
    let memory_type = context
        .find_memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::empty(),
        )
        .ok_or(Error::MemoryType)?;
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size.max(1))
        .memory_type_index(memory_type);
    let memory = check("vkAllocateMemory", unsafe {
        context.device.allocate_memory(&allocate, None)
    })?;
    check("vkBindBufferMemory", unsafe {
        context.device.bind_buffer_memory(buffer, memory, 0)
    })?;
    Ok(ReadbackBuffer { buffer, memory })
}

enum HostOp {
    Event(lampas_model::vulkan::HostEvent),
    QueryReset(lampas_model::vulkan::QueryPoolReset),
}

impl HostOp {
    fn sequence(&self) -> u64 {
        match self {
            Self::Event(event) => event.sequence,
            Self::QueryReset(reset) => reset.sequence,
        }
    }
}

struct Recorded<'a> {
    submission: &'a Submission,
    pool: vk::CommandPool,
    buffers: Vec<vk::CommandBuffer>,
    host_writes: bool,
}

struct Readback {
    image: ObjectId,
    width: u32,
    height: u32,
    format: PixelFormat,
    aspect: lampas_image::ImageAspect,
    pixels: Vec<u8>,
}

pub(crate) struct ReadbackBuffer {
    pub buffer: vk::Buffer,
    pub memory: vk::DeviceMemory,
}

pub(crate) fn create_readback_buffer(
    context: &Context,
    size: u64,
) -> Result<ReadbackBuffer, Error> {
    let info = vk::BufferCreateInfo::default()
        .size(size)
        .usage(vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::EXCLUSIVE);
    let buffer = check("vkCreateBuffer", unsafe {
        context.device.create_buffer(&info, None)
    })?;
    let requirements = unsafe { context.device.get_buffer_memory_requirements(buffer) };
    let memory_type = context
        .find_memory_type(
            requirements.memory_type_bits,
            vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            vk::MemoryPropertyFlags::empty(),
        )
        .ok_or(Error::MemoryType)?;
    let allocate = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size.max(1))
        .memory_type_index(memory_type);
    let memory = check("vkAllocateMemory", unsafe {
        context.device.allocate_memory(&allocate, None)
    })?;
    check("vkBindBufferMemory", unsafe {
        context.device.bind_buffer_memory(buffer, memory, 0)
    })?;
    Ok(ReadbackBuffer { buffer, memory })
}

fn optional_column(values: impl Iterator<Item = Option<u64>>) -> Result<Option<Vec<u64>>, Error> {
    let collected: Vec<Option<u64>> = values.collect();
    let present = collected.iter().filter(|value| value.is_some()).count();
    match present {
        0 => Ok(None),
        count if count == collected.len() => Ok(Some(
            collected
                .into_iter()
                .map(|value| value.expect("lampas optional columns are uniform"))
                .collect(),
        )),
        _ => Err(Error::UnsupportedCommand(
            "a vertex buffer binding mixed present and absent sizes or strides, which no Vulkan call can express",
        )),
    }
}

fn rect(area: &lampas_model::vulkan::Rect) -> vk::Rect2D {
    vk::Rect2D {
        offset: vk::Offset2D {
            x: area.offset[0],
            y: area.offset[1],
        },
        extent: vk::Extent2D {
            width: area.extent[0],
            height: area.extent[1],
        },
    }
}

fn viewport(viewport: &lampas_model::vulkan::Viewport) -> vk::Viewport {
    vk::Viewport {
        x: viewport.x,
        y: viewport.y,
        width: viewport.width,
        height: viewport.height,
        min_depth: viewport.min_depth,
        max_depth: viewport.max_depth,
    }
}

fn scissor(rect: &lampas_model::vulkan::Rect) -> vk::Rect2D {
    self::rect(rect)
}

fn buffer_image_copy(region: &lampas_model::vulkan::BufferImageCopy) -> vk::BufferImageCopy {
    vk::BufferImageCopy::default()
        .buffer_offset(region.buffer_offset)
        .buffer_row_length(region.buffer_row_length)
        .buffer_image_height(region.buffer_image_height)
        .image_subresource(subresource_layers(&region.image_subresource))
        .image_offset(vk::Offset3D {
            x: region.image_offset[0],
            y: region.image_offset[1],
            z: region.image_offset[2],
        })
        .image_extent(vk::Extent3D {
            width: region.image_extent[0],
            height: region.image_extent[1],
            depth: region.image_extent[2],
        })
}

fn subresource_layers(
    layers: &lampas_model::vulkan::SubresourceLayers,
) -> vk::ImageSubresourceLayers {
    vk::ImageSubresourceLayers::default()
        .aspect_mask(vk::ImageAspectFlags::from_raw(layers.aspect))
        .mip_level(layers.mip_level)
        .base_array_layer(layers.base_array_layer)
        .layer_count(layers.layer_count)
}

fn image_copy(region: &lampas_model::vulkan::ImageCopy) -> vk::ImageCopy {
    vk::ImageCopy {
        src_subresource: subresource_layers(&region.source_subresource),
        src_offset: vk::Offset3D {
            x: region.source_offset[0],
            y: region.source_offset[1],
            z: region.source_offset[2],
        },
        dst_subresource: subresource_layers(&region.destination_subresource),
        dst_offset: vk::Offset3D {
            x: region.destination_offset[0],
            y: region.destination_offset[1],
            z: region.destination_offset[2],
        },
        extent: vk::Extent3D {
            width: region.extent[0],
            height: region.extent[1],
            depth: region.extent[2],
        },
    }
}

fn image_blit(region: &lampas_model::vulkan::ImageBlit) -> vk::ImageBlit {
    vk::ImageBlit {
        src_subresource: subresource_layers(&region.source_subresource),
        src_offsets: [
            vk::Offset3D {
                x: region.source_offsets[0][0],
                y: region.source_offsets[0][1],
                z: region.source_offsets[0][2],
            },
            vk::Offset3D {
                x: region.source_offsets[1][0],
                y: region.source_offsets[1][1],
                z: region.source_offsets[1][2],
            },
        ],
        dst_subresource: subresource_layers(&region.destination_subresource),
        dst_offsets: [
            vk::Offset3D {
                x: region.destination_offsets[0][0],
                y: region.destination_offsets[0][1],
                z: region.destination_offsets[0][2],
            },
            vk::Offset3D {
                x: region.destination_offsets[1][0],
                y: region.destination_offsets[1][1],
                z: region.destination_offsets[1][2],
            },
        ],
    }
}

fn image_resolve(region: &lampas_model::vulkan::ImageResolve) -> vk::ImageResolve {
    vk::ImageResolve {
        src_subresource: subresource_layers(&region.source_subresource),
        src_offset: vk::Offset3D {
            x: region.source_offset[0],
            y: region.source_offset[1],
            z: region.source_offset[2],
        },
        dst_subresource: subresource_layers(&region.destination_subresource),
        dst_offset: vk::Offset3D {
            x: region.destination_offset[0],
            y: region.destination_offset[1],
            z: region.destination_offset[2],
        },
        extent: vk::Extent3D {
            width: region.extent[0],
            height: region.extent[1],
            depth: region.extent[2],
        },
    }
}

pub(crate) fn subresource_range(
    range: &lampas_model::vulkan::SubresourceRange,
) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::from_raw(range.aspect))
        .base_mip_level(range.base_mip_level)
        .level_count(range.level_count)
        .base_array_layer(range.base_array_layer)
        .layer_count(range.layer_count)
}

pub(crate) fn barrier(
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
        .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
        .image(image)
        .subresource_range(range)
        .src_access_mask(source_access)
        .dst_access_mask(destination_access);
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

fn align(value: u64) -> u64 {
    value.div_ceil(16) * 16
}

fn latest_query_results(
    capture: &Capture,
    frame: u32,
) -> std::collections::BTreeMap<(ObjectId, u32), u64> {
    let mut latest: std::collections::BTreeMap<(ObjectId, u32), u64> =
        std::collections::BTreeMap::new();
    for result in &capture.query_results {
        if result.frame_index != frame {
            continue;
        }
        for offset in 0..result.count {
            let query = result.first + offset;
            if !result.available(query) {
                continue;
            }
            let entry = latest.entry((result.pool, query)).or_insert(0);
            if result.sequence >= *entry {
                *entry = result.sequence;
            }
        }
    }
    latest
}

pub(crate) fn trace(message: &str) {
    if std::env::var_os("LAMPAS_REPLAY_TRACE").is_some() {
        eprintln!("trace {message}");
    }
}

fn range_info(range: &BuildRange) -> vk::AccelerationStructureBuildRangeInfoKHR {
    vk::AccelerationStructureBuildRangeInfoKHR::default()
        .primitive_count(range.primitive_count)
        .primitive_offset(range.primitive_offset)
        .first_vertex(range.first_vertex)
        .transform_offset(range.transform_offset)
}

fn record_acceleration_build(
    scene: &mut Scene,
    context: &Context,
    capture: &Capture,
    buffer: vk::CommandBuffer,
    build: &AccelerationStructureBuild,
    destination: vk::AccelerationStructureKHR,
) -> Result<(), Error> {
    let kind = match capture
        .objects
        .get(build.destination)
        .map(|entry| &entry.object)
    {
        Some(Object::AccelerationStructure(structure)) => {
            vk::AccelerationStructureTypeKHR::from_raw(structure.kind as i32)
        }
        _ => return Err(Error::MissingObject(build.destination.raw())),
    };
    let geometries = scene.build_geometry_infos(&build.geometries)?;
    let counts = build.ranges.counts();
    let source = match build.source {
        Some(source) => scene.acceleration_structure(source)?.handle,
        None => vk::AccelerationStructureKHR::null(),
    };
    let mut info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(kind)
        .mode(vk::BuildAccelerationStructureModeKHR::from_raw(
            build.mode as i32,
        ))
        .flags(vk::BuildAccelerationStructureFlagsKHR::from_raw(
            build.flags,
        ))
        .dst_acceleration_structure(destination)
        .geometries(&geometries);
    if source != vk::AccelerationStructureKHR::null() {
        info = info.src_acceleration_structure(source);
    }
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        context.acceleration.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &info,
            &counts,
            &mut sizes,
        )
    };
    let address = scene.scratch_allocate(sizes.build_scratch_size)?;
    info = info.scratch_data(vk::DeviceOrHostAddressKHR {
        device_address: address,
    });
    match &build.ranges {
        BuildRanges::Direct(ranges) => {
            let ranges = ranges.iter().map(range_info).collect::<Vec<_>>();
            let ranges = [ranges.as_slice()];
            unsafe {
                context.acceleration.cmd_build_acceleration_structures(
                    buffer,
                    std::slice::from_ref(&info),
                    &ranges,
                )
            };
        }
        BuildRanges::Indirect {
            indirect,
            max_primitive_counts,
        } => {
            if indirect.geometry_count as usize != build.geometries.len()
                || max_primitive_counts.len() != build.geometries.len()
            {
                return Err(Error::UnsupportedCapture(format!(
                    "acceleration structure #{0} was built indirectly with {1} geometries but the capture carries {2}",
                    build.destination,
                    indirect.geometry_count,
                    build.geometries.len()
                )));
            }
            let addresses = [scene.slice_address(&indirect.address)?];
            let strides = [indirect.stride];
            let counts = [max_primitive_counts.as_slice()];
            unsafe {
                context
                    .acceleration
                    .cmd_build_acceleration_structures_indirect(
                        buffer,
                        std::slice::from_ref(&info),
                        &addresses,
                        &strides,
                        &counts,
                    )
            };
        }
    }
    Ok(())
}

pub(crate) fn build_scratch_size(
    scene: &Scene,
    context: &Context,
    capture: &Capture,
    build: &AccelerationStructureBuild,
) -> Result<u64, Error> {
    let Some(Object::AccelerationStructure(structure)) = capture
        .objects
        .get(build.destination)
        .map(|entry| &entry.object)
    else {
        return Ok(0);
    };
    let geometries = scene.build_geometry_infos(&build.geometries)?;
    let counts = build.ranges.counts();
    let info = vk::AccelerationStructureBuildGeometryInfoKHR::default()
        .ty(vk::AccelerationStructureTypeKHR::from_raw(
            structure.kind as i32,
        ))
        .mode(vk::BuildAccelerationStructureModeKHR::from_raw(
            build.mode as i32,
        ))
        .geometries(&geometries);
    let mut sizes = vk::AccelerationStructureBuildSizesInfoKHR::default();
    unsafe {
        context.acceleration.get_acceleration_structure_build_sizes(
            vk::AccelerationStructureBuildTypeKHR::DEVICE,
            &info,
            &counts,
            &mut sizes,
        )
    };
    Ok(crate::object::scratch_align(
        sizes.build_scratch_size.max(1),
    ))
}

fn scratch_requirement(
    scene: &Scene,
    context: &Context,
    capture: &Capture,
    prestate: &[(ObjectId, Vec<AccelerationStructureBuild>)],
    scan: &crate::scan::FrameScan,
) -> Result<Option<u64>, Error> {
    let mut total = 0u64;
    let mut any = false;
    for (_, chain) in prestate {
        let mut largest = 0u64;
        for build in chain {
            largest = largest.max(build_scratch_size(scene, context, capture, build)?);
            any = true;
        }
        total = total.saturating_add(largest);
    }
    for events in scan.events().values() {
        let mut used = 0u64;
        let mut largest = 0u64;
        for event in events {
            match event {
                crate::scan::BuildEvent::Build(builds) => {
                    for build in builds {
                        let size = build_scratch_size(scene, context, capture, build)?;
                        used = crate::object::scratch_align(used).saturating_add(size);
                        largest = largest.max(used);
                        any = true;
                    }
                }
                crate::scan::BuildEvent::Barrier => used = 0,
            }
        }
        total = total.saturating_add(largest);
    }
    Ok(any.then_some(total))
}

fn collect_builds(
    capture: &Capture,
    scan: &crate::scan::FrameScan,
) -> Result<HashMap<ObjectId, AccelerationStructureBuild>, Error> {
    let mut builds = HashMap::new();
    for chain in capture.acceleration_builds.values() {
        for build in chain {
            builds.insert(build.destination, build.clone());
        }
    }
    for build in scan.builds() {
        builds.insert(build.destination, build.clone());
    }
    Ok(builds)
}

fn acceleration_addresses(capture: &Capture) -> std::collections::BTreeMap<u64, ObjectId> {
    capture
        .objects
        .iter()
        .filter_map(|entry| match &entry.object {
            Object::AccelerationStructure(structure) if structure.device_address != 0 => {
                Some((structure.device_address, entry.id))
            }
            _ => None,
        })
        .collect()
}

fn instance_references(build: &AccelerationStructureBuild, content: Option<&[u8]>) -> Vec<u64> {
    let mut references = Vec::new();
    let Some(data) = content else {
        return references;
    };
    for (index, geometry) in build.geometries.iter().enumerate() {
        let BuildGeometry::Instances { instances, .. } = geometry else {
            continue;
        };
        let Some(range) = build.ranges.range(index) else {
            for position in (instances.offset + 56..(data.len() as u64)).step_by(64) {
                let Ok(position) = usize::try_from(position) else {
                    continue;
                };
                let Some(bytes) = data.get(position..position + 8) else {
                    continue;
                };
                let reference = u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
                if reference != 0 {
                    references.push(reference);
                }
            }
            continue;
        };
        for index in 0..u64::from(range.primitive_count) {
            let position = instances.offset + u64::from(range.primitive_offset) + index * 64 + 56;
            let Ok(position) = usize::try_from(position) else {
                continue;
            };
            let Some(bytes) = data.get(position..position + 8) else {
                continue;
            };
            let reference = u64::from_le_bytes(bytes.try_into().expect("eight bytes"));
            if reference != 0 {
                references.push(reference);
            }
        }
    }
    references
}

fn instance_contents<'a>(
    capture: &'a Capture,
    frame: u32,
    build: &AccelerationStructureBuild,
) -> Option<&'a [u8]> {
    for geometry in &build.geometries {
        let BuildGeometry::Instances { instances, .. } = geometry else {
            continue;
        };
        let snapshot = capture
            .resource_content(frame, instances.buffer)
            .and_then(|content| content.preferred())?;
        let Content::Buffer { data, .. } = &snapshot.content else {
            return None;
        };
        return Some(data.as_slice());
    }
    None
}

fn acceleration_dependencies(
    capture: &Capture,
    scan: &crate::scan::FrameScan,
) -> Result<BTreeMap<ObjectId, BTreeSet<ObjectId>>, Error> {
    let addresses = acceleration_addresses(capture);
    let mut builds: BTreeMap<ObjectId, Vec<AccelerationStructureBuild>> = BTreeMap::new();
    for (structure, chain) in &capture.acceleration_builds {
        builds.insert(*structure, chain.clone());
    }
    for build in scan.builds() {
        builds
            .entry(build.destination)
            .or_default()
            .push(build.clone());
    }
    let mut dependencies: BTreeMap<ObjectId, BTreeSet<ObjectId>> = BTreeMap::new();
    for (structure, chain) in &builds {
        let mut needed = BTreeSet::new();
        for build in chain {
            let content = instance_contents(capture, scan.frame(), build);
            for reference in instance_references(build, content) {
                let Some(id) = addresses.get(&reference).copied() else {
                    return Err(Error::UnsupportedCapture(format!(
                        "an instance in acceleration structure #{structure} refers to device address {reference:#x}, which the capture never recorded for an acceleration structure"
                    )));
                };
                if id != *structure {
                    needed.insert(id);
                }
            }
        }
        dependencies.insert(*structure, needed);
    }
    Ok(dependencies)
}

fn prestate_order(
    capture: &Capture,
    built: &BTreeSet<ObjectId>,
    scan: &crate::scan::FrameScan,
) -> Result<Vec<(ObjectId, Vec<AccelerationStructureBuild>)>, Error> {
    let dependencies = acceleration_dependencies(capture, scan)?;
    let mut reachable: BTreeSet<ObjectId> = BTreeSet::new();
    let mut walking: Vec<ObjectId> = Vec::new();
    for bindings in capture.descriptor_snapshots.values() {
        for binding in bindings {
            let DescriptorContent::AccelerationStructure {
                acceleration_structure,
            } = &binding.content
            else {
                continue;
            };
            if !acceleration_structure.is_none() && reachable.insert(*acceleration_structure) {
                walking.push(*acceleration_structure);
            }
        }
    }
    for structure in built {
        if reachable.insert(*structure) {
            walking.push(*structure);
        }
    }
    while let Some(structure) = walking.pop() {
        let Some(needed) = dependencies.get(&structure) else {
            continue;
        };
        for id in needed {
            if reachable.insert(*id) {
                walking.push(*id);
            }
        }
    }
    let mut restore: BTreeMap<ObjectId, Vec<AccelerationStructureBuild>> = BTreeMap::new();
    for (structure, chain) in &capture.acceleration_builds {
        if built.contains(structure)
            || chain.is_empty()
            || capture.objects.get(*structure).is_none()
            || !reachable.contains(structure)
        {
            continue;
        }
        restore.insert(*structure, chain.clone());
    }
    for (structure, needed) in &dependencies {
        if !restore.contains_key(structure) {
            continue;
        }
        for id in needed {
            if restore.contains_key(id) {
                continue;
            }
            let rebuilt = if built.contains(id) {
                "the frame rebuilds it"
            } else {
                "the frame never uses it"
            };
            return Err(Error::UnsupportedCapture(format!(
                "acceleration structure #{structure} was built before the captured frame from #{id}, and {rebuilt}, so replay cannot restore the earlier content"
            )));
        }
    }
    let mut order: Vec<(ObjectId, Vec<AccelerationStructureBuild>)> = Vec::new();
    let mut placed: BTreeSet<ObjectId> = BTreeSet::new();
    let mut ready: BTreeSet<ObjectId> = restore
        .keys()
        .copied()
        .filter(|structure| dependencies.get(structure).is_none_or(BTreeSet::is_empty))
        .collect();
    while let Some(structure) = ready.pop_first() {
        placed.insert(structure);
        let Some(chain) = restore.get(&structure).cloned() else {
            continue;
        };
        order.push((structure, chain));
        for (candidate, needed) in &dependencies {
            if placed.contains(candidate) || !needed.is_subset(&placed) {
                continue;
            }
            if restore.contains_key(candidate) {
                ready.insert(*candidate);
            }
        }
    }
    if order.len() != restore.len() {
        return Err(Error::UnsupportedCapture(
            "the pre-frame acceleration structure instances refer to each other in a cycle"
                .to_owned(),
        ));
    }
    Ok(order)
}

fn verify_acceleration_structures(
    capture: &Capture,
    scan: &crate::scan::FrameScan,
) -> Result<(), Error> {
    if scan.empty() {
        return Ok(());
    }
    let built = scan.built();
    let prestate: BTreeSet<ObjectId> = prestate_order(capture, &built, scan)?
        .into_iter()
        .map(|(structure, _)| structure)
        .collect();
    let available: BTreeSet<ObjectId> = built.union(&prestate).copied().collect();
    for bindings in capture.descriptor_snapshots.values() {
        for binding in bindings {
            let DescriptorContent::AccelerationStructure {
                acceleration_structure,
            } = &binding.content
            else {
                continue;
            };
            if acceleration_structure.is_none() || available.contains(acceleration_structure) {
                continue;
            }
            return Err(Error::UnsupportedCapture(format!(
                "descriptor set binding {} uses acceleration structure #{acceleration_structure}, which the capture never built inside its frame or before it",
                binding.binding
            )));
        }
    }
    let addresses = acceleration_addresses(capture);
    for build in scan.builds() {
        let content = instance_contents(capture, scan.frame(), build);
        for reference in instance_references(build, content) {
            let Some(id) = addresses.get(&reference).copied() else {
                return Err(Error::UnsupportedCapture(format!(
                    "an instance in acceleration structure #{} refers to device address {reference:#x}, which the capture never recorded for an acceleration structure",
                    build.destination
                )));
            };
            if available.contains(&id) {
                continue;
            }
            return Err(Error::UnsupportedCapture(format!(
                "an instance in acceleration structure #{} refers to acceleration structure #{id}, which the capture never built inside its frame or before it",
                build.destination
            )));
        }
    }
    Ok(())
}

fn same_rendering_instance(a: &Command, b: &Command) -> bool {
    let (
        Command::BeginRendering {
            layer_count: a_layers,
            area: a_area,
            view_mask: a_views,
            colors: a_colors,
            depth: a_depth,
            stencil: a_stencil,
            shading_rate: a_rate,
            density_map: a_density,
            ..
        },
        Command::BeginRendering {
            layer_count: b_layers,
            area: b_area,
            view_mask: b_views,
            colors: b_colors,
            depth: b_depth,
            stencil: b_stencil,
            shading_rate: b_rate,
            density_map: b_density,
            ..
        },
    ) = (a, b)
    else {
        return false;
    };
    *a_layers == *b_layers
        && a_area.offset == b_area.offset
        && a_area.extent == b_area.extent
        && *a_views == *b_views
        && a_colors.len() == b_colors.len()
        && a_colors
            .iter()
            .zip(b_colors.iter())
            .all(|(left, right)| same_attachment(left, right))
        && a_depth.is_some() == b_depth.is_some()
        && a_stencil.is_some() == b_stencil.is_some()
        && a_depth
            .as_ref()
            .zip(b_depth.as_ref())
            .is_none_or(|(left, right)| same_attachment(left, right))
        && a_stencil
            .as_ref()
            .zip(b_stencil.as_ref())
            .is_none_or(|(left, right)| same_attachment(left, right))
        && a_rate.map(|rate| (rate.view, rate.layout, rate.texel_size))
            == b_rate.map(|rate| (rate.view, rate.layout, rate.texel_size))
        && a_density.map(|rate| (rate.view, rate.layout))
            == b_density.map(|rate| (rate.view, rate.layout))
}

fn same_attachment(a: &Attachment, b: &Attachment) -> bool {
    a.view == b.view
        && a.resolve_view == b.resolve_view
        && a.resolve_mode == b.resolve_mode
        && a.resolve_layout == b.resolve_layout
        && a.layout == b.layout
        && a.load_op == b.load_op
        && a.store_op == b.store_op
}
