use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};
use lampas_image::ClearValue;

use crate::codec::{
    get_bytes, get_clear, get_ints, get_option_u64, get_uints, get_vec, put_bytes, put_clear,
    put_ints, put_option_u64, put_uints, put_vec,
};
use crate::error::{Error, Result};
use crate::vulkan::state::{DynamicState, SampleLocation};
use crate::vulkan::submit::Recording;

pub const RENDERING_SUSPENDING: u32 = 0x0000_0002;

pub const RENDERING_RESUMING: u32 = 0x0000_0004;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ClearAttachment {
    pub aspect: u32,
    pub color_attachment: u32,
    pub value: ClearValue,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ClearRect {
    pub rect: Rect,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rect {
    pub offset: [i32; 2],
    pub extent: [u32; 2],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Viewport {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
    pub min_depth: f32,
    pub max_depth: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SubresourceRange {
    pub aspect: u32,
    pub base_mip_level: u32,
    pub level_count: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

impl SubresourceRange {
    pub fn normalized(self, mip_levels: u32, array_layers: u32) -> Self {
        let mip_levels = mip_levels.max(1);
        let array_layers = array_layers.max(1);
        let base_mip_level = self.base_mip_level.min(mip_levels - 1);
        let base_array_layer = self.base_array_layer.min(array_layers - 1);
        Self {
            aspect: self.aspect,
            base_mip_level,
            level_count: self.level_count.clamp(1, mip_levels - base_mip_level),
            base_array_layer,
            layer_count: self.layer_count.clamp(1, array_layers - base_array_layer),
        }
    }

    pub fn of_layers(layers: SubresourceLayers) -> Self {
        Self {
            aspect: layers.aspect,
            base_mip_level: layers.mip_level,
            level_count: 1,
            base_array_layer: layers.base_array_layer,
            layer_count: layers.layer_count.max(1),
        }
    }

    pub fn covers(self, aspect: u32, mip_level: u32, array_layer: u32) -> bool {
        self.aspect & aspect == aspect
            && mip_level >= self.base_mip_level
            && mip_level < self.base_mip_level.saturating_add(self.level_count.max(1))
            && array_layer >= self.base_array_layer
            && array_layer
                < self
                    .base_array_layer
                    .saturating_add(self.layer_count.max(1))
    }

    pub fn intersects(self, other: Self) -> bool {
        self.aspect & other.aspect != 0
            && self.base_mip_level
                < other
                    .base_mip_level
                    .saturating_add(other.level_count.max(1))
            && other.base_mip_level < self.base_mip_level.saturating_add(self.level_count.max(1))
            && self.base_array_layer
                < other
                    .base_array_layer
                    .saturating_add(other.layer_count.max(1))
            && other.base_array_layer
                < self
                    .base_array_layer
                    .saturating_add(self.layer_count.max(1))
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SubresourceLayers {
    pub aspect: u32,
    pub mip_level: u32,
    pub base_array_layer: u32,
    pub layer_count: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BufferCopy {
    pub source_offset: u64,
    pub destination_offset: u64,
    pub size: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BufferImageCopy {
    pub buffer_offset: u64,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_subresource: SubresourceLayers,
    pub image_offset: [i32; 3],
    pub image_extent: [u32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ImageCopy {
    pub source_subresource: SubresourceLayers,
    pub source_offset: [i32; 3],
    pub destination_subresource: SubresourceLayers,
    pub destination_offset: [i32; 3],
    pub extent: [u32; 3],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ImageBlit {
    pub source_subresource: SubresourceLayers,
    pub source_offsets: [[i32; 3]; 2],
    pub destination_subresource: SubresourceLayers,
    pub destination_offsets: [[i32; 3]; 2],
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ImageResolve {
    pub source_subresource: SubresourceLayers,
    pub source_offset: [i32; 3],
    pub destination_subresource: SubresourceLayers,
    pub destination_offset: [i32; 3],
    pub extent: [u32; 3],
}

#[derive(Clone, Copy, Debug)]
pub struct HostLayoutTransitionInfo {
    pub image: ObjectId,
    pub old_layout: u32,
    pub new_layout: u32,
    pub range: SubresourceRange,
}

pub const UNSPECIFIED_BIND_POINT: u32 = u32::MAX;

#[derive(Clone, Copy, Debug)]
pub struct SbtRegion {
    pub buffer: ObjectId,
    pub offset: u64,
    pub stride: u64,
    pub size: u64,
}

pub const INDIRECT2_BYTES: u64 = 100;

#[derive(Clone, Copy, Debug, Default)]
pub struct Indirect2Dispatch {
    pub raygen: SbtRegion,
    pub miss: SbtRegion,
    pub hit: SbtRegion,
    pub callable: SbtRegion,
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

impl Indirect2Dispatch {
    pub fn regions(&self) -> [SbtRegion; 4] {
        [self.raygen, self.miss, self.hit, self.callable]
    }
}

impl Default for SbtRegion {
    fn default() -> Self {
        Self {
            buffer: ObjectId::NONE,
            offset: 0,
            stride: 0,
            size: 0,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct VertexBufferBinding {
    pub buffer: ObjectId,
    pub offset: u64,
    pub size: Option<u64>,
    pub stride: Option<u64>,
}

#[derive(Clone, Copy, Debug)]
pub struct BufferSlice {
    pub buffer: ObjectId,
    pub offset: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BuildRange {
    pub primitive_count: u32,
    pub primitive_offset: u32,
    pub first_vertex: u32,
    pub transform_offset: u32,
}

#[derive(Clone, Debug)]
pub enum BuildGeometry {
    Triangles {
        flags: u32,
        vertex: BufferSlice,
        vertex_format: u32,
        vertex_stride: u64,
        max_vertex: u32,
        index: Option<BufferSlice>,
        index_type: u32,
        transform: Option<BufferSlice>,
    },
    Aabbs {
        flags: u32,
        aabbs: BufferSlice,
        stride: u64,
    },
    Instances {
        flags: u32,
        instances: BufferSlice,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct IndirectBuild {
    pub address: BufferSlice,
    pub stride: u32,
    pub geometry_count: u32,
}

#[derive(Clone, Debug)]
pub enum BuildRanges {
    Direct(Vec<BuildRange>),
    Indirect {
        indirect: IndirectBuild,
        max_primitive_counts: Vec<u32>,
    },
}

impl BuildRanges {
    pub fn counts(&self) -> Vec<u32> {
        match self {
            Self::Direct(ranges) => ranges.iter().map(|range| range.primitive_count).collect(),
            Self::Indirect {
                max_primitive_counts,
                ..
            } => max_primitive_counts.clone(),
        }
    }

    pub fn direct(&self) -> Option<&[BuildRange]> {
        match self {
            Self::Direct(ranges) => Some(ranges),
            Self::Indirect { .. } => None,
        }
    }

    pub fn indirect(&self) -> Option<(IndirectBuild, &[u32])> {
        match self {
            Self::Direct(_) => None,
            Self::Indirect {
                indirect,
                max_primitive_counts,
            } => Some((*indirect, max_primitive_counts.as_slice())),
        }
    }

    pub fn range(&self, index: usize) -> Option<BuildRange> {
        match self {
            Self::Direct(ranges) => ranges.get(index).copied(),
            Self::Indirect { .. } => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AccelerationStructureBuild {
    pub destination: ObjectId,
    pub source: Option<ObjectId>,
    pub flags: u32,
    pub mode: u32,
    pub geometries: Vec<BuildGeometry>,
    pub ranges: BuildRanges,
    pub scratch: BufferSlice,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MemoryBarrier {
    pub source_stage: u64,
    pub source_access: u64,
    pub destination_stage: u64,
    pub destination_access: u64,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BufferBarrier {
    pub buffer: Option<ObjectId>,
    pub offset: u64,
    pub size: u64,
    pub source_stage: u64,
    pub source_access: u64,
    pub destination_stage: u64,
    pub destination_access: u64,
    pub source_queue_family: u32,
    pub destination_queue_family: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ImageBarrier {
    pub image: Option<ObjectId>,
    pub old_layout: u32,
    pub new_layout: u32,
    pub range: SubresourceRange,
    pub source_stage: u64,
    pub source_access: u64,
    pub destination_stage: u64,
    pub destination_access: u64,
    pub source_queue_family: u32,
    pub destination_queue_family: u32,
}

#[derive(Clone, Debug)]
pub struct Attachment {
    pub view: ObjectId,
    pub resolve_view: Option<ObjectId>,
    pub resolve_mode: u32,
    pub resolve_layout: u32,
    pub layout: u32,
    pub load_op: u32,
    pub store_op: u32,
    pub clear: ClearValue,
}

#[derive(Clone, Copy, Debug)]
pub struct RateAttachment {
    pub view: ObjectId,
    pub layout: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct ShadingRateAttachment {
    pub view: ObjectId,
    pub layout: u32,
    pub texel_size: [u32; 2],
}

#[derive(Clone, Debug)]
pub struct PassSampleLocations {
    pub subpass: u32,
    pub samples: u32,
    pub grid: [u32; 2],
    pub locations: Vec<SampleLocation>,
}

#[derive(Clone, Debug, Default)]
pub struct EventDependency {
    pub dependency_flags: u32,
    pub source_stage: u64,
    pub destination_stage: u64,
    pub memory_barriers: Vec<MemoryBarrier>,
    pub buffer_barriers: Vec<BufferBarrier>,
    pub image_barriers: Vec<ImageBarrier>,
}

#[derive(Clone, Debug)]
pub enum Command {
    BeginRenderPass {
        framebuffer: ObjectId,
        render_pass: ObjectId,
        render_area: Rect,
        subpass_contents: u32,
        clear_values: Vec<ClearValue>,
        attachments: Vec<ObjectId>,
        sample_locations: Vec<PassSampleLocations>,
    },
    NextSubpass {
        subpass_contents: u32,
    },
    EndRenderPass,
    BeginRendering {
        flags: u32,
        layer_count: u32,
        area: Rect,
        view_mask: u32,
        colors: Vec<Attachment>,
        depth: Option<Attachment>,
        stencil: Option<Attachment>,
        shading_rate: Option<ShadingRateAttachment>,
        density_map: Option<RateAttachment>,
    },
    EndRendering,
    BindPipeline {
        bind_point: u32,
        pipeline: ObjectId,
    },
    BindDescriptorSets {
        bind_point: u32,
        layout: ObjectId,
        first_set: u32,
        sets: Vec<ObjectId>,
        dynamic_offsets: Vec<u32>,
    },
    BindVertexBuffers {
        first_binding: u32,
        buffers: Vec<VertexBufferBinding>,
    },
    BindIndexBuffer {
        buffer: ObjectId,
        offset: u64,
        index_type: u32,
        size: Option<u64>,
    },
    PushConstants {
        layout: ObjectId,
        stages: u32,
        offset: u32,
        data: Vec<u8>,
    },
    SetViewport {
        first: u32,
        viewports: Vec<Viewport>,
        counted: bool,
    },
    SetScissor {
        first: u32,
        scissors: Vec<Rect>,
        counted: bool,
    },
    Draw {
        vertex_count: u32,
        instance_count: u32,
        first_vertex: u32,
        first_instance: u32,
    },
    DrawIndexed {
        index_count: u32,
        instance_count: u32,
        first_index: u32,
        vertex_offset: i32,
        first_instance: u32,
    },
    DrawIndirect {
        buffer: ObjectId,
        offset: u64,
        draw_count: u32,
        stride: u32,
        indexed: bool,
    },
    DrawIndirectCount {
        buffer: ObjectId,
        offset: u64,
        count_buffer: ObjectId,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
        indexed: bool,
    },
    Dispatch {
        x: u32,
        y: u32,
        z: u32,
    },
    DispatchIndirect {
        buffer: ObjectId,
        offset: u64,
    },
    CopyBuffer {
        source: ObjectId,
        destination: ObjectId,
        regions: Vec<BufferCopy>,
    },
    CopyBufferImage {
        buffer: ObjectId,
        image: ObjectId,
        layout: u32,
        to_image: bool,
        regions: Vec<BufferImageCopy>,
    },
    CopyImage {
        source: ObjectId,
        destination: ObjectId,
        source_layout: u32,
        destination_layout: u32,
        regions: Vec<ImageCopy>,
    },
    BlitImage {
        source: ObjectId,
        destination: ObjectId,
        source_layout: u32,
        destination_layout: u32,
        filter: u32,
        regions: Vec<ImageBlit>,
    },
    ResolveImage {
        source: ObjectId,
        destination: ObjectId,
        source_layout: u32,
        destination_layout: u32,
        regions: Vec<ImageResolve>,
    },
    ClearColorImage {
        image: ObjectId,
        layout: u32,
        value: ClearValue,
        ranges: Vec<SubresourceRange>,
    },
    ClearDepthStencilImage {
        image: ObjectId,
        layout: u32,
        depth: f32,
        stencil: u32,
        ranges: Vec<SubresourceRange>,
    },
    FillBuffer {
        buffer: ObjectId,
        offset: u64,
        size: u64,
        data: u32,
    },
    UpdateBuffer {
        buffer: ObjectId,
        offset: u64,
        data: Vec<u8>,
    },
    Barrier {
        dependency_flags: u32,
        memory_barriers: Vec<MemoryBarrier>,
        buffer_barriers: Vec<BufferBarrier>,
        image_barriers: Vec<ImageBarrier>,
        sync2: bool,
    },
    MarkerBegin {
        name: String,
        color: [f32; 4],
    },
    MarkerEnd,
    InsertLabel {
        name: String,
    },
    ExecuteCommands {
        command_buffers: Vec<Recording>,
    },
    SetDynamic(DynamicState),
    ClearAttachments {
        attachments: Vec<ClearAttachment>,
        rects: Vec<ClearRect>,
    },
    DrawMeshTasks {
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    },
    DrawMeshTasksNv {
        task_count: u32,
        first_task: u32,
    },
    DrawMeshTasksIndirect {
        buffer: ObjectId,
        offset: u64,
        draw_count: u32,
        stride: u32,
    },
    DrawMeshTasksIndirectCount {
        buffer: ObjectId,
        offset: u64,
        count_buffer: ObjectId,
        count_offset: u64,
        max_draw_count: u32,
        stride: u32,
    },
    DispatchBase {
        base_x: u32,
        base_y: u32,
        base_z: u32,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    },
    TraceRays {
        raygen: SbtRegion,
        miss: SbtRegion,
        hit: SbtRegion,
        callable: SbtRegion,
        width: u32,
        height: u32,
        depth: u32,
    },
    TraceRaysIndirect {
        raygen: SbtRegion,
        miss: SbtRegion,
        hit: SbtRegion,
        callable: SbtRegion,
        dispatch: BufferSlice,
    },
    TraceRaysIndirect2 {
        dispatch: BufferSlice,
    },
    BuildAccelerationStructures {
        builds: Vec<AccelerationStructureBuild>,
    },
    CopyAccelerationStructure {
        source: ObjectId,
        destination: ObjectId,
        mode: u32,
    },
    PushDescriptorSet {
        bind_point: u32,
        layout: ObjectId,
        set: u32,
        bindings: Vec<crate::vulkan::object::DescriptorBindingContent>,
    },
    ResetQueryPool {
        pool: ObjectId,
        first: u32,
        count: u32,
    },
    BeginQuery {
        pool: ObjectId,
        query: u32,
        flags: u32,
        index: u32,
    },
    EndQuery {
        pool: ObjectId,
        query: u32,
        index: u32,
    },
    WriteTimestamp {
        stage: u64,
        pool: ObjectId,
        query: u32,
        sync2: bool,
    },
    CopyQueryPoolResults {
        pool: ObjectId,
        first: u32,
        count: u32,
        destination: ObjectId,
        offset: u64,
        stride: u64,
        flags: u32,
    },
    SetEvent {
        event: ObjectId,
        dependency: EventDependency,
        sync2: bool,
    },
    ResetEvent {
        event: ObjectId,
        stage: u64,
        sync2: bool,
    },
    WaitEvents {
        events: Vec<ObjectId>,
        dependencies: Vec<EventDependency>,
        sync2: bool,
    },
    ConditionalRenderingBegin {
        buffer: ObjectId,
        offset: u64,
        flags: u32,
    },
    ConditionalRenderingEnd,
    DrawMulti {
        draws: Vec<MultiDraw>,
        instances: u32,
        first_instance: u32,
    },
    DrawMultiIndexed {
        draws: Vec<MultiDrawIndexed>,
        instances: u32,
        first_instance: u32,
        vertex_offset: Option<i32>,
    },
    WriteBufferMarker {
        stage: u32,
        buffer: ObjectId,
        offset: u64,
        marker: u32,
    },
    BindDescriptorBuffers {
        buffers: Vec<DescriptorBufferBinding>,
    },
    SetDescriptorBufferOffsets {
        bind_point: u32,
        layout: ObjectId,
        sets: Vec<DescriptorBufferSet>,
    },
    SetDeviceMask {
        mask: u32,
    },
    BindShaders {
        stages: Vec<u32>,
        shaders: Vec<ObjectId>,
    },
    SetRayTracingPipelineStackSize {
        size: u32,
    },
    WriteAccelerationStructuresProperties {
        structures: Vec<ObjectId>,
        query_type: u32,
        pool: ObjectId,
        first: u32,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct ShaderBinding {
    pub stage: u32,
    pub shader: ObjectId,
}

#[derive(Clone, Copy, Debug)]
pub struct DescriptorBufferBinding {
    pub buffer: ObjectId,
    pub offset: u64,
    pub usage: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct DescriptorBufferSet {
    pub set: u32,
    pub buffer: ObjectId,
    pub offset: u64,
    pub layout: ObjectId,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MultiDraw {
    pub first: u32,
    pub count: u32,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct MultiDrawIndexed {
    pub first_index: u32,
    pub index_count: u32,
    pub vertex_offset: i32,
}

fn put_object(writer: &mut Writer, id: ObjectId) {
    writer.u32(id.raw());
}

fn get_object(reader: &mut Reader<'_>) -> Result<ObjectId> {
    Ok(ObjectId::from_raw(reader.u32()?))
}

fn put_optional_object(writer: &mut Writer, id: Option<ObjectId>) {
    match id {
        Some(id) => {
            writer.bool(true);
            put_object(writer, id);
        }
        None => writer.bool(false),
    }
}

fn get_optional_object(reader: &mut Reader<'_>) -> Result<Option<ObjectId>> {
    if reader.bool()? {
        Ok(Some(get_object(reader)?))
    } else {
        Ok(None)
    }
}

fn put_rect(writer: &mut Writer, rect: &Rect) {
    put_ints(writer, &rect.offset);
    put_uints(writer, &rect.extent);
}

fn get_rect(reader: &mut Reader<'_>) -> Result<Rect> {
    Ok(Rect {
        offset: get_ints(reader)?,
        extent: get_uints(reader)?,
    })
}

fn put_viewport(writer: &mut Writer, viewport: &Viewport) {
    for value in [
        viewport.x,
        viewport.y,
        viewport.width,
        viewport.height,
        viewport.min_depth,
        viewport.max_depth,
    ] {
        writer.f32(value);
    }
}

fn get_viewport(reader: &mut Reader<'_>) -> Result<Viewport> {
    Ok(Viewport {
        x: reader.f32()?,
        y: reader.f32()?,
        width: reader.f32()?,
        height: reader.f32()?,
        min_depth: reader.f32()?,
        max_depth: reader.f32()?,
    })
}

fn put_range(writer: &mut Writer, range: &SubresourceRange) {
    writer.u32(range.aspect);
    writer.u32(range.base_mip_level);
    writer.u32(range.level_count);
    writer.u32(range.base_array_layer);
    writer.u32(range.layer_count);
}

fn get_range(reader: &mut Reader<'_>) -> Result<SubresourceRange> {
    Ok(SubresourceRange {
        aspect: reader.u32()?,
        base_mip_level: reader.u32()?,
        level_count: reader.u32()?,
        base_array_layer: reader.u32()?,
        layer_count: reader.u32()?,
    })
}

fn put_layers(writer: &mut Writer, layers: &SubresourceLayers) {
    writer.u32(layers.aspect);
    writer.u32(layers.mip_level);
    writer.u32(layers.base_array_layer);
    writer.u32(layers.layer_count);
}

fn get_layers(reader: &mut Reader<'_>) -> Result<SubresourceLayers> {
    Ok(SubresourceLayers {
        aspect: reader.u32()?,
        mip_level: reader.u32()?,
        base_array_layer: reader.u32()?,
        layer_count: reader.u32()?,
    })
}

fn put_attachment(writer: &mut Writer, attachment: &Attachment) {
    put_object(writer, attachment.view);
    put_optional_object(writer, attachment.resolve_view);
    writer.u32(attachment.resolve_mode);
    writer.u32(attachment.resolve_layout);
    writer.u32(attachment.layout);
    writer.u32(attachment.load_op);
    writer.u32(attachment.store_op);
    put_clear(writer, attachment.clear);
}

fn get_attachment(reader: &mut Reader<'_>) -> Result<Attachment> {
    Ok(Attachment {
        view: get_object(reader)?,
        resolve_view: get_optional_object(reader)?,
        resolve_mode: reader.u32()?,
        resolve_layout: reader.u32()?,
        layout: reader.u32()?,
        load_op: reader.u32()?,
        store_op: reader.u32()?,
        clear: get_clear(reader)?,
    })
}

fn put_optional_attachment(writer: &mut Writer, attachment: &Option<Attachment>) {
    match attachment {
        Some(attachment) => {
            writer.bool(true);
            put_attachment(writer, attachment);
        }
        None => writer.bool(false),
    }
}

fn get_optional_attachment(reader: &mut Reader<'_>) -> Result<Option<Attachment>> {
    if reader.bool()? {
        Ok(Some(get_attachment(reader)?))
    } else {
        Ok(None)
    }
}

fn put_optional_rate(writer: &mut Writer, attachment: &Option<RateAttachment>) {
    match attachment {
        Some(attachment) => {
            writer.bool(true);
            put_object(writer, attachment.view);
            writer.u32(attachment.layout);
        }
        None => writer.bool(false),
    }
}

fn get_optional_rate(reader: &mut Reader<'_>) -> Result<Option<RateAttachment>> {
    if reader.bool()? {
        Ok(Some(RateAttachment {
            view: get_object(reader)?,
            layout: reader.u32()?,
        }))
    } else {
        Ok(None)
    }
}

fn put_optional_shading_rate(writer: &mut Writer, attachment: &Option<ShadingRateAttachment>) {
    match attachment {
        Some(attachment) => {
            writer.bool(true);
            put_object(writer, attachment.view);
            writer.u32(attachment.layout);
            writer.u32(attachment.texel_size[0]);
            writer.u32(attachment.texel_size[1]);
        }
        None => writer.bool(false),
    }
}

fn get_optional_shading_rate(reader: &mut Reader<'_>) -> Result<Option<ShadingRateAttachment>> {
    if reader.bool()? {
        Ok(Some(ShadingRateAttachment {
            view: get_object(reader)?,
            layout: reader.u32()?,
            texel_size: [reader.u32()?, reader.u32()?],
        }))
    } else {
        Ok(None)
    }
}

fn put_pass_locations(writer: &mut Writer, locations: &PassSampleLocations) -> Result<()> {
    writer.u32(locations.subpass);
    writer.u32(locations.samples);
    writer.u32(locations.grid[0]);
    writer.u32(locations.grid[1]);
    writer.count(locations.locations.len())?;
    for location in &locations.locations {
        writer.f32(location.x);
        writer.f32(location.y);
    }
    Ok(())
}

fn get_pass_locations(reader: &mut Reader<'_>) -> Result<PassSampleLocations> {
    let subpass = reader.u32()?;
    let samples = reader.u32()?;
    let grid = [reader.u32()?, reader.u32()?];
    let count = reader.count()?;
    let mut locations = Vec::with_capacity(count.min(64));
    for _ in 0..count {
        locations.push(SampleLocation {
            x: reader.f32()?,
            y: reader.f32()?,
        });
    }
    Ok(PassSampleLocations {
        subpass,
        samples,
        grid,
        locations,
    })
}

fn put_memory_barrier(writer: &mut Writer, barrier: &MemoryBarrier) {
    writer.u64(barrier.source_stage);
    writer.u64(barrier.source_access);
    writer.u64(barrier.destination_stage);
    writer.u64(barrier.destination_access);
}

fn get_memory_barrier(reader: &mut Reader<'_>) -> Result<MemoryBarrier> {
    Ok(MemoryBarrier {
        source_stage: reader.u64()?,
        source_access: reader.u64()?,
        destination_stage: reader.u64()?,
        destination_access: reader.u64()?,
    })
}

fn put_buffer_barrier(writer: &mut Writer, barrier: &BufferBarrier) {
    put_optional_object(writer, barrier.buffer);
    writer.u64(barrier.offset);
    writer.u64(barrier.size);
    writer.u64(barrier.source_stage);
    writer.u64(barrier.source_access);
    writer.u64(barrier.destination_stage);
    writer.u64(barrier.destination_access);
    writer.u32(barrier.source_queue_family);
    writer.u32(barrier.destination_queue_family);
}

fn get_buffer_barrier(reader: &mut Reader<'_>) -> Result<BufferBarrier> {
    Ok(BufferBarrier {
        buffer: get_optional_object(reader)?,
        offset: reader.u64()?,
        size: reader.u64()?,
        source_stage: reader.u64()?,
        source_access: reader.u64()?,
        destination_stage: reader.u64()?,
        destination_access: reader.u64()?,
        source_queue_family: reader.u32()?,
        destination_queue_family: reader.u32()?,
    })
}

fn put_image_barrier(writer: &mut Writer, barrier: &ImageBarrier) {
    put_optional_object(writer, barrier.image);
    writer.u32(barrier.old_layout);
    writer.u32(barrier.new_layout);
    put_range(writer, &barrier.range);
    writer.u64(barrier.source_stage);
    writer.u64(barrier.source_access);
    writer.u64(barrier.destination_stage);
    writer.u64(barrier.destination_access);
    writer.u32(barrier.source_queue_family);
    writer.u32(barrier.destination_queue_family);
}

fn get_image_barrier(reader: &mut Reader<'_>) -> Result<ImageBarrier> {
    Ok(ImageBarrier {
        image: get_optional_object(reader)?,
        old_layout: reader.u32()?,
        new_layout: reader.u32()?,
        range: get_range(reader)?,
        source_stage: reader.u64()?,
        source_access: reader.u64()?,
        destination_stage: reader.u64()?,
        destination_access: reader.u64()?,
        source_queue_family: reader.u32()?,
        destination_queue_family: reader.u32()?,
    })
}

fn put_buffer_copy(writer: &mut Writer, region: &BufferCopy) {
    writer.u64(region.source_offset);
    writer.u64(region.destination_offset);
    writer.u64(region.size);
}

fn get_buffer_copy(reader: &mut Reader<'_>) -> Result<BufferCopy> {
    Ok(BufferCopy {
        source_offset: reader.u64()?,
        destination_offset: reader.u64()?,
        size: reader.u64()?,
    })
}

fn put_buffer_image_copy(writer: &mut Writer, region: &BufferImageCopy) {
    writer.u64(region.buffer_offset);
    writer.u32(region.buffer_row_length);
    writer.u32(region.buffer_image_height);
    put_layers(writer, &region.image_subresource);
    put_ints(writer, &region.image_offset);
    put_uints(writer, &region.image_extent);
}

fn get_buffer_image_copy(reader: &mut Reader<'_>) -> Result<BufferImageCopy> {
    Ok(BufferImageCopy {
        buffer_offset: reader.u64()?,
        buffer_row_length: reader.u32()?,
        buffer_image_height: reader.u32()?,
        image_subresource: get_layers(reader)?,
        image_offset: get_ints(reader)?,
        image_extent: get_uints(reader)?,
    })
}

fn put_image_copy(writer: &mut Writer, region: &ImageCopy) {
    put_layers(writer, &region.source_subresource);
    put_ints(writer, &region.source_offset);
    put_layers(writer, &region.destination_subresource);
    put_ints(writer, &region.destination_offset);
    put_uints(writer, &region.extent);
}

fn get_image_copy(reader: &mut Reader<'_>) -> Result<ImageCopy> {
    Ok(ImageCopy {
        source_subresource: get_layers(reader)?,
        source_offset: get_ints(reader)?,
        destination_subresource: get_layers(reader)?,
        destination_offset: get_ints(reader)?,
        extent: get_uints(reader)?,
    })
}

fn put_image_blit(writer: &mut Writer, region: &ImageBlit) {
    put_layers(writer, &region.source_subresource);
    put_ints(writer, &region.source_offsets[0]);
    put_ints(writer, &region.source_offsets[1]);
    put_layers(writer, &region.destination_subresource);
    put_ints(writer, &region.destination_offsets[0]);
    put_ints(writer, &region.destination_offsets[1]);
}

fn get_image_blit(reader: &mut Reader<'_>) -> Result<ImageBlit> {
    Ok(ImageBlit {
        source_subresource: get_layers(reader)?,
        source_offsets: [get_ints(reader)?, get_ints(reader)?],
        destination_subresource: get_layers(reader)?,
        destination_offsets: [get_ints(reader)?, get_ints(reader)?],
    })
}

fn put_image_resolve(writer: &mut Writer, region: &ImageResolve) {
    put_layers(writer, &region.source_subresource);
    put_ints(writer, &region.source_offset);
    put_layers(writer, &region.destination_subresource);
    put_ints(writer, &region.destination_offset);
    put_uints(writer, &region.extent);
}

fn get_image_resolve(reader: &mut Reader<'_>) -> Result<ImageResolve> {
    Ok(ImageResolve {
        source_subresource: get_layers(reader)?,
        source_offset: get_ints(reader)?,
        destination_subresource: get_layers(reader)?,
        destination_offset: get_ints(reader)?,
        extent: get_uints(reader)?,
    })
}

fn put_sbt_region(writer: &mut Writer, region: &SbtRegion) {
    put_object(writer, region.buffer);
    writer.u64(region.offset);
    writer.u64(region.stride);
    writer.u64(region.size);
}

fn get_sbt_region(reader: &mut Reader<'_>) -> Result<SbtRegion> {
    Ok(SbtRegion {
        buffer: get_object(reader)?,
        offset: reader.u64()?,
        stride: reader.u64()?,
        size: reader.u64()?,
    })
}

pub fn put_indirect2(writer: &mut Writer, dispatch: &Indirect2Dispatch) {
    put_sbt_region(writer, &dispatch.raygen);
    put_sbt_region(writer, &dispatch.miss);
    put_sbt_region(writer, &dispatch.hit);
    put_sbt_region(writer, &dispatch.callable);
    writer.u32(dispatch.width);
    writer.u32(dispatch.height);
    writer.u32(dispatch.depth);
}

pub fn get_indirect2(reader: &mut Reader<'_>) -> Result<Indirect2Dispatch> {
    Ok(Indirect2Dispatch {
        raygen: get_sbt_region(reader)?,
        miss: get_sbt_region(reader)?,
        hit: get_sbt_region(reader)?,
        callable: get_sbt_region(reader)?,
        width: reader.u32()?,
        height: reader.u32()?,
        depth: reader.u32()?,
    })
}

fn put_vertex_binding(writer: &mut Writer, binding: &VertexBufferBinding) {
    put_object(writer, binding.buffer);
    writer.u64(binding.offset);
    put_option_u64(writer, binding.size);
    put_option_u64(writer, binding.stride);
}

fn get_vertex_binding(reader: &mut Reader<'_>) -> Result<VertexBufferBinding> {
    Ok(VertexBufferBinding {
        buffer: get_object(reader)?,
        offset: reader.u64()?,
        size: get_option_u64(reader)?,
        stride: get_option_u64(reader)?,
    })
}

fn put_buffer_slice(writer: &mut Writer, slice: &BufferSlice) {
    put_object(writer, slice.buffer);
    writer.u64(slice.offset);
}

fn get_buffer_slice(reader: &mut Reader<'_>) -> Result<BufferSlice> {
    Ok(BufferSlice {
        buffer: get_object(reader)?,
        offset: reader.u64()?,
    })
}

fn put_optional_slice(writer: &mut Writer, slice: &Option<BufferSlice>) {
    match slice {
        Some(slice) => {
            writer.bool(true);
            put_buffer_slice(writer, slice);
        }
        None => writer.bool(false),
    }
}

fn get_optional_slice(reader: &mut Reader<'_>) -> Result<Option<BufferSlice>> {
    if reader.bool()? {
        Ok(Some(get_buffer_slice(reader)?))
    } else {
        Ok(None)
    }
}

fn put_build_range(writer: &mut Writer, range: &BuildRange) {
    writer.u32(range.primitive_count);
    writer.u32(range.primitive_offset);
    writer.u32(range.first_vertex);
    writer.u32(range.transform_offset);
}

fn get_build_range(reader: &mut Reader<'_>) -> Result<BuildRange> {
    Ok(BuildRange {
        primitive_count: reader.u32()?,
        primitive_offset: reader.u32()?,
        first_vertex: reader.u32()?,
        transform_offset: reader.u32()?,
    })
}

fn put_geometry(writer: &mut Writer, geometry: &BuildGeometry) {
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
            writer.u8(0);
            writer.u32(*flags);
            put_buffer_slice(writer, vertex);
            writer.u32(*vertex_format);
            writer.u64(*vertex_stride);
            writer.u32(*max_vertex);
            put_optional_slice(writer, index);
            writer.u32(*index_type);
            put_optional_slice(writer, transform);
        }
        BuildGeometry::Aabbs {
            flags,
            aabbs,
            stride,
        } => {
            writer.u8(1);
            writer.u32(*flags);
            put_buffer_slice(writer, aabbs);
            writer.u64(*stride);
        }
        BuildGeometry::Instances { flags, instances } => {
            writer.u8(2);
            writer.u32(*flags);
            put_buffer_slice(writer, instances);
        }
    }
}

fn get_geometry(reader: &mut Reader<'_>) -> Result<BuildGeometry> {
    Ok(match reader.u8()? {
        0 => BuildGeometry::Triangles {
            flags: reader.u32()?,
            vertex: get_buffer_slice(reader)?,
            vertex_format: reader.u32()?,
            vertex_stride: reader.u64()?,
            max_vertex: reader.u32()?,
            index: get_optional_slice(reader)?,
            index_type: reader.u32()?,
            transform: get_optional_slice(reader)?,
        },
        1 => BuildGeometry::Aabbs {
            flags: reader.u32()?,
            aabbs: get_buffer_slice(reader)?,
            stride: reader.u64()?,
        },
        2 => BuildGeometry::Instances {
            flags: reader.u32()?,
            instances: get_buffer_slice(reader)?,
        },
        value => {
            return Err(Error::UnknownTag {
                kind: "acceleration structure geometry",
                value: u32::from(value),
            });
        }
    })
}

pub(crate) fn put_build(writer: &mut Writer, build: &AccelerationStructureBuild) -> Result<()> {
    put_object(writer, build.destination);
    put_optional_object(writer, build.source);
    writer.u32(build.flags);
    writer.u32(build.mode);
    put_vec(writer, &build.geometries, |writer, geometry| {
        put_geometry(writer, geometry);
        Ok(())
    })?;
    put_buffer_slice(writer, &build.scratch);
    put_build_ranges(writer, &build.ranges)
}

fn put_build_ranges(writer: &mut Writer, ranges: &BuildRanges) -> Result<()> {
    match ranges {
        BuildRanges::Direct(ranges) => {
            writer.u8(0);
            writer.count(ranges.len())?;
            for range in ranges {
                put_build_range(writer, range);
            }
        }
        BuildRanges::Indirect {
            indirect,
            max_primitive_counts,
        } => {
            writer.u8(1);
            put_buffer_slice(writer, &indirect.address);
            writer.u32(indirect.stride);
            writer.u32(indirect.geometry_count);
            writer.count(max_primitive_counts.len())?;
            for count in max_primitive_counts {
                writer.u32(*count);
            }
        }
    }
    Ok(())
}

fn get_build_ranges(reader: &mut Reader<'_>) -> Result<BuildRanges> {
    Ok(match reader.u8()? {
        0 => BuildRanges::Direct(get_vec(reader, get_build_range)?),
        1 => BuildRanges::Indirect {
            indirect: IndirectBuild {
                address: get_buffer_slice(reader)?,
                stride: reader.u32()?,
                geometry_count: reader.u32()?,
            },
            max_primitive_counts: get_vec(reader, |reader| Ok(reader.u32()?))?,
        },
        value => {
            return Err(Error::UnknownTag {
                kind: "acceleration structure build ranges",
                value: u32::from(value),
            });
        }
    })
}

pub(crate) fn get_build(reader: &mut Reader<'_>) -> Result<AccelerationStructureBuild> {
    Ok(AccelerationStructureBuild {
        destination: get_object(reader)?,
        source: get_optional_object(reader)?,
        flags: reader.u32()?,
        mode: reader.u32()?,
        geometries: get_vec(reader, get_geometry)?,
        scratch: get_buffer_slice(reader)?,
        ranges: get_build_ranges(reader)?,
    })
}

fn put_clear_attachment(writer: &mut Writer, attachment: &ClearAttachment) {
    writer.u32(attachment.aspect);
    writer.u32(attachment.color_attachment);
    put_clear(writer, attachment.value);
}

fn get_clear_attachment(reader: &mut Reader<'_>) -> Result<ClearAttachment> {
    Ok(ClearAttachment {
        aspect: reader.u32()?,
        color_attachment: reader.u32()?,
        value: get_clear(reader)?,
    })
}

fn put_clear_rect(writer: &mut Writer, clear: &ClearRect) {
    put_rect(writer, &clear.rect);
    writer.u32(clear.base_array_layer);
    writer.u32(clear.layer_count);
}

fn get_clear_rect(reader: &mut Reader<'_>) -> Result<ClearRect> {
    Ok(ClearRect {
        rect: get_rect(reader)?,
        base_array_layer: reader.u32()?,
        layer_count: reader.u32()?,
    })
}

fn put_dependency(writer: &mut Writer, dependency: &EventDependency) -> Result<()> {
    writer.u32(dependency.dependency_flags);
    writer.u64(dependency.source_stage);
    writer.u64(dependency.destination_stage);
    put_vec(writer, &dependency.memory_barriers, |writer, barrier| {
        put_memory_barrier(writer, barrier);
        Ok(())
    })?;
    put_vec(writer, &dependency.buffer_barriers, |writer, barrier| {
        put_buffer_barrier(writer, barrier);
        Ok(())
    })?;
    put_vec(writer, &dependency.image_barriers, |writer, barrier| {
        put_image_barrier(writer, barrier);
        Ok(())
    })
}

fn get_dependency(reader: &mut Reader<'_>) -> Result<EventDependency> {
    Ok(EventDependency {
        dependency_flags: reader.u32()?,
        source_stage: reader.u64()?,
        destination_stage: reader.u64()?,
        memory_barriers: get_vec(reader, get_memory_barrier)?,
        buffer_barriers: get_vec(reader, get_buffer_barrier)?,
        image_barriers: get_vec(reader, get_image_barrier)?,
    })
}

impl Command {
    pub fn sbt_regions(&self) -> Option<[&SbtRegion; 4]> {
        match self {
            Self::TraceRays {
                raygen,
                miss,
                hit,
                callable,
                ..
            }
            | Self::TraceRaysIndirect {
                raygen,
                miss,
                hit,
                callable,
                ..
            } => Some([raygen, miss, hit, callable]),
            _ => None,
        }
    }

    pub fn encode(&self, writer: &mut Writer) -> Result<()> {
        match self {
            Self::BeginRenderPass {
                framebuffer,
                render_pass,
                render_area,
                subpass_contents,
                clear_values,
                attachments,
                sample_locations,
            } => {
                writer.u8(0);
                put_object(writer, *framebuffer);
                put_object(writer, *render_pass);
                put_rect(writer, render_area);
                writer.u32(*subpass_contents);
                put_vec(writer, clear_values, |writer, value| {
                    put_clear(writer, *value);
                    Ok(())
                })?;
                put_vec(writer, attachments, |writer, view| {
                    put_object(writer, *view);
                    Ok(())
                })?;
                put_vec(writer, sample_locations, |writer, locations| {
                    put_pass_locations(writer, locations)
                })?;
            }
            Self::EndRenderPass => writer.u8(1),
            Self::BeginRendering {
                flags,
                layer_count,
                area,
                view_mask,
                colors,
                depth,
                stencil,
                shading_rate,
                density_map,
            } => {
                writer.u8(2);
                writer.u32(*flags);
                writer.u32(*layer_count);
                put_rect(writer, area);
                writer.u32(*view_mask);
                put_vec(writer, colors, |writer, attachment| {
                    put_attachment(writer, attachment);
                    Ok(())
                })?;
                put_optional_attachment(writer, depth);
                put_optional_attachment(writer, stencil);
                put_optional_shading_rate(writer, shading_rate);
                put_optional_rate(writer, density_map);
            }
            Self::EndRendering => writer.u8(3),
            Self::BindPipeline {
                bind_point,
                pipeline,
            } => {
                writer.u8(4);
                writer.u32(*bind_point);
                put_object(writer, *pipeline);
            }
            Self::BindDescriptorSets {
                bind_point,
                layout,
                first_set,
                sets,
                dynamic_offsets,
            } => {
                writer.u8(5);
                writer.u32(*bind_point);
                put_object(writer, *layout);
                writer.u32(*first_set);
                put_vec(writer, sets, |writer, id| {
                    put_object(writer, *id);
                    Ok(())
                })?;
                put_vec(writer, dynamic_offsets, |writer, value| {
                    writer.u32(*value);
                    Ok(())
                })?;
            }
            Self::BindVertexBuffers {
                first_binding,
                buffers,
            } => {
                writer.u8(6);
                writer.u32(*first_binding);
                put_vec(writer, buffers, |writer, binding| {
                    put_vertex_binding(writer, binding);
                    Ok(())
                })?;
            }
            Self::BindIndexBuffer {
                buffer,
                offset,
                index_type,
                size,
            } => {
                writer.u8(7);
                put_object(writer, *buffer);
                writer.u64(*offset);
                writer.u32(*index_type);
                put_option_u64(writer, *size);
            }
            Self::PushConstants {
                layout,
                stages,
                offset,
                data,
            } => {
                writer.u8(8);
                put_object(writer, *layout);
                writer.u32(*stages);
                writer.u32(*offset);
                put_bytes(writer, data)?;
            }
            Self::SetViewport {
                first,
                viewports,
                counted,
            } => {
                writer.u8(9);
                writer.u32(*first);
                writer.bool(*counted);
                put_vec(writer, viewports, |writer, viewport| {
                    put_viewport(writer, viewport);
                    Ok(())
                })?;
            }
            Self::SetScissor {
                first,
                scissors,
                counted,
            } => {
                writer.u8(10);
                writer.u32(*first);
                writer.bool(*counted);
                put_vec(writer, scissors, |writer, scissor| {
                    put_rect(writer, scissor);
                    Ok(())
                })?;
            }
            Self::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => {
                writer.u8(11);
                writer.u32(*vertex_count);
                writer.u32(*instance_count);
                writer.u32(*first_vertex);
                writer.u32(*first_instance);
            }
            Self::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => {
                writer.u8(12);
                writer.u32(*index_count);
                writer.u32(*instance_count);
                writer.u32(*first_index);
                writer.i32(*vertex_offset);
                writer.u32(*first_instance);
            }
            Self::DrawIndirect {
                buffer,
                offset,
                draw_count,
                stride,
                indexed,
            } => {
                writer.u8(13);
                put_object(writer, *buffer);
                writer.u64(*offset);
                writer.u32(*draw_count);
                writer.u32(*stride);
                writer.bool(*indexed);
            }
            Self::Dispatch { x, y, z } => {
                writer.u8(14);
                writer.u32(*x);
                writer.u32(*y);
                writer.u32(*z);
            }
            Self::DispatchIndirect { buffer, offset } => {
                writer.u8(15);
                put_object(writer, *buffer);
                writer.u64(*offset);
            }
            Self::CopyBuffer {
                source,
                destination,
                regions,
            } => {
                writer.u8(16);
                put_object(writer, *source);
                put_object(writer, *destination);
                put_vec(writer, regions, |writer, region| {
                    put_buffer_copy(writer, region);
                    Ok(())
                })?;
            }
            Self::CopyBufferImage {
                buffer,
                image,
                layout,
                to_image,
                regions,
            } => {
                writer.u8(17);
                put_object(writer, *buffer);
                put_object(writer, *image);
                writer.u32(*layout);
                writer.bool(*to_image);
                put_vec(writer, regions, |writer, region| {
                    put_buffer_image_copy(writer, region);
                    Ok(())
                })?;
            }
            Self::CopyImage {
                source,
                destination,
                source_layout,
                destination_layout,
                regions,
            } => {
                writer.u8(18);
                put_object(writer, *source);
                put_object(writer, *destination);
                writer.u32(*source_layout);
                writer.u32(*destination_layout);
                put_vec(writer, regions, |writer, region| {
                    put_image_copy(writer, region);
                    Ok(())
                })?;
            }
            Self::BlitImage {
                source,
                destination,
                source_layout,
                destination_layout,
                filter,
                regions,
            } => {
                writer.u8(19);
                put_object(writer, *source);
                put_object(writer, *destination);
                writer.u32(*source_layout);
                writer.u32(*destination_layout);
                writer.u32(*filter);
                put_vec(writer, regions, |writer, region| {
                    put_image_blit(writer, region);
                    Ok(())
                })?;
            }
            Self::ClearColorImage {
                image,
                layout,
                value,
                ranges,
            } => {
                writer.u8(20);
                put_object(writer, *image);
                writer.u32(*layout);
                put_clear(writer, *value);
                put_vec(writer, ranges, |writer, range| {
                    put_range(writer, range);
                    Ok(())
                })?;
            }
            Self::ClearDepthStencilImage {
                image,
                layout,
                depth,
                stencil,
                ranges,
            } => {
                writer.u8(21);
                put_object(writer, *image);
                writer.u32(*layout);
                writer.f32(*depth);
                writer.u32(*stencil);
                put_vec(writer, ranges, |writer, range| {
                    put_range(writer, range);
                    Ok(())
                })?;
            }
            Self::Barrier {
                dependency_flags,
                memory_barriers,
                buffer_barriers,
                image_barriers,
                sync2,
            } => {
                writer.u8(22);
                writer.u32(*dependency_flags);
                writer.u8(u8::from(*sync2));
                put_vec(writer, memory_barriers, |writer, barrier| {
                    put_memory_barrier(writer, barrier);
                    Ok(())
                })?;
                put_vec(writer, buffer_barriers, |writer, barrier| {
                    put_buffer_barrier(writer, barrier);
                    Ok(())
                })?;
                put_vec(writer, image_barriers, |writer, barrier| {
                    put_image_barrier(writer, barrier);
                    Ok(())
                })?;
            }
            Self::MarkerBegin { name, color } => {
                writer.u8(23);
                writer.string(name)?;
                for value in color {
                    writer.f32(*value);
                }
            }
            Self::MarkerEnd => writer.u8(24),
            Self::InsertLabel { name } => {
                writer.u8(25);
                writer.string(name)?;
            }
            Self::ExecuteCommands { command_buffers } => {
                writer.u8(26);
                put_vec(writer, command_buffers, |writer, recording| {
                    writer.u32(recording.buffer.raw());
                    writer.u32(recording.recording);
                    Ok(())
                })?;
            }
            Self::NextSubpass { subpass_contents } => {
                writer.u8(27);
                writer.u32(*subpass_contents);
            }
            Self::ResolveImage {
                source,
                destination,
                source_layout,
                destination_layout,
                regions,
            } => {
                writer.u8(28);
                put_object(writer, *source);
                put_object(writer, *destination);
                writer.u32(*source_layout);
                writer.u32(*destination_layout);
                put_vec(writer, regions, |writer, region| {
                    put_image_resolve(writer, region);
                    Ok(())
                })?;
            }
            Self::FillBuffer {
                buffer,
                offset,
                size,
                data,
            } => {
                writer.u8(29);
                put_object(writer, *buffer);
                writer.u64(*offset);
                writer.u64(*size);
                writer.u32(*data);
            }
            Self::UpdateBuffer {
                buffer,
                offset,
                data,
            } => {
                writer.u8(30);
                put_object(writer, *buffer);
                writer.u64(*offset);
                put_bytes(writer, data)?;
            }
            Self::DrawIndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
                indexed,
            } => {
                writer.u8(31);
                put_object(writer, *buffer);
                writer.u64(*offset);
                put_object(writer, *count_buffer);
                writer.u64(*count_offset);
                writer.u32(*max_draw_count);
                writer.u32(*stride);
                writer.bool(*indexed);
            }
            Self::SetDynamic(state) => {
                writer.u8(32);
                state.encode(writer)?;
            }
            Self::ClearAttachments { attachments, rects } => {
                writer.u8(33);
                put_vec(writer, attachments, |writer, attachment| {
                    put_clear_attachment(writer, attachment);
                    Ok(())
                })?;
                put_vec(writer, rects, |writer, clear| {
                    put_clear_rect(writer, clear);
                    Ok(())
                })?;
            }
            Self::DrawMeshTasks {
                group_count_x,
                group_count_y,
                group_count_z,
            } => {
                writer.u8(34);
                writer.u32(*group_count_x);
                writer.u32(*group_count_y);
                writer.u32(*group_count_z);
            }
            Self::DrawMeshTasksIndirect {
                buffer,
                offset,
                draw_count,
                stride,
            } => {
                writer.u8(35);
                put_object(writer, *buffer);
                writer.u64(*offset);
                writer.u32(*draw_count);
                writer.u32(*stride);
            }
            Self::DrawMeshTasksNv {
                task_count,
                first_task,
            } => {
                writer.u8(48);
                writer.u32(*task_count);
                writer.u32(*first_task);
            }
            Self::DrawMeshTasksIndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
            } => {
                writer.u8(36);
                put_object(writer, *buffer);
                writer.u64(*offset);
                put_object(writer, *count_buffer);
                writer.u64(*count_offset);
                writer.u32(*max_draw_count);
                writer.u32(*stride);
            }
            Self::DispatchBase {
                base_x,
                base_y,
                base_z,
                group_count_x,
                group_count_y,
                group_count_z,
            } => {
                writer.u8(37);
                writer.u32(*base_x);
                writer.u32(*base_y);
                writer.u32(*base_z);
                writer.u32(*group_count_x);
                writer.u32(*group_count_y);
                writer.u32(*group_count_z);
            }
            Self::TraceRays {
                raygen,
                miss,
                hit,
                callable,
                width,
                height,
                depth,
            } => {
                writer.u8(38);
                put_sbt_region(writer, raygen);
                put_sbt_region(writer, miss);
                put_sbt_region(writer, hit);
                put_sbt_region(writer, callable);
                writer.u32(*width);
                writer.u32(*height);
                writer.u32(*depth);
            }
            Self::TraceRaysIndirect {
                raygen,
                miss,
                hit,
                callable,
                dispatch,
            } => {
                writer.u8(56);
                put_sbt_region(writer, raygen);
                put_sbt_region(writer, miss);
                put_sbt_region(writer, hit);
                put_sbt_region(writer, callable);
                put_buffer_slice(writer, dispatch);
            }
            Self::TraceRaysIndirect2 { dispatch } => {
                writer.u8(63);
                put_buffer_slice(writer, dispatch);
            }
            Self::BuildAccelerationStructures { builds } => {
                writer.u8(54);
                put_vec(writer, builds, put_build)?;
            }
            Self::CopyAccelerationStructure {
                source,
                destination,
                mode,
            } => {
                writer.u8(55);
                put_object(writer, *source);
                put_object(writer, *destination);
                writer.u32(*mode);
            }
            Self::PushDescriptorSet {
                bind_point,
                layout,
                set,
                bindings,
            } => {
                writer.u8(39);
                writer.u32(*bind_point);
                put_object(writer, *layout);
                writer.u32(*set);
                put_vec(writer, bindings, |writer, binding| binding.encode(writer))?;
            }
            Self::ResetQueryPool { pool, first, count } => {
                writer.u8(40);
                put_object(writer, *pool);
                writer.u32(*first);
                writer.u32(*count);
            }
            Self::BeginQuery {
                pool,
                query,
                flags,
                index,
            } => {
                writer.u8(41);
                put_object(writer, *pool);
                writer.u32(*query);
                writer.u32(*flags);
                writer.u32(*index);
            }
            Self::EndQuery { pool, query, index } => {
                writer.u8(42);
                put_object(writer, *pool);
                writer.u32(*query);
                writer.u32(*index);
            }
            Self::WriteTimestamp {
                stage,
                pool,
                query,
                sync2,
            } => {
                writer.u8(43);
                writer.u64(*stage);
                put_object(writer, *pool);
                writer.u32(*query);
                writer.u8(u8::from(*sync2));
            }
            Self::CopyQueryPoolResults {
                pool,
                first,
                count,
                destination,
                offset,
                stride,
                flags,
            } => {
                writer.u8(44);
                put_object(writer, *pool);
                writer.u32(*first);
                writer.u32(*count);
                put_object(writer, *destination);
                writer.u64(*offset);
                writer.u64(*stride);
                writer.u32(*flags);
            }
            Self::SetEvent {
                event,
                dependency,
                sync2,
            } => {
                writer.u8(45);
                put_object(writer, *event);
                writer.bool(*sync2);
                put_dependency(writer, dependency)?;
            }
            Self::ResetEvent {
                event,
                stage,
                sync2,
            } => {
                writer.u8(46);
                put_object(writer, *event);
                writer.u64(*stage);
                writer.bool(*sync2);
            }
            Self::WaitEvents {
                events,
                dependencies,
                sync2,
            } => {
                writer.u8(47);
                writer.bool(*sync2);
                put_vec(writer, events, |writer, event| {
                    put_object(writer, *event);
                    Ok(())
                })?;
                put_vec(writer, dependencies, |writer, dependency| {
                    put_dependency(writer, dependency)
                })?;
            }
            Self::ConditionalRenderingBegin {
                buffer,
                offset,
                flags,
            } => {
                writer.u8(49);
                put_object(writer, *buffer);
                writer.u64(*offset);
                writer.u32(*flags);
            }
            Self::ConditionalRenderingEnd => writer.u8(50),
            Self::DrawMulti {
                draws,
                instances,
                first_instance,
            } => {
                writer.u8(51);
                writer.u32(*instances);
                writer.u32(*first_instance);
                writer.count(draws.len())?;
                for draw in draws {
                    writer.u32(draw.first);
                    writer.u32(draw.count);
                }
            }
            Self::DrawMultiIndexed {
                draws,
                instances,
                first_instance,
                vertex_offset,
            } => {
                writer.u8(52);
                writer.u32(*instances);
                writer.u32(*first_instance);
                match vertex_offset {
                    Some(offset) => {
                        writer.bool(true);
                        writer.i32(*offset);
                    }
                    None => writer.bool(false),
                }
                writer.count(draws.len())?;
                for draw in draws {
                    writer.u32(draw.first_index);
                    writer.u32(draw.index_count);
                    writer.i32(draw.vertex_offset);
                }
            }
            Self::WriteBufferMarker {
                stage,
                buffer,
                offset,
                marker,
            } => {
                writer.u8(53);
                writer.u32(*stage);
                writer.u32(buffer.raw());
                writer.u64(*offset);
                writer.u32(*marker);
            }
            Self::BindDescriptorBuffers { buffers } => {
                writer.u8(57);
                put_vec(writer, buffers, |writer, binding| {
                    put_object(writer, binding.buffer);
                    writer.u64(binding.offset);
                    writer.u32(binding.usage);
                    Ok(())
                })?;
            }
            Self::SetDescriptorBufferOffsets {
                bind_point,
                layout,
                sets,
            } => {
                writer.u8(58);
                writer.u32(*bind_point);
                put_object(writer, *layout);
                put_vec(writer, sets, |writer, set| {
                    writer.u32(set.set);
                    put_object(writer, set.buffer);
                    writer.u64(set.offset);
                    put_object(writer, set.layout);
                    Ok(())
                })?;
            }
            Self::SetDeviceMask { mask } => {
                writer.u8(59);
                writer.u32(*mask);
            }
            Self::BindShaders { stages, shaders } => {
                writer.u8(60);
                put_vec(writer, stages, |writer, stage| {
                    writer.u32(*stage);
                    Ok(())
                })?;
                put_vec(writer, shaders, |writer, shader| {
                    writer.u32(shader.raw());
                    Ok(())
                })?;
            }
            Self::SetRayTracingPipelineStackSize { size } => {
                writer.u8(61);
                writer.u32(*size);
            }
            Self::WriteAccelerationStructuresProperties {
                structures,
                query_type,
                pool,
                first,
            } => {
                writer.u8(62);
                put_vec(writer, structures, |writer, structure| {
                    writer.u32(structure.raw());
                    Ok(())
                })?;
                writer.u32(*query_type);
                put_object(writer, *pool);
                writer.u32(*first);
            }
        }
        Ok(())
    }

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(match reader.u8()? {
            0 => Self::BeginRenderPass {
                framebuffer: get_object(reader)?,
                render_pass: get_object(reader)?,
                render_area: get_rect(reader)?,
                subpass_contents: reader.u32()?,
                clear_values: get_vec(reader, get_clear)?,
                attachments: get_vec(reader, get_object)?,
                sample_locations: get_vec(reader, get_pass_locations)?,
            },
            1 => Self::EndRenderPass,
            2 => Self::BeginRendering {
                flags: reader.u32()?,
                layer_count: reader.u32()?,
                area: get_rect(reader)?,
                view_mask: reader.u32()?,
                colors: get_vec(reader, get_attachment)?,
                depth: get_optional_attachment(reader)?,
                stencil: get_optional_attachment(reader)?,
                shading_rate: get_optional_shading_rate(reader)?,
                density_map: get_optional_rate(reader)?,
            },
            3 => Self::EndRendering,
            4 => Self::BindPipeline {
                bind_point: reader.u32()?,
                pipeline: get_object(reader)?,
            },
            5 => Self::BindDescriptorSets {
                bind_point: reader.u32()?,
                layout: get_object(reader)?,
                first_set: reader.u32()?,
                sets: get_vec(reader, get_object)?,
                dynamic_offsets: get_vec(reader, |reader| Ok(reader.u32()?))?,
            },
            6 => Self::BindVertexBuffers {
                first_binding: reader.u32()?,
                buffers: get_vec(reader, get_vertex_binding)?,
            },
            7 => Self::BindIndexBuffer {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                index_type: reader.u32()?,
                size: get_option_u64(reader)?,
            },
            8 => Self::PushConstants {
                layout: get_object(reader)?,
                stages: reader.u32()?,
                offset: reader.u32()?,
                data: get_bytes(reader)?,
            },
            9 => Self::SetViewport {
                first: reader.u32()?,
                counted: reader.bool()?,
                viewports: get_vec(reader, get_viewport)?,
            },
            10 => Self::SetScissor {
                first: reader.u32()?,
                counted: reader.bool()?,
                scissors: get_vec(reader, get_rect)?,
            },
            11 => Self::Draw {
                vertex_count: reader.u32()?,
                instance_count: reader.u32()?,
                first_vertex: reader.u32()?,
                first_instance: reader.u32()?,
            },
            12 => Self::DrawIndexed {
                index_count: reader.u32()?,
                instance_count: reader.u32()?,
                first_index: reader.u32()?,
                vertex_offset: reader.i32()?,
                first_instance: reader.u32()?,
            },
            13 => Self::DrawIndirect {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                draw_count: reader.u32()?,
                stride: reader.u32()?,
                indexed: reader.bool()?,
            },
            14 => Self::Dispatch {
                x: reader.u32()?,
                y: reader.u32()?,
                z: reader.u32()?,
            },
            15 => Self::DispatchIndirect {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
            },
            16 => Self::CopyBuffer {
                source: get_object(reader)?,
                destination: get_object(reader)?,
                regions: get_vec(reader, get_buffer_copy)?,
            },
            17 => Self::CopyBufferImage {
                buffer: get_object(reader)?,
                image: get_object(reader)?,
                layout: reader.u32()?,
                to_image: reader.bool()?,
                regions: get_vec(reader, get_buffer_image_copy)?,
            },
            18 => Self::CopyImage {
                source: get_object(reader)?,
                destination: get_object(reader)?,
                source_layout: reader.u32()?,
                destination_layout: reader.u32()?,
                regions: get_vec(reader, get_image_copy)?,
            },
            19 => Self::BlitImage {
                source: get_object(reader)?,
                destination: get_object(reader)?,
                source_layout: reader.u32()?,
                destination_layout: reader.u32()?,
                filter: reader.u32()?,
                regions: get_vec(reader, get_image_blit)?,
            },
            20 => Self::ClearColorImage {
                image: get_object(reader)?,
                layout: reader.u32()?,
                value: get_clear(reader)?,
                ranges: get_vec(reader, get_range)?,
            },
            21 => Self::ClearDepthStencilImage {
                image: get_object(reader)?,
                layout: reader.u32()?,
                depth: reader.f32()?,
                stencil: reader.u32()?,
                ranges: get_vec(reader, get_range)?,
            },
            22 => Self::Barrier {
                dependency_flags: reader.u32()?,
                sync2: reader.u8()? != 0,
                memory_barriers: get_vec(reader, get_memory_barrier)?,
                buffer_barriers: get_vec(reader, get_buffer_barrier)?,
                image_barriers: get_vec(reader, get_image_barrier)?,
            },
            23 => Self::MarkerBegin {
                name: reader.string()?,
                color: [reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?],
            },
            24 => Self::MarkerEnd,
            25 => Self::InsertLabel {
                name: reader.string()?,
            },
            26 => Self::ExecuteCommands {
                command_buffers: get_vec(reader, |reader| {
                    Ok(Recording {
                        buffer: get_object(reader)?,
                        recording: reader.u32()?,
                    })
                })?,
            },
            27 => Self::NextSubpass {
                subpass_contents: reader.u32()?,
            },
            28 => Self::ResolveImage {
                source: get_object(reader)?,
                destination: get_object(reader)?,
                source_layout: reader.u32()?,
                destination_layout: reader.u32()?,
                regions: get_vec(reader, get_image_resolve)?,
            },
            29 => Self::FillBuffer {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                size: reader.u64()?,
                data: reader.u32()?,
            },
            30 => Self::UpdateBuffer {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                data: get_bytes(reader)?,
            },
            31 => Self::DrawIndirectCount {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                count_buffer: get_object(reader)?,
                count_offset: reader.u64()?,
                max_draw_count: reader.u32()?,
                stride: reader.u32()?,
                indexed: reader.bool()?,
            },
            32 => Self::SetDynamic(DynamicState::decode(reader)?),
            33 => Self::ClearAttachments {
                attachments: get_vec(reader, get_clear_attachment)?,
                rects: get_vec(reader, get_clear_rect)?,
            },
            34 => Self::DrawMeshTasks {
                group_count_x: reader.u32()?,
                group_count_y: reader.u32()?,
                group_count_z: reader.u32()?,
            },
            35 => Self::DrawMeshTasksIndirect {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                draw_count: reader.u32()?,
                stride: reader.u32()?,
            },
            48 => Self::DrawMeshTasksNv {
                task_count: reader.u32()?,
                first_task: reader.u32()?,
            },
            36 => Self::DrawMeshTasksIndirectCount {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                count_buffer: get_object(reader)?,
                count_offset: reader.u64()?,
                max_draw_count: reader.u32()?,
                stride: reader.u32()?,
            },
            37 => Self::DispatchBase {
                base_x: reader.u32()?,
                base_y: reader.u32()?,
                base_z: reader.u32()?,
                group_count_x: reader.u32()?,
                group_count_y: reader.u32()?,
                group_count_z: reader.u32()?,
            },
            38 => Self::TraceRays {
                raygen: get_sbt_region(reader)?,
                miss: get_sbt_region(reader)?,
                hit: get_sbt_region(reader)?,
                callable: get_sbt_region(reader)?,
                width: reader.u32()?,
                height: reader.u32()?,
                depth: reader.u32()?,
            },
            56 => Self::TraceRaysIndirect {
                raygen: get_sbt_region(reader)?,
                miss: get_sbt_region(reader)?,
                hit: get_sbt_region(reader)?,
                callable: get_sbt_region(reader)?,
                dispatch: get_buffer_slice(reader)?,
            },
            63 => Self::TraceRaysIndirect2 {
                dispatch: get_buffer_slice(reader)?,
            },
            39 => Self::PushDescriptorSet {
                bind_point: reader.u32()?,
                layout: get_object(reader)?,
                set: reader.u32()?,
                bindings: get_vec(
                    reader,
                    crate::vulkan::object::DescriptorBindingContent::decode,
                )?,
            },
            40 => Self::ResetQueryPool {
                pool: get_object(reader)?,
                first: reader.u32()?,
                count: reader.u32()?,
            },
            41 => Self::BeginQuery {
                pool: get_object(reader)?,
                query: reader.u32()?,
                flags: reader.u32()?,
                index: reader.u32()?,
            },
            42 => Self::EndQuery {
                pool: get_object(reader)?,
                query: reader.u32()?,
                index: reader.u32()?,
            },
            43 => Self::WriteTimestamp {
                stage: reader.u64()?,
                pool: get_object(reader)?,
                query: reader.u32()?,
                sync2: reader.u8()? != 0,
            },
            44 => Self::CopyQueryPoolResults {
                pool: get_object(reader)?,
                first: reader.u32()?,
                count: reader.u32()?,
                destination: get_object(reader)?,
                offset: reader.u64()?,
                stride: reader.u64()?,
                flags: reader.u32()?,
            },
            45 => Self::SetEvent {
                event: get_object(reader)?,
                sync2: reader.bool()?,
                dependency: get_dependency(reader)?,
            },
            46 => Self::ResetEvent {
                event: get_object(reader)?,
                stage: reader.u64()?,
                sync2: reader.bool()?,
            },
            47 => Self::WaitEvents {
                sync2: reader.bool()?,
                events: get_vec(reader, get_object)?,
                dependencies: get_vec(reader, get_dependency)?,
            },
            49 => Self::ConditionalRenderingBegin {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                flags: reader.u32()?,
            },
            50 => Self::ConditionalRenderingEnd,
            51 => {
                let instances = reader.u32()?;
                let first_instance = reader.u32()?;
                let count = reader.count()?;
                let mut draws = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    draws.push(MultiDraw {
                        first: reader.u32()?,
                        count: reader.u32()?,
                    });
                }
                Self::DrawMulti {
                    draws,
                    instances,
                    first_instance,
                }
            }
            52 => {
                let instances = reader.u32()?;
                let first_instance = reader.u32()?;
                let vertex_offset = if reader.bool()? {
                    Some(reader.i32()?)
                } else {
                    None
                };
                let count = reader.count()?;
                let mut draws = Vec::with_capacity(count.min(64));
                for _ in 0..count {
                    draws.push(MultiDrawIndexed {
                        first_index: reader.u32()?,
                        index_count: reader.u32()?,
                        vertex_offset: reader.i32()?,
                    });
                }
                Self::DrawMultiIndexed {
                    draws,
                    instances,
                    first_instance,
                    vertex_offset,
                }
            }
            53 => Self::WriteBufferMarker {
                stage: reader.u32()?,
                buffer: ObjectId::from_raw(reader.u32()?),
                offset: reader.u64()?,
                marker: reader.u32()?,
            },
            54 => Self::BuildAccelerationStructures {
                builds: get_vec(reader, get_build)?,
            },
            55 => Self::CopyAccelerationStructure {
                source: get_object(reader)?,
                destination: get_object(reader)?,
                mode: reader.u32()?,
            },
            57 => Self::BindDescriptorBuffers {
                buffers: get_vec(reader, |reader| {
                    Ok(DescriptorBufferBinding {
                        buffer: get_object(reader)?,
                        offset: reader.u64()?,
                        usage: reader.u32()?,
                    })
                })?,
            },
            58 => Self::SetDescriptorBufferOffsets {
                bind_point: reader.u32()?,
                layout: get_object(reader)?,
                sets: get_vec(reader, |reader| {
                    Ok(DescriptorBufferSet {
                        set: reader.u32()?,
                        buffer: get_object(reader)?,
                        offset: reader.u64()?,
                        layout: get_object(reader)?,
                    })
                })?,
            },
            59 => Self::SetDeviceMask {
                mask: reader.u32()?,
            },
            60 => Self::BindShaders {
                stages: get_vec(reader, |reader| Ok(reader.u32()?))?,
                shaders: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            },
            61 => Self::SetRayTracingPipelineStackSize {
                size: reader.u32()?,
            },
            62 => Self::WriteAccelerationStructuresProperties {
                structures: get_vec(reader, get_object)?,
                query_type: reader.u32()?,
                pool: get_object(reader)?,
                first: reader.u32()?,
            },
            value => {
                return Err(Error::UnknownTag {
                    kind: "command",
                    value: u32::from(value),
                });
            }
        })
    }
}

impl std::fmt::Display for Command {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::BeginRenderPass {
                framebuffer,
                render_pass,
                render_area,
                attachments,
                ..
            } => {
                write!(
                    formatter,
                    "BeginRenderPass(#{framebuffer}, #{render_pass}, {}x{} at {},{})",
                    render_area.extent[0],
                    render_area.extent[1],
                    render_area.offset[0],
                    render_area.offset[1]
                )?;
                if !attachments.is_empty() {
                    write!(formatter, " with {} attachment views", attachments.len())?;
                }
                Ok(())
            }
            Self::NextSubpass { subpass_contents } => {
                write!(formatter, "NextSubpass({subpass_contents})")
            }
            Self::EndRenderPass => formatter.write_str("EndRenderPass"),
            Self::BeginRendering {
                area,
                colors,
                depth,
                stencil,
                ..
            } => write!(
                formatter,
                "BeginRendering({}x{} at {},{}, {} color, depth {}, stencil {})",
                area.extent[0],
                area.extent[1],
                area.offset[0],
                area.offset[1],
                colors.len(),
                depth.is_some(),
                stencil.is_some()
            ),
            Self::EndRendering => formatter.write_str("EndRendering"),
            Self::BindPipeline {
                bind_point,
                pipeline,
            } => write!(formatter, "BindPipeline({bind_point}, #{pipeline})"),
            Self::BindDescriptorSets {
                bind_point,
                layout,
                first_set,
                sets,
                dynamic_offsets,
            } => write!(
                formatter,
                "BindDescriptorSets({bind_point}, #{layout}, {first_set}, {:?}, {} offsets)",
                sets.iter().map(|set| set.raw()).collect::<Vec<_>>(),
                dynamic_offsets.len()
            ),
            Self::BindVertexBuffers {
                first_binding,
                buffers,
            } => write!(
                formatter,
                "BindVertexBuffers({first_binding}, {})",
                buffers
                    .iter()
                    .enumerate()
                    .map(|(index, binding)| format!(
                        "{}:#{}@{}{}{}",
                        first_binding + index as u32,
                        binding.buffer,
                        binding.offset,
                        binding
                            .size
                            .map(|size| format!(" size={size}"))
                            .unwrap_or_default(),
                        binding
                            .stride
                            .map(|stride| format!(" stride={stride}"))
                            .unwrap_or_default()
                    ))
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            Self::BindIndexBuffer {
                buffer,
                offset,
                index_type,
                size,
            } => write!(
                formatter,
                "BindIndexBuffer(#{buffer}, {offset}, {index_type}, {size:?})"
            ),
            Self::PushConstants {
                layout,
                stages,
                offset,
                data,
            } => write!(
                formatter,
                "PushConstants(#{layout}, {stages:#x}, {offset}, {} bytes)",
                data.len()
            ),
            Self::SetViewport {
                first,
                viewports,
                counted,
            } => write!(
                formatter,
                "SetViewport({first}, {} viewports, counted {counted})",
                viewports.len()
            ),
            Self::SetScissor {
                first,
                scissors,
                counted,
            } => write!(
                formatter,
                "SetScissor({first}, {} scissors, counted {counted})",
                scissors.len()
            ),
            Self::Draw {
                vertex_count,
                instance_count,
                first_vertex,
                first_instance,
            } => write!(
                formatter,
                "Draw({vertex_count} vertices, {instance_count} instances, first {first_vertex}, base {first_instance})"
            ),
            Self::DrawIndexed {
                index_count,
                instance_count,
                first_index,
                vertex_offset,
                first_instance,
            } => write!(
                formatter,
                "DrawIndexed({index_count} indices, {instance_count} instances, first {first_index}, vertex {vertex_offset}, base {first_instance})"
            ),
            Self::DrawIndirect {
                buffer,
                offset,
                draw_count,
                stride,
                indexed,
            } => write!(
                formatter,
                "DrawIndirect(#{buffer}, {offset}, {draw_count} draws, stride {stride}, indexed {indexed})"
            ),
            Self::DrawIndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
                indexed,
            } => write!(
                formatter,
                "DrawIndirectCount(#{buffer}, {offset}, #{count_buffer} + {count_offset}, max {max_draw_count}, stride {stride}, indexed {indexed})"
            ),
            Self::Dispatch { x, y, z } => write!(formatter, "Dispatch({x}, {y}, {z})"),
            Self::DispatchIndirect { buffer, offset } => {
                write!(formatter, "DispatchIndirect(#{buffer}, {offset})")
            }
            Self::DispatchBase {
                base_x,
                base_y,
                base_z,
                group_count_x,
                group_count_y,
                group_count_z,
            } => write!(
                formatter,
                "DispatchBase({base_x}, {base_y}, {base_z}, {group_count_x}, {group_count_y}, {group_count_z})"
            ),
            Self::CopyBuffer {
                source,
                destination,
                regions,
            } => write!(
                formatter,
                "CopyBuffer(#{source}, #{destination}, {} regions)",
                regions.len()
            ),
            Self::CopyBufferImage {
                buffer,
                image,
                to_image,
                regions,
                ..
            } => write!(
                formatter,
                "CopyBufferImage(#{buffer}, #{image}, to image {to_image}, {} regions)",
                regions.len()
            ),
            Self::CopyImage {
                source,
                destination,
                regions,
                ..
            } => write!(
                formatter,
                "CopyImage(#{source}, #{destination}, {} regions)",
                regions.len()
            ),
            Self::BlitImage {
                source,
                destination,
                filter,
                regions,
                ..
            } => write!(
                formatter,
                "BlitImage(#{source}, #{destination}, filter {filter}, {} regions)",
                regions.len()
            ),
            Self::ResolveImage {
                source,
                destination,
                regions,
                ..
            } => write!(
                formatter,
                "ResolveImage(#{source}, #{destination}, {} regions)",
                regions.len()
            ),
            Self::ClearColorImage {
                image,
                value,
                ranges,
                ..
            } => write!(
                formatter,
                "ClearColorImage(#{image}, {value:?}, {} ranges)",
                ranges.len()
            ),
            Self::ClearDepthStencilImage {
                image,
                depth,
                stencil,
                ranges,
                ..
            } => write!(
                formatter,
                "ClearDepthStencilImage(#{image}, depth {depth}, stencil {stencil}, {} ranges)",
                ranges.len()
            ),
            Self::FillBuffer {
                buffer,
                offset,
                size,
                data,
            } => write!(
                formatter,
                "FillBuffer(#{buffer}, {offset}, {size}, {data:#x})"
            ),
            Self::UpdateBuffer {
                buffer,
                offset,
                data,
            } => write!(
                formatter,
                "UpdateBuffer(#{buffer}, {offset}, {} bytes)",
                data.len()
            ),
            Self::Barrier {
                memory_barriers,
                buffer_barriers,
                image_barriers,
                ..
            } => write!(
                formatter,
                "PipelineBarrier({} buffers, {} images, {} memory)",
                buffer_barriers.len(),
                image_barriers.len(),
                memory_barriers.len()
            ),
            Self::MarkerBegin { name, .. } => write!(formatter, "MarkerBegin({name})"),
            Self::MarkerEnd => formatter.write_str("MarkerEnd"),
            Self::InsertLabel { name } => write!(formatter, "InsertLabel({name})"),
            Self::ExecuteCommands { command_buffers } => write!(
                formatter,
                "ExecuteCommands({} command buffers)",
                command_buffers.len()
            ),
            Self::SetDynamic(state) => write!(formatter, "SetDynamic({})", state.kind().name()),
            Self::ClearAttachments { attachments, rects } => write!(
                formatter,
                "ClearAttachments({} attachments, {} rects)",
                attachments.len(),
                rects.len()
            ),
            Self::DrawMeshTasks {
                group_count_x,
                group_count_y,
                group_count_z,
            } => write!(
                formatter,
                "DrawMeshTasks({group_count_x}, {group_count_y}, {group_count_z})"
            ),
            Self::DrawMeshTasksNv {
                task_count,
                first_task,
            } => write!(
                formatter,
                "DrawMeshTasksNv({task_count}, first {first_task})"
            ),
            Self::DrawMeshTasksIndirect {
                buffer,
                offset,
                draw_count,
                stride,
            } => write!(
                formatter,
                "DrawMeshTasksIndirect(#{buffer}, {offset}, {draw_count}, stride {stride})"
            ),
            Self::DrawMeshTasksIndirectCount {
                buffer,
                offset,
                count_buffer,
                count_offset,
                max_draw_count,
                stride,
            } => write!(
                formatter,
                "DrawMeshTasksIndirectCount(#{buffer}, {offset}, #{count_buffer} + {count_offset}, max {max_draw_count}, stride {stride})"
            ),
            Self::TraceRays {
                width,
                height,
                depth,
                raygen,
                ..
            } => write!(
                formatter,
                "TraceRays({width}, {height}, {depth}, raygen #{})",
                raygen.buffer
            ),
            Self::TraceRaysIndirect {
                dispatch, raygen, ..
            } => write!(
                formatter,
                "TraceRaysIndirect(#{}, +{}, raygen #{})",
                dispatch.buffer, dispatch.offset, raygen.buffer
            ),
            Self::TraceRaysIndirect2 { dispatch } => write!(
                formatter,
                "TraceRaysIndirect2(#{}, +{})",
                dispatch.buffer, dispatch.offset
            ),
            Self::BuildAccelerationStructures { builds } => {
                write!(formatter, "BuildAccelerationStructures(")?;
                for (index, build) in builds.iter().enumerate() {
                    if index > 0 {
                        write!(formatter, ", ")?;
                    }
                    write!(formatter, "#{}", build.destination)?;
                }
                write!(formatter, ")")
            }
            Self::CopyAccelerationStructure {
                source,
                destination,
                mode,
            } => write!(
                formatter,
                "CopyAccelerationStructure(#{source} to #{destination}, {})",
                crate::vulkan::names::acceleration_structure_copy_mode(*mode).unwrap_or("unknown")
            ),
            Self::PushDescriptorSet {
                bind_point,
                layout,
                set,
                bindings,
            } => write!(
                formatter,
                "PushDescriptorSet({bind_point}, #{layout}, {set}, {} bindings)",
                bindings.len()
            ),
            Self::ResetQueryPool { pool, first, count } => {
                write!(formatter, "ResetQueryPool(#{pool}, {first}, {count})")
            }
            Self::BeginQuery {
                pool,
                query,
                flags,
                index,
            } => write!(
                formatter,
                "BeginQuery(#{pool}, {query}, {flags:#x}, index {index})"
            ),
            Self::EndQuery { pool, query, index } => {
                write!(formatter, "EndQuery(#{pool}, {query}, index {index})")
            }
            Self::WriteTimestamp {
                stage,
                pool,
                query,
                sync2,
            } => write!(
                formatter,
                "WriteTimestamp(#{pool}, {query}, stage {stage:#x}, sync2 {sync2})"
            ),
            Self::CopyQueryPoolResults {
                pool,
                first,
                count,
                destination,
                offset,
                stride,
                flags,
            } => write!(
                formatter,
                "CopyQueryPoolResults(#{pool}, {first}, {count}, #{destination}, {offset}, stride {stride}, {flags:#x})"
            ),
            Self::SetEvent { event, sync2, .. } => {
                write!(formatter, "SetEvent(#{event}, sync2 {sync2})")
            }
            Self::ResetEvent { event, sync2, .. } => {
                write!(formatter, "ResetEvent(#{event}, sync2 {sync2})")
            }
            Self::WaitEvents {
                events,
                dependencies,
                sync2,
            } => write!(
                formatter,
                "WaitEvents({:?}, {} dependencies, sync2 {sync2})",
                events.iter().map(|event| event.raw()).collect::<Vec<_>>(),
                dependencies.len()
            ),
            Self::ConditionalRenderingBegin {
                buffer,
                offset,
                flags,
            } => write!(
                formatter,
                "BeginConditionalRendering(#{buffer}, {offset}, {flags:#x})"
            ),
            Self::ConditionalRenderingEnd => formatter.write_str("EndConditionalRendering"),
            Self::DrawMulti {
                draws,
                instances,
                first_instance,
            } => write!(
                formatter,
                "DrawMulti({} draws, {instances} instances, base {first_instance})",
                draws.len()
            ),
            Self::DrawMultiIndexed {
                draws,
                instances,
                first_instance,
                vertex_offset,
            } => write!(
                formatter,
                "DrawMultiIndexed({} draws, {instances} instances, base {first_instance}, vertex {vertex_offset:?})",
                draws.len()
            ),
            Self::WriteBufferMarker {
                stage,
                buffer,
                offset,
                marker,
            } => write!(
                formatter,
                "WriteBufferMarker({stage}, #{buffer}, {offset}, {marker:#x})"
            ),
            Self::BindDescriptorBuffers { buffers } => write!(
                formatter,
                "BindDescriptorBuffers({} buffers: {})",
                buffers.len(),
                buffers
                    .iter()
                    .map(|binding| format!("#{} +{}", binding.buffer, binding.offset))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::SetDescriptorBufferOffsets {
                bind_point,
                layout,
                sets,
            } => write!(
                formatter,
                "SetDescriptorBufferOffsets({bind_point}, #{layout}, {} sets: {})",
                sets.len(),
                sets.iter()
                    .map(|set| format!(
                        "{}:#{} +{} as #{}",
                        set.set, set.buffer, set.offset, set.layout
                    ))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::SetDeviceMask { mask } => write!(formatter, "SetDeviceMask({mask:#x})"),
            Self::BindShaders { stages, shaders } => write!(
                formatter,
                "BindShaders({})",
                stages
                    .iter()
                    .zip(shaders.iter())
                    .map(|(stage, shader)| {
                        if shader.is_none() {
                            format!("{stage:#x}:-")
                        } else {
                            format!("{stage:#x}=#{}", shader.raw())
                        }
                    })
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            Self::SetRayTracingPipelineStackSize { size } => {
                write!(formatter, "SetRayTracingPipelineStackSize({size})")
            }
            Self::WriteAccelerationStructuresProperties {
                structures,
                query_type,
                pool,
                first,
            } => write!(
                formatter,
                "WriteAccelerationStructuresProperties({} structures, type {query_type}, #{pool} from {first})",
                structures.len()
            ),
        }
    }
}
