use lampas_core::ObjectId;
use lampas_core::binary::{Reader, Writer};
use lampas_image::ClearValue;

use crate::codec::{
    get_bytes, get_clear, get_ints, get_option_u64, get_uints, get_vec, put_clear, put_ints,
    put_option_u64, put_uints, put_vec,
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

pub mod tag {
    pub const BEGIN_RENDER_PASS: u8 = 0;
    pub const END_RENDER_PASS: u8 = 1;
    pub const BEGIN_RENDERING: u8 = 2;
    pub const END_RENDERING: u8 = 3;
    pub const BIND_PIPELINE: u8 = 4;
    pub const BIND_DESCRIPTOR_SETS: u8 = 5;
    pub const BIND_VERTEX_BUFFERS: u8 = 6;
    pub const BIND_INDEX_BUFFER: u8 = 7;
    pub const PUSH_CONSTANTS: u8 = 8;
    pub const SET_VIEWPORT: u8 = 9;
    pub const SET_SCISSOR: u8 = 10;
    pub const DRAW: u8 = 11;
    pub const DRAW_INDEXED: u8 = 12;
    pub const DRAW_INDIRECT: u8 = 13;
    pub const DISPATCH: u8 = 14;
    pub const DISPATCH_INDIRECT: u8 = 15;
    pub const COPY_BUFFER: u8 = 16;
    pub const COPY_BUFFER_IMAGE: u8 = 17;
    pub const COPY_IMAGE: u8 = 18;
    pub const BLIT_IMAGE: u8 = 19;
    pub const CLEAR_COLOR_IMAGE: u8 = 20;
    pub const CLEAR_DEPTH_STENCIL_IMAGE: u8 = 21;
    pub const BARRIER: u8 = 22;
    pub const MARKER_BEGIN: u8 = 23;
    pub const MARKER_END: u8 = 24;
    pub const INSERT_LABEL: u8 = 25;
    pub const EXECUTE_COMMANDS: u8 = 26;
    pub const NEXT_SUBPASS: u8 = 27;
    pub const RESOLVE_IMAGE: u8 = 28;
    pub const FILL_BUFFER: u8 = 29;
    pub const UPDATE_BUFFER: u8 = 30;
    pub const DRAW_INDIRECT_COUNT: u8 = 31;
    pub const SET_DYNAMIC: u8 = 32;
    pub const CLEAR_ATTACHMENTS: u8 = 33;
    pub const DRAW_MESH_TASKS: u8 = 34;
    pub const DRAW_MESH_TASKS_INDIRECT: u8 = 35;
    pub const DRAW_MESH_TASKS_INDIRECT_COUNT: u8 = 36;
    pub const DISPATCH_BASE: u8 = 37;
    pub const TRACE_RAYS: u8 = 38;
    pub const PUSH_DESCRIPTOR_SET: u8 = 39;
    pub const RESET_QUERY_POOL: u8 = 40;
    pub const BEGIN_QUERY: u8 = 41;
    pub const END_QUERY: u8 = 42;
    pub const WRITE_TIMESTAMP: u8 = 43;
    pub const COPY_QUERY_POOL_RESULTS: u8 = 44;
    pub const SET_EVENT: u8 = 45;
    pub const RESET_EVENT: u8 = 46;
    pub const WAIT_EVENTS: u8 = 47;
    pub const DRAW_MESH_TASKS_NV: u8 = 48;
    pub const CONDITIONAL_RENDERING_BEGIN: u8 = 49;
    pub const CONDITIONAL_RENDERING_END: u8 = 50;
    pub const DRAW_MULTI: u8 = 51;
    pub const DRAW_MULTI_INDEXED: u8 = 52;
    pub const WRITE_BUFFER_MARKER: u8 = 53;
    pub const BUILD_ACCELERATION_STRUCTURES: u8 = 54;
    pub const COPY_ACCELERATION_STRUCTURE: u8 = 55;
    pub const TRACE_RAYS_INDIRECT: u8 = 56;
    pub const BIND_DESCRIPTOR_BUFFERS: u8 = 57;
    pub const SET_DESCRIPTOR_BUFFER_OFFSETS: u8 = 58;
    pub const SET_DEVICE_MASK: u8 = 59;
    pub const BIND_SHADERS: u8 = 60;
    pub const SET_RAY_TRACING_PIPELINE_STACK_SIZE: u8 = 61;
    pub const WRITE_ACCELERATION_STRUCTURES_PROPERTIES: u8 = 62;
    pub const TRACE_RAYS_INDIRECT2: u8 = 63;
    pub const COPY_MEMORY: u8 = 64;
    pub const COPY_MEMORY_IMAGE: u8 = 65;
    pub const FILL_MEMORY: u8 = 66;
    pub const UPDATE_MEMORY: u8 = 67;
    pub const COPY_QUERY_POOL_RESULTS_MEMORY: u8 = 68;
    pub const WRITE_MEMORY_MARKER: u8 = 69;
}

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
    CopyMemory {
        regions: Vec<MemoryCopy>,
    },
    CopyMemoryImage {
        image: ObjectId,
        to_image: bool,
        regions: Vec<MemoryImageCopy>,
    },
    FillMemory {
        destination: BufferSlice,
        size: u64,
        data: u32,
    },
    UpdateMemory {
        destination: BufferSlice,
        data: Vec<u8>,
    },
    CopyQueryPoolResultsMemory {
        pool: ObjectId,
        first: u32,
        count: u32,
        destination: BufferSlice,
        stride: u64,
        flags: u32,
    },
    WriteMemoryMarker {
        stage: u64,
        destination: BufferSlice,
        marker: u32,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryCopy {
    pub source: BufferSlice,
    pub source_size: u64,
    pub source_flags: u32,
    pub destination: BufferSlice,
    pub destination_size: u64,
    pub destination_flags: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct MemoryImageCopy {
    pub buffer: BufferSlice,
    pub size: u64,
    pub flags: u32,
    pub buffer_row_length: u32,
    pub buffer_image_height: u32,
    pub image_subresource: SubresourceLayers,
    pub image_layout: u32,
    pub image_offset: [i32; 3],
    pub image_extent: [u32; 3],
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

pub fn put_object(writer: &mut Writer, id: ObjectId) {
    writer.u32(id.raw());
}

fn get_object(reader: &mut Reader<'_>) -> Result<ObjectId> {
    Ok(ObjectId::from_raw(reader.u32()?))
}

pub fn put_optional_object(writer: &mut Writer, id: Option<ObjectId>) {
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

pub fn put_rect(writer: &mut Writer, rect: &Rect) {
    put_ints(writer, &rect.offset);
    put_uints(writer, &rect.extent);
}

fn get_rect(reader: &mut Reader<'_>) -> Result<Rect> {
    Ok(Rect {
        offset: get_ints(reader)?,
        extent: get_uints(reader)?,
    })
}

pub fn put_viewport(writer: &mut Writer, viewport: &Viewport) {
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

pub fn put_range(writer: &mut Writer, range: &SubresourceRange) {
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

pub fn put_layers(writer: &mut Writer, layers: &SubresourceLayers) {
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

pub fn put_attachment(writer: &mut Writer, attachment: &Attachment) {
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

pub fn put_optional_attachment(writer: &mut Writer, attachment: &Option<Attachment>) {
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

pub fn put_optional_rate(writer: &mut Writer, attachment: &Option<RateAttachment>) {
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

pub fn put_optional_shading_rate(writer: &mut Writer, attachment: &Option<ShadingRateAttachment>) {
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

pub fn put_pass_locations(writer: &mut Writer, locations: &PassSampleLocations) -> Result<()> {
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

pub fn put_memory_barrier(writer: &mut Writer, barrier: &MemoryBarrier) {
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

pub fn put_buffer_barrier(writer: &mut Writer, barrier: &BufferBarrier) {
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

pub fn put_image_barrier(writer: &mut Writer, barrier: &ImageBarrier) {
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

pub fn put_buffer_copy(writer: &mut Writer, region: &BufferCopy) {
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

pub fn put_buffer_image_copy(writer: &mut Writer, region: &BufferImageCopy) {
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

pub fn put_image_copy(writer: &mut Writer, region: &ImageCopy) {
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

pub fn put_image_blit(writer: &mut Writer, region: &ImageBlit) {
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

pub fn put_image_resolve(writer: &mut Writer, region: &ImageResolve) {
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

pub fn put_memory_copy(writer: &mut Writer, region: &MemoryCopy) {
    put_buffer_slice(writer, &region.source);
    writer.u64(region.source_size);
    writer.u32(region.source_flags);
    put_buffer_slice(writer, &region.destination);
    writer.u64(region.destination_size);
    writer.u32(region.destination_flags);
}

fn get_memory_copy(reader: &mut Reader<'_>) -> Result<MemoryCopy> {
    Ok(MemoryCopy {
        source: get_buffer_slice(reader)?,
        source_size: reader.u64()?,
        source_flags: reader.u32()?,
        destination: get_buffer_slice(reader)?,
        destination_size: reader.u64()?,
        destination_flags: reader.u32()?,
    })
}

pub fn put_memory_image_copy(writer: &mut Writer, region: &MemoryImageCopy) {
    put_buffer_slice(writer, &region.buffer);
    writer.u64(region.size);
    writer.u32(region.flags);
    writer.u32(region.buffer_row_length);
    writer.u32(region.buffer_image_height);
    put_layers(writer, &region.image_subresource);
    writer.u32(region.image_layout);
    put_ints(writer, &region.image_offset);
    put_uints(writer, &region.image_extent);
}

fn get_memory_image_copy(reader: &mut Reader<'_>) -> Result<MemoryImageCopy> {
    Ok(MemoryImageCopy {
        buffer: get_buffer_slice(reader)?,
        size: reader.u64()?,
        flags: reader.u32()?,
        buffer_row_length: reader.u32()?,
        buffer_image_height: reader.u32()?,
        image_subresource: get_layers(reader)?,
        image_layout: reader.u32()?,
        image_offset: get_ints(reader)?,
        image_extent: get_uints(reader)?,
    })
}

pub fn put_sbt_region(writer: &mut Writer, region: &SbtRegion) {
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

pub fn put_vertex_binding(writer: &mut Writer, binding: &VertexBufferBinding) {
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

pub fn put_buffer_slice(writer: &mut Writer, slice: &BufferSlice) {
    put_object(writer, slice.buffer);
    writer.u64(slice.offset);
}

fn get_buffer_slice(reader: &mut Reader<'_>) -> Result<BufferSlice> {
    Ok(BufferSlice {
        buffer: get_object(reader)?,
        offset: reader.u64()?,
    })
}

pub fn put_optional_slice(writer: &mut Writer, slice: &Option<BufferSlice>) {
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

pub fn put_build_range(writer: &mut Writer, range: &BuildRange) {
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

pub fn put_geometry(writer: &mut Writer, geometry: &BuildGeometry) {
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

pub fn put_build_ranges(writer: &mut Writer, ranges: &BuildRanges) -> Result<()> {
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

pub fn put_clear_attachment(writer: &mut Writer, attachment: &ClearAttachment) {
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

pub fn put_clear_rect(writer: &mut Writer, clear: &ClearRect) {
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

pub fn put_dependency(writer: &mut Writer, dependency: &EventDependency) -> Result<()> {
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

fn heap_vec<T>(items: &Vec<T>) -> u64 {
    (items.capacity() as u64).saturating_mul(std::mem::size_of::<T>() as u64)
}

impl EventDependency {
    pub fn deep_bytes(&self) -> u64 {
        (std::mem::size_of::<Self>() as u64)
            .saturating_add(heap_vec(&self.memory_barriers))
            .saturating_add(heap_vec(&self.buffer_barriers))
            .saturating_add(heap_vec(&self.image_barriers))
    }
}

impl PassSampleLocations {
    pub fn deep_bytes(&self) -> u64 {
        (std::mem::size_of::<Self>() as u64).saturating_add(heap_vec(&self.locations))
    }
}

impl BuildRanges {
    pub fn deep_bytes(&self) -> u64 {
        match self {
            Self::Direct(ranges) => heap_vec(ranges),
            Self::Indirect {
                max_primitive_counts,
                ..
            } => heap_vec(max_primitive_counts),
        }
    }
}

impl AccelerationStructureBuild {
    pub fn deep_bytes(&self) -> u64 {
        (std::mem::size_of::<Self>() as u64)
            .saturating_add(heap_vec(&self.geometries))
            .saturating_add(self.ranges.deep_bytes())
    }
}

impl crate::vulkan::object::DescriptorBindingContent {
    pub fn deep_bytes(&self) -> u64 {
        let heap = match &self.content {
            crate::vulkan::object::DescriptorContent::InlineUniform { bytes } => heap_vec(bytes),
            _ => 0,
        };
        (std::mem::size_of::<Self>() as u64).saturating_add(heap)
    }
}

impl DynamicState {
    pub fn deep_bytes(&self) -> u64 {
        let heap = match self {
            Self::ColorWriteEnable { enables } => heap_vec(enables),
            Self::ColorBlendEnable { masks, .. } => heap_vec(masks),
            Self::ColorBlendEquation { equations, .. } => heap_vec(equations),
            Self::SampleLocations { locations, .. } => heap_vec(locations),
            Self::RenderingAttachmentLocations(locations) => heap_vec(locations),
            Self::SampleMask { masks, .. } => heap_vec(masks),
            Self::ColorWriteMask { masks, .. } => heap_vec(masks),
            Self::VertexInput {
                bindings,
                attributes,
            } => heap_vec(bindings).saturating_add(heap_vec(attributes)),
            Self::RenderingInputAttachmentIndices { color, .. } => heap_vec(color),
            Self::ColorBlendAdvanced { states, .. } => heap_vec(states),
            Self::DiscardRectangle { rectangles, .. } => heap_vec(rectangles),
            Self::ExclusiveScissor { rectangles, .. } => heap_vec(rectangles),
            Self::ExclusiveScissorEnable { enables, .. } => heap_vec(enables),
            Self::ViewportWScaling { scalings, .. } => heap_vec(scalings),
            Self::CoarseSampleOrder { customs, .. } => {
                customs.iter().fold(heap_vec(customs), |total, custom| {
                    total.saturating_add(heap_vec(&custom.locations))
                })
            }
            Self::CoverageModulationTable(values) => heap_vec(values),
            Self::CullMode(_)
            | Self::FrontFace(_)
            | Self::PrimitiveTopology(_)
            | Self::PrimitiveRestartEnable(_)
            | Self::DepthTestEnable(_)
            | Self::DepthWriteEnable(_)
            | Self::DepthCompareOp(_)
            | Self::DepthBoundsTestEnable(_)
            | Self::DepthBias { .. }
            | Self::DepthBiasEnable(_)
            | Self::StencilTestEnable(_)
            | Self::StencilOp { .. }
            | Self::StencilCompareMask { .. }
            | Self::StencilWriteMask { .. }
            | Self::StencilReference { .. }
            | Self::RasterizerDiscardEnable(_)
            | Self::BlendConstants(_)
            | Self::LogicOp(_)
            | Self::LineWidth(_)
            | Self::DepthBounds { .. }
            | Self::DepthBias2 { .. }
            | Self::AlphaToCoverageEnable(_)
            | Self::LogicOpEnable(_)
            | Self::PatchControlPoints(_)
            | Self::TessellationDomainOrigin(_)
            | Self::DepthClipEnable(_)
            | Self::DepthClipNegativeOneToOne(_)
            | Self::LineStipple { .. }
            | Self::SampleLocationsEnable(_)
            | Self::FragmentShadingRate { .. }
            | Self::DiscardRectangleEnable(_)
            | Self::DiscardRectangleMode(_)
            | Self::ViewportWScalingEnable(_)
            | Self::CoverageModulationMode(_)
            | Self::CoverageModulationTableEnable(_)
            | Self::CoverageReductionMode(_)
            | Self::PolygonMode(_)
            | Self::RasterizationSamples(_)
            | Self::AlphaToOneEnable(_)
            | Self::ProvokingVertexMode(_)
            | Self::LineRasterizationMode(_)
            | Self::LineStippleEnable(_)
            | Self::DepthClampEnable(_)
            | Self::RasterizationStream(_)
            | Self::ConservativeRasterizationMode(_)
            | Self::ExtraPrimitiveOverestimationSize(_) => 0,
        };
        (std::mem::size_of::<Self>() as u64).saturating_add(heap)
    }
}

impl Command {
    pub fn deep_bytes(&self) -> u64 {
        let heap = match self {
            Self::BeginRenderPass {
                clear_values,
                attachments,
                sample_locations,
                ..
            } => sample_locations.iter().fold(
                heap_vec(clear_values)
                    .saturating_add(heap_vec(attachments))
                    .saturating_add(heap_vec(sample_locations)),
                |total, sample| total.saturating_add(heap_vec(&sample.locations)),
            ),
            Self::BeginRendering { colors, .. } => heap_vec(colors),
            Self::BindDescriptorSets {
                sets,
                dynamic_offsets,
                ..
            } => heap_vec(sets).saturating_add(heap_vec(dynamic_offsets)),
            Self::BindVertexBuffers { buffers, .. } => heap_vec(buffers),
            Self::PushConstants { data, .. } => heap_vec(data),
            Self::SetViewport { viewports, .. } => heap_vec(viewports),
            Self::SetScissor { scissors, .. } => heap_vec(scissors),
            Self::CopyBuffer { regions, .. } => heap_vec(regions),
            Self::CopyBufferImage { regions, .. } => heap_vec(regions),
            Self::CopyImage { regions, .. } => heap_vec(regions),
            Self::BlitImage { regions, .. } => heap_vec(regions),
            Self::ResolveImage { regions, .. } => heap_vec(regions),
            Self::ClearColorImage { ranges, .. } => heap_vec(ranges),
            Self::ClearDepthStencilImage { ranges, .. } => heap_vec(ranges),
            Self::UpdateBuffer { data, .. } => heap_vec(data),
            Self::Barrier {
                memory_barriers,
                buffer_barriers,
                image_barriers,
                ..
            } => heap_vec(memory_barriers)
                .saturating_add(heap_vec(buffer_barriers))
                .saturating_add(heap_vec(image_barriers)),
            Self::MarkerBegin { name, .. } => name.capacity() as u64,
            Self::InsertLabel { name } => name.capacity() as u64,
            Self::ExecuteCommands { command_buffers } => heap_vec(command_buffers),
            Self::SetDynamic(state) => state.deep_bytes(),
            Self::ClearAttachments {
                attachments, rects, ..
            } => heap_vec(attachments).saturating_add(heap_vec(rects)),
            Self::BuildAccelerationStructures { builds } => {
                builds.iter().fold(0u64, |total, build| {
                    total.saturating_add(build.deep_bytes())
                })
            }
            Self::PushDescriptorSet { bindings, .. } => {
                bindings.iter().fold(0u64, |total, binding| {
                    total.saturating_add(binding.deep_bytes())
                })
            }
            Self::SetEvent { dependency, .. } => dependency.deep_bytes(),
            Self::WaitEvents {
                events,
                dependencies,
                ..
            } => dependencies
                .iter()
                .fold(heap_vec(events), |total, dependency| {
                    total.saturating_add(dependency.deep_bytes())
                }),
            Self::DrawMulti { draws, .. } => heap_vec(draws),
            Self::DrawMultiIndexed { draws, .. } => heap_vec(draws),
            Self::BindDescriptorBuffers { buffers } => heap_vec(buffers),
            Self::SetDescriptorBufferOffsets { sets, .. } => heap_vec(sets),
            Self::BindShaders { stages, shaders } => {
                heap_vec(stages).saturating_add(heap_vec(shaders))
            }
            Self::WriteAccelerationStructuresProperties { structures, .. } => heap_vec(structures),
            Self::CopyMemory { regions } => heap_vec(regions),
            Self::CopyMemoryImage { regions, .. } => heap_vec(regions),
            Self::UpdateMemory { data, .. } => heap_vec(data),
            Self::NextSubpass { .. }
            | Self::EndRenderPass
            | Self::EndRendering
            | Self::BindPipeline { .. }
            | Self::BindIndexBuffer { .. }
            | Self::Draw { .. }
            | Self::DrawIndexed { .. }
            | Self::DrawIndirect { .. }
            | Self::DrawIndirectCount { .. }
            | Self::Dispatch { .. }
            | Self::DispatchIndirect { .. }
            | Self::FillBuffer { .. }
            | Self::MarkerEnd
            | Self::DrawMeshTasks { .. }
            | Self::DrawMeshTasksNv { .. }
            | Self::DrawMeshTasksIndirect { .. }
            | Self::DrawMeshTasksIndirectCount { .. }
            | Self::DispatchBase { .. }
            | Self::TraceRays { .. }
            | Self::TraceRaysIndirect { .. }
            | Self::TraceRaysIndirect2 { .. }
            | Self::CopyAccelerationStructure { .. }
            | Self::ResetQueryPool { .. }
            | Self::BeginQuery { .. }
            | Self::EndQuery { .. }
            | Self::WriteTimestamp { .. }
            | Self::CopyQueryPoolResults { .. }
            | Self::ResetEvent { .. }
            | Self::ConditionalRenderingBegin { .. }
            | Self::ConditionalRenderingEnd
            | Self::WriteBufferMarker { .. }
            | Self::SetDeviceMask { .. }
            | Self::SetRayTracingPipelineStackSize { .. }
            | Self::FillMemory { .. }
            | Self::CopyQueryPoolResultsMemory { .. }
            | Self::WriteMemoryMarker { .. } => 0,
        };
        (std::mem::size_of::<Self>() as u64).saturating_add(heap)
    }

    pub fn is_action(&self) -> bool {
        matches!(
            self,
            Self::Draw { .. }
                | Self::DrawIndexed { .. }
                | Self::DrawIndirect { .. }
                | Self::DrawIndirectCount { .. }
                | Self::DrawMulti { .. }
                | Self::DrawMultiIndexed { .. }
                | Self::DrawMeshTasks { .. }
                | Self::DrawMeshTasksNv { .. }
                | Self::DrawMeshTasksIndirect { .. }
                | Self::DrawMeshTasksIndirectCount { .. }
                | Self::Dispatch { .. }
                | Self::DispatchIndirect { .. }
                | Self::DispatchBase { .. }
                | Self::TraceRays { .. }
                | Self::TraceRaysIndirect { .. }
                | Self::TraceRaysIndirect2 { .. }
                | Self::CopyBuffer { .. }
                | Self::CopyBufferImage { .. }
                | Self::CopyImage { .. }
                | Self::BlitImage { .. }
                | Self::ResolveImage { .. }
                | Self::ClearColorImage { .. }
                | Self::ClearDepthStencilImage { .. }
                | Self::ClearAttachments { .. }
                | Self::FillBuffer { .. }
                | Self::UpdateBuffer { .. }
                | Self::WriteBufferMarker { .. }
                | Self::CopyQueryPoolResults { .. }
                | Self::BuildAccelerationStructures { .. }
                | Self::CopyAccelerationStructure { .. }
                | Self::WriteAccelerationStructuresProperties { .. }
                | Self::CopyMemory { .. }
                | Self::CopyMemoryImage { .. }
                | Self::FillMemory { .. }
                | Self::UpdateMemory { .. }
                | Self::CopyQueryPoolResultsMemory { .. }
                | Self::WriteMemoryMarker { .. }
        )
    }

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

    pub fn decode(reader: &mut Reader<'_>) -> Result<Self> {
        Ok(match reader.u8()? {
            tag::BEGIN_RENDER_PASS => Self::BeginRenderPass {
                framebuffer: get_object(reader)?,
                render_pass: get_object(reader)?,
                render_area: get_rect(reader)?,
                subpass_contents: reader.u32()?,
                clear_values: get_vec(reader, get_clear)?,
                attachments: get_vec(reader, get_object)?,
                sample_locations: get_vec(reader, get_pass_locations)?,
            },
            tag::END_RENDER_PASS => Self::EndRenderPass,
            tag::BEGIN_RENDERING => Self::BeginRendering {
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
            tag::END_RENDERING => Self::EndRendering,
            tag::BIND_PIPELINE => Self::BindPipeline {
                bind_point: reader.u32()?,
                pipeline: get_object(reader)?,
            },
            tag::BIND_DESCRIPTOR_SETS => Self::BindDescriptorSets {
                bind_point: reader.u32()?,
                layout: get_object(reader)?,
                first_set: reader.u32()?,
                sets: get_vec(reader, get_object)?,
                dynamic_offsets: get_vec(reader, |reader| Ok(reader.u32()?))?,
            },
            tag::BIND_VERTEX_BUFFERS => Self::BindVertexBuffers {
                first_binding: reader.u32()?,
                buffers: get_vec(reader, get_vertex_binding)?,
            },
            tag::BIND_INDEX_BUFFER => Self::BindIndexBuffer {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                index_type: reader.u32()?,
                size: get_option_u64(reader)?,
            },
            tag::PUSH_CONSTANTS => Self::PushConstants {
                layout: get_object(reader)?,
                stages: reader.u32()?,
                offset: reader.u32()?,
                data: get_bytes(reader)?,
            },
            tag::SET_VIEWPORT => Self::SetViewport {
                first: reader.u32()?,
                counted: reader.bool()?,
                viewports: get_vec(reader, get_viewport)?,
            },
            tag::SET_SCISSOR => Self::SetScissor {
                first: reader.u32()?,
                counted: reader.bool()?,
                scissors: get_vec(reader, get_rect)?,
            },
            tag::DRAW => Self::Draw {
                vertex_count: reader.u32()?,
                instance_count: reader.u32()?,
                first_vertex: reader.u32()?,
                first_instance: reader.u32()?,
            },
            tag::DRAW_INDEXED => Self::DrawIndexed {
                index_count: reader.u32()?,
                instance_count: reader.u32()?,
                first_index: reader.u32()?,
                vertex_offset: reader.i32()?,
                first_instance: reader.u32()?,
            },
            tag::DRAW_INDIRECT => Self::DrawIndirect {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                draw_count: reader.u32()?,
                stride: reader.u32()?,
                indexed: reader.bool()?,
            },
            tag::DISPATCH => Self::Dispatch {
                x: reader.u32()?,
                y: reader.u32()?,
                z: reader.u32()?,
            },
            tag::DISPATCH_INDIRECT => Self::DispatchIndirect {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
            },
            tag::COPY_BUFFER => Self::CopyBuffer {
                source: get_object(reader)?,
                destination: get_object(reader)?,
                regions: get_vec(reader, get_buffer_copy)?,
            },
            tag::COPY_BUFFER_IMAGE => Self::CopyBufferImage {
                buffer: get_object(reader)?,
                image: get_object(reader)?,
                layout: reader.u32()?,
                to_image: reader.bool()?,
                regions: get_vec(reader, get_buffer_image_copy)?,
            },
            tag::COPY_IMAGE => Self::CopyImage {
                source: get_object(reader)?,
                destination: get_object(reader)?,
                source_layout: reader.u32()?,
                destination_layout: reader.u32()?,
                regions: get_vec(reader, get_image_copy)?,
            },
            tag::BLIT_IMAGE => Self::BlitImage {
                source: get_object(reader)?,
                destination: get_object(reader)?,
                source_layout: reader.u32()?,
                destination_layout: reader.u32()?,
                filter: reader.u32()?,
                regions: get_vec(reader, get_image_blit)?,
            },
            tag::CLEAR_COLOR_IMAGE => Self::ClearColorImage {
                image: get_object(reader)?,
                layout: reader.u32()?,
                value: get_clear(reader)?,
                ranges: get_vec(reader, get_range)?,
            },
            tag::CLEAR_DEPTH_STENCIL_IMAGE => Self::ClearDepthStencilImage {
                image: get_object(reader)?,
                layout: reader.u32()?,
                depth: reader.f32()?,
                stencil: reader.u32()?,
                ranges: get_vec(reader, get_range)?,
            },
            tag::BARRIER => Self::Barrier {
                dependency_flags: reader.u32()?,
                sync2: reader.u8()? != 0,
                memory_barriers: get_vec(reader, get_memory_barrier)?,
                buffer_barriers: get_vec(reader, get_buffer_barrier)?,
                image_barriers: get_vec(reader, get_image_barrier)?,
            },
            tag::MARKER_BEGIN => Self::MarkerBegin {
                name: reader.string()?,
                color: [reader.f32()?, reader.f32()?, reader.f32()?, reader.f32()?],
            },
            tag::MARKER_END => Self::MarkerEnd,
            tag::INSERT_LABEL => Self::InsertLabel {
                name: reader.string()?,
            },
            tag::EXECUTE_COMMANDS => Self::ExecuteCommands {
                command_buffers: get_vec(reader, |reader| {
                    Ok(Recording {
                        buffer: get_object(reader)?,
                        recording: reader.u32()?,
                    })
                })?,
            },
            tag::NEXT_SUBPASS => Self::NextSubpass {
                subpass_contents: reader.u32()?,
            },
            tag::RESOLVE_IMAGE => Self::ResolveImage {
                source: get_object(reader)?,
                destination: get_object(reader)?,
                source_layout: reader.u32()?,
                destination_layout: reader.u32()?,
                regions: get_vec(reader, get_image_resolve)?,
            },
            tag::FILL_BUFFER => Self::FillBuffer {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                size: reader.u64()?,
                data: reader.u32()?,
            },
            tag::UPDATE_BUFFER => Self::UpdateBuffer {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                data: get_bytes(reader)?,
            },
            tag::DRAW_INDIRECT_COUNT => Self::DrawIndirectCount {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                count_buffer: get_object(reader)?,
                count_offset: reader.u64()?,
                max_draw_count: reader.u32()?,
                stride: reader.u32()?,
                indexed: reader.bool()?,
            },
            tag::SET_DYNAMIC => Self::SetDynamic(DynamicState::decode(reader)?),
            tag::CLEAR_ATTACHMENTS => Self::ClearAttachments {
                attachments: get_vec(reader, get_clear_attachment)?,
                rects: get_vec(reader, get_clear_rect)?,
            },
            tag::DRAW_MESH_TASKS => Self::DrawMeshTasks {
                group_count_x: reader.u32()?,
                group_count_y: reader.u32()?,
                group_count_z: reader.u32()?,
            },
            tag::DRAW_MESH_TASKS_INDIRECT => Self::DrawMeshTasksIndirect {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                draw_count: reader.u32()?,
                stride: reader.u32()?,
            },
            tag::DRAW_MESH_TASKS_NV => Self::DrawMeshTasksNv {
                task_count: reader.u32()?,
                first_task: reader.u32()?,
            },
            tag::DRAW_MESH_TASKS_INDIRECT_COUNT => Self::DrawMeshTasksIndirectCount {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                count_buffer: get_object(reader)?,
                count_offset: reader.u64()?,
                max_draw_count: reader.u32()?,
                stride: reader.u32()?,
            },
            tag::DISPATCH_BASE => Self::DispatchBase {
                base_x: reader.u32()?,
                base_y: reader.u32()?,
                base_z: reader.u32()?,
                group_count_x: reader.u32()?,
                group_count_y: reader.u32()?,
                group_count_z: reader.u32()?,
            },
            tag::TRACE_RAYS => Self::TraceRays {
                raygen: get_sbt_region(reader)?,
                miss: get_sbt_region(reader)?,
                hit: get_sbt_region(reader)?,
                callable: get_sbt_region(reader)?,
                width: reader.u32()?,
                height: reader.u32()?,
                depth: reader.u32()?,
            },
            tag::TRACE_RAYS_INDIRECT => Self::TraceRaysIndirect {
                raygen: get_sbt_region(reader)?,
                miss: get_sbt_region(reader)?,
                hit: get_sbt_region(reader)?,
                callable: get_sbt_region(reader)?,
                dispatch: get_buffer_slice(reader)?,
            },
            tag::TRACE_RAYS_INDIRECT2 => Self::TraceRaysIndirect2 {
                dispatch: get_buffer_slice(reader)?,
            },
            tag::PUSH_DESCRIPTOR_SET => Self::PushDescriptorSet {
                bind_point: reader.u32()?,
                layout: get_object(reader)?,
                set: reader.u32()?,
                bindings: get_vec(
                    reader,
                    crate::vulkan::object::DescriptorBindingContent::decode,
                )?,
            },
            tag::RESET_QUERY_POOL => Self::ResetQueryPool {
                pool: get_object(reader)?,
                first: reader.u32()?,
                count: reader.u32()?,
            },
            tag::BEGIN_QUERY => Self::BeginQuery {
                pool: get_object(reader)?,
                query: reader.u32()?,
                flags: reader.u32()?,
                index: reader.u32()?,
            },
            tag::END_QUERY => Self::EndQuery {
                pool: get_object(reader)?,
                query: reader.u32()?,
                index: reader.u32()?,
            },
            tag::WRITE_TIMESTAMP => Self::WriteTimestamp {
                stage: reader.u64()?,
                pool: get_object(reader)?,
                query: reader.u32()?,
                sync2: reader.u8()? != 0,
            },
            tag::COPY_QUERY_POOL_RESULTS => Self::CopyQueryPoolResults {
                pool: get_object(reader)?,
                first: reader.u32()?,
                count: reader.u32()?,
                destination: get_object(reader)?,
                offset: reader.u64()?,
                stride: reader.u64()?,
                flags: reader.u32()?,
            },
            tag::SET_EVENT => Self::SetEvent {
                event: get_object(reader)?,
                sync2: reader.bool()?,
                dependency: get_dependency(reader)?,
            },
            tag::RESET_EVENT => Self::ResetEvent {
                event: get_object(reader)?,
                stage: reader.u64()?,
                sync2: reader.bool()?,
            },
            tag::WAIT_EVENTS => Self::WaitEvents {
                sync2: reader.bool()?,
                events: get_vec(reader, get_object)?,
                dependencies: get_vec(reader, get_dependency)?,
            },
            tag::CONDITIONAL_RENDERING_BEGIN => Self::ConditionalRenderingBegin {
                buffer: get_object(reader)?,
                offset: reader.u64()?,
                flags: reader.u32()?,
            },
            tag::CONDITIONAL_RENDERING_END => Self::ConditionalRenderingEnd,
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
            tag::WRITE_BUFFER_MARKER => Self::WriteBufferMarker {
                stage: reader.u32()?,
                buffer: ObjectId::from_raw(reader.u32()?),
                offset: reader.u64()?,
                marker: reader.u32()?,
            },
            tag::BUILD_ACCELERATION_STRUCTURES => Self::BuildAccelerationStructures {
                builds: get_vec(reader, get_build)?,
            },
            tag::COPY_ACCELERATION_STRUCTURE => Self::CopyAccelerationStructure {
                source: get_object(reader)?,
                destination: get_object(reader)?,
                mode: reader.u32()?,
            },
            tag::BIND_DESCRIPTOR_BUFFERS => Self::BindDescriptorBuffers {
                buffers: get_vec(reader, |reader| {
                    Ok(DescriptorBufferBinding {
                        buffer: get_object(reader)?,
                        offset: reader.u64()?,
                        usage: reader.u32()?,
                    })
                })?,
            },
            tag::SET_DESCRIPTOR_BUFFER_OFFSETS => Self::SetDescriptorBufferOffsets {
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
            tag::SET_DEVICE_MASK => Self::SetDeviceMask {
                mask: reader.u32()?,
            },
            tag::BIND_SHADERS => Self::BindShaders {
                stages: get_vec(reader, |reader| Ok(reader.u32()?))?,
                shaders: get_vec(reader, |reader| Ok(ObjectId::from_raw(reader.u32()?)))?,
            },
            tag::SET_RAY_TRACING_PIPELINE_STACK_SIZE => Self::SetRayTracingPipelineStackSize {
                size: reader.u32()?,
            },
            tag::WRITE_ACCELERATION_STRUCTURES_PROPERTIES => {
                Self::WriteAccelerationStructuresProperties {
                    structures: get_vec(reader, get_object)?,
                    query_type: reader.u32()?,
                    pool: get_object(reader)?,
                    first: reader.u32()?,
                }
            }
            tag::COPY_MEMORY => Self::CopyMemory {
                regions: get_vec(reader, get_memory_copy)?,
            },
            tag::COPY_MEMORY_IMAGE => Self::CopyMemoryImage {
                image: get_object(reader)?,
                to_image: reader.bool()?,
                regions: get_vec(reader, get_memory_image_copy)?,
            },
            tag::FILL_MEMORY => Self::FillMemory {
                destination: get_buffer_slice(reader)?,
                size: reader.u64()?,
                data: reader.u32()?,
            },
            tag::UPDATE_MEMORY => Self::UpdateMemory {
                destination: get_buffer_slice(reader)?,
                data: get_bytes(reader)?,
            },
            tag::COPY_QUERY_POOL_RESULTS_MEMORY => Self::CopyQueryPoolResultsMemory {
                pool: get_object(reader)?,
                first: reader.u32()?,
                count: reader.u32()?,
                destination: get_buffer_slice(reader)?,
                stride: reader.u64()?,
                flags: reader.u32()?,
            },
            tag::WRITE_MEMORY_MARKER => Self::WriteMemoryMarker {
                stage: reader.u64()?,
                destination: get_buffer_slice(reader)?,
                marker: reader.u32()?,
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
            Self::CopyMemory { regions } => {
                write!(formatter, "CopyMemory({} regions)", regions.len())
            }
            Self::CopyMemoryImage {
                image,
                to_image,
                regions,
            } => write!(
                formatter,
                "CopyMemoryImage(#{image}, to image {to_image}, {} regions)",
                regions.len()
            ),
            Self::FillMemory {
                destination,
                size,
                data,
            } => write!(
                formatter,
                "FillMemory(#{}, +{}, {size} bytes, {data:#x})",
                destination.buffer, destination.offset
            ),
            Self::UpdateMemory {
                destination, data, ..
            } => write!(
                formatter,
                "UpdateMemory(#{}, +{}, {} bytes)",
                destination.buffer,
                destination.offset,
                data.len()
            ),
            Self::CopyQueryPoolResultsMemory {
                pool,
                first,
                count,
                destination,
                stride,
                flags,
            } => write!(
                formatter,
                "CopyQueryPoolResultsMemory(#{pool}, {first}, {count}, #{}, +{}, stride {stride}, {flags:#x})",
                destination.buffer, destination.offset
            ),
            Self::WriteMemoryMarker {
                stage,
                destination,
                marker,
            } => write!(
                formatter,
                "WriteMemoryMarker({stage:#x}, #{}, +{}, {marker:#x})",
                destination.buffer, destination.offset
            ),
        }
    }
}
