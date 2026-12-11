use ash::vk;

pub use crate::realm::Realm as Context;

pub fn image_layout(raw: u32) -> vk::ImageLayout {
    match vk::ImageLayout::from_raw(raw as i32) {
        vk::ImageLayout::PRESENT_SRC_KHR | vk::ImageLayout::SHARED_PRESENT_KHR => {
            vk::ImageLayout::GENERAL
        }
        layout => layout,
    }
}

pub struct OptionalCommands {
    pub set_logic_op: Option<FnCmdSetLogicOp>,
    pub set_color_write_enable: Option<FnCmdSetColorWriteEnable>,
    pub bind_index_buffer2: Option<FnCmdBindIndexBuffer2>,
    pub set_depth_bias2: Option<FnCmdSetDepthBias2>,
    pub set_alpha_to_coverage_enable: Option<FnCmdSetBool>,
    pub set_alpha_to_one_enable: Option<FnCmdSetBool>,
    pub set_line_stipple_enable: Option<FnCmdSetBool>,
    pub set_color_blend_enable: Option<FnCmdSetColorBlendEnable>,
    pub set_color_blend_equation: Option<FnCmdSetColorBlendEquation>,
    pub set_logic_op_enable: Option<FnCmdSetBool>,
    pub set_patch_control_points: Option<FnCmdSetUint>,
    pub set_tessellation_domain_origin: Option<FnCmdSetTessellationDomainOrigin>,
    pub set_depth_clip_enable: Option<FnCmdSetBool>,
    pub set_depth_clip_negative_one_to_one: Option<FnCmdSetBool>,
    pub set_line_stipple: Option<FnCmdSetLineStipple>,
    pub push_descriptor_set: Option<FnCmdPushDescriptorSet>,
    pub begin_query_indexed: Option<FnCmdBeginQueryIndexed>,
    pub end_query_indexed: Option<FnCmdEndQueryIndexed>,
    pub set_viewport_with_count: Option<FnCmdSetViewportWithCount>,
    pub set_scissor_with_count: Option<FnCmdSetScissorWithCount>,
    pub begin_conditional_rendering: Option<FnCmdBeginConditionalRendering>,
    pub end_conditional_rendering: Option<FnCmdEndConditionalRendering>,
    pub draw_multi: Option<FnCmdDrawMulti>,
    pub draw_multi_indexed: Option<FnCmdDrawMultiIndexed>,
    pub write_buffer_marker: Option<FnCmdWriteBufferMarker>,
    pub set_polygon_mode: Option<FnCmdSetPolygonMode>,
    pub set_rasterization_samples: Option<FnCmdSetRasterizationSamples>,
    pub set_sample_mask: Option<FnCmdSetSampleMask>,
    pub set_color_write_mask: Option<FnCmdSetColorWriteMask>,
    pub set_vertex_input: Option<FnCmdSetVertexInput>,
    pub set_provoking_vertex_mode: Option<FnCmdSetProvokingVertexMode>,
    pub set_line_rasterization_mode: Option<FnCmdSetLineRasterizationMode>,
    pub set_sample_locations: Option<FnCmdSetSampleLocations>,
    pub set_rendering_attachment_locations: Option<FnCmdSetRenderingAttachmentLocations>,
    pub set_rendering_input_attachment_indices: Option<FnCmdSetRenderingInputAttachmentIndices>,
    pub set_depth_clamp_enable: Option<FnCmdSetBool>,
    pub set_rasterization_stream: Option<FnCmdSetUint>,
    pub set_conservative_rasterization_mode: Option<FnCmdSetConservativeRasterizationMode>,
    pub set_extra_primitive_overestimation_size: Option<FnCmdSetExtraPrimitiveOverestimationSize>,
    pub set_sample_locations_enable: Option<FnCmdSetBool>,
    pub set_color_blend_advanced: Option<FnCmdSetColorBlendAdvanced>,
    pub set_fragment_shading_rate: Option<FnCmdSetFragmentShadingRate>,
    pub set_discard_rectangle: Option<FnCmdSetRectRange>,
    pub set_discard_rectangle_enable: Option<FnCmdSetBool>,
    pub set_discard_rectangle_mode: Option<FnCmdSetDiscardRectangleMode>,
    pub set_exclusive_scissor: Option<FnCmdSetRectRange>,
    pub set_exclusive_scissor_enable: Option<FnCmdSetExclusiveScissorEnable>,
    pub set_viewport_w_scaling: Option<FnCmdSetViewportWScaling>,
    pub set_viewport_w_scaling_enable: Option<FnCmdSetBool>,
    pub set_coarse_sample_order: Option<FnCmdSetCoarseSampleOrder>,
    pub set_coverage_modulation_table: Option<FnCmdSetCoverageModulationTable>,
    pub set_coverage_modulation_mode: Option<FnCmdSetCoverageModulationMode>,
    pub set_coverage_modulation_table_enable: Option<FnCmdSetBool>,
    pub set_coverage_reduction_mode: Option<FnCmdSetCoverageReductionMode>,
    pub draw_mesh_tasks: Option<FnCmdDrawMeshTasks>,
    pub draw_mesh_tasks_indirect: Option<FnCmdDrawMeshTasksIndirect>,
    pub draw_mesh_tasks_indirect_count: Option<FnCmdDrawMeshTasksIndirectCount>,
    pub draw_mesh_tasks_nv: Option<FnCmdDrawMeshTasksNv>,
    pub create_shaders: Option<FnCreateShaders>,
    pub destroy_shader: Option<FnDestroyShader>,
    pub bind_shaders: Option<FnCmdBindShaders>,
    pub set_ray_tracing_pipeline_stack_size: Option<FnCmdSetRayTracingPipelineStackSize>,
    pub write_acceleration_structures_properties:
        Option<FnCmdWriteAccelerationStructuresProperties>,
    pub cmd_trace_rays_indirect2: Option<FnCmdTraceRaysIndirect2>,
    pub cmd_copy_memory: Option<crate::address::FnCmdCopyMemory>,
    pub cmd_copy_memory_to_image: Option<crate::address::FnCmdCopyMemoryToImage>,
    pub cmd_copy_image_to_memory: Option<crate::address::FnCmdCopyImageToMemory>,
    pub cmd_write_marker_to_memory: Option<crate::address::FnCmdWriteMarkerToMemoryAmd>,
}

pub type FnCmdTraceRaysIndirect2 = unsafe extern "system" fn(vk::CommandBuffer, vk::DeviceAddress);

pub type FnCmdDrawMeshTasks = unsafe extern "system" fn(vk::CommandBuffer, u32, u32, u32);
pub type FnCmdBeginQueryIndexed =
    unsafe extern "system" fn(vk::CommandBuffer, vk::QueryPool, u32, vk::QueryControlFlags, u32);
pub type FnCmdEndQueryIndexed =
    unsafe extern "system" fn(vk::CommandBuffer, vk::QueryPool, u32, u32);
pub type FnCmdDrawMeshTasksIndirect =
    unsafe extern "system" fn(vk::CommandBuffer, vk::Buffer, vk::DeviceSize, u32, u32);
pub type FnCmdDrawMeshTasksIndirectCount = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Buffer,
    vk::DeviceSize,
    vk::Buffer,
    vk::DeviceSize,
    u32,
    u32,
);
pub type FnCmdDrawMeshTasksNv = unsafe extern "system" fn(vk::CommandBuffer, u32, u32);
pub type FnCreateShaders = unsafe extern "system" fn(
    vk::Device,
    u32,
    *const ash::vk::ShaderCreateInfoEXT<'_>,
    *const vk::AllocationCallbacks<'_>,
    *mut ash::vk::ShaderEXT,
) -> vk::Result;
pub type FnDestroyShader =
    unsafe extern "system" fn(vk::Device, ash::vk::ShaderEXT, *const vk::AllocationCallbacks<'_>);
pub type FnCmdBindShaders = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::ShaderStageFlags,
    *const ash::vk::ShaderEXT,
);

pub type FnCmdDrawMulti =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::MultiDrawInfoEXT, u32, u32, u32);
pub type FnCmdDrawMultiIndexed = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::MultiDrawIndexedInfoEXT,
    u32,
    u32,
    u32,
    *const i32,
);
pub type FnCmdWriteBufferMarker =
    unsafe extern "system" fn(vk::CommandBuffer, vk::PipelineStageFlags, vk::Buffer, u64, u32);
pub type FnCmdSetPolygonMode = unsafe extern "system" fn(vk::CommandBuffer, vk::PolygonMode);
pub type FnCmdSetRasterizationSamples =
    unsafe extern "system" fn(vk::CommandBuffer, vk::SampleCountFlags);
pub type FnCmdSetSampleMask =
    unsafe extern "system" fn(vk::CommandBuffer, vk::SampleCountFlags, *const vk::SampleMask);
pub type FnCmdSetColorWriteMask =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::ColorComponentFlags);
pub type FnCmdSetVertexInput = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::VertexInputBindingDescription2EXT<'_>,
    u32,
    *const vk::VertexInputAttributeDescription2EXT<'_>,
);
pub type FnCmdSetProvokingVertexMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::ProvokingVertexModeEXT);
pub type FnCmdSetLineRasterizationMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::LineRasterizationModeKHR);
pub type FnCmdSetSampleLocations =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::SampleLocationsInfoEXT<'a>);
pub type FnCmdSetRenderingAttachmentLocations = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::RenderingAttachmentLocationInfoKHR<'a>,
);
pub type FnCmdSetRenderingInputAttachmentIndices = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::RenderingInputAttachmentIndexInfoKHR<'a>,
);

pub type FnCmdBeginConditionalRendering = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::ConditionalRenderingBeginInfoEXT<'a>,
);
pub type FnCmdEndConditionalRendering = unsafe extern "system" fn(vk::CommandBuffer);

pub type FnCmdSetViewportWithCount =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::Viewport);
pub type FnCmdSetScissorWithCount =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::Rect2D);

pub type FnCmdPushDescriptorSet = for<'a> unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::PipelineBindPoint,
    vk::PipelineLayout,
    u32,
    u32,
    *const vk::WriteDescriptorSet<'a>,
);

pub type FnCmdSetLogicOp = unsafe extern "system" fn(vk::CommandBuffer, vk::LogicOp);
pub type FnCmdSetColorWriteEnable =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const vk::Bool32);
pub type FnCmdBindIndexBuffer2 = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::Buffer,
    vk::DeviceSize,
    vk::DeviceSize,
    vk::IndexType,
);
pub type FnCmdSetDepthBias2 =
    for<'a> unsafe extern "system" fn(vk::CommandBuffer, *const vk::DepthBiasInfoEXT<'a>);
pub type FnCmdSetBool = unsafe extern "system" fn(vk::CommandBuffer, vk::Bool32);
pub type FnCmdSetUint = unsafe extern "system" fn(vk::CommandBuffer, u32);
pub type FnCmdSetColorBlendEnable =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Bool32);
pub type FnCmdSetColorBlendEquation =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::ColorBlendEquationEXT);
pub type FnCmdSetTessellationDomainOrigin =
    unsafe extern "system" fn(vk::CommandBuffer, vk::TessellationDomainOrigin);
pub type FnCmdSetLineStipple = unsafe extern "system" fn(vk::CommandBuffer, u32, u16);
pub type FnCmdSetConservativeRasterizationMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::ConservativeRasterizationModeEXT);
pub type FnCmdSetExtraPrimitiveOverestimationSize =
    unsafe extern "system" fn(vk::CommandBuffer, f32);
pub type FnCmdSetColorBlendAdvanced =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::ColorBlendAdvancedEXT);
pub type FnCmdSetFragmentShadingRate = unsafe extern "system" fn(
    vk::CommandBuffer,
    *const vk::Extent2D,
    *const [vk::FragmentShadingRateCombinerOpKHR; 2],
);
pub type FnCmdSetRectRange =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Rect2D);
pub type FnCmdSetViewportWScaling =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::ViewportWScalingNV);
pub type FnCmdSetExclusiveScissorEnable =
    unsafe extern "system" fn(vk::CommandBuffer, u32, u32, *const vk::Bool32);
pub type FnCmdSetCoarseSampleOrder = unsafe extern "system" fn(
    vk::CommandBuffer,
    vk::CoarseSampleOrderTypeNV,
    u32,
    *const vk::CoarseSampleOrderCustomNV<'_>,
);
pub type FnCmdSetCoverageModulationTable =
    unsafe extern "system" fn(vk::CommandBuffer, u32, *const f32);
pub type FnCmdSetDiscardRectangleMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::DiscardRectangleModeEXT);
pub type FnCmdSetCoverageModulationMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::CoverageModulationModeNV);
pub type FnCmdSetCoverageReductionMode =
    unsafe extern "system" fn(vk::CommandBuffer, vk::CoverageReductionModeNV);
pub type FnCmdSetRayTracingPipelineStackSize = unsafe extern "system" fn(vk::CommandBuffer, u32);
pub type FnCmdWriteAccelerationStructuresProperties = unsafe extern "system" fn(
    vk::CommandBuffer,
    u32,
    *const vk::AccelerationStructureKHR,
    vk::QueryType,
    vk::QueryPool,
    u32,
);

pub fn c_string(value: &str) -> Result<std::ffi::CString, crate::error::Error> {
    std::ffi::CString::new(value).map_err(|_| crate::error::Error::InvalidName(value.to_owned()))
}

pub fn raw_clear(value: lampas_image::ClearValue) -> vk::ClearValue {
    let mut clear = vk::ClearValue::default();
    match value {
        lampas_image::ClearValue::Float(components) => {
            clear.color = vk::ClearColorValue {
                float32: components,
            };
        }
        lampas_image::ClearValue::Uint(components) => {
            clear.color = vk::ClearColorValue { uint32: components };
        }
        lampas_image::ClearValue::Sint(components) => {
            clear.color = vk::ClearColorValue { int32: components };
        }
        lampas_image::ClearValue::DepthStencil { depth, stencil } => {
            clear.depth_stencil = vk::ClearDepthStencilValue { depth, stencil };
        }
    }
    clear
}

pub fn raw_stage_flags(bits: u32) -> vk::ShaderStageFlags {
    vk::ShaderStageFlags::from_raw(bits)
}

pub fn trace(message: &str) {
    if std::env::var_os("LAMPAS_REPLAY_TRACE").is_some() {
        eprintln!("w replay {message}");
    }
}
