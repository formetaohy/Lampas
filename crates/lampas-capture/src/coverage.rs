use std::ffi::c_void;

use ash::vk;

const GENERIC_SLOTS: usize = 64;

macro_rules! forwarded_command {
    ($stub:ident, $name:literal, $return:ty, [$first:ident: $first_type:ty $(, $param:ident: $type:ty)*]) => {
        unsafe extern "system" fn $stub($first: $first_type $(, $param: $type)*) -> $return {
            let Some(next) = crate::coverage::resolved($name, $first) else {
                crate::coverage::abort_unresolved($name);
            };
            let call: unsafe extern "system" fn($first_type $(, $type)*) -> $return = unsafe {
                std::mem::transmute::<unsafe extern "system" fn(), _>(next)
            };
            unsafe { call($first $(, $param)*) }
        }
    };
}

forwarded_command!(
    cmd_begin_per_tile_execution_qcom,
    "vkCmdBeginPerTileExecutionQCOM",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_per_tile_begin_info: *const c_void
    ]
);
forwarded_command!(
    cmd_begin_transform_feedback_ext,
    "vkCmdBeginTransformFeedbackEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        first_counter_buffer: u32,
        counter_buffer_count: u32,
        p_counter_buffers: *const vk::Buffer,
        p_counter_buffer_offsets: *const vk::DeviceSize
    ]
);
forwarded_command!(
    cmd_begin_video_coding_khr,
    "vkCmdBeginVideoCodingKHR",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_begin_info: *const vk::VideoBeginCodingInfoKHR<'static>
    ]
);
forwarded_command!(
    cmd_bind_descriptor_buffer_embedded_samplers2ext,
    "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_bind_descriptor_buffer_embedded_samplers_info: *const vk::BindDescriptorBufferEmbeddedSamplersInfoEXT<'static>
    ]
);
forwarded_command!(
    cmd_bind_descriptor_buffer_embedded_samplers_ext,
    "vkCmdBindDescriptorBufferEmbeddedSamplersEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        pipeline_bind_point: vk::PipelineBindPoint,
        layout: vk::PipelineLayout,
        set: u32
    ]
);
forwarded_command!(
    cmd_bind_invocation_mask_huawei,
    "vkCmdBindInvocationMaskHUAWEI",
    (),
    [
        command_buffer: vk::CommandBuffer,
        image_view: vk::ImageView,
        image_layout: vk::ImageLayout
    ]
);
forwarded_command!(
    cmd_bind_shading_rate_image_nv,
    "vkCmdBindShadingRateImageNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        image_view: vk::ImageView,
        image_layout: vk::ImageLayout
    ]
);
forwarded_command!(
    cmd_bind_tile_memory_qcom,
    "vkCmdBindTileMemoryQCOM",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_tile_memory_bind_info: *const c_void
    ]
);
forwarded_command!(
    cmd_bind_transform_feedback_buffers_ext,
    "vkCmdBindTransformFeedbackBuffersEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        first_binding: u32,
        binding_count: u32,
        p_buffers: *const vk::Buffer,
        p_offsets: *const vk::DeviceSize,
        p_sizes: *const vk::DeviceSize
    ]
);
forwarded_command!(
    cmd_build_cluster_acceleration_structure_indirect_nv,
    "vkCmdBuildClusterAccelerationStructureIndirectNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_command_infos: *const c_void
    ]
);
forwarded_command!(
    cmd_build_micromaps_ext,
    "vkCmdBuildMicromapsEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        info_count: u32,
        p_infos: *const vk::MicromapBuildInfoEXT<'static>
    ]
);
forwarded_command!(
    cmd_build_partitioned_acceleration_structures_nv,
    "vkCmdBuildPartitionedAccelerationStructuresNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_build_info: *const c_void
    ]
);
forwarded_command!(
    cmd_control_video_coding_khr,
    "vkCmdControlVideoCodingKHR",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_coding_control_info: *const vk::VideoCodingControlInfoKHR<'static>
    ]
);
forwarded_command!(
    cmd_convert_cooperative_vector_matrix_nv,
    "vkCmdConvertCooperativeVectorMatrixNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        info_count: u32,
        p_infos: *const c_void
    ]
);
forwarded_command!(
    cmd_copy_memory_indirect_khr,
    "vkCmdCopyMemoryIndirectKHR",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_copy_memory_indirect_info: *const c_void
    ]
);
forwarded_command!(
    cmd_copy_memory_indirect_nv,
    "vkCmdCopyMemoryIndirectNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        copy_buffer_address: vk::DeviceAddress,
        copy_count: u32,
        stride: u32
    ]
);
forwarded_command!(
    cmd_copy_memory_to_image_indirect_khr,
    "vkCmdCopyMemoryToImageIndirectKHR",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_copy_memory_to_image_indirect_info: *const c_void
    ]
);
forwarded_command!(
    cmd_copy_memory_to_image_indirect_nv,
    "vkCmdCopyMemoryToImageIndirectNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        copy_buffer_address: vk::DeviceAddress,
        copy_count: u32,
        stride: u32,
        dst_image: vk::Image,
        dst_image_layout: vk::ImageLayout,
        p_image_subresources: *const vk::ImageSubresourceLayers
    ]
);
forwarded_command!(
    cmd_copy_memory_to_micromap_ext,
    "vkCmdCopyMemoryToMicromapEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_info: *const vk::CopyMemoryToMicromapInfoEXT<'static>
    ]
);
forwarded_command!(
    cmd_copy_micromap_ext,
    "vkCmdCopyMicromapEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_info: *const vk::CopyMicromapInfoEXT<'static>
    ]
);
forwarded_command!(
    cmd_copy_micromap_to_memory_ext,
    "vkCmdCopyMicromapToMemoryEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_info: *const vk::CopyMicromapToMemoryInfoEXT<'static>
    ]
);
forwarded_command!(
    cmd_copy_tensor_arm,
    "vkCmdCopyTensorARM",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_copy_tensor_info: *const c_void
    ]
);
forwarded_command!(
    cmd_cu_launch_kernel_nvx,
    "vkCmdCuLaunchKernelNVX",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_launch_info: *const vk::CuLaunchInfoNVX<'static>
    ]
);
forwarded_command!(
    cmd_cuda_launch_kernel_nv,
    "vkCmdCudaLaunchKernelNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_launch_info: *const vk::CudaLaunchInfoNV<'static>
    ]
);
forwarded_command!(
    cmd_decode_video_khr,
    "vkCmdDecodeVideoKHR",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_decode_info: *const vk::VideoDecodeInfoKHR<'static>
    ]
);
forwarded_command!(
    cmd_decompress_memory_indirect_count_nv,
    "vkCmdDecompressMemoryIndirectCountNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        indirect_commands_address: vk::DeviceAddress,
        indirect_commands_count_address: vk::DeviceAddress,
        stride: u32
    ]
);
forwarded_command!(
    cmd_decompress_memory_nv,
    "vkCmdDecompressMemoryNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        decompress_region_count: u32,
        p_decompress_memory_regions: *const vk::DecompressMemoryRegionNV
    ]
);
forwarded_command!(
    cmd_dispatch_data_graph_arm,
    "vkCmdDispatchDataGraphARM",
    (),
    [
        command_buffer: vk::CommandBuffer,
        session: u64,
        p_info: *const c_void
    ]
);
forwarded_command!(
    cmd_dispatch_graph_amdx,
    "vkCmdDispatchGraphAMDX",
    (),
    [
        command_buffer: vk::CommandBuffer,
        scratch: vk::DeviceAddress,
        scratch_size: vk::DeviceSize,
        p_count_info: *const vk::DispatchGraphCountInfoAMDX
    ]
);
forwarded_command!(
    cmd_dispatch_graph_indirect_amdx,
    "vkCmdDispatchGraphIndirectAMDX",
    (),
    [
        command_buffer: vk::CommandBuffer,
        scratch: vk::DeviceAddress,
        scratch_size: vk::DeviceSize,
        p_count_info: *const vk::DispatchGraphCountInfoAMDX
    ]
);
forwarded_command!(
    cmd_dispatch_graph_indirect_count_amdx,
    "vkCmdDispatchGraphIndirectCountAMDX",
    (),
    [
        command_buffer: vk::CommandBuffer,
        scratch: vk::DeviceAddress,
        scratch_size: vk::DeviceSize,
        count_info: vk::DeviceAddress
    ]
);
forwarded_command!(
    cmd_dispatch_tile_qcom,
    "vkCmdDispatchTileQCOM",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_dispatch_tile_info: *const c_void
    ]
);
forwarded_command!(
    cmd_draw_cluster_huawei,
    "vkCmdDrawClusterHUAWEI",
    (),
    [
        command_buffer: vk::CommandBuffer,
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32
    ]
);
forwarded_command!(
    cmd_draw_cluster_indirect_huawei,
    "vkCmdDrawClusterIndirectHUAWEI",
    (),
    [
        command_buffer: vk::CommandBuffer,
        buffer: vk::Buffer,
        offset: vk::DeviceSize
    ]
);
forwarded_command!(
    cmd_draw_indirect_byte_count_ext,
    "vkCmdDrawIndirectByteCountEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        instance_count: u32,
        first_instance: u32,
        counter_buffer: vk::Buffer,
        counter_buffer_offset: vk::DeviceSize,
        counter_offset: u32,
        vertex_stride: u32
    ]
);
forwarded_command!(
    cmd_encode_video_khr,
    "vkCmdEncodeVideoKHR",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_encode_info: *const vk::VideoEncodeInfoKHR<'static>
    ]
);
forwarded_command!(
    cmd_end_per_tile_execution_qcom,
    "vkCmdEndPerTileExecutionQCOM",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_per_tile_end_info: *const c_void
    ]
);
forwarded_command!(
    cmd_end_transform_feedback_ext,
    "vkCmdEndTransformFeedbackEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        first_counter_buffer: u32,
        counter_buffer_count: u32,
        p_counter_buffers: *const vk::Buffer,
        p_counter_buffer_offsets: *const vk::DeviceSize
    ]
);
forwarded_command!(
    cmd_end_video_coding_khr,
    "vkCmdEndVideoCodingKHR",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_end_coding_info: *const vk::VideoEndCodingInfoKHR<'static>
    ]
);
forwarded_command!(
    cmd_execute_generated_commands_ext,
    "vkCmdExecuteGeneratedCommandsEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        is_preprocessed: vk::Bool32,
        p_generated_commands_info: *const c_void
    ]
);
forwarded_command!(
    cmd_execute_generated_commands_nv,
    "vkCmdExecuteGeneratedCommandsNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        is_preprocessed: vk::Bool32,
        p_generated_commands_info: *const vk::GeneratedCommandsInfoNV<'static>
    ]
);
forwarded_command!(
    cmd_initialize_graph_scratch_memory_amdx,
    "vkCmdInitializeGraphScratchMemoryAMDX",
    (),
    [
        command_buffer: vk::CommandBuffer,
        execution_graph: vk::Pipeline,
        scratch: vk::DeviceAddress,
        scratch_size: vk::DeviceSize
    ]
);
forwarded_command!(
    cmd_optical_flow_execute_nv,
    "vkCmdOpticalFlowExecuteNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        session: vk::OpticalFlowSessionNV,
        p_execute_info: *const vk::OpticalFlowExecuteInfoNV<'static>
    ]
);
forwarded_command!(
    cmd_preprocess_generated_commands_ext,
    "vkCmdPreprocessGeneratedCommandsEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_generated_commands_info: *const c_void,
        state_command_buffer: vk::CommandBuffer
    ]
);
forwarded_command!(
    cmd_preprocess_generated_commands_nv,
    "vkCmdPreprocessGeneratedCommandsNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_generated_commands_info: *const vk::GeneratedCommandsInfoNV<'static>
    ]
);
forwarded_command!(
    cmd_refresh_objects_khr,
    "vkCmdRefreshObjectsKHR",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_refresh_objects: *const c_void
    ]
);
forwarded_command!(
    cmd_set_attachment_feedback_loop_enable_ext,
    "vkCmdSetAttachmentFeedbackLoopEnableEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        aspect_mask: vk::ImageAspectFlags
    ]
);
forwarded_command!(
    cmd_set_checkpoint_nv,
    "vkCmdSetCheckpointNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_checkpoint_marker: *const c_void
    ]
);
forwarded_command!(
    cmd_set_coverage_to_color_enable_nv,
    "vkCmdSetCoverageToColorEnableNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        coverage_to_color_enable: vk::Bool32
    ]
);
forwarded_command!(
    cmd_set_coverage_to_color_location_nv,
    "vkCmdSetCoverageToColorLocationNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        coverage_to_color_location: u32
    ]
);
forwarded_command!(
    cmd_set_depth_clamp_range_ext,
    "vkCmdSetDepthClampRangeEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        depth_clamp_mode: u32,
        p_depth_clamp_range: *const c_void
    ]
);
forwarded_command!(
    cmd_set_descriptor_buffer_offsets2ext,
    "vkCmdSetDescriptorBufferOffsets2EXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        p_set_descriptor_buffer_offsets_info: *const vk::SetDescriptorBufferOffsetsInfoEXT<'static>
    ]
);
forwarded_command!(
    cmd_set_fragment_shading_rate_enum_nv,
    "vkCmdSetFragmentShadingRateEnumNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        shading_rate: vk::FragmentShadingRateNV,
        combiner_ops: *const [vk::FragmentShadingRateCombinerOpKHR; 2]
    ]
);
forwarded_command!(
    cmd_set_performance_marker_intel,
    "vkCmdSetPerformanceMarkerINTEL",
    vk::Result,
    [
        command_buffer: vk::CommandBuffer,
        p_marker_info: *const vk::PerformanceMarkerInfoINTEL<'static>
    ]
);
forwarded_command!(
    cmd_set_performance_override_intel,
    "vkCmdSetPerformanceOverrideINTEL",
    vk::Result,
    [
        command_buffer: vk::CommandBuffer,
        p_override_info: *const vk::PerformanceOverrideInfoINTEL<'static>
    ]
);
forwarded_command!(
    cmd_set_performance_stream_marker_intel,
    "vkCmdSetPerformanceStreamMarkerINTEL",
    vk::Result,
    [
        command_buffer: vk::CommandBuffer,
        p_marker_info: *const vk::PerformanceStreamMarkerInfoINTEL<'static>
    ]
);
forwarded_command!(
    cmd_set_representative_fragment_test_enable_nv,
    "vkCmdSetRepresentativeFragmentTestEnableNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        representative_fragment_test_enable: vk::Bool32
    ]
);
forwarded_command!(
    cmd_set_shading_rate_image_enable_nv,
    "vkCmdSetShadingRateImageEnableNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        shading_rate_image_enable: vk::Bool32
    ]
);
forwarded_command!(
    cmd_set_viewport_shading_rate_palette_nv,
    "vkCmdSetViewportShadingRatePaletteNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        first_viewport: u32,
        viewport_count: u32,
        p_shading_rate_palettes: *const vk::ShadingRatePaletteNV<'static>
    ]
);
forwarded_command!(
    cmd_set_viewport_swizzle_nv,
    "vkCmdSetViewportSwizzleNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        first_viewport: u32,
        viewport_count: u32,
        p_viewport_swizzles: *const vk::ViewportSwizzleNV
    ]
);
forwarded_command!(
    cmd_subpass_shading_huawei,
    "vkCmdSubpassShadingHUAWEI",
    (),
    [command_buffer: vk::CommandBuffer]
);
forwarded_command!(
    cmd_update_pipeline_indirect_buffer_nv,
    "vkCmdUpdatePipelineIndirectBufferNV",
    (),
    [
        command_buffer: vk::CommandBuffer,
        pipeline_bind_point: vk::PipelineBindPoint,
        pipeline: vk::Pipeline
    ]
);
forwarded_command!(
    cmd_write_buffer_marker2amd,
    "vkCmdWriteBufferMarker2AMD",
    (),
    [
        command_buffer: vk::CommandBuffer,
        stage: vk::PipelineStageFlags2,
        dst_buffer: vk::Buffer,
        dst_offset: vk::DeviceSize,
        marker: u32
    ]
);
forwarded_command!(
    cmd_write_micromaps_properties_ext,
    "vkCmdWriteMicromapsPropertiesEXT",
    (),
    [
        command_buffer: vk::CommandBuffer,
        micromap_count: u32,
        p_micromaps: *const vk::MicromapEXT,
        query_type: vk::QueryType,
        query_pool: vk::QueryPool,
        first_query: u32
    ]
);

fn typed(name: &str) -> vk::PFN_vkVoidFunction {
    match name {
        "vkCmdBeginPerTileExecutionQCOM" => entry(cmd_begin_per_tile_execution_qcom as *const ()),
        "vkCmdBeginTransformFeedbackEXT" => entry(cmd_begin_transform_feedback_ext as *const ()),
        "vkCmdBeginVideoCodingKHR" => entry(cmd_begin_video_coding_khr as *const ()),
        "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT" => {
            entry(cmd_bind_descriptor_buffer_embedded_samplers2ext as *const ())
        }
        "vkCmdBindDescriptorBufferEmbeddedSamplersEXT" => {
            entry(cmd_bind_descriptor_buffer_embedded_samplers_ext as *const ())
        }
        "vkCmdBindInvocationMaskHUAWEI" => entry(cmd_bind_invocation_mask_huawei as *const ()),
        "vkCmdBindShadingRateImageNV" => entry(cmd_bind_shading_rate_image_nv as *const ()),
        "vkCmdBindTileMemoryQCOM" => entry(cmd_bind_tile_memory_qcom as *const ()),
        "vkCmdBindTransformFeedbackBuffersEXT" => {
            entry(cmd_bind_transform_feedback_buffers_ext as *const ())
        }
        "vkCmdBuildClusterAccelerationStructureIndirectNV" => {
            entry(cmd_build_cluster_acceleration_structure_indirect_nv as *const ())
        }
        "vkCmdBuildMicromapsEXT" => entry(cmd_build_micromaps_ext as *const ()),
        "vkCmdBuildPartitionedAccelerationStructuresNV" => {
            entry(cmd_build_partitioned_acceleration_structures_nv as *const ())
        }
        "vkCmdControlVideoCodingKHR" => entry(cmd_control_video_coding_khr as *const ()),
        "vkCmdConvertCooperativeVectorMatrixNV" => {
            entry(cmd_convert_cooperative_vector_matrix_nv as *const ())
        }
        "vkCmdCopyMemoryIndirectKHR" => entry(cmd_copy_memory_indirect_khr as *const ()),
        "vkCmdCopyMemoryIndirectNV" => entry(cmd_copy_memory_indirect_nv as *const ()),
        "vkCmdCopyMemoryToImageIndirectKHR" => {
            entry(cmd_copy_memory_to_image_indirect_khr as *const ())
        }
        "vkCmdCopyMemoryToImageIndirectNV" => {
            entry(cmd_copy_memory_to_image_indirect_nv as *const ())
        }
        "vkCmdCopyMemoryToMicromapEXT" => entry(cmd_copy_memory_to_micromap_ext as *const ()),
        "vkCmdCopyMicromapEXT" => entry(cmd_copy_micromap_ext as *const ()),
        "vkCmdCopyMicromapToMemoryEXT" => entry(cmd_copy_micromap_to_memory_ext as *const ()),
        "vkCmdCopyTensorARM" => entry(cmd_copy_tensor_arm as *const ()),
        "vkCmdCuLaunchKernelNVX" => entry(cmd_cu_launch_kernel_nvx as *const ()),
        "vkCmdCudaLaunchKernelNV" => entry(cmd_cuda_launch_kernel_nv as *const ()),
        "vkCmdDecodeVideoKHR" => entry(cmd_decode_video_khr as *const ()),
        "vkCmdDecompressMemoryIndirectCountNV" => {
            entry(cmd_decompress_memory_indirect_count_nv as *const ())
        }
        "vkCmdDecompressMemoryNV" => entry(cmd_decompress_memory_nv as *const ()),
        "vkCmdDispatchDataGraphARM" => entry(cmd_dispatch_data_graph_arm as *const ()),
        "vkCmdDispatchGraphAMDX" => entry(cmd_dispatch_graph_amdx as *const ()),
        "vkCmdDispatchGraphIndirectAMDX" => entry(cmd_dispatch_graph_indirect_amdx as *const ()),
        "vkCmdDispatchGraphIndirectCountAMDX" => {
            entry(cmd_dispatch_graph_indirect_count_amdx as *const ())
        }
        "vkCmdDispatchTileQCOM" => entry(cmd_dispatch_tile_qcom as *const ()),
        "vkCmdDrawClusterHUAWEI" => entry(cmd_draw_cluster_huawei as *const ()),
        "vkCmdDrawClusterIndirectHUAWEI" => entry(cmd_draw_cluster_indirect_huawei as *const ()),
        "vkCmdDrawIndirectByteCountEXT" => entry(cmd_draw_indirect_byte_count_ext as *const ()),
        "vkCmdEncodeVideoKHR" => entry(cmd_encode_video_khr as *const ()),
        "vkCmdEndPerTileExecutionQCOM" => entry(cmd_end_per_tile_execution_qcom as *const ()),
        "vkCmdEndTransformFeedbackEXT" => entry(cmd_end_transform_feedback_ext as *const ()),
        "vkCmdEndVideoCodingKHR" => entry(cmd_end_video_coding_khr as *const ()),
        "vkCmdExecuteGeneratedCommandsEXT" => {
            entry(cmd_execute_generated_commands_ext as *const ())
        }
        "vkCmdExecuteGeneratedCommandsNV" => entry(cmd_execute_generated_commands_nv as *const ()),
        "vkCmdInitializeGraphScratchMemoryAMDX" => {
            entry(cmd_initialize_graph_scratch_memory_amdx as *const ())
        }
        "vkCmdOpticalFlowExecuteNV" => entry(cmd_optical_flow_execute_nv as *const ()),
        "vkCmdPreprocessGeneratedCommandsEXT" => {
            entry(cmd_preprocess_generated_commands_ext as *const ())
        }
        "vkCmdPreprocessGeneratedCommandsNV" => {
            entry(cmd_preprocess_generated_commands_nv as *const ())
        }
        "vkCmdRefreshObjectsKHR" => entry(cmd_refresh_objects_khr as *const ()),
        "vkCmdSetAttachmentFeedbackLoopEnableEXT" => {
            entry(cmd_set_attachment_feedback_loop_enable_ext as *const ())
        }
        "vkCmdSetCheckpointNV" => entry(cmd_set_checkpoint_nv as *const ()),
        "vkCmdSetCoverageToColorEnableNV" => {
            entry(cmd_set_coverage_to_color_enable_nv as *const ())
        }
        "vkCmdSetCoverageToColorLocationNV" => {
            entry(cmd_set_coverage_to_color_location_nv as *const ())
        }
        "vkCmdSetDepthClampRangeEXT" => entry(cmd_set_depth_clamp_range_ext as *const ()),
        "vkCmdSetDescriptorBufferOffsets2EXT" => {
            entry(cmd_set_descriptor_buffer_offsets2ext as *const ())
        }
        "vkCmdSetFragmentShadingRateEnumNV" => {
            entry(cmd_set_fragment_shading_rate_enum_nv as *const ())
        }
        "vkCmdSetPerformanceMarkerINTEL" => entry(cmd_set_performance_marker_intel as *const ()),
        "vkCmdSetPerformanceOverrideINTEL" => {
            entry(cmd_set_performance_override_intel as *const ())
        }
        "vkCmdSetPerformanceStreamMarkerINTEL" => {
            entry(cmd_set_performance_stream_marker_intel as *const ())
        }
        "vkCmdSetRepresentativeFragmentTestEnableNV" => {
            entry(cmd_set_representative_fragment_test_enable_nv as *const ())
        }
        "vkCmdSetShadingRateImageEnableNV" => {
            entry(cmd_set_shading_rate_image_enable_nv as *const ())
        }
        "vkCmdSetViewportShadingRatePaletteNV" => {
            entry(cmd_set_viewport_shading_rate_palette_nv as *const ())
        }
        "vkCmdSetViewportSwizzleNV" => entry(cmd_set_viewport_swizzle_nv as *const ()),
        "vkCmdSubpassShadingHUAWEI" => entry(cmd_subpass_shading_huawei as *const ()),
        "vkCmdUpdatePipelineIndirectBufferNV" => {
            entry(cmd_update_pipeline_indirect_buffer_nv as *const ())
        }
        "vkCmdWriteBufferMarker2AMD" => entry(cmd_write_buffer_marker2amd as *const ()),
        "vkCmdWriteMicromapsPropertiesEXT" => {
            entry(cmd_write_micromaps_properties_ext as *const ())
        }
        _ => None,
    }
}

macro_rules! generic_forwarders {
    ($($index:literal => $stub:ident),* $(,)?) => {
        $(
            unsafe extern "system" fn $stub(
                command_buffer: vk::CommandBuffer,
                a1: usize,
                a2: usize,
                a3: usize,
                a4: usize,
                a5: usize,
                a6: usize,
                a7: usize,
                a8: usize,
                a9: usize,
                a10: usize,
                a11: usize,
                a12: usize,
                a13: usize,
                a14: usize,
                a15: usize,
            ) {
                let name = crate::coverage::unrecorded_name($index);
                let Some(next) = crate::coverage::resolved(name, command_buffer) else {
                    crate::coverage::abort_unresolved(name);
                };
                let call: unsafe extern "system" fn(
                    vk::CommandBuffer,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                    usize,
                ) = unsafe { std::mem::transmute::<unsafe extern "system" fn(), _>(next) };
                unsafe {
                    call(
                        command_buffer, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13,
                        a14, a15,
                    )
                }
            }
        )*
        fn generic(index: usize) -> vk::PFN_vkVoidFunction {
            match index {
                $($index => entry($stub as *const ()),)*
                _ => None,
            }
        }
    };
}

generic_forwarders! {
    0 => generic_0, 1 => generic_1, 2 => generic_2, 3 => generic_3, 4 => generic_4,
    5 => generic_5, 6 => generic_6, 7 => generic_7, 8 => generic_8, 9 => generic_9,
    10 => generic_10, 11 => generic_11, 12 => generic_12, 13 => generic_13, 14 => generic_14,
    15 => generic_15, 16 => generic_16, 17 => generic_17, 18 => generic_18, 19 => generic_19,
    20 => generic_20, 21 => generic_21, 22 => generic_22, 23 => generic_23, 24 => generic_24,
    25 => generic_25, 26 => generic_26, 27 => generic_27, 28 => generic_28, 29 => generic_29,
    30 => generic_30, 31 => generic_31, 32 => generic_32, 33 => generic_33, 34 => generic_34,
    35 => generic_35, 36 => generic_36, 37 => generic_37, 38 => generic_38, 39 => generic_39,
    40 => generic_40, 41 => generic_41, 42 => generic_42, 43 => generic_43, 44 => generic_44,
    45 => generic_45, 46 => generic_46, 47 => generic_47, 48 => generic_48, 49 => generic_49,
    50 => generic_50, 51 => generic_51, 52 => generic_52, 53 => generic_53, 54 => generic_54,
    55 => generic_55, 56 => generic_56, 57 => generic_57, 58 => generic_58, 59 => generic_59,
    60 => generic_60, 61 => generic_61, 62 => generic_62, 63 => generic_63
}

pub fn trap(name: &[u8]) -> vk::PFN_vkVoidFunction {
    let Ok(text) = std::str::from_utf8(name) else {
        return None;
    };
    if let Some(stub) = typed(text) {
        return Some(stub);
    }
    if !text.starts_with("vkCmd") {
        return None;
    }
    let mut names = unrecorded_commands()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if let Some(index) = names.iter().position(|recorded| *recorded == text) {
        return generic(index);
    }
    if names.len() >= GENERIC_SLOTS {
        return None;
    }
    let leaked: &'static str = Box::leak(text.to_owned().into_boxed_str());
    names.push(leaked);
    generic(names.len() - 1)
}

fn unrecorded_commands() -> &'static std::sync::Mutex<Vec<&'static str>> {
    static NAMES: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    &NAMES
}

fn unrecorded_name(index: usize) -> &'static str {
    let names = unrecorded_commands()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    names[index]
}

pub fn resolved(
    name: &'static str,
    command_buffer: vk::CommandBuffer,
) -> Option<unsafe extern "system" fn()> {
    let next = crate::state::command_buffer_next(command_buffer)?;
    let c_name = std::ffi::CString::new(name).ok()?;
    let pointer = unsafe { (next.get_device_proc_addr)(next.device, c_name.as_ptr()) }?;
    crate::state::blocker_now(format!(
        "a recording command {name} was called during capture, which this build cannot record, so the capture is marked unsupported"
    ));
    Some(pointer)
}

pub fn abort_unresolved(name: &str) -> ! {
    eprintln!(
        "lampas: the captured program called {name} through this layer, but its entry point cannot be resolved beneath this layer, so continuing would silently diverge; the program is terminated at the call"
    );
    std::process::abort()
}

fn entry(pointer: *const ()) -> vk::PFN_vkVoidFunction {
    Some(unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>(pointer) })
}

#[cfg(test)]
mod tests {
    use super::trap;

    const TYPED: &[&str] = &[
        "vkCmdBeginPerTileExecutionQCOM",
        "vkCmdBeginTransformFeedbackEXT",
        "vkCmdBeginVideoCodingKHR",
        "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT",
        "vkCmdBindDescriptorBufferEmbeddedSamplersEXT",
        "vkCmdBindInvocationMaskHUAWEI",
        "vkCmdBindShadingRateImageNV",
        "vkCmdBindTileMemoryQCOM",
        "vkCmdBindTransformFeedbackBuffersEXT",
        "vkCmdBuildClusterAccelerationStructureIndirectNV",
        "vkCmdBuildMicromapsEXT",
        "vkCmdBuildPartitionedAccelerationStructuresNV",
        "vkCmdControlVideoCodingKHR",
        "vkCmdConvertCooperativeVectorMatrixNV",
        "vkCmdCopyMemoryIndirectKHR",
        "vkCmdCopyMemoryIndirectNV",
        "vkCmdCopyMemoryToImageIndirectKHR",
        "vkCmdCopyMemoryToImageIndirectNV",
        "vkCmdCopyMemoryToMicromapEXT",
        "vkCmdCopyMicromapEXT",
        "vkCmdCopyMicromapToMemoryEXT",
        "vkCmdCopyTensorARM",
        "vkCmdCuLaunchKernelNVX",
        "vkCmdCudaLaunchKernelNV",
        "vkCmdDecodeVideoKHR",
        "vkCmdDecompressMemoryIndirectCountNV",
        "vkCmdDecompressMemoryNV",
        "vkCmdDispatchDataGraphARM",
        "vkCmdDispatchGraphAMDX",
        "vkCmdDispatchGraphIndirectAMDX",
        "vkCmdDispatchGraphIndirectCountAMDX",
        "vkCmdDispatchTileQCOM",
        "vkCmdDrawClusterHUAWEI",
        "vkCmdDrawClusterIndirectHUAWEI",
        "vkCmdDrawIndirectByteCountEXT",
        "vkCmdEncodeVideoKHR",
        "vkCmdEndPerTileExecutionQCOM",
        "vkCmdEndTransformFeedbackEXT",
        "vkCmdEndVideoCodingKHR",
        "vkCmdExecuteGeneratedCommandsEXT",
        "vkCmdExecuteGeneratedCommandsNV",
        "vkCmdInitializeGraphScratchMemoryAMDX",
        "vkCmdOpticalFlowExecuteNV",
        "vkCmdPreprocessGeneratedCommandsEXT",
        "vkCmdPreprocessGeneratedCommandsNV",
        "vkCmdRefreshObjectsKHR",
        "vkCmdSetAttachmentFeedbackLoopEnableEXT",
        "vkCmdSetCheckpointNV",
        "vkCmdSetCoverageToColorEnableNV",
        "vkCmdSetCoverageToColorLocationNV",
        "vkCmdSetDepthClampRangeEXT",
        "vkCmdSetDescriptorBufferOffsets2EXT",
        "vkCmdSetFragmentShadingRateEnumNV",
        "vkCmdSetPerformanceMarkerINTEL",
        "vkCmdSetPerformanceOverrideINTEL",
        "vkCmdSetPerformanceStreamMarkerINTEL",
        "vkCmdSetRepresentativeFragmentTestEnableNV",
        "vkCmdSetShadingRateImageEnableNV",
        "vkCmdSetViewportShadingRatePaletteNV",
        "vkCmdSetViewportSwizzleNV",
        "vkCmdSubpassShadingHUAWEI",
        "vkCmdUpdatePipelineIndirectBufferNV",
        "vkCmdWriteBufferMarker2AMD",
        "vkCmdWriteMicromapsPropertiesEXT",
    ];

    #[test]
    fn trap_returns_forwarders_for_every_typed_command() {
        assert_eq!(TYPED.len(), 64);
        for name in TYPED {
            assert!(trap(name.as_bytes()).is_some(), "{name}");
        }
    }

    fn address(pointer: ash::vk::PFN_vkVoidFunction) -> Option<usize> {
        pointer.map(|function| function as *const () as usize)
    }

    #[test]
    fn trap_returns_stable_generic_forwarders_for_unrecorded_commands() {
        let first = address(trap(b"vkCmdFutureAlphaProbe"));
        let second = address(trap(b"vkCmdFutureAlphaProbe"));
        let other = address(trap(b"vkCmdFutureBetaProbe"));
        assert!(first.is_some());
        assert_eq!(first, second);
        assert_ne!(first, other);
    }

    #[test]
    fn trap_returns_none_outside_recording_commands() {
        assert_eq!(address(trap(b"vkFutureProbe")), None);
        assert_eq!(address(trap(&[0xff, 0xfe])), None);
    }
}
