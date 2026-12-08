use ash::vk;

macro_rules! unmodeled_commands {
    ($($name:literal => $stub:ident),* $(,)?) => {
        $(
            unsafe extern "system" fn $stub() -> ! {
                crate::coverage::abort($name)
            }
        )*

        fn stub(name: &str) -> vk::PFN_vkVoidFunction {
            let function: unsafe extern "system" fn() -> ! = match name {
                $($name => $stub,)*
                _ => return None,
            };
            Some(unsafe {
                std::mem::transmute::<*const (), unsafe extern "system" fn()>(function as *const ())
            })
        }
    };
}

unmodeled_commands! {
    "vkCmdBeginPerTileExecutionQCOM" => cmd_begin_per_tile_execution_qcom,
    "vkCmdBeginTransformFeedbackEXT" => cmd_begin_transform_feedback_ext,
    "vkCmdBeginVideoCodingKHR" => cmd_begin_video_coding_khr,
    "vkCmdBindDescriptorBufferEmbeddedSamplers2EXT" => cmd_bind_descriptor_buffer_embedded_samplers2ext,
    "vkCmdBindDescriptorBufferEmbeddedSamplersEXT" => cmd_bind_descriptor_buffer_embedded_samplers_ext,
    "vkCmdBindInvocationMaskHUAWEI" => cmd_bind_invocation_mask_huawei,
    "vkCmdBindPipelineShaderGroupNV" => cmd_bind_pipeline_shader_group_nv,
    "vkCmdBindShadingRateImageNV" => cmd_bind_shading_rate_image_nv,
    "vkCmdBindTileMemoryQCOM" => cmd_bind_tile_memory_qcom,
    "vkCmdBindTransformFeedbackBuffersEXT" => cmd_bind_transform_feedback_buffers_ext,
    "vkCmdBuildAccelerationStructureNV" => cmd_build_acceleration_structure_nv,
    "vkCmdBuildClusterAccelerationStructureIndirectNV" => cmd_build_cluster_acceleration_structure_indirect_nv,
    "vkCmdBuildMicromapsEXT" => cmd_build_micromaps_ext,
    "vkCmdBuildPartitionedAccelerationStructuresNV" => cmd_build_partitioned_acceleration_structures_nv,
    "vkCmdControlVideoCodingKHR" => cmd_control_video_coding_khr,
    "vkCmdConvertCooperativeVectorMatrixNV" => cmd_convert_cooperative_vector_matrix_nv,
    "vkCmdCopyAccelerationStructureNV" => cmd_copy_acceleration_structure_nv,
    "vkCmdCopyMemoryIndirectKHR" => cmd_copy_memory_indirect_khr,
    "vkCmdCopyMemoryIndirectNV" => cmd_copy_memory_indirect_nv,
    "vkCmdCopyMemoryToImageIndirectKHR" => cmd_copy_memory_to_image_indirect_khr,
    "vkCmdCopyMemoryToImageIndirectNV" => cmd_copy_memory_to_image_indirect_nv,
    "vkCmdCopyMemoryToMicromapEXT" => cmd_copy_memory_to_micromap_ext,
    "vkCmdCopyMicromapEXT" => cmd_copy_micromap_ext,
    "vkCmdCopyMicromapToMemoryEXT" => cmd_copy_micromap_to_memory_ext,
    "vkCmdCopyTensorARM" => cmd_copy_tensor_arm,
    "vkCmdCuLaunchKernelNVX" => cmd_cu_launch_kernel_nvx,
    "vkCmdCudaLaunchKernelNV" => cmd_cuda_launch_kernel_nv,
    "vkCmdDecodeVideoKHR" => cmd_decode_video_khr,
    "vkCmdDecompressMemoryIndirectCountNV" => cmd_decompress_memory_indirect_count_nv,
    "vkCmdDecompressMemoryNV" => cmd_decompress_memory_nv,
    "vkCmdDispatchDataGraphARM" => cmd_dispatch_data_graph_arm,
    "vkCmdDispatchGraphAMDX" => cmd_dispatch_graph_amdx,
    "vkCmdDispatchGraphIndirectAMDX" => cmd_dispatch_graph_indirect_amdx,
    "vkCmdDispatchGraphIndirectCountAMDX" => cmd_dispatch_graph_indirect_count_amdx,
    "vkCmdDispatchTileQCOM" => cmd_dispatch_tile_qcom,
    "vkCmdDrawClusterHUAWEI" => cmd_draw_cluster_huawei,
    "vkCmdDrawClusterIndirectHUAWEI" => cmd_draw_cluster_indirect_huawei,
    "vkCmdDrawIndirectByteCountEXT" => cmd_draw_indirect_byte_count_ext,
    "vkCmdEncodeVideoKHR" => cmd_encode_video_khr,
    "vkCmdEndPerTileExecutionQCOM" => cmd_end_per_tile_execution_qcom,
    "vkCmdEndTransformFeedbackEXT" => cmd_end_transform_feedback_ext,
    "vkCmdEndVideoCodingKHR" => cmd_end_video_coding_khr,
    "vkCmdExecuteGeneratedCommandsEXT" => cmd_execute_generated_commands_ext,
    "vkCmdExecuteGeneratedCommandsNV" => cmd_execute_generated_commands_nv,
    "vkCmdInitializeGraphScratchMemoryAMDX" => cmd_initialize_graph_scratch_memory_amdx,
    "vkCmdOpticalFlowExecuteNV" => cmd_optical_flow_execute_nv,
    "vkCmdPreprocessGeneratedCommandsEXT" => cmd_preprocess_generated_commands_ext,
    "vkCmdPreprocessGeneratedCommandsNV" => cmd_preprocess_generated_commands_nv,
    "vkCmdRefreshObjectsKHR" => cmd_refresh_objects_khr,
    "vkCmdSetAttachmentFeedbackLoopEnableEXT" => cmd_set_attachment_feedback_loop_enable_ext,
    "vkCmdSetCheckpointNV" => cmd_set_checkpoint_nv,
    "vkCmdSetCoverageToColorEnableNV" => cmd_set_coverage_to_color_enable_nv,
    "vkCmdSetCoverageToColorLocationNV" => cmd_set_coverage_to_color_location_nv,
    "vkCmdSetDepthClampRangeEXT" => cmd_set_depth_clamp_range_ext,
    "vkCmdSetDescriptorBufferOffsets2EXT" => cmd_set_descriptor_buffer_offsets2ext,
    "vkCmdSetFragmentShadingRateEnumNV" => cmd_set_fragment_shading_rate_enum_nv,
    "vkCmdSetPerformanceMarkerINTEL" => cmd_set_performance_marker_intel,
    "vkCmdSetPerformanceOverrideINTEL" => cmd_set_performance_override_intel,
    "vkCmdSetPerformanceStreamMarkerINTEL" => cmd_set_performance_stream_marker_intel,
    "vkCmdSetRepresentativeFragmentTestEnableNV" => cmd_set_representative_fragment_test_enable_nv,
    "vkCmdSetShadingRateImageEnableNV" => cmd_set_shading_rate_image_enable_nv,
    "vkCmdSetViewportShadingRatePaletteNV" => cmd_set_viewport_shading_rate_palette_nv,
    "vkCmdSetViewportSwizzleNV" => cmd_set_viewport_swizzle_nv,
    "vkCmdSubpassShadingHUAWEI" => cmd_subpass_shading_huawei,
    "vkCmdUpdatePipelineIndirectBufferNV" => cmd_update_pipeline_indirect_buffer_nv,
    "vkCmdWriteAccelerationStructuresPropertiesNV" => cmd_write_acceleration_structures_properties_nv,
    "vkCmdWriteBufferMarker2AMD" => cmd_write_buffer_marker2amd,
    "vkCmdWriteMicromapsPropertiesEXT" => cmd_write_micromaps_properties_ext,
}

pub fn trap(name: &[u8]) -> vk::PFN_vkVoidFunction {
    if !crate::state::tables().capturing() {
        return None;
    }
    let Ok(text) = std::str::from_utf8(name) else {
        return None;
    };
    let known = stub(text);
    if known.is_some() {
        return known;
    }
    if !text.starts_with("vkCmd") {
        return None;
    }
    let unrecorded: &'static str = Box::leak(text.to_owned().into_boxed_str());
    let mut names = unrecorded_commands()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !names.contains(&unrecorded) {
        names.push(unrecorded);
    }
    Some(unsafe {
        std::mem::transmute::<*const (), unsafe extern "system" fn()>(
            unrecorded_command as *const (),
        )
    })
}

fn unrecorded_commands() -> &'static std::sync::Mutex<Vec<&'static str>> {
    static NAMES: std::sync::Mutex<Vec<&'static str>> = std::sync::Mutex::new(Vec::new());
    &NAMES
}

unsafe extern "system" fn unrecorded_command() -> ! {
    let names = unrecorded_commands()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .join(", ");
    abort_with(format!(
        "a recording command newer than this build's Vulkan registry, queried as {names}"
    ))
}

fn abort(name: &'static str) -> ! {
    abort_with(name.to_owned())
}

fn abort_with(name: String) -> ! {
    eprintln!(
        "lampas: the captured program called {name}, which this build cannot record and replay, so continuing would produce a capture that silently diverges; the program is terminated at the call"
    );
    std::process::abort()
}
