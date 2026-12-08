use std::ffi::c_void;

use ash::vk;
use lampas_model::vulkan::FeatureBlock;

pub const STRUCTURE_HEADER_BYTES: usize = 16;
const LOADER_INSTANCE_CREATE_INFO: i32 = 47;
const LOADER_DEVICE_CREATE_INFO: i32 = 48;

macro_rules! feature_structs {
    ($( $constant:ident => $ty:ty ),* $(,)?) => {
        const FEATURE_STRUCTS: &[(i32, &str, usize)] = &[
            $((vk::StructureType::$constant.as_raw(), stringify!($constant), size_of::<$ty>()),)*
        ];
    };
}

feature_structs! {
    PHYSICAL_DEVICE_FEATURES_2 => vk::PhysicalDeviceFeatures2,
    PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES => vk::PhysicalDevice16BitStorageFeatures,
    PHYSICAL_DEVICE_MULTIVIEW_FEATURES => vk::PhysicalDeviceMultiviewFeatures,
    PHYSICAL_DEVICE_VARIABLE_POINTERS_FEATURES => vk::PhysicalDeviceVariablePointersFeatures,
    PHYSICAL_DEVICE_PROTECTED_MEMORY_FEATURES => vk::PhysicalDeviceProtectedMemoryFeatures,
    PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES => vk::PhysicalDeviceSamplerYcbcrConversionFeatures,
    PHYSICAL_DEVICE_SHADER_DRAW_PARAMETERS_FEATURES => vk::PhysicalDeviceShaderDrawParametersFeatures,
    PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => vk::PhysicalDeviceVulkan11Features,
    PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => vk::PhysicalDeviceVulkan12Features,
    PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => vk::PhysicalDeviceVulkan13Features,
    PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES => vk::PhysicalDevice8BitStorageFeatures,
    PHYSICAL_DEVICE_SHADER_ATOMIC_INT64_FEATURES => vk::PhysicalDeviceShaderAtomicInt64Features,
    PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES => vk::PhysicalDeviceShaderFloat16Int8Features,
    PHYSICAL_DEVICE_DESCRIPTOR_INDEXING_FEATURES => vk::PhysicalDeviceDescriptorIndexingFeatures,
    PHYSICAL_DEVICE_SCALAR_BLOCK_LAYOUT_FEATURES => vk::PhysicalDeviceScalarBlockLayoutFeatures,
    PHYSICAL_DEVICE_VULKAN_MEMORY_MODEL_FEATURES => vk::PhysicalDeviceVulkanMemoryModelFeatures,
    PHYSICAL_DEVICE_IMAGELESS_FRAMEBUFFER_FEATURES => vk::PhysicalDeviceImagelessFramebufferFeatures,
    PHYSICAL_DEVICE_UNIFORM_BUFFER_STANDARD_LAYOUT_FEATURES => vk::PhysicalDeviceUniformBufferStandardLayoutFeatures,
    PHYSICAL_DEVICE_SHADER_SUBGROUP_EXTENDED_TYPES_FEATURES => vk::PhysicalDeviceShaderSubgroupExtendedTypesFeatures,
    PHYSICAL_DEVICE_SEPARATE_DEPTH_STENCIL_LAYOUTS_FEATURES => vk::PhysicalDeviceSeparateDepthStencilLayoutsFeatures,
    PHYSICAL_DEVICE_HOST_QUERY_RESET_FEATURES => vk::PhysicalDeviceHostQueryResetFeatures,
    PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES => vk::PhysicalDeviceTimelineSemaphoreFeatures,
    PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES => vk::PhysicalDeviceBufferDeviceAddressFeatures,
    PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES => vk::PhysicalDeviceShaderTerminateInvocationFeatures,
    PHYSICAL_DEVICE_PRIVATE_DATA_FEATURES => vk::PhysicalDevicePrivateDataFeatures,
    PHYSICAL_DEVICE_PIPELINE_CREATION_CACHE_CONTROL_FEATURES => vk::PhysicalDevicePipelineCreationCacheControlFeatures,
    PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES => vk::PhysicalDeviceSynchronization2Features,
    PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES => vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures,
    PHYSICAL_DEVICE_IMAGE_ROBUSTNESS_FEATURES => vk::PhysicalDeviceImageRobustnessFeatures,
    PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES => vk::PhysicalDeviceSubgroupSizeControlFeatures,
    PHYSICAL_DEVICE_INLINE_UNIFORM_BLOCK_FEATURES => vk::PhysicalDeviceInlineUniformBlockFeatures,
    PHYSICAL_DEVICE_TEXTURE_COMPRESSION_ASTC_HDR_FEATURES => vk::PhysicalDeviceTextureCompressionASTCHDRFeatures,
    PHYSICAL_DEVICE_DYNAMIC_RENDERING_FEATURES => vk::PhysicalDeviceDynamicRenderingFeatures,
    PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES => vk::PhysicalDeviceShaderIntegerDotProductFeatures,
    PHYSICAL_DEVICE_MAINTENANCE_4_FEATURES => vk::PhysicalDeviceMaintenance4Features,
    PHYSICAL_DEVICE_SHADER_DEMOTE_TO_HELPER_INVOCATION_FEATURES => vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures,
    PHYSICAL_DEVICE_SHADER_SUBGROUP_UNIFORM_CONTROL_FLOW_FEATURES_KHR => vk::PhysicalDeviceShaderSubgroupUniformControlFlowFeaturesKHR,
    PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT => vk::PhysicalDeviceTransformFeedbackFeaturesEXT,
    PHYSICAL_DEVICE_ASTC_DECODE_FEATURES_EXT => vk::PhysicalDeviceASTCDecodeFeaturesEXT,
    PHYSICAL_DEVICE_PIPELINE_ROBUSTNESS_FEATURES_EXT => vk::PhysicalDevicePipelineRobustnessFeaturesEXT,
    PHYSICAL_DEVICE_CONDITIONAL_RENDERING_FEATURES_EXT => vk::PhysicalDeviceConditionalRenderingFeaturesEXT,
    PHYSICAL_DEVICE_DEPTH_CLIP_ENABLE_FEATURES_EXT => vk::PhysicalDeviceDepthClipEnableFeaturesEXT,
    PHYSICAL_DEVICE_PERFORMANCE_QUERY_FEATURES_KHR => vk::PhysicalDevicePerformanceQueryFeaturesKHR,
    PHYSICAL_DEVICE_BLEND_OPERATION_ADVANCED_FEATURES_EXT => vk::PhysicalDeviceBlendOperationAdvancedFeaturesEXT,
    PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR => vk::PhysicalDeviceAccelerationStructureFeaturesKHR,
    PHYSICAL_DEVICE_RAY_TRACING_PIPELINE_FEATURES_KHR => vk::PhysicalDeviceRayTracingPipelineFeaturesKHR,
    PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR => vk::PhysicalDeviceRayQueryFeaturesKHR,
    PHYSICAL_DEVICE_RAY_TRACING_MAINTENANCE_1_FEATURES_KHR => vk::PhysicalDeviceRayTracingMaintenance1FeaturesKHR,
    PHYSICAL_DEVICE_RAY_TRACING_POSITION_FETCH_FEATURES_KHR => vk::PhysicalDeviceRayTracingPositionFetchFeaturesKHR,
    PHYSICAL_DEVICE_PORTABILITY_SUBSET_FEATURES_KHR => vk::PhysicalDevicePortabilitySubsetFeaturesKHR,
    PHYSICAL_DEVICE_SHADER_CLOCK_FEATURES_KHR => vk::PhysicalDeviceShaderClockFeaturesKHR,
    PHYSICAL_DEVICE_GLOBAL_PRIORITY_QUERY_FEATURES_KHR => vk::PhysicalDeviceGlobalPriorityQueryFeaturesKHR,
    PHYSICAL_DEVICE_MESH_SHADER_FEATURES_NV => vk::PhysicalDeviceMeshShaderFeaturesNV,
    PHYSICAL_DEVICE_MESH_SHADER_FEATURES_EXT => vk::PhysicalDeviceMeshShaderFeaturesEXT,
    PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_FEATURES_KHR => vk::PhysicalDeviceFragmentShadingRateFeaturesKHR,
    PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_FEATURES_EXT => vk::PhysicalDeviceFragmentDensityMapFeaturesEXT,
    PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_2_FEATURES_EXT => vk::PhysicalDeviceFragmentDensityMap2FeaturesEXT,
    PHYSICAL_DEVICE_MEMORY_PRIORITY_FEATURES_EXT => vk::PhysicalDeviceMemoryPriorityFeaturesEXT,
    PHYSICAL_DEVICE_PAGEABLE_DEVICE_LOCAL_MEMORY_FEATURES_EXT => vk::PhysicalDevicePageableDeviceLocalMemoryFeaturesEXT,
    PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES_EXT => vk::PhysicalDeviceBufferDeviceAddressFeaturesEXT,
    PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR => vk::PhysicalDevicePresentIdFeaturesKHR,
    PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR => vk::PhysicalDevicePresentWaitFeaturesKHR,
    PHYSICAL_DEVICE_FRAGMENT_SHADER_INTERLOCK_FEATURES_EXT => vk::PhysicalDeviceFragmentShaderInterlockFeaturesEXT,
    PHYSICAL_DEVICE_PROVOKING_VERTEX_FEATURES_EXT => vk::PhysicalDeviceProvokingVertexFeaturesEXT,
    PHYSICAL_DEVICE_MULTI_DRAW_FEATURES_EXT => vk::PhysicalDeviceMultiDrawFeaturesEXT,
    PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_FEATURES_EXT => vk::PhysicalDeviceShaderAtomicFloatFeaturesEXT,
    PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT_2_FEATURES_EXT => vk::PhysicalDeviceShaderAtomicFloat2FeaturesEXT,
    PHYSICAL_DEVICE_SHADER_IMAGE_ATOMIC_INT64_FEATURES_EXT => vk::PhysicalDeviceShaderImageAtomicInt64FeaturesEXT,
    PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT => vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT,
    PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT => vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT,
    PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT => vk::PhysicalDeviceExtendedDynamicState3FeaturesEXT,
    PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT => vk::PhysicalDeviceVertexInputDynamicStateFeaturesEXT,
    PHYSICAL_DEVICE_COLOR_WRITE_ENABLE_FEATURES_EXT => vk::PhysicalDeviceColorWriteEnableFeaturesEXT,
    PHYSICAL_DEVICE_LINE_RASTERIZATION_FEATURES_KHR => vk::PhysicalDeviceLineRasterizationFeaturesKHR,
    PHYSICAL_DEVICE_DEPTH_CLIP_CONTROL_FEATURES_EXT => vk::PhysicalDeviceDepthClipControlFeaturesEXT,
    PHYSICAL_DEVICE_DEPTH_CLAMP_ZERO_ONE_FEATURES_EXT => vk::PhysicalDeviceDepthClampZeroOneFeaturesEXT,
    PHYSICAL_DEVICE_DEPTH_BIAS_CONTROL_FEATURES_EXT => vk::PhysicalDeviceDepthBiasControlFeaturesEXT,
    PHYSICAL_DEVICE_HOST_IMAGE_COPY_FEATURES_EXT => vk::PhysicalDeviceHostImageCopyFeaturesEXT,
    PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT => vk::PhysicalDeviceSwapchainMaintenance1FeaturesEXT,
    PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT => vk::PhysicalDeviceTexelBufferAlignmentFeaturesEXT,
    PHYSICAL_DEVICE_DEVICE_MEMORY_REPORT_FEATURES_EXT => vk::PhysicalDeviceDeviceMemoryReportFeaturesEXT,
    PHYSICAL_DEVICE_ROBUSTNESS_2_FEATURES_EXT => vk::PhysicalDeviceRobustness2FeaturesEXT,
    PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT => vk::PhysicalDeviceCustomBorderColorFeaturesEXT,
    PHYSICAL_DEVICE_BORDER_COLOR_SWIZZLE_FEATURES_EXT => vk::PhysicalDeviceBorderColorSwizzleFeaturesEXT,
    PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT => vk::PhysicalDeviceDescriptorBufferFeaturesEXT,
    PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT => vk::PhysicalDeviceGraphicsPipelineLibraryFeaturesEXT,
    PHYSICAL_DEVICE_SHADER_OBJECT_FEATURES_EXT => vk::PhysicalDeviceShaderObjectFeaturesEXT,
    PHYSICAL_DEVICE_PIPELINE_LIBRARY_GROUP_HANDLES_FEATURES_EXT => vk::PhysicalDevicePipelineLibraryGroupHandlesFeaturesEXT,
    PHYSICAL_DEVICE_FRAGMENT_SHADER_BARYCENTRIC_FEATURES_KHR => vk::PhysicalDeviceFragmentShaderBarycentricFeaturesKHR,
    PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_FEATURES_EXT => vk::PhysicalDeviceImageCompressionControlFeaturesEXT,
    PHYSICAL_DEVICE_4444_FORMATS_FEATURES_EXT => vk::PhysicalDevice4444FormatsFeaturesEXT,
    PHYSICAL_DEVICE_FAULT_FEATURES_EXT => vk::PhysicalDeviceFaultFeaturesEXT,
    PHYSICAL_DEVICE_ADDRESS_BINDING_REPORT_FEATURES_EXT => vk::PhysicalDeviceAddressBindingReportFeaturesEXT,
    PHYSICAL_DEVICE_RGBA10X6_FORMATS_FEATURES_EXT => vk::PhysicalDeviceRGBA10X6FormatsFeaturesEXT,
    PHYSICAL_DEVICE_FRAME_BOUNDARY_FEATURES_EXT => vk::PhysicalDeviceFrameBoundaryFeaturesEXT,
    PHYSICAL_DEVICE_PRIMITIVES_GENERATED_QUERY_FEATURES_EXT => vk::PhysicalDevicePrimitivesGeneratedQueryFeaturesEXT,
    PHYSICAL_DEVICE_IMAGE_VIEW_MIN_LOD_FEATURES_EXT => vk::PhysicalDeviceImageViewMinLodFeaturesEXT,
    PHYSICAL_DEVICE_IMAGE_2D_VIEW_OF_3D_FEATURES_EXT => vk::PhysicalDeviceImage2DViewOf3DFeaturesEXT,
    PHYSICAL_DEVICE_IMAGE_SLICED_VIEW_OF_3D_FEATURES_EXT => vk::PhysicalDeviceImageSlicedViewOf3DFeaturesEXT,
    PHYSICAL_DEVICE_OPACITY_MICROMAP_FEATURES_EXT => vk::PhysicalDeviceOpacityMicromapFeaturesEXT,
    PHYSICAL_DEVICE_SHADER_SUBGROUP_ROTATE_FEATURES_KHR => vk::PhysicalDeviceShaderSubgroupRotateFeaturesKHR,
    PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR => vk::PhysicalDeviceShaderMaximalReconvergenceFeaturesKHR,
    PHYSICAL_DEVICE_SHADER_FLOAT_CONTROLS_2_FEATURES_KHR => vk::PhysicalDeviceShaderFloatControls2FeaturesKHR,
    PHYSICAL_DEVICE_SHADER_EXPECT_ASSUME_FEATURES_KHR => vk::PhysicalDeviceShaderExpectAssumeFeaturesKHR,
    PHYSICAL_DEVICE_SHADER_QUAD_CONTROL_FEATURES_KHR => vk::PhysicalDeviceShaderQuadControlFeaturesKHR,
    PHYSICAL_DEVICE_DYNAMIC_RENDERING_LOCAL_READ_FEATURES_KHR => vk::PhysicalDeviceDynamicRenderingLocalReadFeaturesKHR,
    PHYSICAL_DEVICE_NON_SEAMLESS_CUBE_MAP_FEATURES_EXT => vk::PhysicalDeviceNonSeamlessCubeMapFeaturesEXT,
    PHYSICAL_DEVICE_MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_FEATURES_EXT => vk::PhysicalDeviceMultisampledRenderToSingleSampledFeaturesEXT,
    PHYSICAL_DEVICE_PRIMITIVE_TOPOLOGY_LIST_RESTART_FEATURES_EXT => vk::PhysicalDevicePrimitiveTopologyListRestartFeaturesEXT,
    PHYSICAL_DEVICE_LEGACY_DITHERING_FEATURES_EXT => vk::PhysicalDeviceLegacyDitheringFeaturesEXT,
    PHYSICAL_DEVICE_PIPELINE_PROTECTED_ACCESS_FEATURES_EXT => vk::PhysicalDevicePipelineProtectedAccessFeaturesEXT,
    PHYSICAL_DEVICE_MAINTENANCE_5_FEATURES_KHR => vk::PhysicalDeviceMaintenance5FeaturesKHR,
    PHYSICAL_DEVICE_MAINTENANCE_6_FEATURES_KHR => vk::PhysicalDeviceMaintenance6FeaturesKHR,
    PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_KHR => vk::PhysicalDeviceVertexAttributeDivisorFeaturesKHR,
    PHYSICAL_DEVICE_INDEX_TYPE_UINT8_FEATURES_KHR => vk::PhysicalDeviceIndexTypeUint8FeaturesKHR,
    PHYSICAL_DEVICE_MUTABLE_DESCRIPTOR_TYPE_FEATURES_EXT => vk::PhysicalDeviceMutableDescriptorTypeFeaturesEXT,
    PHYSICAL_DEVICE_SHADER_MODULE_IDENTIFIER_FEATURES_EXT => vk::PhysicalDeviceShaderModuleIdentifierFeaturesEXT,
    PHYSICAL_DEVICE_NESTED_COMMAND_BUFFER_FEATURES_EXT => vk::PhysicalDeviceNestedCommandBufferFeaturesEXT,
    PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_LAYOUT_FEATURES_EXT => vk::PhysicalDeviceAttachmentFeedbackLoopLayoutFeaturesEXT,
    PHYSICAL_DEVICE_ATTACHMENT_FEEDBACK_LOOP_DYNAMIC_STATE_FEATURES_EXT => vk::PhysicalDeviceAttachmentFeedbackLoopDynamicStateFeaturesEXT,
    PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR => vk::PhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR,
    PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR => vk::PhysicalDeviceCooperativeMatrixFeaturesKHR,
    PHYSICAL_DEVICE_EXCLUSIVE_SCISSOR_FEATURES_NV => vk::PhysicalDeviceExclusiveScissorFeaturesNV,
    PHYSICAL_DEVICE_COVERAGE_REDUCTION_MODE_FEATURES_NV => vk::PhysicalDeviceCoverageReductionModeFeaturesNV,
    PHYSICAL_DEVICE_RASTERIZATION_ORDER_ATTACHMENT_ACCESS_FEATURES_EXT => vk::PhysicalDeviceRasterizationOrderAttachmentAccessFeaturesEXT,
    PHYSICAL_DEVICE_YCBCR_2_PLANE_444_FORMATS_FEATURES_EXT => vk::PhysicalDeviceYcbcr2Plane444FormatsFeaturesEXT,
    PHYSICAL_DEVICE_RELAXED_LINE_RASTERIZATION_FEATURES_IMG => vk::PhysicalDeviceRelaxedLineRasterizationFeaturesIMG,
    PHYSICAL_DEVICE_MAP_MEMORY_PLACED_FEATURES_EXT => vk::PhysicalDeviceMapMemoryPlacedFeaturesEXT,
    PHYSICAL_DEVICE_EXTERNAL_FORMAT_RESOLVE_FEATURES_ANDROID => vk::PhysicalDeviceExternalFormatResolveFeaturesANDROID,
    PHYSICAL_DEVICE_CLUSTER_CULLING_SHADER_FEATURES_HUAWEI => vk::PhysicalDeviceClusterCullingShaderFeaturesHUAWEI,
    PHYSICAL_DEVICE_CLUSTER_CULLING_SHADER_VRS_FEATURES_HUAWEI => vk::PhysicalDeviceClusterCullingShaderVrsFeaturesHUAWEI,
    PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD => vk::PhysicalDeviceCoherentMemoryFeaturesAMD,
    PHYSICAL_DEVICE_COMPUTE_SHADER_DERIVATIVES_FEATURES_NV => vk::PhysicalDeviceComputeShaderDerivativesFeaturesNV,
    PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_NV => vk::PhysicalDeviceCooperativeMatrixFeaturesNV,
    PHYSICAL_DEVICE_COPY_MEMORY_INDIRECT_FEATURES_NV => vk::PhysicalDeviceCopyMemoryIndirectFeaturesNV,
    PHYSICAL_DEVICE_CORNER_SAMPLED_IMAGE_FEATURES_NV => vk::PhysicalDeviceCornerSampledImageFeaturesNV,
    PHYSICAL_DEVICE_CUBIC_CLAMP_FEATURES_QCOM => vk::PhysicalDeviceCubicClampFeaturesQCOM,
    PHYSICAL_DEVICE_CUBIC_WEIGHTS_FEATURES_QCOM => vk::PhysicalDeviceCubicWeightsFeaturesQCOM,
    PHYSICAL_DEVICE_CUDA_KERNEL_LAUNCH_FEATURES_NV => vk::PhysicalDeviceCudaKernelLaunchFeaturesNV,
    PHYSICAL_DEVICE_DEDICATED_ALLOCATION_IMAGE_ALIASING_FEATURES_NV => vk::PhysicalDeviceDedicatedAllocationImageAliasingFeaturesNV,
    PHYSICAL_DEVICE_DESCRIPTOR_POOL_OVERALLOCATION_FEATURES_NV => vk::PhysicalDeviceDescriptorPoolOverallocationFeaturesNV,
    PHYSICAL_DEVICE_DESCRIPTOR_SET_HOST_MAPPING_FEATURES_VALVE => vk::PhysicalDeviceDescriptorSetHostMappingFeaturesVALVE,
    PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_COMPUTE_FEATURES_NV => vk::PhysicalDeviceDeviceGeneratedCommandsComputeFeaturesNV,
    PHYSICAL_DEVICE_DEVICE_GENERATED_COMMANDS_FEATURES_NV => vk::PhysicalDeviceDeviceGeneratedCommandsFeaturesNV,
    PHYSICAL_DEVICE_DIAGNOSTICS_CONFIG_FEATURES_NV => vk::PhysicalDeviceDiagnosticsConfigFeaturesNV,
    PHYSICAL_DEVICE_DISPLACEMENT_MICROMAP_FEATURES_NV => vk::PhysicalDeviceDisplacementMicromapFeaturesNV,
    PHYSICAL_DEVICE_DYNAMIC_RENDERING_UNUSED_ATTACHMENTS_FEATURES_EXT => vk::PhysicalDeviceDynamicRenderingUnusedAttachmentsFeaturesEXT,
    PHYSICAL_DEVICE_EXTENDED_SPARSE_ADDRESS_SPACE_FEATURES_NV => vk::PhysicalDeviceExtendedSparseAddressSpaceFeaturesNV,
    PHYSICAL_DEVICE_EXTERNAL_MEMORY_RDMA_FEATURES_NV => vk::PhysicalDeviceExternalMemoryRDMAFeaturesNV,
    PHYSICAL_DEVICE_FRAGMENT_DENSITY_MAP_OFFSET_FEATURES_QCOM => vk::PhysicalDeviceFragmentDensityMapOffsetFeaturesQCOM,
    PHYSICAL_DEVICE_FRAGMENT_SHADING_RATE_ENUMS_FEATURES_NV => vk::PhysicalDeviceFragmentShadingRateEnumsFeaturesNV,
    PHYSICAL_DEVICE_IMAGE_COMPRESSION_CONTROL_SWAPCHAIN_FEATURES_EXT => vk::PhysicalDeviceImageCompressionControlSwapchainFeaturesEXT,
    PHYSICAL_DEVICE_IMAGE_PROCESSING_2_FEATURES_QCOM => vk::PhysicalDeviceImageProcessing2FeaturesQCOM,
    PHYSICAL_DEVICE_IMAGE_PROCESSING_FEATURES_QCOM => vk::PhysicalDeviceImageProcessingFeaturesQCOM,
    PHYSICAL_DEVICE_INHERITED_VIEWPORT_SCISSOR_FEATURES_NV => vk::PhysicalDeviceInheritedViewportScissorFeaturesNV,
    PHYSICAL_DEVICE_INVOCATION_MASK_FEATURES_HUAWEI => vk::PhysicalDeviceInvocationMaskFeaturesHUAWEI,
    PHYSICAL_DEVICE_LINEAR_COLOR_ATTACHMENT_FEATURES_NV => vk::PhysicalDeviceLinearColorAttachmentFeaturesNV,
    PHYSICAL_DEVICE_MEMORY_DECOMPRESSION_FEATURES_NV => vk::PhysicalDeviceMemoryDecompressionFeaturesNV,
    PHYSICAL_DEVICE_MULTIVIEW_PER_VIEW_RENDER_AREAS_FEATURES_QCOM => vk::PhysicalDeviceMultiviewPerViewRenderAreasFeaturesQCOM,
    PHYSICAL_DEVICE_MULTIVIEW_PER_VIEW_VIEWPORTS_FEATURES_QCOM => vk::PhysicalDeviceMultiviewPerViewViewportsFeaturesQCOM,
    PHYSICAL_DEVICE_OPTICAL_FLOW_FEATURES_NV => vk::PhysicalDeviceOpticalFlowFeaturesNV,
    PHYSICAL_DEVICE_PER_STAGE_DESCRIPTOR_SET_FEATURES_NV => vk::PhysicalDevicePerStageDescriptorSetFeaturesNV,
    PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR => vk::PhysicalDevicePipelineExecutablePropertiesFeaturesKHR,
    PHYSICAL_DEVICE_PIPELINE_PROPERTIES_FEATURES_EXT => vk::PhysicalDevicePipelinePropertiesFeaturesEXT,
    PHYSICAL_DEVICE_PRESENT_BARRIER_FEATURES_NV => vk::PhysicalDevicePresentBarrierFeaturesNV,
    PHYSICAL_DEVICE_RAW_ACCESS_CHAINS_FEATURES_NV => vk::PhysicalDeviceRawAccessChainsFeaturesNV,
    PHYSICAL_DEVICE_RAY_TRACING_INVOCATION_REORDER_FEATURES_NV => vk::PhysicalDeviceRayTracingInvocationReorderFeaturesNV,
    PHYSICAL_DEVICE_RAY_TRACING_MOTION_BLUR_FEATURES_NV => vk::PhysicalDeviceRayTracingMotionBlurFeaturesNV,
    PHYSICAL_DEVICE_RAY_TRACING_VALIDATION_FEATURES_NV => vk::PhysicalDeviceRayTracingValidationFeaturesNV,
    PHYSICAL_DEVICE_RENDER_PASS_STRIPED_FEATURES_ARM => vk::PhysicalDeviceRenderPassStripedFeaturesARM,
    PHYSICAL_DEVICE_REPRESENTATIVE_FRAGMENT_TEST_FEATURES_NV => vk::PhysicalDeviceRepresentativeFragmentTestFeaturesNV,
    PHYSICAL_DEVICE_SCHEDULING_CONTROLS_FEATURES_ARM => vk::PhysicalDeviceSchedulingControlsFeaturesARM,
    PHYSICAL_DEVICE_SHADER_ATOMIC_FLOAT16_VECTOR_FEATURES_NV => vk::PhysicalDeviceShaderAtomicFloat16VectorFeaturesNV,
    PHYSICAL_DEVICE_SHADER_CORE_BUILTINS_FEATURES_ARM => vk::PhysicalDeviceShaderCoreBuiltinsFeaturesARM,
    PHYSICAL_DEVICE_SHADER_EARLY_AND_LATE_FRAGMENT_TESTS_FEATURES_AMD => vk::PhysicalDeviceShaderEarlyAndLateFragmentTestsFeaturesAMD,
    PHYSICAL_DEVICE_SHADER_IMAGE_FOOTPRINT_FEATURES_NV => vk::PhysicalDeviceShaderImageFootprintFeaturesNV,
    PHYSICAL_DEVICE_SHADER_SM_BUILTINS_FEATURES_NV => vk::PhysicalDeviceShaderSMBuiltinsFeaturesNV,
    PHYSICAL_DEVICE_SHADER_TILE_IMAGE_FEATURES_EXT => vk::PhysicalDeviceShaderTileImageFeaturesEXT,
    PHYSICAL_DEVICE_SHADING_RATE_IMAGE_FEATURES_NV => vk::PhysicalDeviceShadingRateImageFeaturesNV,
    PHYSICAL_DEVICE_SUBPASS_MERGE_FEEDBACK_FEATURES_EXT => vk::PhysicalDeviceSubpassMergeFeedbackFeaturesEXT,
    PHYSICAL_DEVICE_SUBPASS_SHADING_FEATURES_HUAWEI => vk::PhysicalDeviceSubpassShadingFeaturesHUAWEI,
    PHYSICAL_DEVICE_TILE_PROPERTIES_FEATURES_QCOM => vk::PhysicalDeviceTilePropertiesFeaturesQCOM,
    PHYSICAL_DEVICE_VIDEO_MAINTENANCE_1_FEATURES_KHR => vk::PhysicalDeviceVideoMaintenance1FeaturesKHR,
    PHYSICAL_DEVICE_YCBCR_DEGAMMA_FEATURES_QCOM => vk::PhysicalDeviceYcbcrDegammaFeaturesQCOM,
    PHYSICAL_DEVICE_YCBCR_IMAGE_ARRAYS_FEATURES_EXT => vk::PhysicalDeviceYcbcrImageArraysFeaturesEXT,
}

const VULKAN_1_4_FEATURES_TYPE: i32 = 55;
const VULKAN_1_4_FEATURES_BYTES: usize = 100;
const VULKAN_1_4_FEATURES_NAME: &str = "PHYSICAL_DEVICE_VULKAN_1_4_FEATURES";

pub struct FeatureChain {
    pub blocks: Vec<FeatureBlock>,
    pub unknown: Vec<u32>,
}

impl FeatureChain {
    pub fn read(info: &vk::DeviceCreateInfo<'_>) -> Self {
        let mut chain = Self {
            blocks: Vec::new(),
            unknown: Vec::new(),
        };
        let mut node = info.p_next.cast::<Header>();
        while !node.is_null() {
            let header = unsafe { &*node };
            let structure_type = header.s_type;
            node = header.p_next.cast::<Header>();
            if structure_type == LOADER_INSTANCE_CREATE_INFO
                || structure_type == LOADER_DEVICE_CREATE_INFO
            {
                continue;
            }
            if std::env::var_os("LAMPAS_TRACE_FEATURES").is_some() {
                eprintln!("trace feature {structure_type}");
            }
            match feature_size(structure_type) {
                Some((name, size)) => {
                    let values = read_values(header, size);
                    chain.blocks.push(FeatureBlock::of(
                        structure_type as u32,
                        format!("VK_STRUCTURE_TYPE_{name}"),
                        values,
                    ));
                }
                None => {
                    crate::state::warning_now(format!(
                        "the device creation chain carries structure type {structure_type}, which lampas does not recognize, so replay cannot rebuild the device it describes"
                    ));
                    chain.unknown.push(structure_type as u32);
                }
            }
        }
        if info.p_enabled_features.is_null() {
            return chain;
        }
        let core = unsafe { &*info.p_enabled_features };
        let core_block = FeatureBlock::of(
            vk::StructureType::PHYSICAL_DEVICE_FEATURES_2.as_raw() as u32,
            "VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2",
            read_core_values(core),
        );
        match chain.blocks.iter_mut().find(|block| {
            block.structure_type == vk::StructureType::PHYSICAL_DEVICE_FEATURES_2.as_raw() as u32
        }) {
            Some(block) => {
                for (target, value) in block.values.iter_mut().zip(core_block.values) {
                    *target = value;
                }
            }
            None => chain.blocks.insert(0, core_block),
        }
        chain
    }
}

#[repr(C)]
struct Header {
    s_type: i32,
    p_next: *const c_void,
}

fn feature_size(structure_type: i32) -> Option<(&'static str, usize)> {
    if structure_type == VULKAN_1_4_FEATURES_TYPE {
        return Some((VULKAN_1_4_FEATURES_NAME, VULKAN_1_4_FEATURES_BYTES));
    }
    FEATURE_STRUCTS
        .iter()
        .find(|(candidate, _, _)| *candidate == structure_type)
        .map(|(_, name, size)| (*name, *size))
        .filter(|(_, size)| size % 4 == 0 && *size > STRUCTURE_HEADER_BYTES)
}

fn read_values(header: &Header, size: usize) -> Vec<u32> {
    let count = (size - STRUCTURE_HEADER_BYTES) / 4;
    let base =
        unsafe { (header as *const Header as *const u8).add(STRUCTURE_HEADER_BYTES) as *const u32 };
    unsafe { std::slice::from_raw_parts(base, count) }.to_vec()
}

fn read_core_values(features: &vk::PhysicalDeviceFeatures) -> Vec<u32> {
    let base = features as *const vk::PhysicalDeviceFeatures as *const u32;
    let count = size_of::<vk::PhysicalDeviceFeatures>() / 4;
    unsafe { std::slice::from_raw_parts(base, count) }.to_vec()
}
