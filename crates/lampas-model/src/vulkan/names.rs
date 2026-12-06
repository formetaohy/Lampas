pub fn combine(flags: &[(u32, &'static str)], value: u32) -> String {
    let mut remaining = value;
    let mut parts: Vec<&str> = Vec::new();
    for (bit, name) in flags {
        if remaining & bit == *bit {
            parts.push(name);
            remaining &= !bit;
        }
    }
    if remaining != 0 {
        parts.push("unknown");
    }
    if parts.is_empty() {
        return "none".to_owned();
    }
    parts.join(" | ")
}

pub fn format(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("UNDEFINED"),
        1 => Some("R4G4_UNORM_PACK8"),
        2 => Some("R4G4B4A4_UNORM_PACK16"),
        3 => Some("B4G4R4A4_UNORM_PACK16"),
        4 => Some("R5G6B5_UNORM_PACK16"),
        5 => Some("B5G6R5_UNORM_PACK16"),
        6 => Some("R5G5B5A1_UNORM_PACK16"),
        7 => Some("B5G5R5A1_UNORM_PACK16"),
        8 => Some("A1R5G5B5_UNORM_PACK16"),
        9 => Some("R8_UNORM"),
        10 => Some("R8_SNORM"),
        11 => Some("R8_USCALED"),
        12 => Some("R8_SSCALED"),
        13 => Some("R8_UINT"),
        14 => Some("R8_SINT"),
        15 => Some("R8_SRGB"),
        16 => Some("R8G8_UNORM"),
        17 => Some("R8G8_SNORM"),
        18 => Some("R8G8_USCALED"),
        19 => Some("R8G8_SSCALED"),
        20 => Some("R8G8_UINT"),
        21 => Some("R8G8_SINT"),
        22 => Some("R8G8_SRGB"),
        23 => Some("R8G8B8_UNORM"),
        24 => Some("R8G8B8_SNORM"),
        25 => Some("R8G8B8_USCALED"),
        26 => Some("R8G8B8_SSCALED"),
        27 => Some("R8G8B8_UINT"),
        28 => Some("R8G8B8_SINT"),
        29 => Some("R8G8B8_SRGB"),
        30 => Some("B8G8R8_UNORM"),
        31 => Some("B8G8R8_SNORM"),
        32 => Some("B8G8R8_USCALED"),
        33 => Some("B8G8R8_SSCALED"),
        34 => Some("B8G8R8_UINT"),
        35 => Some("B8G8R8_SINT"),
        36 => Some("B8G8R8_SRGB"),
        37 => Some("R8G8B8A8_UNORM"),
        38 => Some("R8G8B8A8_SNORM"),
        39 => Some("R8G8B8A8_USCALED"),
        40 => Some("R8G8B8A8_SSCALED"),
        41 => Some("R8G8B8A8_UINT"),
        42 => Some("R8G8B8A8_SINT"),
        43 => Some("R8G8B8A8_SRGB"),
        44 => Some("B8G8R8A8_UNORM"),
        45 => Some("B8G8R8A8_SNORM"),
        46 => Some("B8G8R8A8_USCALED"),
        47 => Some("B8G8R8A8_SSCALED"),
        48 => Some("B8G8R8A8_UINT"),
        49 => Some("B8G8R8A8_SINT"),
        50 => Some("B8G8R8A8_SRGB"),
        51 => Some("A8B8G8R8_UNORM_PACK32"),
        52 => Some("A8B8G8R8_SNORM_PACK32"),
        53 => Some("A8B8G8R8_USCALED_PACK32"),
        54 => Some("A8B8G8R8_SSCALED_PACK32"),
        55 => Some("A8B8G8R8_UINT_PACK32"),
        56 => Some("A8B8G8R8_SINT_PACK32"),
        57 => Some("A8B8G8R8_SRGB_PACK32"),
        58 => Some("A2R10G10B10_UNORM_PACK32"),
        59 => Some("A2R10G10B10_SNORM_PACK32"),
        60 => Some("A2R10G10B10_USCALED_PACK32"),
        61 => Some("A2R10G10B10_SSCALED_PACK32"),
        62 => Some("A2R10G10B10_UINT_PACK32"),
        63 => Some("A2R10G10B10_SINT_PACK32"),
        64 => Some("A2B10G10R10_UNORM_PACK32"),
        65 => Some("A2B10G10R10_SNORM_PACK32"),
        66 => Some("A2B10G10R10_USCALED_PACK32"),
        67 => Some("A2B10G10R10_SSCALED_PACK32"),
        68 => Some("A2B10G10R10_UINT_PACK32"),
        69 => Some("A2B10G10R10_SINT_PACK32"),
        70 => Some("R16_UNORM"),
        71 => Some("R16_SNORM"),
        72 => Some("R16_USCALED"),
        73 => Some("R16_SSCALED"),
        74 => Some("R16_UINT"),
        75 => Some("R16_SINT"),
        76 => Some("R16_SFLOAT"),
        77 => Some("R16G16_UNORM"),
        78 => Some("R16G16_SNORM"),
        79 => Some("R16G16_USCALED"),
        80 => Some("R16G16_SSCALED"),
        81 => Some("R16G16_UINT"),
        82 => Some("R16G16_SINT"),
        83 => Some("R16G16_SFLOAT"),
        84 => Some("R16G16B16_UNORM"),
        85 => Some("R16G16B16_SNORM"),
        86 => Some("R16G16B16_USCALED"),
        87 => Some("R16G16B16_SSCALED"),
        88 => Some("R16G16B16_UINT"),
        89 => Some("R16G16B16_SINT"),
        90 => Some("R16G16B16_SFLOAT"),
        91 => Some("R16G16B16A16_UNORM"),
        92 => Some("R16G16B16A16_SNORM"),
        93 => Some("R16G16B16A16_USCALED"),
        94 => Some("R16G16B16A16_SSCALED"),
        95 => Some("R16G16B16A16_UINT"),
        96 => Some("R16G16B16A16_SINT"),
        97 => Some("R16G16B16A16_SFLOAT"),
        98 => Some("R32_UINT"),
        99 => Some("R32_SINT"),
        100 => Some("R32_SFLOAT"),
        101 => Some("R32G32_UINT"),
        102 => Some("R32G32_SINT"),
        103 => Some("R32G32_SFLOAT"),
        104 => Some("R32G32B32_UINT"),
        105 => Some("R32G32B32_SINT"),
        106 => Some("R32G32B32_SFLOAT"),
        107 => Some("R32G32B32A32_UINT"),
        108 => Some("R32G32B32A32_SINT"),
        109 => Some("R32G32B32A32_SFLOAT"),
        110 => Some("R64_UINT"),
        111 => Some("R64_SINT"),
        112 => Some("R64_SFLOAT"),
        113 => Some("R64G64_UINT"),
        114 => Some("R64G64_SINT"),
        115 => Some("R64G64_SFLOAT"),
        116 => Some("R64G64B64_UINT"),
        117 => Some("R64G64B64_SINT"),
        118 => Some("R64G64B64_SFLOAT"),
        119 => Some("R64G64B64A64_UINT"),
        120 => Some("R64G64B64A64_SINT"),
        121 => Some("R64G64B64A64_SFLOAT"),
        122 => Some("B10G11R11_UFLOAT_PACK32"),
        123 => Some("E5B9G9R9_UFLOAT_PACK32"),
        124 => Some("D16_UNORM"),
        125 => Some("X8_D24_UNORM_PACK32"),
        126 => Some("D32_SFLOAT"),
        127 => Some("S8_UINT"),
        128 => Some("D16_UNORM_S8_UINT"),
        129 => Some("D24_UNORM_S8_UINT"),
        130 => Some("D32_SFLOAT_S8_UINT"),
        131 => Some("BC1_RGB_UNORM_BLOCK"),
        132 => Some("BC1_RGB_SRGB_BLOCK"),
        133 => Some("BC1_RGBA_UNORM_BLOCK"),
        134 => Some("BC1_RGBA_SRGB_BLOCK"),
        135 => Some("BC2_UNORM_BLOCK"),
        136 => Some("BC2_SRGB_BLOCK"),
        137 => Some("BC3_UNORM_BLOCK"),
        138 => Some("BC3_SRGB_BLOCK"),
        139 => Some("BC4_UNORM_BLOCK"),
        140 => Some("BC4_SNORM_BLOCK"),
        141 => Some("BC5_UNORM_BLOCK"),
        142 => Some("BC5_SNORM_BLOCK"),
        143 => Some("BC6H_UFLOAT_BLOCK"),
        144 => Some("BC6H_SFLOAT_BLOCK"),
        145 => Some("BC7_UNORM_BLOCK"),
        146 => Some("BC7_SRGB_BLOCK"),
        147 => Some("ETC2_R8G8B8_UNORM_BLOCK"),
        148 => Some("ETC2_R8G8B8_SRGB_BLOCK"),
        149 => Some("ETC2_R8G8B8A1_UNORM_BLOCK"),
        150 => Some("ETC2_R8G8B8A1_SRGB_BLOCK"),
        151 => Some("ETC2_R8G8B8A8_UNORM_BLOCK"),
        152 => Some("ETC2_R8G8B8A8_SRGB_BLOCK"),
        153 => Some("EAC_R11_UNORM_BLOCK"),
        154 => Some("EAC_R11_SNORM_BLOCK"),
        155 => Some("EAC_R11G11_UNORM_BLOCK"),
        156 => Some("EAC_R11G11_SNORM_BLOCK"),
        157 => Some("ASTC_4x4_UNORM_BLOCK"),
        158 => Some("ASTC_4x4_SRGB_BLOCK"),
        159 => Some("ASTC_5x4_UNORM_BLOCK"),
        160 => Some("ASTC_5x4_SRGB_BLOCK"),
        161 => Some("ASTC_5x5_UNORM_BLOCK"),
        162 => Some("ASTC_5x5_SRGB_BLOCK"),
        163 => Some("ASTC_6x5_UNORM_BLOCK"),
        164 => Some("ASTC_6x5_SRGB_BLOCK"),
        165 => Some("ASTC_6x6_UNORM_BLOCK"),
        166 => Some("ASTC_6x6_SRGB_BLOCK"),
        167 => Some("ASTC_8x5_UNORM_BLOCK"),
        168 => Some("ASTC_8x5_SRGB_BLOCK"),
        169 => Some("ASTC_8x6_UNORM_BLOCK"),
        170 => Some("ASTC_8x6_SRGB_BLOCK"),
        171 => Some("ASTC_8x8_UNORM_BLOCK"),
        172 => Some("ASTC_8x8_SRGB_BLOCK"),
        173 => Some("ASTC_10x5_UNORM_BLOCK"),
        174 => Some("ASTC_10x5_SRGB_BLOCK"),
        175 => Some("ASTC_10x6_UNORM_BLOCK"),
        176 => Some("ASTC_10x6_SRGB_BLOCK"),
        177 => Some("ASTC_10x8_UNORM_BLOCK"),
        178 => Some("ASTC_10x8_SRGB_BLOCK"),
        179 => Some("ASTC_10x10_UNORM_BLOCK"),
        180 => Some("ASTC_10x10_SRGB_BLOCK"),
        181 => Some("ASTC_12x10_UNORM_BLOCK"),
        182 => Some("ASTC_12x10_SRGB_BLOCK"),
        183 => Some("ASTC_12x12_UNORM_BLOCK"),
        184 => Some("ASTC_12x12_SRGB_BLOCK"),
        1000054000 => Some("PVRTC1_2BPP_UNORM_BLOCK_IMG"),
        1000054001 => Some("PVRTC1_4BPP_UNORM_BLOCK_IMG"),
        1000054002 => Some("PVRTC2_2BPP_UNORM_BLOCK_IMG"),
        1000054003 => Some("PVRTC2_4BPP_UNORM_BLOCK_IMG"),
        1000054004 => Some("PVRTC1_2BPP_SRGB_BLOCK_IMG"),
        1000054005 => Some("PVRTC1_4BPP_SRGB_BLOCK_IMG"),
        1000054006 => Some("PVRTC2_2BPP_SRGB_BLOCK_IMG"),
        1000054007 => Some("PVRTC2_4BPP_SRGB_BLOCK_IMG"),
        1000066000 => Some("ASTC_4x4_SFLOAT_BLOCK"),
        1000066001 => Some("ASTC_5x4_SFLOAT_BLOCK"),
        1000066002 => Some("ASTC_5x5_SFLOAT_BLOCK"),
        1000066003 => Some("ASTC_6x5_SFLOAT_BLOCK"),
        1000066004 => Some("ASTC_6x6_SFLOAT_BLOCK"),
        1000066005 => Some("ASTC_8x5_SFLOAT_BLOCK"),
        1000066006 => Some("ASTC_8x6_SFLOAT_BLOCK"),
        1000066007 => Some("ASTC_8x8_SFLOAT_BLOCK"),
        1000066008 => Some("ASTC_10x5_SFLOAT_BLOCK"),
        1000066009 => Some("ASTC_10x6_SFLOAT_BLOCK"),
        1000066010 => Some("ASTC_10x8_SFLOAT_BLOCK"),
        1000066011 => Some("ASTC_10x10_SFLOAT_BLOCK"),
        1000066012 => Some("ASTC_12x10_SFLOAT_BLOCK"),
        1000066013 => Some("ASTC_12x12_SFLOAT_BLOCK"),
        1000156000 => Some("G8B8G8R8_422_UNORM"),
        1000156001 => Some("B8G8R8G8_422_UNORM"),
        1000156002 => Some("G8_B8_R8_3PLANE_420_UNORM"),
        1000156003 => Some("G8_B8R8_2PLANE_420_UNORM"),
        1000156004 => Some("G8_B8_R8_3PLANE_422_UNORM"),
        1000156005 => Some("G8_B8R8_2PLANE_422_UNORM"),
        1000156006 => Some("G8_B8_R8_3PLANE_444_UNORM"),
        1000156007 => Some("R10X6_UNORM_PACK16"),
        1000156008 => Some("R10X6G10X6_UNORM_2PACK16"),
        1000156009 => Some("R10X6G10X6B10X6A10X6_UNORM_4PACK16"),
        1000156010 => Some("G10X6B10X6G10X6R10X6_422_UNORM_4PACK16"),
        1000156011 => Some("B10X6G10X6R10X6G10X6_422_UNORM_4PACK16"),
        1000156012 => Some("G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16"),
        1000156013 => Some("G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16"),
        1000156014 => Some("G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16"),
        1000156015 => Some("G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16"),
        1000156016 => Some("G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16"),
        1000156017 => Some("R12X4_UNORM_PACK16"),
        1000156018 => Some("R12X4G12X4_UNORM_2PACK16"),
        1000156019 => Some("R12X4G12X4B12X4A12X4_UNORM_4PACK16"),
        1000156020 => Some("G12X4B12X4G12X4R12X4_422_UNORM_4PACK16"),
        1000156021 => Some("B12X4G12X4R12X4G12X4_422_UNORM_4PACK16"),
        1000156022 => Some("G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16"),
        1000156023 => Some("G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16"),
        1000156024 => Some("G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16"),
        1000156025 => Some("G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16"),
        1000156026 => Some("G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16"),
        1000156027 => Some("G16B16G16R16_422_UNORM"),
        1000156028 => Some("B16G16R16G16_422_UNORM"),
        1000156029 => Some("G16_B16_R16_3PLANE_420_UNORM"),
        1000156030 => Some("G16_B16R16_2PLANE_420_UNORM"),
        1000156031 => Some("G16_B16_R16_3PLANE_422_UNORM"),
        1000156032 => Some("G16_B16R16_2PLANE_422_UNORM"),
        1000156033 => Some("G16_B16_R16_3PLANE_444_UNORM"),
        1000330000 => Some("G8_B8R8_2PLANE_444_UNORM"),
        1000330001 => Some("G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16"),
        1000330002 => Some("G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16"),
        1000330003 => Some("G16_B16R16_2PLANE_444_UNORM"),
        1000340000 => Some("A4R4G4B4_UNORM_PACK16"),
        1000340001 => Some("A4B4G4R4_UNORM_PACK16"),
        1000460000 => Some("R8_BOOL_ARM"),
        1000464000 => Some("R16G16_SFIXED5_NV"),
        1000470000 => Some("A1B5G5R5_UNORM_PACK16"),
        1000470001 => Some("A8_UNORM"),
        1000609000 => Some("R10X6_UINT_PACK16_ARM"),
        1000609001 => Some("R10X6G10X6_UINT_2PACK16_ARM"),
        1000609002 => Some("R10X6G10X6B10X6A10X6_UINT_4PACK16_ARM"),
        1000609003 => Some("R12X4_UINT_PACK16_ARM"),
        1000609004 => Some("R12X4G12X4_UINT_2PACK16_ARM"),
        1000609005 => Some("R12X4G12X4B12X4A12X4_UINT_4PACK16_ARM"),
        1000609006 => Some("R14X2_UINT_PACK16_ARM"),
        1000609007 => Some("R14X2G14X2_UINT_2PACK16_ARM"),
        1000609008 => Some("R14X2G14X2B14X2A14X2_UINT_4PACK16_ARM"),
        1000609009 => Some("R14X2_UNORM_PACK16_ARM"),
        1000609010 => Some("R14X2G14X2_UNORM_2PACK16_ARM"),
        1000609011 => Some("R14X2G14X2B14X2A14X2_UNORM_4PACK16_ARM"),
        1000609012 => Some("G14X2_B14X2R14X2_2PLANE_420_UNORM_3PACK16_ARM"),
        1000609013 => Some("G14X2_B14X2R14X2_2PLANE_422_UNORM_3PACK16_ARM"),
        _ => None,
    }
}

pub fn descriptor_type(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("SAMPLER"),
        1 => Some("COMBINED_IMAGE_SAMPLER"),
        2 => Some("SAMPLED_IMAGE"),
        3 => Some("STORAGE_IMAGE"),
        4 => Some("UNIFORM_TEXEL_BUFFER"),
        5 => Some("STORAGE_TEXEL_BUFFER"),
        6 => Some("UNIFORM_BUFFER"),
        7 => Some("STORAGE_BUFFER"),
        8 => Some("UNIFORM_BUFFER_DYNAMIC"),
        9 => Some("STORAGE_BUFFER_DYNAMIC"),
        10 => Some("INPUT_ATTACHMENT"),
        1000138000 => Some("INLINE_UNIFORM_BLOCK"),
        1000150000 => Some("ACCELERATION_STRUCTURE_KHR"),
        1000165000 => Some("ACCELERATION_STRUCTURE_NV"),
        1000351000 => Some("MUTABLE_EXT"),
        1000440000 => Some("SAMPLE_WEIGHT_IMAGE_QCOM"),
        1000440001 => Some("BLOCK_MATCH_IMAGE_QCOM"),
        1000460000 => Some("TENSOR_ARM"),
        1000570000 => Some("PARTITIONED_ACCELERATION_STRUCTURE_NV"),
        _ => None,
    }
}

pub fn attachment_load_op(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("LOAD"),
        1 => Some("CLEAR"),
        2 => Some("DONT_CARE"),
        1000400000 => Some("NONE"),
        _ => None,
    }
}

pub fn attachment_store_op(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("STORE"),
        1 => Some("DONT_CARE"),
        1000301000 => Some("NONE"),
        _ => None,
    }
}

pub fn resolve_mode(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("NONE"),
        1 => Some("SAMPLE_ZERO"),
        2 => Some("AVERAGE"),
        4 => Some("MINIMUM"),
        8 => Some("MAXIMUM"),
        16 => Some("EXTERNAL"),
        _ => None,
    }
}

pub fn compare_op(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("NEVER"),
        1 => Some("LESS"),
        2 => Some("EQUAL"),
        3 => Some("LESS_OR_EQUAL"),
        4 => Some("GREATER"),
        5 => Some("NOT_EQUAL"),
        6 => Some("GREATER_OR_EQUAL"),
        7 => Some("ALWAYS"),
        _ => None,
    }
}

pub fn primitive_topology(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("POINT_LIST"),
        1 => Some("LINE_LIST"),
        2 => Some("LINE_STRIP"),
        3 => Some("TRIANGLE_LIST"),
        4 => Some("TRIANGLE_STRIP"),
        5 => Some("TRIANGLE_FAN"),
        6 => Some("LINE_LIST_WITH_ADJACENCY"),
        7 => Some("LINE_STRIP_WITH_ADJACENCY"),
        8 => Some("TRIANGLE_LIST_WITH_ADJACENCY"),
        9 => Some("TRIANGLE_STRIP_WITH_ADJACENCY"),
        10 => Some("PATCH_LIST"),
        _ => None,
    }
}

pub fn index_type(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("UINT16"),
        1 => Some("UINT32"),
        1000165000 => Some("NONE_KHR"),
        1000265000 => Some("UINT8"),
        _ => None,
    }
}

pub fn image_tiling(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("OPTIMAL"),
        1 => Some("LINEAR"),
        1000158000 => Some("DRM_FORMAT_MODIFIER_EXT"),
        _ => None,
    }
}

pub fn image_type(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("1D"),
        1 => Some("2D"),
        2 => Some("3D"),
        _ => None,
    }
}

pub fn image_view_type(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("1D"),
        1 => Some("2D"),
        2 => Some("3D"),
        3 => Some("CUBE"),
        4 => Some("1D_ARRAY"),
        5 => Some("2D_ARRAY"),
        6 => Some("CUBE_ARRAY"),
        _ => None,
    }
}

pub fn image_layout(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("UNDEFINED"),
        1 => Some("GENERAL"),
        2 => Some("COLOR_ATTACHMENT_OPTIMAL"),
        3 => Some("DEPTH_STENCIL_ATTACHMENT_OPTIMAL"),
        4 => Some("DEPTH_STENCIL_READ_ONLY_OPTIMAL"),
        5 => Some("SHADER_READ_ONLY_OPTIMAL"),
        6 => Some("TRANSFER_SRC_OPTIMAL"),
        7 => Some("TRANSFER_DST_OPTIMAL"),
        8 => Some("PREINITIALIZED"),
        1000001002 => Some("PRESENT_SRC_KHR"),
        1000024000 => Some("VIDEO_DECODE_DST_KHR"),
        1000024001 => Some("VIDEO_DECODE_SRC_KHR"),
        1000024002 => Some("VIDEO_DECODE_DPB_KHR"),
        1000111000 => Some("SHARED_PRESENT_KHR"),
        1000117000 => Some("DEPTH_READ_ONLY_STENCIL_ATTACHMENT_OPTIMAL"),
        1000117001 => Some("DEPTH_ATTACHMENT_STENCIL_READ_ONLY_OPTIMAL"),
        1000164003 => Some("FRAGMENT_SHADING_RATE_ATTACHMENT_OPTIMAL_KHR"),
        1000218000 => Some("FRAGMENT_DENSITY_MAP_OPTIMAL_EXT"),
        1000232000 => Some("RENDERING_LOCAL_READ"),
        1000241000 => Some("DEPTH_ATTACHMENT_OPTIMAL"),
        1000241001 => Some("DEPTH_READ_ONLY_OPTIMAL"),
        1000241002 => Some("STENCIL_ATTACHMENT_OPTIMAL"),
        1000241003 => Some("STENCIL_READ_ONLY_OPTIMAL"),
        1000299000 => Some("VIDEO_ENCODE_DST_KHR"),
        1000299001 => Some("VIDEO_ENCODE_SRC_KHR"),
        1000299002 => Some("VIDEO_ENCODE_DPB_KHR"),
        1000314000 => Some("READ_ONLY_OPTIMAL"),
        1000314001 => Some("ATTACHMENT_OPTIMAL"),
        1000339000 => Some("ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT"),
        1000460000 => Some("TENSOR_ALIASING_ARM"),
        1000553000 => Some("VIDEO_ENCODE_QUANTIZATION_MAP_KHR"),
        1000620000 => Some("ZERO_INITIALIZED_EXT"),
        _ => None,
    }
}

pub fn filter(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("NEAREST"),
        1 => Some("LINEAR"),
        1000015000 => Some("CUBIC_EXT"),
        _ => None,
    }
}

pub fn sampler_address_mode(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("REPEAT"),
        1 => Some("MIRRORED_REPEAT"),
        2 => Some("CLAMP_TO_EDGE"),
        3 => Some("CLAMP_TO_BORDER"),
        4 => Some("MIRROR_CLAMP_TO_EDGE"),
        _ => None,
    }
}

pub fn border_color(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("FLOAT_TRANSPARENT_BLACK"),
        1 => Some("INT_TRANSPARENT_BLACK"),
        2 => Some("FLOAT_OPAQUE_BLACK"),
        3 => Some("INT_OPAQUE_BLACK"),
        4 => Some("FLOAT_OPAQUE_WHITE"),
        5 => Some("INT_OPAQUE_WHITE"),
        1000287003 => Some("FLOAT_CUSTOM_EXT"),
        1000287004 => Some("INT_CUSTOM_EXT"),
        _ => None,
    }
}

pub fn sampler_ycbcr_model(value: u32) -> &'static str {
    match value {
        0 => "RGB_IDENTITY",
        1000156004 => "YCBCR_IDENTITY",
        1000156005 => "YCBCR_709",
        1000156006 => "YCBCR_601",
        1000156007 => "YCBCR_2020",
        _ => "unknown",
    }
}

pub fn sampler_ycbcr_range(value: u32) -> &'static str {
    match value {
        0 => "ITU_FULL",
        1 => "ITU_NARROW",
        _ => "unknown",
    }
}

pub fn chroma_location(value: u32) -> &'static str {
    match value {
        0 => "COSITED_EVEN",
        1 => "MIDPOINT",
        _ => "unknown",
    }
}

pub fn sampler_reduction_mode(value: u32) -> &'static str {
    match value {
        0 => "WEIGHTED_AVERAGE",
        1 => "MIN",
        2 => "MAX",
        _ => "unknown",
    }
}

pub fn logic_op(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("CLEAR"),
        1 => Some("AND"),
        2 => Some("AND_REVERSE"),
        3 => Some("COPY"),
        4 => Some("AND_INVERTED"),
        5 => Some("NO_OP"),
        6 => Some("XOR"),
        7 => Some("OR"),
        8 => Some("NOR"),
        9 => Some("EQUIVALENT"),
        10 => Some("INVERT"),
        11 => Some("OR_REVERSE"),
        12 => Some("COPY_INVERTED"),
        13 => Some("OR_INVERTED"),
        14 => Some("NAND"),
        15 => Some("SET"),
        _ => None,
    }
}

pub fn blend_factor(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("ZERO"),
        1 => Some("ONE"),
        2 => Some("SRC_COLOR"),
        3 => Some("ONE_MINUS_SRC_COLOR"),
        4 => Some("DST_COLOR"),
        5 => Some("ONE_MINUS_DST_COLOR"),
        6 => Some("SRC_ALPHA"),
        7 => Some("ONE_MINUS_SRC_ALPHA"),
        8 => Some("DST_ALPHA"),
        9 => Some("ONE_MINUS_DST_ALPHA"),
        10 => Some("CONSTANT_COLOR"),
        11 => Some("ONE_MINUS_CONSTANT_COLOR"),
        12 => Some("CONSTANT_ALPHA"),
        13 => Some("ONE_MINUS_CONSTANT_ALPHA"),
        14 => Some("SRC_ALPHA_SATURATE"),
        15 => Some("SRC1_COLOR"),
        16 => Some("ONE_MINUS_SRC1_COLOR"),
        17 => Some("SRC1_ALPHA"),
        18 => Some("ONE_MINUS_SRC1_ALPHA"),
        _ => None,
    }
}

pub fn blend_op(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("ADD"),
        1 => Some("SUBTRACT"),
        2 => Some("REVERSE_SUBTRACT"),
        3 => Some("MIN"),
        4 => Some("MAX"),
        1000148000 => Some("ZERO_EXT"),
        1000148001 => Some("SRC_EXT"),
        1000148002 => Some("DST_EXT"),
        1000148003 => Some("SRC_OVER_EXT"),
        1000148004 => Some("DST_OVER_EXT"),
        1000148005 => Some("SRC_IN_EXT"),
        1000148006 => Some("DST_IN_EXT"),
        1000148007 => Some("SRC_OUT_EXT"),
        1000148008 => Some("DST_OUT_EXT"),
        1000148009 => Some("SRC_ATOP_EXT"),
        1000148010 => Some("DST_ATOP_EXT"),
        1000148011 => Some("XOR_EXT"),
        1000148012 => Some("MULTIPLY_EXT"),
        1000148013 => Some("SCREEN_EXT"),
        1000148014 => Some("OVERLAY_EXT"),
        1000148015 => Some("DARKEN_EXT"),
        1000148016 => Some("LIGHTEN_EXT"),
        1000148017 => Some("COLORDODGE_EXT"),
        1000148018 => Some("COLORBURN_EXT"),
        1000148019 => Some("HARDLIGHT_EXT"),
        1000148020 => Some("SOFTLIGHT_EXT"),
        1000148021 => Some("DIFFERENCE_EXT"),
        1000148022 => Some("EXCLUSION_EXT"),
        1000148023 => Some("INVERT_EXT"),
        1000148024 => Some("INVERT_RGB_EXT"),
        1000148025 => Some("LINEARDODGE_EXT"),
        1000148026 => Some("LINEARBURN_EXT"),
        1000148027 => Some("VIVIDLIGHT_EXT"),
        1000148028 => Some("LINEARLIGHT_EXT"),
        1000148029 => Some("PINLIGHT_EXT"),
        1000148030 => Some("HARDMIX_EXT"),
        1000148031 => Some("HSL_HUE_EXT"),
        1000148032 => Some("HSL_SATURATION_EXT"),
        1000148033 => Some("HSL_COLOR_EXT"),
        1000148034 => Some("HSL_LUMINOSITY_EXT"),
        1000148035 => Some("PLUS_EXT"),
        1000148036 => Some("PLUS_CLAMPED_EXT"),
        1000148037 => Some("PLUS_CLAMPED_ALPHA_EXT"),
        1000148038 => Some("PLUS_DARKER_EXT"),
        1000148039 => Some("MINUS_EXT"),
        1000148040 => Some("MINUS_CLAMPED_EXT"),
        1000148041 => Some("CONTRAST_EXT"),
        1000148042 => Some("INVERT_OVG_EXT"),
        1000148043 => Some("RED_EXT"),
        1000148044 => Some("GREEN_EXT"),
        1000148045 => Some("BLUE_EXT"),
        _ => None,
    }
}

pub fn physical_device_type(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("OTHER"),
        1 => Some("INTEGRATED_GPU"),
        2 => Some("DISCRETE_GPU"),
        3 => Some("VIRTUAL_GPU"),
        4 => Some("CPU"),
        _ => None,
    }
}

pub fn polygon_mode(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("FILL"),
        1 => Some("LINE"),
        2 => Some("POINT"),
        1000153000 => Some("FILL_RECTANGLE_NV"),
        _ => None,
    }
}

pub fn front_face(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("COUNTER_CLOCKWISE"),
        1 => Some("CLOCKWISE"),
        _ => None,
    }
}

pub fn dynamic_state(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("VIEWPORT"),
        1 => Some("SCISSOR"),
        2 => Some("LINE_WIDTH"),
        3 => Some("DEPTH_BIAS"),
        4 => Some("BLEND_CONSTANTS"),
        5 => Some("DEPTH_BOUNDS"),
        6 => Some("STENCIL_COMPARE_MASK"),
        7 => Some("STENCIL_WRITE_MASK"),
        8 => Some("STENCIL_REFERENCE"),
        1000087000 => Some("VIEWPORT_W_SCALING_NV"),
        1000099000 => Some("DISCARD_RECTANGLE_EXT"),
        1000099001 => Some("DISCARD_RECTANGLE_ENABLE_EXT"),
        1000099002 => Some("DISCARD_RECTANGLE_MODE_EXT"),
        1000143000 => Some("SAMPLE_LOCATIONS_EXT"),
        1000164004 => Some("VIEWPORT_SHADING_RATE_PALETTE_NV"),
        1000164006 => Some("VIEWPORT_COARSE_SAMPLE_ORDER_NV"),
        1000205000 => Some("EXCLUSIVE_SCISSOR_ENABLE_NV"),
        1000205001 => Some("EXCLUSIVE_SCISSOR_NV"),
        1000226000 => Some("FRAGMENT_SHADING_RATE_KHR"),
        1000259000 => Some("LINE_STIPPLE"),
        1000267000 => Some("CULL_MODE"),
        1000267001 => Some("FRONT_FACE"),
        1000267002 => Some("PRIMITIVE_TOPOLOGY"),
        1000267003 => Some("VIEWPORT_WITH_COUNT"),
        1000267004 => Some("SCISSOR_WITH_COUNT"),
        1000267005 => Some("VERTEX_INPUT_BINDING_STRIDE"),
        1000267006 => Some("DEPTH_TEST_ENABLE"),
        1000267007 => Some("DEPTH_WRITE_ENABLE"),
        1000267008 => Some("DEPTH_COMPARE_OP"),
        1000267009 => Some("DEPTH_BOUNDS_TEST_ENABLE"),
        1000267010 => Some("STENCIL_TEST_ENABLE"),
        1000267011 => Some("STENCIL_OP"),
        1000347000 => Some("RAY_TRACING_PIPELINE_STACK_SIZE_KHR"),
        1000352000 => Some("VERTEX_INPUT_EXT"),
        1000377000 => Some("PATCH_CONTROL_POINTS_EXT"),
        1000377001 => Some("RASTERIZER_DISCARD_ENABLE"),
        1000377002 => Some("DEPTH_BIAS_ENABLE"),
        1000377003 => Some("LOGIC_OP_EXT"),
        1000377004 => Some("PRIMITIVE_RESTART_ENABLE"),
        1000381000 => Some("COLOR_WRITE_ENABLE_EXT"),
        1000455002 => Some("TESSELLATION_DOMAIN_ORIGIN_EXT"),
        1000455003 => Some("DEPTH_CLAMP_ENABLE_EXT"),
        1000455004 => Some("POLYGON_MODE_EXT"),
        1000455005 => Some("RASTERIZATION_SAMPLES_EXT"),
        1000455006 => Some("SAMPLE_MASK_EXT"),
        1000455007 => Some("ALPHA_TO_COVERAGE_ENABLE_EXT"),
        1000455008 => Some("ALPHA_TO_ONE_ENABLE_EXT"),
        1000455009 => Some("LOGIC_OP_ENABLE_EXT"),
        1000455010 => Some("COLOR_BLEND_ENABLE_EXT"),
        1000455011 => Some("COLOR_BLEND_EQUATION_EXT"),
        1000455012 => Some("COLOR_WRITE_MASK_EXT"),
        1000455013 => Some("RASTERIZATION_STREAM_EXT"),
        1000455014 => Some("CONSERVATIVE_RASTERIZATION_MODE_EXT"),
        1000455015 => Some("EXTRA_PRIMITIVE_OVERESTIMATION_SIZE_EXT"),
        1000455016 => Some("DEPTH_CLIP_ENABLE_EXT"),
        1000455017 => Some("SAMPLE_LOCATIONS_ENABLE_EXT"),
        1000455018 => Some("COLOR_BLEND_ADVANCED_EXT"),
        1000455019 => Some("PROVOKING_VERTEX_MODE_EXT"),
        1000455020 => Some("LINE_RASTERIZATION_MODE_EXT"),
        1000455021 => Some("LINE_STIPPLE_ENABLE_EXT"),
        1000455022 => Some("DEPTH_CLIP_NEGATIVE_ONE_TO_ONE_EXT"),
        1000455023 => Some("VIEWPORT_W_SCALING_ENABLE_NV"),
        1000455024 => Some("VIEWPORT_SWIZZLE_NV"),
        1000455025 => Some("COVERAGE_TO_COLOR_ENABLE_NV"),
        1000455026 => Some("COVERAGE_TO_COLOR_LOCATION_NV"),
        1000455027 => Some("COVERAGE_MODULATION_MODE_NV"),
        1000455028 => Some("COVERAGE_MODULATION_TABLE_ENABLE_NV"),
        1000455029 => Some("COVERAGE_MODULATION_TABLE_NV"),
        1000455030 => Some("SHADING_RATE_IMAGE_ENABLE_NV"),
        1000455031 => Some("REPRESENTATIVE_FRAGMENT_TEST_ENABLE_NV"),
        1000455032 => Some("COVERAGE_REDUCTION_MODE_NV"),
        1000524000 => Some("ATTACHMENT_FEEDBACK_LOOP_ENABLE_EXT"),
        1000582000 => Some("DEPTH_CLAMP_RANGE_EXT"),
        _ => None,
    }
}

pub fn sharing_mode(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("EXCLUSIVE"),
        1 => Some("CONCURRENT"),
        _ => None,
    }
}

pub fn stencil_op(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("KEEP"),
        1 => Some("ZERO"),
        2 => Some("REPLACE"),
        3 => Some("INCREMENT_AND_CLAMP"),
        4 => Some("DECREMENT_AND_CLAMP"),
        5 => Some("INVERT"),
        6 => Some("INCREMENT_AND_WRAP"),
        7 => Some("DECREMENT_AND_WRAP"),
        _ => None,
    }
}

pub fn present_mode(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("IMMEDIATE_KHR"),
        1 => Some("MAILBOX_KHR"),
        2 => Some("FIFO_KHR"),
        3 => Some("FIFO_RELAXED_KHR"),
        1000111000 => Some("SHARED_DEMAND_REFRESH_KHR"),
        1000111001 => Some("SHARED_CONTINUOUS_REFRESH_KHR"),
        1000361000 => Some("FIFO_LATEST_READY_KHR"),
        2147483647 => Some("MAX_ENUM_KHR"),
        _ => None,
    }
}

pub fn vertex_input_rate(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("VERTEX"),
        1 => Some("INSTANCE"),
        _ => None,
    }
}

pub fn image_usage(value: u32) -> String {
    combine(
        &[
            (1, "TRANSFER_SRC"),
            (2, "TRANSFER_DST"),
            (4, "SAMPLED"),
            (8, "STORAGE"),
            (16, "COLOR_ATTACHMENT"),
            (32, "DEPTH_STENCIL_ATTACHMENT"),
            (64, "TRANSIENT_ATTACHMENT"),
            (128, "INPUT_ATTACHMENT"),
            (256, "FRAGMENT_SHADING_RATE_ATTACHMENT_BIT_KHR"),
            (512, "FRAGMENT_DENSITY_MAP_BIT_EXT"),
            (1024, "VIDEO_DECODE_DST_BIT_KHR"),
            (2048, "VIDEO_DECODE_SRC_BIT_KHR"),
            (4096, "VIDEO_DECODE_DPB_BIT_KHR"),
            (8192, "VIDEO_ENCODE_DST_BIT_KHR"),
            (16384, "VIDEO_ENCODE_SRC_BIT_KHR"),
            (32768, "VIDEO_ENCODE_DPB_BIT_KHR"),
            (262144, "INVOCATION_MASK_BIT_HUAWEI"),
            (524288, "ATTACHMENT_FEEDBACK_LOOP_BIT_EXT"),
            (1048576, "SAMPLE_WEIGHT_BIT_QCOM"),
            (2097152, "SAMPLE_BLOCK_MATCH_BIT_QCOM"),
            (4194304, "HOST_TRANSFER"),
            (8388608, "TENSOR_ALIASING_BIT_ARM"),
            (33554432, "VIDEO_ENCODE_QUANTIZATION_DELTA_MAP_BIT_KHR"),
            (67108864, "VIDEO_ENCODE_EMPHASIS_MAP_BIT_KHR"),
            (134217728, "TILE_MEMORY_BIT_QCOM"),
        ],
        value,
    )
}

pub fn buffer_usage(value: u32) -> String {
    combine(
        &[
            (1, "TRANSFER_SRC"),
            (2, "TRANSFER_DST"),
            (4, "UNIFORM_TEXEL_BUFFER"),
            (8, "STORAGE_TEXEL_BUFFER"),
            (16, "UNIFORM_BUFFER"),
            (32, "STORAGE_BUFFER"),
            (64, "INDEX_BUFFER"),
            (128, "VERTEX_BUFFER"),
            (256, "INDIRECT_BUFFER"),
            (512, "CONDITIONAL_RENDERING_BIT_EXT"),
            (1024, "SHADER_BINDING_TABLE_BIT_KHR"),
            (2048, "TRANSFORM_FEEDBACK_BUFFER_BIT_EXT"),
            (4096, "TRANSFORM_FEEDBACK_COUNTER_BUFFER_BIT_EXT"),
            (8192, "VIDEO_DECODE_SRC_BIT_KHR"),
            (16384, "VIDEO_DECODE_DST_BIT_KHR"),
            (32768, "VIDEO_ENCODE_DST_BIT_KHR"),
            (65536, "VIDEO_ENCODE_SRC_BIT_KHR"),
            (131072, "SHADER_DEVICE_ADDRESS"),
            (
                524288,
                "ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR",
            ),
            (1048576, "ACCELERATION_STRUCTURE_STORAGE_BIT_KHR"),
            (2097152, "SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT"),
            (4194304, "RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT"),
            (8388608, "MICROMAP_BUILD_INPUT_READ_ONLY_BIT_EXT"),
            (16777216, "MICROMAP_STORAGE_BIT_EXT"),
            (33554432, "EXECUTION_GRAPH_SCRATCH_BIT_AMDX"),
            (67108864, "PUSH_DESCRIPTORS_DESCRIPTOR_BUFFER_BIT_EXT"),
            (134217728, "TILE_MEMORY_BIT_QCOM"),
        ],
        value,
    )
}

pub fn memory_property(value: u32) -> String {
    combine(
        &[
            (1, "DEVICE_LOCAL"),
            (2, "HOST_VISIBLE"),
            (4, "HOST_COHERENT"),
            (8, "HOST_CACHED"),
            (16, "LAZILY_ALLOCATED"),
            (32, "PROTECTED"),
            (64, "DEVICE_COHERENT_BIT_AMD"),
            (128, "DEVICE_UNCACHED_BIT_AMD"),
            (256, "RDMA_CAPABLE_BIT_NV"),
        ],
        value,
    )
}

pub fn shader_stage(value: u32) -> String {
    combine(
        &[
            (1, "VERTEX"),
            (2, "TESSELLATION_CONTROL"),
            (4, "TESSELLATION_EVALUATION"),
            (8, "GEOMETRY"),
            (16, "FRAGMENT"),
            (31, "ALL_GRAPHICS"),
            (32, "COMPUTE"),
            (64, "TASK_BIT_EXT"),
            (128, "MESH_BIT_EXT"),
            (256, "RAYGEN_BIT_KHR"),
            (512, "ANY_HIT_BIT_KHR"),
            (1024, "CLOSEST_HIT_BIT_KHR"),
            (2048, "MISS_BIT_KHR"),
            (4096, "INTERSECTION_BIT_KHR"),
            (8192, "CALLABLE_BIT_KHR"),
            (16384, "SUBPASS_SHADING_BIT_HUAWEI"),
            (524288, "CLUSTER_CULLING_BIT_HUAWEI"),
            (2147483647, "ALL"),
        ],
        value,
    )
}

pub fn cull_mode(value: u32) -> String {
    match value {
        0 => "NONE",
        1 => "FRONT",
        2 => "BACK",
        3 => "FRONT_AND_BACK",
        _ => "unknown",
    }
    .to_owned()
}

pub fn queue_flag(value: u32) -> String {
    combine(
        &[
            (1, "GRAPHICS"),
            (2, "COMPUTE"),
            (4, "TRANSFER"),
            (8, "SPARSE_BINDING"),
            (16, "PROTECTED"),
            (32, "VIDEO_DECODE_BIT_KHR"),
            (64, "VIDEO_ENCODE_BIT_KHR"),
            (256, "OPTICAL_FLOW_BIT_NV"),
            (1024, "DATA_GRAPH_BIT_ARM"),
        ],
        value,
    )
}

pub fn image_create(value: u32) -> String {
    combine(
        &[
            (1, "SPARSE_BINDING"),
            (2, "SPARSE_RESIDENCY"),
            (4, "SPARSE_ALIASED"),
            (8, "MUTABLE_FORMAT"),
            (16, "CUBE_COMPATIBLE"),
            (32, "2D_ARRAY_COMPATIBLE"),
            (64, "SPLIT_INSTANCE_BIND_REGIONS"),
            (128, "BLOCK_TEXEL_VIEW_COMPATIBLE"),
            (256, "EXTENDED_USAGE"),
            (512, "DISJOINT"),
            (1024, "ALIAS"),
            (2048, "PROTECTED"),
            (4096, "SAMPLE_LOCATIONS_COMPATIBLE_DEPTH_BIT_EXT"),
            (8192, "CORNER_SAMPLED_BIT_NV"),
            (16384, "SUBSAMPLED_BIT_EXT"),
            (32768, "FRAGMENT_DENSITY_MAP_OFFSET_BIT_EXT"),
            (65536, "DESCRIPTOR_BUFFER_CAPTURE_REPLAY_BIT_EXT"),
            (131072, "2D_VIEW_COMPATIBLE_BIT_EXT"),
            (262144, "MULTISAMPLED_RENDER_TO_SINGLE_SAMPLED_BIT_EXT"),
            (1048576, "VIDEO_PROFILE_INDEPENDENT_BIT_KHR"),
        ],
        value,
    )
}

pub fn sample_count(value: u32) -> String {
    combine(
        &[
            (1, "1"),
            (2, "2"),
            (4, "4"),
            (8, "8"),
            (16, "16"),
            (32, "32"),
            (64, "64"),
        ],
        value,
    )
}

pub fn depth_bias_representation(value: u32) -> Option<&'static str> {
    match value {
        1 => Some("FLOAT"),
        2 => Some("LEAST_REPRESENTABLE_VALUE_FORCE_UNORM"),
        3 => Some("LEAST_REPRESENTABLE_VALUE_AND_FORCE_UNORM"),
        _ => None,
    }
}

pub fn acceleration_structure_type(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("TOP_LEVEL"),
        1 => Some("BOTTOM_LEVEL"),
        _ => None,
    }
}

pub fn acceleration_structure_geometry(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("TRIANGLES"),
        1 => Some("AABBS"),
        2 => Some("INSTANCES"),
        _ => None,
    }
}

pub fn acceleration_structure_copy_mode(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("CLONE"),
        1 => Some("COMPACT"),
        2 => Some("SERIALIZE"),
        3 => Some("DESERIALIZE"),
        _ => None,
    }
}

pub fn acceleration_structure_build_mode(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("BUILD"),
        1 => Some("UPDATE"),
        _ => None,
    }
}

pub fn ray_tracing_shader_group_type(value: u32) -> Option<&'static str> {
    match value {
        0 => Some("GENERAL"),
        1 => Some("TRIANGLES_HIT_GROUP"),
        2 => Some("PROCEDURAL_HIT_GROUP"),
        _ => None,
    }
}
