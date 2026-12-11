use lampas_model::names;

#[test]
fn combine_of_zero_flags_is_none() {
    assert_eq!(names::combine(&[], 0), "none");
    assert_eq!(names::combine(&[(1, "A"), (2, "B")], 0), "none");
}

#[test]
fn combine_lists_each_set_bit_in_table_order() {
    let flags = [(1, "ALPHA"), (2, "BETA"), (4, "GAMMA")];
    assert_eq!(names::combine(&flags, 1), "ALPHA");
    assert_eq!(names::combine(&flags, 3), "ALPHA|BETA");
    assert_eq!(names::combine(&flags, 7), "ALPHA|BETA|GAMMA");
    assert_eq!(names::combine(&flags, 2), "BETA");
}

#[test]
fn combine_marks_unlisted_bits_unknown() {
    let flags = [(1, "ALPHA")];
    assert_eq!(names::combine(&flags, 9), "ALPHA|unknown");
    assert_eq!(names::combine(&flags, 8), "unknown");
}

#[test]
fn format_name_covers_undefined_and_known_codes() {
    assert_eq!(names::format(0), Some("UNDEFINED"));
    assert_eq!(names::format(37), Some("R8G8B8A8_UNORM"));
    assert_eq!(names::format(44), Some("B8G8R8A8_UNORM"));
    assert_eq!(names::format(131), Some("BC1_RGB_UNORM_BLOCK"));
    assert_eq!(names::format(124), Some("D16_UNORM"));
    assert_eq!(
        names::format(1000054000),
        Some("PVRTC1_2BPP_UNORM_BLOCK_IMG")
    );
}

#[test]
fn format_name_rejects_unknown_code() {
    assert_eq!(names::format(185), None);
    assert_eq!(names::format(u32::MAX), None);
}

#[test]
fn descriptor_type_covers_known_values() {
    assert_eq!(names::descriptor_type(0), Some("SAMPLER"));
    assert_eq!(names::descriptor_type(1), Some("COMBINED_IMAGE_SAMPLER"));
    assert_eq!(names::descriptor_type(7), Some("STORAGE_BUFFER"));
    assert_eq!(names::descriptor_type(10), Some("INPUT_ATTACHMENT"));
    assert_eq!(
        names::descriptor_type(1000150000),
        Some("ACCELERATION_STRUCTURE_KHR")
    );
    assert_eq!(names::descriptor_type(11), None);
    assert_eq!(names::descriptor_type(u32::MAX), None);
}

#[test]
fn attachment_op_covers_known_values() {
    assert_eq!(names::attachment_load_op(0), Some("LOAD"));
    assert_eq!(names::attachment_load_op(1), Some("CLEAR"));
    assert_eq!(names::attachment_load_op(2), Some("DONT_CARE"));
    assert_eq!(names::attachment_load_op(1000400000), Some("NONE"));
    assert_eq!(names::attachment_load_op(3), None);
    assert_eq!(names::attachment_store_op(0), Some("STORE"));
    assert_eq!(names::attachment_store_op(1), Some("DONT_CARE"));
    assert_eq!(names::attachment_store_op(1000301000), Some("NONE"));
    assert_eq!(names::attachment_store_op(2), None);
}

#[test]
fn resolve_mode_covers_each_bit_value() {
    assert_eq!(names::resolve_mode(0), Some("NONE"));
    assert_eq!(names::resolve_mode(1), Some("SAMPLE_ZERO"));
    assert_eq!(names::resolve_mode(2), Some("AVERAGE"));
    assert_eq!(names::resolve_mode(4), Some("MINIMUM"));
    assert_eq!(names::resolve_mode(8), Some("MAXIMUM"));
    assert_eq!(names::resolve_mode(16), Some("EXTERNAL"));
    assert_eq!(names::resolve_mode(3), None);
    assert_eq!(names::resolve_mode(32), None);
}

#[test]
fn compare_op_covers_known_values() {
    assert_eq!(names::compare_op(0), Some("NEVER"));
    assert_eq!(names::compare_op(2), Some("EQUAL"));
    assert_eq!(names::compare_op(7), Some("ALWAYS"));
    assert_eq!(names::compare_op(8), None);
}

#[test]
fn primitive_topology_covers_known_values() {
    assert_eq!(names::primitive_topology(0), Some("POINT_LIST"));
    assert_eq!(names::primitive_topology(3), Some("TRIANGLE_LIST"));
    assert_eq!(names::primitive_topology(10), Some("PATCH_LIST"));
    assert_eq!(names::primitive_topology(11), None);
}

#[test]
fn image_names_cover_known_values() {
    assert_eq!(names::image_tiling(0), Some("OPTIMAL"));
    assert_eq!(names::image_tiling(1), Some("LINEAR"));
    assert_eq!(names::image_tiling(2), None);
    assert_eq!(names::image_type(0), Some("1D"));
    assert_eq!(names::image_type(2), Some("3D"));
    assert_eq!(names::image_type(3), None);
    assert_eq!(names::image_view_type(6), Some("CUBE_ARRAY"));
    assert_eq!(names::image_view_type(7), None);
    assert_eq!(names::image_layout(0), Some("UNDEFINED"));
    assert_eq!(names::image_layout(1), Some("GENERAL"));
    assert_eq!(names::image_layout(5), Some("SHADER_READ_ONLY_OPTIMAL"));
    assert_eq!(names::image_layout(1000001002), Some("PRESENT_SRC_KHR"));
    assert_eq!(names::image_layout(9), None);
}

#[test]
fn sampler_names_cover_known_values() {
    assert_eq!(names::filter(0), Some("NEAREST"));
    assert_eq!(names::filter(1), Some("LINEAR"));
    assert_eq!(names::filter(2), None);
    assert_eq!(names::sampler_address_mode(2), Some("CLAMP_TO_EDGE"));
    assert_eq!(names::sampler_address_mode(5), None);
    assert_eq!(names::border_color(4), Some("FLOAT_OPAQUE_WHITE"));
    assert_eq!(names::border_color(2), Some("FLOAT_OPAQUE_BLACK"));
    assert_eq!(names::border_color(8), None);
    assert_eq!(names::sampler_reduction_mode(1), "MIN");
    assert_eq!(names::sampler_reduction_mode(99), "unknown");
    assert_eq!(names::chroma_location(1), "MIDPOINT");
    assert_eq!(names::chroma_location(9), "unknown");
}

#[test]
fn ycbcr_names_cover_known_models_and_ranges() {
    assert_eq!(names::sampler_ycbcr_model(0), "RGB_IDENTITY");
    assert_eq!(names::sampler_ycbcr_model(1000156004), "YCBCR_IDENTITY");
    assert_eq!(names::sampler_ycbcr_model(1000156005), "YCBCR_709");
    assert_eq!(names::sampler_ycbcr_model(1000156006), "YCBCR_601");
    assert_eq!(names::sampler_ycbcr_model(1000156007), "YCBCR_2020");
    assert_eq!(names::sampler_ycbcr_model(12345), "unknown");
    assert_eq!(names::sampler_ycbcr_range(0), "ITU_FULL");
    assert_eq!(names::sampler_ycbcr_range(1), "ITU_NARROW");
    assert_eq!(names::sampler_ycbcr_range(2), "unknown");
}

#[test]
fn blend_and_logic_names_cover_known_values() {
    assert_eq!(names::logic_op(0), Some("CLEAR"));
    assert_eq!(names::logic_op(15), Some("SET"));
    assert_eq!(names::logic_op(16), None);
    assert_eq!(names::blend_factor(0), Some("ZERO"));
    assert_eq!(names::blend_factor(13), Some("ONE_MINUS_CONSTANT_ALPHA"));
    assert_eq!(names::blend_factor(19), None);
    assert_eq!(names::blend_op(0), Some("ADD"));
    assert_eq!(names::blend_op(2), Some("REVERSE_SUBTRACT"));
    assert_eq!(names::blend_op(1000148035), Some("PLUS_EXT"));
    assert_eq!(names::blend_op(3), Some("MIN"));
    assert_eq!(names::blend_op(1000148100), None);
}

#[test]
fn misc_enum_names_cover_known_values() {
    assert_eq!(names::physical_device_type(2), Some("DISCRETE_GPU"));
    assert_eq!(names::physical_device_type(5), None);
    assert_eq!(names::polygon_mode(0), Some("FILL"));
    assert_eq!(names::polygon_mode(1000153000), Some("FILL_RECTANGLE_NV"));
    assert_eq!(names::polygon_mode(3), None);
    assert_eq!(names::front_face(1), Some("CLOCKWISE"));
    assert_eq!(names::front_face(2), None);
    assert_eq!(names::sharing_mode(0), Some("EXCLUSIVE"));
    assert_eq!(names::sharing_mode(1), Some("CONCURRENT"));
    assert_eq!(names::sharing_mode(2), None);
    assert_eq!(names::stencil_op(6), Some("INCREMENT_AND_WRAP"));
    assert_eq!(names::stencil_op(8), None);
    assert_eq!(names::present_mode(1), Some("MAILBOX_KHR"));
    assert_eq!(names::present_mode(4), None);
    assert_eq!(names::vertex_input_rate(1), Some("INSTANCE"));
    assert_eq!(names::vertex_input_rate(2), None);
    assert_eq!(names::index_type(1000265000), Some("UINT8"));
    assert_eq!(names::index_type(2), None);
    assert_eq!(names::dynamic_state(0), Some("VIEWPORT"));
    assert_eq!(names::dynamic_state(1000267002), Some("PRIMITIVE_TOPOLOGY"));
    assert_eq!(names::dynamic_state(6), Some("STENCIL_COMPARE_MASK"));
    assert_eq!(names::depth_bias_representation(1), Some("FLOAT"));
    assert_eq!(names::depth_bias_representation(0), None);
    assert_eq!(names::acceleration_structure_type(1), Some("BOTTOM_LEVEL"));
    assert_eq!(names::acceleration_structure_type(2), None);
    assert_eq!(names::acceleration_structure_geometry(2), Some("INSTANCES"));
    assert_eq!(names::acceleration_structure_geometry(3), None);
    assert_eq!(
        names::acceleration_structure_copy_mode(3),
        Some("DESERIALIZE")
    );
    assert_eq!(names::acceleration_structure_build_mode(1), Some("UPDATE"));
    assert_eq!(names::ray_tracing_shader_group_type(0), Some("GENERAL"));
    assert_eq!(names::ray_tracing_shader_group_type(3), None);
}

#[test]
fn flag_names_join_bits_and_report_unknown_remainder() {
    assert_eq!(names::image_usage(0), "none");
    assert_eq!(names::image_usage(1), "TRANSFER_SRC");
    assert_eq!(names::image_usage(1 | 4), "TRANSFER_SRC|SAMPLED");
    assert_eq!(names::image_usage(1 << 16), "unknown");
    assert_eq!(names::buffer_usage(128), "VERTEX_BUFFER");
    assert_eq!(
        names::buffer_usage(16 | 32),
        "UNIFORM_BUFFER|STORAGE_BUFFER"
    );
    assert_eq!(names::memory_property(1 | 2), "DEVICE_LOCAL|HOST_VISIBLE");
    assert_eq!(names::shader_stage(1), "VERTEX");
    assert_eq!(names::shader_stage(31), "ALL_GRAPHICS");
    assert_eq!(names::shader_stage(0x7FFF_FFFF), "ALL");
    assert_eq!(
        names::shader_stage(31 | 32),
        "VERTEX|TESSELLATION_CONTROL|TESSELLATION_EVALUATION|GEOMETRY|FRAGMENT|COMPUTE"
    );
    assert_eq!(names::queue_flag(1 | 2), "GRAPHICS|COMPUTE");
    assert_eq!(names::image_create(8), "MUTABLE_FORMAT");
    assert_eq!(names::sample_count(0), "none");
    assert_eq!(names::sample_count(4), "4");
    assert_eq!(names::sample_count(1 | 4), "1|4");
    assert_eq!(names::cull_mode(0), "NONE");
    assert_eq!(names::cull_mode(3), "FRONT_AND_BACK");
    assert_eq!(names::cull_mode(9), "unknown");
}
