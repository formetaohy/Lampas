use lampas_multisample::{
    EXTRACT_COLOR_SPIRV, EXTRACT_DEPTH_SPIRV, EXTRACT_STENCIL_SPIRV, RESTORE_COLOR_FRAG_SPIRV,
    RESTORE_DEPTH_FRAG_SPIRV, RESTORE_DEPTH_VERT_SPIRV,
};

fn assert_module_invariants(bytes: &[u8]) {
    assert!(bytes.len() >= 20, "spir-v header needs five words");
    assert_eq!(bytes.len() % 4, 0);
    let magic = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    assert_eq!(magic, 0x0723_0203);
    let bound = u32::from_le_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]);
    assert!(bound > 0);
}

#[test]
fn extract_color_spirv_is_a_word_aligned_module() {
    assert_module_invariants(EXTRACT_COLOR_SPIRV);
}

#[test]
fn extract_depth_spirv_is_a_word_aligned_module() {
    assert_module_invariants(EXTRACT_DEPTH_SPIRV);
}

#[test]
fn extract_stencil_spirv_is_a_word_aligned_module() {
    assert_module_invariants(EXTRACT_STENCIL_SPIRV);
}

#[test]
fn restore_color_frag_spirv_is_a_word_aligned_module() {
    assert_module_invariants(RESTORE_COLOR_FRAG_SPIRV);
}

#[test]
fn restore_depth_vert_spirv_is_a_word_aligned_module() {
    assert_module_invariants(RESTORE_DEPTH_VERT_SPIRV);
}

#[test]
fn restore_depth_frag_spirv_is_a_word_aligned_module() {
    assert_module_invariants(RESTORE_DEPTH_FRAG_SPIRV);
}

#[test]
fn spirv_constants_are_pairwise_distinct_modules() {
    let modules: [&[u8]; 6] = [
        EXTRACT_COLOR_SPIRV,
        EXTRACT_DEPTH_SPIRV,
        EXTRACT_STENCIL_SPIRV,
        RESTORE_COLOR_FRAG_SPIRV,
        RESTORE_DEPTH_VERT_SPIRV,
        RESTORE_DEPTH_FRAG_SPIRV,
    ];
    for (left, right) in modules.iter().enumerate().flat_map(|(index, module)| {
        modules[index + 1..]
            .iter()
            .map(move |other| (*module, *other))
    }) {
        assert_ne!(left, right);
    }
}
