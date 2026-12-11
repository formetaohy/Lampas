use lampas_capture::{
    CAPTURE_ACTIVE_ENV, CAPTURE_FRAME_ENV, CAPTURE_PATH_ENV, LAYER_API_VERSION, LAYER_DESCRIPTION,
    LAYER_IMPLEMENTATION_VERSION, LAYER_LIBRARY_ENV, LAYER_MANIFEST_FILE, LAYER_MANIFEST_VERSION,
    LAYER_NAME,
};

fn dotted_part(text: &str, index: usize) -> u32 {
    let part = text.split('.').nth(index).expect("version has part");
    part.parse().expect("version part is numeric")
}

#[test]
fn layer_name_is_the_vulkan_layer_name() {
    assert_eq!(LAYER_NAME, "VK_LAYER_LAMPAS_capture");
}

#[test]
fn manifest_file_name_is_derived_from_layer_name() {
    let suffix = LAYER_NAME
        .strip_prefix("VK_LAYER_")
        .expect("layer name has vulkan prefix");
    assert_eq!(LAYER_MANIFEST_FILE, format!("VkLayer_{suffix}.json"));
    assert_eq!(LAYER_MANIFEST_FILE, "VkLayer_LAMPAS_capture.json");
}

#[test]
fn layer_description_names_the_capture_layer() {
    assert_eq!(LAYER_DESCRIPTION, "Lampas frame capture layer");
}

#[test]
fn manifest_version_is_a_numeric_triplet() {
    assert_eq!(LAYER_MANIFEST_VERSION, "1.2.2");
    assert_eq!(LAYER_MANIFEST_VERSION.split('.').count(), 3);
    assert_eq!(dotted_part(LAYER_MANIFEST_VERSION, 0), 1);
    assert_eq!(dotted_part(LAYER_MANIFEST_VERSION, 1), 2);
    assert_eq!(dotted_part(LAYER_MANIFEST_VERSION, 2), 2);
}

#[test]
fn api_version_is_a_numeric_triplet_with_major_one() {
    assert_eq!(LAYER_API_VERSION, "1.4.328");
    assert_eq!(LAYER_API_VERSION.split('.').count(), 3);
    assert_eq!(dotted_part(LAYER_API_VERSION, 0), 1);
    assert_eq!(dotted_part(LAYER_API_VERSION, 1), 4);
    assert_eq!(dotted_part(LAYER_API_VERSION, 2), 328);
}

#[test]
fn implementation_version_is_a_positive_integer() {
    assert_eq!(LAYER_IMPLEMENTATION_VERSION, "1");
    let parsed: u32 = LAYER_IMPLEMENTATION_VERSION.parse().unwrap();
    assert!(parsed > 0);
}

#[test]
fn environment_key_is_lampas_prefixed_and_distinct() {
    let key = [
        LAYER_LIBRARY_ENV,
        CAPTURE_ACTIVE_ENV,
        CAPTURE_PATH_ENV,
        CAPTURE_FRAME_ENV,
    ];
    for name in key {
        assert!(name.starts_with("LAMPAS_"), "{name} lacks lampas prefix");
        assert!(name.len() > "LAMPAS_".len(), "{name} is only a prefix");
    }
    for (index, name) in key.iter().enumerate() {
        assert!(!key[index + 1..].contains(name), "duplicate key {name}");
    }
}

#[test]
fn environment_key_matches_documented_name() {
    assert_eq!(LAYER_LIBRARY_ENV, "LAMPAS_LAYER_LIBRARY");
    assert_eq!(CAPTURE_ACTIVE_ENV, "LAMPAS_CAPTURE");
    assert_eq!(CAPTURE_PATH_ENV, "LAMPAS_CAPTURE_PATH");
    assert_eq!(CAPTURE_FRAME_ENV, "LAMPAS_CAPTURE_FRAME");
    assert!(CAPTURE_PATH_ENV.starts_with(&format!("{CAPTURE_ACTIVE_ENV}_")));
    assert!(CAPTURE_FRAME_ENV.starts_with(&format!("{CAPTURE_ACTIVE_ENV}_")));
}

#[test]
fn root_constant_matches_host_module_constant() {
    assert_eq!(LAYER_NAME, lampas_capture::host::LAYER_NAME);
    assert_eq!(
        LAYER_MANIFEST_FILE,
        lampas_capture::host::LAYER_MANIFEST_FILE
    );
    assert_eq!(
        LAYER_MANIFEST_VERSION,
        lampas_capture::host::LAYER_MANIFEST_VERSION
    );
    assert_eq!(LAYER_API_VERSION, lampas_capture::host::LAYER_API_VERSION);
    assert_eq!(
        LAYER_IMPLEMENTATION_VERSION,
        lampas_capture::host::LAYER_IMPLEMENTATION_VERSION
    );
    assert_eq!(LAYER_DESCRIPTION, lampas_capture::host::LAYER_DESCRIPTION);
    assert_eq!(LAYER_LIBRARY_ENV, lampas_capture::host::LAYER_LIBRARY_ENV);
    assert_eq!(CAPTURE_ACTIVE_ENV, lampas_capture::host::CAPTURE_ACTIVE_ENV);
    assert_eq!(CAPTURE_PATH_ENV, lampas_capture::host::CAPTURE_PATH_ENV);
    assert_eq!(CAPTURE_FRAME_ENV, lampas_capture::host::CAPTURE_FRAME_ENV);
}
