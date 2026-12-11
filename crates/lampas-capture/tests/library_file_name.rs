use std::path::Path;

use lampas_capture::library_file_name;

#[test]
fn library_file_name_matches_platform() {
    if cfg!(target_os = "windows") {
        assert_eq!(library_file_name(), "lampas_capture.dll");
    } else if cfg!(target_os = "macos") {
        assert_eq!(library_file_name(), "liblampas_capture.dylib");
    } else {
        assert_eq!(library_file_name(), "liblampas_capture.so");
    }
}

#[test]
fn library_file_name_has_platform_extension() {
    let name = library_file_name();
    if cfg!(target_os = "windows") {
        assert!(name.ends_with(".dll"), "{name} lacks dll suffix");
    } else if cfg!(target_os = "macos") {
        assert!(name.ends_with(".dylib"), "{name} lacks dylib suffix");
    } else {
        assert!(name.ends_with(".so"), "{name} lacks so suffix");
    }
}

#[test]
fn library_file_name_is_a_bare_capture_library_name() {
    let name = library_file_name();
    let path = Path::new(name);
    assert_eq!(path.file_name().expect("library has file name"), name);
    assert_eq!(path.parent(), Some(Path::new("")));
    assert!(!name.contains('/'));
    assert!(!name.contains('\\'));
    let stem = path.file_stem().expect("library has stem");
    assert!(stem.to_string_lossy().ends_with("lampas_capture"));
}

#[test]
fn library_file_name_matches_host_module() {
    assert_eq!(
        library_file_name(),
        lampas_capture::host::library_file_name()
    );
}
