use std::path::{Path, PathBuf};

use lampas_capture::{
    LAYER_API_VERSION, LAYER_DESCRIPTION, LAYER_IMPLEMENTATION_VERSION, LAYER_MANIFEST_FILE,
    LAYER_MANIFEST_VERSION, LAYER_NAME, manifest_text, write_manifest,
};

fn field(text: &str, key: &str) -> String {
    let marker = format!("\"{key}\": \"");
    let start = text.find(&marker).expect("manifest has field") + marker.len();
    let mut value = String::new();
    let mut character = text[start..].chars();
    while let Some(current) = character.next() {
        match current {
            '"' => return value,
            '\\' => {
                let escaped = character.next().expect("escape has target");
                value.push(escaped);
            }
            other => value.push(other),
        }
    }
    panic!("manifest field {key} is unterminated");
}

struct TempDirectory {
    path: PathBuf,
}

impl TempDirectory {
    fn new(name: &str) -> Self {
        let path = std::env::temp_dir().join(format!(
            "lampas-manifest-test-{}-{name}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TempDirectory {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

#[test]
fn manifest_text_carries_every_layer_field() {
    let library = Path::new("lampas_capture_test_library");
    let text = manifest_text(library);
    assert_eq!(field(&text, "file_format_version"), LAYER_MANIFEST_VERSION);
    assert_eq!(field(&text, "name"), LAYER_NAME);
    assert_eq!(field(&text, "type"), "GLOBAL");
    assert_eq!(field(&text, "library_path"), "lampas_capture_test_library");
    assert_eq!(field(&text, "api_version"), LAYER_API_VERSION);
    assert_eq!(
        field(&text, "implementation_version"),
        LAYER_IMPLEMENTATION_VERSION
    );
    assert_eq!(field(&text, "description"), LAYER_DESCRIPTION);
}

#[test]
fn manifest_text_reports_the_native_library_arch() {
    let text = manifest_text(Path::new("lampas_capture_test_library"));
    let expected = if cfg!(target_pointer_width = "64") {
        "64"
    } else {
        "32"
    };
    assert_eq!(field(&text, "library_arch"), expected);
}

#[test]
fn manifest_text_is_one_json_object_with_one_layer() {
    let text = manifest_text(Path::new("lampas_capture_test_library"));
    assert!(text.starts_with("{\n"));
    assert!(text.ends_with("}\n"));
    assert_eq!(text.matches('{').count(), text.matches('}').count());
    assert_eq!(text.matches('{').count(), 2);
    assert_eq!(text.matches("\"layer\"").count(), 1);
    assert_eq!(text.matches("\"name\"").count(), 1);
}

#[test]
fn manifest_text_escapes_quote_and_backslash_in_library_path() {
    let library = Path::new("a\"b\\c");
    let text = manifest_text(library);
    assert!(text.contains("a\\\"b\\\\c"));
    assert_eq!(field(&text, "library_path"), library.display().to_string());
}

#[test]
fn write_manifest_writes_manifest_text_to_manifest_file() {
    let directory = TempDirectory::new("write");
    let library = Path::new("lampas_capture_test_library");
    let path = write_manifest(directory.path(), library).unwrap();
    assert_eq!(path, directory.path().join(LAYER_MANIFEST_FILE));
    let written = std::fs::read_to_string(&path).unwrap();
    assert_eq!(written, manifest_text(library));
    assert_eq!(field(&written, "name"), LAYER_NAME);
}

#[test]
fn write_manifest_replaces_stale_content_and_creates_directory() {
    let root = TempDirectory::new("replace");
    let directory = root.path().join("nested").join("layer");
    let library = Path::new("lampas_capture_test_library");
    let first = write_manifest(&directory, library).unwrap();
    std::fs::write(&first, "stale").unwrap();
    let second = write_manifest(&directory, library).unwrap();
    assert_eq!(first, second);
    assert_eq!(
        std::fs::read_to_string(&second).unwrap(),
        manifest_text(library)
    );
}

#[test]
fn write_manifest_is_idempotent_for_matching_content() {
    let directory = TempDirectory::new("idempotent");
    let library = Path::new("lampas_capture_test_library");
    let first = write_manifest(directory.path(), library).unwrap();
    let content = std::fs::read_to_string(&first).unwrap();
    let second = write_manifest(directory.path(), library).unwrap();
    assert_eq!(first, second);
    assert_eq!(std::fs::read_to_string(&second).unwrap(), content);
}
