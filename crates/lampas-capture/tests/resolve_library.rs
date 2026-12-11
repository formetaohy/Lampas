use std::path::{Path, PathBuf};

use lampas_capture::{Error, LAYER_LIBRARY_ENV, library_file_name, resolve_library};

struct TempDirectory {
    path: PathBuf,
}

impl TempDirectory {
    fn new(name: &str) -> Self {
        let path =
            std::env::temp_dir().join(format!("lampas-resolve-test-{}-{name}", std::process::id()));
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

fn override_library(value: Option<&Path>) {
    match value {
        Some(path) => unsafe {
            std::env::set_var(LAYER_LIBRARY_ENV, path.as_os_str());
        },
        None => unsafe {
            std::env::remove_var(LAYER_LIBRARY_ENV);
        },
    }
}

#[test]
fn resolve_library_rejects_a_missing_override() {
    let directory = TempDirectory::new("missing-override");
    let missing = directory.path().join("absent_library");
    override_library(Some(&missing));
    let result = resolve_library(directory.path());
    assert!(matches!(result, Err(Error::MissingLibrary(path)) if path == missing));
}

#[test]
fn resolve_library_accepts_an_existing_override_file() {
    let directory = TempDirectory::new("existing-override");
    let library = directory.path().join("custom_library");
    std::fs::write(&library, b"").unwrap();
    override_library(Some(&library));
    assert_eq!(resolve_library(directory.path()).unwrap(), library);
}

#[test]
fn resolve_library_without_override_or_candidate_is_no_library() {
    let directory = TempDirectory::new("no-candidate");
    override_library(None);
    let result = resolve_library(directory.path());
    assert!(
        matches!(result, Err(Error::NoLibrary(name, key)) if name == library_file_name() && key == LAYER_LIBRARY_ENV)
    );
    let error = resolve_library(directory.path()).unwrap_err();
    assert!(error.to_string().contains(library_file_name()));
    assert!(error.to_string().contains(LAYER_LIBRARY_ENV));
}

#[test]
fn resolve_library_finds_candidate_next_to_executable() {
    let directory = TempDirectory::new("candidate");
    let candidate = directory.path().join(library_file_name());
    std::fs::write(&candidate, b"").unwrap();
    override_library(None);
    assert_eq!(resolve_library(directory.path()).unwrap(), candidate);
}

#[test]
fn resolve_library_override_takes_precedence_over_candidate() {
    let directory = TempDirectory::new("override-precedence");
    let candidate = directory.path().join(library_file_name());
    std::fs::write(&candidate, b"").unwrap();
    let overriding = directory.path().join("overriding_library");
    std::fs::write(&overriding, b"").unwrap();
    override_library(Some(&overriding));
    assert_eq!(resolve_library(directory.path()).unwrap(), overriding);
}
