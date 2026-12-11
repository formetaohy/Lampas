use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};

use thiserror::Error;

pub const LAYER_NAME: &str = "VK_LAYER_LAMPAS_capture";
pub const LAYER_DESCRIPTION: &str = "Lampas frame capture layer";
pub const LAYER_MANIFEST_FILE: &str = "VkLayer_LAMPAS_capture.json";
pub const LAYER_MANIFEST_VERSION: &str = "1.2.2";
pub const LAYER_API_VERSION: &str = "1.4.328";
pub const LAYER_IMPLEMENTATION_VERSION: &str = "1";

pub const LAYER_LIBRARY_ENV: &str = "LAMPAS_LAYER_LIBRARY";
pub const CAPTURE_ACTIVE_ENV: &str = "LAMPAS_CAPTURE";
pub const CAPTURE_PATH_ENV: &str = "LAMPAS_CAPTURE_PATH";
pub const CAPTURE_FRAME_ENV: &str = "LAMPAS_CAPTURE_FRAME";

#[derive(Debug, Error)]
pub enum Error {
    #[error("io failure: {0}")]
    Io(#[from] std::io::Error),
    #[error("layer library {0} does not exist")]
    MissingLibrary(PathBuf),
    #[error("layer library search found no {0} next to the executable and no {1} override")]
    NoLibrary(String, &'static str),
    #[error("capture frame must be a positive integer, got {0:?}")]
    InvalidFrame(String),
    #[error("capture path must not be empty")]
    EmptyPath,
}

pub fn library_file_name() -> &'static str {
    if cfg!(target_os = "windows") {
        "lampas_capture.dll"
    } else if cfg!(target_os = "macos") {
        "liblampas_capture.dylib"
    } else {
        "liblampas_capture.so"
    }
}

fn list_separator() -> char {
    if cfg!(windows) { ';' } else { ':' }
}

fn escape(value: &str) -> String {
    let mut escaped = String::with_capacity(value.len());
    for character in value.chars() {
        match character {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            other => escaped.push(other),
        }
    }
    escaped
}

pub fn manifest_text(library: &Path) -> String {
    let library = escape(&library.display().to_string());
    let arch = if cfg!(target_pointer_width = "64") {
        "64"
    } else {
        "32"
    };
    let mut text = String::new();
    text.push_str("{\n");
    let _ = writeln!(
        text,
        "  \"file_format_version\": \"{LAYER_MANIFEST_VERSION}\","
    );
    text.push_str("  \"layer\": {\n");
    let _ = writeln!(text, "    \"name\": \"{LAYER_NAME}\",");
    text.push_str("    \"type\": \"GLOBAL\",\n");
    let _ = writeln!(text, "    \"library_path\": \"{library}\",");
    let _ = writeln!(text, "    \"library_arch\": \"{arch}\",");
    let _ = writeln!(text, "    \"api_version\": \"{LAYER_API_VERSION}\",");
    let _ = writeln!(
        text,
        "    \"implementation_version\": \"{LAYER_IMPLEMENTATION_VERSION}\","
    );
    let _ = writeln!(text, "    \"description\": \"{LAYER_DESCRIPTION}\"");
    text.push_str("  }\n");
    text.push_str("}\n");
    text
}

pub fn resolve_library(executable_dir: &Path) -> Result<PathBuf, Error> {
    if let Some(configured) = std::env::var_os(LAYER_LIBRARY_ENV) {
        let path = PathBuf::from(configured);
        return if path.is_file() {
            Ok(path)
        } else {
            Err(Error::MissingLibrary(path))
        };
    }
    let candidate = executable_dir.join(library_file_name());
    if candidate.is_file() {
        return Ok(candidate);
    }
    Err(Error::NoLibrary(
        library_file_name().to_owned(),
        LAYER_LIBRARY_ENV,
    ))
}

pub fn write_manifest(directory: &Path, library: &Path) -> Result<PathBuf, Error> {
    std::fs::create_dir_all(directory)?;
    let path = directory.join(LAYER_MANIFEST_FILE);
    let text = manifest_text(library);
    if std::fs::read_to_string(&path).ok().as_deref() != Some(text.as_str()) {
        std::fs::write(&path, text)?;
    }
    Ok(path)
}

#[derive(Clone, Debug)]
pub struct CaptureRequest {
    pub path: PathBuf,
    pub first_frame: u32,
    pub last_frame: u32,
}

impl CaptureRequest {
    pub fn new(path: PathBuf, first_frame: u32, last_frame: u32) -> Result<Self, Error> {
        if path.as_os_str().is_empty() {
            return Err(Error::EmptyPath);
        }
        if first_frame == 0 || last_frame < first_frame {
            return Err(Error::InvalidFrame(format!("{first_frame}..{last_frame}")));
        }
        Ok(Self {
            path,
            first_frame,
            last_frame,
        })
    }

    pub fn frames(&self, frame: u32) -> bool {
        (self.first_frame..=self.last_frame).contains(&frame)
    }

    pub fn from_environment() -> Result<Option<Self>, Error> {
        let active = std::env::var_os(CAPTURE_ACTIVE_ENV);
        if active.as_deref() != Some(OsStr::new("1")) {
            return Ok(None);
        }
        let path = std::env::var_os(CAPTURE_PATH_ENV)
            .map(PathBuf::from)
            .ok_or_else(|| Error::Io(std::io::Error::other("capture path is not configured")))?;
        let (first_frame, last_frame) = match std::env::var_os(CAPTURE_FRAME_ENV) {
            None => (1, 1),
            Some(value) => {
                let text = value
                    .to_str()
                    .ok_or_else(|| Error::InvalidFrame(format!("{value:?}")))?;
                parse_frame_range(text).ok_or_else(|| Error::InvalidFrame(text.to_owned()))?
            }
        };
        Self::new(path, first_frame, last_frame).map(Some)
    }

    pub fn environment(&self, layer_directory: &Path) -> Vec<(OsString, OsString)> {
        let mut environment = Vec::new();
        match std::env::var_os("VK_LAYER_PATH") {
            Some(existing) => environment.push((
                OsString::from("VK_LAYER_PATH"),
                prepend_path(&existing, layer_directory),
            )),
            None => {
                let existing = std::env::var_os("VK_ADD_LAYER_PATH");
                environment.push((
                    OsString::from("VK_ADD_LAYER_PATH"),
                    prepend_path(existing.as_deref().unwrap_or_default(), layer_directory),
                ));
            }
        }
        let layers = match std::env::var_os("VK_INSTANCE_LAYERS") {
            Some(existing) if !existing.is_empty() => {
                let mut value = OsString::from(LAYER_NAME);
                value.push(list_separator().to_string());
                value.push(existing);
                value
            }
            _ => OsString::from(LAYER_NAME),
        };
        environment.push((OsString::from("VK_INSTANCE_LAYERS"), layers));
        environment.push((OsString::from(CAPTURE_ACTIVE_ENV), OsString::from("1")));
        environment.push((
            OsString::from(CAPTURE_PATH_ENV),
            self.path.as_os_str().to_owned(),
        ));
        environment.push((
            OsString::from(CAPTURE_FRAME_ENV),
            OsString::from(format!("{}..{}", self.first_frame, self.last_frame)),
        ));
        environment
    }
}

pub fn parse_frame_range(value: &str) -> Option<(u32, u32)> {
    if let Some((start, end)) = value.split_once("..") {
        let start = start.trim().parse::<u32>().ok()?;
        let end = end.trim().parse::<u32>().ok()?;
        return Some((start, end));
    }
    let single = value.trim().parse::<u32>().ok()?;
    Some((single, single))
}

fn prepend_path(existing: &OsStr, directory: &Path) -> OsString {
    let mut value = directory.as_os_str().to_owned();
    if !existing.is_empty() {
        value.push(list_separator().to_string());
        value.push(existing);
    }
    value
}
