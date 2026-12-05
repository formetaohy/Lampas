use std::path::Path;

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::Object;
use lampas_shader::Disassembly;

use crate::Error;

pub fn disassemble_all(capture: &Capture, directory: &Path, force: bool) -> Result<usize, Error> {
    std::fs::create_dir_all(directory)?;
    let mut written = 0;
    for entry in capture.objects.iter() {
        let Object::Shader(shader) = &entry.object else {
            continue;
        };
        let disassembly = Disassembly::parse(&shader.code).map_err(|source| Error::Shader {
            id: entry.id.raw(),
            source,
        })?;
        let path = directory.join(format!("shader-{}.spvasm", entry.id));
        crate::content::write_file(&path, disassembly.text().as_bytes(), force)?;
        written += 1;
    }
    Ok(written)
}

pub fn shader_code(capture: &Capture, id: ObjectId) -> Option<&[u32]> {
    match capture.objects.get(id).map(|entry| &entry.object) {
        Some(Object::Shader(shader)) => Some(&shader.code),
        _ => None,
    }
}
