use std::collections::BTreeMap;
use std::path::Path;

use lampas_core::ObjectId;
use lampas_frame::Capture;
use lampas_model::vulkan::Object;
use lampas_shader::Reflection;

use crate::Error;

pub fn disassemble_all(capture: &Capture, directory: &Path) -> Result<usize, Error> {
    std::fs::create_dir_all(directory)?;
    let mut shaders: BTreeMap<ObjectId, &[u32]> = BTreeMap::new();
    for entry in capture.objects.iter() {
        if let Object::Shader(shader) = &entry.object {
            shaders.insert(entry.id, shader.code.as_slice());
        }
    }
    let mut written = 0;
    for (id, code) in shaders {
        let reflection = Reflection::parse(code).map_err(|source| Error::Shader {
            id: id.raw(),
            source,
        })?;
        let assembly = reflection.disassemble().map_err(|source| Error::Shader {
            id: id.raw(),
            source,
        })?;
        std::fs::write(directory.join(format!("shader-{id}.spvasm")), assembly)?;
        written += 1;
    }
    Ok(written)
}
