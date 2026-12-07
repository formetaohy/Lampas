use std::env;
use std::fs;
use std::path::{Path, PathBuf};

fn compile(root: &Path, out: &Path, source: &str, output: &str, stage: naga::ShaderStage) {
    let path = root.join(source);
    let text = fs::read_to_string(&path).expect("lampas multisample shader source is missing");
    let options = naga::front::glsl::Options::from(stage);
    let module = naga::front::glsl::Frontend::default()
        .parse(&options, &text)
        .unwrap_or_else(|errors| {
            panic!("lampas multisample shader {source} failed to parse: {errors:?}")
        });
    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    validator
        .subgroup_stages(naga::valid::ShaderStages::all())
        .subgroup_operations(naga::valid::SubgroupOperationSet::all());
    let info = validator.validate(&module).unwrap_or_else(|error| {
        panic!("lampas multisample shader {source} failed validation: {error:?}")
    });
    let spirv =
        naga::back::spv::write_vec(&module, &info, &naga::back::spv::Options::default(), None)
            .unwrap_or_else(|error| {
                panic!("lampas multisample shader {source} failed emission: {error:?}")
            });
    let bytes: Vec<u8> = spirv.iter().flat_map(|word| word.to_le_bytes()).collect();
    fs::write(out.join(output), bytes).expect("lampas multisample shader output is not writable");
}

fn main() {
    let root = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("manifest dir")).join("shaders");
    let out = PathBuf::from(env::var("OUT_DIR").expect("out dir"));
    for entry in fs::read_dir(&root).expect("lampas multisample shader directory is missing") {
        let entry = entry.expect("lampas multisample shader directory is unreadable");
        println!("cargo:rerun-if-changed={}", entry.path().display());
    }
    compile(
        &root,
        &out,
        "extract_color.comp",
        "extract_color.spv",
        naga::ShaderStage::Compute,
    );
    compile(
        &root,
        &out,
        "extract_depth.comp",
        "extract_depth.spv",
        naga::ShaderStage::Compute,
    );
    compile(
        &root,
        &out,
        "extract_stencil.comp",
        "extract_stencil.spv",
        naga::ShaderStage::Compute,
    );
    compile(
        &root,
        &out,
        "restore_color.frag",
        "restore_color_frag.spv",
        naga::ShaderStage::Fragment,
    );
    compile(
        &root,
        &out,
        "restore_depth_vert.vert",
        "restore_depth_vert.spv",
        naga::ShaderStage::Vertex,
    );
    compile(
        &root,
        &out,
        "restore_depth_frag.frag",
        "restore_depth_frag.spv",
        naga::ShaderStage::Fragment,
    );
}
