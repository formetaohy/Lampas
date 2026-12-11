use lampas_shader::{BindingKind, ShaderStage, Topology};

#[test]
fn shader_stage_name_matches_variant() {
    let cases = [
        (ShaderStage::Vertex, "vertex"),
        (ShaderStage::Fragment, "fragment"),
        (ShaderStage::Compute, "compute"),
        (ShaderStage::Geometry, "geometry"),
        (ShaderStage::Task, "task"),
        (ShaderStage::Mesh, "mesh"),
        (ShaderStage::TessellationControl, "tessellation control"),
        (
            ShaderStage::TessellationEvaluation,
            "tessellation evaluation",
        ),
        (ShaderStage::RayGeneration, "ray generation"),
        (ShaderStage::Intersection, "intersection"),
        (ShaderStage::AnyHit, "any hit"),
        (ShaderStage::ClosestHit, "closest hit"),
        (ShaderStage::Miss, "miss"),
        (ShaderStage::Callable, "callable"),
    ];
    for (stage, name) in cases {
        assert_eq!(stage.name(), name);
    }
}

#[test]
fn shader_stage_vulkan_flag_matches_vk_shader_stage_bit() {
    let cases = [
        (ShaderStage::Vertex, 0x1),
        (ShaderStage::TessellationControl, 0x2),
        (ShaderStage::TessellationEvaluation, 0x4),
        (ShaderStage::Geometry, 0x8),
        (ShaderStage::Fragment, 0x10),
        (ShaderStage::Compute, 0x20),
        (ShaderStage::Task, 0x40),
        (ShaderStage::Mesh, 0x80),
        (ShaderStage::RayGeneration, 0x100),
        (ShaderStage::AnyHit, 0x200),
        (ShaderStage::ClosestHit, 0x400),
        (ShaderStage::Miss, 0x800),
        (ShaderStage::Intersection, 0x1000),
        (ShaderStage::Callable, 0x2000),
    ];
    for (stage, flag) in cases {
        assert_eq!(stage.vulkan_flag(), flag, "{stage:?}");
    }
}

#[test]
fn shader_stage_flags_are_distinct_powers_of_two() {
    let stages = [
        ShaderStage::Vertex,
        ShaderStage::Fragment,
        ShaderStage::Compute,
        ShaderStage::Geometry,
        ShaderStage::Task,
        ShaderStage::Mesh,
        ShaderStage::TessellationControl,
        ShaderStage::TessellationEvaluation,
        ShaderStage::RayGeneration,
        ShaderStage::Intersection,
        ShaderStage::AnyHit,
        ShaderStage::ClosestHit,
        ShaderStage::Miss,
        ShaderStage::Callable,
    ];
    for (index, stage) in stages.iter().enumerate() {
        assert!(stage.vulkan_flag().is_power_of_two());
        for other in &stages[index + 1..] {
            assert_ne!(stage.vulkan_flag(), other.vulkan_flag());
        }
    }
}

#[test]
fn topology_indices_per_primitive() {
    assert_eq!(Topology::Point.indices_per_primitive(), 1);
    assert_eq!(Topology::Line.indices_per_primitive(), 2);
    assert_eq!(Topology::Triangle.indices_per_primitive(), 3);
}

#[test]
fn binding_kind_name_covers_every_variant() {
    assert_eq!(BindingKind::UniformBuffer.name(), "uniform buffer");
    assert_eq!(
        BindingKind::StorageBuffer { read_only: true }.name(),
        "readonly storage buffer"
    );
    assert_eq!(
        BindingKind::StorageBuffer { read_only: false }.name(),
        "storage buffer"
    );
    assert_eq!(
        BindingKind::SampledImage {
            depth: true,
            arrayed: false,
            multisampled: false,
        }
        .name(),
        "depth image"
    );
    assert_eq!(
        BindingKind::SampledImage {
            depth: false,
            arrayed: true,
            multisampled: true,
        }
        .name(),
        "sampled image"
    );
    assert_eq!(BindingKind::StorageImage.name(), "storage image");
    assert_eq!(
        BindingKind::Sampler { comparison: true }.name(),
        "comparison sampler"
    );
    assert_eq!(BindingKind::Sampler { comparison: false }.name(), "sampler");
}

#[test]
fn binding_kind_buffered_only_for_buffers() {
    assert!(BindingKind::UniformBuffer.buffered());
    assert!(BindingKind::StorageBuffer { read_only: true }.buffered());
    assert!(BindingKind::StorageBuffer { read_only: false }.buffered());
    assert!(
        !BindingKind::SampledImage {
            depth: false,
            arrayed: false,
            multisampled: false,
        }
        .buffered()
    );
    assert!(!BindingKind::StorageImage.buffered());
    assert!(!BindingKind::Sampler { comparison: false }.buffered());
}
