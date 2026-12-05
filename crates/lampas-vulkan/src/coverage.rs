use crate::state::Layer;

struct Unmodeled {
    extension: &'static str,
    consequence: &'static str,
}

const UNMODELED: [Unmodeled; 24] = [
    Unmodeled {
        extension: "VK_EXT_transform_feedback",
        consequence: "transform feedback buffers, draw parameters and queries",
    },
    Unmodeled {
        extension: "VK_EXT_vertex_input_dynamic_state",
        consequence: "dynamic vertex input bindings and attributes",
    },
    Unmodeled {
        extension: "VK_EXT_descriptor_buffer",
        consequence: "descriptor buffer bindings and their resources",
    },
    Unmodeled {
        extension: "VK_EXT_shader_object",
        consequence: "shader objects, so its draws carry no shader state",
    },
    Unmodeled {
        extension: "VK_EXT_multi_draw",
        consequence: "multi draw commands",
    },
    Unmodeled {
        extension: "VK_KHR_fragment_shading_rate",
        consequence: "fragment shading rate state and attachments",
    },
    Unmodeled {
        extension: "VK_EXT_fragment_shading_rate",
        consequence: "fragment shading rate state and attachments",
    },
    Unmodeled {
        extension: "VK_EXT_fragment_density_map",
        consequence: "fragment density map attachments",
    },
    Unmodeled {
        extension: "VK_EXT_sample_locations",
        consequence: "custom sample locations",
    },
    Unmodeled {
        extension: "VK_KHR_acceleration_structure",
        consequence: "acceleration structure builds and their buffers",
    },
    Unmodeled {
        extension: "VK_KHR_ray_tracing_pipeline",
        consequence: "ray tracing pipelines, shader binding tables and dispatches",
    },
    Unmodeled {
        extension: "VK_KHR_ray_query",
        consequence: "ray query descriptors",
    },
    Unmodeled {
        extension: "VK_EXT_mesh_shader",
        consequence: "mesh shader draws during replay",
    },
    Unmodeled {
        extension: "VK_NV_mesh_shader",
        consequence: "mesh shader draws during replay",
    },
    Unmodeled {
        extension: "VK_AMD_buffer_marker",
        consequence: "buffer markers",
    },
    Unmodeled {
        extension: "VK_EXT_host_image_copy",
        consequence: "host image copy operations and the layouts they set",
    },
    Unmodeled {
        extension: "VK_KHR_multiview",
        consequence: "multiview render pass masks",
    },
    Unmodeled {
        extension: "VK_EXT_mutable_descriptor_type",
        consequence: "mutable descriptors",
    },
    Unmodeled {
        extension: "VK_VALVE_mutable_descriptor_type",
        consequence: "mutable descriptors",
    },
    Unmodeled {
        extension: "VK_EXT_inline_uniform_block",
        consequence: "inline uniform block contents",
    },
    Unmodeled {
        extension: "VK_KHR_maintenance6",
        consequence: "the maintenance6 command variants",
    },
    Unmodeled {
        extension: "VK_EXT_extended_dynamic_state3",
        consequence: "part of the extended dynamic state 3 set",
    },
    Unmodeled {
        extension: "VK_EXT_provoking_vertex",
        consequence: "the dynamic provoking vertex mode",
    },
    Unmodeled {
        extension: "VK_EXT_line_rasterization",
        consequence: "the dynamic line rasterization mode",
    },
];

pub fn warn_unmodeled(layer: &mut Layer, extensions: &[String]) {
    for extension in extensions {
        let Some(entry) = UNMODELED
            .iter()
            .find(|entry| entry.extension == extension.as_str())
        else {
            continue;
        };
        layer.warning(format!(
            "{} is enabled but lampas does not model {}, so the capture may miss it",
            entry.extension, entry.consequence
        ));
    }
}
