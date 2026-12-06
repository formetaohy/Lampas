use crate::state::Layer;

struct Unmodeled {
    extension: &'static str,
    consequence: &'static str,
}

const UNMODELED: [Unmodeled; 15] = [
    Unmodeled {
        extension: "VK_EXT_transform_feedback",
        consequence: "transform feedback buffers, draw parameters and the rasterization stream",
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
        consequence: "the sample location enable flag and the pipeline and render pass sample location tables",
    },
    Unmodeled {
        extension: "VK_KHR_acceleration_structure",
        consequence: "acceleration structure builds and their buffers",
    },
    Unmodeled {
        extension: "VK_KHR_ray_tracing_pipeline",
        consequence: "ray tracing pipelines and shader binding tables",
    },
    Unmodeled {
        extension: "VK_KHR_ray_query",
        consequence: "ray query descriptors",
    },
    Unmodeled {
        extension: "VK_EXT_host_image_copy",
        consequence: "host image copy operations and the layouts they set",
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
        extension: "VK_EXT_extended_dynamic_state3",
        consequence: "the sample location enable, rasterization stream, depth clamp, conservative rasterization, primitives overestimation and advanced blend states",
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
