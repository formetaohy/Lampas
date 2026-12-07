use crate::state::Layer;

struct Unmodeled {
    extension: &'static str,
    consequence: &'static str,
}

const UNMODELED: [Unmodeled; 3] = [
    Unmodeled {
        extension: "VK_EXT_transform_feedback",
        consequence: "transform feedback buffers and draw parameters",
    },
    Unmodeled {
        extension: "VK_EXT_shader_object",
        consequence: "shader objects, so its draws carry no shader state",
    },
    Unmodeled {
        extension: "VK_EXT_host_image_copy",
        consequence: "host image copy operations and the layouts they set",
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
