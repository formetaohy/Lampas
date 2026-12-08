struct Unmodeled {
    extension: &'static str,
    consequence: &'static str,
}

const UNMODELED: [Unmodeled; 4] = [
    Unmodeled {
        extension: "VK_EXT_transform_feedback",
        consequence: "transform feedback buffers and draw parameters",
    },
    Unmodeled {
        extension: "VK_NV_shading_rate_image",
        consequence: "the shading rate image and its per-viewport shading rate palettes",
    },
    Unmodeled {
        extension: "VK_EXT_device_generated_commands",
        consequence: "device generated command buffers",
    },
    Unmodeled {
        extension: "VK_NV_device_generated_commands",
        consequence: "device generated command buffers",
    },
];

pub fn reject_unmodeled(extensions: &[String]) {
    for extension in extensions {
        let Some(entry) = UNMODELED
            .iter()
            .find(|entry| entry.extension == extension.as_str())
        else {
            continue;
        };
        crate::state::blocker_now(format!(
            "the application enabled {}, whose {} lampas does not model, so replay of this capture would silently diverge",
            entry.extension, entry.consequence
        ));
    }
}
