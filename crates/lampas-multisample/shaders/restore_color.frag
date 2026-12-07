#version 450

layout(binding = 0, std430) readonly buffer input_block {
    uint lanes[];
};

layout(push_constant) uniform parameters {
    uint width;
    uint height;
    uint texel_bytes;
    uint input_offset;
    uint target_sample;
    uint unused;
} push;

layout(location = 0) out uvec4 target;

void main() {
    if (uint(gl_SampleID) != push.target_sample) {
        discard;
    }
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    uint texel = uint(pixel.y) * push.width + uint(pixel.x);
    if (push.texel_bytes == 1) {
        uint lane = lanes[push.input_offset + texel / 4u];
        uint value = (lane >> ((texel % 4u) * 8u)) & 0xFFu;
        target = uvec4(value, 0u, 0u, 0u);
    } else if (push.texel_bytes == 2) {
        uint lane = lanes[push.input_offset + texel / 2u];
        uint value = (lane >> ((texel % 2u) * 16u)) & 0xFFFFu;
        target = uvec4(value, 0u, 0u, 0u);
    } else if (push.texel_bytes == 4) {
        target = uvec4(lanes[push.input_offset + texel], 0u, 0u, 0u);
    } else if (push.texel_bytes == 8) {
        target = uvec4(
            lanes[push.input_offset + texel * 2u],
            lanes[push.input_offset + texel * 2u + 1u],
            0u,
            0u);
    } else if (push.texel_bytes == 16) {
        target = uvec4(
            lanes[push.input_offset + texel * 4u],
            lanes[push.input_offset + texel * 4u + 1u],
            lanes[push.input_offset + texel * 4u + 2u],
            lanes[push.input_offset + texel * 4u + 3u]);
    }
}
