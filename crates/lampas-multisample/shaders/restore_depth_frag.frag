#version 450

layout(binding = 0, std430) readonly buffer input_block {
    uint lanes[];
};

layout(push_constant) uniform parameters {
    uint width;
    uint height;
    uint kind;
    uint input_offset;
    uint target_sample;
    uint stencil_bit;
} push;

const uint DEPTH16 = 0;
const uint DEPTH24 = 1;
const uint DEPTH32F = 2;

void main() {
    if (uint(gl_SampleID) != push.target_sample) {
        discard;
    }
    ivec2 pixel = ivec2(gl_FragCoord.xy);
    uint texel = uint(pixel.y) * push.width + uint(pixel.x);
    if (push.stencil_bit != 0xFFFFFFFFu) {
        uint lane = lanes[push.input_offset + texel / 4u];
        uint stencil = (lane >> ((texel % 4u) * 8u)) & 0xFFu;
        if (((stencil >> push.stencil_bit) & 1u) == 0u) {
            discard;
        }
        return;
    }
    if (push.kind == DEPTH16) {
        uint lane = lanes[push.input_offset + texel / 2u];
        uint depth = (lane >> ((texel % 2u) * 16u)) & 0xFFFFu;
        gl_FragDepth = float(depth) / 65535.0;
    } else if (push.kind == DEPTH24) {
        uint depth = lanes[push.input_offset + texel] & 0xFFFFFFu;
        gl_FragDepth = float(depth) / 16777215.0;
    } else if (push.kind == DEPTH32F) {
        gl_FragDepth = uintBitsToFloat(lanes[push.input_offset + texel]);
    }
}
