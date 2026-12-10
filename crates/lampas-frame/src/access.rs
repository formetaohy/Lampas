pub mod stage {
    pub const NONE: u64 = 0;
    pub const TOP_OF_PIPE: u64 = 1 << 0;
    pub const DRAW_INDIRECT: u64 = 1 << 1;
    pub const VERTEX_INPUT: u64 = 1 << 2;
    pub const VERTEX_SHADER: u64 = 1 << 3;
    pub const TESSELLATION_CONTROL_SHADER: u64 = 1 << 4;
    pub const TESSELLATION_EVALUATION_SHADER: u64 = 1 << 5;
    pub const GEOMETRY_SHADER: u64 = 1 << 6;
    pub const FRAGMENT_SHADER: u64 = 1 << 7;
    pub const EARLY_FRAGMENT_TESTS: u64 = 1 << 8;
    pub const LATE_FRAGMENT_TESTS: u64 = 1 << 9;
    pub const COLOR_ATTACHMENT_OUTPUT: u64 = 1 << 10;
    pub const COMPUTE_SHADER: u64 = 1 << 11;
    pub const TRANSFER: u64 = 1 << 12;
    pub const BOTTOM_OF_PIPE: u64 = 1 << 13;
    pub const HOST: u64 = 1 << 14;
    pub const ALL_GRAPHICS: u64 = 1 << 15;
    pub const ALL_COMMANDS: u64 = 1 << 16;
    pub const COPY: u64 = 1 << 32;
    pub const RESOLVE: u64 = 1 << 33;
    pub const BLIT: u64 = 1 << 34;
    pub const CLEAR: u64 = 1 << 35;
    pub const INDEX_INPUT: u64 = 1 << 36;
    pub const VERTEX_ATTRIBUTE_INPUT: u64 = 1 << 37;
    pub const PRE_RASTERIZATION_SHADERS: u64 = 1 << 38;
    pub const ACCELERATION_STRUCTURE_BUILD: u64 = 1 << 49;
    pub const RAY_TRACING_SHADER: u64 = 1 << 50;
    pub const ACCELERATION_STRUCTURE_COPY: u64 = 1 << 53;

    pub const GRAPHICS_CORE: u64 = DRAW_INDIRECT
        | VERTEX_INPUT
        | VERTEX_SHADER
        | TESSELLATION_CONTROL_SHADER
        | TESSELLATION_EVALUATION_SHADER
        | GEOMETRY_SHADER
        | FRAGMENT_SHADER
        | EARLY_FRAGMENT_TESTS
        | LATE_FRAGMENT_TESTS
        | COLOR_ATTACHMENT_OUTPUT
        | INDEX_INPUT
        | VERTEX_ATTRIBUTE_INPUT
        | PRE_RASTERIZATION_SHADERS;
    pub const TRANSFER_OPS: u64 = COPY | RESOLVE | BLIT | CLEAR | ACCELERATION_STRUCTURE_COPY;
    pub const DEVICE: u64 = GRAPHICS_CORE
        | COMPUTE_SHADER
        | TRANSFER
        | TRANSFER_OPS
        | ACCELERATION_STRUCTURE_BUILD
        | RAY_TRACING_SHADER;
}

pub mod bits {
    pub const NONE: u64 = 0;
    pub const INDIRECT_COMMAND_READ: u64 = 1 << 0;
    pub const INDEX_READ: u64 = 1 << 1;
    pub const VERTEX_ATTRIBUTE_READ: u64 = 1 << 2;
    pub const UNIFORM_READ: u64 = 1 << 3;
    pub const INPUT_ATTACHMENT_READ: u64 = 1 << 4;
    pub const SHADER_READ: u64 = 1 << 5;
    pub const SHADER_WRITE: u64 = 1 << 6;
    pub const COLOR_ATTACHMENT_READ: u64 = 1 << 7;
    pub const COLOR_ATTACHMENT_WRITE: u64 = 1 << 8;
    pub const DEPTH_STENCIL_ATTACHMENT_READ: u64 = 1 << 9;
    pub const DEPTH_STENCIL_ATTACHMENT_WRITE: u64 = 1 << 10;
    pub const TRANSFER_READ: u64 = 1 << 11;
    pub const TRANSFER_WRITE: u64 = 1 << 12;
    pub const HOST_READ: u64 = 1 << 13;
    pub const HOST_WRITE: u64 = 1 << 14;
    pub const MEMORY_READ: u64 = 1 << 15;
    pub const MEMORY_WRITE: u64 = 1 << 16;
    pub const SHADER_SAMPLED_READ: u64 = 1 << 32;
    pub const SHADER_STORAGE_READ: u64 = 1 << 33;
    pub const SHADER_STORAGE_WRITE: u64 = 1 << 34;
    pub const ACCELERATION_STRUCTURE_READ: u64 = 1 << 41;
    pub const ACCELERATION_STRUCTURE_WRITE: u64 = 1 << 42;

    pub const SHADER_READS: u64 = SHADER_SAMPLED_READ | SHADER_STORAGE_READ;
    pub const SHADER_WRITES: u64 = SHADER_STORAGE_WRITE;
    pub const TRANSFER_READS: u64 = TRANSFER_READ;
    pub const TRANSFER_WRITES: u64 = TRANSFER_WRITE;
    pub const DEVICE_READS: u64 = INDIRECT_COMMAND_READ
        | INDEX_READ
        | VERTEX_ATTRIBUTE_READ
        | UNIFORM_READ
        | INPUT_ATTACHMENT_READ
        | SHADER_READS
        | COLOR_ATTACHMENT_READ
        | DEPTH_STENCIL_ATTACHMENT_READ
        | TRANSFER_READS
        | ACCELERATION_STRUCTURE_READ;
    pub const DEVICE_WRITES: u64 = SHADER_WRITES
        | COLOR_ATTACHMENT_WRITE
        | DEPTH_STENCIL_ATTACHMENT_WRITE
        | TRANSFER_WRITES
        | ACCELERATION_STRUCTURE_WRITE;
}

pub fn expand_stage_mask(mask: u64) -> u64 {
    let mut expanded = mask;
    if mask & stage::ALL_COMMANDS != 0 {
        expanded |= stage::DEVICE | stage::HOST;
    }
    if mask & stage::ALL_GRAPHICS != 0 {
        expanded |= stage::GRAPHICS_CORE;
    }
    if mask & stage::TRANSFER != 0 {
        expanded |= stage::TRANSFER_OPS;
    }
    if mask & stage::TOP_OF_PIPE != 0 || mask & stage::BOTTOM_OF_PIPE != 0 {
        expanded &= !(stage::TOP_OF_PIPE | stage::BOTTOM_OF_PIPE);
    }
    expanded
}

pub fn expand_access_mask(mask: u64) -> u64 {
    let mut expanded = mask;
    if mask & bits::SHADER_READ != 0 {
        expanded |= bits::SHADER_READS;
    }
    if mask & bits::SHADER_WRITE != 0 {
        expanded |= bits::SHADER_WRITES;
    }
    if mask & bits::MEMORY_READ != 0 {
        expanded |= bits::DEVICE_READS | bits::HOST_READ;
    }
    if mask & bits::MEMORY_WRITE != 0 {
        expanded |= bits::DEVICE_WRITES | bits::HOST_WRITE;
    }
    expanded
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct AccessDetail {
    pub stage: u64,
    pub reads: u64,
    pub writes: u64,
}

impl AccessDetail {
    pub const UNKNOWN: Self = Self {
        stage: stage::NONE,
        reads: bits::NONE,
        writes: bits::NONE,
    };

    pub const fn of(stage: u64, reads: u64, writes: u64) -> Self {
        Self {
            stage,
            reads,
            writes,
        }
    }

    pub fn combine(self, other: Self) -> Self {
        Self {
            stage: self.stage | other.stage,
            reads: self.reads | other.reads,
            writes: self.writes | other.writes,
        }
    }
}

pub const HOST_READ_DETAIL: AccessDetail =
    AccessDetail::of(stage::HOST, bits::HOST_READ, bits::NONE);
pub const HOST_WRITE_DETAIL: AccessDetail =
    AccessDetail::of(stage::HOST, bits::NONE, bits::HOST_WRITE);

pub const INDIRECT_READ: AccessDetail = AccessDetail::of(
    stage::DRAW_INDIRECT,
    bits::INDIRECT_COMMAND_READ,
    bits::NONE,
);
pub const INDEX_INPUT_READ: AccessDetail =
    AccessDetail::of(stage::INDEX_INPUT, bits::INDEX_READ, bits::NONE);
pub const VERTEX_INPUT_READ: AccessDetail = AccessDetail::of(
    stage::VERTEX_ATTRIBUTE_INPUT,
    bits::VERTEX_ATTRIBUTE_READ,
    bits::NONE,
);
pub const COLOR_ATTACHMENT_READ_DETAIL: AccessDetail = AccessDetail::of(
    stage::COLOR_ATTACHMENT_OUTPUT,
    bits::COLOR_ATTACHMENT_READ,
    bits::NONE,
);
pub const COLOR_ATTACHMENT_WRITE_DETAIL: AccessDetail = AccessDetail::of(
    stage::COLOR_ATTACHMENT_OUTPUT,
    bits::NONE,
    bits::COLOR_ATTACHMENT_WRITE,
);
pub const DEPTH_STENCIL_READ_DETAIL: AccessDetail = AccessDetail::of(
    stage::EARLY_FRAGMENT_TESTS | stage::LATE_FRAGMENT_TESTS,
    bits::DEPTH_STENCIL_ATTACHMENT_READ,
    bits::NONE,
);
pub const DEPTH_STENCIL_WRITE_DETAIL: AccessDetail = AccessDetail::of(
    stage::EARLY_FRAGMENT_TESTS | stage::LATE_FRAGMENT_TESTS,
    bits::NONE,
    bits::DEPTH_STENCIL_ATTACHMENT_WRITE,
);
pub const INPUT_ATTACHMENT_READ_DETAIL: AccessDetail = AccessDetail::of(
    stage::FRAGMENT_SHADER,
    bits::INPUT_ATTACHMENT_READ,
    bits::NONE,
);
pub const SHADING_RATE_READ_DETAIL: AccessDetail = AccessDetail::of(
    stage::FRAGMENT_SHADER,
    bits::SHADER_SAMPLED_READ,
    bits::NONE,
);
pub const TRANSFER_READ_DETAIL: AccessDetail =
    AccessDetail::of(stage::COPY, bits::TRANSFER_READ, bits::NONE);
pub const TRANSFER_WRITE_DETAIL: AccessDetail =
    AccessDetail::of(stage::COPY, bits::NONE, bits::TRANSFER_WRITE);
pub const BLIT_READ_DETAIL: AccessDetail =
    AccessDetail::of(stage::BLIT, bits::TRANSFER_READ, bits::NONE);
pub const BLIT_WRITE_DETAIL: AccessDetail =
    AccessDetail::of(stage::BLIT, bits::NONE, bits::TRANSFER_WRITE);
pub const RESOLVE_READ_DETAIL: AccessDetail =
    AccessDetail::of(stage::RESOLVE, bits::TRANSFER_READ, bits::NONE);
pub const RESOLVE_WRITE_DETAIL: AccessDetail =
    AccessDetail::of(stage::RESOLVE, bits::NONE, bits::TRANSFER_WRITE);
pub const CLEAR_TRANSFER_WRITE_DETAIL: AccessDetail =
    AccessDetail::of(stage::CLEAR, bits::NONE, bits::TRANSFER_WRITE);
pub const AS_BUILD_READ_DETAIL: AccessDetail = AccessDetail::of(
    stage::ACCELERATION_STRUCTURE_BUILD,
    bits::ACCELERATION_STRUCTURE_READ,
    bits::NONE,
);
pub const AS_BUILD_WRITE_DETAIL: AccessDetail = AccessDetail::of(
    stage::ACCELERATION_STRUCTURE_BUILD,
    bits::NONE,
    bits::ACCELERATION_STRUCTURE_WRITE,
);
pub const AS_COPY_DETAIL: AccessDetail = AccessDetail::of(
    stage::ACCELERATION_STRUCTURE_COPY,
    bits::ACCELERATION_STRUCTURE_READ,
    bits::ACCELERATION_STRUCTURE_WRITE,
);
pub const RAY_TRACING_READ_DETAIL: AccessDetail =
    AccessDetail::of(stage::RAY_TRACING_SHADER, bits::SHADER_READ, bits::NONE);
pub const RAY_TRACING_STRUCTURE_DETAIL: AccessDetail = AccessDetail::of(
    stage::RAY_TRACING_SHADER,
    bits::ACCELERATION_STRUCTURE_READ,
    bits::NONE,
);

pub fn shader_stage_bits(shader_stage: u32) -> u64 {
    match shader_stage {
        0x1 => stage::VERTEX_SHADER,
        0x2 => stage::TESSELLATION_CONTROL_SHADER,
        0x4 => stage::TESSELLATION_EVALUATION_SHADER,
        0x8 => stage::GEOMETRY_SHADER,
        0x10 => stage::FRAGMENT_SHADER,
        0x20 => stage::COMPUTE_SHADER,
        0x40 | 0x80 => stage::PRE_RASTERIZATION_SHADERS,
        0x100 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 => stage::RAY_TRACING_SHADER,
        _ => stage::NONE,
    }
}

pub fn uniform_read_detail(stages: u64) -> AccessDetail {
    AccessDetail::of(stages, bits::UNIFORM_READ, bits::NONE)
}

pub fn sampled_read_detail(stages: u64) -> AccessDetail {
    AccessDetail::of(stages, bits::SHADER_SAMPLED_READ, bits::NONE)
}

pub fn storage_read_detail(stages: u64) -> AccessDetail {
    AccessDetail::of(stages, bits::SHADER_STORAGE_READ, bits::NONE)
}

pub fn storage_write_detail(stages: u64) -> AccessDetail {
    AccessDetail::of(stages, bits::NONE, bits::SHADER_STORAGE_WRITE)
}

pub fn storage_readwrite_detail(stages: u64) -> AccessDetail {
    AccessDetail::of(
        stages,
        bits::SHADER_STORAGE_READ,
        bits::SHADER_STORAGE_WRITE,
    )
}
