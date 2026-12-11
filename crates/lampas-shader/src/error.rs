#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("spir-v module is empty")]
    Empty,
    #[error("spir-v module is not word aligned: {0} bytes")]
    Misaligned(usize),
    #[error("spir-v parse failure: {0}")]
    Parse(String),
    #[error("spir-v module has no memory model")]
    NoMemoryModel,
    #[error("spir-v module declares no entry point")]
    NoEntryPoint,
    #[error("spir-v disassembly failure: {0}")]
    Disassembly(String),
    #[error("spir-v type {type_id} has no statically known layout")]
    UnsupportedLayout { type_id: u32 },
    #[error("spir-v type {type_id} nests beyond the {limit} level layout limit")]
    NestingLimit { type_id: u32, limit: u32 },
    #[error("spir-v module has no {stage} entry point")]
    NoStageEntry { stage: &'static str },
    #[error("mesh entry point misses execution mode {mode}")]
    NoExecutionMode { mode: &'static str },
    #[error("output variable %{variable} pointee type %{type_id} is not a fixed-size array")]
    OutputNotArray { variable: u32, type_id: u32 },
    #[error(
        "array length constant %{length} is a specialization constant without a value override"
    )]
    UnknownArrayLength { length: u32 },
    #[error("type %{type_id} cannot be mirrored into the capture buffer")]
    UnmirrorableType { type_id: u32 },
    #[error("write to output variable %{variable} cannot be mirrored statically")]
    UnmirrorableStore { variable: u32 },
    #[error("output pointer %{pointer} escapes into uninstrumentable dataflow")]
    PointerEscapes { pointer: u32 },
    #[error("specialization constant id {spec_id} is already used in the module")]
    SpecIdConflict { spec_id: u32 },
    #[error("type %{type_id} is a runtime array which has no fixed layout")]
    RuntimeArray { type_id: u32 },
    #[error("mesh output type nests beyond the {limit} level limit")]
    TypeNestingLimit { limit: u32 },
    #[error("task shader emits mesh workgroups {count} times; extraction requires a single emit")]
    MultipleEmits { count: u32 },
    #[error("payload type %{type_id} cannot be transferred between task and mesh modules")]
    UntransferablePayload { type_id: u32 },
    #[error("spir-v layout size exceeds the supported bound")]
    LayoutOverflow,
}

pub type Result<T> = std::result::Result<T, Error>;
