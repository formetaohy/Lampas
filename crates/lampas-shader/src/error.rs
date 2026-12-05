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
}

pub type Result<T> = std::result::Result<T, Error>;
