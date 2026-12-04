#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("spir-v module is empty")]
    Empty,
    #[error("spir-v module is not word aligned: {0} bytes")]
    Misaligned(usize),
    #[error("spir-v parse failure: {0}")]
    Parse(String),
    #[error("spir-v module has no memory model or entry point")]
    Malformed,
    #[error("spir-v disassembly failure: {0}")]
    Disassembly(String),
}

pub type Result<T> = std::result::Result<T, Error>;
