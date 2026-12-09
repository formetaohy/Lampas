use std::path::Path;

use thiserror::Error as ThisError;

#[derive(Debug, ThisError)]
pub enum Error {
    #[error("format: {0}")]
    Format(#[from] lampas_format::Error),
    #[error("frame: {0}")]
    Frame(#[from] lampas_frame::Error),
    #[error("io: {0}")]
    Io(#[from] std::io::Error),
    #[error("model: {0}")]
    Model(#[from] lampas_model::Error),
    #[error("the capture holds no frame")]
    NoFrame,
    #[error("the oracle never held on the full capture, so nothing can be minimized")]
    NeverHeld,
    #[error("oracle child process failed to spawn: {0}")]
    Spawn(String),
    #[error("oracle child process output is not decodable")]
    OracleOutput,
    #[error("the capture holds no submitted command buffers to minimize")]
    EmptyUniverse,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Verdict {
    Holds,
    Fails,
    Unknown,
}

pub trait Oracle {
    fn test(&mut self, candidate: &Path) -> Verdict;
}
