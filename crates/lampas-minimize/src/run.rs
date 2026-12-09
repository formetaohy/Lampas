use std::path::{Path, PathBuf};
use std::process::Command;

use crate::oracle::{Error, Oracle, Verdict};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Property {
    Differs,
    Fails,
    Identical,
}

impl Property {
    pub fn name(self) -> &'static str {
        match self {
            Self::Differs => "differs",
            Self::Fails => "fails",
            Self::Identical => "identical",
        }
    }
}

pub enum OracleKind {
    Replay {
        property: Property,
        lampas: PathBuf,
    },
    Shell {
        program: String,
        arguments: Vec<String>,
    },
}

pub struct ProcessOracle {
    kind: OracleKind,
}

impl ProcessOracle {
    pub fn new(kind: OracleKind) -> Self {
        Self { kind }
    }
}

impl Oracle for ProcessOracle {
    fn test(&mut self, candidate: &Path) -> Verdict {
        match &self.kind {
            OracleKind::Replay { property, lampas } => replay_verdict(*property, lampas, candidate),
            OracleKind::Shell { program, arguments } => {
                shell_verdict(program, arguments, candidate)
            }
        }
    }
}

fn replay_verdict(property: Property, lampas: &Path, candidate: &Path) -> Verdict {
    let output = Command::new(lampas).arg("replay").arg(candidate).output();
    let Ok(output) = output else {
        return Verdict::Unknown;
    };
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let text = format!("{stdout}{stderr}");
    let crashed = output.status.code().is_none();
    let failed = !output.status.success() || crashed;
    let identical = text.contains("compare identical");
    let differs = text.contains("compare differ=");
    match property {
        Property::Differs => {
            if differs {
                Verdict::Holds
            } else if identical {
                Verdict::Fails
            } else {
                Verdict::Unknown
            }
        }
        Property::Fails => {
            if differs || failed {
                Verdict::Holds
            } else if identical {
                Verdict::Fails
            } else {
                Verdict::Unknown
            }
        }
        Property::Identical => {
            if identical {
                Verdict::Holds
            } else if differs || failed {
                Verdict::Fails
            } else {
                Verdict::Unknown
            }
        }
    }
}

fn shell_verdict(program: &str, arguments: &[String], candidate: &Path) -> Verdict {
    let arguments: Vec<String> = arguments
        .iter()
        .map(|argument| argument.replace("{capture}", &candidate.display().to_string()))
        .collect();
    match Command::new(program).args(&arguments).output() {
        Ok(output) if output.status.success() => Verdict::Holds,
        Ok(output) if output.status.code().is_some() => Verdict::Fails,
        _ => Verdict::Unknown,
    }
}

pub fn lampas_executable() -> Result<PathBuf, Error> {
    std::env::current_exe()
        .map_err(|error| Error::Spawn(error.to_string()))
        .map(|mut path| {
            path.pop();
            path.push("lampas.exe");
            path
        })
}
