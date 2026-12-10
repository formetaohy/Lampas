use std::path::{Path, PathBuf};
use std::process::Command;

use crate::oracle::{Error, Oracle, Verdict};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Property {
    Differs,
    Fails,
    Identical,
    Validation,
}

impl Property {
    pub fn name(self) -> &'static str {
        match self {
            Self::Differs => "differs",
            Self::Fails => "fails",
            Self::Identical => "identical",
            Self::Validation => "validation",
        }
    }
}

pub enum OracleKind {
    Replay {
        property: Property,
        lampas: PathBuf,
        validate: bool,
        frame: Option<u32>,
    },
    Shell {
        program: String,
        arguments: Vec<String>,
    },
}

pub struct ProcessOracle {
    kind: OracleKind,
    replay: Option<ReplayOracle>,
}

impl ProcessOracle {
    pub fn new(kind: OracleKind) -> Self {
        let replay = match &kind {
            OracleKind::Replay {
                property,
                lampas,
                validate,
                frame,
            } => Some(ReplayOracle {
                property: *property,
                lampas: lampas.clone(),
                validate: *validate,
                frame: *frame,
                baseline: None,
                notes: Vec::new(),
            }),
            OracleKind::Shell { .. } => None,
        };
        Self { kind, replay }
    }

    pub fn notes(&self) -> &[String] {
        self.replay
            .as_ref()
            .map(|oracle| oracle.notes.as_slice())
            .unwrap_or(&[])
    }
}

impl Oracle for ProcessOracle {
    fn test(&mut self, candidate: &Path) -> Verdict {
        match &self.kind {
            OracleKind::Replay { .. } => {
                let oracle = self.replay.as_mut().expect("replay oracle is present");
                oracle.test(candidate)
            }
            OracleKind::Shell { program, arguments } => {
                shell_verdict(program, arguments, candidate)
            }
        }
    }

    fn calibrate(&mut self, input: &Path) -> Verdict {
        match &self.kind {
            OracleKind::Replay { .. } => {
                let oracle = self.replay.as_mut().expect("replay oracle is present");
                oracle.calibrate(input)
            }
            OracleKind::Shell { .. } => self.test(input),
        }
    }
}

struct ReplayOracle {
    property: Property,
    lampas: PathBuf,
    validate: bool,
    frame: Option<u32>,
    baseline: Option<Baseline>,
    notes: Vec<String>,
}

#[derive(Clone, Default)]
struct Baseline {
    validation_errors: Vec<String>,
    crashed: bool,
    structural: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Compare {
    Identical,
    Differs,
    Unproven,
    Unseen,
}

struct Outcome {
    compare: Compare,
    failed: bool,
    crashed: bool,
    structural: bool,
    validation_active: bool,
    validation_errors: Vec<String>,
    validation_missing: bool,
}

impl ReplayOracle {
    fn test(&mut self, candidate: &Path) -> Verdict {
        let outcome = self.execute(candidate);
        let Some(baseline) = &self.baseline else {
            return Verdict::Unknown;
        };
        if outcome.crashed && !baseline.crashed {
            return Verdict::Fails;
        }
        if outcome.structural && !baseline.structural {
            return Verdict::Fails;
        }
        if outcome
            .validation_errors
            .iter()
            .any(|error| !baseline.validation_errors.contains(error))
        {
            return Verdict::Fails;
        }
        evaluate(self.property, &outcome)
    }

    fn calibrate(&mut self, input: &Path) -> Verdict {
        let outcome = self.execute(input);
        if outcome.validation_missing {
            self.notes.push(
                "the Vulkan validation layer is not installed on this machine, so the replay oracle runs without it"
                    .to_owned(),
            );
        }
        self.baseline = Some(Baseline {
            validation_errors: outcome.validation_errors.clone(),
            crashed: outcome.crashed,
            structural: outcome.structural,
        });
        evaluate(self.property, &outcome)
    }

    fn execute(&mut self, candidate: &Path) -> Outcome {
        self.execute_with(candidate, self.validate)
    }

    fn execute_with(&mut self, candidate: &Path, validate: bool) -> Outcome {
        let mut command = Command::new(&self.lampas);
        command.arg("replay");
        if validate {
            command.arg("--validate");
        }
        if let Some(frame) = self.frame {
            command.arg("--frame").arg(frame.to_string());
        }
        command.arg(candidate);
        let output = command.output();
        let Ok(output) = output else {
            return Outcome::unknown();
        };
        let parsed = parse_replay_output(&output.status, &output.stdout, &output.stderr);
        if validate && parsed.validation_missing {
            self.validate = false;
            self.notes.push(
                "the Vulkan validation layer is missing, so the replay oracle disabled it for the remaining probes"
                    .to_owned(),
            );
            return self.execute_with(candidate, false);
        }
        parsed
    }
}

const CRASH_CODES: [i32; 6] = [
    -1073741819, // STATUS_ACCESS_VIOLATION
    -1073740791, // STATUS_STACK_BUFFER_OVERRUN
    -1073741676, // STATUS_INTEGER_DIVIDE_BY_ZERO
    -1073740771, // STATUS_FATAL_USER_CALLBACK_EXCEPTION
    -529697949,  // STATUS_HEAP_CORRUPTION
    -1073741595, // STATUS_DLL_INIT_FAILED / abort family guard
];

impl Outcome {
    fn unknown() -> Self {
        Self {
            compare: Compare::Unseen,
            failed: true,
            crashed: false,
            structural: true,
            validation_active: false,
            validation_errors: Vec::new(),
            validation_missing: false,
        }
    }
}

fn evaluate(property: Property, outcome: &Outcome) -> Verdict {
    match property {
        Property::Differs => {
            if outcome.compare == Compare::Differs {
                Verdict::Holds
            } else if outcome.compare == Compare::Identical {
                Verdict::Fails
            } else {
                Verdict::Unknown
            }
        }
        Property::Fails => {
            if outcome.compare == Compare::Differs || outcome.failed {
                Verdict::Holds
            } else if outcome.compare == Compare::Identical {
                Verdict::Fails
            } else {
                Verdict::Unknown
            }
        }
        Property::Identical => {
            if outcome.compare == Compare::Identical {
                Verdict::Holds
            } else if outcome.compare == Compare::Differs || outcome.failed {
                Verdict::Fails
            } else {
                Verdict::Unknown
            }
        }
        Property::Validation => {
            if !outcome.validation_errors.is_empty() {
                Verdict::Holds
            } else if outcome.compare == Compare::Unseen
                || (outcome.failed && !outcome.validation_active)
            {
                Verdict::Unknown
            } else {
                Verdict::Fails
            }
        }
    }
}

fn parse_replay_output(status: &std::process::ExitStatus, stdout: &[u8], stderr: &[u8]) -> Outcome {
    let stdout_text = String::from_utf8_lossy(stdout);
    let stderr_text = String::from_utf8_lossy(stderr);
    let text = format!("{stdout_text}{stderr_text}");
    let crashed = status.code().is_none()
        || status
            .code()
            .is_some_and(|code| CRASH_CODES.contains(&code));
    let failed = !status.success() || crashed;
    let compare = if text.contains("compare identical") {
        Compare::Identical
    } else if text.contains("compare differ=") {
        Compare::Differs
    } else if text.contains("compare unproven") {
        Compare::Unproven
    } else {
        Compare::Unseen
    };
    let validation_missing = text.contains("offers no VK_LAYER_KHRONOS_validation layer")
        || text.contains("no VK_EXT_debug_utils extension");
    let mut validation_active = false;
    let mut validation_errors = Vec::new();
    for line in stdout_text.lines() {
        if line.starts_with("validate active") {
            validation_active = true;
        } else if line.starts_with("validate inactive") {
            validation_active = false;
        } else if let Some(message) = line.strip_prefix("v ")
            && let Some(message) = unquote(message)
            && message.starts_with("error")
        {
            validation_errors.push(message);
        }
    }
    let structural =
        failed && !crashed && !matches!(status.code(), Some(3)) && validation_errors.is_empty();
    Outcome {
        compare,
        failed,
        crashed,
        structural,
        validation_active,
        validation_errors,
        validation_missing,
    }
}

fn unquote(text: &str) -> Option<String> {
    let text = text.trim();
    if !text.starts_with('"') {
        return Some(text.to_owned());
    }
    let mut out = String::new();
    let mut chars = text.chars().skip(1);
    while let Some(character) = chars.next() {
        match character {
            '"' => return Some(out),
            '\\' => match chars.next() {
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some('"') => out.push('"'),
                Some(other) => {
                    out.push('\\');
                    out.push(other);
                }
                None => return None,
            },
            other => out.push(other),
        }
    }
    None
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
