use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::oracle::{Error, Oracle, Verdict};
use crate::scan::CapturePlan;
use crate::transform::rewrite;

pub struct Progress {
    pub iterations: usize,
    pub kept: usize,
    pub total: usize,
    pub bytes: u64,
    pub original_bytes: u64,
    pub log: Vec<String>,
}

pub struct Outcome {
    pub path: PathBuf,
    pub progress: Progress,
}

pub fn minimize(
    plan: &CapturePlan,
    input: &std::path::Path,
    output: &std::path::Path,
    oracle: &mut dyn Oracle,
) -> Result<Outcome, Error> {
    if plan.roots.is_empty() {
        return Err(Error::EmptyUniverse);
    }
    let full = oracle.test(input);
    if full != Verdict::Holds {
        return Err(Error::NeverHeld);
    }
    let universe: BTreeSet<u32> = plan.roots.iter().copied().collect();
    let scratch = scratch_dir(output);
    std::fs::create_dir_all(&scratch)?;
    let original_bytes = std::fs::metadata(input).map(|meta| meta.len()).unwrap_or(0);
    let mut log = vec!["oracle holds on the full capture".to_owned()];
    let mut iterations = 0usize;
    let mut current: BTreeSet<u32> = universe.clone();
    let mut n = 2usize;
    while current.len() >= 2 {
        let elements: Vec<u32> = current.iter().copied().collect();
        let len = elements.len();
        let chunk = len.div_ceil(n).max(1);
        let subsets: Vec<BTreeSet<u32>> = elements
            .chunks(chunk)
            .map(|part| part.iter().copied().collect())
            .collect();
        let mut reduced = false;
        for subset in &subsets {
            let complement: BTreeSet<u32> = current.difference(subset).copied().collect();
            if complement.is_empty() || complement.len() == current.len() {
                continue;
            }
            iterations += 1;
            if probe(plan, input, &scratch, oracle, &complement, iterations) == Verdict::Holds {
                log.push(format!(
                        "iteration {iterations}: dropping {} recording(s) preserves the oracle, {} remain",
                        subset.len(),
                        complement.len()
                    ));
                current = complement;
                n = n.saturating_sub(1).max(2);
                reduced = true;
                break;
            }
        }
        if reduced {
            continue;
        }
        for subset in &subsets {
            if subset.is_empty() || subset.len() == current.len() {
                continue;
            }
            iterations += 1;
            if probe(plan, input, &scratch, oracle, subset, iterations) == Verdict::Holds {
                log.push(format!(
                    "iteration {iterations}: reducing to {} recording(s) preserves the oracle",
                    subset.len()
                ));
                current = subset.clone();
                n = n.saturating_sub(1).max(2);
                reduced = true;
                break;
            }
        }
        if reduced {
            continue;
        }
        if n >= len {
            break;
        }
        n = (n * 2).min(len);
    }
    let final_kept = plan.kept(&current);
    let result = rewrite(input, output, &final_kept)?;
    let _ = std::fs::remove_dir_all(&scratch);
    log.push(format!(
        "minimized to {} recording(s) of {}, {} bytes of {}",
        current.len(),
        universe.len(),
        result.written,
        original_bytes
    ));
    Ok(Outcome {
        path: output.to_path_buf(),
        progress: Progress {
            iterations,
            kept: current.len(),
            total: universe.len(),
            bytes: result.written,
            original_bytes,
            log,
        },
    })
}

fn probe(
    plan: &CapturePlan,
    input: &std::path::Path,
    scratch: &std::path::Path,
    oracle: &mut dyn Oracle,
    kept_roots: &BTreeSet<u32>,
    iteration: usize,
) -> Verdict {
    let path = scratch.join(format!("candidate-{iteration}.lcap"));
    let kept = plan.kept(kept_roots);
    let verdict = match rewrite(input, &path, &kept) {
        Ok(_) => oracle.test(&path),
        Err(_) => Verdict::Unknown,
    };
    let _ = std::fs::remove_file(&path);
    verdict
}

fn scratch_dir(output: &std::path::Path) -> PathBuf {
    let mut base = output.as_os_str().to_owned();
    base.push(format!(".{}.scratch", std::process::id()));
    PathBuf::from(base)
}
