use std::collections::BTreeSet;
use std::path::PathBuf;

use crate::oracle::{Error, Oracle, Verdict};
use crate::scan::{CapturePlan, Selection};
use crate::transform::rewrite;

pub struct Progress {
    pub iterations: usize,
    pub kept: usize,
    pub total: usize,
    pub units_kept: usize,
    pub units_total: usize,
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
    if output.exists() {
        return Err(Error::DestinationExists(output.to_path_buf()));
    }
    if oracle.calibrate(input) != Verdict::Holds {
        return Err(Error::NeverHeld);
    }
    let scratch = scratch_dir(output);
    std::fs::create_dir_all(&scratch)?;
    let result = run(plan, input, output, oracle, &scratch);
    if result.is_err() {
        let _ = std::fs::remove_dir_all(&scratch);
    }
    result
}

fn run(
    plan: &CapturePlan,
    input: &std::path::Path,
    output: &std::path::Path,
    oracle: &mut dyn Oracle,
    scratch: &std::path::Path,
) -> Result<Outcome, Error> {
    let original_bytes = std::fs::metadata(input).map(|meta| meta.len()).unwrap_or(0);
    let mut log = vec!["oracle holds on the full capture".to_owned()];
    let mut iterations = 0usize;

    let full_selection = plan.full();
    let pruned_input = scratch.join("frame-pruned.lcap");
    rewrite(input, &pruned_input, plan, &full_selection, false)?;
    iterations += 1;
    if oracle.test(&pruned_input) != Verdict::Holds {
        return Err(Error::PruneUnsound);
    }
    log.push("frame level pruning preserves the oracle".to_owned());

    let mut probe = |selection: &Selection, probe_index: usize| -> Result<Verdict, Error> {
        let path = scratch.join(format!("candidate-{probe_index}.lcap"));
        rewrite(&pruned_input, &path, plan, selection, true)?;
        let verdict = oracle.test(&path);
        let _ = std::fs::remove_file(&path);
        Ok(verdict)
    };

    let root_order: Vec<u32> = plan.roots.clone();
    let mut kept_roots: BTreeSet<u32> = root_order.iter().copied().collect();
    if root_order.len() >= 2 {
        let mut stage_probe = |kept: &BTreeSet<u32>| -> Result<Verdict, Error> {
            iterations += 1;
            probe(&plan.selection_from_roots(kept), iterations)
        };
        kept_roots = ddmin(&root_order, &mut stage_probe, &mut log, "recording(s)")?;
    }

    let surviving: BTreeSet<u32> = plan.kept_recordings(&kept_roots);
    let unit_order: Vec<(u32, u32)> = plan
        .units
        .iter()
        .filter(|unit| surviving.contains(&unit.key.0))
        .map(|unit| unit.key)
        .collect();
    let mut kept_actions: BTreeSet<(u32, u32)> = unit_order.iter().copied().collect();
    if unit_order.len() >= 2 {
        let roots = kept_roots.clone();
        let mut stage_probe = |kept: &BTreeSet<(u32, u32)>| -> Result<Verdict, Error> {
            iterations += 1;
            probe(
                &Selection {
                    roots: roots.clone(),
                    actions: kept.clone(),
                },
                iterations,
            )
        };
        kept_actions = ddmin(&unit_order, &mut stage_probe, &mut log, "command(s)")?;
    }

    let mut swept = 0usize;
    for root in root_order {
        if !kept_roots.contains(&root) {
            continue;
        }
        let mut closure = BTreeSet::from([root]);
        if let Some(tree) = plan.closures.get(&root) {
            closure.extend(tree.iter().copied());
        }
        if kept_actions
            .iter()
            .any(|(recording, _)| closure.contains(recording))
        {
            continue;
        }
        let mut candidate = kept_roots.clone();
        candidate.remove(&root);
        iterations += 1;
        if probe(&plan.selection_from_roots(&candidate), iterations)? == Verdict::Holds {
            kept_roots = candidate;
            swept += 1;
        }
    }
    if swept > 0 {
        log.push(format!(
            "swept {swept} root recording(s) left empty by command level minimization"
        ));
    }

    let final_selection = Selection {
        roots: kept_roots.clone(),
        actions: kept_actions.clone(),
    };
    let final_path = scratch.join("final.lcap");
    let result = rewrite(&pruned_input, &final_path, plan, &final_selection, true)?;
    iterations += 1;
    if oracle.test(&final_path) != Verdict::Holds {
        return Err(Error::FinalOracle);
    }
    if output.exists() {
        return Err(Error::DestinationExists(output.to_path_buf()));
    }
    std::fs::rename(&final_path, output)?;
    let _ = std::fs::remove_dir_all(scratch);
    log.push(format!(
        "minimized to {} recording(s) of {}, {} command(s) of {}, {} bytes of {}",
        kept_roots.len(),
        plan.roots.len(),
        kept_actions.len(),
        plan.units.len(),
        result.written,
        original_bytes
    ));
    Ok(Outcome {
        path: output.to_path_buf(),
        progress: Progress {
            iterations,
            kept: kept_roots.len(),
            total: plan.roots.len(),
            units_kept: kept_actions.len(),
            units_total: plan.units.len(),
            bytes: result.written,
            original_bytes,
            log,
        },
    })
}

fn ddmin<K: Copy + Ord>(
    universe: &[K],
    probe: &mut dyn FnMut(&BTreeSet<K>) -> Result<Verdict, Error>,
    log: &mut Vec<String>,
    noun: &str,
) -> Result<BTreeSet<K>, Error> {
    let mut current: BTreeSet<K> = universe.iter().copied().collect();
    let mut n = 2usize;
    while current.len() >= 2 {
        let elements: Vec<K> = current.iter().copied().collect();
        let len = elements.len();
        let chunk = len.div_ceil(n).max(1);
        let subsets: Vec<BTreeSet<K>> = elements
            .chunks(chunk)
            .map(|part| part.iter().copied().collect())
            .collect();
        let mut reduced = false;
        for subset in &subsets {
            let complement: BTreeSet<K> = current.difference(subset).copied().collect();
            if complement.is_empty() || complement.len() == current.len() {
                continue;
            }
            if probe(&complement)? == Verdict::Holds {
                log.push(format!(
                    "dropping {} {noun} preserves the oracle, {} remain",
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
            if probe(subset)? == Verdict::Holds {
                log.push(format!(
                    "reducing to {} {noun} preserves the oracle",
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
    Ok(current)
}

fn scratch_dir(output: &std::path::Path) -> PathBuf {
    let mut base = output.as_os_str().to_owned();
    base.push(format!(".{}.scratch", std::process::id()));
    PathBuf::from(base)
}
