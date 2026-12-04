//! Public ARC-AGI evaluation.
//! Maslow submits no grid. The reader is not opened.
//! Controls show that the scorer can count an exact grid.

use anyhow::{bail, Result};
use serde_json::Value;
use std::path::Path;

pub fn run(dir: &Path) -> Result<()> {
    let tasks = tasks(dir)?;
    let mut pairs = 0usize;
    let mut maslow_tasks = 0usize;
    let mut copy_tasks = 0usize;
    let mut copy_pairs = 0usize;
    let mut constant_tasks = 0usize;
    for task in &tasks {
        pairs += task.test.len();
        if task.test.iter().all(|item| maslow_attempt().as_ref() == Some(&item.output)) {
            maslow_tasks += 1;
        }
        let copy_ok = task.test.iter().all(|item| item.input == item.output);
        if copy_ok {
            copy_tasks += 1;
        }
        copy_pairs += task.test.iter().filter(|item| item.input == item.output).count();
        if let Some(grid) = constant_output(&task.train) {
            if task.test.iter().all(|item| item.output == grid) {
                constant_tasks += 1;
            }
        }
    }
    if tasks.len() != 400 || pairs != 419 || maslow_tasks != 0 {
        bail!("unexpected ARC tally: tasks {} pairs {pairs} maslow {maslow_tasks}", tasks.len());
    }
    println!("=== ARC-AGI public evaluation ===");
    println!("Source: fchollet/ARC-AGI data/evaluation. Test outputs were used only for scoring.");
    println!("Maslow exact {maslow_tasks}/{} tasks, 0/{pairs} pairs. Attempts 0. Neural forwards 0. FLOPs 0.", tasks.len());
    println!("Dollar cost was not metered. FLOP/dollar is undefined.");
    println!("Copy-input control {copy_tasks}/{} tasks, {copy_pairs}/{pairs} pairs. Constant-output control {constant_tasks}/{}.", tasks.len(), tasks.len());
    println!("The reader was not opened. A withheld grid is not a solution.");
    println!("PASS: the ARC tally held. This is not a 99.4% result.");
    Ok(())
}

struct Pair {
    input: Value,
    output: Value,
}

struct Task {
    train: Vec<Value>,
    test: Vec<Pair>,
}

fn maslow_attempt() -> Option<Value> {
    None
}

fn constant_output(train: &[Value]) -> Option<Value> {
    let first = train.first()?;
    if train.iter().all(|grid| grid == first) { Some(first.clone()) } else { None }
}

fn tasks(dir: &Path) -> Result<Vec<Task>> {
    let mut names: Vec<_> = std::fs::read_dir(dir)?.filter_map(|entry| entry.ok()).map(|entry| entry.path()).filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("json")).collect();
    names.sort();
    if names.is_empty() {
        bail!("no ARC json files in {}", dir.display());
    }
    let mut tasks = Vec::with_capacity(names.len());
    for path in names {
        let value: Value = serde_json::from_slice(&std::fs::read(&path)?)?;
        let train = value.get("train").and_then(|item| item.as_array()).ok_or_else(|| anyhow::anyhow!("missing train in {}", path.display()))?;
        let test = value.get("test").and_then(|item| item.as_array()).ok_or_else(|| anyhow::anyhow!("missing test in {}", path.display()))?;
        tasks.push(Task {
            train: train.iter().filter_map(|item| item.get("output").cloned()).collect(),
            test: test.iter().filter_map(|item| Some(Pair { input: item.get("input")?.clone(), output: item.get("output")?.clone() })).collect(),
        });
    }
    Ok(tasks)
}

#[cfg(test)]
mod tests {
    use super::maslow_attempt;

    #[test]
    fn maslow_submits_no_grid() {
        assert!(maslow_attempt().is_none());
    }
}
