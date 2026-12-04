//! v0.10.59 warms the operation pointer without widening the reader.
//! The evaluation sentences stay out of the lesson.
//! A warmed file is not a promotion. Expansion is later.

use crate::acquire::find_checkpoint;
use crate::compiler::{warm_operation, trained_sentences, LocalModel};
use crate::foundation::{LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const STEPS: u32 = 40;
const SIDE: &str = "maslow_v0159_warm.safetensors";

struct Fields {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Counts {
    entity: usize,
    context: usize,
    relation: usize,
    outcome: usize,
    full: usize,
    operation: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0159_warm");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("assist"), &root.join("assist"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== WARM v0.10.59 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("Expansion is later. This warm does not add a parameter.");
    let read = spawn(&exe, &root, "warm-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the warm read held.") { bail!("warm read did not hold") }
    println!("PASS: the warm protocol held. A warmed pointer is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let sentences = load_lines(&dir.join("assist").join("sentences.txt"))?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let overlap = sentences.iter().filter(|sentence| trained.contains(sentence.as_str())).count();
    if overlap != 0 { bail!("an evaluation sentence was in the lesson") }
    let side = dir.join(SIDE);
    let _ = std::fs::remove_file(&side);
    let note = warm_operation(&path, &side, STEPS)?;
    if !note.source_unchanged || std::fs::read(&path)? != before { bail!("the warm wrote the leading checkpoint") }
    if note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the warm changed the parameter count or the step count") }
    let gold = load_gold(&dir.join("assist").join("score.txt"))?;
    if gold.len() != sentences.len() { bail!("the score file does not cover the sentences") }
    let locked = tally(&path, &sentences, &gold)?;
    let warmed = tally(&side, &sentences, &gold)?;
    if warmed.parameters != LEADING_PARAMETERS { bail!("the side file is not the locked size") }
    println!("training sentences {}. evaluation sentences {}. overlap {overlap}. steps {STEPS}.", trained.len(), sentences.len());
    println!("locked sum {}", show(&locked.sum, sentences.len()));
    println!("locked mean {}", show(&locked.mean, sentences.len()));
    println!("warm sum {}", show(&warmed.sum, sentences.len()));
    println!("warm mean {}", show(&warmed.mean, sentences.len()));
    println!("locked mean operations {}.", locked.mean_operations.join(" "));
    println!("warm mean operations {}.", warmed.mean_operations.join(" "));
    println!("side parameters {}. added 0. leading bytes unchanged true. side is not the reader true.", warmed.parameters);
    println!("PASS: the warm read held.");
    Ok(())
}

struct Tally {
    sum: Counts,
    mean: Counts,
    mean_operations: Vec<String>,
    parameters: usize,
}

fn tally(path: &Path, sentences: &[String], gold: &BTreeMap<String, Fields>) -> Result<Tally> {
    let model = LocalModel::open(path)?;
    let parameters = model.parameters();
    let mut sum = Counts::default();
    let mut mean = Counts::default();
    let mut mean_operations = Vec::new();
    for sentence in sentences {
        let Some(expected) = gold.get(sentence) else { bail!("a sentence was not scored") };
        let (sum_point, mean_point) = model.point_split(sentence)?;
        add(&mut sum, &sum_point.entity, &sum_point.context, &sum_point.relation, &sum_point.outcome, &sum_point.operation, expected);
        add(&mut mean, &mean_point.entity, &mean_point.context, &mean_point.relation, &mean_point.outcome, &mean_point.operation, expected);
        let operation = if mean_point.operation.is_empty() { "-".to_string() } else { mean_point.operation };
        mean_operations.push(operation);
    }
    Ok(Tally { sum, mean, mean_operations, parameters })
}

fn add(counts: &mut Counts, entity: &str, context: &str, relation: &str, outcome: &str, operation: &str, expected: &Fields) {
    if entity == expected.entity { counts.entity += 1; }
    if context == expected.context { counts.context += 1; }
    if relation == expected.relation { counts.relation += 1; }
    if outcome == expected.outcome { counts.outcome += 1; }
    if entity == expected.entity && context == expected.context && relation == expected.relation && outcome == expected.outcome { counts.full += 1; }
    let operation_hit = match expected.relation.as_str() {
        "is not" => operation == "not",
        "is" => operation == "is",
        _ => false,
    };
    if operation_hit { counts.operation += 1; }
}

fn show(counts: &Counts, total: usize) -> String {
    format!("entity {}/{total} context {}/{total} relation {}/{total} outcome {}/{total} full {}/{total} operation {}/{total}", counts.entity, counts.context, counts.relation, counts.outcome, counts.full, counts.operation)
}

fn load_lines(path: &Path) -> Result<Vec<String>> {
    let mut lines = Vec::new();
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        lines.push(line.to_string());
    }
    if lines.is_empty() { bail!("there were no sentences") }
    Ok(lines)
}

fn load_gold(path: &Path) -> Result<BTreeMap<String, Fields>> {
    let mut gold = BTreeMap::new();
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        let mut parts = line.split('\t');
        let Some(sentence) = parts.next() else { bail!("a score line was empty") };
        let Some(entity) = parts.next() else { bail!("a score line had no entity") };
        let Some(context) = parts.next() else { bail!("a score line had no context") };
        let Some(relation) = parts.next() else { bail!("a score line had no relation") };
        let Some(outcome) = parts.next() else { bail!("a score line had no outcome") };
        if gold.insert(sentence.to_string(), Fields { entity: entity.to_string(), context: context.to_string(), relation: relation.to_string(), outcome: outcome.to_string() }).is_some() {
            bail!("a sentence was scored twice")
        }
    }
    Ok(gold)
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.path().is_dir() { copy_tree(&entry.path(), &target)?; } else { std::fs::copy(entry.path(), target)?; }
    }
    Ok(())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

impl Default for Counts {
    fn default() -> Self {
        Self { entity: 0, context: 0, relation: 0, outcome: 0, full: 0, operation: 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::read;
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn a_warm_keeps_the_locked_size_and_leaves_the_evaluation_sentences_out() {
        let root = std::env::temp_dir().join(format!("maslow_v0159_warm_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("assist").as_path(), &root.join("assist")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let side = std::fs::metadata(root.join(super::SIDE)).unwrap().len();
        assert!(side > 0);
        let _ = std::fs::remove_dir_all(&root);
    }
}
