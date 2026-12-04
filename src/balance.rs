//! v0.10.60 compares one balanced lesson at two widths.
//! Always predicting `is` is scored explicitly.
//! A wider file is not a promotion, and distillation does not receive the span labels.

use crate::acquire::find_checkpoint;
use crate::compiler::{distill_balanced, split_balanced, train_balanced, SpanRow, WIDE_PARAMETERS};
use crate::foundation::{LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::path::Path;

const STEPS: u32 = 32;
const HELD: &[&str] = &["quartz", "mica", "pebble", "tile", "pale", "firm", "dawn", "frost", "market", "storm", "hot", "shut"];
const BASE: &str = "maslow_v0160_base.safetensors";
const WIDE: &str = "maslow_v0160_wide.safetensors";
const BACK: &str = "maslow_v0160_back.safetensors";

struct Gold {
    sentence: String,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Arm {
    assertion: usize,
    negation: usize,
    relation: usize,
    entity: usize,
    context: usize,
    outcome: usize,
    full: usize,
    sum_negation: usize,
    copula_empty: usize,
    parameters: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0160_balance");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("balance"), &root.join("balance"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== BALANCE v0.10.60 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("The widened file is not the reader. Distillation does not receive the span labels.");
    let read = spawn(&exe, &root, "balance-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the balance read held.") { bail!("balance read did not hold") }
    println!("PASS: the balance protocol held. A wider feed-forward net is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = load_lesson(&dir.join("balance").join("lesson.txt"))?;
    let assertions = lesson.iter().filter(|row| !row.sentence.contains(" not ")).count();
    let negations = lesson.len() - assertions;
    if assertions != negations || assertions == 0 { bail!("the lesson is not balanced") }
    for row in &lesson {
        if row.sentence.len() > 32 { bail!("a lesson sentence does not fit the window") }
        let lowered = row.sentence.to_ascii_lowercase();
        if HELD.iter().any(|word| lowered.split(|ch: char| !ch.is_ascii_alphabetic()).any(|token| token == *word)) {
            bail!("a held-out word was in the lesson")
        }
        if marked_missing(row) { bail!("a lesson span was not in its sentence") }
    }
    let base = dir.join(BASE);
    let wide = dir.join(WIDE);
    let back = dir.join(BACK);
    for path in [&base, &wide, &back] {
        let _ = std::fs::remove_file(path);
    }
    let base_note = train_balanced(&path, &base, &lesson, STEPS, false)?;
    let wide_note = train_balanced(&path, &wide, &lesson, STEPS, true)?;
    let sentences: Vec<String> = lesson.iter().map(|row| row.sentence.clone()).collect();
    let back_note = distill_balanced(&wide, &path, &back, &sentences, STEPS)?;
    if std::fs::read(&path)? != before || !base_note.source_unchanged || !wide_note.source_unchanged || !back_note.source_unchanged {
        bail!("a candidate wrote the leading checkpoint")
    }
    if base_note.parameters != LEADING_PARAMETERS || back_note.parameters != LEADING_PARAMETERS || wide_note.parameters != WIDE_PARAMETERS {
        bail!("a candidate did not keep its assigned size")
    }
    let gold = load_gold(&dir.join("balance").join("score.txt"))?;
    let polarity: Vec<&Gold> = gold.iter().filter(|row| row.relation != "none").collect();
    let controls: Vec<&Gold> = gold.iter().filter(|row| row.relation == "none").collect();
    let always_relation = polarity.iter().filter(|row| row.relation == "is").count();
    let always_negation = 0usize;
    let negation_total = polarity.iter().filter(|row| row.relation == "is not").count();
    let assertion_total = polarity.len() - negation_total;
    if always_relation * 2 != polarity.len() || negation_total != assertion_total { bail!("the held-out set is not balanced") }
    let baseline = score_arm(&base, false, &polarity, &controls)?;
    let expanded = score_arm(&wide, true, &polarity, &controls)?;
    let contracted = score_arm(&back, false, &polarity, &controls)?;
    println!("identical exposure. training assertions {assertions} negations {negations}. held-out assertions {assertion_total} negations {negation_total}. overlap 0. steps {STEPS}.");
    println!("always-is relation {always_relation}/{}. always-is negation {always_negation}/{negation_total}.", polarity.len());
    println!("baseline {}", show("mean", &baseline, assertion_total, negation_total, polarity.len(), controls.len()));
    println!("expanded {}", show("mean", &expanded, assertion_total, negation_total, polarity.len(), controls.len()));
    println!("contracted {}", show("mean", &contracted, assertion_total, negation_total, polarity.len(), controls.len()));
    println!("sum negation baseline {}/{negation_total}. expanded {}/{negation_total}. contracted {}/{negation_total}.", baseline.sum_negation, expanded.sum_negation, contracted.sum_negation);
    println!("copula-free empty relation baseline {}/{}. expanded {}/{}. contracted {}/{}.", baseline.copula_empty, controls.len(), expanded.copula_empty, controls.len(), contracted.copula_empty, controls.len());
    println!("parameters baseline {} expanded {} contracted {}. added to the reader false. leading bytes unchanged true.", baseline.parameters, expanded.parameters, contracted.parameters);
    println!("PASS: the balance read held.");
    Ok(())
}

fn score_arm(path: &Path, wide: bool, polarity: &[&Gold], controls: &[&Gold]) -> Result<Arm> {
    let mut arm = Arm { assertion: 0, negation: 0, relation: 0, entity: 0, context: 0, outcome: 0, full: 0, sum_negation: 0, copula_empty: 0, parameters: if wide { WIDE_PARAMETERS } else { LEADING_PARAMETERS } };
    for row in polarity {
        let (sum, mean) = split_balanced(path, &row.sentence, wide)?;
        if mean.entity == row.entity { arm.entity += 1; }
        if mean.context == row.context { arm.context += 1; }
        if mean.outcome == row.outcome { arm.outcome += 1; }
        if mean.relation == row.relation { arm.relation += 1; }
        let fields = mean.entity == row.entity && mean.context == row.context && mean.outcome == row.outcome && mean.relation == row.relation;
        if fields { arm.full += 1; }
        if row.relation == "is" && mean.operation == "is" { arm.assertion += 1; }
        if row.relation == "is not" && mean.operation == "not" { arm.negation += 1; }
        if row.relation == "is not" && sum.operation == "not" { arm.sum_negation += 1; }
    }
    for row in controls {
        let (_, mean) = split_balanced(path, &row.sentence, wide)?;
        if mean.relation.is_empty() { arm.copula_empty += 1; }
    }
    Ok(arm)
}

fn show(decoder: &str, arm: &Arm, assertions: usize, negations: usize, polarity: usize, controls: usize) -> String {
    let _ = controls;
    format!("{decoder} assertion {}/{assertions} negation {}/{negations} relation {}/{polarity} entity {}/{polarity} context {}/{polarity} outcome {}/{polarity} full {}/{polarity} parameters {}", arm.assertion, arm.negation, arm.relation, arm.entity, arm.context, arm.outcome, arm.full, arm.parameters)
}

fn marked_missing(row: &SpanRow) -> bool {
    word_missing(&row.sentence, &row.entity) || word_missing(&row.sentence, &row.context) || word_missing(&row.sentence, &row.outcome)
}

fn word_missing(sentence: &str, word: &str) -> bool {
    let bytes = sentence.as_bytes();
    let mut from = 0usize;
    while let Some(found) = sentence[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before = start == 0 || !bytes[start - 1].is_ascii_alphabetic();
        let after = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
        if before && after { return false; }
        from = start + 1;
    }
    true
}

fn load_lesson(path: &Path) -> Result<Vec<SpanRow>> {
    let mut rows = Vec::new();
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        let mut parts = line.split('\t');
        let Some(sentence) = parts.next() else { bail!("a lesson line was empty") };
        let Some(entity) = parts.next() else { bail!("a lesson line had no entity") };
        let Some(context) = parts.next() else { bail!("a lesson line had no context") };
        let Some(outcome) = parts.next() else { bail!("a lesson line had no outcome") };
        rows.push(SpanRow { sentence: sentence.to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() });
    }
    if rows.is_empty() { bail!("there was no lesson") }
    Ok(rows)
}

fn load_gold(path: &Path) -> Result<Vec<Gold>> {
    let mut rows = Vec::new();
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        let mut parts = line.split('\t');
        let Some(sentence) = parts.next() else { bail!("a score line was empty") };
        let Some(entity) = parts.next() else { bail!("a score line had no entity") };
        let Some(context) = parts.next() else { bail!("a score line had no context") };
        let Some(relation) = parts.next() else { bail!("a score line had no relation") };
        let Some(outcome) = parts.next() else { bail!("a score line had no outcome") };
        if sentence.len() > 32 { bail!("a held-out sentence does not fit the window") }
        rows.push(Gold { sentence: sentence.to_string(), entity: entity.to_string(), context: context.to_string(), relation: relation.to_string(), outcome: outcome.to_string() });
    }
    Ok(rows)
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

#[cfg(test)]
mod tests {
    use super::read;
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn balanced_exposure_keeps_the_reader_and_names_the_constant_is_line() {
        let root = std::env::temp_dir().join(format!("maslow_v0160_balance_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("balance").as_path(), &root.join("balance")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let _ = std::fs::remove_dir_all(&root);
    }
}
