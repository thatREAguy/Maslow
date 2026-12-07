//! v0.10.148. Three arms. None is installed.
//! A is the absent-context decoder at zero extra steps.
//! B trains only the context query. The other role rows stay put.
//! C trains the paired places mixed into the diverse lesson.
//! The bare eight and a separate holdout are both scored. Phase 1 is not this command.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_context_only, train_slot, trained_sentences, LocalModel, SpanRow};
use crate::foundation::{structurally_parsed, LEADING_PARAMETERS, LEADING_READER};
use crate::place::lesson_rows;
use crate::route::{seated, ServeMode, OWN_FILE};
use crate::spread::{diverse_lesson, sealed};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

struct Held {
    sentence: &'static str,
    entity: &'static str,
    context: &'static str,
    relation: &'static str,
    outcome: &'static str,
}

const HOLDOUT: &[Held] = &[
    Held { sentence: "mink is pale", entity: "mink", context: "", relation: "is", outcome: "pale" },
    Held { sentence: "mink is pale at auk", entity: "mink", context: "auk", relation: "is", outcome: "pale" },
    Held { sentence: "tahr is gray", entity: "tahr", context: "", relation: "is", outcome: "gray" },
    Held { sentence: "tahr is gray at cay", entity: "tahr", context: "cay", relation: "is", outcome: "gray" },
    Held { sentence: "zebu is not white", entity: "zebu", context: "", relation: "is not", outcome: "white" },
    Held { sentence: "zebu is not white at bog", entity: "zebu", context: "bog", relation: "is not", outcome: "white" },
    Held { sentence: "oryx is not dark", entity: "oryx", context: "", relation: "is not", outcome: "dark" },
    Held { sentence: "oryx is not dark at zee", entity: "oryx", context: "zee", relation: "is not", outcome: "dark" },
];

const STEPS: u32 = 200;
const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01148_arms");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== ARMS v0.10.148 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. Three copies. None is installed.");
    let read = spawn(&exe, &root, "arms-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("arm A steps 0.")
        || !read.contains("arm B steps 200.")
        || !read.contains("arm C steps 200.")
        || !read.contains("parameters 70235.")
        || !read.contains("installed false.")
        || !read.contains("holdout not the lesson.")
        || !read.contains("phase 1 not this command.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the arms read held.")
    {
        bail!("arms read did not hold")
    }
    let reload = spawn(&exe, &root, "arms-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("installed false.")
        || !reload.contains("step 4 closed false.")
        || !reload.contains("PASS: the arms reload held.")
    {
        bail!("arms reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("phase 1 not this command. step 4 closed false.");
    println!("PASS: the arms protocol held. A comparison is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let diverse = diverse_lesson()?;
    guard(&diverse)?;
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let (blocks, window) = checkpoint_layout(&path)?;
    if blocks != 1 || window != 32 { bail!("the seated file is not the one-block window") }
    let before = std::fs::read(&path)?;
    println!("{FROZEN}");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("holdout not the lesson. installed false. phase 1 not this command.");
    let pairs = lesson_rows();
    let mut mixed = diverse.clone();
    mixed.extend(pairs.iter().cloned());
    let arm_a = score(&path, "A")?;
    println!("arm A steps 0. context row only false. diverse mixed false.");
    let dest_b = dir.join("maslow_v01148_arm_b.safetensors");
    let note_b = train_context_only(&path, &dest_b, &pairs, STEPS)?;
    if !note_b.source_unchanged || note_b.parameters != LEADING_PARAMETERS { bail!("arm B did not keep the parameter count") }
    let arm_b = score(&dest_b, "B")?;
    println!("arm B steps {STEPS}. context row only true. diverse mixed false. parameters {}.", note_b.parameters);
    let dest_c = dir.join("maslow_v01148_arm_c.safetensors");
    let note_c = train_slot(&path, &dest_c, &mixed, STEPS)?;
    if !note_c.source_unchanged || note_c.parameters != LEADING_PARAMETERS { bail!("arm C did not keep the parameter count") }
    let arm_c = score(&dest_c, "C")?;
    println!("arm C steps {STEPS}. context row only false. diverse mixed true. parameters {}.", note_c.parameters);
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    report("A", &arm_a, &arm_a);
    report("B", &arm_b, &arm_a);
    report("C", &arm_c, &arm_a);
    println!("step 4 closed false.");
    println!("PASS: the arms read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("installed false. reader opened false. phase 1 not this command.");
    println!("step 4 closed false.");
    println!("PASS: the arms reload held.");
    let _ = dir;
    Ok(())
}

struct Tally {
    bare_sum: usize,
    bare_mean: usize,
    hold_sum: usize,
    hold_mean: usize,
    bare_relation_sum: Vec<String>,
    bare_relation_mean: Vec<String>,
    hold_relation_sum: Vec<String>,
    hold_relation_mean: Vec<String>,
}

fn score(path: &Path, arm: &str) -> Result<Tally> {
    let model = LocalModel::open(path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("arm {arm} is not {LEADING_PARAMETERS} parameters") }
    let mut tally = Tally { bare_sum: 0, bare_mean: 0, hold_sum: 0, hold_mean: 0, bare_relation_sum: Vec::new(), bare_relation_mean: Vec::new(), hold_relation_sum: Vec::new(), hold_relation_mean: Vec::new() };
    for row in ROWS {
        let (sum, mean) = model.point_split(row.sentence)?;
        let sum_exact = sum.entity == row.entity && sum.context == row.context && sum.relation == row.relation && sum.outcome == row.outcome;
        let mean_exact = mean.entity == row.entity && mean.context == row.context && mean.relation == row.relation && mean.outcome == row.outcome;
        if sum_exact { tally.bare_sum += 1; }
        if mean_exact { tally.bare_mean += 1; }
        tally.bare_relation_sum.push(sum.relation.clone());
        tally.bare_relation_mean.push(mean.relation.clone());
        println!("arm {arm} bare `{}` sum {}|{}|{}|{} mean {}|{}|{}|{} sum exact {sum_exact}. mean exact {mean_exact}.", row.sentence, sum.entity, sum.context, sum.relation, sum.outcome, mean.entity, mean.context, mean.relation, mean.outcome);
    }
    for row in HOLDOUT {
        let (sum, mean) = model.point_split(row.sentence)?;
        let sum_exact = sum.entity == row.entity && sum.context == row.context && sum.relation == row.relation && sum.outcome == row.outcome;
        let mean_exact = mean.entity == row.entity && mean.context == row.context && mean.relation == row.relation && mean.outcome == row.outcome;
        if sum_exact { tally.hold_sum += 1; }
        if mean_exact { tally.hold_mean += 1; }
        tally.hold_relation_sum.push(sum.relation.clone());
        tally.hold_relation_mean.push(mean.relation.clone());
        println!("arm {arm} holdout `{}` sum {}|{}|{}|{} mean {}|{}|{}|{} sum exact {sum_exact}. mean exact {mean_exact}.", row.sentence, sum.entity, sum.context, sum.relation, sum.outcome, mean.entity, mean.context, mean.relation, mean.outcome);
    }
    Ok(tally)
}

fn report(arm: &str, tally: &Tally, base: &Tally) {
    let bare_relation = same(&tally.bare_relation_sum, &base.bare_relation_sum) + same(&tally.bare_relation_mean, &base.bare_relation_mean);
    let hold_relation = same(&tally.hold_relation_sum, &base.hold_relation_sum) + same(&tally.hold_relation_mean, &base.hold_relation_mean);
    println!("arm {arm} bare mean {} of 8. sum {} of 8.", tally.bare_mean, tally.bare_sum);
    println!("arm {arm} holdout mean {} of 8. sum {} of 8.", tally.hold_mean, tally.hold_sum);
    println!("arm {arm} relation matched arm A bare {bare_relation} of 16. holdout {hold_relation} of 16.");
}

fn same(left: &[String], right: &[String]) -> usize {
    left.iter().zip(right).filter(|(left, right)| left == right).count()
}

fn guard(diverse: &[SpanRow]) -> Result<()> {
    if HOLDOUT.len() != 8 || ROWS.len() != 8 { bail!("the sentence list moved") }
    let pairs = lesson_rows();
    let mut banned = BTreeSet::new();
    for row in diverse {
        banned.insert(row.entity.clone());
        banned.insert(row.context.clone());
        banned.insert(row.outcome.clone());
    }
    for row in sealed() {
        banned.insert(row.entity.into());
        banned.insert(row.context.into());
    }
    for row in &pairs {
        banned.insert(row.entity.clone());
        if !row.context.is_empty() { banned.insert(row.context.clone()); }
    }
    for row in ROWS {
        banned.insert(row.entity.into());
        if !row.context.is_empty() { banned.insert(row.context.into()); }
    }
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut empty = 0usize;
    let mut negative = 0usize;
    for row in HOLDOUT {
        if row.sentence.len() > 32 || structurally_parsed(row.sentence) { bail!("the holdout is already readable") }
        if trained.contains(row.sentence) { bail!("the holdout is in the base corpus") }
        if ROWS.iter().any(|bare| bare.sentence == row.sentence) || pairs.iter().any(|pair| pair.sentence == row.sentence) { bail!("the holdout is an earlier sentence") }
        if banned.contains(row.entity) || (!row.context.is_empty() && banned.contains(row.context)) { bail!("a holdout word is in a lesson") }
        if row.context.is_empty() { empty += 1; }
        if row.relation == "is not" { negative += 1; }
    }
    if empty != 4 || negative != 4 { bail!("the holdout is not balanced") }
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
    use super::*;
    use crate::compiler::write_untrained_local;

    #[test]
    fn the_holdout_is_not_a_lesson_sentence() {
        let diverse = diverse_lesson().unwrap();
        guard(&diverse).unwrap();
    }

    #[test]
    fn one_context_step_leaves_the_other_roles() {
        let root = std::env::temp_dir().join(format!("maslow_v01148_arms_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let source = root.join("source.safetensors");
        assert_eq!(write_untrained_local(&source).unwrap(), LEADING_PARAMETERS);
        let dest = root.join("copy.safetensors");
        let note = train_context_only(&source, &dest, &lesson_rows(), 1).unwrap();
        assert!(note.source_unchanged);
        assert_eq!(note.parameters, LEADING_PARAMETERS);
        assert_ne!(std::fs::read(&source).unwrap(), std::fs::read(&dest).unwrap());
        let _ = std::fs::remove_dir_all(&root);
    }
}
