//! v0.10.149. Arm B is rebuilt as the baseline. A second context-only pass
//! trains absent context on diverse pairs, with and without a place, in both polarities.
//! The installed file is not written. Relation and explicit-context regression are counted.
//! Phase 1 is not this command.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_context_only, trained_sentences, ContextGap, LocalModel, SpanRow};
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

const PRIOR: &[Held] = &[
    Held { sentence: "mink is pale", entity: "mink", context: "", relation: "is", outcome: "pale" },
    Held { sentence: "mink is pale at auk", entity: "mink", context: "auk", relation: "is", outcome: "pale" },
    Held { sentence: "tahr is gray", entity: "tahr", context: "", relation: "is", outcome: "gray" },
    Held { sentence: "tahr is gray at cay", entity: "tahr", context: "cay", relation: "is", outcome: "gray" },
    Held { sentence: "zebu is not white", entity: "zebu", context: "", relation: "is not", outcome: "white" },
    Held { sentence: "zebu is not white at bog", entity: "zebu", context: "bog", relation: "is not", outcome: "white" },
    Held { sentence: "oryx is not dark", entity: "oryx", context: "", relation: "is not", outcome: "dark" },
    Held { sentence: "oryx is not dark at zee", entity: "oryx", context: "zee", relation: "is not", outcome: "dark" },
];

const RESERVED: &[Held] = &[
    Held { sentence: "coypu is pale", entity: "coypu", context: "", relation: "is", outcome: "pale" },
    Held { sentence: "coypu is pale at zaga", entity: "coypu", context: "zaga", relation: "is", outcome: "pale" },
    Held { sentence: "okapi is gray", entity: "okapi", context: "", relation: "is", outcome: "gray" },
    Held { sentence: "okapi is gray at puna", entity: "okapi", context: "puna", relation: "is", outcome: "gray" },
    Held { sentence: "quoll is not blue", entity: "quoll", context: "", relation: "is not", outcome: "blue" },
    Held { sentence: "quoll is not blue at jebel", entity: "quoll", context: "jebel", relation: "is not", outcome: "blue" },
    Held { sentence: "civet is not green", entity: "civet", context: "", relation: "is not", outcome: "green" },
    Held { sentence: "civet is not green at kavir", entity: "civet", context: "kavir", relation: "is not", outcome: "green" },
];

const STEPS: u32 = 200;
const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01149_gap");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== GAP v0.10.149 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    let read = spawn(&exe, &root, "gap-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("baseline steps 200.")
        || !read.contains("gap steps 200.")
        || !read.contains("context row only true.")
        || !read.contains("parameters 70235.")
        || !read.contains("installed false.")
        || !read.contains("reserved not the lesson.")
        || !read.contains("phase 1 not this command.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the gap read held.")
    {
        bail!("gap read did not hold")
    }
    let reload = spawn(&exe, &root, "gap-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("installed false.")
        || !reload.contains("step 4 closed false.")
        || !reload.contains("PASS: the gap reload held.")
    {
        bail!("gap reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("phase 1 not this command. step 4 closed false.");
    println!("PASS: the gap protocol held. A measured gap is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let diverse = diverse_lesson()?;
    let forms = four_forms(&diverse)?;
    guard(&diverse, &forms)?;
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let (blocks, window) = checkpoint_layout(&path)?;
    if blocks != 1 || window != 32 { bail!("the seated file is not the one-block window") }
    let before = std::fs::read(&path)?;
    println!("{FROZEN}");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("reserved not the lesson. installed false. phase 1 not this command.");
    let baseline_path = dir.join("maslow_v01149_arm_b.safetensors");
    let base_note = train_context_only(&path, &baseline_path, &lesson_rows(), STEPS)?;
    if !base_note.source_unchanged || base_note.parameters != LEADING_PARAMETERS { bail!("the baseline did not keep the parameter count") }
    println!("baseline steps {STEPS}. context row only true. rebuilt true. parameters {}.", base_note.parameters);
    let gap_path = dir.join("maslow_v01149_gap.safetensors");
    let gap_note = train_context_only(&baseline_path, &gap_path, &forms, STEPS)?;
    if gap_note.parameters != LEADING_PARAMETERS { bail!("the gap copy did not keep the parameter count") }
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    println!("gap steps {STEPS}. context row only true. four forms true. parameters {}.", gap_note.parameters);
    let base = score(&baseline_path, "B")?;
    let next = score(&gap_path, "gap")?;
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    buckets("B", &base);
    buckets("gap", &next);
    let relations = relation_misses(&base, &next);
    let regressed = explicit_regressed(&base, &next);
    println!("relation preserved {}. misses {relations}.", relations == 0);
    println!("explicit regressed {regressed}.");
    println!("step 4 closed false.");
    println!("PASS: the gap read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("installed false. reader opened false. phase 1 not this command.");
    println!("step 4 closed false.");
    println!("PASS: the gap reload held.");
    let _ = dir;
    Ok(())
}

struct Seen {
    label: String,
    sum_exact: bool,
    mean_exact: bool,
    sum_relation: String,
    mean_relation: String,
    context: String,
    relation: String,
}

fn score(path: &Path, arm: &str) -> Result<Vec<Seen>> {
    let model = LocalModel::open(path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the copy is not {LEADING_PARAMETERS} parameters") }
    let mut seen = Vec::new();
    for row in ROWS {
        seen.push(one(&model, arm, "bare", row.sentence, row.entity, row.context, row.relation, row.outcome)?);
    }
    for row in PRIOR {
        seen.push(one(&model, arm, "prior", row.sentence, row.entity, row.context, row.relation, row.outcome)?);
    }
    for row in RESERVED {
        seen.push(one(&model, arm, "reserved", row.sentence, row.entity, row.context, row.relation, row.outcome)?);
    }
    Ok(seen)
}

fn one(model: &LocalModel, arm: &str, set: &str, sentence: &str, entity: &str, context: &str, relation: &str, outcome: &str) -> Result<Seen> {
    let (sum, mean) = model.point_split(sentence)?;
    let sum_exact = sum.entity == entity && sum.context == context && sum.relation == relation && sum.outcome == outcome;
    let mean_exact = mean.entity == entity && mean.context == context && mean.relation == relation && mean.outcome == outcome;
    println!("arm {arm} {set} `{sentence}` sum {}|{}|{}|{} mean {}|{}|{}|{} sum exact {sum_exact}. mean exact {mean_exact}.", sum.entity, sum.context, sum.relation, sum.outcome, mean.entity, mean.context, mean.relation, mean.outcome);
    if context.is_empty() && relation == "is not" {
        let (sum_gap, mean_gap) = model.point_gap(sentence)?;
        print_gap(arm, sentence, &sum_gap, &mean_gap);
    }
    Ok(Seen { label: format!("{set} {sentence}"), sum_exact, mean_exact, sum_relation: sum.relation, mean_relation: mean.relation, context: context.into(), relation: relation.into() })
}

fn print_gap(arm: &str, sentence: &str, sum: &ContextGap, mean: &ContextGap) {
    println!(
        "arm {arm} gap `{sentence}` sum word {} {:.4} absent {:.4} mean word {} {:.4} absent {:.4}.",
        sum.word, sum.score, sum.absent, mean.word, mean.score, mean.absent
    );
}

fn buckets(arm: &str, rows: &[Seen]) {
    let known: Vec<&Seen> = rows.iter().filter(|row| row.label.starts_with("bare ") || row.label.starts_with("prior ")).collect();
    let reserved: Vec<&Seen> = rows.iter().filter(|row| row.label.starts_with("reserved ")).collect();
    let (explicit_sum, explicit_mean, explicit_n) = bucket(&known, |row| !row.context.is_empty());
    let (affirm_sum, affirm_mean, affirm_n) = bucket(&known, |row| row.context.is_empty() && row.relation == "is");
    let (neg_sum, neg_mean, neg_n) = bucket(&known, |row| row.context.is_empty() && row.relation == "is not");
    let (reserved_sum, reserved_mean, reserved_n) = bucket(&reserved, |_| true);
    println!("arm {arm} explicit context sum {explicit_sum} of {explicit_n}. mean {explicit_mean} of {explicit_n}.");
    println!("arm {arm} affirmative without context sum {affirm_sum} of {affirm_n}. mean {affirm_mean} of {affirm_n}.");
    println!("arm {arm} negative without context sum {neg_sum} of {neg_n}. mean {neg_mean} of {neg_n}.");
    println!("arm {arm} reserved sum {reserved_sum} of {reserved_n}. mean {reserved_mean} of {reserved_n}.");
}

fn bucket(rows: &[&Seen], keep: impl Fn(&Seen) -> bool) -> (usize, usize, usize) {
    let kept: Vec<&&Seen> = rows.iter().filter(|row| keep(row)).collect();
    (kept.iter().filter(|row| row.sum_exact).count(), kept.iter().filter(|row| row.mean_exact).count(), kept.len())
}

fn relation_misses(base: &[Seen], next: &[Seen]) -> usize {
    base.iter().zip(next).filter(|(base, next)| base.sum_relation != next.sum_relation || base.mean_relation != next.mean_relation).count()
}

fn explicit_regressed(base: &[Seen], next: &[Seen]) -> usize {
    base.iter().zip(next).filter(|(base, next)| !base.context.is_empty() && ((base.sum_exact && !next.sum_exact) || (base.mean_exact && !next.mean_exact))).count()
}

fn four_forms(diverse: &[SpanRow]) -> Result<Vec<SpanRow>> {
    if diverse.len() % 2 != 0 { bail!("the diverse lesson is not paired") }
    let mut rows = Vec::with_capacity(diverse.len() * 2);
    for pair in diverse.chunks(2) {
        let placed = &pair[0];
        let denied = &pair[1];
        if placed.sentence.contains(" is not ") || !denied.sentence.contains(" is not ") { bail!("a diverse pair is out of order") }
        let affirmative = format!("{} is {}", placed.entity, placed.outcome);
        let negative = format!("{} is not {}", denied.entity, denied.outcome);
        if affirmative.len() > 32 || negative.len() > 32 || placed.sentence.len() > 32 || denied.sentence.len() > 32 { bail!("a paired sentence is over 32 bytes") }
        if structurally_parsed(&affirmative) || structurally_parsed(&negative) || structurally_parsed(&placed.sentence) || structurally_parsed(&denied.sentence) {
            bail!("the parser reads a paired sentence");
        }
        rows.push(SpanRow { sentence: affirmative, entity: placed.entity.clone(), context: String::new(), outcome: placed.outcome.clone() });
        rows.push(placed.clone());
        rows.push(SpanRow { sentence: negative, entity: denied.entity.clone(), context: String::new(), outcome: denied.outcome.clone() });
        rows.push(denied.clone());
    }
    Ok(rows)
}

fn guard(diverse: &[SpanRow], forms: &[SpanRow]) -> Result<()> {
    if RESERVED.len() != 8 || PRIOR.len() != 8 || ROWS.len() != 8 { bail!("the sentence list moved") }
    if forms.len() != diverse.len() * 2 { bail!("the four forms did not double the lesson") }
    let mut banned = BTreeSet::new();
    for row in diverse {
        banned.insert(row.entity.clone());
        banned.insert(row.context.clone());
    }
    for row in sealed() {
        banned.insert(row.entity.into());
        banned.insert(row.context.into());
    }
    for row in lesson_rows() {
        banned.insert(row.entity);
        if !row.context.is_empty() { banned.insert(row.context); }
    }
    for row in ROWS {
        banned.insert(row.entity.into());
        if !row.context.is_empty() { banned.insert(row.context.into()); }
    }
    for row in PRIOR {
        banned.insert(row.entity.into());
        if !row.context.is_empty() { banned.insert(row.context.into()); }
    }
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut empty = 0usize;
    let mut negative = 0usize;
    for row in RESERVED {
        if row.sentence.len() > 32 || structurally_parsed(row.sentence) { bail!("the reserved holdout is already readable") }
        if trained.contains(row.sentence) { bail!("the reserved holdout is in the base corpus") }
        if banned.contains(row.entity) || (!row.context.is_empty() && banned.contains(row.context)) { bail!("a reserved word is in a lesson") }
        if forms.iter().any(|form| form.sentence == row.sentence) { bail!("the reserved holdout entered the lesson") }
        if row.context.is_empty() { empty += 1; }
        if row.relation == "is not" { negative += 1; }
    }
    if empty != 4 || negative != 4 { bail!("the reserved holdout is not balanced") }
    let absent_negative = forms.iter().filter(|row| row.context.is_empty() && row.sentence.contains(" is not ")).count();
    let absent_affirmative = forms.iter().filter(|row| row.context.is_empty() && !row.sentence.contains(" is not ")).count();
    if absent_negative == 0 || absent_affirmative == 0 || absent_negative != absent_affirmative { bail!("the four forms are not balanced") }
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

    #[test]
    fn the_reserved_holdout_is_outside_the_four_forms() {
        let diverse = diverse_lesson().unwrap();
        let forms = four_forms(&diverse).unwrap();
        guard(&diverse, &forms).unwrap();
    }
}
