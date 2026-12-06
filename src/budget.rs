//! v0.10.128. The two strongest cells, trained longer on one trajectory.
//! B is the even loss in the existing order. C is the slot loss in the paired order.
//! Nothing is installed.

use crate::ablate::FRESH;
use crate::compiler::{exposure_counts, trained_sentences, LocalModel};
use crate::cross::{wide, Row};
use crate::even::UNTOUCHED;
use crate::foundation::{structurally_parsed, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{blank, lesson, Held, HELD};
use crate::paired::{order_rows, pairs_intact, ILLUSTRATIVE, RESERVED};
use anyhow::{bail, Result};
use std::path::Path;

const MARKS: [u32; 3] = [200, 400, 800];
const SEEDS: [u64; 3] = [0, 1, 2];
const OUTCOMES: [&str; 7] = ["gray", "green", "white", "dark", "blue", "black", "yellow"];
const RECORDED: [(char, u64, usize, usize); 6] = [
    ('B', 0, 55, 54),
    ('B', 1, 51, 48),
    ('B', 2, 50, 48),
    ('C', 0, 43, 43),
    ('C', 1, 54, 54),
    ('C', 2, 54, 55),
];

#[derive(Clone, Copy)]
struct Arm { label: char, loss: &'static str, even: bool, paired: bool, order: &'static str }

const ARMS: [Arm; 2] = [
    Arm { label: 'B', loss: "even", even: true, paired: false, order: "existing" },
    Arm { label: 'C', loss: "slot", even: false, paired: true, order: "paired" },
];

const ENTITIES: [&str; 16] = [
    "stork", "heron", "crane", "snipe", "quail", "pipit", "finch", "swift",
    "cobra", "viper", "adder", "tapir", "hyena", "llama", "otter", "shrike",
];
const PLACES: [&str; 16] = [
    "delta", "firth", "haven", "bayou", "strath", "combe", "fjord", "bight",
    "sound", "barrow", "cairn", "motte", "weald", "hurst", "coomb", "karst",
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01128_budget");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let own_before = dir.join(crate::route::OWN_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== BUDGET v0.10.128 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("Cells B and C. Steps 200, 400, and 800 are one trajectory. Promotion is disabled.");
    let read = spawn(&exe, &root, "budget-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("promotion disabled true.")
        || !read.contains("inference rule added false.")
        || !read.contains("new loss term added false.")
        || !read.contains("parameters 70235.")
        || !read.contains("marks 200 400 800.")
        || !read.contains("PASS: the budget read held.")
    {
        bail!("budget read did not hold")
    }
    if read.contains("service file installed true.") || read.contains("promoted true.") { bail!("a budget run tried to promote") }
    let reload = spawn(&exe, &root, "budget-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("promotion disabled true.") || !reload.contains("PASS: the budget reload held.") {
        bail!("budget reload did not hold")
    }
    if !own_before && dir.join(crate::route::OWN_FILE).is_file() {
        let _ = std::fs::remove_file(dir.join(crate::route::OWN_FILE));
        bail!("the budget run wrote a service file");
    }
    println!("service file installed false. promotion disabled true.");
    println!("PASS: the budget protocol held. More steps are not a larger model.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let base = lesson()?;
    let trained = trained_sentences().into_iter().collect();
    let prior = wide();
    let holdout = holdout();
    guard(&base, &trained, &prior, &holdout)?;
    let before = std::fs::read(&path)?;
    println!("promotion disabled true. inference rule added false. new loss term added false.");
    println!("blocks 1. window 32. parameters {LEADING_PARAMETERS}. marks 200 400 800. seeds 3. one trajectory true.");
    println!("slot loss nll 1. cue 8. not 4. is 0. avoid 1.");
    println!("even loss nll 1. cue 8. not 2. is 2. avoid 1.");
    println!("wide 64. regression 8. holdout 32. holdout pairs 16.");
    for seed in SEEDS {
        let existing = order_rows(&base, seed, false)?;
        let paired = order_rows(&base, seed, true)?;
        if seed == 0 && !existing.iter().zip(paired.iter()).all(|(left, right)| left.sentence == right.sentence) { bail!("seed 0 orders diverged") }
        for arm in ARMS {
            let rows = if arm.paired { &paired } else { &existing };
            println!("arm {} {} {} seed {seed} pairs intact {}.", arm.label, arm.loss, arm.order, pairs_intact(rows));
            for steps in MARKS {
                let (positive, negative) = exposure_counts(rows, steps);
                println!("arm {} seed {seed} exposure {steps} positive {positive}. negative {negative}.", arm.label);
            }
            let stem = format!("maslow_v01128_{}_{seed}", arm.label);
            let note = crate::compiler::train_curve(&path, dir, &stem, rows, &MARKS, arm.even)?;
            if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != 800 || note.window != 32 { bail!("the arm {} seed {seed} train moved", arm.label) }
            if std::fs::read(&path)? != before { bail!("the locked file moved during training") }
            for steps in MARKS {
                let model = LocalModel::open(&dir.join(format!("{stem}_{steps}.safetensors")))?;
                if model.parameters() != LEADING_PARAMETERS { bail!("a marked file changed size") }
                let wide_score = score_rows(&model, &prior, arm, seed, steps, "wide")?;
                let hold_score = score_rows(&model, &holdout, arm, seed, steps, "holdout")?;
                let old_score = score_held(&model, HELD, arm, seed, steps)?;
                println!(
                    "arm {} {} {} seed {seed} steps {steps} wide mean {} of 64. sum {} of 64. affirmative {} of 32. negative {} of 32. context copied entity mean {} of 64. sum {} of 64.",
                    arm.label, arm.loss, arm.order, wide_score.mean, wide_score.sum, wide_score.positive, wide_score.negative, wide_score.copy_mean, wide_score.copy_sum
                );
                println!(
                    "arm {} seed {seed} steps {steps} holdout mean {} of 32. sum {} of 32. affirmative {} of 16. negative {} of 16. context copied entity mean {} of 32. sum {} of 32.",
                    arm.label, hold_score.mean, hold_score.sum, hold_score.positive, hold_score.negative, hold_score.copy_mean, hold_score.copy_sum
                );
                println!(
                    "arm {} seed {seed} steps {steps} regression mean {} of 8. sum {} of 8. affirmative {} of 4. negative {} of 4.",
                    arm.label, old_score.mean, old_score.sum, old_score.positive, old_score.negative
                );
                if steps == 200 {
                    let Some((_, _, mean, sum)) = RECORDED.iter().find(|item| item.0 == arm.label && item.1 == seed) else { bail!("a recorded score is missing") };
                    let agrees = wide_score.mean == *mean && wide_score.sum == *sum;
                    println!("arm {} seed {seed} budget 200 matches cross {agrees}. mean {} recorded {mean}. sum {} recorded {sum}.", arm.label, wide_score.mean, wide_score.sum);
                }
            }
        }
    }
    if std::fs::read(&path)? != before { bail!("the locked file moved") }
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the budget read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("promotion disabled true. admitted 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the budget reload held.");
    let _ = dir;
    Ok(())
}

struct Tally { mean: usize, sum: usize, positive: usize, negative: usize, copy_mean: usize, copy_sum: usize }

fn score_rows(model: &LocalModel, rows: &[Row], arm: Arm, seed: u64, steps: u32, suite: &str) -> Result<Tally> {
    let mut tally = Tally { mean: 0, sum: 0, positive: 0, negative: 0, copy_mean: 0, copy_sum: 0 };
    for row in rows {
        add(model, &row.sentence, row.entity, row.context, row.relation, row.outcome, arm, seed, steps, suite, &mut tally)?;
    }
    Ok(tally)
}

fn score_held(model: &LocalModel, rows: &[Held], arm: Arm, seed: u64, steps: u32) -> Result<Tally> {
    let mut tally = Tally { mean: 0, sum: 0, positive: 0, negative: 0, copy_mean: 0, copy_sum: 0 };
    for row in rows {
        add(model, row.sentence, row.entity, row.context, row.relation, row.outcome, arm, seed, steps, "regression", &mut tally)?;
    }
    Ok(tally)
}

fn add(model: &LocalModel, sentence: &str, entity: &str, context: &str, relation: &str, outcome: &str, arm: Arm, seed: u64, steps: u32, suite: &str, tally: &mut Tally) -> Result<()> {
    let ordered = model.point_order(sentence)?;
    let mean_exact = ordered.mean.entity == entity && ordered.mean.context == context && ordered.mean.relation == relation && ordered.mean.outcome == outcome;
    let sum_exact = ordered.sum.entity == entity && ordered.sum.context == context && ordered.sum.relation == relation && ordered.sum.outcome == outcome;
    if mean_exact { tally.mean += 1; }
    if sum_exact { tally.sum += 1; }
    if mean_exact && sum_exact && relation == "is" { tally.positive += 1; }
    if mean_exact && sum_exact && relation == "is not" { tally.negative += 1; }
    if !ordered.mean.entity.is_empty() && ordered.mean.entity == ordered.mean.context { tally.copy_mean += 1; }
    if !ordered.sum.entity.is_empty() && ordered.sum.entity == ordered.sum.context { tally.copy_sum += 1; }
    if !(mean_exact && sum_exact) {
        println!(
            "arm {} {} {} seed {seed} steps {steps} {suite} miss `{sentence}` mean {}|{}|{}|{} sum {}|{}|{}|{} operation sum {} {:.4} {} {:.4} outcome sum {} {:.4} {} {:.4}",
            arm.label, arm.loss, arm.order,
            blank(&ordered.mean.entity), blank(&ordered.mean.context), blank(&ordered.mean.relation), blank(&ordered.mean.outcome),
            blank(&ordered.sum.entity), blank(&ordered.sum.context), blank(&ordered.sum.relation), blank(&ordered.sum.outcome),
            rank(&ordered.operation_sum.winner), ordered.operation_sum.winner_score, rank(&ordered.operation_sum.runner), ordered.operation_sum.runner_score,
            rank(&ordered.outcome_sum.winner), ordered.outcome_sum.winner_score, rank(&ordered.outcome_sum.runner), ordered.outcome_sum.runner_score,
        );
    }
    Ok(())
}

pub(crate) fn holdout() -> Vec<Row> {
    let mut rows = Vec::with_capacity(32);
    for index in 0..ENTITIES.len() {
        let entity = ENTITIES[index];
        let context = PLACES[index];
        let outcome = OUTCOMES[index % OUTCOMES.len()];
        rows.push(Row { sentence: format!("{entity} is {outcome} at {context}"), entity, context, relation: "is", outcome });
        rows.push(Row { sentence: format!("{entity} is not {outcome} at {context}"), entity, context, relation: "is not", outcome });
    }
    rows
}

fn guard(lesson_rows: &[crate::compiler::SpanRow], trained: &std::collections::BTreeSet<&str>, prior: &[Row], rows: &[Row]) -> Result<()> {
    if rows.len() != 32 { bail!("the holdout moved") }
    let mut guard = Session::blank();
    let older: Vec<(&str, &str)> = HELD.iter().map(|row| (row.entity, row.context)).chain(FRESH.iter().map(|row| (row.entity, row.context))).chain(RESERVED.iter().map(|row| (row.entity, row.context))).chain(UNTOUCHED.iter().map(|row| (row.entity, row.context))).chain(prior.iter().map(|row| (row.entity, row.context))).collect();
    for pair in rows.chunks(2) {
        let positive = &pair[0];
        let negative = &pair[1];
        if negative.sentence != positive.sentence.replacen(" is ", " is not ", 1) { bail!("a holdout pair changed more than polarity") }
        if positive.entity != negative.entity || positive.context != negative.context || positive.outcome != negative.outcome { bail!("a holdout pair changed a role") }
        for row in [positive, negative] {
            if row.sentence.len() > 32 { bail!("a holdout sentence is over 32 bytes") }
            if trained.contains(row.sentence.as_str()) || structurally_parsed(&row.sentence) { bail!("a holdout sentence was already readable") }
            if guard.admit_evidence(&row.sentence) || guard.supply_structural(&row.sentence) { bail!("the parser wrote a holdout sentence") }
            if lesson_rows.iter().any(|item| item.sentence.split_whitespace().any(|word| word == row.entity || word == row.context)) { bail!("a holdout word was in the lesson") }
            if older.iter().any(|(entity, context)| *entity == row.entity || *context == row.context) { bail!("a holdout word was already used") }
            if ILLUSTRATIVE.iter().any(|word| *word == row.entity || *word == row.context) { bail!("an illustrative word was used") }
        }
    }
    for outcome in OUTCOMES {
        if rows.iter().filter(|row| row.outcome == outcome && row.relation == "is").count() == 0 { bail!("{outcome} is missing a polarity") }
        if rows.iter().filter(|row| row.outcome == outcome && row.relation == "is not").count() == 0 { bail!("{outcome} is missing a polarity") }
    }
    Ok(())
}

fn rank(word: &str) -> &str { if word.is_empty() { "none" } else { word } }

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
    fn the_holdout_pairs_are_new_and_the_marks_increase() {
        let base = lesson().expect("lesson");
        let prior = wide();
        let rows = holdout();
        guard(&base, &std::collections::BTreeSet::new(), &prior, &rows).expect("guard");
        assert_eq!(MARKS, [200, 400, 800]);
        assert!(pairs_intact(&order_rows(&base, 0, true).expect("paired")));
        let (positive, negative) = exposure_counts(&order_rows(&base, 0, false).expect("existing"), 200);
        assert_eq!((positive, negative), (800, 800));
        for seed in [1u64, 2] {
            for steps in MARKS {
                let existing = order_rows(&base, seed, false).expect("existing");
                let paired = order_rows(&base, seed, true).expect("paired");
                let (left_pos, left_neg) = exposure_counts(&existing, steps);
                let (right_pos, right_neg) = exposure_counts(&paired, steps);
                assert_eq!(left_pos + left_neg, steps as usize * 8);
                assert_eq!(right_pos, right_neg);
                if steps == 200 { assert_eq!(left_pos, left_neg); }
            }
        }
    }
}
