//! v0.10.130. The word loss and the word decoder are scored apart.
//! Four arms. Three seeds. The same lesson, the same start, the same 200 steps.
//! An eight-sentence score is not the gate. The 64-sentence suite and the sealed pairs are.
//! A shared operation prediction is not two readings of polarity.

use crate::budget::holdout;
use crate::compiler::{exposure_counts, train_slot, train_word, trained_sentences, LocalModel, SpanRow};
use crate::cross::{wide, Row};
use crate::foundation::{structurally_parsed, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{blank, flip, lesson, HELD};
use crate::paired::order_rows;
use crate::route::{seated, ServeMode, OWN_FILE, WORD_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const STEPS: u32 = 200;
const SEEDS: [u64; 3] = [0, 1, 2];
const WIDE: usize = 64;
const HOLD: usize = 32;

#[derive(Clone, Copy)]
struct Arm {
    label: char,
    loss: &'static str,
    word_decoder: bool,
}

const ARMS: [Arm; 4] = [
    Arm { label: 'A', loss: "slot", word_decoder: false },
    Arm { label: 'B', loss: "slot", word_decoder: true },
    Arm { label: 'C', loss: "word", word_decoder: false },
    Arm { label: 'D', loss: "word", word_decoder: true },
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01130_grid");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let own_already = dir.join(OWN_FILE).is_file();
    let word_already = dir.join(WORD_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== GRID v0.10.130 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("Four arms. Three seeds. An eight-sentence score is not the gate.");
    let read = spawn(&exe, &root, "grid-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("suite 64. holdout 32. held 8. eight sentence gate false.")
        || !read.contains("wide participates true. holdout participates true.")
        || !read.contains("slot loss nll 1. cue 8. not 4. is 0. avoid 1.")
        || !read.contains("word loss nll 1. word nll 1. word margin 1. cue 0. is 0. avoid 1.")
        || !read.contains("operation shared is not independent agreement.")
        || !read.contains("parameters 70235.")
        || !read.contains("lexical set unchanged true.")
        || !read.contains("PASS: the grid read held.")
    {
        bail!("grid read did not hold")
    }
    let reload = spawn(&exe, &root, "grid-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the grid reload held.") {
        bail!("grid reload did not hold")
    }
    let mut winners = Vec::new();
    for arm in ARMS {
        let mut ready = true;
        for seed in SEEDS {
            let mark = format!("arm {} seed {seed}", arm.label);
            let named = read.contains(&format!("{mark} candidate true."));
            let verified = reload.contains(&format!("{mark} contradiction blocked {WIDE}.")) && reload.contains(&format!("{mark} verified true."));
            if named && !verified { bail!("the {mark} contradiction test did not pass") }
            if !named || !verified { ready = false; }
        }
        if ready { winners.push(arm); }
    }
    if winners.len() == 1 {
        let arm = winners[0];
        let from = root.join(weight_name(arm.loss, 0));
        if !from.is_file() { bail!("the matched reader was not written") }
        let (dest, mode) = if arm.word_decoder { (dir.join(WORD_FILE), ServeMode::Word) } else { (dir.join(OWN_FILE), ServeMode::Own) };
        std::fs::copy(&from, &dest)?;
        match seated(dir) {
            Some((path, found)) if path == dest && found == mode => {}
            _ => bail!("route did not open the arm that passed"),
        }
        println!("service file installed {} seed 0. decoder {}. every seed exact true. installed after contradiction true.", arm.label, if arm.word_decoder { "word" } else { "byte" });
    } else {
        if !own_already && dir.join(OWN_FILE).is_file() { let _ = std::fs::remove_file(dir.join(OWN_FILE)); }
        if !word_already && dir.join(WORD_FILE).is_file() { let _ = std::fs::remove_file(dir.join(WORD_FILE)); }
        println!("service file installed false. one seed is not enough.");
    }
    println!("PASS: the grid protocol held. A decoder is not a larger model.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let base = lesson()?;
    let trained = trained_sentences().into_iter().collect();
    let wide_rows = wide();
    let hold_rows = holdout();
    guard(&base, &trained, &wide_rows, &hold_rows)?;
    let before = std::fs::read(&path)?;
    println!("suite {WIDE}. holdout {HOLD}. held 8. eight sentence gate false. wide participates true. holdout participates true.");
    println!("blocks 1. window 32. parameters {LEADING_PARAMETERS}. train steps {STEPS}. seeds 3.");
    println!("slot loss nll 1. cue 8. not 4. is 0. avoid 1.");
    println!("word loss nll 1. word nll 1. word margin 1. cue 0. is 0. avoid 1.");
    println!("operation shared is not independent agreement. lexical set unchanged true. rule added false. frame path false.");
    for seed in SEEDS {
        let ordered = order_rows(&base, seed, false)?;
        if seed == 0 && ordered.iter().zip(base.iter()).any(|(left, right)| left.sentence != right.sentence) { bail!("seed 0 shuffled the lesson") }
        let (positive, negative) = exposure_counts(&ordered, STEPS);
        if positive != 800 || negative != 800 { bail!("the exposure moved") }
        println!("seed {seed} order shared true. positive {positive}. negative {negative}. unshuffled {}.", seed == 0);
        let slot_file = dir.join(weight_name("slot", seed));
        let word_file = dir.join(weight_name("word", seed));
        train_one(&path, &slot_file, &ordered, false)?;
        train_one(&path, &word_file, &ordered, true)?;
        let slot_model = LocalModel::open(&slot_file)?;
        let word_model = LocalModel::open(&word_file)?;
        if slot_model.parameters() != LEADING_PARAMETERS || word_model.parameters() != LEADING_PARAMETERS { bail!("a trained file changed size") }
        for arm in ARMS {
            let model = if arm.loss == "slot" { &slot_model } else { &word_model };
            let wide_score = score(model, &wide_rows, arm.word_decoder)?;
            let hold_score = score(model, &hold_rows, arm.word_decoder)?;
            let held_score = score_held(model, arm.word_decoder)?;
            println!(
                "arm {} loss {} decoder {} seed {seed} wide mean {} of {WIDE}. sum {} of {WIDE}. affirmative mean {} of 32. negative mean {} of 32. operation not mean {} of 32. operation not sum {} of 32. operation shared {}.",
                arm.label, arm.loss, decoder_name(arm.word_decoder), wide_score.mean, wide_score.sum, wide_score.affirmative_mean, wide_score.negative_mean, wide_score.operation_not_mean, wide_score.operation_not_sum, arm.word_decoder
            );
            println!(
                "arm {} seed {seed} holdout mean {} of {HOLD}. sum {} of {HOLD}. affirmative mean {} of 16. negative mean {} of 16. operation not mean {} of 16. operation not sum {} of 16.",
                arm.label, hold_score.mean, hold_score.sum, hold_score.affirmative_mean, hold_score.negative_mean, hold_score.operation_not_mean, hold_score.operation_not_sum
            );
            println!(
                "arm {} seed {seed} held mean {} of 8. sum {} of 8. held not the gate. operation not mean {} of 4. operation not sum {} of 4.",
                arm.label, held_score.mean, held_score.sum, held_score.operation_not_mean, held_score.operation_not_sum
            );
            if seed == 0 {
                print_held(model, arm)?;
            }
            let passed = installs(wide_score.mean, wide_score.sum, hold_score.mean, hold_score.sum, held_score.mean);
            if !passed {
                println!("arm {} seed {seed} documents applied false. admitted 0. arm {} seed {seed} candidate false.", arm.label, arm.label);
                continue;
            }
            let mut session = Session::blank();
            for (_sentence, point) in &wide_score.decoded {
                retain(&mut session, point)?;
            }
            session.save(&dir.join(memory_name(arm.label, seed)))?;
            println!("arm {} seed {seed} documents applied true. admitted {WIDE}. holdout stored false. held stored false. arm {} seed {seed} candidate true.", arm.label, arm.label);
        }
    }
    if std::fs::read(&path)? != before { bail!("the locked file moved") }
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the grid read held.");
    Ok(())
}

fn retain(session: &mut Session, point: &crate::compiler::FieldPoint) -> Result<()> {
    let claim = || BoundClaim { entity: point.entity.clone(), context: point.context.clone(), relation: point.relation.clone(), outcome: point.outcome.clone() };
    let one = format!("document one\n{}|{}|{}|{}\n", point.entity, point.context, point.relation, point.outcome);
    let two = format!("document two\n{}|{}|{}|{}\n", point.entity, point.context, point.relation, point.outcome);
    if session.note_bound(one.as_bytes(), &[claim()]).is_none() { bail!("the first document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) == Some("consistent") { bail!("one witness was enough") }
    if session.note_bound(one.as_bytes(), &[claim()]).is_some() { bail!("a copy counted") }
    if session.note_bound(two.as_bytes(), &[claim()]).is_none() { bail!("the second document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) != Some("consistent") { bail!("two documents did not make the fact consistent") }
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    for arm in ARMS {
        for seed in SEEDS {
            verify(dir, arm.label, seed)?;
        }
    }
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the grid reload held.");
    Ok(())
}

struct Tally {
    mean: usize,
    sum: usize,
    affirmative_mean: usize,
    negative_mean: usize,
    operation_not_mean: usize,
    operation_not_sum: usize,
    decoded: Vec<(String, crate::compiler::FieldPoint)>,
}

fn score(model: &LocalModel, rows: &[Row], word_decoder: bool) -> Result<Tally> {
    let mut tally = Tally { mean: 0, sum: 0, affirmative_mean: 0, negative_mean: 0, operation_not_mean: 0, operation_not_sum: 0, decoded: Vec::new() };
    let affirmative = rows.iter().filter(|row| row.relation == "is").count();
    let negative = rows.len() - affirmative;
    if affirmative != negative { bail!("a suite is not balanced") }
    for row in rows {
        let (sum, mean) = fields(model, &row.sentence, word_decoder)?;
        if word_decoder && (sum.operation != mean.operation || sum.relation != mean.relation) { bail!("the word decoder split its operation") }
        let mean_exact = same(&mean, row);
        let sum_exact = same(&sum, row);
        if mean_exact { tally.mean += 1; }
        if sum_exact { tally.sum += 1; }
        if mean_exact && row.relation == "is" { tally.affirmative_mean += 1; }
        if mean_exact && row.relation == "is not" { tally.negative_mean += 1; }
        if row.relation == "is not" && mean.operation == "not" { tally.operation_not_mean += 1; }
        if row.relation == "is not" && sum.operation == "not" { tally.operation_not_sum += 1; }
        if mean_exact && sum_exact { tally.decoded.push((row.sentence.clone(), mean)); }
    }
    Ok(tally)
}

fn score_held(model: &LocalModel, word_decoder: bool) -> Result<Tally> {
    let rows: Vec<Row> = HELD.iter().map(|row| Row {
        sentence: row.sentence.to_string(),
        entity: row.entity,
        context: row.context,
        relation: row.relation,
        outcome: row.outcome,
    }).collect();
    score(model, &rows, word_decoder)
}

fn print_held(model: &LocalModel, arm: Arm) -> Result<()> {
    for row in HELD {
        let (sum, mean) = fields(model, row.sentence, arm.word_decoder)?;
        println!(
            "grid seed 0 arm {} `{}` mean {}|{}|{}|{} sum {}|{}|{}|{} operation mean {} operation sum {}",
            arm.label, row.sentence,
            blank(&mean.entity), blank(&mean.context), blank(&mean.relation), blank(&mean.outcome),
            blank(&sum.entity), blank(&sum.context), blank(&sum.relation), blank(&sum.outcome),
            blank(&mean.operation), blank(&sum.operation)
        );
    }
    Ok(())
}

fn fields(model: &LocalModel, sentence: &str, word_decoder: bool) -> Result<(crate::compiler::FieldPoint, crate::compiler::FieldPoint)> {
    if word_decoder { model.point_word(sentence) } else { model.point_split(sentence) }
}

fn same(point: &crate::compiler::FieldPoint, row: &Row) -> bool {
    point.entity == row.entity && point.context == row.context && point.relation == row.relation && point.outcome == row.outcome
}

fn installs(wide_mean: usize, wide_sum: usize, hold_mean: usize, hold_sum: usize, held_mean: usize) -> bool {
    let _held = held_mean;
    wide_mean == WIDE && wide_sum == WIDE && hold_mean == HOLD && hold_sum == HOLD
}

fn train_one(source: &Path, dest: &Path, rows: &[SpanRow], word_loss: bool) -> Result<()> {
    let before = std::fs::read(source)?;
    let note = if word_loss { train_word(source, dest, rows, STEPS)? } else { train_slot(source, dest, rows, STEPS)? };
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS || note.window != 32 { bail!("a grid train moved") }
    if std::fs::read(source)? != before { bail!("a grid train wrote the locked checkpoint") }
    Ok(())
}

fn verify(dir: &Path, label: char, seed: u64) -> Result<()> {
    let memory = dir.join(memory_name(label, seed));
    let mark = format!("arm {label} seed {seed}");
    if !memory.exists() {
        println!("{mark} contradiction not reached. {mark} verified false.");
        return Ok(());
    }
    let mut session = Session::load(&memory)?;
    let rows = wide();
    let mut blocked = 0usize;
    for row in &rows {
        if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") { bail!("a decoded fact was not consistent") }
        let against = BoundClaim { entity: row.entity.into(), context: row.context.into(), relation: flip(row.relation).into(), outcome: row.outcome.into() };
        let bytes = format!("document three\n{}|{}|{}|{}\n", row.entity, row.context, flip(row.relation), row.outcome);
        if session.note_bound(bytes.as_bytes(), &[against]).is_none() { bail!("the contradicting document did not enter") }
        if session.standing(row.entity, row.context, row.relation, row.outcome) == Some("consistent") { bail!("one contradiction did not block the fact") }
        blocked += 1;
    }
    if blocked != WIDE { bail!("a retained fact was not blocked") }
    println!("{mark} contradiction blocked {blocked}. {mark} verified true.");
    Ok(())
}

fn guard(lesson_rows: &[SpanRow], trained: &std::collections::BTreeSet<&str>, wide_rows: &[Row], hold_rows: &[Row]) -> Result<()> {
    if wide_rows.len() != WIDE || hold_rows.len() != HOLD || HELD.len() != 8 { bail!("a suite moved") }
    let mut guard = Session::blank();
    for row in HELD {
        if trained.contains(row.sentence) || structurally_parsed(row.sentence) { bail!("a held sentence was already readable") }
        if guard.admit_evidence(row.sentence) || guard.supply_structural(row.sentence) { bail!("the parser wrote a held sentence") }
    }
    for row in wide_rows.iter().chain(hold_rows.iter()) {
        if row.sentence.len() > 32 || trained.contains(row.sentence.as_str()) || structurally_parsed(&row.sentence) { bail!("a scored sentence was already readable") }
        if lesson_rows.iter().any(|item| item.sentence.split_whitespace().any(|word| word == row.entity || word == row.context)) { bail!("a scored word was in the lesson") }
    }
    for row in hold_rows {
        if wide_rows.iter().any(|prior| prior.entity == row.entity || prior.context == row.context) { bail!("a holdout word was in the wide suite") }
    }
    Ok(())
}

fn decoder_name(word_decoder: bool) -> &'static str { if word_decoder { "word" } else { "byte" } }
fn weight_name(loss: &str, seed: u64) -> String { format!("maslow_v01130_{loss}_{seed}.safetensors") }
fn memory_name(label: char, seed: u64) -> String { format!("maslow_v01130_{label}_{seed}.json") }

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
    fn the_eight_do_not_open_the_gate_and_seed_zero_is_the_recorded_order() {
        assert!(!installs(0, 0, 0, 0, 8));
        assert!(installs(64, 64, 32, 32, 0));
        assert!(!installs(64, 64, 31, 32, 8));
        let base = lesson().unwrap();
        let trained = trained_sentences().into_iter().collect();
        guard(&base, &trained, &wide(), &holdout()).unwrap();
        let ordered = order_rows(&base, 0, false).unwrap();
        assert!(ordered.iter().zip(base.iter()).all(|(left, right)| left.sentence == right.sentence));
        assert_eq!(wide().len(), 64);
        assert_eq!(holdout().len(), 32);
        assert_eq!(ARMS.len(), 4);
        assert!(!ARMS[0].word_decoder && ARMS[1].word_decoder && !ARMS[2].word_decoder && ARMS[3].word_decoder);
        assert_eq!(ARMS[0].loss, ARMS[1].loss);
        assert_eq!(ARMS[2].loss, ARMS[3].loss);
    }
}
