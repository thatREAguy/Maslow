//! v0.10.127. Two losses crossed with two orders, on one 64-sentence suite.
//! No new loss term is added. An eight-sentence score is not the gate.
//! One seed is not installed.

use crate::ablate::FRESH;
use crate::compiler::{exposure_counts, trained_sentences, FieldPoint, LocalModel};
use crate::even::UNTOUCHED;
use crate::foundation::{structurally_parsed, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{blank, flip, lesson, HELD};
use crate::paired::{order_rows, pairs_intact, ILLUSTRATIVE, RESERVED};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const STEPS: u32 = 200;
const SEEDS: [u64; 3] = [0, 1, 2];
const WIDE: usize = 64;
const OUTCOMES: [&str; 7] = ["gray", "green", "white", "dark", "blue", "black", "yellow"];
const ENTITIES: [&str; WIDE] = [
    "auk", "bat", "cod", "eel", "fox", "jay", "kit", "owl",
    "ram", "sow", "yak", "asp", "bass", "colt", "crab", "deer",
    "frog", "goat", "gull", "hawk", "ibis", "joey", "kiwi", "lamb",
    "mare", "mule", "orca", "pony", "rook", "seal", "stag", "swan",
    "wasp", "wolf", "zebu", "boar", "bull", "calf", "duck", "emu",
    "gnu", "hog", "koi", "pug", "rat", "tit", "ewe", "cub",
    "daw", "gar", "ray", "char", "chub", "bream", "perch", "tench",
    "ling", "hake", "goby", "smelt", "skua", "sprat", "rudd", "dory",
];
const PLACES: [&str; WIDE] = [
    "bank", "bend", "berg", "byre", "camp", "cape", "cave", "cliff",
    "croft", "dale", "dell", "dike", "down", "eyot", "flat", "gate",
    "gorge", "heath", "hill", "holm", "inch", "isle", "knap", "knoll",
    "lake", "lane", "linn", "loch", "mead", "nook", "peak", "pool",
    "port", "rill", "road", "rock", "spit", "tor", "wadi", "well",
    "wold", "yard", "brink", "brook", "creek", "ditch", "drift", "field",
    "grove", "hedge", "inlet", "ledge", "mound", "patch", "plain", "point",
    "reach", "shelf", "slope", "swamp", "track", "verge", "copse", "glade",
];

#[derive(Clone, Copy)]
struct Cell { label: char, loss: &'static str, paired: bool, order: &'static str }

const CELLS: [Cell; 4] = [
    Cell { label: 'A', loss: "slot", paired: false, order: "existing" },
    Cell { label: 'B', loss: "even", paired: false, order: "existing" },
    Cell { label: 'C', loss: "slot", paired: true, order: "paired" },
    Cell { label: 'D', loss: "even", paired: true, order: "paired" },
];

pub(crate) struct Row {
    pub(crate) sentence: String,
    pub(crate) entity: &'static str,
    pub(crate) context: &'static str,
    pub(crate) relation: &'static str,
    pub(crate) outcome: &'static str,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01127_cross");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let already = dir.join(OWN_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== CROSS v0.10.127 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("Four cells. Three seeds. The suite has 64 sentences. An eight-sentence score is not the gate.");
    let read = spawn(&exe, &root, "cross-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("suite 64. affirmative 32. negative 32.")
        || !read.contains("slot loss nll 1. cue 8. not 4. is 0. avoid 1.")
        || !read.contains("even loss nll 1. cue 8. not 2. is 2. avoid 1.")
        || !read.contains("eight sentence gate false.")
        || !read.contains("parameters 70235.")
        || !read.contains("PASS: the cross read held.")
    {
        bail!("cross read did not hold")
    }
    let reload = spawn(&exe, &root, "cross-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the cross reload held.") { bail!("cross reload did not hold") }
    let mut ready = true;
    for seed in SEEDS {
        let mark = format!("cell D seed {seed}");
        let named = read.contains(&format!("{mark} candidate true."));
        let verified = reload.contains(&format!("{mark} contradiction blocked {WIDE}.")) && reload.contains(&format!("{mark} verified true.")) && reload.contains(&format!("{mark} reconstruction forwards 0."));
        if named && !verified { bail!("the {mark} contradiction test did not pass") }
        if !named || !verified { ready = false; }
    }
    if ready {
        std::fs::copy(root.join(weight_name('D', 0)), dir.join(OWN_FILE))?;
        match seated(dir) {
            Some((path, ServeMode::Own)) if path == dir.join(OWN_FILE) => {}
            _ => bail!("the service file was not the reader that passed"),
        }
        if !identity(dir, &root.join(trace_name('D', 0)))? {
            let _ = std::fs::remove_file(dir.join(OWN_FILE));
            bail!("the service file did not match the decoded trace");
        }
        println!("service file installed D seed 0. every seed exact true. installed after contradiction true. service check direct decode true.");
    } else {
        if !already && dir.join(OWN_FILE).is_file() { let _ = std::fs::remove_file(dir.join(OWN_FILE)); }
        println!("service file installed false. one seed is not enough.");
    }
    println!("PASS: the cross protocol held. A crossing is not a larger model.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let base = lesson()?;
    let trained = trained_sentences().into_iter().collect();
    let rows = wide();
    guard(&base, &trained, &rows)?;
    let before = std::fs::read(&path)?;
    println!("suite {WIDE}. affirmative 32. negative 32. eight sentence gate false. blocks 1. window 32. parameters {LEADING_PARAMETERS}. train steps {STEPS}. seeds 3.");
    println!("slot loss nll 1. cue 8. not 4. is 0. avoid 1.");
    println!("even loss nll 1. cue 8. not 2. is 2. avoid 1.");
    println!("inference rule added false. new loss term added false.");
    let mut scores = Vec::new();
    for seed in SEEDS {
        let existing = order_rows(&base, seed, false)?;
        let paired = order_rows(&base, seed, true)?;
        if seed == 0 && !existing.iter().zip(paired.iter()).all(|(left, right)| left.sentence == right.sentence) { bail!("seed 0 orders diverged") }
        for cell in CELLS {
            let ordered = if cell.paired { paired.clone() } else { existing.clone() };
            let (positive, negative) = exposure_counts(&ordered, STEPS);
            if positive != 800 || negative != 800 { bail!("the exposure moved") }
            println!("cell {} {} {} seed {seed} pairs intact {}. positive {positive}. negative {negative}.", cell.label, cell.loss, cell.order, pairs_intact(&ordered));
            let tally = run_cell(dir, &path, &ordered, cell, seed, &rows)?;
            scores.push((cell.label, seed, tally));
        }
    }
    agree(&scores, 'A', 'C')?;
    agree(&scores, 'B', 'D')?;
    if std::fs::read(&path)? != before { bail!("the locked file moved") }
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the cross read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    for cell in CELLS { for seed in SEEDS { verify(dir, cell.label, seed)?; } }
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the cross reload held.");
    Ok(())
}

struct Tally { mean: usize, sum: usize, positive: usize, negative: usize, copy_mean: usize, copy_sum: usize, decoded: Vec<(String, FieldPoint)> }

fn run_cell(dir: &Path, locked: &Path, lesson_rows: &[crate::compiler::SpanRow], cell: Cell, seed: u64, rows: &[Row]) -> Result<Tally> {
    let before = std::fs::read(locked)?;
    let dest = dir.join(weight_name(cell.label, seed));
    let note = if cell.loss == "even" {
        crate::compiler::train_even(locked, &dest, lesson_rows, STEPS)?
    } else {
        crate::compiler::train_slot(locked, &dest, lesson_rows, STEPS)?
    };
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS || note.window != 32 { bail!("the cell {} seed {seed} train moved", cell.label) }
    if std::fs::read(locked)? != before { bail!("the cell {} seed {seed} train wrote the locked checkpoint", cell.label) }
    let model = LocalModel::open(&dest)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the cell {} file changed size", cell.label) }
    let tally = score(&model, rows, cell, seed)?;
    println!("cell {} {} {} seed {seed} mean {} of {WIDE}. sum {} of {WIDE}. affirmative {} of 32. negative {} of 32. context copied entity mean {} of {WIDE}. sum {} of {WIDE}.", cell.label, cell.loss, cell.order, tally.mean, tally.sum, tally.positive, tally.negative, tally.copy_mean, tally.copy_sum);
    if tally.mean != WIDE || tally.sum != WIDE || tally.decoded.len() != WIDE {
        println!("cell {} seed {seed} documents applied false. admitted 0. cell {} seed {seed} candidate false.", cell.label, cell.label);
        return Ok(tally);
    }
    let mut session = Session::blank();
    let mut lines = Vec::new();
    for (sentence, point) in &tally.decoded {
        retain_decoded(&mut session, sentence, point)?;
        lines.push(format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome));
    }
    session.save(&dir.join(memory_name(cell.label, seed)))?;
    std::fs::write(dir.join(trace_name(cell.label, seed)), lines.join("\n"))?;
    println!("cell {} seed {seed} documents applied true. admitted {WIDE}. cell {} seed {seed} candidate true.", cell.label, cell.label);
    Ok(tally)
}

fn score(model: &LocalModel, rows: &[Row], cell: Cell, seed: u64) -> Result<Tally> {
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    let mut positive = 0usize;
    let mut negative = 0usize;
    let mut copy_mean = 0usize;
    let mut copy_sum = 0usize;
    let mut decoded = Vec::new();
    for row in rows {
        let ordered = model.point_order(&row.sentence)?;
        let mean_exact = ordered.mean.entity == row.entity && ordered.mean.context == row.context && ordered.mean.relation == row.relation && ordered.mean.outcome == row.outcome;
        let sum_exact = ordered.sum.entity == row.entity && ordered.sum.context == row.context && ordered.sum.relation == row.relation && ordered.sum.outcome == row.outcome;
        if mean_exact { mean_full += 1; }
        if sum_exact { sum_full += 1; }
        if mean_exact && sum_exact && row.relation == "is" { positive += 1; }
        if mean_exact && sum_exact && row.relation == "is not" { negative += 1; }
        if copied(&ordered.mean) { copy_mean += 1; }
        if copied(&ordered.sum) { copy_sum += 1; }
        if !(mean_exact && sum_exact) {
            println!(
                "cell {} {} {} seed {seed} miss `{}` mean {}|{}|{}|{} sum {}|{}|{}|{} operation sum {} {:.4} {} {:.4} outcome sum {} {:.4} {} {:.4}",
                cell.label, cell.loss, cell.order, row.sentence,
                blank(&ordered.mean.entity), blank(&ordered.mean.context), blank(&ordered.mean.relation), blank(&ordered.mean.outcome),
                blank(&ordered.sum.entity), blank(&ordered.sum.context), blank(&ordered.sum.relation), blank(&ordered.sum.outcome),
                rank(&ordered.operation_sum.winner), ordered.operation_sum.winner_score, rank(&ordered.operation_sum.runner), ordered.operation_sum.runner_score,
                rank(&ordered.outcome_sum.winner), ordered.outcome_sum.winner_score, rank(&ordered.outcome_sum.runner), ordered.outcome_sum.runner_score,
            );
        } else {
            decoded.push((row.sentence.clone(), ordered.mean));
        }
    }
    Ok(Tally { mean: mean_full, sum: sum_full, positive, negative, copy_mean, copy_sum, decoded })
}

fn agree(scores: &[(char, u64, Tally)], left: char, right: char) -> Result<()> {
    let pick = |label, seed| scores.iter().find(|item| item.0 == label && item.1 == seed);
    let Some((_, _, a)) = pick(left, 0) else { bail!("a seed 0 score was missing") };
    let Some((_, _, b)) = pick(right, 0) else { bail!("a seed 0 score was missing") };
    let same = a.mean == b.mean && a.sum == b.sum && a.positive == b.positive && a.negative == b.negative;
    println!("seed 0 {left} and {right} agree {same}. mean {} {}. sum {} {}.", a.mean, b.mean, a.sum, b.sum);
    Ok(())
}

fn verify(dir: &Path, label: char, seed: u64) -> Result<()> {
    let mark = format!("cell {label} seed {seed}");
    let trace = dir.join(trace_name(label, seed));
    if !trace.exists() { println!("{mark} contradiction not reached. {mark} verified false."); return Ok(()); }
    let mut session = Session::load(&dir.join(memory_name(label, seed)))?;
    let mut blocked = 0usize;
    for line in std::fs::read_to_string(&trace)?.lines() {
        let mut parts = line.split('|');
        let entity = parts.next().unwrap_or("");
        let context = parts.next().unwrap_or("");
        let relation = parts.next().unwrap_or("");
        let outcome = parts.next().unwrap_or("");
        if entity.is_empty() { continue; }
        if session.standing(entity, context, relation, outcome) != Some("consistent") { bail!("a decoded fact was not consistent") }
        let against = BoundClaim { entity: entity.into(), context: context.into(), relation: flip(relation).into(), outcome: outcome.into() };
        let bytes = format!("document three\n{entity}|{context}|{}|{outcome}\n", flip(relation));
        if session.note_bound(bytes.as_bytes(), &[against]).is_none() { bail!("the contradicting document did not enter") }
        if session.standing(entity, context, relation, outcome) == Some("consistent") { bail!("one contradiction did not block the decoded fact") }
        blocked += 1;
    }
    if blocked != WIDE { bail!("the decoded trace did not block {WIDE} facts") }
    println!("{mark} contradiction blocked {blocked}. {mark} verified true. {mark} reconstruction forwards 0.");
    Ok(())
}

fn identity(dir: &Path, trace: &Path) -> Result<bool> {
    let Some((path, ServeMode::Own)) = seated(dir) else { return Ok(false) };
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { return Ok(false) }
    let rows = wide();
    for line in std::fs::read_to_string(trace)?.lines() {
        let mut parts = line.split('|');
        let entity = parts.next().unwrap_or("");
        let context = parts.next().unwrap_or("");
        let relation = parts.next().unwrap_or("");
        let outcome = parts.next().unwrap_or("");
        let Some(row) = rows.iter().find(|row| row.entity == entity && row.context == context && row.relation == relation && row.outcome == outcome) else { return Ok(false) };
        let ordered = model.point_order(&row.sentence)?;
        if ordered.mean.entity != row.entity || ordered.mean.context != row.context || ordered.mean.relation != row.relation || ordered.mean.outcome != row.outcome { return Ok(false) }
        if ordered.sum.entity != row.entity || ordered.sum.context != row.context || ordered.sum.relation != row.relation || ordered.sum.outcome != row.outcome { return Ok(false) }
    }
    Ok(true)
}

fn retain_decoded(session: &mut Session, sentence: &str, point: &FieldPoint) -> Result<()> {
    let claim = || BoundClaim { entity: point.entity.clone(), context: point.context.clone(), relation: point.relation.clone(), outcome: point.outcome.clone() };
    let one = format!("document one\n{sentence}\n");
    let two = format!("document two\n{sentence}\n");
    if session.note_bound(one.as_bytes(), &[claim()]).is_none() { bail!("the first document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) == Some("consistent") { bail!("one witness was enough") }
    if session.note_bound(one.as_bytes(), &[claim()]).is_some() { bail!("a copy counted") }
    if session.note_bound(two.as_bytes(), &[claim()]).is_none() { bail!("the second document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) != Some("consistent") { bail!("two documents did not make the fact consistent") }
    Ok(())
}

pub(crate) fn wide() -> Vec<Row> {
    let mut rows = Vec::with_capacity(WIDE);
    for index in 0..WIDE {
        let entity = ENTITIES[index];
        let context = PLACES[index];
        let outcome = OUTCOMES[index % OUTCOMES.len()];
        let affirmative = index < WIDE / 2;
        let relation = if affirmative { "is" } else { "is not" };
        let sentence = if affirmative { format!("{entity} is {outcome} at {context}") } else { format!("{entity} is not {outcome} at {context}") };
        rows.push(Row { sentence, entity, context, relation, outcome });
    }
    rows
}

fn guard(lesson_rows: &[crate::compiler::SpanRow], trained: &std::collections::BTreeSet<&str>, rows: &[Row]) -> Result<()> {
    if rows.len() != WIDE { bail!("the suite moved") }
    if rows.iter().filter(|row| row.relation == "is").count() != WIDE / 2 { bail!("the suite is not balanced") }
    let mut seen_entity = std::collections::BTreeSet::new();
    let mut seen_place = std::collections::BTreeSet::new();
    let mut guard = Session::blank();
    let older = HELD.iter().map(|row| (row.entity, row.context)).chain(FRESH.iter().map(|row| (row.entity, row.context))).chain(RESERVED.iter().map(|row| (row.entity, row.context))).chain(UNTOUCHED.iter().map(|row| (row.entity, row.context)));
    let older: Vec<_> = older.collect();
    for row in rows {
        if row.sentence.len() > 32 { bail!("a sentence is over 32 bytes") }
        if !seen_entity.insert(row.entity) || !seen_place.insert(row.context) { bail!("a suite word repeated") }
        if trained.contains(row.sentence.as_str()) || structurally_parsed(&row.sentence) { bail!("a suite sentence was already readable") }
        if guard.admit_evidence(&row.sentence) || guard.supply_structural(&row.sentence) { bail!("the parser wrote a suite sentence") }
        if lesson_rows.iter().any(|item| item.sentence == row.sentence || item.sentence.split_whitespace().any(|word| word == row.entity || word == row.context)) { bail!("a suite word was in the lesson") }
        if older.iter().any(|(entity, context)| *entity == row.entity || *context == row.context) { bail!("a suite word was in an older set") }
        if ILLUSTRATIVE.iter().any(|word| *word == row.entity || *word == row.context) { bail!("an illustrative word was used") }
        for outcome in OUTCOMES { if outcome == row.entity || outcome == row.context { bail!("an outcome word was used as a noun") } }
    }
    for outcome in OUTCOMES {
        let positive = rows.iter().filter(|row| row.outcome == outcome && row.relation == "is").count();
        let negative = rows.iter().filter(|row| row.outcome == outcome && row.relation == "is not").count();
        if positive == 0 || negative == 0 { bail!("{outcome} is missing a polarity") }
    }
    Ok(())
}

fn copied(point: &FieldPoint) -> bool { !point.entity.is_empty() && point.entity == point.context }
fn weight_name(label: char, seed: u64) -> String { format!("maslow_v01127_{label}_{seed}.safetensors") }
fn memory_name(label: char, seed: u64) -> String { format!("maslow_v01127_{label}_{seed}.json") }
fn trace_name(label: char, seed: u64) -> String { format!("maslow_v01127_{label}_{seed}.txt") }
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
    fn the_suite_is_large_and_the_orders_match_at_seed_zero() {
        let base = lesson().expect("lesson");
        let rows = wide();
        guard(&base, &std::collections::BTreeSet::new(), &rows).expect("guard");
        let existing = order_rows(&base, 0, false).expect("existing");
        let paired = order_rows(&base, 0, true).expect("paired");
        assert!(existing.iter().zip(paired.iter()).all(|(left, right)| left.sentence == right.sentence));
        assert!(pairs_intact(&order_rows(&base, 1, true).expect("kept")));
        assert!(!pairs_intact(&order_rows(&base, 1, false).expect("broken")));
        let (positive, negative) = exposure_counts(&existing, STEPS);
        assert_eq!((positive, negative), (800, 800));
    }
}
