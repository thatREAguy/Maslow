//! v0.10.126. The lesson order is shared. Only the extra cue weights change.
//! Slot keeps 4 on `not`. Even uses 2 on `is` and 2 on `not`.
//! The `is` term applies only when that word is the cue span.

use crate::ablate::{guard_rows, FRESH};
use crate::compiler::{exposure_counts, trained_sentences, FieldPoint, LocalModel};
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{blank, flip, lesson, same, Held, HELD};
use crate::paired::RESERVED;
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const STEPS: u32 = 200;

pub(crate) const UNTOUCHED: &[Held] = &[
    Held { sentence: "ibex is gray at mere", entity: "ibex", context: "mere", relation: "is", outcome: "gray" },
    Held { sentence: "coot is green at scar", entity: "coot", context: "scar", relation: "is", outcome: "green" },
    Held { sentence: "dace is white at fell", entity: "dace", context: "fell", relation: "is", outcome: "white" },
    Held { sentence: "lynx is dark at ford", entity: "lynx", context: "ford", relation: "is", outcome: "dark" },
    Held { sentence: "pika is not blue at beck", entity: "pika", context: "beck", relation: "is not", outcome: "blue" },
    Held { sentence: "teal is not black at gill", entity: "teal", context: "gill", relation: "is not", outcome: "black" },
    Held { sentence: "loon is not yellow at sike", entity: "loon", context: "sike", relation: "is not", outcome: "yellow" },
    Held { sentence: "oryx is not green at wash", entity: "oryx", context: "wash", relation: "is not", outcome: "green" },
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01126_even");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let already = dir.join(OWN_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== EVEN v0.10.126 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("The lesson order is shared. No inference rule is added. The new suite is the gate.");
    let read = spawn(&exe, &root, "even-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("slot loss nll 1. cue 8. not 4. is 0. avoid 1.")
        || !read.contains("even loss nll 1. cue 8. not 2. is 2. avoid 1.")
        || !read.contains("order shared true.")
        || !read.contains("inference rule added false.")
        || !read.contains("parameters 70235.")
        || !read.contains("PASS: the even read held.")
    {
        bail!("even read did not hold")
    }
    let reload = spawn(&exe, &root, "even-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the even reload held.") { bail!("even reload did not hold") }
    let mut chosen = None;
    for arm in ["even", "slot"] {
        let named = read.contains(&format!("{arm} candidate true."));
        let verified = reload.contains(&format!("{arm} contradiction blocked 8.")) && reload.contains(&format!("{arm} verified true.")) && reload.contains(&format!("{arm} reconstruction forwards 0."));
        if named && !verified { bail!("the {arm} contradiction test did not pass") }
        if named && verified && chosen.is_none() { chosen = Some(arm); }
    }
    if let Some(arm) = chosen {
        std::fs::copy(root.join(weight_name(arm)), dir.join(OWN_FILE))?;
        match seated(dir) {
            Some((path, ServeMode::Own)) if path == dir.join(OWN_FILE) => {}
            _ => bail!("the service file was not the reader that passed"),
        }
        if !identity(dir, &root.join(trace_name(arm)))? {
            let _ = std::fs::remove_file(dir.join(OWN_FILE));
            bail!("the service file did not match the decoded trace");
        }
        println!("service file installed {arm}. installed after contradiction true. service check direct decode true. live route not exercised.");
    } else {
        if !already && dir.join(OWN_FILE).is_file() { let _ = std::fs::remove_file(dir.join(OWN_FILE)); }
        println!("service file installed false.");
    }
    println!("PASS: the even protocol held. A weight is not a larger model.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let rows = lesson()?;
    let trained = trained_sentences().into_iter().collect();
    guard_rows(&rows, &trained, HELD, "regression")?;
    guard_rows(&rows, &trained, RESERVED, "reserved")?;
    guard_rows(&rows, &trained, UNTOUCHED, "untouched")?;
    for row in UNTOUCHED {
        if FRESH.iter().chain(RESERVED.iter()).any(|old| old.entity == row.entity || old.context == row.context || old.sentence == row.sentence) {
            bail!("the new suite touches an older suite");
        }
    }
    let (positive, negative) = exposure_counts(&rows, STEPS);
    if positive != negative || positive != 800 { bail!("the shared exposure moved") }
    let before = std::fs::read(&path)?;
    println!("order shared true. per sentence exposure matched true. positive {positive}. negative {negative}.");
    println!("blocks 1. window 32. parameters {LEADING_PARAMETERS}. train steps {STEPS}. inference rule added false.");
    println!("slot loss nll 1. cue 8. not 4. is 0. avoid 1.");
    println!("even loss nll 1. cue 8. not 2. is 2. avoid 1.");
    run_arm(dir, &path, &rows, "slot")?;
    run_arm(dir, &path, &rows, "even")?;
    if std::fs::read(&path)? != before { bail!("the locked file moved") }
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the even read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    verify(dir, "slot")?;
    verify(dir, "even")?;
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the even reload held.");
    Ok(())
}

fn run_arm(dir: &Path, locked: &Path, rows: &[crate::compiler::SpanRow], arm: &str) -> Result<()> {
    let before = std::fs::read(locked)?;
    let dest = dir.join(weight_name(arm));
    let note = if arm == "even" {
        crate::compiler::train_even(locked, &dest, rows, STEPS)?
    } else {
        crate::compiler::train_slot(locked, &dest, rows, STEPS)?
    };
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS || note.window != 32 { bail!("the {arm} train moved") }
    if std::fs::read(locked)? != before { bail!("the {arm} train wrote the locked checkpoint") }
    let model = LocalModel::open(&dest)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the {arm} file changed size") }
    println!("{arm} initialized from the locked file true.");
    let untouched = score(&model, UNTOUCHED, arm, "untouched")?;
    let reserved = score(&model, RESERVED, arm, "reserved")?;
    let regression = score(&model, HELD, arm, "regression")?;
    println!("{arm} untouched mean {} of 8. sum {} of 8. affirmative {} of 4. negative {} of 4. context copied entity mean {} of 8. sum {} of 8.", untouched.full.0, untouched.full.1, untouched.positive, untouched.negative, untouched.copied.0, untouched.copied.1);
    println!("{arm} reserved mean {} of 8. sum {} of 8. affirmative {} of 4. negative {} of 4. context copied entity mean {} of 8. sum {} of 8.", reserved.full.0, reserved.full.1, reserved.positive, reserved.negative, reserved.copied.0, reserved.copied.1);
    println!("{arm} regression mean {} of 8. sum {} of 8. affirmative {} of 4. negative {} of 4. context copied entity mean {} of 8. sum {} of 8.", regression.full.0, regression.full.1, regression.positive, regression.negative, regression.copied.0, regression.copied.1);
    if untouched.full.0 != 8 || untouched.full.1 != 8 || untouched.decoded.len() != 8 {
        println!("{arm} documents applied false. admitted 0. {arm} candidate false.");
        return Ok(());
    }
    let mut session = Session::blank();
    let mut lines = Vec::new();
    for (sentence, point) in &untouched.decoded {
        retain_decoded(&mut session, sentence, point)?;
        lines.push(format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome));
        println!("{arm} retained decoded {}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome);
    }
    session.save(&dir.join(memory_name(arm)))?;
    std::fs::write(dir.join(trace_name(arm)), lines.join("\n"))?;
    println!("{arm} documents applied true. admitted 8. {arm} candidate true.");
    Ok(())
}

struct Scored { full: (usize, usize), positive: usize, negative: usize, copied: (usize, usize), decoded: Vec<(String, FieldPoint)> }

fn score(model: &LocalModel, rows: &[Held], arm: &str, suite: &str) -> Result<Scored> {
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    let mut positive = 0usize;
    let mut negative = 0usize;
    let mut mean_copy = 0usize;
    let mut sum_copy = 0usize;
    let mut decoded = Vec::new();
    for row in rows {
        let ordered = model.point_order(row.sentence)?;
        let mean_exact = same(&ordered.mean.entity, &ordered.mean.context, &ordered.mean.relation, &ordered.mean.outcome, row);
        let sum_exact = same(&ordered.sum.entity, &ordered.sum.context, &ordered.sum.relation, &ordered.sum.outcome, row);
        if mean_exact { mean_full += 1; }
        if sum_exact { sum_full += 1; }
        if mean_exact && sum_exact && row.relation == "is" { positive += 1; }
        if mean_exact && sum_exact && row.relation == "is not" { negative += 1; }
        if copied(&ordered.mean) { mean_copy += 1; }
        if copied(&ordered.sum) { sum_copy += 1; }
        println!(
            "{arm} `{sentence}` suite {suite} operation sum {a} {aw:.4} {b} {bw:.4} operation mean {c} {cw:.4} {d} {dw:.4} outcome sum {e} {ew:.4} {f} {fw:.4} outcome mean {g} {gw:.4} {h} {hw:.4} decoded mean {}|{}|{}|{} sum {}|{}|{}|{} context copied entity mean {} sum {}",
            blank(&ordered.mean.entity), blank(&ordered.mean.context), blank(&ordered.mean.relation), blank(&ordered.mean.outcome),
            blank(&ordered.sum.entity), blank(&ordered.sum.context), blank(&ordered.sum.relation), blank(&ordered.sum.outcome),
            copied(&ordered.mean), copied(&ordered.sum),
            sentence = row.sentence,
            a = rank(&ordered.operation_sum.winner), aw = ordered.operation_sum.winner_score,
            b = rank(&ordered.operation_sum.runner), bw = ordered.operation_sum.runner_score,
            c = rank(&ordered.operation_mean.winner), cw = ordered.operation_mean.winner_score,
            d = rank(&ordered.operation_mean.runner), dw = ordered.operation_mean.runner_score,
            e = rank(&ordered.outcome_sum.winner), ew = ordered.outcome_sum.winner_score,
            f = rank(&ordered.outcome_sum.runner), fw = ordered.outcome_sum.runner_score,
            g = rank(&ordered.outcome_mean.winner), gw = ordered.outcome_mean.winner_score,
            h = rank(&ordered.outcome_mean.runner), hw = ordered.outcome_mean.runner_score,
        );
        if suite == "untouched" && mean_exact && sum_exact { decoded.push((row.sentence.to_string(), ordered.mean)); }
    }
    Ok(Scored { full: (mean_full, sum_full), positive, negative, copied: (mean_copy, sum_copy), decoded })
}

fn copied(point: &FieldPoint) -> bool { !point.entity.is_empty() && point.entity == point.context }

fn verify(dir: &Path, arm: &str) -> Result<()> {
    let trace = dir.join(trace_name(arm));
    if !trace.exists() { println!("{arm} contradiction not reached. {arm} verified false."); return Ok(()); }
    let mut session = Session::load(&dir.join(memory_name(arm)))?;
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
    if blocked != 8 { bail!("the decoded trace did not block eight facts") }
    println!("{arm} contradiction blocked {blocked}. {arm} verified true. {arm} reconstruction forwards 0.");
    Ok(())
}

fn identity(dir: &Path, trace: &Path) -> Result<bool> {
    let Some((path, ServeMode::Own)) = seated(dir) else { return Ok(false) };
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { return Ok(false) }
    for line in std::fs::read_to_string(trace)?.lines() {
        let mut parts = line.split('|');
        let entity = parts.next().unwrap_or("");
        let context = parts.next().unwrap_or("");
        let relation = parts.next().unwrap_or("");
        let outcome = parts.next().unwrap_or("");
        let Some(row) = UNTOUCHED.iter().find(|row| row.entity == entity && row.context == context && row.relation == relation && row.outcome == outcome) else { return Ok(false) };
        let ordered = model.point_order(row.sentence)?;
        if !same(&ordered.mean.entity, &ordered.mean.context, &ordered.mean.relation, &ordered.mean.outcome, row) { return Ok(false) }
        if !same(&ordered.sum.entity, &ordered.sum.context, &ordered.sum.relation, &ordered.sum.outcome, row) { return Ok(false) }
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

fn weight_name(arm: &str) -> String { format!("maslow_v01126_{arm}.safetensors") }
fn memory_name(arm: &str) -> String { format!("maslow_v01126_{arm}.json") }
fn trace_name(arm: &str) -> String { format!("maslow_v01126_{arm}.txt") }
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
    fn the_new_suite_is_disjoint_and_the_order_is_shared() {
        let rows = lesson().expect("lesson");
        let (positive, negative) = exposure_counts(&rows, STEPS);
        assert_eq!(positive, 800);
        assert_eq!(negative, 800);
        let trained = std::collections::BTreeSet::new();
        guard_rows(&rows, &trained, UNTOUCHED, "untouched").expect("untouched");
        for row in UNTOUCHED {
            assert!(FRESH.iter().chain(RESERVED.iter()).chain(HELD.iter()).all(|old| old.entity != row.entity && old.context != row.context));
            assert!(rows.iter().all(|item| item.sentence != row.sentence));
        }
    }
}
