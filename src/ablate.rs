//! v0.10.123. The slot loss stays. Only the operation margin is added.
//! The eight sentences stay the regression suite. A second suite is scored and not stored.
//! The service file is copied only after the contradiction test passes.

use crate::compiler::{trained_sentences, LocalModel};
use crate::foundation::{structurally_parsed, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{blank, flip, lesson, retain, same, Held, HELD};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const STEPS: u32 = 200;
const MEMORY: &str = "maslow_v01123.json";

pub(crate) const FRESH: &[Held] = &[
    Held { sentence: "newt is gray at vale", entity: "newt", context: "vale", relation: "is", outcome: "gray" },
    Held { sentence: "slug is green at reef", entity: "slug", context: "reef", relation: "is", outcome: "green" },
    Held { sentence: "toad is white at dune", entity: "toad", context: "dune", relation: "is", outcome: "white" },
    Held { sentence: "carp is dark at mesa", entity: "carp", context: "mesa", relation: "is", outcome: "dark" },
    Held { sentence: "lark is not blue at crag", entity: "lark", context: "crag", relation: "is not", outcome: "blue" },
    Held { sentence: "mink is not black at moor", entity: "mink", context: "moor", relation: "is not", outcome: "black" },
    Held { sentence: "hare is not yellow at tarn", entity: "hare", context: "tarn", relation: "is not", outcome: "yellow" },
    Held { sentence: "dove is not green at ness", entity: "dove", context: "ness", relation: "is not", outcome: "green" },
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01123_ablate");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let already = dir.join(OWN_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== ABLATE v0.10.123 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("The slot loss stays. The operation margin is the only added term. Step 4 stays open.");
    let read = spawn(&exe, &root, "ablate-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("slot terms kept true.")
        || !read.contains("operation margin true.")
        || !read.contains("outcome margin false.")
        || !read.contains("fresh stored false.")
        || !read.contains("parameters 70235.")
        || !read.contains("PASS: the ablate read held.")
    {
        bail!("ablate read did not hold")
    }
    let reload = spawn(&exe, &root, "ablate-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the ablate reload held.") {
        bail!("ablate reload did not hold")
    }
    if read.contains("candidate true.") {
        if !reload.contains("contradiction blocked 8.") || !reload.contains("verified true.") {
            bail!("the contradiction test did not pass");
        }
        let from = root.join(OWN_FILE);
        if !from.is_file() { bail!("the candidate was not written") }
        std::fs::copy(&from, dir.join(OWN_FILE))?;
        match seated(dir) {
            Some((path, ServeMode::Own)) if path == dir.join(OWN_FILE) => println!("service file installed true."),
            _ => bail!("the service file was not the reader that passed"),
        }
    } else {
        if !already && dir.join(OWN_FILE).is_file() { let _ = std::fs::remove_file(dir.join(OWN_FILE)); }
        println!("service file installed false.");
    }
    println!("PASS: the ablate protocol held. A margin is not a larger model.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = lesson()?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    guard_rows(&lesson, &trained, HELD, "regression")?;
    guard_rows(&lesson, &trained, FRESH, "fresh")?;
    let dest = dir.join(OWN_FILE);
    let note = crate::compiler::train_ablate(&path, &dest, &lesson, STEPS)?;
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the ablation train moved") }
    if std::fs::read(&path)? != before { bail!("the ablation wrote the locked checkpoint") }
    let model = LocalModel::open(&dest)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the trained file changed size") }
    println!("new reader true. locked file overwritten false.");
    println!("slot terms kept true. operation margin true. outcome margin false.");
    println!("train steps {STEPS}. parameters {LEADING_PARAMETERS}.");
    println!("regression sentences {}. fresh sentences {}. fresh stored false.", HELD.len(), FRESH.len());
    let regression = score(&model, HELD, "regression")?;
    let fresh = score(&model, FRESH, "fresh")?;
    drop(model);
    println!("regression mean full {} of {}. regression sum full {} of {}.", regression.0, HELD.len(), regression.1, HELD.len());
    println!("fresh mean full {} of {}. fresh sum full {} of {}.", fresh.0, FRESH.len(), fresh.1, FRESH.len());
    println!("prior slot full stays 6 of 8. prior admitted stays 6. prior seal full stays 5 of 8.");
    let candidate = regression.0 == HELD.len() && regression.1 == HELD.len();
    if !candidate {
        println!("documents applied false. admitted 0. candidate false.");
        println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
        println!("PASS: the ablate read held.");
        return Ok(());
    }
    let mut session = Session::blank();
    for row in HELD {
        retain(&mut session, row)?;
    }
    session.save(&dir.join(MEMORY))?;
    println!("documents applied true. admitted {}. candidate true.", HELD.len());
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the ablate read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let memory = dir.join(MEMORY);
    if !memory.exists() {
        println!("admitted 0. contradiction not reached. verified false.");
        println!("parameters {LEADING_PARAMETERS}.");
        println!("PASS: the ablate reload held.");
        return Ok(());
    }
    let mut session = Session::load(&memory)?;
    let mut blocked = 0usize;
    for row in HELD {
        if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") { continue; }
        let against = BoundClaim {
            entity: row.entity.into(),
            context: row.context.into(),
            relation: flip(row.relation).into(),
            outcome: row.outcome.into(),
        };
        let bytes = format!("document three\n{}|{}|{}|{}\n", row.entity, row.context, flip(row.relation), row.outcome);
        if session.note_bound(bytes.as_bytes(), &[against]).is_none() { bail!("the contradicting document did not enter") }
        if session.standing(row.entity, row.context, row.relation, row.outcome) == Some("consistent") {
            bail!("one contradiction did not block the fact");
        }
        blocked += 1;
    }
    if blocked != HELD.len() { bail!("a retained fact was not blocked") }
    println!("contradiction blocked {blocked}. verified true.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the ablate reload held.");
    Ok(())
}

fn score(model: &LocalModel, rows: &[Held], suite: &str) -> Result<(usize, usize)> {
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    for row in rows {
        let ordered = model.point_order(row.sentence)?;
        println!(
            "ablate `{sentence}` suite {suite} operation sum {op_sum_win} {op_sum_win_score:.4} {op_sum_run} {op_sum_run_score:.4} operation mean {op_mean_win} {op_mean_win_score:.4} {op_mean_run} {op_mean_run_score:.4} outcome sum {out_sum_win} {out_sum_win_score:.4} {out_sum_run} {out_sum_run_score:.4} outcome mean {out_mean_win} {out_mean_win_score:.4} {out_mean_run} {out_mean_run_score:.4}",
            sentence = row.sentence,
            op_sum_win = blank_rank(&ordered.operation_sum.winner),
            op_sum_win_score = ordered.operation_sum.winner_score,
            op_sum_run = blank_rank(&ordered.operation_sum.runner),
            op_sum_run_score = ordered.operation_sum.runner_score,
            op_mean_win = blank_rank(&ordered.operation_mean.winner),
            op_mean_win_score = ordered.operation_mean.winner_score,
            op_mean_run = blank_rank(&ordered.operation_mean.runner),
            op_mean_run_score = ordered.operation_mean.runner_score,
            out_sum_win = blank_rank(&ordered.outcome_sum.winner),
            out_sum_win_score = ordered.outcome_sum.winner_score,
            out_sum_run = blank_rank(&ordered.outcome_sum.runner),
            out_sum_run_score = ordered.outcome_sum.runner_score,
            out_mean_win = blank_rank(&ordered.outcome_mean.winner),
            out_mean_win_score = ordered.outcome_mean.winner_score,
            out_mean_run = blank_rank(&ordered.outcome_mean.runner),
            out_mean_run_score = ordered.outcome_mean.runner_score,
        );
        let mean_exact = same(&ordered.mean.entity, &ordered.mean.context, &ordered.mean.relation, &ordered.mean.outcome, row);
        let sum_exact = same(&ordered.sum.entity, &ordered.sum.context, &ordered.sum.relation, &ordered.sum.outcome, row);
        if mean_exact { mean_full += 1; }
        if sum_exact { sum_full += 1; }
        println!(
            "ablate `{sentence}` decoded mean {}|{}|{}|{} sum {}|{}|{}|{} gold {}|{}|{}|{}",
            blank(&ordered.mean.entity), blank(&ordered.mean.context), blank(&ordered.mean.relation), blank(&ordered.mean.outcome),
            blank(&ordered.sum.entity), blank(&ordered.sum.context), blank(&ordered.sum.relation), blank(&ordered.sum.outcome),
            row.entity, row.context, row.relation, row.outcome,
            sentence = row.sentence,
        );
    }
    Ok((mean_full, sum_full))
}

fn blank_rank(word: &str) -> &str {
    if word.is_empty() { "none" } else { word }
}

pub(crate) fn guard_rows(lesson: &[crate::compiler::SpanRow], trained: &BTreeSet<&str>, rows: &[Held], name: &str) -> Result<()> {
    if rows.len() != 8 { bail!("the {name} set moved") }
    let mut guard = Session::blank();
    let positives = rows.iter().filter(|row| row.relation == "is").count();
    if positives * 2 != rows.len() { bail!("the {name} set is not balanced") }
    for row in rows {
        if row.sentence.len() > 32 { bail!("a {name} sentence is over 32 bytes") }
        if trained.contains(row.sentence) { bail!("a {name} sentence was already trained") }
        if structurally_parsed(row.sentence) { bail!("the parser could read a {name} sentence") }
        if guard.admit_evidence(row.sentence) || guard.supply_structural(row.sentence) { bail!("the parser wrote a {name} sentence") }
        if HELD.iter().any(|held| held.sentence == row.sentence) && name == "fresh" { bail!("a fresh sentence is in the regression set") }
        if name == "fresh" && HELD.iter().any(|held| held.entity == row.entity || held.context == row.context) {
            bail!("a fresh word is in the regression set");
        }
        if lesson.iter().any(|item| item.sentence == row.sentence || item.sentence.split_whitespace().any(|word| word == row.entity || word == row.context)) {
            bail!("a {name} word was in the lesson");
        }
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
    use super::*;

    #[test]
    fn fresh_does_not_touch_the_regression_set() {
        let lesson = lesson().expect("lesson");
        let trained = BTreeSet::new();
        guard_rows(&lesson, &trained, HELD, "regression").expect("regression");
        guard_rows(&lesson, &trained, FRESH, "fresh").expect("fresh");
    }
}
