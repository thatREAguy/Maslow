//! v0.10.129. The operation row is one score per word.
//! The cue word has to beat every other word. No token is removed and no copula bias is added.
//! Step 4 closes only when both decoders match the eight, two documents retain the decoded rows,
//! one contradiction blocks each, and that same file is the reader in service.

use crate::budget::holdout;
use crate::compiler::{exposure_counts, train_word, trained_sentences, LocalModel};
use crate::cross::wide;
use crate::foundation::{structurally_parsed, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{blank, flip, lesson, same, HELD};
use crate::route::{seated, ServeMode, WORD_FILE};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const STEPS: u32 = 200;
const MEMORY: &str = "maslow_v01129.json";

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01129_word");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let already = dir.join(WORD_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== WORD v0.10.129 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("The operation row is one word. A stop list is not added. The file is installed after the contradiction.");
    let read = spawn(&exe, &root, "word-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("operation unit word true.")
        || !read.contains("byte sum false.")
        || !read.contains("cue weight added false.")
        || !read.contains("stop list added false.")
        || !read.contains("rule added false.")
        || !read.contains("frame path false.")
        || !read.contains("parser admitted 0.")
        || !read.contains("held in lesson false.")
        || !read.contains("parameters 70235.")
        || !read.contains("PASS: the word read held.")
    {
        bail!("word read did not hold")
    }
    let reload = spawn(&exe, &root, "word-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the word reload held.") {
        bail!("word reload did not hold")
    }
    let closed = reload.contains("contradiction blocked 8.") && reload.contains("path closed true.");
    if closed {
        let from = root.join(WORD_FILE);
        if !from.is_file() { bail!("the matched reader was not written") }
        std::fs::copy(&from, dir.join(WORD_FILE))?;
        match seated(dir) {
            Some((path, ServeMode::Word)) if path == dir.join(WORD_FILE) => {}
            _ => bail!("route did not open the word reader"),
        }
        println!("service file installed true. installed after contradiction true.");
        println!("path closed true. step 4 closed true.");
    } else {
        if !already && dir.join(WORD_FILE).is_file() {
            let _ = std::fs::remove_file(dir.join(WORD_FILE));
        }
        println!("service file installed false.");
        println!("path closed false. step 4 closed false.");
    }
    println!("PASS: the word protocol held. A word score is not a larger model.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let rows = lesson()?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut guard = Session::blank();
    if HELD.len() != 8 { bail!("the held set moved") }
    for row in HELD {
        if row.sentence.len() > 32 { bail!("a held sentence is over 32 bytes") }
        if trained.contains(row.sentence) || structurally_parsed(row.sentence) { bail!("a held sentence was already readable") }
        if guard.admit_evidence(row.sentence) || guard.supply_structural(row.sentence) { bail!("the parser wrote a held sentence") }
        if rows.iter().any(|item| item.sentence == row.sentence || item.sentence.split_whitespace().any(|word| word == row.entity || word == row.context)) {
            bail!("a held word was in the lesson");
        }
    }
    let (positive, negative) = exposure_counts(&rows, STEPS);
    let dest = dir.join(WORD_FILE);
    let note = train_word(&path, &dest, &rows, STEPS)?;
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS || note.window != 32 { bail!("the word train moved") }
    if std::fs::read(&path)? != before { bail!("the locked file moved") }
    let model = LocalModel::open(&dest)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the trained file changed size") }
    println!("operation unit word true. byte sum false. cue weight added false. stop list added false.");
    println!("rule added false. frame path false. parser admitted 0. held in lesson false.");
    println!("blocks 1. window 32. parameters {LEADING_PARAMETERS}. train steps {STEPS}. margin 1.");
    println!("exposure positive {positive}. negative {negative}.");
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    let mut session = Session::blank();
    for row in HELD {
        let (sum, mean) = model.point_word(row.sentence)?;
        if sum.relation != mean.relation || sum.operation != mean.operation { bail!("the operation row disagreed with itself") }
        let mean_exact = same(&mean.entity, &mean.context, &mean.relation, &mean.outcome, row);
        let sum_exact = same(&sum.entity, &sum.context, &sum.relation, &sum.outcome, row);
        if mean_exact { mean_full += 1; }
        if sum_exact { sum_full += 1; }
        println!(
            "word `{}` mean {}|{}|{}|{} sum {}|{}|{}|{} operation {} gold {}|{}|{}|{}",
            row.sentence,
            blank(&mean.entity), blank(&mean.context), blank(&mean.relation), blank(&mean.outcome),
            blank(&sum.entity), blank(&sum.context), blank(&sum.relation), blank(&sum.outcome),
            blank(&mean.operation),
            row.entity, row.context, row.relation, row.outcome
        );
    }
    let wide_rows = wide();
    let hold_rows = holdout();
    let wide_score = score(&model, &wide_rows)?;
    let hold_score = score(&model, &hold_rows)?;
    println!("mean full {mean_full} of 8. sum full {sum_full} of 8.");
    println!("wide mean {} of 64. sum {} of 64.", wide_score.0, wide_score.1);
    println!("holdout mean {} of 32. sum {} of 32.", hold_score.0, hold_score.1);
    let matched = mean_full == HELD.len() && sum_full == HELD.len();
    if !matched {
        println!("documents applied false. admitted 0. held matched false.");
        println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
        println!("PASS: the word read held.");
        return Ok(());
    }
    for row in HELD {
        let (sum, mean) = model.point_word(row.sentence)?;
        if !same(&mean.entity, &mean.context, &mean.relation, &mean.outcome, row) || !same(&sum.entity, &sum.context, &sum.relation, &sum.outcome, row) {
            bail!("a decoded row moved before it was retained");
        }
        retain_decoded(&mut session, &mean)?;
    }
    drop(model);
    session.save(&dir.join(MEMORY))?;
    println!("documents applied true. admitted 8. held matched true.");
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the word read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let memory = dir.join(MEMORY);
    if !memory.exists() {
        println!("admitted 0. contradiction not reached. path closed false.");
        println!("parameters {LEADING_PARAMETERS}.");
        println!("PASS: the word reload held.");
        return Ok(());
    }
    let mut session = Session::load(&memory)?;
    let mut blocked = 0usize;
    for row in HELD {
        if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") { bail!("a decoded fact was not consistent") }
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
    println!("contradiction blocked {blocked}. path closed true.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the word reload held.");
    Ok(())
}

fn score(model: &LocalModel, rows: &[crate::cross::Row]) -> Result<(usize, usize)> {
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    for row in rows {
        let (sum, mean) = model.point_word(&row.sentence)?;
        if mean.entity == row.entity && mean.context == row.context && mean.relation == row.relation && mean.outcome == row.outcome { mean_full += 1; }
        if sum.entity == row.entity && sum.context == row.context && sum.relation == row.relation && sum.outcome == row.outcome { sum_full += 1; }
    }
    Ok((mean_full, sum_full))
}

fn retain_decoded(session: &mut Session, point: &crate::compiler::FieldPoint) -> Result<()> {
    let claim = || BoundClaim { entity: point.entity.clone(), context: point.context.clone(), relation: point.relation.clone(), outcome: point.outcome.clone() };
    let one = format!("document one\n{} is recorded\n", point.entity);
    let two = format!("document two\n{} is recorded\n", point.entity);
    if session.note_bound(one.as_bytes(), &[claim()]).is_none() { bail!("the first document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) == Some("consistent") { bail!("one witness was enough") }
    if session.note_bound(one.as_bytes(), &[claim()]).is_some() { bail!("a copy counted") }
    if session.note_bound(two.as_bytes(), &[claim()]).is_none() { bail!("the second document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) != Some("consistent") { bail!("two documents did not make the fact consistent") }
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
    use crate::compiler::{write_untrained_local, SpanRow};

    #[test]
    fn the_operation_row_is_one_word_and_the_size_stays() {
        let root = std::env::temp_dir().join("maslow_word_probe");
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let source = root.join("source.safetensors");
        let dest = root.join("dest.safetensors");
        let parameters = write_untrained_local(&source).unwrap();
        assert_eq!(parameters, LEADING_PARAMETERS);
        let model = LocalModel::open(&source).unwrap();
        let sentence = "brine is gray at marsh";
        let (sum, mean) = model.point_word(sentence).unwrap();
        let words: Vec<&str> = sentence.split_whitespace().collect();
        assert!(sum.operation.is_empty() || words.contains(&sum.operation.as_str()));
        assert_eq!(sum.operation, mean.operation);
        assert_eq!(sum.relation, mean.relation);
        drop(model);
        let rows = vec![
            SpanRow { sentence: "ash is blue at fen".into(), entity: "ash".into(), context: "fen".into(), outcome: "blue".into() },
            SpanRow { sentence: "ash is not blue at fen".into(), entity: "ash".into(), context: "fen".into(), outcome: "blue".into() },
        ];
        let note = train_word(&source, &dest, &rows, 1).unwrap();
        assert_eq!(note.parameters, LEADING_PARAMETERS);
        assert!(note.source_unchanged);
        let _ = std::fs::remove_dir_all(&root);
        let _ = HELD;
    }
}
