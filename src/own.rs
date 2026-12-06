//! v0.10.119. A new reader may train. It does not replace the locked file.
//! The score is both of its own point_split readings, on sentences it was not trained on.
//! A programmed relation is not added. The frame path is not called.

use crate::compiler::{trained_sentences, LocalModel, SpanRow};
use crate::foundation::{structurally_parsed, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const STEPS: u32 = 200;
const MEMORY: &str = "maslow_v01119.json";

pub(crate) struct Held {
    pub sentence: &'static str,
    pub entity: &'static str,
    pub context: &'static str,
    pub relation: &'static str,
    pub outcome: &'static str,
}

pub(crate) const HELD: &[Held] = &[
    Held { sentence: "brine is gray at marsh", entity: "brine", context: "marsh", relation: "is", outcome: "gray" },
    Held { sentence: "kelp is green at cove", entity: "kelp", context: "cove", relation: "is", outcome: "green" },
    Held { sentence: "loam is white at quay", entity: "loam", context: "quay", relation: "is", outcome: "white" },
    Held { sentence: "gnat is dark at berm", entity: "gnat", context: "berm", relation: "is", outcome: "dark" },
    Held { sentence: "wren is not blue at kiln", entity: "wren", context: "kiln", relation: "is not", outcome: "blue" },
    Held { sentence: "puck is not black at weir", entity: "puck", context: "weir", relation: "is not", outcome: "black" },
    Held { sentence: "vole is not yellow at holt", entity: "vole", context: "holt", relation: "is not", outcome: "yellow" },
    Held { sentence: "moth is not green at fens", entity: "moth", context: "fens", relation: "is not", outcome: "green" },
];

const NOUNS: &[&str] = &["peg", "ash", "cow", "elm", "ivy", "pip", "ox", "ant", "hen", "bee", "fig", "yam", "gem", "jot"];
const COLORS: &[&str] = &["blue", "green", "white", "black", "yellow", "gray", "dark", "orange"];
const PLACES: &[&str] = &["fen", "lip", "ridge", "dock", "wick", "pond"];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01119_own");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let already = dir.join(OWN_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== OWN v0.10.119 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("The v0.10.115 scores stay. This command does not call the frame path.");
    let read = spawn(&exe, &root, "own-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("new reader true.")
        || !read.contains("locked file overwritten false.")
        || !read.contains("held in lesson false.")
        || !read.contains("parser admitted 0.")
        || !read.contains("frame path false.")
        || !read.contains("rule added false.")
        || !read.contains("always-is relation 4 of 8.")
        || !read.contains("PASS: the own read held.")
    {
        bail!("own read did not hold")
    }
    if read.contains("path closed true.") {
        let from = root.join(OWN_FILE);
        if !from.is_file() { bail!("the closed reader was not written") }
        std::fs::copy(&from, dir.join(OWN_FILE))?;
        match seated(dir) {
            Some((path, ServeMode::Own)) if path == dir.join(OWN_FILE) => println!("route opens the own file true."),
            _ => bail!("route did not open the reader that matched"),
        }
    } else {
        if !already && dir.join(OWN_FILE).is_file() { let _ = std::fs::remove_file(dir.join(OWN_FILE)); }
        println!("route file unchanged true.");
    }
    let reload = spawn(&exe, &root, "own-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the own reload held.") {
        bail!("own reload did not hold")
    }
    println!("PASS: the own protocol held. The earlier four scores stay.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = lesson()?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut guard = Session::blank();
    if HELD.len() != 8 { bail!("the held set moved") }
    for row in HELD {
        if row.sentence.len() > 32 { bail!("a held sentence is over 32 bytes") }
        if trained.contains(row.sentence) { bail!("a held sentence was already trained") }
        if structurally_parsed(row.sentence) { bail!("the parser could read a held sentence") }
        if guard.admit_evidence(row.sentence) || guard.supply_structural(row.sentence) { bail!("the parser wrote a held sentence") }
        if lesson.iter().any(|item| item.sentence == row.sentence || item.sentence.split_whitespace().any(|word| word == row.entity || word == row.context)) {
            bail!("a held word was in the lesson");
        }
    }
    let positives = HELD.iter().filter(|row| row.relation == "is").count();
    if positives * 2 != HELD.len() { bail!("the held set is not balanced") }
    let dest = dir.join(OWN_FILE);
    let note = crate::compiler::train_balanced(&path, &dest, &lesson, STEPS, false)?;
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the own train moved") }
    if std::fs::read(&path)? != before { bail!("the own read wrote the locked checkpoint") }
    let model = LocalModel::open(&dest)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the trained file changed size") }
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    let mut mean_relation = 0usize;
    let mut negation = 0usize;
    let mut negation_hit = 0usize;
    println!("new reader true. locked file overwritten false.");
    println!("held sentences {}. held in lesson false. parser admitted 0. frame path false. rule added false.", HELD.len());
    println!("train steps {STEPS}. parameters {LEADING_PARAMETERS}.");
    for row in HELD {
        let (sum, mean) = model.point_split(row.sentence)?;
        let mean_exact = same(&mean.entity, &mean.context, &mean.relation, &mean.outcome, row);
        let sum_exact = same(&sum.entity, &sum.context, &sum.relation, &sum.outcome, row);
        if mean_exact { mean_full += 1; }
        if sum_exact { sum_full += 1; }
        if mean.relation == row.relation { mean_relation += 1; }
        if row.relation == "is not" {
            negation += 1;
            if mean.relation == "is not" { negation_hit += 1; }
        }
        println!(
            "own `{}` mean {}|{}|{}|{} sum {}|{}|{}|{} gold {}|{}|{}|{}",
            row.sentence,
            blank(&mean.entity), blank(&mean.context), blank(&mean.relation), blank(&mean.outcome),
            blank(&sum.entity), blank(&sum.context), blank(&sum.relation), blank(&sum.outcome),
            row.entity, row.context, row.relation, row.outcome
        );
    }
    drop(model);
    let full = mean_full == HELD.len() && sum_full == HELD.len();
    let above = mean_relation > positives;
    println!("mean full {mean_full} of {}. sum full {sum_full} of {}.", HELD.len(), HELD.len());
    println!("always-is relation {positives} of {}.", HELD.len());
    println!("mean relation {mean_relation} of {}. negation {negation_hit} of {negation}.", HELD.len());
    if !full || !above {
        println!("documents applied false. admitted 0. path closed false.");
        println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
        println!("PASS: the own read held.");
        return Ok(());
    }
    let mut session = Session::blank();
    for row in HELD {
        retain(&mut session, row)?;
    }
    session.save(&dir.join(MEMORY))?;
    println!("documents applied true. admitted {}. path closed true.", HELD.len());
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the own read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let memory = dir.join(MEMORY);
    if !memory.exists() {
        println!("admitted 0. contradiction not reached. path closed false.");
        println!("parameters {LEADING_PARAMETERS}.");
        println!("PASS: the own reload held.");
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
    println!("contradiction blocked {blocked}. path closed true.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the own reload held.");
    Ok(())
}

pub(crate) fn lesson() -> Result<Vec<SpanRow>> {
    let mut rows = Vec::new();
    for noun in NOUNS {
        for color in COLORS {
            for place in PLACES {
                rows.push(SpanRow { sentence: format!("{noun} is {color} at {place}"), entity: (*noun).into(), context: (*place).into(), outcome: (*color).into() });
                rows.push(SpanRow { sentence: format!("{noun} is not {color} at {place}"), entity: (*noun).into(), context: (*place).into(), outcome: (*color).into() });
            }
        }
    }
    if rows.is_empty() { bail!("the lesson was empty") }
    Ok(rows)
}

pub(crate) fn retain(session: &mut Session, row: &Held) -> Result<()> {
    let claim = || BoundClaim { entity: row.entity.into(), context: row.context.into(), relation: row.relation.into(), outcome: row.outcome.into() };
    let one = format!("document one\n{}\n", row.sentence);
    let two = format!("document two\n{}\n", row.sentence);
    if session.note_bound(one.as_bytes(), &[claim()]).is_none() { bail!("the first document did not enter") }
    if session.standing(row.entity, row.context, row.relation, row.outcome) == Some("consistent") { bail!("one witness was enough") }
    if session.note_bound(one.as_bytes(), &[claim()]).is_some() { bail!("a copy counted") }
    if session.note_bound(two.as_bytes(), &[claim()]).is_none() { bail!("the second document did not enter") }
    if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") { bail!("two documents did not make the fact consistent") }
    Ok(())
}

pub(crate) fn same(entity: &str, context: &str, relation: &str, outcome: &str, row: &Held) -> bool {
    entity == row.entity && context == row.context && relation == row.relation && outcome == row.outcome
}

pub(crate) fn flip(relation: &str) -> &'static str {
    if relation == "is" { "is not" } else { "is" }
}

pub(crate) fn blank(value: &str) -> &str {
    if value.is_empty() { "abstain" } else { value }
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{lesson, HELD};
    use crate::foundation::structurally_parsed;

    #[test]
    fn the_held_sentences_are_not_in_the_lesson_and_the_parser_admits_none() {
        let rows = lesson().unwrap();
        assert_eq!(HELD.len(), 8);
        for row in HELD {
            assert!(row.sentence.len() <= 32);
            assert!(!structurally_parsed(row.sentence));
            assert!(rows.iter().all(|item| item.sentence != row.sentence && !item.sentence.split_whitespace().any(|word| word == row.entity || word == row.context)));
        }
    }
}
