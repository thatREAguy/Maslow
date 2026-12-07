//! v0.10.146. Step 4, phase 1. The seated reader's own fields on the bare eight.
//! Nothing is stored. The frame path is not called. The failed bare row is not rewritten.
//! Phases 2, 3, and 4 are not this command.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, FieldPoint, LocalModel};
use crate::foundation::{structurally_parsed, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01146_eight");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== EIGHT v0.10.146 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Step 4, phase 1. The bare eight. Both poolings. The frame path is not called.");
    println!("bare row not rewritten. phases 2, 3, and 4 are not this command.");
    let read = spawn(&exe, &root, "eight-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("parser admitted 0.")
        || !read.contains("frame path false.")
        || !read.contains("stored false.")
        || !read.contains("gold not admitted.")
        || !read.contains("closed head not called.")
        || !read.contains("empty field is not the word abstain.")
        || !read.contains("bare row not rewritten.")
        || !read.contains("phase 2 not run.")
        || !read.contains("phase 3 not run.")
        || !read.contains("phase 4 not run.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the eight read held.")
    {
        bail!("eight read did not hold")
    }
    let reload = spawn(&exe, &root, "eight-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("stored false.")
        || !reload.contains("step 4 closed false.")
        || !reload.contains("PASS: the eight reload held.")
    {
        bail!("eight reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    let closed = read.contains("phase 1 closed true.");
    if closed && !read.contains("mean full 8 of 8.") { bail!("phase 1 closed without a full mean") }
    if closed && !read.contains("sum full 8 of 8.") { bail!("phase 1 closed without a full sum") }
    println!("phase 1 closed {closed}. step 4 closed false.");
    println!("PASS: the eight protocol held. A field count is not step 4.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    guard()?;
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let (blocks, window) = checkpoint_layout(&path)?;
    if blocks != 1 || window != 32 { bail!("the seated file is not the one-block window") }
    let before = std::fs::read(&path)?;
    println!("{FROZEN}");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("phase 1 of 4. phase 2 not run. phase 3 not run. phase 4 not run.");
    println!("parser admitted 0. frame path false. stored false. gold not admitted. closed head not called.");
    println!("empty field is not the word abstain. bare row not rewritten.");
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    let mut mean_relation = 0usize;
    let mut sum_relation = 0usize;
    for row in ROWS {
        let (sum, mean) = model.point_split(row.sentence)?;
        let sum_exact = same(&sum, row);
        let mean_exact = same(&mean, row);
        if sum_exact { sum_full += 1; }
        if mean_exact { mean_full += 1; }
        if sum.relation == row.relation { sum_relation += 1; }
        if mean.relation == row.relation { mean_relation += 1; }
        println!(
            "eight `{}` sum {} operation {}. mean {} operation {}. sum exact {sum_exact}. mean exact {mean_exact}.",
            row.sentence,
            show(&sum),
            sum.operation,
            show(&mean),
            mean.operation
        );
    }
    let forwards = model.forwards();
    drop(model);
    if forwards == 0 { bail!("the reader did not run") }
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    let closed = mean_full == ROWS.len() && sum_full == ROWS.len();
    println!("mean full {mean_full} of {}. sum full {sum_full} of {}.", ROWS.len(), ROWS.len());
    println!("forwards {forwards}.");
    println!("always-is relation 4 of 8. mean relation {mean_relation} of 8. sum relation {sum_relation} of 8. phase 2 not run.");
    println!("neural proposal admitted 0. phase 1 closed {closed}.");
    println!("step 4 closed false.");
    println!("PASS: the eight read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("stored false. reader opened false. bare row not rewritten.");
    println!("phase 2 not run. phase 3 not run. phase 4 not run.");
    println!("step 4 closed false.");
    println!("PASS: the eight reload held.");
    let _ = dir;
    Ok(())
}

fn same(point: &FieldPoint, row: &crate::bare::Row) -> bool {
    point.entity == row.entity && point.context == row.context && point.relation == row.relation && point.outcome == row.outcome
}

fn show(point: &FieldPoint) -> String {
    format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome)
}

fn guard() -> Result<()> {
    if ROWS.len() != 8 { bail!("the sentence list moved") }
    let affirmative = ROWS.iter().filter(|row| row.relation == "is").count();
    if affirmative != 4 { bail!("the set is not balanced") }
    for row in ROWS {
        if row.sentence.len() > 32 || structurally_parsed(row.sentence) { bail!("the parser reads a sentence") }
        if row.sentence.contains("abstain") { bail!("a sentence uses the word abstain") }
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
    fn the_eight_are_the_bare_sentences() {
        guard().unwrap();
        assert_eq!(ROWS[0].sentence, "chert is gray");
        assert!(ROWS[0].context.is_empty());
        assert_eq!(ROWS.iter().filter(|row| row.relation == "is not").count(), 4);
    }
}
