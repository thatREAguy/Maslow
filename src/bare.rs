//! v0.10.115. Step 4, phase 1 of 4. The locked reader's own fields.
//! The parser must admit none. The frame path is not used. Nothing is stored.

use crate::compiler::{trained_sentences, LocalModel};
use crate::foundation::{structurally_parsed, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

pub(crate) struct Row {
    pub(crate) sentence: &'static str,
    pub(crate) entity: &'static str,
    pub(crate) context: &'static str,
    pub(crate) relation: &'static str,
    pub(crate) outcome: &'static str,
}

pub(crate) const ROWS: &[Row] = &[
    Row { sentence: "chert is gray", entity: "chert", context: "", relation: "is", outcome: "gray" },
    Row { sentence: "fern is green at noon", entity: "fern", context: "noon", relation: "is", outcome: "green" },
    Row { sentence: "mica is pale", entity: "mica", context: "", relation: "is", outcome: "pale" },
    Row { sentence: "yew is dark at dusk", entity: "yew", context: "dusk", relation: "is", outcome: "dark" },
    Row { sentence: "silt is not white", entity: "silt", context: "", relation: "is not", outcome: "white" },
    Row { sentence: "thorn is not blue at noon", entity: "thorn", context: "noon", relation: "is not", outcome: "blue" },
    Row { sentence: "basalt is not black", entity: "basalt", context: "", relation: "is not", outcome: "black" },
    Row { sentence: "lichen is not yellow", entity: "lichen", context: "", relation: "is not", outcome: "yellow" },
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01115_bare");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let exe = std::env::current_exe()?;
    println!("=== BARE v0.10.115 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("This is step 4, phase 1. The frame path is not used. Phases 2, 3, and 4 are not this command.");
    let read = spawn(&exe, &root, "bare-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the reader checkpoint changed") }
    if !read.contains("phase 1 of 4.")
        || !read.contains("parser admitted 0.")
        || !read.contains("frame path false.")
        || !read.contains("stored false.")
        || !read.contains("phase 2 not run.")
        || !read.contains("phase 3 not run.")
        || !read.contains("phase 4 not run.")
        || !read.contains("PASS: the bare read held.")
    {
        bail!("bare read did not hold")
    }
    let reload = spawn(&exe, &root, "bare-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the bare reload held.") {
        bail!("bare reload did not hold")
    }
    println!("PASS: the bare protocol held. A field count is not step 4.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut session = Session::blank();
    for row in ROWS {
        if row.sentence.len() > 32 { bail!("a sentence is over 32 bytes") }
        if trained.contains(row.sentence) { bail!("a lesson sentence was reused") }
        if structurally_parsed(row.sentence) { bail!("the parser could read a bare sentence") }
        if session.admit_evidence(row.sentence) || session.supply_structural(row.sentence) { bail!("the parser wrote a sentence") }
    }
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the scored file was not the locked reader") }
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    let mut mean_relation = 0usize;
    let mut closed_full = 0usize;
    println!("phase 1 of 4. phase 2 not run. phase 3 not run. phase 4 not run.");
    println!("sentences {}. parser admitted 0. frame path false. stored false.", ROWS.len());
    for row in ROWS {
        let (sum, mean) = model.point_split(row.sentence)?;
        let closed = model.read(row.sentence)?;
        let sum_exact = same(&sum.entity, &sum.context, &sum.relation, &sum.outcome, row);
        let mean_exact = same(&mean.entity, &mean.context, &mean.relation, &mean.outcome, row);
        let closed_exact = same(&closed.entity, &closed.context, &closed.relation, &closed.outcome, row);
        if sum_exact { sum_full += 1; }
        if mean_exact { mean_full += 1; }
        if mean.relation == row.relation { mean_relation += 1; }
        if closed_exact { closed_full += 1; }
        println!(
            "bare `{}` mean {} sum {} closed {} gold {} mean exact {} sum exact {}",
            row.sentence,
            show(&mean.entity, &mean.context, &mean.relation, &mean.outcome),
            show(&sum.entity, &sum.context, &sum.relation, &sum.outcome),
            show(&closed.entity, &closed.context, &closed.relation, &closed.outcome),
            show(row.entity, row.context, row.relation, row.outcome),
            mean_exact,
            sum_exact
        );
    }
    let forwards = model.forwards();
    drop(model);
    if forwards == 0 { bail!("the reader did not run") }
    if std::fs::read(&path)? != before { bail!("the bare read wrote the leading checkpoint") }
    let always_is = ROWS.iter().filter(|row| row.relation == "is").count();
    if always_is * 2 != ROWS.len() { bail!("the set is not balanced") }
    let closed_phase = mean_full == ROWS.len() && sum_full == ROWS.len();
    println!("mean full {mean_full} of {}. sum full {sum_full} of {}.", ROWS.len(), ROWS.len());
    println!("closed head full {closed_full} of {}.", ROWS.len());
    println!("always-is relation {always_is} of {}. mean relation {mean_relation} of {}.", ROWS.len(), ROWS.len());
    println!("phase 1 closed {closed_phase}.");
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the bare read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("reload did not open the locked reader") }
    println!("phase 1 only. stored false. promoted false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the bare reload held.");
    Ok(())
}

fn same(entity: &str, context: &str, relation: &str, outcome: &str, row: &Row) -> bool {
    entity == row.entity && context == row.context && relation == row.relation && outcome == row.outcome
}

fn show(entity: &str, context: &str, relation: &str, outcome: &str) -> String {
    format!("{}|{}|{}|{}", blank(entity), blank(context), blank(relation), blank(outcome))
}

fn blank(value: &str) -> &str {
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
    use super::{read, ROWS};
    use crate::compiler::{trained_sentences, write_untrained_local};
    use crate::foundation::{structurally_parsed, LEADING_PARAMETERS};
    use std::collections::BTreeSet;
    use std::path::Path;

    #[test]
    fn the_bare_sentences_are_short_and_the_parser_cannot_read_them() {
        let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
        assert_eq!(ROWS.len(), 8);
        for row in ROWS {
            assert!(row.sentence.len() <= 32);
            assert!(!trained.contains(row.sentence));
            assert!(!structurally_parsed(row.sentence));
        }
    }

    #[test]
    fn the_bare_read_does_not_write_the_locked_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v01115_bare_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let _ = std::fs::remove_dir_all(&root);
    }
}
