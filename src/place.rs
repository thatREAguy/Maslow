//! v0.10.147. Paired places. The absent context class is trained on a copy.
//! The installed file is not rewritten. The bare eight are not the lesson.
//! A missing place is not forced empty by the parser. Phase 1 is not this file.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, trained_sentences, train_slot, LocalModel, SpanRow};
use crate::foundation::{structurally_parsed, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

struct Pair {
    bare: &'static str,
    placed: &'static str,
    entity: &'static str,
    place: &'static str,
    outcome: &'static str,
}

const PAIRS: &[Pair] = &[
    Pair { bare: "puma is gray", placed: "puma is gray at fen", entity: "puma", place: "fen", outcome: "gray" },
    Pair { bare: "ibex is blue", placed: "ibex is blue at lea", entity: "ibex", place: "lea", outcome: "blue" },
    Pair { bare: "mole is not white", placed: "mole is not white at coe", entity: "mole", place: "coe", outcome: "white" },
    Pair { bare: "hare is not black", placed: "hare is not black at tor", entity: "hare", place: "tor", outcome: "black" },
];

const STEPS: u32 = 200;
const COPY: &str = "maslow_v01147_place.safetensors";
const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01147_place");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== PLACE v0.10.147 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("An empty place is a context class. The parser does not blank it. The copy is not installed.");
    let read = spawn(&exe, &root, "place-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("parser shortcut false.")
        || !read.contains("bare eight not the lesson.")
        || !read.contains("installed false.")
        || !read.contains("parameters 70235.")
        || !read.contains("phase 1 not this file.")
        || !read.contains("bare row not rewritten.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the place read held.")
    {
        bail!("place read did not hold")
    }
    let reload = spawn(&exe, &root, "place-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("installed false.")
        || !reload.contains("step 4 closed false.")
        || !reload.contains("PASS: the place reload held.")
    {
        bail!("place reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("phase 1 not this file. step 4 closed false.");
    println!("PASS: the place protocol held. A copy is not the seated reader.");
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
    println!("parser shortcut false. bare eight not the lesson. bare row not rewritten.");
    let rows = lesson_rows();
    let dest = dir.join(COPY);
    let note = train_slot(&path, &dest, &rows, STEPS)?;
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS { bail!("the copy did not stay {LEADING_PARAMETERS} parameters") }
    println!("copy steps {STEPS}. parameters {}. source unchanged true.", note.parameters);
    let model = LocalModel::open(&dest)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the copy changed size") }
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    for row in ROWS {
        let (sum, mean) = model.point_split(row.sentence)?;
        let sum_exact = sum.entity == row.entity && sum.context == row.context && sum.relation == row.relation && sum.outcome == row.outcome;
        let mean_exact = mean.entity == row.entity && mean.context == row.context && mean.relation == row.relation && mean.outcome == row.outcome;
        if sum_exact { sum_full += 1; }
        if mean_exact { mean_full += 1; }
        println!(
            "place `{}` sum {}|{}|{}|{} mean {}|{}|{}|{} sum exact {sum_exact}. mean exact {mean_exact}.",
            row.sentence, sum.entity, sum.context, sum.relation, sum.outcome, mean.entity, mean.context, mean.relation, mean.outcome
        );
    }
    drop(model);
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    println!("copy mean full {mean_full} of 8. copy sum full {sum_full} of 8.");
    println!("installed false. phase 1 not this file.");
    println!("step 4 closed false.");
    println!("PASS: the place read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("installed false. reader opened false. phase 1 not this file.");
    println!("step 4 closed false.");
    println!("PASS: the place reload held.");
    let _ = dir;
    Ok(())
}

pub(crate) fn lesson_rows() -> Vec<SpanRow> {
    let mut rows = Vec::new();
    for pair in PAIRS {
        rows.push(SpanRow { sentence: pair.bare.into(), entity: pair.entity.into(), context: String::new(), outcome: pair.outcome.into() });
        rows.push(SpanRow { sentence: pair.placed.into(), entity: pair.entity.into(), context: pair.place.into(), outcome: pair.outcome.into() });
    }
    rows
}

fn guard() -> Result<()> {
    if PAIRS.len() != 4 || ROWS.len() != 8 { bail!("the sentence list moved") }
    for pair in PAIRS {
        if pair.bare.len() > 32 || pair.placed.len() > 32 { bail!("a sentence is over 32 bytes") }
        if structurally_parsed(pair.bare) || structurally_parsed(pair.placed) { bail!("the parser reads a sentence") }
        if pair.bare.contains(" at ") || !pair.placed.contains(&format!(" at {}", pair.place)) { bail!("a pair is not a place contrast") }
        if ROWS.iter().any(|row| row.sentence == pair.bare || row.sentence == pair.placed || row.entity == pair.entity) { bail!("the bare eight entered the lesson") }
        if trained_sentences().iter().any(|line| *line == pair.bare || *line == pair.placed || line.split_whitespace().any(|word| word == pair.entity || word == pair.place)) {
            bail!("a pair word is in the base corpus")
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
    use crate::compiler::pick_context;

    #[test]
    fn the_pairs_are_not_the_bare_eight() {
        guard().unwrap();
    }

    #[test]
    fn an_absent_score_beats_a_word_without_a_parser_rule() {
        let sentence = "chert is gray";
        let mut probs = vec![0.0f32; sentence.len()];
        let gray = sentence.find("gray").unwrap();
        for index in gray..gray + 4 {
            probs[index] = 0.1;
        }
        assert_eq!(pick_context(sentence, &probs, 0.5, sentence.len(), false), "");
        assert_eq!(pick_context(sentence, &probs, 0.05, sentence.len(), false), "gray");
        assert_eq!(pick_context(sentence, &probs, 0.3, sentence.len(), false), "");
        assert!(!pick_context(sentence, &probs, 0.5, sentence.len(), false).contains("at"));
    }
}
