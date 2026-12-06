//! v0.10.132. The installed reader is not trained again.
//! One new sentence goes through the live route: structure first, then the seated reader.
//! Witness lines are read from document bytes. A decoded tuple is not handed to the ledger as a claim.
//! The twenty route paraphrases are not scored. Step 4 is not closed.

use crate::budget::holdout;
use crate::compiler::trained_sentences;
use crate::cross::wide;
use crate::even::UNTOUCHED;
use crate::foundation::{structurally_parsed, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{lesson, HELD};
use crate::paired::RESERVED;
use crate::ablate::FRESH;
use crate::route::{live_sentence, seated, ServeMode, OWN_FILE};
use crate::spread::uses_content;
use anyhow::{bail, Result};
use std::path::Path;

const SENTENCE: &str = "quoll is gray at voel";
const QUERY: &str = "what is quoll at voel";
const GOLD: &str = "quoll|voel|is|gray";
const ENTITY: &str = "quoll";
const CONTEXT: &str = "voel";
const RELATION: &str = "is";
const OUTCOME: &str = "gray";
const LEDGER: &str = "maslow_v01132_ledger.json";
const NORTH: &[u8] = b"north log\nquoll is gray at voel\n";
const SOUTH: &[u8] = b"south log\nquoll is gray at voel\n";
const WEST: &[u8] = b"west log\nquoll is not gray at voel\n";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01132_walk");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== WALK v0.10.132 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Step 4 is not this command. The twenty route paraphrases are not this score.");
    let read = spawn(&exe, &root, "walk-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains("trained false. file rewritten false.")
        || !read.contains("route paraphrase not scored.")
        || !read.contains("claims supplied false.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the walk read held.")
    {
        bail!("walk read did not hold")
    }
    let reload = spawn(&exe, &root, "walk-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("reader opened false.") || !reload.contains("PASS: the walk reload held.") {
        bail!("walk reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    let cycle = read.contains("acquired true.") && reload.contains("preserved true.") && reload.contains("contradicted true.") && reload.contains("asserted false.");
    println!("live cycle held {cycle}. step 4 closed false.");
    println!("PASS: the walk protocol held. A live cycle is not the frozen table.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    guard()?;
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let before = std::fs::read(&path)?;
    println!("trained false. file rewritten false.");
    println!("seated own true. blocks 1. window 32. parameters {LEADING_PARAMETERS}.");
    println!("sentence `{SENTENCE}`. bytes {}. parser admitted {}.", SENTENCE.len(), structurally_parsed(SENTENCE));
    println!("entity new true. context new true. outcome shared true.");
    println!("route paraphrase not scored.");
    let mut session = Session::blank();
    let turn = live_sentence(&mut session, &path, mode, SENTENCE)?;
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    if turn.parameters != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let acquired = turn.route == "neural" && turn.fields == GOLD && turn.forwards > 0;
    println!("decoded {}. gold {GOLD}. route {}. decision {}. surface {}. acquired {acquired}.", turn.fields, turn.route, turn.decision, if turn.surface.is_empty() { "empty" } else { turn.surface.as_str() });
    println!("acquisition forwards {}.", turn.forwards);
    if !acquired {
        println!("neural proposal admitted 0.");
        println!("documents applied false. claims supplied false.");
        println!("reader released true.");
        println!("step 4 closed false.");
        session.save(&dir.join(LEDGER))?;
        println!("PASS: the walk read held.");
        return Ok(());
    }
    let mut parts = turn.fields.split('|');
    let (entity, context, relation, outcome) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
    if !session.admit_neural(entity, context, relation, outcome) { bail!("the decoded reading was not admitted") }
    if session.neural_facts().len() != 1 || session.standing(ENTITY, CONTEXT, RELATION, OUTCOME) != Some("unverified") {
        bail!("a neural proposal was stored as a fact")
    }
    let earlier = session.ask(QUERY);
    let asserted = earlier.as_ref().is_some_and(|step| !step.surface.is_empty());
    println!("neural proposal admitted 1. standing unverified.");
    println!("query before evidence {}. surface {}. asserted {asserted}.", earlier.as_ref().map(|step| step.decision).unwrap_or("none"), earlier.as_ref().map(|step| step.surface.as_str()).unwrap_or(""));
    if asserted { bail!("an unverified proposal was asserted") }
    let north = dir.join("north.txt");
    let south = dir.join("south.txt");
    std::fs::write(&north, NORTH)?;
    std::fs::write(&south, SOUTH)?;
    let north_bytes = std::fs::read(&north)?;
    let south_bytes = std::fs::read(&south)?;
    if session.note_external(&north_bytes).is_none() { bail!("the first document was not read") }
    let one = session.standing(ENTITY, CONTEXT, RELATION, OUTCOME).unwrap_or("none");
    println!("one file standing {one}.");
    if session.note_external(&north_bytes).is_some() { bail!("a copy counted") }
    println!("copy counted false.");
    if session.note_external(&south_bytes).is_none() { bail!("the second document was not read") }
    let witnesses = session.live_witnesses(ENTITY, CONTEXT, RELATION, OUTCOME);
    let standing = session.standing(ENTITY, CONTEXT, RELATION, OUTCOME).unwrap_or("none");
    println!("witnesses {witnesses}. standing {standing}.");
    println!("documents parsed true. claims supplied false.");
    println!("reader released true.");
    println!("step 4 closed false.");
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the walk read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    let standing = session.standing(ENTITY, CONTEXT, RELATION, OUTCOME).unwrap_or("none").to_string();
    let preserved = standing == "consistent";
    let recalled = session.ask(QUERY);
    let surface = recalled.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
    let decision = recalled.as_ref().map(|step| step.decision).unwrap_or("none");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("standing {standing}. preserved {preserved}.");
    println!("recall {decision}. surface {surface}. recall forwards 0. reader opened false.");
    if recalled.as_ref().is_some_and(|step| step.weights_loaded) { bail!("structural recall loaded weights") }
    if preserved && (decision != "reconstructed" || surface != SENTENCE) { bail!("the restart did not preserve the fact") }
    if !preserved {
        println!("contradiction not reached. contradicted false. asserted false.");
        println!("PASS: the walk reload held.");
        return Ok(());
    }
    let west_path = dir.join("west.txt");
    std::fs::write(&west_path, WEST)?;
    let west = std::fs::read(&west_path)?;
    if session.note_external(&west).is_none() { bail!("the contradiction was not read") }
    let after = session.standing(ENTITY, CONTEXT, RELATION, OUTCOME).unwrap_or("none").to_string();
    let again = session.ask(QUERY);
    let asserted = again.as_ref().is_some_and(|step| !step.surface.is_empty());
    println!("contradiction standing {after}. contradicted {}.", after == "contradicted");
    println!("recall after contradiction {}. surface {}. asserted {asserted}.", again.as_ref().map(|step| step.decision).unwrap_or("none"), again.as_ref().map(|step| step.surface.as_str()).unwrap_or(""));
    if asserted { bail!("a contradicted fact was asserted") }
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the walk reload held.");
    Ok(())
}

fn guard() -> Result<()> {
    if structurally_parsed(SENTENCE) { bail!("the parser reads the sentence") }
    if SENTENCE.len() > 32 { bail!("the sentence does not fit the window") }
    for word in [ENTITY, CONTEXT] {
        if uses_content(word) { bail!("{word} is in the spread lesson") }
        if HELD.iter().any(|row| row.entity == word || row.context == word) { bail!("{word} is in the held eight") }
        if FRESH.iter().any(|row| row.entity == word || row.context == word) { bail!("{word} is in the fresh eight") }
        if UNTOUCHED.iter().any(|row| row.entity == word || row.context == word) { bail!("{word} is in the untouched eight") }
        if RESERVED.iter().any(|row| row.entity == word || row.context == word) { bail!("{word} is in the reserved eight") }
        if wide().iter().chain(holdout().iter()).any(|row| row.entity == word || row.context == word) { bail!("{word} is in the wide set") }
        if lesson()?.iter().any(|row| row.entity == word || row.context == word) { bail!("{word} is in the own lesson") }
        if trained_sentences().iter().any(|line| line.split_whitespace().any(|found| found == word)) { bail!("{word} is in the base corpus") }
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
    fn a_document_line_is_not_a_supplied_claim() {
        guard().unwrap();
        let mut session = Session::blank();
        assert!(session.admit_neural(ENTITY, CONTEXT, RELATION, OUTCOME));
        assert_eq!(session.standing(ENTITY, CONTEXT, RELATION, OUTCOME), Some("unverified"));
        assert_eq!(session.neural_facts().len(), 1);
        let early = session.ask(QUERY).unwrap();
        assert!(early.surface.is_empty());
        assert!(session.note_external(NORTH).is_some());
        assert_eq!(session.standing(ENTITY, CONTEXT, RELATION, OUTCOME), Some("consistent"));
        assert!(session.note_external(NORTH).is_none());
        assert!(session.note_external(SOUTH).is_some());
        assert_eq!(session.live_witnesses(ENTITY, CONTEXT, RELATION, OUTCOME), 2);
        assert_eq!(session.standing(ENTITY, CONTEXT, RELATION, OUTCOME), Some("consistent"));
        let kept = session.ask(QUERY).unwrap();
        assert_eq!(kept.decision, "reconstructed");
        assert_eq!(kept.surface, SENTENCE);
        assert!(session.note_external(WEST).is_some());
        assert_eq!(session.standing(ENTITY, CONTEXT, RELATION, OUTCOME), Some("contradicted"));
        let blocked = session.ask(QUERY).unwrap();
        assert!(blocked.surface.is_empty());
        assert!(session.note_external(b"copper conducts electricity").is_none());
        assert!(session.note_external(b"bell follows kettle at dawn").is_some());
    }
}
