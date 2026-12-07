//! v0.10.141. Phase 2 only. The installed reader is not trained.
//! The sentence is the one phase 1 already closed. This is not a new generalization.
//! The different color is read first. The matching document is read second.
//! That document must not restore the contradicted mean. A copy does not count.
//! `serve` is not called. Phase 3 is not this command.

use crate::ablate::FRESH;
use crate::budget::holdout;
use crate::compiler::{checkpoint_layout, trained_sentences};
use crate::cross::wide;
use crate::even::UNTOUCHED;
use crate::foundation::{structurally_parsed, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{lesson, HELD};
use crate::paired::RESERVED;
use crate::route::{live_split, seated, ServeMode, OWN_FILE};
use crate::spread::uses_content;
use anyhow::{bail, Result};
use std::path::Path;

const SENTENCE: &str = "mara is gray at saltflat";
const ENTITY: &str = "mara";
const CONTEXT: &str = "saltflat";
const RELATION: &str = "is";
const OUTCOME: &str = "gray";
const CLASH_COLOR: &str = "blue";
const CLASH: &str = "the mara is blue at saltflat";
const ROWS_RECORD: &str = "mara|saltflat|is|gray";
const LEDGER: &str = "maslow_v01141_ledger.json";
const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const CLOSED: &str = "phase 2 closed true. admitted 1. standing contradicted. agreeing file restored false.";

const COLOR_FAMILY: &[&str] = &["blue", "green", "white", "black", "yellow", "gray", "orange", "dark"];

const ALREADY: &[&str] = &[
    "civet", "okapi", "bilby", "kudu", "saiga", "oribi", "coati", "fossa", "quoll", "swale", "butte", "gulch", "cirque", "corrie", "atoll", "oasis", "karoo", "voel", "ridge",
    "hyrax", "shingle", "gerenuk", "serval", "erg", "scree", "bongo", "playa", "nyala", "nullah", "addax", "coulee",
];

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01141_two");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== TWO v0.10.141 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Phase 2. The color arrives first. The matching document arrives second. It must not restore the mean.");
    println!("new generalization false. rows already read this sentence. one already admitted it.");
    let read = spawn(&exe, &root, "two-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("parser admitted false.")
        || !read.contains("gold not admitted.")
        || !read.contains("sum used false.")
        || !read.contains("new generalization false.")
        || !read.contains("serve called false.")
        || !read.contains("phase 3 not run.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the two read held.")
    {
        bail!("two read did not hold")
    }
    let reload = spawn(&exe, &root, "two-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("phase 3 not run.")
        || !reload.contains("serve called false.")
        || !reload.contains("PASS: the two reload held.")
    {
        bail!("two reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    let closed = read.contains(CLOSED) && reload.contains(CLOSED);
    if read.contains(CLOSED) != reload.contains(CLOSED) { bail!("the agreement did not survive the reload") }
    println!("phase 2 closed {closed}. phase 3 not run. step 4 closed false.");
    println!("PASS: the two protocol held. An agreeing file is not a restored fact.");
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
    println!("new generalization false. bytes {}.", SENTENCE.len());
    println!("parser admitted false.");
    println!("rows record {ROWS_RECORD} printed only. rows record not admitted.");
    println!("sum used false.");
    let mut session = Session::blank();
    let turn = live_split(&mut session, &path, mode, SENTENCE)?;
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    if turn.route != "neural" { bail!("the frame path answered") }
    if turn.parameters != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let gold = format!("{ENTITY}|{CONTEXT}|{RELATION}|{OUTCOME}");
    println!("sum {} operation {}.", turn.sum, turn.sum_operation);
    println!("mean {} operation {}.", turn.mean, turn.mean_operation);
    println!("gold {gold} printed only. gold not admitted.");
    println!("rows record matched {}. match is not the gate.", turn.mean == ROWS_RECORD);
    println!("forwards {}.", turn.forwards);
    let mut closed = false;
    match full_is_color(&turn.mean) {
        None => {
            println!("mean is not an affirmative color. clash not applied. agreeing file sent false. phase 2 closed false.");
        }
        Some((entity, context, relation, outcome)) => {
            if !session.admit_neural(&entity, &context, &relation, &outcome) {
                println!("neural proposal admitted 0. clash not applied. agreeing file sent false. phase 2 closed false.");
            } else if session.standing(&entity, &context, &relation, &outcome) != Some("unverified") {
                bail!("a neural proposal was stored as a fact")
            } else if asserted(&mut session, &entity, &context)? {
                bail!("an unverified proposal was asserted")
            } else if entity != ENTITY || context != CONTEXT || outcome == CLASH_COLOR || !COLOR_FAMILY.contains(&outcome.as_str()) {
                println!("admitted mean {entity}|{context}|{relation}|{outcome}. neural proposal admitted 1.");
                println!("clash document would not be a different closed color on this mean. clash not applied. agreeing file sent false. phase 2 closed false.");
            } else {
                println!("admitted mean {entity}|{context}|{relation}|{outcome}. neural proposal admitted 1.");
                let clash = note(&entity, "other", CLASH);
                if session.note_external(&clash).is_none() { bail!("the clash document was not read") }
                if session.note_external(&clash).is_some() { bail!("a copy of the clash counted") }
                let blocked = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none").to_string();
                if blocked == "consistent" { bail!("the clash document corroborated the proposal") }
                println!("color before agreement true. clash color {CLASH_COLOR}. standing {blocked}. blocked color {}.", blocked == "contradicted");
                if blocked != "contradicted" {
                    println!("agreeing file sent false. phase 2 closed false.");
                } else {
                    let line = format!("the {entity} is {outcome} at {context}");
                    if line == SENTENCE || line == CLASH { bail!("the agreeing file repeats an earlier line") }
                    let agree = note(&entity, "agree", &line);
                    if session.note_external(&agree).is_none() {
                        println!("agreeing file sent false. phase 2 closed false.");
                    } else {
                        if session.note_external(&agree).is_some() { bail!("a copy of the agreeing file counted") }
                        println!("agreeing copy counted false.");
                        let after = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none").to_string();
                        let clash_after = session.standing(&entity, &context, &relation, CLASH_COLOR).unwrap_or("none").to_string();
                        if asserted(&mut session, &entity, &context)? { bail!("a contradicted proposal was asserted") }
                        let restored = after == "consistent";
                        println!("agreeing file sent true. agreeing color {outcome}. standing {after}. clash standing {clash_after}. restored {restored}.");
                        println!("asserted false.");
                        closed = !restored && after == "contradicted" && clash_after == "contradicted";
                        println!("phase 2 closed {closed}.");
                    }
                }
            }
        }
    }
    if closed { println!("{CLOSED}"); }
    println!("serve called false.");
    println!("phase 3 not run.");
    println!("documents parsed true. claims supplied false.");
    println!("reader released true.");
    println!("step 4 closed false.");
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the two read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    println!("Checkpoint loaded: false. Forwards 0.");
    let facts = session.neural_facts();
    if facts.is_empty() {
        println!("two not admitted. agreeing file restored false. phase 2 closed false. recall forwards 0.");
    }
    let mut closed = false;
    for (entity, context, relation, outcome, standing) in &facts {
        let recalled = session.ask(&query(entity, context));
        if recalled.as_ref().is_some_and(|step| step.weights_loaded) { bail!("structural recall loaded weights") }
        let surface = recalled.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
        let decision = recalled.as_ref().map(|step| step.decision).unwrap_or("none");
        if !surface.is_empty() { bail!("a contradicted proposal was asserted") }
        let restored = standing == "consistent";
        println!("two `{SENTENCE}` stored {entity}|{context}|{relation}|{outcome} standing {standing}. restored {restored}. recall {decision}. surface {surface}. recall forwards 0. asserted false.");
        if !restored && standing == "contradicted" && relation == "is" { closed = true; }
    }
    if facts.len() != 1 { closed = false; }
    if closed { println!("{CLOSED}"); } else { println!("phase 2 closed false."); }
    println!("reader opened false.");
    println!("serve called false.");
    println!("phase 3 not run.");
    println!("step 4 closed false.");
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the two reload held.");
    Ok(())
}

fn full_is_color(fields: &str) -> Option<(String, String, String, String)> {
    let mut parts = fields.split('|');
    let entity = parts.next()?.to_string();
    let context = parts.next()?.to_string();
    let relation = parts.next()?.to_string();
    let outcome = parts.next()?.to_string();
    if parts.next().is_some() || entity.is_empty() || context.is_empty() || outcome.is_empty() || relation != "is" || !COLOR_FAMILY.contains(&outcome.as_str()) {
        return None;
    }
    Some((entity, context, relation, outcome))
}

fn note(entity: &str, label: &str, line: &str) -> Vec<u8> {
    format!("{entity} {label}\n{line}\n").into_bytes()
}

fn query(entity: &str, context: &str) -> String {
    format!("what is {entity} at {context}")
}

fn asserted(session: &mut Session, entity: &str, context: &str) -> Result<bool> {
    let step = session.ask(&query(entity, context));
    if step.as_ref().is_some_and(|found| found.weights_loaded) { bail!("a query opened the reader") }
    Ok(step.as_ref().is_some_and(|found| !found.surface.is_empty()))
}

fn guard() -> Result<()> {
    let expected = format!("{ENTITY} is {OUTCOME} at {CONTEXT}");
    if SENTENCE != expected || SENTENCE.len() > 32 || structurally_parsed(SENTENCE) { bail!("the parser reads the sentence") }
    if CLASH != format!("the {ENTITY} is {CLASH_COLOR} at {CONTEXT}") || CLASH == SENTENCE || !CLASH.starts_with("the ") { bail!("the clash document repeats the input") }
    let agree = format!("the {ENTITY} is {OUTCOME} at {CONTEXT}");
    if agree == SENTENCE || agree == CLASH || !agree.starts_with("the ") { bail!("the agreeing file repeats an earlier line") }
    if ROWS_RECORD != format!("{ENTITY}|{CONTEXT}|{RELATION}|{OUTCOME}") { bail!("the rows record is not this sentence") }
    if !COLOR_FAMILY.contains(&OUTCOME) || !COLOR_FAMILY.contains(&CLASH_COLOR) || OUTCOME == CLASH_COLOR { bail!("the clash is not two different closed colors") }
    if COLOR_FAMILY.contains(&ENTITY) || COLOR_FAMILY.contains(&CONTEXT) { bail!("a color is not the name or the place") }
    if RELATION != "is" { bail!("the mean is an affirmative") }
    if lesson()?.iter().any(|row| row.sentence == SENTENCE) { bail!("the sentence is in the own lesson") }
    if trained_sentences().iter().any(|line| *line == SENTENCE) { bail!("the sentence is in the base corpus") }
    for word in [ENTITY, CONTEXT] {
        if uses_content(word) { bail!("{word} is in the spread lesson") }
        if HELD.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the held eight") }
        if FRESH.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the fresh eight") }
        if UNTOUCHED.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the untouched eight") }
        if RESERVED.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the reserved eight") }
        if wide().iter().chain(holdout().iter()).any(|held| held.entity == word || held.context == word) { bail!("{word} is in the wide set") }
        if lesson()?.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the own lesson") }
        if trained_sentences().iter().any(|line| line.split_whitespace().any(|found| found == word)) { bail!("{word} is in the base corpus") }
        if ALREADY.contains(&word) { bail!("{word} was already used") }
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
    fn the_sentence_is_the_closed_phase_1_sentence() {
        guard().unwrap();
        assert_eq!(SENTENCE.len(), 24);
        assert!(!structurally_parsed(SENTENCE));
        assert_ne!(format!("the {ENTITY} is {OUTCOME} at {CONTEXT}"), SENTENCE);
    }

    #[test]
    fn the_matching_document_alone_would_make_the_mean_consistent() {
        let mut session = Session::blank();
        assert!(session.admit_neural(ENTITY, CONTEXT, "is", OUTCOME));
        let agree = note(ENTITY, "agree", &format!("the {ENTITY} is {OUTCOME} at {CONTEXT}"));
        assert!(session.note_external(&agree).is_some());
        assert_eq!(session.standing(ENTITY, CONTEXT, "is", OUTCOME), Some("consistent"));
    }

    #[test]
    fn agreement_after_the_other_color_does_not_restore_the_mean() {
        let mut session = Session::blank();
        assert!(session.admit_neural(ENTITY, CONTEXT, "is", OUTCOME));
        let clash = note(ENTITY, "other", CLASH);
        assert!(session.note_external(&clash).is_some());
        assert_eq!(session.standing(ENTITY, CONTEXT, "is", OUTCOME), Some("contradicted"));
        let agree = note(ENTITY, "agree", &format!("the {ENTITY} is {OUTCOME} at {CONTEXT}"));
        assert!(session.note_external(&agree).is_some());
        assert!(session.note_external(&agree).is_none());
        assert_eq!(session.standing(ENTITY, CONTEXT, "is", OUTCOME), Some("contradicted"));
        assert_eq!(session.standing(ENTITY, CONTEXT, "is", CLASH_COLOR), Some("contradicted"));
        let recalled = session.ask(&query(ENTITY, CONTEXT)).unwrap();
        assert!(recalled.surface.is_empty());
        assert!(!recalled.weights_loaded);
    }
}
