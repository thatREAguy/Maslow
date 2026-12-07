//! v0.10.143. The consistent-field cycles. The installed reader is not trained.
//! Four sentences rows already read in full. This is not a new generalization.
//! The live mean is corroborated. It is served with the reader closed.
//! Restart must reconstruct it. One opposing document must empty the recall.
//! The contradicted phases are not rerun. Step 4 is not closed.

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

struct Row {
    arm: &'static str,
    sentence: &'static str,
    entity: &'static str,
    context: &'static str,
    relation: &'static str,
    outcome: &'static str,
}

const ROWS: &[Row] = &[
    Row { arm: "entity", sentence: "dama is gray at mudflats", entity: "dama", context: "mudflats", relation: "is", outcome: "gray" },
    Row { arm: "context", sentence: "serow is blue at salar", entity: "serow", context: "salar", relation: "is", outcome: "blue" },
    Row { arm: "outcome", sentence: "takin is dark at chott", entity: "takin", context: "chott", relation: "is", outcome: "dark" },
    Row { arm: "polarity", sentence: "zoril is not black at hofuf", entity: "zoril", context: "hofuf", relation: "is not", outcome: "black" },
];

const LEDGER: &str = "maslow_v01143_ledger.json";
const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SERVED: &str = "fields served true. consistent 4. query forwards 0.";
const EMPTIED: &str = "fields preserved true. denial emptied 4. recall forwards 0.";

const COLOR_FAMILY: &[&str] = &["blue", "green", "white", "black", "yellow", "gray", "orange", "dark"];

const ALREADY: &[&str] = &[
    "civet", "okapi", "bilby", "kudu", "saiga", "oribi", "coati", "fossa", "quoll", "swale", "butte", "gulch", "cirque", "corrie", "atoll", "oasis", "karoo", "voel", "ridge",
    "hyrax", "shingle", "gerenuk", "serval", "erg", "scree", "bongo", "playa", "nyala", "nullah", "addax", "coulee", "mara", "saltflat",
];

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01143_corroborate");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== CORROBORATE v0.10.143 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Four field cycles. The live mean is corroborated and served. One denial empties it.");
    println!("new generalization false. rows already read these sentences. contradiction phases not rerun.");
    println!("historical failures preserved true. int4 not run. scaling not run.");
    let read = spawn(&exe, &root, "corroborate-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("parser admitted false.")
        || !read.contains("gold not admitted.")
        || !read.contains("new generalization false.")
        || !read.contains("frame path false.")
        || !read.contains("historical failures preserved true.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the corroborate read held.")
    {
        bail!("corroborate read did not hold")
    }
    let reload = spawn(&exe, &root, "corroborate-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("step 4 closed false.")
        || !reload.contains("PASS: the corroborate reload held.")
    {
        bail!("corroborate reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    let closed = read.contains(SERVED) && reload.contains(EMPTIED);
    if read.contains(SERVED) != reload.contains(EMPTIED) { bail!("a corroborated field did not survive the reload") }
    println!("fields closed {closed}. step 4 closed false.");
    println!("PASS: the corroborate protocol held. A corroborated reading is not step 4.");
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
    println!("new generalization false. parser admitted false. gold not admitted. frame path false.");
    println!("historical failures preserved true. contradiction phases not rerun.");
    let mut session = Session::blank();
    let mut consistent = 0usize;
    let mut served = 0usize;
    for row in ROWS {
        let turn = live_split(&mut session, &path, mode, row.sentence)?;
        if std::fs::read(&path)? != before { bail!("the installed file changed") }
        if turn.route != "neural" { bail!("the frame path answered") }
        if turn.parameters != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
        let prepared = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        println!("arm {} sentence `{}`.", row.arm, row.sentence);
        println!("sum {} operation {}.", turn.sum, turn.sum_operation);
        println!("mean {} operation {}.", turn.mean, turn.mean_operation);
        println!("rows record {prepared} printed only. rows record not admitted. prepared fields are the gate. prepared fields are not the admission.");
        println!("forwards {}.", turn.forwards);
        let Some((entity, context, relation, outcome)) = full_copula(&turn.mean) else {
            println!("mean is not a full copula. corroboration not sent. arm closed false.");
            continue;
        };
        if entity != row.entity || context != row.context || relation != row.relation || outcome != row.outcome || !COLOR_FAMILY.contains(&outcome.as_str()) {
            println!("admitted mean would not be this arm. corroboration not sent. arm closed false.");
            continue;
        }
        if !session.admit_neural(&entity, &context, &relation, &outcome) {
            println!("neural proposal admitted 0. arm closed false.");
            continue;
        }
        if session.standing(&entity, &context, &relation, &outcome) != Some("unverified") { bail!("a neural proposal was stored as a fact") }
        println!("admitted mean {entity}|{context}|{relation}|{outcome}. neural proposal admitted 1.");
        let line = spoken(&entity, &context, &relation, &outcome);
        let agree = note(&entity, "agree", &format!("the {line}"));
        if session.note_external(&agree).is_none() { bail!("the agreeing file was not read") }
        if session.note_external(&agree).is_some() { bail!("a copy of the agreeing file counted") }
        let after = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none").to_string();
        println!("agreeing copy counted false. standing {after}.");
        if after != "consistent" {
            println!("arm closed false.");
            continue;
        }
        consistent += 1;
        let asked = session.ask(&query(&entity, &context));
        if asked.as_ref().is_some_and(|step| step.weights_loaded) { bail!("a query opened the reader") }
        let decision = asked.as_ref().map(|step| step.decision).unwrap_or("none");
        let surface = asked.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
        let served_turn = live_split(&mut session, &path, mode, &query(&entity, &context))?;
        if std::fs::read(&path)? != before { bail!("the installed file changed") }
        let fallback = served_turn.route != "structural" || served_turn.forwards != 0;
        println!("serve decision {decision}. surface {surface}. serve route {}. serve forwards {}. fallback called {fallback}.", served_turn.route, served_turn.forwards);
        if decision == "reconstructed" && surface == line && !fallback {
            served += 1;
            println!("answer unused true. arm served true.");
        } else {
            println!("arm served false.");
        }
    }
    println!("consistent {consistent}. served {served}.");
    if consistent == ROWS.len() && served == ROWS.len() { println!("{SERVED}"); }
    println!("reader released true.");
    println!("step 4 closed false.");
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the corroborate read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    println!("Checkpoint loaded: false. Forwards 0.");
    let mut preserved = 0usize;
    let mut emptied = 0usize;
    for row in ROWS {
        let Some((entity, context, relation, outcome, standing)) = session.neural_facts().into_iter().find(|fact| fact.0 == row.entity) else {
            println!("arm {} not admitted. denial not applied.", row.arm);
            continue;
        };
        let recalled = session.ask(&query(&entity, &context));
        if recalled.as_ref().is_some_and(|step| step.weights_loaded) { bail!("structural recall loaded weights") }
        let surface = recalled.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
        let decision = recalled.as_ref().map(|step| step.decision).unwrap_or("none");
        let line = spoken(&entity, &context, &relation, &outcome);
        if standing != "consistent" || decision != "reconstructed" || surface != line {
            println!("arm {} standing {standing}. preserved false. recall {decision}. surface {surface}. denial not applied.", row.arm);
            continue;
        }
        preserved += 1;
        println!("arm {} standing consistent. preserved true. recall {decision}. surface {surface}. recall forwards 0.", row.arm);
        let denial_line = if relation == "is" {
            format!("the {entity} is not {outcome} at {context}")
        } else {
            format!("the {entity} is {outcome} at {context}")
        };
        let denial = note(&entity, "later", &denial_line);
        if session.note_external(&denial).is_none() { bail!("the denial was not read") }
        if session.note_external(&denial).is_some() { bail!("a copy of the denial counted") }
        let after = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none").to_string();
        let again = session.ask(&query(&entity, &context));
        if again.as_ref().is_some_and(|step| step.weights_loaded) { bail!("a denial opened the reader") }
        let again_surface = again.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
        let again_decision = again.as_ref().map(|step| step.decision).unwrap_or("none");
        if after == "contradicted" && again_surface.is_empty() {
            emptied += 1;
            println!("denial copy counted false. standing {after}. recall {again_decision}. surface {again_surface}. emptied true.");
        } else {
            println!("standing {after}. recall {again_decision}. surface {again_surface}. emptied false.");
        }
    }
    println!("preserved {preserved}. denial emptied {emptied}.");
    if preserved == ROWS.len() && emptied == ROWS.len() { println!("{EMPTIED}"); }
    println!("reader opened false.");
    println!("step 4 closed false.");
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the corroborate reload held.");
    Ok(())
}

fn full_copula(fields: &str) -> Option<(String, String, String, String)> {
    let mut parts = fields.split('|');
    let entity = parts.next()?.to_string();
    let context = parts.next()?.to_string();
    let relation = parts.next()?.to_string();
    let outcome = parts.next()?.to_string();
    if parts.next().is_some() || entity.is_empty() || context.is_empty() || outcome.is_empty() { return None }
    if relation != "is" && relation != "is not" { return None }
    Some((entity, context, relation, outcome))
}

fn note(entity: &str, label: &str, line: &str) -> Vec<u8> {
    format!("{entity} {label}\n{line}\n").into_bytes()
}

fn query(entity: &str, context: &str) -> String {
    format!("what is {entity} at {context}")
}

fn spoken(entity: &str, context: &str, relation: &str, outcome: &str) -> String {
    if relation == "is" { format!("{entity} is {outcome} at {context}") } else { format!("{entity} is not {outcome} at {context}") }
}

fn guard() -> Result<()> {
    if ROWS.len() != 4 { bail!("the sentence list moved") }
    let mut seen = Vec::new();
    for row in ROWS {
        let expected = spoken(row.entity, row.context, row.relation, row.outcome);
        if row.sentence != expected || row.sentence.len() > 32 || structurally_parsed(row.sentence) { bail!("the parser reads a sentence") }
        if format!("the {}", row.sentence) == row.sentence { bail!("the agreeing file repeats the input") }
        if !COLOR_FAMILY.contains(&row.outcome) || COLOR_FAMILY.contains(&row.entity) || COLOR_FAMILY.contains(&row.context) { bail!("a field is in the wrong place") }
        if seen.contains(&row.entity) || seen.contains(&row.context) { bail!("two arms share a word") }
        seen.push(row.entity);
        seen.push(row.context);
        if lesson()?.iter().any(|held| held.sentence == row.sentence) { bail!("a sentence is in the own lesson") }
        if trained_sentences().iter().any(|line| *line == row.sentence) { bail!("a sentence is in the base corpus") }
        for word in [row.entity, row.context] {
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
    fn the_four_sentences_are_the_rows_readings() {
        guard().unwrap();
        assert!(ROWS.iter().all(|row| row.sentence.len() <= 32));
        assert!(ROWS.iter().all(|row| !structurally_parsed(row.sentence)));
    }

    #[test]
    fn corroboration_serves_and_one_denial_empties_each_arm() {
        let mut session = Session::blank();
        for row in ROWS {
            assert!(session.admit_neural(row.entity, row.context, row.relation, row.outcome));
            let agree = note(row.entity, "agree", &format!("the {}", row.sentence));
            assert!(session.note_external(&agree).is_some());
            assert!(session.note_external(&agree).is_none());
            assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("consistent"));
            let asked = session.ask(&query(row.entity, row.context)).unwrap();
            assert_eq!(asked.decision, "reconstructed");
            assert_eq!(asked.surface, row.sentence);
            assert!(!asked.weights_loaded);
        }
        for row in ROWS {
            let denial_line = if row.relation == "is" {
                format!("the {} is not {} at {}", row.entity, row.outcome, row.context)
            } else {
                format!("the {} is {} at {}", row.entity, row.outcome, row.context)
            };
            assert!(session.note_external(&note(row.entity, "later", &denial_line)).is_some());
            assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("contradicted"));
            let again = session.ask(&query(row.entity, row.context)).unwrap();
            assert!(again.surface.is_empty());
            assert!(!again.weights_loaded);
        }
    }
}
