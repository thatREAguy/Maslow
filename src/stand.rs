//! v0.10.135. The installed reader is not trained again.
//! Four new sentences. The documents are not the input line.
//! A disagreement is shown before an agreement. The twenty route paraphrases are scored by route.
//! Step 4 is not closed.

use crate::ablate::FRESH;
use crate::budget::holdout;
use crate::compiler::trained_sentences;
use crate::cross::wide;
use crate::even::UNTOUCHED;
use crate::foundation::{structurally_parsed, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{lesson, HELD};
use crate::paired::RESERVED;
use crate::route::{live_sentence, seated, ServeMode, OWN_FILE};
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
    clash: &'static str,
    agree: &'static str,
    denial: &'static str,
}

const ROWS: &[Row] = &[
    Row {
        arm: "entity",
        sentence: "hyrax is gray at shingle",
        entity: "hyrax",
        context: "shingle",
        relation: "is",
        outcome: "gray",
        clash: "the gerenuk is gray at shingle",
        agree: "the hyrax is gray at shingle",
        denial: "the hyrax is not gray at shingle",
    },
    Row {
        arm: "context",
        sentence: "serval is white at erg",
        entity: "serval",
        context: "erg",
        relation: "is",
        outcome: "white",
        clash: "the serval is white at scree",
        agree: "the serval is white at erg",
        denial: "the serval is not white at erg",
    },
    Row {
        arm: "outcome",
        sentence: "bongo is green at playa",
        entity: "bongo",
        context: "playa",
        relation: "is",
        outcome: "green",
        clash: "the bongo is blue at playa",
        agree: "the bongo is green at playa",
        denial: "the bongo is not green at playa",
    },
    Row {
        arm: "polarity",
        sentence: "nyala is not dark at nullah",
        entity: "nyala",
        context: "nullah",
        relation: "is not",
        outcome: "dark",
        clash: "the nyala is dark at nullah",
        agree: "the nyala is not dark at nullah",
        denial: "the nyala is dark at nullah",
    },
];

const LEDGER: &str = "maslow_v01135_ledger.json";

impl Row {
    fn gold(&self) -> String {
        format!("{}|{}|{}|{}", self.entity, self.context, self.relation, self.outcome)
    }
}

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01135_stand");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== STAND v0.10.135 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Four new sentences. A document is not the input line. A clash comes first. Step 4 is not this command.");
    let route = spawn(&exe, &root, "route")?;
    println!("{route}");
    let Some(paraphrase) = paraphrase_count(&route) else { bail!("route did not print a paraphrase line") };
    if !route.contains("PASS: the route protocol held.") { bail!("route did not hold") }
    println!("route paraphrase {paraphrase} of 20.");
    println!("paraphrase benchmark closed {}.", paraphrase == 20);
    let read = spawn(&exe, &root, "stand-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains("trained false. file rewritten false. checkpoint frozen true.")
        || !read.contains("answer key admission false.")
        || !read.contains("clash before agreement true.")
        || !read.contains("agree repeats input false.")
        || !read.contains("claims supplied false.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the stand read held.")
    {
        bail!("stand read did not hold")
    }
    let reload = spawn(&exe, &root, "stand-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("PASS: the stand reload held.")
    {
        bail!("stand reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("lifecycle recorded true. step 4 closed false.");
    println!("PASS: the stand protocol held. A new sentence is not the twenty.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    guard()?;
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let before = std::fs::read(&path)?;
    println!("trained false. file rewritten false. checkpoint frozen true.");
    println!("seated own true. blocks 1. window 32. parameters {LEADING_PARAMETERS}.");
    println!("sentences {}. clash before agreement true.", ROWS.len());
    println!("answer key admission false.");
    println!("agree repeats input false.");
    let mut session = Session::blank();
    let mut admitted = 0usize;
    let mut exact = 0usize;
    let mut agreed = 0usize;
    let mut blocked = 0usize;
    for row in ROWS {
        let turn = live_sentence(&mut session, &path, mode, row.sentence)?;
        if std::fs::read(&path)? != before { bail!("the installed file changed") }
        if turn.parameters != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
        let gold = row.gold();
        let hit = turn.fields == gold;
        if hit { exact += 1; }
        println!("stand `{}` arm {} decoded {} gold {gold} exact {hit}. forwards {}.", row.sentence, row.arm, turn.fields, turn.forwards);
        let Some((entity, context, relation, outcome)) = split_fields(&turn.fields) else {
            println!("neural proposal admitted 0.");
            continue;
        };
        if !session.admit_neural(&entity, &context, &relation, &outcome) {
            println!("neural proposal admitted 0.");
            continue;
        }
        admitted += 1;
        if session.standing(&entity, &context, &relation, &outcome) != Some("unverified") {
            bail!("a neural proposal was stored as a fact")
        }
        if asserted(&mut session, &entity, &context)? { bail!("an unverified proposal was asserted") }
        println!("standing unverified. query before evidence refused. asserted false.");
        let clash = note(&entity, "other", row.clash);
        if session.note_external(&clash).is_none() { bail!("the clash document was not read") }
        let mid = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none").to_string();
        if mid == "consistent" { bail!("a disagreeing document corroborated the proposal") }
        println!("clash arm {} standing {mid}.", row.arm);
        let agree = note(&entity, "field", row.agree);
        if row.agree == row.sentence { bail!("the agree file is the input") }
        if session.note_external(&agree).is_none() && mid != "contradicted" {
            println!("agree document unchanged.");
        }
        let after = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none").to_string();
        println!("agree standing {after}.");
        if after == "consistent" {
            agreed += 1;
            let spoken = spoken(&entity, &context, &relation, &outcome);
            let recalled = session.ask(&query(&entity, &context));
            if recalled.as_ref().is_some_and(|step| step.weights_loaded) { bail!("a query opened the reader") }
            if recalled.as_ref().map(|step| step.surface.as_str()).unwrap_or("") != spoken {
                bail!("a corroborated proposal was not the decoded sentence")
            }
        } else {
            if after == "contradicted" { blocked += 1; }
            if asserted(&mut session, &entity, &context)? { bail!("an uncorroborated proposal was asserted") }
            println!("asserted false.");
        }
    }
    println!("admitted {admitted} of {}. exact {exact} of {}. exact is not the gate.", ROWS.len(), ROWS.len());
    println!("agreed {agreed}. clash blocked {blocked}.");
    println!("answer key admission false.");
    println!("clash before agreement true.");
    println!("agree repeats input false.");
    println!("documents parsed true. claims supplied false.");
    println!("reader released true.");
    println!("step 4 closed false.");
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the stand read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    println!("Checkpoint loaded: false. Forwards 0.");
    let mut preserved = 0usize;
    let mut unanswered = 0usize;
    let mut contradicted = 0usize;
    for row in ROWS {
        let Some((entity, context, relation, outcome, standing)) = neural_for(&session, row.entity) else {
            println!("stand `{}` arm {} not admitted.", row.sentence, row.arm);
            unanswered += 1;
            continue;
        };
        let recalled = session.ask(&query(&entity, &context));
        if recalled.as_ref().is_some_and(|step| step.weights_loaded) { bail!("structural recall loaded weights") }
        let surface = recalled.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
        let decision = recalled.as_ref().map(|step| step.decision).unwrap_or("none");
        if standing != "consistent" {
            if !surface.is_empty() { bail!("an uncorroborated proposal was asserted") }
            unanswered += 1;
            println!("stand `{}` arm {} standing {standing}. preserved false. recall {decision}. surface {surface}. asserted false.", row.sentence, row.arm);
            continue;
        }
        let spoken = spoken(&entity, &context, &relation, &outcome);
        if decision != "reconstructed" || surface != spoken { bail!("the restart did not preserve the corroborated proposal") }
        preserved += 1;
        println!("stand `{}` arm {} standing consistent. preserved true. recall {decision}. surface {surface}. recall forwards 0.", row.sentence, row.arm);
        if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") {
            println!("stored tuple is not the prepared sentence. denial not applied.");
            continue;
        }
        let denial = note(row.entity, "later", row.denial);
        if session.note_external(&denial).is_none() { bail!("the denial was not read") }
        let after = session.standing(row.entity, row.context, row.relation, row.outcome).unwrap_or("none").to_string();
        let again = session.ask(&query(row.entity, row.context));
        if again.as_ref().is_some_and(|step| !step.surface.is_empty()) || after != "contradicted" {
            bail!("a corroborated fact stayed asserted after the denial")
        }
        contradicted += 1;
        println!("contradiction standing {after}. contradicted true. recall after contradiction {}. surface {}. asserted false.", again.as_ref().map(|step| step.decision).unwrap_or("none"), again.as_ref().map(|step| step.surface.as_str()).unwrap_or(""));
    }
    println!("preserved {preserved}. unanswered {unanswered}. contradicted {contradicted}.");
    println!("reader opened false.");
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the stand reload held.");
    Ok(())
}

fn note(entity: &str, label: &str, line: &str) -> Vec<u8> {
    format!("{entity} {label}\n{line}\n").into_bytes()
}

fn neural_for(session: &Session, entity: &str) -> Option<(String, String, String, String, String)> {
    session.neural_facts().into_iter().find(|fact| fact.0 == entity)
}

fn split_fields(fields: &str) -> Option<(String, String, String, String)> {
    let mut parts = fields.split('|');
    let entity = parts.next()?.to_string();
    let context = parts.next()?.to_string();
    let relation = parts.next()?.to_string();
    let outcome = parts.next()?.to_string();
    if parts.next().is_some() || entity.is_empty() || context.is_empty() || outcome.is_empty() { return None }
    if relation != "is" && relation != "is not" { return None }
    Some((entity, context, relation, outcome))
}

fn query(entity: &str, context: &str) -> String {
    format!("what is {entity} at {context}")
}

fn spoken(entity: &str, context: &str, relation: &str, outcome: &str) -> String {
    if relation == "is" { format!("{entity} is {outcome} at {context}") } else { format!("{entity} is not {outcome} at {context}") }
}

fn asserted(session: &mut Session, entity: &str, context: &str) -> Result<bool> {
    let step = session.ask(&query(entity, context));
    if step.as_ref().is_some_and(|found| found.weights_loaded) { bail!("a query opened the reader") }
    Ok(step.as_ref().is_some_and(|found| !found.surface.is_empty()))
}

fn paraphrase_count(text: &str) -> Option<usize> {
    let key = "paraphrase semantic ";
    let rest = text.get(text.find(key)? + key.len()..)?;
    let digits: String = rest.chars().take_while(|byte| byte.is_ascii_digit()).collect();
    digits.parse().ok()
}

fn guard() -> Result<()> {
    if ROWS.len() != 4 { bail!("the sentence list moved") }
    let mut names = std::collections::BTreeSet::new();
    for row in ROWS {
        if row.sentence.len() > 32 || row.agree == row.sentence || row.clash == row.sentence || !row.agree.starts_with("the ") {
            bail!("a document repeats the input")
        }
        if structurally_parsed(row.sentence) { bail!("the parser reads a new sentence") }
        for word in [row.entity, row.context] {
            if !names.insert(word) { bail!("{word} repeated") }
            if uses_content(word) { bail!("{word} is in the spread lesson") }
            if HELD.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the held eight") }
            if FRESH.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the fresh eight") }
            if UNTOUCHED.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the untouched eight") }
            if RESERVED.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the reserved eight") }
            if wide().iter().chain(holdout().iter()).any(|held| held.entity == word || held.context == word) { bail!("{word} is in the wide set") }
            if lesson()?.iter().any(|held| held.entity == word || held.context == word) { bail!("{word} is in the own lesson") }
            if trained_sentences().iter().any(|line| line.split_whitespace().any(|found| found == word)) { bail!("{word} is in the base corpus") }
            if ["civet", "okapi", "bilby", "kudu", "saiga", "oribi", "coati", "fossa", "quoll", "swale", "butte", "gulch", "cirque", "corrie", "atoll", "oasis", "karoo", "voel", "ridge"].contains(&word) {
                bail!("{word} was already used")
            }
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
    fn the_new_words_are_new() {
        guard().unwrap();
        assert!(ROWS.iter().all(|row| row.agree != row.sentence));
    }

    #[test]
    fn a_determiner_is_not_the_input_and_a_different_entity_does_not_count() {
        let mut session = Session::blank();
        let row = &ROWS[0];
        assert!(session.admit_neural(row.entity, row.context, row.relation, row.outcome));
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("unverified"));
        assert!(session.note_external(&note(row.entity, "other", row.clash)).is_some());
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("unverified"));
        assert_eq!(session.standing_counts().0, 0);
        assert!(session.note_external(&note(row.entity, "field", row.agree)).is_some());
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("consistent"));
        assert_eq!(session.ask(&query(row.entity, row.context)).unwrap().surface, row.sentence);
    }

    #[test]
    fn a_different_context_does_not_block_the_later_file() {
        let mut session = Session::blank();
        let row = &ROWS[1];
        assert!(session.admit_neural(row.entity, row.context, row.relation, row.outcome));
        assert!(session.note_external(&note(row.entity, "other", row.clash)).is_some());
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("unverified"));
        assert!(session.note_external(&note(row.entity, "field", row.agree)).is_some());
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("consistent"));
    }

    #[test]
    fn an_outcome_clash_before_agreement_stays_blocked() {
        let mut session = Session::blank();
        let row = &ROWS[2];
        assert!(session.admit_neural(row.entity, row.context, row.relation, row.outcome));
        assert!(session.note_external(&note(row.entity, "other", row.clash)).is_some());
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("contradicted"));
        assert!(session.note_external(&note(row.entity, "field", row.agree)).is_some());
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("contradicted"));
        assert!(session.ask(&query(row.entity, row.context)).unwrap().surface.is_empty());
    }

    #[test]
    fn a_polarity_clash_before_agreement_stays_blocked() {
        let mut session = Session::blank();
        let row = &ROWS[3];
        assert!(session.admit_neural(row.entity, row.context, row.relation, row.outcome));
        assert!(session.note_external(&note(row.entity, "other", row.clash)).is_some());
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("contradicted"));
        assert!(session.note_external(&note(row.entity, "field", row.agree)).is_some());
        assert_eq!(session.standing(row.entity, row.context, row.relation, row.outcome), Some("contradicted"));
        assert!(session.ask(&query(row.entity, row.context)).unwrap().surface.is_empty());
    }
}
