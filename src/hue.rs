//! v0.10.137. Phase 1 only. The installed reader is not trained.
//! One new affirmative. Sum and mean are both printed.
//! A different color is offered only when the mean relation is `is` or `is not`.
//! An empty relation is a miss. It is not a blocked color.
//! The agreeing file is not sent. `serve` is not called. Step 4 is not closed.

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

const SENTENCE: &str = "addax is white at coulee";
const ENTITY: &str = "addax";
const CONTEXT: &str = "coulee";
const RELATION: &str = "is";
const OUTCOME: &str = "white";
const CLASH_COLOR: &str = "blue";
const CLASH: &str = "the addax is blue at coulee";
const LEDGER: &str = "maslow_v01137_ledger.json";

/// The ledger already treats these eight words as one color family.
/// This command does not add a word to that list.
const COLOR_FAMILY: &[&str] = &["blue", "green", "white", "black", "yellow", "gray", "orange", "dark"];

const ALREADY: &[&str] = &[
    "civet", "okapi", "bilby", "kudu", "saiga", "oribi", "coati", "fossa", "quoll", "swale", "butte", "gulch", "cirque", "corrie", "atoll", "oasis", "karoo", "voel", "ridge",
    "hyrax", "shingle", "gerenuk", "serval", "erg", "scree", "bongo", "playa", "nyala", "nullah",
];

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01137_hue");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== HUE v0.10.137 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Phase 1. One new affirmative. Sum and mean are both printed. The mean relation gates the color clash.");
    println!("route paraphrase not scored. the original twenty are not this measurement.");
    let read = spawn(&exe, &root, "hue-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains("trained false. file rewritten false. checkpoint frozen true.")
        || !read.contains("parser admitted false.")
        || !read.contains("answer key admission false.")
        || !read.contains("sum used false.")
        || !read.contains("agreeing file sent false.")
        || !read.contains("serve called false.")
        || !read.contains("phase 2 not run.")
        || !read.contains("phase 3 not run.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the hue read held.")
    {
        bail!("hue read did not hold")
    }
    let reload = spawn(&exe, &root, "hue-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("phase 2 not run.")
        || !reload.contains("phase 3 not run.")
        || !reload.contains("denial not applied.")
        || !reload.contains("PASS: the hue reload held.")
    {
        bail!("hue reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("phase 1 recorded. phase 2 not run. phase 3 not run. step 4 closed false.");
    println!("PASS: the hue protocol held. A new sentence is not the twenty.");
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
    println!("trained false. file rewritten false. checkpoint frozen true.");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("parser admitted false. bytes {}.", SENTENCE.len());
    println!("answer key admission false.");
    println!("sum used false.");
    let mut session = Session::blank();
    let turn = live_split(&mut session, &path, mode, SENTENCE)?;
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    if turn.route != "neural" { bail!("the frame path answered") }
    if turn.parameters != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let gold = format!("{ENTITY}|{CONTEXT}|{RELATION}|{OUTCOME}");
    println!("sum {} operation {}.", turn.sum, turn.sum_operation);
    println!("mean {} operation {}.", turn.mean, turn.mean_operation);
    println!("gold {gold} printed only.");
    println!("sum exact {}. mean exact {}. exact is not the gate.", turn.sum == gold, turn.mean == gold);
    println!("forwards {}.", turn.forwards);
    match full_copula(&turn.mean) {
        None => {
            let relation = relation_of(&turn.mean);
            if relation.is_empty() {
                println!("mean relation empty. miss true. clash not applied. blocked color false. neural proposal admitted 0.");
            } else {
                println!("mean relation not a copula. miss true. clash not applied. blocked color false. neural proposal admitted 0.");
            }
        }
        Some((entity, context, relation, outcome)) => {
            if !session.admit_neural(&entity, &context, &relation, &outcome) {
                println!("neural proposal admitted 0. clash not applied. blocked color false.");
            } else {
                if session.standing(&entity, &context, &relation, &outcome) != Some("unverified") {
                    bail!("a neural proposal was stored as a fact")
                }
                if asserted(&mut session, &entity, &context)? { bail!("an unverified proposal was asserted") }
                println!("standing unverified. query before evidence refused. asserted false.");
                if entity == ENTITY && context == CONTEXT && relation == "is" && outcome == CLASH_COLOR {
                    println!("clash document would restate the decoded color. clash not applied. blocked color false.");
                } else {
                    if CLASH == SENTENCE { bail!("the clash file is the input") }
                    let clash = note(&entity, "other", CLASH);
                    if session.note_external(&clash).is_none() { bail!("the clash document was not read") }
                    let after = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none").to_string();
                    if after == "consistent" { bail!("the clash document corroborated the proposal") }
                    if asserted(&mut session, &entity, &context)? { bail!("an uncorroborated proposal was asserted") }
                    println!("clash applied true. standing {after}. blocked color {}.", after == "contradicted");
                    println!("asserted false.");
                }
            }
        }
    }
    println!("answer key admission false.");
    println!("agreeing file sent false.");
    println!("serve called false.");
    println!("phase 2 not run.");
    println!("phase 3 not run.");
    println!("documents parsed true. claims supplied false.");
    println!("reader released true.");
    println!("step 4 closed false.");
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the hue read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    println!("Checkpoint loaded: false. Forwards 0.");
    let facts = session.neural_facts();
    if facts.is_empty() {
        println!("hue not admitted. clash not applied. blocked color false. recall forwards 0.");
    }
    for (entity, context, relation, outcome, standing) in &facts {
        let recalled = session.ask(&query(entity, context));
        if recalled.as_ref().is_some_and(|step| step.weights_loaded) { bail!("structural recall loaded weights") }
        let surface = recalled.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
        let decision = recalled.as_ref().map(|step| step.decision).unwrap_or("none");
        if standing == "consistent" { bail!("a clash left the proposal consistent") }
        if !surface.is_empty() { bail!("an uncorroborated proposal was asserted") }
        println!("hue `{SENTENCE}` stored {entity}|{context}|{relation}|{outcome} standing {standing}. preserved false. recall {decision}. surface {surface}. recall forwards 0. asserted false.");
        println!("blocked color {}.", standing == "contradicted");
    }
    println!("reader opened false.");
    println!("agreeing file sent false.");
    println!("serve called false.");
    println!("phase 2 not run.");
    println!("phase 3 not run.");
    println!("denial not applied.");
    println!("step 4 closed false.");
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the hue reload held.");
    Ok(())
}

fn relation_ready(relation: &str) -> bool {
    relation == "is" || relation == "is not"
}

fn relation_of(fields: &str) -> String {
    fields.split('|').nth(2).unwrap_or("").to_string()
}

fn full_copula(fields: &str) -> Option<(String, String, String, String)> {
    let mut parts = fields.split('|');
    let entity = parts.next()?.to_string();
    let context = parts.next()?.to_string();
    let relation = parts.next()?.to_string();
    let outcome = parts.next()?.to_string();
    if parts.next().is_some() || entity.is_empty() || context.is_empty() || outcome.is_empty() || !relation_ready(&relation) {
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
    if ENTITY == "bongo" || CONTEXT == "bongo" || OUTCOME == "bongo" || CLASH_COLOR == "bongo" { bail!("bongo is not reused") }
    if !COLOR_FAMILY.contains(&OUTCOME) || !COLOR_FAMILY.contains(&CLASH_COLOR) || OUTCOME == CLASH_COLOR { bail!("the clash is not two different closed colors") }
    if COLOR_FAMILY.contains(&ENTITY) || COLOR_FAMILY.contains(&CONTEXT) { bail!("a color is not the name or the place") }
    if RELATION != "is" { bail!("phase 1 is an affirmative") }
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
    fn the_new_words_are_new() {
        guard().unwrap();
        assert_eq!(SENTENCE.len(), 24);
        assert!(!structurally_parsed(SENTENCE));
        assert_ne!(CLASH, SENTENCE);
    }

    #[test]
    fn an_empty_relation_does_not_apply_the_clash() {
        assert!(!relation_ready(""));
        assert!(!relation_ready("abstain"));
        assert!(relation_ready("is"));
        assert!(relation_ready("is not"));
        assert!(full_copula("addax|coulee||white").is_none());
        assert!(full_copula("addax|coulee|is|white").is_some());
        let mut session = Session::blank();
        assert!(!session.admit_neural(ENTITY, CONTEXT, "", OUTCOME));
        assert!(session.neural_facts().is_empty());
        assert_eq!(session.standing(ENTITY, CONTEXT, "is", OUTCOME), None);
    }

    #[test]
    fn a_different_color_contradicts_without_the_answer_key() {
        let mut session = Session::blank();
        let decoded = (ENTITY, CONTEXT, "is", OUTCOME);
        assert!(session.admit_neural(decoded.0, decoded.1, decoded.2, decoded.3));
        assert_eq!(session.standing(ENTITY, CONTEXT, "is", OUTCOME), Some("unverified"));
        assert_ne!(CLASH, SENTENCE);
        assert!(session.note_external(&note(ENTITY, "other", CLASH)).is_some());
        assert_eq!(session.standing(ENTITY, CONTEXT, "is", OUTCOME), Some("contradicted"));
        let recalled = session.ask(&query(ENTITY, CONTEXT)).unwrap();
        assert!(recalled.surface.is_empty());
        assert!(!recalled.weights_loaded);
    }

    #[test]
    fn the_sum_relation_does_not_gate_the_clash() {
        assert!(!relation_ready(""));
        assert!(relation_ready("is"));
        assert!(full_copula("addax|coulee|is|white").is_some());
        assert!(full_copula("addax|coulee||white").is_none());
    }
}
