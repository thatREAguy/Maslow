//! v0.10.134. The installed reader is not trained again.
//! The same eight sentences are read again. The answer is printed and is not an admission input.
//! A neural proposal is stored unverified. A document counts only when it parses to that same tuple.
//! A document that says something else does not. Step 4 is not closed.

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

struct Case {
    arm: &'static str,
    sentence: &'static str,
    entity: &'static str,
    context: &'static str,
    relation: &'static str,
    outcome: &'static str,
}

const CASES: &[Case] = &[
    Case { arm: "agree", sentence: "civet is white at swale", entity: "civet", context: "swale", relation: "is", outcome: "white" },
    Case { arm: "agree", sentence: "okapi is not black at butte", entity: "okapi", context: "butte", relation: "is not", outcome: "black" },
    Case { arm: "agree", sentence: "bilby is gray at gulch", entity: "bilby", context: "gulch", relation: "is", outcome: "gray" },
    Case { arm: "agree", sentence: "kudu is not dark at cirque", entity: "kudu", context: "cirque", relation: "is not", outcome: "dark" },
    Case { arm: "bare", sentence: "saiga is yellow at corrie", entity: "saiga", context: "corrie", relation: "is", outcome: "yellow" },
    Case { arm: "bare", sentence: "oribi is not blue at atoll", entity: "oribi", context: "atoll", relation: "is not", outcome: "blue" },
    Case { arm: "copy", sentence: "coati is green at oasis", entity: "coati", context: "oasis", relation: "is", outcome: "green" },
    Case { arm: "copy", sentence: "fossa is not orange at karoo", entity: "fossa", context: "karoo", relation: "is not", outcome: "orange" },
];

const LEDGER: &str = "maslow_v01134_ledger.json";
const ASIDE: &str = "ridge";

impl Case {
    fn gold(&self) -> String {
        format!("{}|{}|{}|{}", self.entity, self.context, self.relation, self.outcome)
    }
}

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01134_plain");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== PLAIN v0.10.134 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("The answer is not an admission input. A disagreeing document is not corroboration. Step 4 is not this command.");
    let read = spawn(&exe, &root, "plain-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains("trained false. file rewritten false. checkpoint frozen true.")
        || !read.contains("answer key admission false.")
        || !read.contains("route paraphrase not scored.")
        || !read.contains("mismatch accepted 0.")
        || !read.contains("unmatched consistent 0.")
        || !read.contains("claims supplied false.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the plain read held.")
    {
        bail!("plain read did not hold")
    }
    let reload = spawn(&exe, &root, "plain-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("reader opened false.")
        || !reload.contains("PASS: the plain reload held.")
    {
        bail!("plain reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("lifecycle recorded true. step 4 closed false.");
    println!("PASS: the plain protocol held. A document is not an answer key.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    guard()?;
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let before = std::fs::read(&path)?;
    let affirmative = CASES.iter().filter(|case| case.relation == "is").count();
    let negative = CASES.len() - affirmative;
    println!("trained false. file rewritten false. checkpoint frozen true.");
    println!("seated own true. blocks 1. window 32. parameters {LEADING_PARAMETERS}.");
    println!("sentences {}. affirmative {affirmative}. negative {negative}.", CASES.len());
    println!("same sentences as batch. outcome shared true. entity new true. context new true.");
    println!("answer key admission false.");
    println!("route paraphrase not scored.");
    let mut session = Session::blank();
    let mut admitted = 0usize;
    let mut exact = 0usize;
    let mut matched = 0usize;
    let mut unmatched = 0usize;
    let mut unsupported = 0usize;
    let mut copies = 0usize;
    let mut singles = 0usize;
    let mut witnessed = 0usize;
    for case in CASES {
        let turn = live_sentence(&mut session, &path, mode, case.sentence)?;
        if std::fs::read(&path)? != before { bail!("the installed file changed") }
        if turn.parameters != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
        let gold = case.gold();
        let hit = turn.fields == gold;
        if hit { exact += 1; }
        println!(
            "plain `{}` arm {} decoded {} gold {gold} exact {hit}. forwards {}.",
            case.sentence, case.arm, turn.fields, turn.forwards
        );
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
        let earlier = session.ask(&query(&entity, &context));
        if earlier.as_ref().is_some_and(|step| step.weights_loaded) { bail!("a query opened the reader") }
        let asserted = earlier.as_ref().is_some_and(|step| !step.surface.is_empty());
        println!("standing unverified. query before evidence refused. asserted {asserted}.");
        if asserted { bail!("an unverified proposal was asserted") }
        let consistent_before = session.standing_counts().0;
        let mismatch = mismatch_bytes(&entity, &relation, &outcome);
        let mismatch_read = session.note_external(&mismatch).is_some();
        let after_mismatch = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none");
        if after_mismatch != "unverified" || session.standing_counts().0 != consistent_before {
            bail!("a disagreeing document corroborated a proposal")
        }
        println!("mismatch parsed {mismatch_read}. mismatch accepted false.");
        if case.arm == "bare" {
            unsupported += 1;
            println!("match not offered. unsupported true. documents applied false.");
            continue;
        }
        let north = file_bytes(&entity, "north", case.sentence);
        if session.note_external(&north).is_none() { bail!("the sentence file was not read") }
        let agreed = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none");
        if agreed == "unverified" {
            if session.standing_counts().0 != consistent_before { bail!("a disagreeing sentence became a fact") }
            let written = session.ask(&query(case.entity, case.context));
            if written.as_ref().is_some_and(|step| !step.surface.is_empty()) { bail!("the written sentence was asserted without agreement") }
            unmatched += 1;
            println!("sentence matched false. proposal accepted false.");
            continue;
        }
        if agreed != "consistent" { bail!("the sentence file left the proposal {agreed}") }
        matched += 1;
        if session.note_external(&north).is_some() { bail!("a copy counted") }
        copies += 1;
        println!("sentence matched true. copy counted false.");
        if case.arm == "copy" {
            let witnesses = session.live_witnesses(&entity, &context, &relation, &outcome);
            if witnesses != 1 { bail!("a duplicate changed the witness count") }
            singles += 1;
            println!("witnesses {witnesses}. second file false. standing consistent.");
            continue;
        }
        let south = file_bytes(&entity, "south", case.sentence);
        if session.note_external(&south).is_none() { bail!("the second document was not read") }
        let witnesses = session.live_witnesses(&entity, &context, &relation, &outcome);
        let standing = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none");
        if witnesses != 2 || standing != "consistent" { bail!("a distinct second file did not stay consistent") }
        witnessed += 1;
        println!("witnesses {witnesses}. standing {standing}.");
    }
    let (consistent, contradicted, unverified, _) = session.standing_counts();
    if consistent != matched || contradicted != 0 { bail!("the ledger accepted a row the documents did not agree with") }
    println!("admitted {admitted} of {}. exact {exact} of {}. exact is not the gate.", CASES.len(), CASES.len());
    println!("mismatch accepted 0.");
    println!("sentence matched {matched}. sentence unmatched {unmatched}.");
    println!("unmatched consistent 0.");
    println!("unsupported {unsupported} of 2. duplicate rejected {copies}. single witness {singles} of 2. second witness {witnessed}.");
    println!("consistent {consistent}. contradicted {contradicted}. unverified {unverified}.");
    println!("answer key admission false.");
    println!("documents parsed {}. claims supplied false.", if copies + unmatched + unsupported > 0 { "true" } else { "false" });
    println!("reader released true.");
    println!("step 4 closed false.");
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the plain read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    println!("Checkpoint loaded: false. Forwards 0.");
    let mut preserved = 0usize;
    let mut uncorroborated = 0usize;
    let mut contradicted = 0usize;
    for case in CASES {
        let Some((entity, context, relation, outcome, standing)) = neural_for(&session, case.entity) else {
            println!("plain `{}` arm {} not admitted.", case.sentence, case.arm);
            continue;
        };
        let standing = standing.as_str();
        let recalled = session.ask(&query(&entity, &context));
        if recalled.as_ref().is_some_and(|step| step.weights_loaded) { bail!("structural recall loaded weights") }
        let surface = recalled.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
        let decision = recalled.as_ref().map(|step| step.decision).unwrap_or("none");
        if standing == "unverified" {
            if !surface.is_empty() { bail!("an uncorroborated proposal was asserted") }
            let written = session.ask(&query(case.entity, case.context));
            if written.as_ref().is_some_and(|step| !step.surface.is_empty()) { bail!("a written sentence was asserted without agreement") }
            uncorroborated += 1;
            println!("plain `{}` arm {} standing unverified. preserved false. recall {decision}. surface {surface}. asserted false.", case.sentence, case.arm);
            continue;
        }
        let spoken = spoken(&entity, &context, &relation, &outcome);
        if standing != "consistent" || decision != "reconstructed" || surface != spoken {
            bail!("the restart did not preserve the corroborated proposal")
        }
        preserved += 1;
        println!("plain `{}` arm {} standing consistent. preserved true. recall {decision}. surface {surface}. recall forwards 0.", case.sentence, case.arm);
        if case.arm == "copy" {
            let witnesses = session.live_witnesses(&entity, &context, &relation, &outcome);
            if witnesses != 1 { bail!("a duplicate became a second witness") }
            println!("contradicted false. witnesses {witnesses}.");
            continue;
        }
        if case.arm != "agree" { bail!("a bare proposal was stored as a fact") }
        let west = file_bytes(&entity, "west", &opposed(&entity, &context, &relation, &outcome));
        if session.note_external(&west).is_none() { bail!("the contradiction was not read") }
        let after = session.standing(&entity, &context, &relation, &outcome).unwrap_or("none").to_string();
        let again = session.ask(&query(&entity, &context));
        let asserted = again.as_ref().is_some_and(|step| !step.surface.is_empty());
        if after != "contradicted" || asserted { bail!("a contradicted fact was asserted") }
        contradicted += 1;
        println!("contradiction standing {after}. contradicted true. recall after contradiction {}. surface {}. asserted false.", again.as_ref().map(|step| step.decision).unwrap_or("none"), again.as_ref().map(|step| step.surface.as_str()).unwrap_or(""));
    }
    println!("preserved {preserved}. uncorroborated {uncorroborated}. contradicted {contradicted}.");
    println!("reader opened false.");
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the plain reload held.");
    Ok(())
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

fn opposed(entity: &str, context: &str, relation: &str, outcome: &str) -> String {
    if relation == "is" { format!("{entity} is not {outcome} at {context}") } else { format!("{entity} is {outcome} at {context}") }
}

fn mismatch_bytes(entity: &str, relation: &str, outcome: &str) -> Vec<u8> {
    format!("{entity} aside\n{}\n", spoken(entity, ASIDE, relation, outcome)).into_bytes()
}

fn file_bytes(entity: &str, label: &str, line: &str) -> Vec<u8> {
    format!("{entity} {label}\n{line}\n").into_bytes()
}

fn guard() -> Result<()> {
    if CASES.len() != 8 { bail!("the sentence list moved") }
    if CASES.iter().filter(|case| case.arm == "agree").count() != 4 { bail!("the agree arm moved") }
    if CASES.iter().filter(|case| case.arm == "bare").count() != 2 { bail!("the bare arm moved") }
    if CASES.iter().filter(|case| case.arm == "copy").count() != 2 { bail!("the copy arm moved") }
    if CASES.iter().filter(|case| case.relation == "is").count() != 4 { bail!("the list is not balanced") }
    if ASIDE == "at" { bail!("the mismatch context is the closed word") }
    let mut entities = std::collections::BTreeSet::new();
    let mut contexts = std::collections::BTreeSet::new();
    for case in CASES {
        if case.sentence.len() > 32 { bail!("a sentence does not fit the window") }
        if case.context == ASIDE { bail!("the mismatch context is in a sentence") }
        if structurally_parsed(case.sentence) { bail!("the parser reads a sealed sentence") }
        if !entities.insert(case.entity) || !contexts.insert(case.context) { bail!("a sealed word repeated") }
        for word in [case.entity, case.context] {
            if uses_content(word) { bail!("{word} is in the spread lesson") }
            if HELD.iter().any(|row| row.entity == word || row.context == word) { bail!("{word} is in the held eight") }
            if FRESH.iter().any(|row| row.entity == word || row.context == word) { bail!("{word} is in the fresh eight") }
            if UNTOUCHED.iter().any(|row| row.entity == word || row.context == word) { bail!("{word} is in the untouched eight") }
            if RESERVED.iter().any(|row| row.entity == word || row.context == word) { bail!("{word} is in the reserved eight") }
            if wide().iter().chain(holdout().iter()).any(|row| row.entity == word || row.context == word) { bail!("{word} is in the wide set") }
            if lesson()?.iter().any(|row| row.entity == word || row.context == word) { bail!("{word} is in the own lesson") }
            if trained_sentences().iter().any(|line| line.split_whitespace().any(|found| found == word)) { bail!("{word} is in the base corpus") }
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
    fn the_same_words_stay_new() {
        guard().unwrap();
        assert!(CASES.iter().any(|case| case.sentence.contains("okapi")));
    }

    #[test]
    fn a_wrong_proposal_is_not_accepted_by_the_sentence() {
        let mut session = Session::blank();
        assert!(session.admit_neural("okapi", "at", "is not", "black"));
        assert_eq!(session.standing("okapi", "at", "is not", "black"), Some("unverified"));
        assert!(session.ask("what is okapi at at").unwrap().surface.is_empty());
        assert!(session.note_external(&mismatch_bytes("okapi", "is not", "black")).is_some());
        assert_eq!(session.standing("okapi", "at", "is not", "black"), Some("unverified"));
        assert_eq!(session.standing("okapi", ASIDE, "is not", "black"), Some("unverified"));
        assert_eq!(session.standing_counts().0, 0);
        let sentence = file_bytes("okapi", "north", "okapi is not black at butte");
        assert!(session.note_external(&sentence).is_some());
        assert!(session.note_external(&sentence).is_none());
        assert_eq!(session.standing("okapi", "at", "is not", "black"), Some("unverified"));
        assert_eq!(session.standing("okapi", "butte", "is not", "black"), Some("unverified"));
        assert!(session.ask("what is okapi at butte").unwrap().surface.is_empty());
        assert!(session.ask("what is okapi at at").unwrap().surface.is_empty());
        assert_eq!(session.standing_counts().0, 0);
    }

    #[test]
    fn a_matching_file_keeps_and_a_later_denial_blocks() {
        let mut session = Session::blank();
        assert!(session.admit_neural("civet", "swale", "is", "white"));
        assert!(session.note_external(&mismatch_bytes("civet", "is", "white")).is_some());
        assert_eq!(session.standing("civet", "swale", "is", "white"), Some("unverified"));
        let north = file_bytes("civet", "north", "civet is white at swale");
        assert!(session.note_external(&north).is_some());
        assert!(session.note_external(&north).is_none());
        assert_eq!(session.standing("civet", "swale", "is", "white"), Some("consistent"));
        assert_eq!(session.live_witnesses("civet", "swale", "is", "white"), 1);
        assert_eq!(session.ask("what is civet at swale").unwrap().surface, "civet is white at swale");
        assert!(session.note_external(&file_bytes("civet", "south", "civet is white at swale")).is_some());
        assert_eq!(session.live_witnesses("civet", "swale", "is", "white"), 2);
        let west = file_bytes("civet", "west", &opposed("civet", "swale", "is", "white"));
        assert!(session.note_external(&west).is_some());
        assert_eq!(session.standing("civet", "swale", "is", "white"), Some("contradicted"));
        assert!(session.ask("what is civet at swale").unwrap().surface.is_empty());
    }
}
