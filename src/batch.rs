//! v0.10.133. The installed reader is not trained again.
//! Eight sealed sentences go through the live route. The sentences were not in the lesson.
//! Four are corroborated and then contradicted. Two are left unsupported. Two are offered a duplicate.
//! A decoded tuple is not handed to the ledger as a claim. Step 4 is not closed.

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
    Case { arm: "keep", sentence: "civet is white at swale", entity: "civet", context: "swale", relation: "is", outcome: "white" },
    Case { arm: "keep", sentence: "okapi is not black at butte", entity: "okapi", context: "butte", relation: "is not", outcome: "black" },
    Case { arm: "keep", sentence: "bilby is gray at gulch", entity: "bilby", context: "gulch", relation: "is", outcome: "gray" },
    Case { arm: "keep", sentence: "kudu is not dark at cirque", entity: "kudu", context: "cirque", relation: "is not", outcome: "dark" },
    Case { arm: "bare", sentence: "saiga is yellow at corrie", entity: "saiga", context: "corrie", relation: "is", outcome: "yellow" },
    Case { arm: "bare", sentence: "oribi is not blue at atoll", entity: "oribi", context: "atoll", relation: "is not", outcome: "blue" },
    Case { arm: "copy", sentence: "coati is green at oasis", entity: "coati", context: "oasis", relation: "is", outcome: "green" },
    Case { arm: "copy", sentence: "fossa is not orange at karoo", entity: "fossa", context: "karoo", relation: "is not", outcome: "orange" },
];

const LEDGER: &str = "maslow_v01133_ledger.json";

impl Case {
    fn gold(&self) -> String {
        format!("{}|{}|{}|{}", self.entity, self.context, self.relation, self.outcome)
    }

    fn query(&self) -> String {
        format!("what is {} at {}", self.entity, self.context)
    }

    fn opposed(&self) -> String {
        if self.relation == "is" {
            format!("{} is not {} at {}", self.entity, self.outcome, self.context)
        } else {
            format!("{} is {} at {}", self.entity, self.outcome, self.context)
        }
    }

    fn north(&self) -> Vec<u8> {
        format!("{} north\n{}\n", self.entity, self.sentence).into_bytes()
    }

    fn south(&self) -> Vec<u8> {
        format!("{} south\n{}\n", self.entity, self.sentence).into_bytes()
    }

    fn west(&self) -> Vec<u8> {
        format!("{} west\n{}\n", self.entity, self.opposed()).into_bytes()
    }
}

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01133_batch");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(OWN_FILE);
    std::fs::copy(&installed, &stored)?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== BATCH v0.10.133 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Eight sealed sentences. A duplicate is not a second witness. An unsupported proposal is not a fact. Step 4 is not this command.");
    let read = spawn(&exe, &root, "batch-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&stored)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains("trained false. file rewritten false. checkpoint frozen true.")
        || !read.contains("route paraphrase not scored.")
        || !read.contains("claims supplied false.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the batch read held.")
    {
        bail!("batch read did not hold")
    }
    let reload = spawn(&exe, &root, "batch-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("reader opened false.") || !reload.contains("PASS: the batch reload held.") {
        bail!("batch reload did not hold")
    }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("lifecycle recorded true. step 4 closed false.");
    println!("PASS: the batch protocol held. A sealed batch is not the frozen table.");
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
    println!("outcome shared true. entity new true. context new true.");
    println!("route paraphrase not scored.");
    let mut session = Session::blank();
    let mut acquired = 0usize;
    let mut unsupported = 0usize;
    let mut copies = 0usize;
    let mut singles = 0usize;
    for case in CASES {
        let turn = live_sentence(&mut session, &path, mode, case.sentence)?;
        if std::fs::read(&path)? != before { bail!("the installed file changed") }
        if turn.parameters != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
        let gold = case.gold();
        let hit = turn.route == "neural" && turn.fields == gold && turn.forwards > 0;
        println!(
            "batch `{}` arm {} decoded {} gold {gold} acquired {hit}. forwards {}.",
            case.sentence, case.arm, turn.fields, turn.forwards
        );
        if !hit {
            println!("neural proposal admitted 0.");
            continue;
        }
        let mut parts = turn.fields.split('|');
        let (entity, context, relation, outcome) = (parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""));
        if !session.admit_neural(entity, context, relation, outcome) { bail!("the decoded reading was not admitted") }
        if session.standing(case.entity, case.context, case.relation, case.outcome) != Some("unverified") {
            bail!("a neural proposal was stored as a fact")
        }
        let earlier = session.ask(&case.query());
        let asserted = earlier.as_ref().is_some_and(|step| !step.surface.is_empty());
        println!("standing unverified. query before evidence refused. asserted {asserted}.");
        if asserted { bail!("an unverified proposal was asserted") }
        acquired += 1;
        if case.arm == "bare" {
            unsupported += 1;
            println!("unsupported true. documents applied false. copy not offered.");
            continue;
        }
        let north = case.north();
        if session.note_external(&north).is_none() { bail!("the first document was not read") }
        let one = session.standing(case.entity, case.context, case.relation, case.outcome).unwrap_or("none");
        println!("one file standing {one}.");
        if one != "consistent" { bail!("one file did not corroborate a neural proposal") }
        if session.note_external(&north).is_some() { bail!("a copy counted") }
        copies += 1;
        println!("copy counted false.");
        if case.arm == "copy" {
            let witnesses = session.live_witnesses(case.entity, case.context, case.relation, case.outcome);
            if witnesses != 1 { bail!("a duplicate changed the witness count") }
            singles += 1;
            println!("witnesses {witnesses}. second file false. standing consistent.");
            continue;
        }
        let south = case.south();
        if session.note_external(&south).is_none() { bail!("the second document was not read") }
        let witnesses = session.live_witnesses(case.entity, case.context, case.relation, case.outcome);
        let standing = session.standing(case.entity, case.context, case.relation, case.outcome).unwrap_or("none");
        if witnesses != 2 || standing != "consistent" { bail!("a distinct second file did not stay consistent") }
        println!("witnesses {witnesses}. standing {standing}.");
    }
    println!("acquired {acquired} of {}. unsupported {unsupported} of 2. duplicate rejected {copies}. single witness {singles} of 2.", CASES.len());
    println!("documents parsed {}. claims supplied false.", if copies > 0 { "true" } else { "false" });
    println!("reader released true.");
    println!("step 4 closed false.");
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the batch read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(LEDGER))?;
    println!("Checkpoint loaded: false. Forwards 0.");
    let mut preserved = 0usize;
    let mut unsupported = 0usize;
    let mut contradicted = 0usize;
    for case in CASES {
        let standing = session.standing(case.entity, case.context, case.relation, case.outcome).unwrap_or("none").to_string();
        if standing == "none" {
            println!("batch `{}` arm {} not acquired.", case.sentence, case.arm);
            continue;
        }
        let recalled = session.ask(&case.query());
        let surface = recalled.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
        let decision = recalled.as_ref().map(|step| step.decision).unwrap_or("none");
        if recalled.as_ref().is_some_and(|step| step.weights_loaded) { bail!("structural recall loaded weights") }
        if case.arm == "bare" {
            let asserted = !surface.is_empty();
            if standing != "unverified" || asserted { bail!("an unsupported proposal was kept as a fact") }
            unsupported += 1;
            println!("batch `{}` arm bare standing {standing}. preserved false. recall {decision}. surface {surface}. asserted false. unsupported true.", case.sentence);
            continue;
        }
        if standing != "consistent" || decision != "reconstructed" || surface != case.sentence {
            bail!("the restart did not preserve {}", case.sentence)
        }
        preserved += 1;
        println!("batch `{}` arm {} standing {standing}. preserved true. recall {decision}. surface {surface}. recall forwards 0.", case.sentence, case.arm);
        if case.arm == "copy" {
            let witnesses = session.live_witnesses(case.entity, case.context, case.relation, case.outcome);
            if witnesses != 1 { bail!("a duplicate became a second witness") }
            println!("contradicted false. witnesses {witnesses}.");
            continue;
        }
        let west = case.west();
        if session.note_external(&west).is_none() { bail!("the contradiction was not read") }
        let after = session.standing(case.entity, case.context, case.relation, case.outcome).unwrap_or("none").to_string();
        let again = session.ask(&case.query());
        let asserted = again.as_ref().is_some_and(|step| !step.surface.is_empty());
        if after != "contradicted" || asserted { bail!("a contradicted fact was asserted") }
        contradicted += 1;
        println!("contradiction standing {after}. contradicted true. recall after contradiction {}. surface {}. asserted false.", again.as_ref().map(|step| step.decision).unwrap_or("none"), again.as_ref().map(|step| step.surface.as_str()).unwrap_or(""));
    }
    println!("preserved {preserved}. unsupported still {unsupported}. contradicted {contradicted}.");
    println!("reader opened false.");
    session.save(&dir.join(LEDGER))?;
    println!("PASS: the batch reload held.");
    Ok(())
}

fn guard() -> Result<()> {
    let seen = CASES.len();
    if seen != 8 { bail!("the sealed batch moved") }
    if CASES.iter().filter(|case| case.arm == "keep").count() != 4 { bail!("the keep arm moved") }
    if CASES.iter().filter(|case| case.arm == "bare").count() != 2 { bail!("the bare arm moved") }
    if CASES.iter().filter(|case| case.arm == "copy").count() != 2 { bail!("the copy arm moved") }
    if CASES.iter().filter(|case| case.relation == "is").count() != 4 { bail!("the batch is not balanced") }
    let mut entities = std::collections::BTreeSet::new();
    let mut contexts = std::collections::BTreeSet::new();
    for case in CASES {
        if case.sentence.len() > 32 { bail!("a sentence does not fit the window") }
        if structurally_parsed(case.sentence) || structurally_parsed(&case.opposed()) { bail!("the parser reads a sealed sentence") }
        if !entities.insert(case.entity) || !contexts.insert(case.context) { bail!("a sealed word repeated") }
        if case.entity == "quoll" || case.context == "voel" { bail!("the walk sentence was reused") }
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
    fn the_sealed_words_are_new() {
        guard().unwrap();
        assert!(CASES.iter().any(|case| case.relation == "is not"));
        assert!(CASES.iter().all(|case| ["white", "black", "gray", "dark", "yellow", "blue", "green", "orange"].contains(&case.outcome)));
    }

    #[test]
    fn each_arm_follows_the_ledger() {
        let mut session = Session::blank();
        for case in CASES {
            assert!(session.admit_neural(case.entity, case.context, case.relation, case.outcome));
            assert_eq!(session.standing(case.entity, case.context, case.relation, case.outcome), Some("unverified"));
            assert!(session.ask(&case.query()).unwrap().surface.is_empty());
            if case.arm == "bare" {
                continue;
            }
            let north = case.north();
            assert!(session.note_external(&north).is_some());
            assert_eq!(session.standing(case.entity, case.context, case.relation, case.outcome), Some("consistent"));
            assert!(session.note_external(&north).is_none());
            if case.arm == "copy" {
                assert_eq!(session.live_witnesses(case.entity, case.context, case.relation, case.outcome), 1);
                assert_eq!(session.ask(&case.query()).unwrap().surface, case.sentence);
                continue;
            }
            assert!(session.note_external(&case.south()).is_some());
            assert_eq!(session.live_witnesses(case.entity, case.context, case.relation, case.outcome), 2);
            assert!(session.note_external(&case.west()).is_some());
            assert_eq!(session.standing(case.entity, case.context, case.relation, case.outcome), Some("contradicted"));
            assert!(session.ask(&case.query()).unwrap().surface.is_empty());
        }
    }
}
