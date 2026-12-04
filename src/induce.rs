//! v0.10.38 recurrence.
//! The examples are stored facts. The expected sentence is not in the grouping code.
//! A derived sentence is not stored. The reader is not opened.

use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const BEFORE: &str = "maslow_v0138_before.json";
const AFTER: &str = "maslow_v0138_after.json";
const SUPPORT: usize = 3;

pub(crate) fn install(session: &mut Session) -> Result<()> {
    for sentence in EXAMPLES {
        let (first, second) = slips(sentence);
        if session.note_external(&first).is_none() || session.note_external(&second).is_none() {
            bail!("an example was not stored: {sentence}");
        }
    }
    Ok(())
}

pub(crate) fn induction(session: &Session) -> (usize, Vec<String>) {
    let found = discover(session);
    (found.len(), predict(session, &found))
}

pub(crate) fn deny(session: &mut Session) -> Result<()> {
    let (denial, slip) = slips(DENIAL);
    if session.note_external(&denial).is_none() || session.note_external(&slip).is_none() {
        bail!("the denial was not stored");
    }
    Ok(())
}

pub fn run(dir: &Path) -> Result<()> {
    let root = dir.join("maslow_v0138_induce");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let exe = std::env::current_exe()?;
    println!("=== INDUCE v0.10.38 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "induce-read")?;
    println!("{read}");
    if !read.contains("PASS: the induce read held.") {
        bail!("induce read did not hold");
    }
    let reload = spawn(&exe, &root, "induce-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the induce reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") {
        bail!("induce reload did not hold");
    }
    println!("PASS: the induce protocol held. A recurring group is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut session = Session::blank();
    for sentence in EXAMPLES {
        let (first, second) = slips(sentence);
        if session.note_external(&first).is_none() || session.note_external(&second).is_none() {
            bail!("an example was not stored: {sentence}");
        }
        if session.note_external(&first).is_some() {
            bail!("the same document counted twice");
        }
    }
    let marker = format!("{ANCHOR}\nwitness");
    let marker_counted = session.note_external(marker.as_bytes()).is_some();
    if !marker_counted || session.live_witnesses(ANCHOR_ENTITY, ANCHOR_CONTEXT, "is", ANCHOR_OUTCOME) < 2 {
        bail!("the marker check did not reach the ledger");
    }
    let found = discover(&session);
    let predicted = predict(&session, &found);
    if !same_groups(&found, &[HOT, SHUT]) || predicted != vec![HELD_HOT.to_string(), HELD_SHUT.to_string()] || stored(&session, &predicted) {
        bail!("the groups were not the recurring ones: {} predictions {predicted:?}", show(&found));
    }
    let standing = session.standing(ANCHOR_ENTITY, ANCHOR_CONTEXT, "is", ANCHOR_OUTCOME).unwrap_or("absent").to_string();
    let records = session.record_count();
    session.save(&dir.join(BEFORE))?;
    let (denial, denial_slip) = slips(DENIAL);
    if session.note_external(&denial).is_none() || session.note_external(&denial_slip).is_none() {
        bail!("the denial was not stored");
    }
    let denied = discover(&session);
    let denied_predictions = predict(&session, &denied);
    if !same_groups(&denied, &[SHUT]) || denied_predictions != vec![HELD_SHUT.to_string()] || stored(&session, &denied_predictions) || session.facts().iter().any(|fact| fact.0 == ANCHOR_ENTITY && fact.3 == ANCHOR_OUTCOME) == false {
        bail!("the denial removed the wrong group: {}", show(&denied));
    }
    session.save(&dir.join(AFTER))?;
    println!("examples stored true. supplied rule document false.");
    println!("marker hash counted {marker_counted}. source independence false.");
    println!("recurring groups 2. pair below 3 false. singleton false.");
    println!("held-out {HELD_HOT}. held-out {HELD_SHUT}. stored false.");
    println!("foundation standing of the anchor {standing}. induction uses the live count, not that standing.");
    println!("denial withdraws the contradicted group only. the other group kept true. support facts kept true.");
    println!("records {records} before the denial. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the induce read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let before = Session::load(&dir.join(BEFORE))?;
    let after = Session::load(&dir.join(AFTER))?;
    let found = discover(&before);
    let predicted = predict(&before, &found);
    let denied = discover(&after);
    let denied_predictions = predict(&after, &denied);
    if !same_groups(&found, &[HOT, SHUT]) || predicted != vec![HELD_HOT.to_string(), HELD_SHUT.to_string()] || stored(&before, &predicted) || before.facts().iter().any(|fact| fact.2 == "rule") {
        bail!("reload did not recompute the groups from the facts");
    }
    if !same_groups(&denied, &[SHUT]) || denied_predictions != vec![HELD_SHUT.to_string()] || stored(&after, &denied_predictions) {
        bail!("reload kept the contradicted group");
    }
    println!("=== INDUCE RELOAD v0.10.38 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("before denial groups 2 predictions 2. after denial groups 1 predictions 1. rule document stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the induce reload held.");
    Ok(())
}

const ANCHOR: &str = "n0001 is hot at dawn";
const ANCHOR_ENTITY: &str = "n0001";
const ANCHOR_CONTEXT: &str = "dawn";
const ANCHOR_OUTCOME: &str = "hot";
const DENIAL: &str = "n0006 is not hot at dawn";
pub(crate) const HELD_HOT: &str = "n0005 is hot at dawn";
pub(crate) const HELD_SHUT: &str = "n0014 is shut at market";
const HOT: Group = Group { relation: "is", context: "dawn", outcome: "hot" };
const SHUT: Group = Group { relation: "is", context: "market", outcome: "shut" };

const EXAMPLES: [&str; 11] = [
    "n0001 is hot at dawn",
    "n0002 is hot at dawn",
    "n0003 is hot at dawn",
    "n0011 is shut at market",
    "n0012 is shut at market",
    "n0013 is shut at market",
    "n0031 is cold at storm",
    "n0032 is cold at storm",
    "n0021 is open at frost",
    "n0005 holds n0099 at dawn",
    "n0014 blocks n0098 at market",
];

#[derive(Clone, Debug, PartialEq, Eq)]
struct Group {
    relation: &'static str,
    context: &'static str,
    outcome: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Found {
    relation: String,
    context: String,
    outcome: String,
    entities: BTreeSet<String>,
}

fn discover(session: &Session) -> Vec<Found> {
    let facts = supported(session);
    let mut grouped: BTreeMap<(String, String, String), BTreeSet<String>> = BTreeMap::new();
    for fact in &facts {
        grouped.entry((fact.1.clone(), fact.2.clone(), fact.3.clone())).or_default().insert(fact.0.clone());
    }
    let mut found = Vec::new();
    for ((relation, context, outcome), entities) in grouped {
        if entities.len() < SUPPORT {
            continue;
        }
        if let Some(opposed) = oppose(&relation) {
            let denied = facts.iter().any(|fact| fact.1 == opposed && fact.2 == context && fact.3 == outcome);
            if denied {
                continue;
            }
        }
        found.push(Found { relation, context, outcome, entities });
    }
    found.sort();
    found
}

fn predict(session: &Session, found: &[Found]) -> Vec<String> {
    let facts = supported(session);
    let mut lines = Vec::new();
    for group in found {
        for fact in &facts {
            if fact.2 != group.context || group.entities.contains(&fact.0) {
                continue;
            }
            if contradicted(&facts, &fact.0, group) {
                continue;
            }
            lines.push(speak(&fact.0, &group.relation, &group.outcome, &group.context));
        }
    }
    lines.sort();
    lines.dedup();
    lines
}

fn supported(session: &Session) -> Vec<(String, String, String, String)> {
    session.facts().into_iter().filter(|fact| session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3) >= 2).map(|fact| (fact.0, fact.2, fact.1, fact.3)).collect()
}

fn oppose(relation: &str) -> Option<&'static str> {
    match relation {
        "is" => Some("is not"),
        "is not" => Some("is"),
        _ => None,
    }
}

fn contradicted(facts: &[(String, String, String, String)], entity: &str, group: &Found) -> bool {
    let Some(opposed) = oppose(&group.relation) else { return false };
    facts.iter().any(|fact| fact.0 == entity && fact.1 == opposed && fact.2 == group.context && fact.3 == group.outcome)
}

fn speak(entity: &str, relation: &str, outcome: &str, context: &str) -> String {
    let core = match relation {
        "is" => format!("{entity} is {outcome}"),
        "is not" => format!("{entity} is not {outcome}"),
        _ => format!("{entity} {relation} {outcome}"),
    };
    if context.is_empty() { core } else { format!("{core} at {context}") }
}

fn same_groups(found: &[Found], expected: &[Group]) -> bool {
    found.len() == expected.len()
        && expected.iter().all(|group| found.iter().any(|item| item.relation == group.relation && item.context == group.context && item.outcome == group.outcome && item.entities.len() >= SUPPORT))
}

fn stored(session: &Session, lines: &[String]) -> bool {
    session.facts().iter().any(|fact| lines.iter().any(|line| line == &speak(&fact.0, &fact.2, &fact.3, &fact.1) || session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| item == line)))
}

fn show(found: &[Found]) -> String {
    found.iter().map(|item| format!("{} {} at {} ({})", item.relation, item.outcome, item.context, item.entities.len())).collect::<Vec<_>>().join(", ")
}

fn slips(sentence: &str) -> (Vec<u8>, Vec<u8>) {
    let first = sentence.as_bytes().to_vec();
    let second = format!("separate page\n{sentence}\nnot a copy of the first page").into_bytes();
    (first, second)
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() {
        bail!("{command} failed: {text}");
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::{read, reload};

    #[test]
    fn a_recurring_group_is_recomputed_and_a_denial_removes_only_that_group() {
        let root = std::env::temp_dir().join(format!("maslow_v0138_induce_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
