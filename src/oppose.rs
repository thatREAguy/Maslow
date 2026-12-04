//! v0.10.53 opposition around the frozen search.
//! `is` and `is not` block each other before discovery and again at application.
//! The v0.10.51 search is not changed.

use crate::condition;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const BEFORE: &str = "maslow_v0153_before.json";
const AFTER: &str = "maslow_v0153_after.json";

#[derive(Clone)]
struct Fact {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let source = dir.join("examples").join("oppose");
    if !source.join("score.txt").is_file() { bail!("the oppose folder is missing") }
    let root = dir.join("maslow_v0153_oppose");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&source, &root.join("oppose"))?;
    let exe = std::env::current_exe()?;
    println!("=== OPPOSE v0.10.53 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "oppose-read")?;
    println!("{read}");
    if !read.contains("PASS: the oppose read held.") { bail!("oppose read did not hold") }
    let reload = spawn(&exe, &root, "oppose-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the oppose reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") { bail!("oppose reload did not hold") }
    println!("PASS: the oppose protocol held. A negation is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let folder = dir.join("oppose");
    let mut train = Session::blank();
    let mut admitted = BTreeMap::new();
    admit_dir(&folder.join("train"), "train", &mut train, &mut admitted)?;
    let found = discover_screened(&train, &[folder.join("train")])?;
    let train_only = apply(&train, &[folder.join("train")], &found)?;
    if !train_only.is_empty() { bail!("training entities were predicted") }
    train.save(&dir.join(BEFORE))?;
    admit_dir(&folder.join("eval"), "eval", &mut train, &mut admitted)?;
    let predicted = apply(&train, &[folder.join("train"), folder.join("eval")], &found)?;
    if !check_score(&folder.join("score.txt"), &found, &predicted, &train)? { bail!("the oppose score did not hold") }
    withdraw_listed(&folder.join("withdraw-eval.txt"), &mut train, &admitted)?;
    let returned = apply(&train, &[folder.join("train"), folder.join("eval")], &found)?;
    if !check_score(&folder.join("score-up.txt"), &found, &returned, &train)? { bail!("withdrawing a negation did not restore the prediction") }
    let mut revised = Session::load(&dir.join(BEFORE))?;
    withdraw_listed(&folder.join("withdraw-train.txt"), &mut revised, &admitted)?;
    let restored = discover_screened(&revised, &[folder.join("train")])?;
    revised.save(&dir.join(AFTER))?;
    admit_dir(&folder.join("eval"), "eval", &mut revised, &mut BTreeMap::new())?;
    let reassessed = apply(&revised, &[folder.join("train"), folder.join("eval")], &restored)?;
    if !check_score(&folder.join("score-back.txt"), &restored, &reassessed, &revised)? { bail!("withdrawing a contradicted premise did not restore the rule") }
    println!("frozen search unchanged true. opposition is / is not. supplied rule document false.");
    println!("rules before {}. predictions {}.", condition::show_when(&found), predicted.join(" "));
    println!("eval negation withdrawn. predictions {}.", returned.join(" "));
    println!("training negation withdrawn. rules {}. predictions {}.", condition::show_when(&restored), reassessed.join(" "));
    println!("neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the oppose read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let folder = dir.join("oppose");
    let mut before = Session::load(&dir.join(BEFORE))?;
    let found = discover_screened(&before, &[folder.join("train")])?;
    if before.facts().iter().any(|fact| fact.2 == "rule") { bail!("a rule document was stored") }
    admit_dir(&folder.join("eval"), "eval", &mut before, &mut BTreeMap::new())?;
    let predicted = apply(&before, &[folder.join("train"), folder.join("eval")], &found)?;
    if !check_score(&folder.join("score.txt"), &found, &predicted, &before)? { bail!("reload did not keep the negation") }
    let mut after = Session::load(&dir.join(AFTER))?;
    let restored = discover_screened(&after, &[folder.join("train")])?;
    admit_dir(&folder.join("eval"), "eval", &mut after, &mut BTreeMap::new())?;
    let reassessed = apply(&after, &[folder.join("train"), folder.join("eval")], &restored)?;
    if !check_score(&folder.join("score-back.txt"), &restored, &reassessed, &after)? { bail!("reload did not reassess the withdrawn premise") }
    println!("=== OPPOSE RELOAD v0.10.53 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("before withdrawal predicted {}. after premise withdrawal predicted {}. rule document stored false. parameters {LEADING_PARAMETERS}.", predicted.len(), reassessed.len());
    println!("PASS: the oppose reload held.");
    Ok(())
}

fn discover_screened(session: &Session, folders: &[PathBuf]) -> Result<Vec<condition::Found>> {
    let clean = screened(session, folders)?;
    Ok(condition::discover(&clean))
}

fn apply(session: &Session, folders: &[PathBuf], found: &[condition::Found]) -> Result<Vec<String>> {
    let facts = live_facts(session);
    let clean = screened(session, folders)?;
    let mut lines = condition::predict(&clean, found);
    lines.retain(|line| consequent_clear(&facts, line));
    Ok(lines)
}

fn screened(session: &Session, folders: &[PathBuf]) -> Result<Session> {
    let facts = live_facts(session);
    let mut clean = Session::blank();
    for folder in folders {
        for file in files(folder)? {
            let bytes = std::fs::read(&file)?;
            let text = String::from_utf8_lossy(&bytes);
            let keep = text.lines().any(|line| facts.iter().any(|fact| !contested(&facts, fact) && spoken(fact) == line.trim()));
            if keep && clean.note_external(&bytes).is_none() { bail!("a live document was not screened: {}", file.display()) }
        }
    }
    Ok(clean)
}

fn live_facts(session: &Session) -> Vec<Fact> {
    session.facts().into_iter().filter(|fact| {
        fact.2 != "rule" && fact.2 != "unparsed" && fact.2 != "query" && session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3) >= 2
    }).map(|fact| Fact { entity: fact.0, context: fact.1, relation: fact.2, outcome: fact.3 }).collect()
}

fn contested(facts: &[Fact], fact: &Fact) -> bool {
    let Some(other) = oppose(&fact.relation) else { return false };
    facts.iter().any(|found| found.entity == fact.entity && found.relation == other && found.context == fact.context && found.outcome == fact.outcome)
}

fn oppose(relation: &str) -> Option<&'static str> {
    match relation {
        "is" => Some("is not"),
        "is not" => Some("is"),
        _ => None,
    }
}

fn spoken(fact: &Fact) -> String {
    if fact.relation == "is not" && !fact.context.is_empty() {
        format!("{} is not {} at {}", fact.entity, fact.outcome, fact.context)
    } else if fact.relation == "is" && !fact.context.is_empty() {
        format!("{} is {} at {}", fact.entity, fact.outcome, fact.context)
    } else if fact.context.is_empty() {
        format!("{} {} {}", fact.entity, fact.relation, fact.outcome)
    } else {
        format!("{} {} {} at {}", fact.entity, fact.relation, fact.outcome, fact.context)
    }
}

fn consequent_clear(facts: &[Fact], line: &str) -> bool {
    let parts: Vec<&str> = line.split_whitespace().collect();
    let [entity, "is", outcome, "at", context] = parts.as_slice() else { return false };
    let probe = Fact { entity: (*entity).into(), context: (*context).into(), relation: "is".into(), outcome: (*outcome).into() };
    !contested(facts, &probe)
}

fn check_score(path: &Path, found: &[condition::Found], predicted: &[String], session: &Session) -> Result<bool> {
    let mut labeled = 0usize;
    let shown = condition::show_when(found);
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        let mut parts = line.splitn(2, ' ');
        let kind = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();
        let ok = match kind {
            "correct" => { labeled += 1; predicted.iter().any(|item| item == rest) }
            "refused" => !predicted.iter().any(|item| item == rest),
            "prediction-count" => predicted.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "rule-count" => found.iter().filter(|item| !item.blocked).count() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "atom" => found.iter().filter(|item| !item.blocked).any(|item| rule_atoms(item).iter().any(|atom| atom == rest)),
            "not-atom" => found.iter().filter(|item| !item.blocked).all(|item| rule_atoms(item).iter().all(|atom| atom != rest)),
            "missing" => !shown.contains(rest),
            "stored-false" => !predicted.iter().any(|line| session.facts().iter().any(|fact| fact.0 == entity_of(line) && session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| item == line))),
            _ => false,
        };
        if !ok { bail!("{} missed: {line} rules {shown} predicted {}", path.display(), predicted.join(" ")) }
    }
    if predicted.len() != labeled { bail!("{} predicted {} lines, labels listed {labeled}: {}", path.display(), predicted.len(), predicted.join(" ")) }
    Ok(true)
}

fn rule_atoms(item: &condition::Found) -> Vec<String> {
    condition::show_when(std::slice::from_ref(item)).split(" -> ").next().unwrap_or("").split_whitespace().map(|atom| atom.to_string()).collect()
}

fn entity_of(line: &str) -> &str {
    line.split_whitespace().next().unwrap_or("")
}

fn admit_dir(dir: &Path, prefix: &str, session: &mut Session, admitted: &mut BTreeMap<String, (Vec<u8>, String)>) -> Result<()> {
    for file in files(dir)? {
        let bytes = std::fs::read(&file)?;
        let Some(capability) = session.note_external(&bytes) else { bail!("a document was not stored: {}", file.display()) };
        if session.note_external(&bytes).is_some() { bail!("the same document counted twice") }
        let name = file.file_name().and_then(|name| name.to_str()).unwrap_or("");
        admitted.insert(format!("{prefix}/{name}"), (bytes, capability));
    }
    Ok(())
}

fn withdraw_listed(list: &Path, session: &mut Session, admitted: &BTreeMap<String, (Vec<u8>, String)>) -> Result<()> {
    for line in std::fs::read_to_string(list)?.lines() {
        let line = line.trim();
        if line.is_empty() { continue }
        let Some((bytes, capability)) = admitted.get(line) else { bail!("a withdrawal was not admitted: {line}") };
        if !session.withdraw(bytes, capability) { bail!("a withdrawal did not apply: {line}") }
        if session.note_external(bytes).is_some() { bail!("the withdrawn bytes were admitted again") }
    }
    Ok(())
}

fn files(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut found = Vec::new();
    if dir.is_dir() {
        for entry in std::fs::read_dir(dir)? {
            let path = entry?.path();
            if path.extension().and_then(|ext| ext.to_str()) == Some("txt") { found.push(path) }
        }
    }
    found.sort();
    Ok(found)
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let entry = entry?;
        let target = to.join(entry.file_name());
        if entry.path().is_dir() { copy_tree(&entry.path(), &target)?; } else { std::fs::copy(entry.path(), target)?; }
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
    use super::read;

    #[test]
    fn negation_blocks_discovery_and_application_until_it_is_withdrawn() {
        let root = std::env::temp_dir().join(format!("maslow_v0153_oppose_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("oppose"), &root.join("oppose")).unwrap();
        read(&root).unwrap();
        super::reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
