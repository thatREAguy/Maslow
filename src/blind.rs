//! v0.10.52 blind generalization.
//! The v0.10.51 search is unchanged. Evaluation entities are admitted after discovery.

use crate::condition;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

const BEFORE: &str = "maslow_v0152_before.json";
const AFTER: &str = "maslow_v0152_after.json";

pub fn run(dir: &Path) -> Result<()> {
    let source = dir.join("examples").join("blind");
    if !source.join("score.txt").is_file() { bail!("the blind folder is missing") }
    let root = dir.join("maslow_v0152_blind");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&source, &root.join("blind"))?;
    let exe = std::env::current_exe()?;
    println!("=== BLIND v0.10.52 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "blind-read")?;
    println!("{read}");
    if !read.contains("PASS: the blind read held.") { bail!("blind read did not hold") }
    let reload = spawn(&exe, &root, "blind-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the blind reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") { bail!("blind reload did not hold") }
    println!("PASS: the blind protocol held. A frozen rule is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let folder = dir.join("blind");
    let mut train = Session::blank();
    let mut admitted = BTreeMap::new();
    admit_dir(&folder.join("train"), "train", &mut train, &mut admitted)?;
    let found = condition::discover(&train);
    let before_eval = condition::predict(&train, &found);
    if !before_eval.is_empty() { bail!("training entities were predicted before evaluation") }
    let singles = condition::singles(&train);
    train.save(&dir.join(BEFORE))?;
    admit_dir(&folder.join("eval"), "eval", &mut train, &mut admitted)?;
    let predicted = condition::predict(&train, &found);
    if !check_score(&folder.join("score.txt"), &found, &predicted, &train)? { bail!("the blind score did not hold") }
    let mut revised = Session::load(&dir.join(BEFORE))?;
    withdraw_listed(&folder.join("withdraw.txt"), &mut revised, &admitted)?;
    let dropped = condition::discover(&revised);
    revised.save(&dir.join(AFTER))?;
    admit_dir(&folder.join("eval"), "eval", &mut revised, &mut BTreeMap::new())?;
    let dropped_lines = condition::predict(&revised, &dropped);
    if !check_score(&folder.join("score-down.txt"), &dropped, &dropped_lines, &revised)? { bail!("revision did not drop the unsupported rule") }
    println!("search frozen true. evaluation admitted after discovery true. supplied rule document false.");
    println!("rules {}. singles refused {singles}.", condition::show_when(&found));
    println!("train predictions 0. correct {} incorrect {} refused {}.", count(&folder.join("score.txt"), "correct"), count(&folder.join("score.txt"), "incorrect"), count(&folder.join("score.txt"), "refused"));
    println!("predicted {}. stored false.", predicted.join(" "));
    println!("after one consequent withdrawn rules {}. predicted {}.", condition::show_when(&dropped), dropped_lines.join(" "));
    println!("neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the blind read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let folder = dir.join("blind");
    let mut before = Session::load(&dir.join(BEFORE))?;
    let found = condition::discover(&before);
    if !condition::predict(&before, &found).is_empty() || before.facts().iter().any(|fact| fact.2 == "rule") { bail!("reload discovered from evaluation entities") }
    admit_dir(&folder.join("eval"), "eval", &mut before, &mut BTreeMap::new())?;
    let predicted = condition::predict(&before, &found);
    if !check_score(&folder.join("score.txt"), &found, &predicted, &before)? { bail!("reload did not reapply the frozen rules") }
    let mut after = Session::load(&dir.join(AFTER))?;
    let dropped = condition::discover(&after);
    admit_dir(&folder.join("eval"), "eval", &mut after, &mut BTreeMap::new())?;
    let dropped_lines = condition::predict(&after, &dropped);
    if !check_score(&folder.join("score-down.txt"), &dropped, &dropped_lines, &after)? { bail!("reload kept the withdrawn rule") }
    println!("=== BLIND RELOAD v0.10.52 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("before withdrawal predicted {}. after withdrawal predicted {}. rule document stored false. parameters {LEADING_PARAMETERS}.", predicted.len(), dropped_lines.len());
    println!("PASS: the blind reload held.");
    Ok(())
}

fn check_score(path: &Path, found: &[condition::Found], predicted: &[String], session: &Session) -> Result<bool> {
    let mut labeled = 0usize;
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        let mut parts = line.splitn(2, ' ');
        let kind = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();
        let ok = match kind {
            "correct" | "incorrect" => { labeled += 1; predicted.iter().any(|item| item == rest) }
            "refused" => !predicted.iter().any(|item| item == rest),
            "prediction-count" => predicted.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "rule-count" => found.iter().filter(|item| !item.blocked).count() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "atom" => found.iter().filter(|item| !item.blocked).any(|item| rule_atoms(item).iter().any(|atom| atom == rest)),
            "not-atom" => found.iter().filter(|item| !item.blocked).all(|item| rule_atoms(item).iter().all(|atom| atom != rest)),
            "stored-false" => !predicted.iter().any(|line| session.facts().iter().any(|fact| fact.0 == entity_of(line) && session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| item == line))),
            _ => false,
        };
        if !ok { bail!("{} missed: {line}", path.display()) }
    }
    if predicted.len() != labeled { bail!("{} predicted {} lines, labels listed {labeled}", path.display(), predicted.len()) }
    Ok(true)
}

fn rule_atoms(item: &condition::Found) -> Vec<String> {
    condition::show_when(std::slice::from_ref(item)).split(" -> ").next().unwrap_or("").split_whitespace().map(|atom| atom.to_string()).collect()
}

fn entity_of(line: &str) -> &str {
    line.split_whitespace().next().unwrap_or("")
}

fn count(path: &Path, kind: &str) -> usize {
    std::fs::read_to_string(path).unwrap_or_default().lines().filter(|line| line.trim().starts_with(&format!("{kind} "))).count()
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
    fn frozen_rules_meet_unseen_entities_without_a_new_search() {
        let root = std::env::temp_dir().join(format!("maslow_v0152_blind_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("blind"), &root.join("blind")).unwrap();
        read(&root).unwrap();
        super::reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
