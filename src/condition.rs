//! v0.10.51 conditional induction.
//! The search does not name the target relationship.
//! A derived sentence is not stored. The reader is not opened.

use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const BEFORE: &str = "maslow_v0151_before.json";
const AFTER: &str = "maslow_v0151_after.json";
const LEAST: usize = 2;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) struct Atom {
    pub(crate) relation: String,
    pub(crate) context: String,
    pub(crate) outcome: String,
}

#[derive(Clone, Debug)]
pub(crate) struct Found {
    pub(crate) when: Vec<Atom>,
    pub(crate) then: Atom,
    pub(crate) blocked: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let source = dir.join("examples").join("condition");
    if !source.join("score.txt").is_file() { bail!("the condition folder is missing") }
    let root = dir.join("maslow_v0151_condition");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&source, &root.join("condition"))?;
    let exe = std::env::current_exe()?;
    println!("=== CONDITION v0.10.51 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "condition-read")?;
    println!("{read}");
    if !read.contains("PASS: the condition read held.") { bail!("condition read did not hold") }
    let reload = spawn(&exe, &root, "condition-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the condition reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") { bail!("condition reload did not hold") }
    println!("PASS: the condition protocol held. A shared pair is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let folder = dir.join("condition");
    let mut session = Session::blank();
    let mut admitted = BTreeMap::new();
    admit_dir(&folder.join("evidence"), &mut session, &mut admitted)?;
    let found = discover(&session);
    let predicted = predict(&session, &found);
    let singles = singles(&session);
    if !check_score(&folder.join("score.txt"), &found, &predicted, &session)? { bail!("the condition score did not hold: {}", show(&found, &predicted)) }
    admit_dir(&folder.join("conflict"), &mut session, &mut admitted)?;
    let blocked = discover(&session);
    let blocked_lines = predict(&session, &blocked);
    if !check_score(&folder.join("score-conflict.txt"), &blocked, &blocked_lines, &session)? { bail!("the conflict did not block the condition: {}", show(&blocked, &blocked_lines)) }
    withdraw_listed(&folder.join("withdraw-conflict.txt"), &mut session, &admitted)?;
    let restored = discover(&session);
    let restored_lines = predict(&session, &restored);
    if !check_score(&folder.join("score.txt"), &restored, &restored_lines, &session)? { bail!("removing the conflict did not restore the condition") }
    session.save(&dir.join(BEFORE))?;
    withdraw_listed(&folder.join("withdraw.txt"), &mut session, &admitted)?;
    let dropped = discover(&session);
    let dropped_lines = predict(&session, &dropped);
    if !check_score(&folder.join("score-down.txt"), &dropped, &dropped_lines, &session)? { bail!("the withdrawn consequent still predicted: {}", show(&dropped, &dropped_lines)) }
    session.save(&dir.join(AFTER))?;
    println!("examples stored true. supplied rule document false.");
    println!("condition {}. singles refused {singles}. predictions {}.", show_when(&found), predicted.len());
    println!("predicted {}. stored false.", predicted.join(" "));
    println!("conflict blocked true. predictions 0. conflict withdrawn. predictions {}.", restored_lines.len());
    println!("one consequent withdrawn. predictions {}. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.", dropped_lines.len());
    println!("PASS: the condition read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let folder = dir.join("condition");
    let before = Session::load(&dir.join(BEFORE))?;
    let after = Session::load(&dir.join(AFTER))?;
    let found = discover(&before);
    let predicted = predict(&before, &found);
    let dropped = discover(&after);
    let dropped_lines = predict(&after, &dropped);
    if !check_score(&folder.join("score.txt"), &found, &predicted, &before)? || before.facts().iter().any(|fact| fact.2 == "rule") {
        bail!("reload did not recompute the condition from the facts");
    }
    if !check_score(&folder.join("score-down.txt"), &dropped, &dropped_lines, &after)? {
        bail!("reload kept the withdrawn condition");
    }
    println!("=== CONDITION RELOAD v0.10.51 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("before withdrawal predicted {}. after withdrawal predicted {}. rule document stored false. parameters {LEADING_PARAMETERS}.", predicted.len(), dropped_lines.len());
    println!("PASS: the condition reload held.");
    Ok(())
}

pub(crate) fn discover(session: &Session) -> Vec<Found> {
    let facts = supported(session);
    let mut by_then: BTreeMap<Atom, BTreeSet<String>> = BTreeMap::new();
    for fact in &facts {
        by_then.entry(fact.atom.clone()).or_default().insert(fact.entity.clone());
    }
    let mut found = Vec::new();
    for (then, positives) in by_then {
        if positives.len() < LEAST { continue }
        let mut shared: Option<BTreeSet<Atom>> = None;
        for entity in &positives {
            let mine = atoms_of(&facts, entity, &then);
            shared = Some(match shared {
                None => mine,
                Some(kept) => kept.intersection(&mine).cloned().collect(),
            });
        }
        let shared = shared.unwrap_or_default();
        let when = prune(&facts, shared);
        if when.len() < LEAST { continue }
        let blocked = facts.iter().any(|fact| {
            fact.atom.relation == then.relation && fact.atom.context == then.context && fact.atom.outcome != then.outcome && has_all(&facts, &fact.entity, &when)
        });
        found.push(Found { when, then, blocked });
    }
    found.sort_by(|one, other| one.then.cmp(&other.then));
    found
}

pub(crate) fn predict(session: &Session, found: &[Found]) -> Vec<String> {
    let facts = supported(session);
    let mut lines = Vec::new();
    let entities: BTreeSet<String> = facts.iter().map(|fact| fact.entity.clone()).collect();
    for item in found {
        if item.blocked { continue }
        for entity in &entities {
            if has_outcome(&facts, entity, &item.then) || !has_all(&facts, entity, &item.when) { continue }
            lines.push(speak(entity, &item.then));
        }
    }
    lines.sort();
    lines.dedup();
    lines
}

pub(crate) fn singles(session: &Session) -> usize {
    let facts = supported(session);
    let mut by_then: BTreeMap<Atom, BTreeSet<String>> = BTreeMap::new();
    for fact in &facts {
        by_then.entry(fact.atom.clone()).or_default().insert(fact.entity.clone());
    }
    by_then.into_iter().filter(|(then, positives)| {
        if positives.len() < LEAST { return false }
        let mut shared: Option<BTreeSet<Atom>> = None;
        for entity in positives {
            let mine = atoms_of(&facts, entity, then);
            shared = Some(match shared {
                None => mine,
                Some(kept) => kept.intersection(&mine).cloned().collect(),
            });
        }
        shared.unwrap_or_default().len() == 1
    }).count()
}

#[derive(Clone)]
struct LiveFact {
    entity: String,
    atom: Atom,
}

fn supported(session: &Session) -> Vec<LiveFact> {
    session.facts().into_iter().filter(|fact| {
        fact.2 != "rule" && fact.2 != "unparsed" && fact.2 != "query" && session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3) >= 2
    }).map(|fact| LiveFact {
        entity: fact.0,
        atom: Atom { relation: fact.2, context: fact.1, outcome: fact.3 },
    }).collect()
}

fn prune(facts: &[LiveFact], shared: BTreeSet<Atom>) -> Vec<Atom> {
    let mut when: Vec<Atom> = shared.into_iter().collect();
    let mut changed = true;
    while changed && when.len() > LEAST {
        changed = false;
        for index in 0..when.len() {
            let rest: Vec<Atom> = when.iter().enumerate().filter(|(place, _)| *place != index).map(|(_, atom)| atom.clone()).collect();
            let holders: BTreeSet<&str> = facts.iter().filter(|fact| has_all(facts, &fact.entity, &rest)).map(|fact| fact.entity.as_str()).collect();
            let needed = holders.iter().any(|entity| !facts.iter().any(|fact| fact.entity == *entity && fact.atom == when[index]));
            if !needed {
                when.remove(index);
                changed = true;
                break;
            }
        }
    }
    when
}

fn atoms_of(facts: &[LiveFact], entity: &str, then: &Atom) -> BTreeSet<Atom> {
    facts.iter().filter(|fact| fact.entity == entity && !(fact.atom.relation == then.relation && fact.atom.context == then.context)).map(|fact| fact.atom.clone()).collect()
}

fn has_all(facts: &[LiveFact], entity: &str, when: &[Atom]) -> bool {
    when.iter().all(|atom| facts.iter().any(|fact| fact.entity == entity && fact.atom == *atom))
}

fn has_outcome(facts: &[LiveFact], entity: &str, then: &Atom) -> bool {
    facts.iter().any(|fact| fact.entity == entity && fact.atom.relation == then.relation && fact.atom.context == then.context)
}

fn speak(entity: &str, atom: &Atom) -> String {
    if atom.relation == "is" && !atom.context.is_empty() {
        format!("{entity} is {} at {}", atom.outcome, atom.context)
    } else if atom.context.is_empty() {
        format!("{entity} {} {}", atom.relation, atom.outcome)
    } else {
        format!("{entity} {} {} at {}", atom.relation, atom.outcome, atom.context)
    }
}

fn check_score(path: &Path, found: &[Found], predicted: &[String], session: &Session) -> Result<bool> {
    let open: Vec<&Found> = found.iter().filter(|item| !item.blocked).collect();
    let blocked = found.iter().filter(|item| item.blocked).count();
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        let mut parts = line.splitn(2, ' ');
        let kind = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();
        let ok = match kind {
            "predict" => predicted.iter().any(|item| item == rest),
            "absent" => !predicted.iter().any(|item| item == rest),
            "predict-count" => predicted.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "blocked" => blocked == rest.parse::<usize>().unwrap_or(usize::MAX),
            "atom-count" => open.len() == 1 && open[0].when.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "atom" => open.len() == 1 && open[0].when.iter().any(|atom| format!("{}|{}|{}", atom.relation, atom.context, atom.outcome) == rest),
            "not-atom" => open.len() == 1 && open[0].when.iter().all(|atom| format!("{}|{}|{}", atom.relation, atom.context, atom.outcome) != rest),
            "stored-false" => !stored(session, predicted),
            _ => false,
        };
        if !ok { bail!("{} missed: {line}", path.display()) }
    }
    let expected = std::fs::read_to_string(path)?.lines().filter(|line| line.trim().starts_with("predict ")).count();
    if predicted.len() != expected { bail!("{} predicted {} lines, score listed {expected}", path.display(), predicted.len()) }
    Ok(true)
}

fn stored(session: &Session, lines: &[String]) -> bool {
    session.facts().iter().any(|fact| {
        let spoken = speak(&fact.0, &Atom { relation: fact.2.clone(), context: fact.1.clone(), outcome: fact.3.clone() });
        lines.iter().any(|line| line == &spoken || session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| item == line))
    })
}

fn show(found: &[Found], predicted: &[String]) -> String {
    format!("{} => {}", show_when(found), predicted.join(" "))
}

pub(crate) fn show_when(found: &[Found]) -> String {
    if found.is_empty() { return "none".into() }
    found.iter().map(|item| {
        let when = item.when.iter().map(|atom| format!("{}|{}|{}", atom.relation, atom.context, atom.outcome)).collect::<Vec<_>>().join(" ");
        format!("{when} -> {}|{}|{} blocked {}", item.then.relation, item.then.context, item.then.outcome, item.blocked)
    }).collect::<Vec<_>>().join("; ")
}

fn admit_dir(dir: &Path, session: &mut Session, admitted: &mut BTreeMap<String, (Vec<u8>, String)>) -> Result<()> {
    for file in files(dir)? {
        let bytes = std::fs::read(&file)?;
        let Some(capability) = session.note_external(&bytes) else { bail!("a document was not stored: {}", file.display()) };
        if session.note_external(&bytes).is_some() { bail!("the same document counted twice") }
        let relative = file.strip_prefix(dir.parent().unwrap_or(dir)).unwrap_or(&file);
        admitted.insert(relative.components().map(|part| part.as_os_str().to_string_lossy().into_owned()).collect::<Vec<_>>().join("/"), (bytes, capability));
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
    fn a_shared_set_predicts_the_holdout_and_a_conflict_blocks_it() {
        let root = std::env::temp_dir().join(format!("maslow_v0151_condition_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("condition"), &root.join("condition")).unwrap();
        read(&root).unwrap();
        super::reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
