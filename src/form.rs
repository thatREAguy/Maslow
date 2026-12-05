//! v0.10.61 commits one induced relation, then stops searching.
//! The licensed sentence is a combination. It is absent from the later entity.
//! A fact that arrives after the commitment fires the retained rule.
//! The license is not stored. This is not autonomous learning.

use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const MEMORY: &str = "maslow_v0161.json";

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Atom {
    relation: String,
    context: String,
    outcome: String,
}

struct Kept {
    when: String,
    then: String,
    witnesses: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let source = dir.join("examples").join("form");
    if !source.join("score.txt").is_file() { bail!("the form folder is missing") }
    let root = dir.join("maslow_v0161_form");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&source, &root.join("form"))?;
    let exe = std::env::current_exe()?;
    println!("=== FORM v0.10.61 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "form-read")?;
    println!("{read}");
    if !read.contains("PASS: the form read held.") { bail!("form read did not hold") }
    let reload = spawn(&exe, &root, "form-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the form reload held.") { bail!("form reload did not hold") }
    println!("PASS: the form protocol held. A retained rule is not a recount.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let folder = dir.join("form");
    let mut session = Session::blank();
    let mut searches = 0u32;
    admit_dir(&folder.join("discover"), &mut session)?;
    let found = search(&session);
    searches += 1;
    if found.len() != 1 { bail!("the search did not commit one combination: {}", show_rules(&found)) }
    let rule = &found[0];
    if rule.0.split('+').count() < 2 { bail!("the relation was a single atom") }
    if licensed(&session) != Vec::<String>::new() { bail!("a license fired before a rule was retained") }
    let (body, seal_body, capabilities) = commit(&mut session, rule)?;
    if session.live_witnesses("kept", &rule.0, "rule", &rule.1) != 2 { bail!("the rule was not retained with two witnesses") }
    if session.facts().iter().any(|fact| fact.2 == "rule" && fact.4 == "retracted") { bail!("the new rule was retracted by admission") }
    let held = licensed(&session);
    if !held.is_empty() { bail!("the rule restated a stored atom: {held:?}") }
    let admitted = admit_dir(&folder.join("later"), &mut session)?;
    let mut later = licensed(&session);
    let expected = load_lines(&folder.join("score.txt"))?;
    let absent = load_lines(&folder.join("score-absent.txt"))?;
    if later != expected || absent.iter().any(|line| later.iter().any(|found| found == line)) { bail!("the later fact did not fire only the retained rule: {later:?}") }
    if stored(&session, &later) { bail!("the license was stored") }
    let shut = admitted.iter().find(|(path, _)| path.file_name().and_then(|name| name.to_str()) == Some("n1010-shut-a.txt")).ok_or_else(|| anyhow::anyhow!("the later witness was not tracked"))?;
    let shut_bytes = std::fs::read(&shut.0)?;
    if !session.withdraw(&shut_bytes, &shut.1) { bail!("the antecedent witness did not withdraw") }
    if !licensed(&session).is_empty() { bail!("a thin antecedent still fired the rule") }
    let rule_kept = session.live_witnesses("kept", &rule.0, "rule", &rule.1) == 2;
    let restored = std::fs::read(folder.join("restore").join("n1010-shut-c.txt"))?;
    if session.note_external(&restored).is_none() { bail!("the antecedent was not restored") }
    later = licensed(&session);
    if later != expected || stored(&session, &later) { bail!("restoration did not fire the same retained rule") }
    session.save(&dir.join(MEMORY))?;
    if !session.withdraw(body.as_bytes(), &capabilities[0]) { bail!("the rule witness did not withdraw") }
    if !licensed(&session).is_empty() { bail!("a thin rule still fired") }
    let antecedents = session.live_witnesses("n1010", "dawn", "is", "hot") >= 2 && session.live_witnesses("n1010", "frost", "is", "shut") >= 2;
    for name in ["discover", "later", "restore"] {
        let _ = std::fs::remove_dir_all(folder.join(name));
    }
    let _ = seal_body;
    println!("search once {searches}. rules 1. when {} then {}.", rule.0, rule.1);
    println!("committed true. witnesses 2. search after the commitment false.");
    println!("before the later fact licensed 0. later fact licensed {}. stored false. witnesses 0.", expected.join(" "));
    println!("frequency and one antecedent licensed false.");
    println!("one antecedent witness withdrawn. licensed 0. rule kept {rule_kept}.");
    println!("antecedent restored. licensed {}.", expected.join(" "));
    println!("one rule witness withdrawn. licensed 0. antecedents kept {antecedents}.");
    println!("neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the form read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let folder = dir.join("form");
    if folder.join("discover").exists() || folder.join("later").exists() || folder.join("restore").exists() { bail!("reload found evidence files") }
    let session = Session::load(&dir.join(MEMORY))?;
    let rules = retained(&session);
    if rules.len() != 1 || rules[0].witnesses != 2 { bail!("reload did not keep the rule") }
    let later = licensed(&session);
    let expected = load_lines(&folder.join("score.txt"))?;
    let absent = load_lines(&folder.join("score-absent.txt"))?;
    if later != expected || stored(&session, &later) || absent.iter().any(|line| later.iter().any(|found| found == line)) {
        bail!("reload recounted or stored the license: {later:?}")
    }
    println!("=== FORM RELOAD v0.10.61 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("retained rule true. licensed {}. stored false. search false. parameters {LEADING_PARAMETERS}.", later.join(" "));
    println!("PASS: the form reload held.");
    Ok(())
}

pub(crate) fn search(session: &Session) -> Vec<(String, String)> {
    let owned = supported(session);
    let mut by_entity: BTreeMap<String, BTreeSet<Atom>> = BTreeMap::new();
    for (entity, atom) in &owned {
        by_entity.entry(entity.clone()).or_default().insert(atom.clone());
    }
    let entities: Vec<&String> = by_entity.keys().collect();
    let mut atoms: Vec<Atom> = owned.iter().map(|(_, atom)| atom.clone()).collect();
    atoms.sort();
    atoms.dedup();
    let mut found = Vec::new();
    for left in 0..atoms.len() {
        for right in (left + 1)..atoms.len() {
            let pair = [atoms[left].clone(), atoms[right].clone()];
            let holders: Vec<&String> = entities.iter().copied().filter(|entity| pair.iter().all(|atom| by_entity[*entity].contains(atom))).collect();
            if holders.len() < 2 { continue }
            let mut shared: Option<BTreeSet<Atom>> = None;
            for entity in &holders {
                let mine = by_entity[*entity].clone();
                shared = Some(match shared {
                    None => mine,
                    Some(kept) => kept.intersection(&mine).cloned().collect(),
                });
            }
            let mut shared = shared.unwrap_or_default();
            shared.remove(&pair[0]);
            shared.remove(&pair[1]);
            let when = format!("{}+{}", key(&pair[0]), key(&pair[1]));
            for then in shared {
                found.push((when.clone(), key(&then)));
            }
        }
    }
    found.sort();
    found.dedup();
    found
}

pub(crate) fn commit(session: &mut Session, rule: &(String, String)) -> Result<(String, String, Vec<String>)> {
    let claim = BoundClaim { entity: "kept".into(), context: rule.0.clone(), relation: "rule".into(), outcome: rule.1.clone() };
    let body = format!("when {}\nthen {}\n", rule.0, rule.1);
    let seal_body = format!("when {}\nthen {}\nseal\n", rule.0, rule.1);
    let first = session.note_bound(body.as_bytes(), &[claim]).ok_or_else(|| anyhow::anyhow!("the rule document was not committed"))?;
    let claim = BoundClaim { entity: "kept".into(), context: rule.0.clone(), relation: "rule".into(), outcome: rule.1.clone() };
    let second = session.note_bound(seal_body.as_bytes(), &[claim]).ok_or_else(|| anyhow::anyhow!("the rule seal was not a second witness"))?;
    Ok((body, seal_body, vec![first, second]))
}

fn licensed(session: &Session) -> Vec<String> {
    let owned = supported(session);
    let mut by_entity: BTreeMap<String, BTreeSet<Atom>> = BTreeMap::new();
    for (entity, atom) in &owned {
        by_entity.entry(entity.clone()).or_default().insert(atom.clone());
    }
    let mut lines = Vec::new();
    for rule in retained(session) {
        if rule.witnesses < 2 { continue }
        let when: Vec<Atom> = rule.when.split('+').filter_map(decode).collect();
        let Some(then) = decode(&rule.then) else { continue };
        if when.len() < 2 { continue }
        for (entity, atoms) in &by_entity {
            if when.iter().all(|atom| atoms.contains(atom)) && !atoms.contains(&then) {
                lines.push(speak(entity, &then));
            }
        }
    }
    lines.sort();
    lines.dedup();
    lines
}

fn retained(session: &Session) -> Vec<Kept> {
    session.facts().into_iter().filter(|fact| fact.2 == "rule").map(|fact| {
        let when = fact.1.clone();
        let then = fact.3.clone();
        let witnesses = session.live_witnesses("kept", &when, "rule", &then);
        Kept { when, then, witnesses }
    }).collect()
}

fn supported(session: &Session) -> Vec<(String, Atom)> {
    session.facts().into_iter().filter(|fact| {
        fact.2 != "rule" && fact.2 != "query" && session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3) >= 2
    }).map(|fact| (fact.0, Atom { relation: fact.2, context: fact.1, outcome: fact.3 })).collect()
}

fn stored(session: &Session, lines: &[String]) -> bool {
    lines.iter().any(|line| {
        let Some(atom) = sentence_atom(line) else { return true };
        session.live_witnesses(&atom.0, &atom.1.context, &atom.1.relation, &atom.1.outcome) != 0
            || session.facts().iter().any(|fact| fact.0 == atom.0 && fact.1 == atom.1.context && fact.2 == atom.1.relation && fact.3 == atom.1.outcome)
    })
}

fn sentence_atom(line: &str) -> Option<(String, Atom)> {
    let words: Vec<&str> = line.split_whitespace().collect();
    match words.as_slice() {
        [entity, "is", outcome, "at", context] => Some(((*entity).to_string(), Atom { relation: "is".into(), context: (*context).into(), outcome: (*outcome).into() })),
        _ => None,
    }
}

fn speak(entity: &str, atom: &Atom) -> String {
    if atom.context.is_empty() { format!("{entity} is {}", atom.outcome) } else { format!("{entity} is {} at {}", atom.outcome, atom.context) }
}

fn key(atom: &Atom) -> String {
    format!("{}:{}:{}", atom.relation, atom.context, atom.outcome)
}

fn decode(key: &str) -> Option<Atom> {
    let mut parts = key.split(':');
    Some(Atom { relation: parts.next()?.to_string(), context: parts.next()?.to_string(), outcome: parts.next()?.to_string() })
}

fn show_rules(found: &[(String, String)]) -> String {
    found.iter().map(|(when, then)| format!("{when} -> {then}")).collect::<Vec<_>>().join(", ")
}

pub(crate) fn admit_dir(dir: &Path, session: &mut Session) -> Result<Vec<(PathBuf, String)>> {
    let mut admitted = Vec::new();
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?.map(|entry| entry.map(|entry| entry.path())).collect::<std::io::Result<_>>()?;
    paths.sort();
    for path in paths {
        if path.extension().and_then(|ext| ext.to_str()) != Some("txt") { continue }
        let bytes = std::fs::read(&path)?;
        let Some(capability) = session.note_external(&bytes) else { bail!("a document was not a new witness: {}", path.display()) };
        admitted.push((path, capability));
    }
    if admitted.is_empty() { bail!("there was no evidence in {}", dir.display()) }
    Ok(admitted)
}

fn load_lines(path: &Path) -> Result<Vec<String>> {
    let mut lines = Vec::new();
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        lines.push(line.to_string());
    }
    Ok(lines)
}

pub(crate) fn copy_tree(from: &Path, to: &Path) -> Result<()> {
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
    use super::{read, reload};
    use std::path::Path;

    #[test]
    fn a_committed_rule_fires_after_the_search_has_stopped() {
        let root = std::env::temp_dir().join(format!("maslow_v0161_form_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("form").as_path(), &root.join("form")).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
