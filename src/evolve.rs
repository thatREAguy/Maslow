//! v0.10.56 keeps one structural memory.
//! Discovery and validation stay separate inside it.
//! Restart withdraws the discovery evidence and restores it from that memory.

use crate::condition::{self, Atom, Found};
use crate::foundation::{self, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const MEMORY: &str = "maslow_v0156.json";

#[derive(Clone)]
struct Fact {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Judgment {
    admitted: Vec<Found>,
    rejected: Vec<Found>,
    withdrawn: Vec<Found>,
}

struct Status {
    proposed: Vec<Found>,
    judged: Judgment,
    predicted: Vec<String>,
}

pub fn run(dir: &Path) -> Result<()> {
    let source = dir.join("examples").join("evolve");
    if !source.join("score.txt").is_file() { bail!("the evolve folder is missing") }
    let root = dir.join("maslow_v0156_evolve");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&source, &root.join("evolve"))?;
    let exe = std::env::current_exe()?;
    println!("=== EVOLVE v0.10.56 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "evolve-read")?;
    println!("{read}");
    if !read.contains("PASS: the evolve read held.") { bail!("evolve read did not hold") }
    let reload = spawn(&exe, &root, "evolve-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the evolve reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") { bail!("evolve reload did not hold") }
    println!("PASS: the evolve protocol held. Validation is not a new discovery.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let folder = dir.join("evolve");
    let mut session = Session::blank();
    admit_role(&folder.join("discovery"), "discovery", &mut session)?;
    admit_role(&folder.join("validation"), "validation", &mut session)?;
    let before = execute(&session)?;
    if !before.predicted.is_empty() { bail!("a rule predicted before any new information") }
    admit_role(&folder.join("application"), "application", &mut session)?;
    let status = execute(&session)?;
    if !check_score(&folder.join("score.txt"), &status, &session)? { bail!("the evolve score did not hold") }
    session.save(&dir.join(MEMORY))?;
    for name in ["discovery", "validation", "application"] {
        let _ = std::fs::remove_dir_all(folder.join(name));
    }
    println!("one memory true. roles stored in that memory true.");
    println!("proposed {}. rule {}. admitted {}. predicted {}. stored false.", status.proposed.len(), condition::show_when(&status.judged.admitted), status.judged.admitted.len(), status.predicted.join(" "));
    println!("neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the evolve read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let folder = dir.join("evolve");
    if folder.join("discovery").exists() || folder.join("validation").exists() || folder.join("application").exists() {
        bail!("reload found evidence files; the lifecycle must use the memory");
    }
    let mut session = Session::load(&dir.join(MEMORY))?;
    if session.facts().iter().any(|fact| fact.2 == "rule") { bail!("a rule document was stored") }
    let retained = execute(&session)?;
    if !check_score(&folder.join("score.txt"), &retained, &session)? { bail!("the retained memory did not rebuild the rule") }
    let validation_before = live_role(&session, "validation");
    withdraw_role(&mut session, "discovery")?;
    if live_role(&session, "discovery") != 0 { bail!("discovery evidence remained live") }
    if live_role(&session, "validation") != validation_before { bail!("withdrawing discovery removed validation") }
    let denied = execute(&session)?;
    if !check_score(&folder.join("score-down.txt"), &denied, &session)? { bail!("the rule survived without its discovery evidence") }
    let alone = discover_role(&session, "validation")?;
    if !condition::show_when(&alone).contains("is|market|open") { bail!("the validation contrast did not propose") }
    if !same_bytes_refused(&mut session)? { bail!("the withdrawn bytes were admitted again") }
    restore_role(&mut session, "discovery")?;
    let restored = execute(&session)?;
    if !check_score(&folder.join("score-back.txt"), &restored, &session)? { bail!("restoring discovery did not reassess the rule") }
    session.save(&dir.join(MEMORY))?;
    let again = execute(&Session::load(&dir.join(MEMORY))?)?;
    if again.predicted != restored.predicted || again.judged.admitted.len() != restored.judged.admitted.len() {
        bail!("the evolved memory did not keep the restoration");
    }
    println!("=== EVOLVE RELOAD v0.10.56 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("retained admitted {} predicted {}.", retained.judged.admitted.len(), retained.predicted.len());
    println!("discovery withdrawn. validation kept true. validation alone would propose true. admitted {}. predictions {}.", denied.judged.admitted.len(), denied.predicted.len());
    println!("discovery restored from the memory. admitted {}. predicted {}. same bytes restored false.", restored.judged.admitted.len(), restored.predicted.join(" "));
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the evolve reload held.");
    Ok(())
}

fn execute(session: &Session) -> Result<Status> {
    let proposed = discover_role(session, "discovery")?;
    let facts = live_facts(session);
    let acceptance = entities_of(session, "validation");
    let later = entities_of(session, "application");
    let judged = judge(&proposed, &facts, &acceptance, &later);
    let mut predicted = condition::predict(&project(session, "application")?, &judged.admitted);
    predicted.retain(|line| entities_of(session, "application").contains(line.split_whitespace().next().unwrap_or("")));
    Ok(Status { proposed, judged, predicted })
}

fn discover_role(session: &Session, role: &str) -> Result<Vec<Found>> {
    Ok(condition::discover(&project(session, role)?))
}

fn project(session: &Session, role: &str) -> Result<Session> {
    let facts = live_facts(session);
    let mut clean = Session::blank();
    for fact in &facts {
        if role_name(session, fact).as_deref() != Some(role) || contested(&facts, fact) { continue }
        let claim = spoken(fact);
        let first = format!("{claim}\n");
        let second = format!("projection\n{claim}\n");
        if clean.note_external(first.as_bytes()).is_none() || clean.note_external(second.as_bytes()).is_none() {
            bail!("a {role} fact was not projected: {claim}");
        }
    }
    Ok(clean)
}

fn judge(rules: &[Found], facts: &[Fact], acceptance: &BTreeSet<String>, later: &BTreeSet<String>) -> Judgment {
    let mut judged = Judgment { admitted: Vec::new(), rejected: Vec::new(), withdrawn: Vec::new() };
    for rule in rules {
        let positives = acceptance.iter().filter(|entity| confirms(facts, entity, rule)).count();
        let acceptance_conflict = acceptance.iter().any(|entity| conflicts(facts, entity, rule));
        let later_conflict = later.iter().any(|entity| conflicts(facts, entity, rule));
        if rule.blocked || acceptance_conflict || positives < 2 { judged.rejected.push(rule.clone()); }
        else if later_conflict { judged.withdrawn.push(rule.clone()); }
        else { judged.admitted.push(rule.clone()); }
    }
    judged
}

fn confirms(facts: &[Fact], entity: &str, rule: &Found) -> bool {
    has_all(facts, entity, &rule.when) && facts.iter().any(|fact| fact.entity == entity && same_slot(fact, &rule.then) && fact.outcome == rule.then.outcome)
}

fn conflicts(facts: &[Fact], entity: &str, rule: &Found) -> bool {
    has_all(facts, entity, &rule.when) && (opposed(facts, entity, &rule.then) || facts.iter().any(|fact| fact.entity == entity && same_slot(fact, &rule.then) && fact.outcome != rule.then.outcome))
}

fn has_all(facts: &[Fact], entity: &str, when: &[Atom]) -> bool {
    when.iter().all(|atom| facts.iter().any(|fact| fact.entity == entity && fact.relation == atom.relation && fact.context == atom.context && fact.outcome == atom.outcome))
}

fn opposed(facts: &[Fact], entity: &str, atom: &Atom) -> bool {
    let Some(other) = oppose(&atom.relation) else { return false };
    facts.iter().any(|fact| fact.entity == entity && fact.relation == other && fact.context == atom.context && fact.outcome == atom.outcome)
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

fn same_slot(fact: &Fact, then: &Atom) -> bool { fact.relation == then.relation && fact.context == then.context }

fn admit_role(dir: &Path, role: &str, session: &mut Session) -> Result<()> {
    for file in files(dir)? {
        let bytes = std::fs::read(&file)?;
        let Some(capability) = session.note_external(&bytes) else { bail!("a document was not stored: {}", file.display()) };
        if session.note_external(&bytes).is_some() { bail!("the same document counted twice") }
        tag(session, &bytes, role, &capability)?;
    }
    Ok(())
}

fn tag(session: &mut Session, bytes: &[u8], role: &str, capability: &str) -> Result<()> {
    let canonical = foundation::canonical_document(bytes).ok_or_else(|| anyhow::anyhow!("a document did not parse"))?;
    let source = format!("file:{}", foundation::sha256_hex(canonical.as_bytes()));
    for line in canonical.lines() {
        let Some(fact) = parsed(line) else { continue };
        if !session.note_alias(&fact.entity, &fact.context, &fact.relation, &fact.outcome, &format!("role {role}")) && role_name(session, &fact).as_deref() != Some(role) {
            bail!("a fact changed role");
        }
        if !session.note_alias(&fact.entity, &fact.context, &fact.relation, &fact.outcome, &format!("key {source} {capability}")) {
            bail!("a withdrawal key was not stored");
        }
    }
    Ok(())
}

fn withdraw_role(session: &mut Session, role: &str) -> Result<()> {
    let targets: Vec<Fact> = live_facts(session).into_iter().filter(|fact| role_name(session, fact).as_deref() == Some(role)).collect();
    for fact in targets {
        for (source, capability) in keys(session, &fact) {
            let Some(bytes) = document_for(&fact, &source) else { continue };
            if !session.withdraw(&bytes, &capability) { bail!("a discovery document did not withdraw") }
        }
    }
    Ok(())
}

fn restore_role(session: &mut Session, role: &str) -> Result<()> {
    let targets: Vec<Fact> = session.facts().into_iter().filter_map(|fact| {
        let item = Fact { entity: fact.0, context: fact.1, relation: fact.2, outcome: fact.3 };
        (role_name(session, &item).as_deref() == Some(role) && session.live_witnesses(&item.entity, &item.context, &item.relation, &item.outcome) < 2).then_some(item)
    }).collect();
    for fact in targets {
        let claim = spoken(&fact);
        for (mark, text) in [("restored page", format!("restored page\n{claim}\n")), ("restored copy", format!("restored copy\n{claim}\n"))] {
            let Some(capability) = session.note_external(text.as_bytes()) else { bail!("a restored document was not new: {mark}") };
            tag(session, text.as_bytes(), role, &capability)?;
        }
    }
    Ok(())
}

fn same_bytes_refused(session: &mut Session) -> Result<bool> {
    for fact in session.facts() {
        let item = Fact { entity: fact.0, context: fact.1, relation: fact.2, outcome: fact.3 };
        if role_name(session, &item).as_deref() != Some("discovery") { continue }
        let claim = spoken(&item);
        for text in [format!("{claim}\n"), format!("separate page\n{claim}\n")] {
            if session.note_external(text.as_bytes()).is_some() { return Ok(false) }
        }
    }
    Ok(true)
}

fn document_for(fact: &Fact, source: &str) -> Option<Vec<u8>> {
    let claim = spoken(fact);
    for text in [format!("{claim}\n"), format!("separate page\n{claim}\n"), format!("restored page\n{claim}\n"), format!("restored copy\n{claim}\n")] {
        let canonical = foundation::canonical_document(text.as_bytes())?;
        if format!("file:{}", foundation::sha256_hex(canonical.as_bytes())) == source { return Some(text.into_bytes()) }
    }
    None
}

fn keys(session: &Session, fact: &Fact) -> Vec<(String, String)> {
    let mut found = Vec::new();
    for line in session.kept_evidence(&fact.entity, &fact.context, &fact.relation, &fact.outcome) {
        let mut parts = line.splitn(3, ' ');
        if parts.next() != Some("key") { continue }
        let Some(source) = parts.next() else { continue };
        let Some(capability) = parts.next() else { continue };
        found.push((source.to_string(), capability.to_string()));
    }
    found
}

fn role_name(session: &Session, fact: &Fact) -> Option<String> {
    session.kept_evidence(&fact.entity, &fact.context, &fact.relation, &fact.outcome).into_iter().find_map(|line| line.strip_prefix("role ").map(str::to_string))
}

fn live_role(session: &Session, role: &str) -> usize {
    live_facts(session).iter().filter(|fact| role_name(session, fact).as_deref() == Some(role)).count()
}

fn entities_of(session: &Session, role: &str) -> BTreeSet<String> {
    live_facts(session).into_iter().filter(|fact| role_name(session, fact).as_deref() == Some(role)).map(|fact| fact.entity).collect()
}

fn spoken(fact: &Fact) -> String {
    if fact.relation == "is" && !fact.context.is_empty() { format!("{} is {} at {}", fact.entity, fact.outcome, fact.context) } else { format!("{} {} {} at {}", fact.entity, fact.relation, fact.outcome, fact.context) }
}

fn parsed(line: &str) -> Option<Fact> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    let [entity, "is", outcome, "at", context] = parts.as_slice() else { return None };
    Some(Fact { entity: (*entity).into(), context: (*context).into(), relation: "is".into(), outcome: (*outcome).into() })
}

fn live_facts(session: &Session) -> Vec<Fact> {
    session.facts().into_iter().filter(|fact| {
        fact.2 != "rule" && fact.2 != "unparsed" && fact.2 != "query" && session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3) >= 2
    }).map(|fact| Fact { entity: fact.0, context: fact.1, relation: fact.2, outcome: fact.3 }).collect()
}

fn check_score(path: &Path, status: &Status, session: &Session) -> Result<bool> {
    let mut labeled = 0usize;
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        let mut parts = line.splitn(2, ' ');
        let kind = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();
        let ok = match kind {
            "correct" => { labeled += 1; status.predicted.iter().any(|item| item == rest) }
            "absent" => !status.predicted.iter().any(|item| item == rest),
            "prediction-count" => status.predicted.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "admitted" => status.judged.admitted.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "stored-false" => !status.predicted.iter().any(|line| session.facts().iter().any(|fact| fact.0 == line.split_whitespace().next().unwrap_or("") && session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| item == line))),
            _ => false,
        };
        if !ok { bail!("{} missed: {line} admitted {} predicted {}", path.display(), status.judged.admitted.len(), status.predicted.join(" ")) }
    }
    if status.predicted.len() != labeled { bail!("{} predicted {} lines, labels listed {labeled}: {}", path.display(), status.predicted.len(), status.predicted.join(" ")) }
    Ok(true)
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
    fn one_memory_withdraws_discovery_and_restores_it_after_restart() {
        let root = std::env::temp_dir().join(format!("maslow_v0156_evolve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("evolve"), &root.join("evolve")).unwrap();
        read(&root).unwrap();
        super::reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
