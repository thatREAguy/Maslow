//! v0.10.55 one path for proposal, contradiction screening, and acceptance.
//! Reload uses the saved ledgers only. The evidence files are not read again.

use crate::condition::{self, Atom, Found};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const PROPOSAL: &str = "maslow_v0155_proposal.json";
const ACCEPT: &str = "maslow_v0155_accept.json";
const APPLIED: &str = "maslow_v0155_applied.json";
const NEGATED: &str = "maslow_v0155_negated.json";
const RESTORED: &str = "maslow_v0155_restored.json";
const THIN: &str = "maslow_v0155_thin.json";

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
    let source = dir.join("examples").join("govern");
    if !source.join("score.txt").is_file() { bail!("the govern folder is missing") }
    let root = dir.join("maslow_v0155_govern");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&source, &root.join("govern"))?;
    let exe = std::env::current_exe()?;
    println!("=== GOVERN v0.10.55 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "govern-read")?;
    println!("{read}");
    if !read.contains("PASS: the govern read held.") { bail!("govern read did not hold") }
    let reload = spawn(&exe, &root, "govern-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the govern reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") { bail!("govern reload did not hold") }
    println!("PASS: the govern protocol held. A screened proposal is not an admission.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let folder = dir.join("govern");
    let mut session = Session::blank();
    let mut caps = BTreeMap::new();
    admit_dir(&folder.join("train"), "train", &mut session, &mut caps)?;
    session.save(&dir.join(PROPOSAL))?;
    let proposal = Session::load(&dir.join(PROPOSAL))?;
    admit_dir(&folder.join("accept"), "accept", &mut session, &mut caps)?;
    session.save(&dir.join(ACCEPT))?;
    let accept = Session::load(&dir.join(ACCEPT))?;
    admit_dir(&folder.join("eval"), "eval", &mut session, &mut caps)?;
    session.save(&dir.join(APPLIED))?;
    let applied = execute(&proposal, &accept, &Session::load(&dir.join(APPLIED))?)?;
    if !check_score(&folder.join("score.txt"), &applied, &Session::load(&dir.join(APPLIED))?)? { bail!("the govern score did not hold") }
    save_thin(dir, &folder)?;
    let thin = execute(&proposal, &accept, &Session::load(&dir.join(THIN))?)?;
    if !check_score(&folder.join("score-thin.txt"), &thin, &Session::load(&dir.join(THIN))?)? { bail!("one held-out survivor was treated as enough") }
    admit_dir(&folder.join("negation"), "negation", &mut session, &mut caps)?;
    session.save(&dir.join(NEGATED))?;
    let negated = execute(&proposal, &accept, &Session::load(&dir.join(NEGATED))?)?;
    if !check_score(&folder.join("score-neg.txt"), &negated, &Session::load(&dir.join(NEGATED))?)? { bail!("the negation did not withdraw the rule") }
    withdraw_listed(&folder.join("withdraw-negation.txt"), &mut session, &caps)?;
    session.save(&dir.join(RESTORED))?;
    let restored = execute(&proposal, &accept, &Session::load(&dir.join(RESTORED))?)?;
    if !check_score(&folder.join("score-back.txt"), &restored, &Session::load(&dir.join(RESTORED))?)? { bail!("withdrawing the negation did not restore the rule") }
    for name in ["train", "accept", "eval", "negation"] {
        let _ = std::fs::remove_dir_all(folder.join(name));
    }
    println!("one path true. evidence files removed after the ledgers were saved true.");
    println!("unscreened {}. screened {}.", condition::show_when(&condition::discover(&proposal)), condition::show_when(&applied.proposed));
    println!("admitted {}. rejected {}. withdrawn {}.", applied.judged.admitted.len(), applied.judged.rejected.len(), applied.judged.withdrawn.len());
    println!("predicted {}. stored false.", applied.predicted.join(" "));
    println!("negation withdrawn the rule. admitted {}. predictions {}.", negated.judged.admitted.len(), negated.predicted.len());
    println!("negation documents withdrawn. admitted {}. predictions {}.", restored.judged.admitted.len(), restored.predicted.join(" "));
    println!("one acceptance entity withdrawn. admitted {}. predictions {}.", thin.judged.admitted.len(), thin.predicted.len());
    println!("neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the govern read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let folder = dir.join("govern");
    if folder.join("train").exists() || folder.join("accept").exists() || folder.join("eval").exists() || folder.join("negation").exists() {
        bail!("reload found evidence files; status must come from the ledgers");
    }
    let proposal = Session::load(&dir.join(PROPOSAL))?;
    let accept = Session::load(&dir.join(ACCEPT))?;
    if proposal.facts().iter().any(|fact| fact.2 == "rule") { bail!("a rule document was stored") }
    let applied = execute(&proposal, &accept, &Session::load(&dir.join(APPLIED))?)?;
    if !check_score(&folder.join("score.txt"), &applied, &Session::load(&dir.join(APPLIED))?)? { bail!("ledger reconstruction changed the admission") }
    let negated = execute(&proposal, &accept, &Session::load(&dir.join(NEGATED))?)?;
    if !check_score(&folder.join("score-neg.txt"), &negated, &Session::load(&dir.join(NEGATED))?)? { bail!("ledger reconstruction kept the withdrawn rule") }
    let restored = execute(&proposal, &accept, &Session::load(&dir.join(RESTORED))?)?;
    if !check_score(&folder.join("score-back.txt"), &restored, &Session::load(&dir.join(RESTORED))?)? { bail!("ledger reconstruction did not restore the rule") }
    let thin = execute(&proposal, &accept, &Session::load(&dir.join(THIN))?)?;
    if !check_score(&folder.join("score-thin.txt"), &thin, &Session::load(&dir.join(THIN))?)? { bail!("ledger reconstruction kept a one-witness acceptance") }
    println!("=== GOVERN RELOAD v0.10.55 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("from the ledgers admitted {} predicted {}. after negation admitted {} predicted {}. restored predicted {}. thin admitted {}. parameters {LEADING_PARAMETERS}.", applied.judged.admitted.len(), applied.predicted.len(), negated.judged.admitted.len(), negated.predicted.len(), restored.predicted.len(), thin.judged.admitted.len());
    println!("PASS: the govern reload held.");
    Ok(())
}

fn execute(proposal: &Session, accept: &Session, full: &Session) -> Result<Status> {
    let proposed = condition::discover(&screen(proposal)?);
    let proposal_entities = entities(proposal);
    let acceptance_entities = difference(&entities(accept), &proposal_entities);
    let later_entities = difference(&entities(full), &entities(accept));
    let facts = live_facts(full);
    let judged = judge(&proposed, &facts, &acceptance_entities, &later_entities);
    let mut predicted = condition::predict(&screen(full)?, &judged.admitted);
    predicted.retain(|line| consequent_clear(&facts, line));
    Ok(Status { proposed, judged, predicted })
}

fn screen(session: &Session) -> Result<Session> {
    let facts = live_facts(session);
    let mut clean = Session::blank();
    for fact in &facts {
        if contested(&facts, fact) { continue }
        let claim = spoken(fact);
        let first = format!("{claim}\n");
        let second = format!("ledger page\n{claim}\n");
        if clean.note_external(first.as_bytes()).is_none() || clean.note_external(second.as_bytes()).is_none() {
            bail!("a live fact was not screened: {claim}");
        }
    }
    Ok(clean)
}

fn save_thin(dir: &Path, folder: &Path) -> Result<()> {
    let mut session = Session::load(&dir.join(PROPOSAL))?;
    let mut caps = BTreeMap::new();
    admit_dir(&folder.join("accept"), "accept", &mut session, &mut caps)?;
    admit_dir(&folder.join("eval"), "eval", &mut session, &mut caps)?;
    withdraw_listed(&folder.join("withdraw-accept.txt"), &mut session, &caps)?;
    session.save(&dir.join(THIN))?;
    Ok(())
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
    clean_has_all(facts, entity, &rule.when) && !contested_atom(facts, entity, &rule.then) && facts.iter().any(|fact| fact.entity == entity && same_slot(fact, &rule.then) && fact.outcome == rule.then.outcome)
}

fn conflicts(facts: &[Fact], entity: &str, rule: &Found) -> bool {
    if !clean_has_all(facts, entity, &rule.when) { return false }
    contested_atom(facts, entity, &rule.then) || facts.iter().any(|fact| fact.entity == entity && same_slot(fact, &rule.then) && fact.outcome != rule.then.outcome)
}

fn clean_has_all(facts: &[Fact], entity: &str, when: &[Atom]) -> bool {
    when.iter().all(|atom| !contested_atom(facts, entity, atom) && facts.iter().any(|fact| fact.entity == entity && fact.relation == atom.relation && fact.context == atom.context && fact.outcome == atom.outcome))
}

fn contested_atom(facts: &[Fact], entity: &str, atom: &Atom) -> bool {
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

fn same_slot(fact: &Fact, then: &Atom) -> bool {
    fact.relation == then.relation && fact.context == then.context
}

fn consequent_clear(facts: &[Fact], line: &str) -> bool {
    let parts: Vec<&str> = line.split_whitespace().collect();
    let [entity, "is", outcome, "at", context] = parts.as_slice() else { return false };
    !contested(facts, &Fact { entity: (*entity).into(), context: (*context).into(), relation: "is".into(), outcome: (*outcome).into() })
}

fn spoken(fact: &Fact) -> String {
    if fact.relation == "is not" && !fact.context.is_empty() { format!("{} is not {} at {}", fact.entity, fact.outcome, fact.context) }
    else if fact.relation == "is" && !fact.context.is_empty() { format!("{} is {} at {}", fact.entity, fact.outcome, fact.context) }
    else { format!("{} {} {} at {}", fact.entity, fact.relation, fact.outcome, fact.context) }
}

fn live_facts(session: &Session) -> Vec<Fact> {
    session.facts().into_iter().filter(|fact| {
        fact.2 != "rule" && fact.2 != "unparsed" && fact.2 != "query" && session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3) >= 2
    }).map(|fact| Fact { entity: fact.0, context: fact.1, relation: fact.2, outcome: fact.3 }).collect()
}

fn entities(session: &Session) -> BTreeSet<String> {
    live_facts(session).into_iter().map(|fact| fact.entity).collect()
}

fn difference(left: &BTreeSet<String>, right: &BTreeSet<String>) -> BTreeSet<String> {
    left.difference(right).cloned().collect()
}

fn check_score(path: &Path, status: &Status, session: &Session) -> Result<bool> {
    let mut labeled = 0usize;
    let shown = condition::show_when(&status.proposed);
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
            "proposed" => status.proposed.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "admitted" => status.judged.admitted.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "rejected" => status.judged.rejected.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "withdrawn" => status.judged.withdrawn.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "screen-dropped" => !shown.contains(rest),
            "stored-false" => !status.predicted.iter().any(|line| session.facts().iter().any(|fact| fact.0 == line.split_whitespace().next().unwrap_or("") && session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| item == line))),
            _ => false,
        };
        if !ok { bail!("{} missed: {line} proposed {shown} admitted {} rejected {} withdrawn {} predicted {}", path.display(), status.judged.admitted.len(), status.judged.rejected.len(), status.judged.withdrawn.len(), status.predicted.join(" ")) }
    }
    if status.predicted.len() != labeled { bail!("{} predicted {} lines, labels listed {labeled}: {}", path.display(), status.predicted.len(), status.predicted.join(" ")) }
    Ok(true)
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
    fn one_path_rebuilds_rule_status_from_the_ledgers_alone() {
        let root = std::env::temp_dir().join(format!("maslow_v0155_govern_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("govern"), &root.join("govern")).unwrap();
        read(&root).unwrap();
        super::reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
