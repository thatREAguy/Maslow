//! v0.10.54 separates proposal from acceptance.
//! The v0.10.51 search proposes. It does not admit.
//! A later different outcome can withdraw an admitted rule. `is not` is not that test.

use crate::condition::{self, Found};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

const PROPOSAL: &str = "maslow_v0154_proposal.json";
const ADMITTED: &str = "maslow_v0154_admitted.json";
const WITHDRAWN: &str = "maslow_v0154_withdrawn.json";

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

pub fn run(dir: &Path) -> Result<()> {
    let source = dir.join("examples").join("split");
    if !source.join("score.txt").is_file() { bail!("the split folder is missing") }
    let root = dir.join("maslow_v0154_split");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&source, &root.join("split"))?;
    let exe = std::env::current_exe()?;
    println!("=== SPLIT v0.10.54 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "split-read")?;
    println!("{read}");
    if !read.contains("PASS: the split read held.") { bail!("split read did not hold") }
    let reload = spawn(&exe, &root, "split-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the split reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") { bail!("split reload did not hold") }
    println!("PASS: the split protocol held. A proposal is not an admission.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let folder = dir.join("split");
    let mut session = Session::blank();
    let mut admitted = BTreeMap::new();
    admit_dir(&folder.join("train"), "train", &mut session, &mut admitted)?;
    let proposed = condition::discover(&session);
    if !condition::predict(&session, &proposed).is_empty() { bail!("the proposal predicted a training entity") }
    session.save(&dir.join(PROPOSAL))?;
    let proposal_entities = entities(&session);
    admit_dir(&folder.join("accept"), "accept", &mut session, &mut admitted)?;
    let acceptance_entities = difference(&entities(&session), &proposal_entities);
    let mut later_entities = BTreeSet::new();
    let before_eval = judge(&proposed, &live_facts(&session), &acceptance_entities, &later_entities);
    if !before_eval.admitted.is_empty() && !condition::predict(&session, &before_eval.admitted).is_empty() { bail!("acceptance entities were predicted") }
    admit_dir(&folder.join("eval"), "eval", &mut session, &mut admitted)?;
    later_entities = difference(&entities(&session), &proposal_entities);
    later_entities = difference(&later_entities, &acceptance_entities);
    let judged = judge(&proposed, &live_facts(&session), &acceptance_entities, &later_entities);
    let predicted = condition::predict(&session, &judged.admitted);
    if !check_score(&folder.join("score.txt"), &proposed, &judged, &predicted, &session)? { bail!("the split score did not hold") }
    session.save(&dir.join(ADMITTED))?;
    let thin = thin_acceptance(dir, &folder, &proposed)?;
    if !check_score(&folder.join("score-thin.txt"), &proposed, &thin.0, &thin.1, &thin.2)? { bail!("one held-out survivor was treated as enough") }
    admit_dir(&folder.join("negation"), "negation", &mut session, &mut admitted)?;
    later_entities = difference(&entities(&session), &proposal_entities);
    later_entities = difference(&later_entities, &acceptance_entities);
    let denied = judge(&proposed, &live_facts(&session), &acceptance_entities, &later_entities);
    let denied_lines = condition::predict(&session, &denied.admitted);
    if !check_score(&folder.join("score-neg.txt"), &proposed, &denied, &denied_lines, &session)? { bail!("the different outcome did not withdraw the rule") }
    session.save(&dir.join(WITHDRAWN))?;
    let reason = conflict_lines(&live_facts(&Session::load(&dir.join(WITHDRAWN))?), &denied.withdrawn);
    withdraw_listed(&folder.join("withdraw-negation.txt"), &mut session, &admitted)?;
    let restored = judge(&proposed, &live_facts(&session), &acceptance_entities, &later_entities);
    let restored_lines = condition::predict(&session, &restored.admitted);
    if !check_score(&folder.join("score-back.txt"), &proposed, &restored, &restored_lines, &session)? { bail!("withdrawing the different outcome did not restore the rule") }
    println!("proposal from the training facts only. acceptance was not in the proposal. tabulated opposition used false.");
    println!("proposed {}. admitted {}. rejected {}.", proposed.len(), judged.admitted.len(), judged.rejected.len());
    println!("rules {}. stored false.", condition::show_when(&judged.admitted));
    println!("predicted {}. unrelated is not kept the rule true.", predicted.join(" "));
    println!("untabulated negation {reason}. admitted {}. predictions {}.", denied.admitted.len(), denied_lines.len());
    println!("negation withdrawn. admitted {}. predictions {}.", restored.admitted.len(), restored_lines.join(" "));
    println!("one acceptance entity withdrawn. admitted {}. predictions {}.", thin.0.admitted.len(), thin.1.len());
    println!("neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the split read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let folder = dir.join("split");
    let proposal = Session::load(&dir.join(PROPOSAL))?;
    if proposal.facts().iter().any(|fact| fact.2 == "rule") { bail!("a rule document was stored") }
    let proposed = condition::discover(&proposal);
    let admitted = Session::load(&dir.join(ADMITTED))?;
    let admitted_entities = entities(&admitted);
    if admitted_entities.iter().any(|entity| entity == "n0541") { bail!("the admitted ledger saw the negation") }
    let (judged, predicted, admitted_session) = rejudge(&folder, &proposed, &["accept", "eval"])?;
    if entities(&admitted_session) != admitted_entities { bail!("reload did not rebuild the admitted facts") }
    if !check_score(&folder.join("score.txt"), &proposed, &judged, &predicted, &admitted_session)? { bail!("reload admitted a rule the held-out cases did not survive") }
    let withdrawn = Session::load(&dir.join(WITHDRAWN))?;
    let (denied, denied_lines, denied_session) = rejudge(&folder, &proposed, &["accept", "eval", "negation"])?;
    if entities(&denied_session) != entities(&withdrawn) { bail!("reload did not rebuild the withdrawn facts") }
    if !check_score(&folder.join("score-neg.txt"), &proposed, &denied, &denied_lines, &denied_session)? { bail!("reload kept the withdrawn rule") }
    println!("=== SPLIT RELOAD v0.10.54 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("before negation admitted {} predicted {}. after negation admitted {} predicted {}. rule document stored false. parameters {LEADING_PARAMETERS}.", judged.admitted.len(), predicted.len(), denied.admitted.len(), denied_lines.len());
    println!("PASS: the split reload held.");
    Ok(())
}

fn rejudge(folder: &Path, proposed: &[Found], names: &[&str]) -> Result<(Judgment, Vec<String>, Session)> {
    let mut session = Session::load(&folder.parent().unwrap().join(PROPOSAL))?;
    let proposal_entities = entities(&session);
    let mut map = BTreeMap::new();
    for name in names { admit_dir(&folder.join(name), name, &mut session, &mut map)?; }
    let acceptance_entities = acceptance_of(folder, &proposal_entities)?;
    let later_entities = difference(&difference(&entities(&session), &proposal_entities), &acceptance_entities);
    let judged = judge(proposed, &live_facts(&session), &acceptance_entities, &later_entities);
    let predicted = condition::predict(&session, &judged.admitted);
    Ok((judged, predicted, session))
}

fn thin_acceptance(dir: &Path, folder: &Path, proposed: &[Found]) -> Result<(Judgment, Vec<String>, Session)> {
    let mut session = Session::load(&dir.join(PROPOSAL))?;
    let proposal_entities = entities(&session);
    let mut map = BTreeMap::new();
    admit_dir(&folder.join("accept"), "accept", &mut session, &mut map)?;
    admit_dir(&folder.join("eval"), "eval", &mut session, &mut map)?;
    withdraw_listed(&folder.join("withdraw-accept.txt"), &mut session, &map)?;
    let acceptance_entities = acceptance_of(folder, &proposal_entities)?;
    let later_entities = difference(&difference(&entities(&session), &proposal_entities), &acceptance_entities);
    let judged = judge(proposed, &live_facts(&session), &acceptance_entities, &later_entities);
    let predicted = condition::predict(&session, &judged.admitted);
    Ok((judged, predicted, session))
}

fn acceptance_of(folder: &Path, proposal_entities: &BTreeSet<String>) -> Result<BTreeSet<String>> {
    let mut session = Session::load(&folder.parent().unwrap().join(PROPOSAL))?;
    admit_dir(&folder.join("accept"), "accept", &mut session, &mut BTreeMap::new())?;
    Ok(difference(&entities(&session), proposal_entities))
}

fn judge(rules: &[Found], facts: &[Fact], acceptance: &BTreeSet<String>, later: &BTreeSet<String>) -> Judgment {
    let mut judged = Judgment { admitted: Vec::new(), rejected: Vec::new(), withdrawn: Vec::new() };
    for rule in rules {
        let positives = acceptance.iter().filter(|entity| confirms(facts, entity, rule)).count();
        let acceptance_conflict = acceptance.iter().any(|entity| !conflicts(facts, entity, rule).is_empty());
        let later_conflict = later.iter().any(|entity| !conflicts(facts, entity, rule).is_empty());
        if rule.blocked || acceptance_conflict || positives < 2 { judged.rejected.push(rule.clone()); }
        else if later_conflict { judged.withdrawn.push(rule.clone()); }
        else { judged.admitted.push(rule.clone()); }
    }
    judged
}

fn confirms(facts: &[Fact], entity: &str, rule: &Found) -> bool {
    has_all(facts, entity, &rule.when) && facts.iter().any(|fact| fact.entity == entity && same_slot(fact, &rule.then) && fact.outcome == rule.then.outcome)
}

fn conflicts(facts: &[Fact], entity: &str, rule: &Found) -> Vec<Fact> {
    if !has_all(facts, entity, &rule.when) { return Vec::new(); }
    facts.iter().filter(|fact| fact.entity == entity && same_slot(fact, &rule.then) && fact.outcome != rule.then.outcome).cloned().collect()
}

fn has_all(facts: &[Fact], entity: &str, when: &[condition::Atom]) -> bool {
    when.iter().all(|atom| facts.iter().any(|fact| fact.entity == entity && fact.relation == atom.relation && fact.context == atom.context && fact.outcome == atom.outcome))
}

fn same_slot(fact: &Fact, then: &condition::Atom) -> bool {
    fact.relation == then.relation && fact.context == then.context
}

fn conflict_lines(facts: &[Fact], rules: &[Found]) -> String {
    let mut lines = Vec::new();
    let names: BTreeSet<String> = facts.iter().map(|fact| fact.entity.clone()).collect();
    for rule in rules {
        for entity in &names {
            for fact in conflicts(facts, entity, rule) { lines.push(spoken(&fact)); }
        }
    }
    lines.sort();
    lines.dedup();
    lines.join(" ")
}

fn spoken(fact: &Fact) -> String {
    if fact.relation == "is" && !fact.context.is_empty() { format!("{} is {} at {}", fact.entity, fact.outcome, fact.context) }
    else if fact.relation == "is not" && !fact.context.is_empty() { format!("{} is not {} at {}", fact.entity, fact.outcome, fact.context) }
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

fn check_score(path: &Path, proposed: &[Found], judged: &Judgment, predicted: &[String], session: &Session) -> Result<bool> {
    let mut labeled = 0usize;
    for raw in std::fs::read_to_string(path)?.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') { continue }
        let mut parts = line.splitn(2, ' ');
        let kind = parts.next().unwrap_or("");
        let rest = parts.next().unwrap_or("").trim();
        let ok = match kind {
            "correct" => { labeled += 1; predicted.iter().any(|item| item == rest) }
            "absent" => !predicted.iter().any(|item| item == rest),
            "prediction-count" => predicted.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "proposed" => proposed.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "admitted" => judged.admitted.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "rejected" => judged.rejected.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "withdrawn" => judged.withdrawn.len() == rest.parse::<usize>().unwrap_or(usize::MAX),
            "stored-false" => !predicted.iter().any(|line| session.facts().iter().any(|fact| fact.0 == entity_of(line) && session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| item == line))),
            _ => false,
        };
        if !ok { bail!("{} missed: {line} proposed {} admitted {} rejected {} withdrawn {} predicted {}", path.display(), proposed.len(), judged.admitted.len(), judged.rejected.len(), judged.withdrawn.len(), predicted.join(" ")) }
    }
    if predicted.len() != labeled { bail!("{} predicted {} lines, labels listed {labeled}: {}", path.display(), predicted.len(), predicted.join(" ")) }
    Ok(true)
}

fn entity_of(line: &str) -> &str { line.split_whitespace().next().unwrap_or("") }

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
    fn a_proposal_is_admitted_only_after_held_out_cases_survive() {
        let root = std::env::temp_dir().join(format!("maslow_v0154_split_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(&std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("split"), &root.join("split")).unwrap();
        read(&root).unwrap();
        super::reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
