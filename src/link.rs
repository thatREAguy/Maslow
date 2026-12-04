//! v0.10.57 joins one reader opening to the evolving memory.
//! The proposal is kept and is not a witness.
//! The gloss that stores the unfamiliar sentence is supplied, not induced.

use crate::acquire::find_checkpoint;
use crate::compiler::LocalModel;
use crate::condition::{self, Atom, Found};
use crate::foundation::{self, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const MEMORY: &str = "maslow_v0157.json";
const UNFAMILIAR: &str = "quartz is hot at dawn";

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
}

struct Status {
    judged: Judgment,
    predicted: Vec<String>,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0157_link");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("link"), &root.join("link"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== LINK v0.10.57 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}.");
    let read = spawn(&exe, &root, "link-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the link read held.") { bail!("link read did not hold") }
    std::fs::remove_file(&stored)?;
    let reload = spawn(&exe, &root, "link-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the link reload held.") { bail!("link reload opened the reader") }
    println!("PASS: the link protocol held. A proposal is not a witness.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let folder = dir.join("link");
    let mut session = Session::blank();
    if session.ask(UNFAMILIAR).is_some() { bail!("the unfamiliar sentence was already structural") }
    let reading = read_once(&path)?;
    preserve(&mut session, &reading)?;
    if session.live_witnesses(&reading.entity, &reading.context, &reading.relation, &reading.outcome) != 0 { bail!("the proposal was treated as evidence") }
    admit_role(&folder.join("arrival"), "application", &mut session)?;
    let recalled = session.ask(UNFAMILIAR).ok_or_else(|| anyhow::anyhow!("the validated sentence was not recalled"))?;
    if recalled.surface != UNFAMILIAR || recalled.weights_loaded { bail!("structural recall missed or loaded weights: [{}]", recalled.surface) }
    let matched = reading.entity == "quartz" && reading.context == "dawn" && reading.relation == "is" && reading.outcome == "hot";
    let proposal_witnesses = session.live_witnesses(&reading.entity, &reading.context, &reading.relation, &reading.outcome);
    if proposal_witnesses == 0 && session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome) != Some("unverified") { bail!("an unsupported proposal changed standing") }
    if proposal_witnesses == 1 { bail!("the neural source counted as a witness") }
    admit_role(&folder.join("discovery"), "discovery", &mut session)?;
    admit_role(&folder.join("validation"), "validation", &mut session)?;
    let bare = discover_role(&session, "discovery", false)?;
    let status = execute(&session)?;
    if !condition::show_when(&bare).contains("is|storm|shut") || condition::show_when(&discover_role(&session, "discovery", true)?).contains("is|storm|shut") {
        bail!("the contradicted rule was not screened");
    }
    if !check_score(&folder.join("score.txt"), &status, &session)? { bail!("the link score did not hold") }
    session.save(&dir.join(MEMORY))?;
    for name in ["discovery", "validation", "arrival"] {
        let _ = std::fs::remove_dir_all(folder.join(name));
    }
    println!("unfamiliar `{UNFAMILIAR}` opened the reader once. proposal {}|{}|{}|{} mapped {}. matched the documents {matched}. witnesses of the proposal {}.", reading.entity, reading.context, reading.relation, reading.outcome, reading.mapped, proposal_witnesses);
    println!("validated sentence recalled true. correction supplied true. induced false. second neural open false.");
    println!("contradicted rule screened true. admitted {}. predicted {}. stored false.", status.judged.admitted.len(), status.predicted.join(" "));
    println!("neural opens 1. neural forwards {}. parameters {LEADING_PARAMETERS}.", reading.forwards);
    println!("PASS: the link read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if find_checkpoint(dir).is_some() { bail!("the checkpoint was still available") }
    let folder = dir.join("link");
    if folder.join("discovery").exists() || folder.join("validation").exists() || folder.join("arrival").exists() { bail!("reload found evidence files") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    if session.facts().iter().any(|fact| fact.2 == "rule") { bail!("a rule document was stored") }
    let proposal = marked(&session).ok_or_else(|| anyhow::anyhow!("the proposal was not retained"))?;
    let retained = execute(&session)?;
    if !check_score(&folder.join("score.txt"), &retained, &session)? { bail!("memory did not restore the rule") }
    let recalled = session.ask(UNFAMILIAR).ok_or_else(|| anyhow::anyhow!("the sentence was not retained"))?;
    if recalled.surface != UNFAMILIAR || recalled.weights_loaded { bail!("restart loaded weights for a retained sentence") }
    admit_new_negation(&mut session)?;
    let blocked = execute(&session)?;
    if !check_score(&folder.join("score-neg.txt"), &blocked, &session)? { bail!("the negation did not block the prediction") }
    withdraw_role(&mut session, "negation")?;
    let cleared = execute(&session)?;
    if cleared.predicted != retained.predicted { bail!("withdrawing the negation did not reassess the prediction") }
    let validation_before = live_role(&session, "validation");
    let application_before = live_role(&session, "application");
    withdraw_role(&mut session, "discovery")?;
    if live_role(&session, "discovery") != 0 || live_role(&session, "validation") != validation_before || live_role(&session, "application") != application_before {
        bail!("discovery withdrawal touched validation or the arrival");
    }
    let denied = execute(&session)?;
    if !check_score(&folder.join("score-down.txt"), &denied, &session)? { bail!("the rule survived without discovery evidence") }
    if !same_bytes_refused(&mut session)? { bail!("withdrawn discovery bytes were accepted again") }
    restore_role(&mut session, "discovery")?;
    let restored = execute(&session)?;
    if !check_score(&folder.join("score-back.txt"), &restored, &session)? { bail!("new discovery evidence did not restore the rule") }
    let marked_after = marked(&session).ok_or_else(|| anyhow::anyhow!("revision dropped the proposal"))?;
    if marked_after.entity != proposal.entity || marked_after.outcome != proposal.outcome {
        bail!("revision changed the proposal");
    }
    session.save(&dir.join(MEMORY))?;
    let again = execute(&Session::load(&dir.join(MEMORY))?)?;
    if again.predicted != restored.predicted { bail!("the evolved memory did not keep the new evidence") }
    println!("=== LINK RELOAD v0.10.57 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("memory restored the rule true. admitted {} predicted {}. neural opens 0.", retained.judged.admitted.len(), retained.predicted.len());
    println!("new negation blocked the prediction true. admitted {}. predictions {}.", blocked.judged.admitted.len(), blocked.predicted.len());
    println!("negation withdrawn. predictions {}. discovery withdrawn. validation kept true. admitted {}. predictions {}.", cleared.predicted.len(), denied.judged.admitted.len(), denied.predicted.len());
    println!("same bytes accepted false. new discovery evidence accepted true. predicted {}.", restored.predicted.join(" "));
    println!("proposal kept true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the link reload held.");
    Ok(())
}

fn read_once(path: &Path) -> Result<crate::compiler::LocalReading> {
    let mut gate = MaslowGate::new(100_000);
    gate.authorize_local_reader()?;
    gate.begin_reader(path, LEADING_PARAMETERS)?;
    gate.charge_reader_forward()?;
    gate.charge_reader_forward()?;
    let model = LocalModel::open(path)?;
    let reading = model.read(UNFAMILIAR)?;
    let forwards = reading.forwards;
    let parameters = reading.parameters;
    drop(model);
    gate.release_language();
    if parameters != LEADING_PARAMETERS || forwards == 0 || gate.active_language_parameters() != 0 { bail!("the reader was not the locked one") }
    Ok(reading)
}

fn preserve(session: &mut Session, reading: &crate::compiler::LocalReading) -> Result<()> {
    let kept = if reading.mapped { session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome) } else { false };
    let kept = kept || session.admit_proposal(&reading.entity, &reading.context, &reading.relation, &reading.outcome, "neural");
    if !kept && session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).is_none() { bail!("the proposal was not preserved") }
    if !session.note_alias(&reading.entity, &reading.context, &reading.relation, &reading.outcome, "mark proposal") && marked(session).is_none() { bail!("the proposal was not marked") }
    Ok(())
}

fn execute(session: &Session) -> Result<Status> {
    let proposed = discover_role(session, "discovery", true)?;
    let facts = live_facts(session);
    let acceptance = entities_of(session, "validation");
    let mut judged = Judgment { admitted: Vec::new(), rejected: Vec::new() };
    for rule in proposed {
        let positives = acceptance.iter().filter(|entity| confirms(&facts, entity, &rule)).count();
        let acceptance_conflict = acceptance.iter().any(|entity| conflicts(&facts, entity, &rule));
        if rule.blocked || acceptance_conflict || positives < 2 { judged.rejected.push(rule); } else { judged.admitted.push(rule); }
    }
    let mut predicted = condition::predict(&project(session, "application", true)?, &judged.admitted);
    predicted.retain(|line| {
        let Some(entity) = line.split_whitespace().next() else { return false };
        entities_of(session, "application").contains(entity) && !opposed_line(&facts, line)
    });
    Ok(Status { judged, predicted })
}

fn discover_role(session: &Session, role: &str, screen: bool) -> Result<Vec<Found>> {
    Ok(condition::discover(&project(session, role, screen)?))
}

fn project(session: &Session, role: &str, screen: bool) -> Result<Session> {
    let facts = live_facts(session);
    let mut clean = Session::blank();
    for fact in &facts {
        if role_name(session, fact).as_deref() != Some(role) { continue }
        if screen && contested(&facts, fact) { continue }
        if !place(&mut clean, &spoken(fact), fact)? { bail!("a {role} fact was not projected: {}", spoken(fact)) }
    }
    Ok(clean)
}

fn place(session: &mut Session, claim: &str, fact: &Fact) -> Result<bool> {
    let first = format!("{claim}\n");
    let second = format!("projection\n{claim}\n");
    if session.note_external(first.as_bytes()).is_some() && session.note_external(second.as_bytes()).is_some() { return Ok(true) }
    Ok(session.note_bound(first.as_bytes(), &[bound_of_fact(fact)]).is_some() && session.note_bound(second.as_bytes(), &[bound_of_fact(fact)]).is_some())
}

fn opposed_line(facts: &[Fact], line: &str) -> bool {
    let Some(fact) = gloss(line).or_else(|| parsed(line)) else { return false };
    opposed(facts, &fact.entity, &Atom { relation: fact.relation, context: fact.context, outcome: fact.outcome })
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
    match relation { "is" => Some("is not"), "is not" => Some("is"), _ => None }
}

fn same_slot(fact: &Fact, then: &Atom) -> bool { fact.relation == then.relation && fact.context == then.context }

fn admit_new_negation(session: &mut Session) -> Result<()> {
    let claim = "quartz is not open at market";
    for text in [format!("{claim}\n"), format!("later page\n{claim}\n")] {
        let bytes = text.into_bytes();
        let Some(capability) = session.note_bound(&bytes, &[bound_of(claim).ok_or_else(|| anyhow::anyhow!("the negation had no gloss"))?]) else { bail!("the negation was not new evidence") };
        alias_claims(session, &bytes, "negation", &capability)?;
    }
    Ok(())
}

fn admit_role(dir: &Path, role: &str, session: &mut Session) -> Result<()> {
    for file in files(dir)? {
        let bytes = std::fs::read(&file)?;
        if let Some(capability) = session.note_external(&bytes) {
            if session.note_external(&bytes).is_some() { bail!("the same document counted twice") }
            tag(session, &bytes, role, &capability)?;
        } else {
            let claims = gloss_claims(&bytes)?;
            let Some(capability) = session.note_bound(&bytes, &claims) else { bail!("a bound document was not stored: {}", file.display()) };
            if session.note_bound(&bytes, &claims).is_some() { bail!("the same bound document counted twice") }
            alias_claims(session, &bytes, role, &capability)?;
        }
    }
    Ok(())
}

fn gloss_claims(bytes: &[u8]) -> Result<Vec<BoundClaim>> {
    let text = foundation::canonical_document(bytes).ok_or_else(|| anyhow::anyhow!("a document was empty"))?;
    let mut claims = Vec::new();
    for line in text.lines() {
        if let Some(fact) = gloss(line) { claims.push(bound_of_fact(&fact)) }
    }
    if claims.is_empty() { bail!("a document had no supplied interpretation") }
    Ok(claims)
}

fn gloss(line: &str) -> Option<Fact> {
    match line {
        "quartz is hot at dawn" => Some(Fact { entity: "quartz".into(), context: "dawn".into(), relation: "is".into(), outcome: "hot".into() }),
        "quartz is shut at frost" => Some(Fact { entity: "quartz".into(), context: "frost".into(), relation: "is".into(), outcome: "shut".into() }),
        "quartz is not open at market" => Some(Fact { entity: "quartz".into(), context: "market".into(), relation: "is not".into(), outcome: "open".into() }),
        _ => None,
    }
}

fn bound_of(line: &str) -> Option<BoundClaim> { gloss(line).map(|fact| bound_of_fact(&fact)) }

fn bound_of_fact(fact: &Fact) -> BoundClaim {
    BoundClaim { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() }
}

fn alias_claims(session: &mut Session, bytes: &[u8], role: &str, capability: &str) -> Result<()> {
    let canonical = foundation::canonical_document(bytes).ok_or_else(|| anyhow::anyhow!("a document did not parse"))?;
    let source = format!("file:{}", foundation::sha256_hex(canonical.as_bytes()));
    for line in canonical.lines() {
        let Some(fact) = gloss(line).or_else(|| parsed(line)) else { continue };
        if !session.note_alias(&fact.entity, &fact.context, &fact.relation, &fact.outcome, &format!("role {role}")) && role_name(session, &fact).as_deref() != Some(role) { bail!("a fact changed role") }
        if !session.note_alias(&fact.entity, &fact.context, &fact.relation, &fact.outcome, &format!("key {source} {capability}")) { bail!("a withdrawal key was not stored") }
    }
    Ok(())
}

fn tag(session: &mut Session, bytes: &[u8], role: &str, capability: &str) -> Result<()> {
    alias_claims(session, bytes, role, capability)
}

fn withdraw_role(session: &mut Session, role: &str) -> Result<()> {
    let targets: Vec<Fact> = live_facts(session).into_iter().filter(|fact| role_name(session, fact).as_deref() == Some(role)).collect();
    for fact in targets {
        for (source, capability) in keys(session, &fact) {
            let Some(bytes) = document_for(&fact, &source) else { continue };
            if !session.withdraw(&bytes, &capability) { bail!("a {role} document did not withdraw") }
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
        for text in [format!("new page\n{claim}\n"), format!("new copy\n{claim}\n")] {
            let bytes = text.into_bytes();
            let capability = if let Some(capability) = session.note_external(&bytes) { capability } else {
                session.note_bound(&bytes, &[bound_of_fact(&fact)]).ok_or_else(|| anyhow::anyhow!("new evidence was not accepted: {claim}"))?
            };
            alias_claims(session, &bytes, role, &capability)?;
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
    for text in [format!("{claim}\n"), format!("separate page\n{claim}\n"), format!("later page\n{claim}\n"), format!("new page\n{claim}\n"), format!("new copy\n{claim}\n")] {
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

fn marked(session: &Session) -> Option<Fact> {
    session.facts().into_iter().find_map(|fact| {
        let item = Fact { entity: fact.0, context: fact.1, relation: fact.2, outcome: fact.3 };
        session.kept_evidence(&item.entity, &item.context, &item.relation, &item.outcome).iter().any(|line| line == "mark proposal").then_some(item)
    })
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
    if fact.relation == "is not" { format!("{} is not {} at {}", fact.entity, fact.outcome, fact.context) } else { format!("{} is {} at {}", fact.entity, fact.outcome, fact.context) }
}

fn parsed(line: &str) -> Option<Fact> {
    let parts: Vec<&str> = line.split_whitespace().collect();
    match parts.as_slice() {
        [entity, "is", "not", outcome, "at", context] => Some(Fact { entity: (*entity).into(), context: (*context).into(), relation: "is not".into(), outcome: (*outcome).into() }),
        [entity, "is", outcome, "at", context] => Some(Fact { entity: (*entity).into(), context: (*context).into(), relation: "is".into(), outcome: (*outcome).into() }),
        _ => None,
    }
}

fn live_facts(session: &Session) -> Vec<Fact> {
    session.facts().into_iter().filter(|fact| fact.2 != "rule" && fact.2 != "unparsed" && fact.2 != "query" && session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3) >= 2).map(|fact| Fact { entity: fact.0, context: fact.1, relation: fact.2, outcome: fact.3 }).collect()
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
    use super::{read, reload};
    use crate::foundation::LEADING_PARAMETERS;
    use std::path::Path;

    #[test]
    fn one_reader_opening_joins_the_memory_and_revision_does_not_reopen_it() {
        let root = std::env::temp_dir().join(format!("maslow_v0157_link_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        super::copy_tree(Path::new(env!("CARGO_MANIFEST_DIR")).join("examples").join("link").as_path(), &root.join("link")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        read(&root).unwrap();
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
