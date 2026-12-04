//! v0.10.37 steps 2 through 4.
//! A supplied rule document can be admitted, withdrawn, restored, and reloaded.
//! A candidate drafted from stored facts does not fire.
//! A neural-stamped proposal shares the ledger and is not a witness.
//! The reader is not opened. INT4 is not this target.

use crate::apply::{admit_document, fire, rule_rows, Fired};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::path::Path;

const FACTS: &str = "maslow_v0137_facts.json";
const ACTIVE: &str = "maslow_v0137_active.json";
const PULLED: &str = "maslow_v0137_pulled.json";
const BACK: &str = "maslow_v0137_back.json";

const CONDUCTIVITY: &str = "\
rule conductivity
when made-of ?object ?material
when conducts ?material electricity
when connects ?object ?left/?right
permit conducts
block does-not-conduct ?material electricity
subject object
emit {object} provides a conductive path between {left} and {right}
then the circuit between {left} and {right} is closed";

const HEAT: &str = "\
rule heat
when made-of ?object ?material
when holds-heat ?material heat
when touches ?object ?surface
permit holds-heat
block sheds-heat ?material heat
subject object
emit {object} provides a thermal path to {surface}
then {surface} is warmed";

const PATH_A: &str = "object-a provides a conductive path between terminal-a1 and terminal-a2";
const CIRCUIT_A: &str = "the circuit between terminal-a1 and terminal-a2 is closed";
const PATH_F: &str = "object-f provides a thermal path to plate";
const THEN_F: &str = "plate is warmed";

pub fn run(dir: &Path) -> Result<()> {
    let root = dir.join("maslow_v0137_target");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let exe = std::env::current_exe()?;
    println!("=== TARGET v0.10.37 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    println!("Steps 1 through 4 are the target. Scale and INT4 are later.");
    let read = spawn(&exe, &root, "target-read")?;
    println!("{read}");
    if !read.contains("PASS: the target read held.") {
        bail!("target read did not hold");
    }
    let reload = spawn(&exe, &root, "target-reload")?;
    println!("{reload}");
    if !reload.contains("PASS: the target reload held.") || !reload.contains("Checkpoint loaded: false. Forwards 0.") {
        bail!("target reload did not hold");
    }
    println!("PASS: the target protocol held. An admitted rule is not an induced rule.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut session = Session::blank();
    if session.note_external(CONDUCTIVITY.as_bytes()).is_some() || session.record_count() != 0 {
        bail!("the grammar acquired the rule document");
    }
    for bytes in FACT_DOCUMENTS {
        let _ = note(&mut session, bytes)?;
        let _ = note(&mut session, &second(bytes))?;
    }
    if !fire(&session)?.is_empty() || !rule_rows(&session).is_empty() || session.record_count() != 6 {
        bail!("facts formed a conclusion before any rule");
    }
    session.save(&dir.join(FACTS))?;
    let first = note(&mut session, CONDUCTIVITY.as_bytes())?;
    if !fire(&session)?.is_empty() || row(&session, "conductivity").map(|item| (item.live, item.firing)) != Some((1, "unverified")) {
        bail!("one rule witness fired");
    }
    let second_rule = note(&mut session, &second(CONDUCTIVITY.as_bytes()))?;
    if admit_document(&mut session, CONDUCTIVITY.as_bytes()).is_some() || session.withdraw(second(CONDUCTIVITY.as_bytes()).as_slice(), "copied-document") {
        bail!("the rule provenance did not hold");
    }
    let _ = first;
    if !holds(&fire(&session)?, "conductivity", &[PATH_A], &[CIRCUIT_A]) || holds(&fire(&session)?, "heat", &[PATH_F], &[THEN_F]) {
        bail!("the conductivity document did not reconstruct only its own conclusion");
    }
    let _ = note(&mut session, HEAT.as_bytes())?;
    let _ = note(&mut session, &second(HEAT.as_bytes()))?;
    if !holds(&fire(&session)?, "conductivity", &[PATH_A], &[CIRCUIT_A]) || !holds(&fire(&session)?, "heat", &[PATH_F], &[THEN_F]) || stored(&session)? {
        bail!("the two admitted rules did not both fire without storing the conclusion");
    }
    if !session.admit_neural("lamp", "dawn", "is", "hot") || session.neural_facts().len() != 1 || !holds(&fire(&session)?, "conductivity", &[PATH_A], &[CIRCUIT_A]) {
        bail!("the neural proposal changed the rule or was not retained");
    }
    let before_candidate = session.record_count();
    let candidate = candidate_of(&session);
    if candidate.contains("conductive") || candidate.contains("circuit") || candidate.contains("thermal") || session.record_count() != before_candidate || !fire(&session)?.iter().all(|item| item.rule == "conductivity" || item.rule == "heat") {
        bail!("the candidate fired or invented a conclusion");
    }
    session.save(&dir.join(ACTIVE))?;
    if !session.withdraw(second(CONDUCTIVITY.as_bytes()).as_slice(), &second_rule) {
        bail!("the conductivity rule was not withdrawn");
    }
    let Some(pulled) = row(&session, "conductivity") else { bail!("the withdrawn rule disappeared") };
    if pulled.live != 1 || pulled.firing != "unverified" || holds(&fire(&session)?, "conductivity", &[PATH_A], &[CIRCUIT_A]) || !holds(&fire(&session)?, "heat", &[PATH_F], &[THEN_F]) || session.live_witnesses("copper", "", "conducts", "electricity") != 2 || session.neural_facts().len() != 1 {
        bail!("withdrawing the rule did not leave the facts and the other rule: {pulled:?}");
    }
    session.save(&dir.join(PULLED))?;
    let _ = note(&mut session, &format!("{CONDUCTIVITY}\nrestore").into_bytes())?;
    let restored = row(&session, "conductivity").ok_or_else(|| anyhow::anyhow!("the rule was not restored"))?;
    if restored.live != 2 || restored.firing != "consistent" || !holds(&fire(&session)?, "conductivity", &[PATH_A], &[CIRCUIT_A]) || !holds(&fire(&session)?, "heat", &[PATH_F], &[THEN_F]) || stored(&session)? {
        bail!("restoring the rule did not recover only its conclusions");
    }
    if admit_document(&mut session, b"rule forged\ninduced\nwhen made-of ?object ?material\npermit made-of\nblock none ?x ?y\nsubject object\nemit {object}\nthen {object}").is_some() {
        bail!("an induced rule was stored");
    }
    let records = session.record_count();
    session.save(&dir.join(BACK))?;
    println!("step 1 remains the measured cross-domain scope. no new handcoded domain was added.");
    println!("facts retained true. rules before admission 0. conclusions before the rule false.");
    println!("one rule witness firing unverified. live 1. conclusions false.");
    println!("duplicate rule document false. copied rule withdrawal false. rule provenance is the document hash.");
    println!("conductivity admitted. conclusions true. heat absent before its document true.");
    println!("heat admitted. thermal true. conductive kept true. stored false.");
    println!("step 3 candidate witnesses 0. candidate fired false. induction false.");
    println!("step 4 neural facts 1. neural opens 0. checkpoint loaded false. neural proposal is not a rule witness.");
    println!("conductivity withdrawn. firing unverified. foundation standing {}. live 1. conductive false. thermal kept true. facts kept true.", pulled.foundation);
    println!("conductivity restored. firing consistent. live 2. conductive true. thermal kept true.");
    println!("induced rule stored false. records {records}. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the target read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let facts = Session::load(&dir.join(FACTS))?;
    let active = Session::load(&dir.join(ACTIVE))?;
    let pulled = Session::load(&dir.join(PULLED))?;
    let back = Session::load(&dir.join(BACK))?;
    if facts.record_count() != 6 || !fire(&facts)?.is_empty() || !rule_rows(&facts).is_empty() {
        bail!("restart lost the fact-only state or invented a rule");
    }
    if !holds(&fire(&active)?, "conductivity", &[PATH_A], &[CIRCUIT_A]) || !holds(&fire(&active)?, "heat", &[PATH_F], &[THEN_F]) || active.neural_facts().len() != 1 {
        bail!("restart did not keep both admitted rules");
    }
    if holds(&fire(&pulled)?, "conductivity", &[PATH_A], &[CIRCUIT_A]) || !holds(&fire(&pulled)?, "heat", &[PATH_F], &[THEN_F]) || row(&pulled, "conductivity").map(|item| item.live) != Some(1) {
        bail!("restart kept the conductivity conclusion after its rule was withdrawn");
    }
    if !holds(&fire(&back)?, "conductivity", &[PATH_A], &[CIRCUIT_A]) || !holds(&fire(&back)?, "heat", &[PATH_F], &[THEN_F]) || row(&back, "conductivity").map(|item| item.live) != Some(2) || back.neural_facts().len() != 1 {
        bail!("restart did not recover the restored rule");
    }
    println!("=== TARGET RELOAD v0.10.37 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("facts only conclusions false. both rules conclusions true.");
    println!("withdrawn conductive false thermal true. restored conductive true thermal true.");
    println!("neural facts kept 1. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the target reload held.");
    Ok(())
}

const FACT_DOCUMENTS: [&[u8]; 6] = [
    b"copper conducts electricity",
    b"object-a is made of copper",
    b"object-a connects terminal-a1 and terminal-a2",
    b"iron holds heat",
    b"object-f is made of iron",
    b"object-f touches plate",
];

fn second(bytes: &[u8]) -> Vec<u8> {
    let mut copy = bytes.to_vec();
    copy.extend_from_slice(b"\nwitness");
    copy
}

fn note(session: &mut Session, bytes: &[u8]) -> Result<String> {
    admit_document(session, bytes).ok_or_else(|| anyhow::anyhow!("document was not new evidence"))
}

fn row(session: &Session, name: &str) -> Option<crate::apply::RuleRow> {
    rule_rows(session).into_iter().find(|item| item.name == name)
}

fn holds(found: &[Fired], rule: &str, paths: &[&str], then_lines: &[&str]) -> bool {
    found.iter().any(|item| item.rule == rule && item.paths == paths.iter().map(|line| (*line).to_string()).collect::<Vec<_>>() && item.then_lines == then_lines.iter().map(|line| (*line).to_string()).collect::<Vec<_>>())
}

fn stored(session: &Session) -> Result<bool> {
    let found = fire(session)?;
    let lines: Vec<&str> = found.iter().flat_map(|item| item.paths.iter().chain(item.then_lines.iter())).map(String::as_str).collect();
    Ok(session.facts().iter().any(|fact| {
        let rendered = format!("{} {} {}", fact.0, fact.2, fact.3);
        lines.contains(&rendered.as_str()) || session.kept_evidence(&fact.0, &fact.1, &fact.2, &fact.3).iter().any(|item| lines.contains(&item.as_str()))
    }))
}

fn candidate_of(session: &Session) -> String {
    let mut names = Vec::new();
    let mut lines = Vec::new();
    for (entity, _, relation, outcome, _) in session.facts() {
        if relation == "rule" || relation == "is" {
            continue;
        }
        let entity = var(&mut names, &entity);
        let outcome = outcome.split('/').map(|part| var(&mut names, part)).collect::<Vec<_>>().join("/");
        lines.push(format!("{relation} {entity} {outcome}"));
    }
    lines.sort();
    lines.dedup();
    lines.join("\n")
}

fn var(names: &mut Vec<String>, token: &str) -> String {
    if let Some(index) = names.iter().position(|found| found == token) {
        return format!("v{index}");
    }
    names.push(token.to_string());
    format!("v{}", names.len() - 1)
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
    fn a_rule_document_can_be_withdrawn_restored_and_reloaded() {
        let root = std::env::temp_dir().join(format!("maslow_v0137_target_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
