//! v0.10.64 validates a rule with held-out observations.
//! A reworded copy is not another observation.
//! Two mutually exclusive outcomes block. Discovery withdrawal stays withdrawn.
//! The reader is not opened. This is not autonomous learning.

use crate::form;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const MEMORY: &str = "maslow_v0164.json";

struct Part {
    relation: String,
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let form_source = dir.join("examples").join("form");
    let observe_source = dir.join("examples").join("observe");
    if !form_source.join("score.txt").is_file() || !observe_source.join("reformat").join("n2001-hot.txt").is_file() { bail!("the observe folders are missing") }
    let root = dir.join("maslow_v0164_observe");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    form::copy_tree(&form_source, &root.join("form"))?;
    form::copy_tree(&observe_source, &root.join("observe"))?;
    let exe = std::env::current_exe()?;
    println!("=== OBSERVE v0.10.64 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "observe-read")?;
    println!("{read}");
    if !read.contains("PASS: the observe read held.") { bail!("observe read did not hold") }
    let reload = spawn(&exe, &root, "observe-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the observe reload held.") { bail!("observe reload did not hold") }
    println!("PASS: the observe protocol held. A held-out observation is not a restated rule.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut session = Session::blank();
    let discovery = form::admit_dir(&dir.join("form").join("discover"), &mut session)?;
    let found = form::search(&session);
    if found.len() != 1 { bail!("the searched relation was not the measured one") }
    let rule = &found[0];
    let when = decode_many(&rule.0)?;
    let then = decode(&rule.1).ok_or_else(|| anyhow::anyhow!("the consequent did not decode"))?;
    let basis = holders(&session, &when, &then);
    if basis.len() < 2 { bail!("the discovery observations did not support the relation") }
    form::admit_dir(&dir.join("form").join("later"), &mut session)?;
    let early = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the early question was refused"))?;
    if early.decision != "missing" { bail!("ask licensed before a held-out observation") }
    admit_tree(&dir.join("observe").join("hold").join("n2001"), &mut session)?;
    if supporters(&session, &basis, &when, &then) != vec!["n2001".to_string()] { bail!("one held-out entity was not counted") }
    let hot_before = session.live_witnesses("n2001", "dawn", "is", "hot");
    let reformatted = std::fs::read(dir.join("observe").join("reformat").join("n2001-hot.txt"))?;
    if session.note_observation(&reformatted).is_some() || session.live_witnesses("n2001", "dawn", "is", "hot") != hot_before {
        bail!("the reformatted sentence added support");
    }
    if supporters(&session, &basis, &when, &then).len() != 1 { bail!("the reformatted sentence counted as another observation") }
    let still = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the reformatted question was refused"))?;
    if still.decision != "missing" { bail!("one observation licensed the rule") }
    admit_tree(&dir.join("observe").join("hold").join("n2002"), &mut session)?;
    let observed = supporters(&session, &basis, &when, &then);
    if observed != vec!["n2001".to_string(), "n2002".to_string()] { bail!("the second held-out entity was not independent: {observed:?}") }
    let first = std::fs::read(dir.join("observe").join("hold").join("n2001").join("hot-a.txt"))?;
    let second = std::fs::read(dir.join("observe").join("hold").join("n2002").join("hot-a.txt"))?;
    if !session.retain_observed(&rule.0, &rule.1, &basis, &[&first, &second]) { bail!("the observed rule was not retained") }
    let asked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the observed question was not answered"))?;
    if asked.decision != "licensed" || asked.surface != "n1010 is open at market" || asked.weights_loaded || session.live_witnesses("n1010", "market", "is", "open") != 0 {
        bail!("ask did not return the unstored license");
    }
    let cold_a = std::fs::read(dir.join("observe").join("contradict").join("cold-a.txt"))?;
    let cold_a_cap = session.note_observation(&cold_a).ok_or_else(|| anyhow::anyhow!("the first contradiction was not stored"))?;
    let one = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("one contradiction refused the question"))?;
    if one.decision != "licensed" || session.live_witnesses("n1010", "dawn", "is", "cold") != 1 { bail!("one contradictory witness blocked the license") }
    let cold_b = std::fs::read(dir.join("observe").join("contradict").join("cold-b.txt"))?;
    let cold_b_cap = session.note_observation(&cold_b).ok_or_else(|| anyhow::anyhow!("the second contradiction was not stored"))?;
    let blocked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the contradicted question was refused"))?;
    if blocked.decision != "missing" || session.live_witnesses("n1010", "dawn", "is", "hot") < 2 { bail!("cold did not block hot") }
    if !session.withdraw(&cold_a, &cold_a_cap) || !session.withdraw(&cold_b, &cold_b_cap) { bail!("the contradiction did not withdraw") }
    let cleared = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the cleared question was not answered"))?;
    if cleared.decision != "licensed" { bail!("withdrawing the contradiction did not restore the license") }
    for (path, capability) in &discovery {
        let bytes = std::fs::read(path)?;
        if !session.withdraw(&bytes, capability) { bail!("a discovery document did not withdraw") }
    }
    let dropped = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the withdrawn question was refused"))?;
    if dropped.decision != "missing" || session.live_witnesses("n2001", "market", "is", "open") < 2 || session.live_witnesses("n1010", "dawn", "is", "hot") < 2 {
        bail!("discovery withdrawal did not leave the held-out observations in place");
    }
    if basis.iter().any(|entity| session.live_witnesses(entity, "market", "is", "open") >= 2) { bail!("discovery evidence remained") }
    if session.live_witnesses("kept", &rule.0, "rule", &rule.1) < 2 { bail!("the rule record was deleted instead of invalidated") }
    session.save(&dir.join(MEMORY))?;
    for name in ["form", "observe"] {
        let _ = std::fs::remove_dir_all(dir.join(name));
    }
    println!("search once 1. rule document false. independent observations 2.");
    println!("reformatted support added false. ask licensed {}. stored false.", asked.surface);
    println!("one contradictory witness blocked false. exclusive cold blocked hot true.");
    println!("discovery withdrawn. held-out observations kept true. ask missing. rule record kept true.");
    println!("neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the observe read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if dir.join("form").exists() || dir.join("observe").exists() { bail!("reload found evidence files") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let asked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the reloaded question was refused"))?;
    if asked.decision != "missing" || session.live_witnesses("n1010", "market", "is", "open") != 0 || session.live_witnesses("n2001", "market", "is", "open") < 2 || session.live_witnesses("n2002", "dawn", "is", "hot") < 2 {
        bail!("reload licensed from the held-out observations or lost them: [{}]", asked.decision);
    }
    let rules = session.facts().iter().filter(|fact| fact.2 == "rule").count();
    if rules != 1 { bail!("reload lost the rule record") }
    println!("=== OBSERVE RELOAD v0.10.64 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("withdrawn discovery still missing. held-out observations kept true. stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the observe reload held.");
    Ok(())
}

fn holders(session: &Session, when: &[Part], then: &Part) -> Vec<String> {
    let mut entities = BTreeSet::new();
    for fact in session.facts() {
        if fact.2 != "rule" {
            entities.insert(fact.0);
        }
    }
    let mut held: Vec<String> = entities.into_iter().filter(|entity| pattern(session, entity, when, then)).collect();
    held.sort();
    held
}

fn supporters(session: &Session, basis: &[String], when: &[Part], then: &Part) -> Vec<String> {
    holders(session, when, then).into_iter().filter(|entity| !basis.iter().any(|known| known == entity)).collect()
}

fn pattern(session: &Session, entity: &str, when: &[Part], then: &Part) -> bool {
    when.iter().all(|part| held(session, entity, part)) && held(session, entity, then)
}

fn held(session: &Session, entity: &str, part: &Part) -> bool {
    session.live_witnesses(entity, &part.context, &part.relation, &part.outcome) >= 2
}

fn decode_many(key: &str) -> Result<Vec<Part>> {
    let parts: Vec<Part> = key.split('+').filter_map(decode).collect();
    if parts.len() < 2 { bail!("the antecedent did not decode") }
    Ok(parts)
}

fn decode(key: &str) -> Option<Part> {
    let mut parts = key.split(':');
    Some(Part { relation: parts.next()?.to_string(), context: parts.next()?.to_string(), outcome: parts.next()?.to_string() })
}

fn admit_tree(dir: &Path, session: &mut Session) -> Result<Vec<(PathBuf, String)>> {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|entry| entry.ok().map(|found| found.path())).filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("txt")).collect();
    files.sort();
    let mut kept = Vec::new();
    for path in files {
        let bytes = std::fs::read(&path)?;
        let Some(capability) = session.note_observation(&bytes) else { bail!("an observation was not new: {}", path.display()) };
        kept.push((path, capability));
    }
    if kept.is_empty() { bail!("there was no observation") }
    Ok(kept)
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
    fn held_out_observations_license_and_discovery_withdrawal_persists() {
        let root = std::env::temp_dir().join(format!("maslow_v0164_observe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("form"), &root.join("form")).unwrap();
        crate::form::copy_tree(&crate_root.join("examples").join("observe"), &root.join("observe")).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
