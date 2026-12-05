//! v0.10.66 selects validators from the ledger.
//! The names are not written into the selector.
//! Source independence stays unresolved. The live opposing threshold stays at two.
//! A floor of one is measured and not adopted. The reader is not opened.

use crate::form;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const MEMORY: &str = "maslow_v0166.json";

struct Part {
    relation: String,
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let needed = [
        dir.join("examples").join("form").join("score.txt"),
        dir.join("examples").join("observe").join("hold").join("n2001").join("hot-a.txt"),
        dir.join("examples").join("screen").join("n2003").join("hot-a.txt"),
        dir.join("examples").join("choose").join("score.txt"),
    ];
    if needed.iter().any(|path| !path.is_file()) { bail!("the choose folders are missing") }
    let root = dir.join("maslow_v0166_choose");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    for name in ["form", "observe", "screen", "choose"] {
        form::copy_tree(&dir.join("examples").join(name), &root.join(name))?;
    }
    let exe = std::env::current_exe()?;
    println!("=== CHOOSE v0.10.66 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "choose-read")?;
    println!("{read}");
    if !read.contains("PASS: the choose read held.") { bail!("choose read did not hold") }
    let reload = spawn(&exe, &root, "choose-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the choose reload held.") { bail!("choose reload did not hold") }
    println!("PASS: the choose protocol held. A measured floor is not a new threshold.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut session = Session::blank();
    form::admit_dir(&dir.join("form").join("discover"), &mut session)?;
    let found = form::search(&session);
    if found.len() != 1 { bail!("the searched relation was not the measured one") }
    let rule = &found[0];
    let when = decode_many(&rule.0)?;
    let then = decode(&rule.1).ok_or_else(|| anyhow::anyhow!("the consequent did not decode"))?;
    let basis = holders(&session, &when, &then);
    form::admit_dir(&dir.join("form").join("later"), &mut session)?;
    for entity in ["n2001", "n2002"] {
        admit_tree(&dir.join("observe").join("hold").join(entity), &mut session)?;
    }
    for entity in ["n2004", "n2005"] {
        admit_tree(&dir.join("choose").join(entity), &mut session)?;
    }
    admit_tree(&dir.join("screen").join("n2003"), &mut session)?;
    let stray = std::fs::read(dir.join("choose").join("stray").join("market-a.txt"))?;
    if session.note_observation(&stray).is_none() { bail!("the stray witness was not stored") }
    let selected = holders(&session, &when, &then).into_iter().filter(|entity| !basis.iter().any(|known| known == entity)).collect::<Vec<_>>();
    let expected = load_lines(&dir.join("choose").join("score.txt"))?;
    let absent = load_lines(&dir.join("choose").join("score-absent.txt"))?;
    if selected != expected || absent.iter().any(|entity| selected.iter().any(|found| found == entity)) { bail!("the selector did not match the held-out score: {selected:?}") }
    let (independent, shared) = source_report(&session, &selected);
    if independent || shared != 2 { bail!("source independence was claimed or the shared source was not counted") }
    let first = std::fs::read(dir.join("observe").join("hold").join("n2001").join("hot-a.txt"))?;
    let second = std::fs::read(dir.join("observe").join("hold").join("n2002").join("hot-a.txt"))?;
    if !session.retain_screened(&rule.0, &rule.1, &basis, &selected, &[&first, &second]) { bail!("the selected rule was not retained") }
    let stray_floor = decision(&mut session, 1)?;
    let stray_live = decision(&mut session, 2)?;
    if stray_floor != "licensed" || stray_live != "licensed" { bail!("a stray witness changed the license") }
    let market_a = std::fs::read(dir.join("screen").join("oppose").join("market-a.txt"))?;
    let market_a_cap = session.note_observation(&market_a).ok_or_else(|| anyhow::anyhow!("the first contradicting witness was not stored"))?;
    let one_floor = decision(&mut session, 1)?;
    let one_live = decision(&mut session, 2)?;
    if one_floor != "missing" || one_live != "licensed" { bail!("the one-witness floors were not distinct: {one_floor} {one_live}") }
    let market_b = std::fs::read(dir.join("screen").join("oppose").join("market-b.txt"))?;
    let market_b_cap = session.note_observation(&market_b).ok_or_else(|| anyhow::anyhow!("the second contradicting witness was not stored"))?;
    let two_floor = decision(&mut session, 1)?;
    let two_live = decision(&mut session, 2)?;
    if two_floor != "missing" || two_live != "missing" { bail!("two witnesses did not block both floors") }
    if !session.withdraw(&market_a, &market_a_cap) || !session.withdraw(&market_b, &market_b_cap) { bail!("the contradiction did not withdraw") }
    let restored = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the restored question was refused"))?;
    if restored.decision != "licensed" || restored.surface != "n1010 is open at market" || restored.weights_loaded || session.live_witnesses("n1010", "market", "is", "open") != 0 {
        bail!("the live threshold did not restore the license");
    }
    session.save(&dir.join(MEMORY))?;
    for name in ["form", "observe", "screen", "choose"] {
        let _ = std::fs::remove_dir_all(dir.join(name));
    }
    println!("selected from the ledger {}. score matched true.", selected.len());
    println!("source independence false. shared source harness entities {shared}.");
    println!("stray witness floor 1 blocked false. one contradicting witness floor 1 blocked true. floor 2 blocked false.");
    println!("two contradicting witnesses blocked both floors. live threshold remains 2.");
    println!("ask licensed {}. stored false. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.", restored.surface);
    println!("PASS: the choose read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    for name in ["form", "observe", "screen", "choose"] {
        if dir.join(name).exists() { bail!("reload found evidence files") }
    }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let asked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the reloaded question was refused"))?;
    let measured = session.ask_floor("what is n1010 at market", 1).ok_or_else(|| anyhow::anyhow!("the measured floor was refused"))?;
    if asked.decision != "licensed" || measured.decision != "licensed" || asked.weights_loaded { bail!("reload did not keep the live threshold") }
    println!("=== CHOOSE RELOAD v0.10.66 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("live threshold 2 licensed. measured floor 1 licensed because the contradiction is gone. stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the choose reload held.");
    Ok(())
}

fn decision(session: &mut Session, floor: usize) -> Result<String> {
    Ok(session.ask_floor("what is n1010 at market", floor).ok_or_else(|| anyhow::anyhow!("a floor question was refused"))?.decision.to_string())
}

fn source_report(session: &Session, selected: &[String]) -> (bool, usize) {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut unmarked = false;
    for entity in selected {
        let marks = session.source_marks(entity);
        if marks.is_empty() {
            unmarked = true;
        }
        for mark in marks {
            *counts.entry(mark).or_default() += 1;
        }
    }
    let shared = counts.get("harness").copied().unwrap_or(0);
    let independent = !unmarked && !selected.is_empty() && counts.len() == selected.len() && counts.values().all(|count| *count == 1);
    (independent, shared)
}

fn holders(session: &Session, when: &[Part], then: &Part) -> Vec<String> {
    let mut entities = BTreeSet::new();
    for fact in session.facts() {
        if fact.2 != "rule" {
            entities.insert(fact.0);
        }
    }
    let mut held: Vec<String> = entities.into_iter().filter(|entity| when.iter().all(|part| session.live_witnesses(entity, &part.context, &part.relation, &part.outcome) >= 2) && session.live_witnesses(entity, &then.context, &then.relation, &then.outcome) >= 2).collect();
    held.sort();
    held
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

fn admit_tree(dir: &Path, session: &mut Session) -> Result<()> {
    let mut files: Vec<_> = std::fs::read_dir(dir)?.filter_map(|entry| entry.ok().map(|found| found.path())).filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("txt")).collect();
    files.sort();
    if files.is_empty() { bail!("there was no observation") }
    for path in files {
        let bytes = std::fs::read(&path)?;
        if session.note_observation(&bytes).is_none() { bail!("an observation was not new: {}", path.display()) }
    }
    Ok(())
}

fn load_lines(path: &Path) -> Result<Vec<String>> {
    let mut lines: Vec<String> = std::fs::read_to_string(path)?.lines().map(|line| line.trim().to_string()).filter(|line| !line.is_empty()).collect();
    lines.sort();
    Ok(lines)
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
    fn validators_are_selected_and_the_one_witness_floor_is_only_measured() {
        let root = std::env::temp_dir().join(format!("maslow_v0166_choose_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        for name in ["form", "observe", "screen", "choose"] {
            crate::form::copy_tree(&crate_root.join("examples").join(name), &root.join(name)).unwrap();
        }
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
