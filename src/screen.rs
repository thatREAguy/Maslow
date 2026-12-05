//! v0.10.65 checks the validation facts, and the held-out contradictions, on every ask.
//! Document hashes are not an independent source. The reader is not opened.

use crate::form;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const MEMORY: &str = "maslow_v0165.json";

struct Part {
    relation: String,
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let form_source = dir.join("examples").join("form");
    let observe_source = dir.join("examples").join("observe");
    let screen_source = dir.join("examples").join("screen");
    if !form_source.join("score.txt").is_file() || !observe_source.join("hold").join("n2001").join("hot-a.txt").is_file() || !screen_source.join("oppose").join("market-a.txt").is_file() {
        bail!("the screen folders are missing")
    }
    let root = dir.join("maslow_v0165_screen");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    form::copy_tree(&form_source, &root.join("form"))?;
    form::copy_tree(&observe_source, &root.join("observe"))?;
    form::copy_tree(&screen_source, &root.join("screen"))?;
    let exe = std::env::current_exe()?;
    println!("=== SCREEN v0.10.65 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "screen-read")?;
    println!("{read}");
    if !read.contains("PASS: the screen read held.") { bail!("screen read did not hold") }
    let reload = spawn(&exe, &root, "screen-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the screen reload held.") { bail!("screen reload did not hold") }
    println!("PASS: the screen protocol held. A favorable pair is not the whole evidence.");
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
    if basis.len() < 2 { bail!("the discovery observations did not support the relation") }
    form::admit_dir(&dir.join("form").join("later"), &mut session)?;
    let kept_2001 = admit_tree(&dir.join("observe").join("hold").join("n2001"), &mut session)?;
    admit_tree(&dir.join("observe").join("hold").join("n2002"), &mut session)?;
    admit_tree(&dir.join("screen").join("n2003"), &mut session)?;
    let market_a = std::fs::read(dir.join("screen").join("oppose").join("market-a.txt"))?;
    let market_a_cap = session.note_observation(&market_a).ok_or_else(|| anyhow::anyhow!("the first contradicting witness was not stored"))?;
    let first = std::fs::read(dir.join("observe").join("hold").join("n2001").join("hot-a.txt"))?;
    let second = std::fs::read(dir.join("observe").join("hold").join("n2002").join("hot-a.txt"))?;
    let validators = vec!["n2001".to_string(), "n2002".to_string()];
    if !session.retain_screened(&rule.0, &rule.1, &basis, &validators, &[&first, &second]) { bail!("the screened rule was not retained") }
    let open = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("one contradiction refused the question"))?;
    if open.decision != "licensed" || session.live_witnesses("n2003", "market", "is", "shut") != 1 { bail!("one contradicting witness blocked the license") }
    let market_b = std::fs::read(dir.join("screen").join("oppose").join("market-b.txt"))?;
    let market_b_cap = session.note_observation(&market_b).ok_or_else(|| anyhow::anyhow!("the second contradicting witness was not stored"))?;
    let blocked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the contradicted question was refused"))?;
    if blocked.decision != "missing" || session.live_witnesses("n2001", "market", "is", "open") < 2 || session.live_witnesses("n2002", "market", "is", "open") < 2 {
        bail!("the contradicting held-out entity did not block both supporters");
    }
    if !session.withdraw(&market_a, &market_a_cap) || !session.withdraw(&market_b, &market_b_cap) { bail!("the contradicting observation did not withdraw") }
    let asked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the cleared question was not answered"))?;
    if asked.decision != "licensed" || asked.surface != "n1010 is open at market" || asked.weights_loaded || session.live_witnesses("n1010", "market", "is", "open") != 0 {
        bail!("ask did not return the unstored license after the contradiction was withdrawn");
    }
    for (path, capability) in &kept_2001 {
        let bytes = std::fs::read(path)?;
        if !session.withdraw(&bytes, capability) { bail!("a validation document did not withdraw") }
    }
    let dropped = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the validation question was refused"))?;
    if dropped.decision != "missing" || session.live_witnesses("n2001", "dawn", "is", "hot") != 0 || session.live_witnesses("n2002", "market", "is", "open") < 2 || basis.iter().any(|entity| session.live_witnesses(entity, "market", "is", "open") < 2) {
        bail!("withdrawing one validator did not leave the discovery and the other validator");
    }
    if session.live_witnesses("kept", &rule.0, "rule", &rule.1) < 2 { bail!("the rule record was deleted instead of invalidated") }
    session.save(&dir.join(MEMORY))?;
    for name in ["form", "observe", "screen"] {
        let _ = std::fs::remove_dir_all(dir.join(name));
    }
    println!("source independence false. separate entities 2. rule document false.");
    println!("one contradicting witness blocked false. held-out n2003 blocked true. supporters kept true.");
    println!("contradiction withdrawn. ask licensed {}. stored false.", asked.surface);
    println!("n2001 validation withdrawn. n2002 kept true. discovery kept true. ask missing. rule record kept true.");
    println!("neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the screen read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if dir.join("form").exists() || dir.join("observe").exists() || dir.join("screen").exists() { bail!("reload found evidence files") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let asked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the reloaded question was refused"))?;
    if asked.decision != "missing" || session.live_witnesses("n2001", "dawn", "is", "hot") != 0 || session.live_witnesses("n2002", "market", "is", "open") < 2 {
        bail!("reload licensed without the withdrawn validation or lost the other validator: [{}]", asked.decision);
    }
    if session.facts().iter().filter(|fact| fact.2 == "rule").count() != 1 { bail!("reload lost the rule record") }
    println!("=== SCREEN RELOAD v0.10.65 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("withdrawn validation still missing. other validator kept true. stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the screen reload held.");
    Ok(())
}

fn holders(session: &Session, when: &[Part], then: &Part) -> Vec<String> {
    let mut entities = BTreeSet::new();
    for fact in session.facts() {
        if fact.2 != "rule" {
            entities.insert(fact.0);
        }
    }
    let mut held: Vec<String> = entities.into_iter().filter(|entity| when.iter().all(|part| live(session, entity, part)) && live(session, entity, then)).collect();
    held.sort();
    held
}

fn live(session: &Session, entity: &str, part: &Part) -> bool {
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
    fn validation_withdrawal_and_a_contradicting_holdout_block_the_license() {
        let root = std::env::temp_dir().join(format!("maslow_v0165_screen_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("form"), &root.join("form")).unwrap();
        crate::form::copy_tree(&crate_root.join("examples").join("observe"), &root.join("observe")).unwrap();
        crate::form::copy_tree(&crate_root.join("examples").join("screen"), &root.join("screen")).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
