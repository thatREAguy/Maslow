//! v0.10.63 puts contradiction, validation and withdrawal on `ask`.
//! The rule witnesses are files. A copy is not a second witness.
//! Two opposing witnesses block an antecedent. The withdrawn license is the reloaded state.
//! Source independence is not claimed. The reader is not opened.

use crate::form;
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::path::Path;
use std::time::Instant;

const MEMORY: &str = "maslow_v0163.json";

pub fn run(dir: &Path) -> Result<()> {
    let form_source = dir.join("examples").join("form");
    let guard_source = dir.join("examples").join("guard");
    if !form_source.join("score.txt").is_file() || !guard_source.join("rule-a.txt").is_file() { bail!("the guard folders are missing") }
    let root = dir.join("maslow_v0163_guard");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    form::copy_tree(&form_source, &root.join("form"))?;
    form::copy_tree(&guard_source, &root.join("guard"))?;
    let exe = std::env::current_exe()?;
    println!("=== GUARD v0.10.63 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "guard-read")?;
    println!("{read}");
    if !read.contains("PASS: the guard read held.") { bail!("guard read did not hold") }
    let reload = spawn(&exe, &root, "guard-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the guard reload held.") { bail!("guard reload did not hold") }
    println!("PASS: the guard protocol held. A withdrawn license stays withdrawn.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut session = Session::blank();
    form::admit_dir(&dir.join("form").join("discover"), &mut session)?;
    let found = form::search(&session);
    if found.len() != 1 { bail!("the searched relation was not the measured one") }
    let rule = &found[0];
    form::admit_dir(&dir.join("form").join("later"), &mut session)?;
    let before = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the unvalidated question was refused"))?;
    if before.decision != "missing" { bail!("ask licensed a rule that had not been admitted") }
    let copy = std::fs::read(dir.join("guard").join("rule-copy.txt"))?;
    let original = std::fs::read(dir.join("guard").join("rule-a.txt"))?;
    if copy != original { bail!("the copy was not the same document") }
    let (first_bytes, first_cap) = admit_rule(&dir.join("guard").join("rule-a.txt"), &mut session, rule)?;
    if session.note_bound(&copy, &[claim(rule)]).is_some() { bail!("the copied rule document counted") }
    let (_second_bytes, _second_cap) = admit_rule(&dir.join("guard").join("rule-b.txt"), &mut session, rule)?;
    if session.live_witnesses("kept", &rule.0, "rule", &rule.1) != 2 { bail!("the external rule did not reach two witnesses") }
    let asked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the validated question was not answered"))?;
    if asked.decision != "licensed" || asked.surface != "n1010 is open at market" || asked.weights_loaded || session.live_witnesses("n1010", "market", "is", "open") != 0 {
        bail!("ask did not return the unstored license");
    }
    let one = std::fs::read(dir.join("guard").join("oppose").join("n1010-not-a.txt"))?;
    let one_cap = session.note_external(&one).ok_or_else(|| anyhow::anyhow!("the first opposition was not stored"))?;
    let still = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("one opposition refused the question"))?;
    if still.decision != "licensed" { bail!("one opposing witness blocked the license") }
    let two = std::fs::read(dir.join("guard").join("oppose").join("n1010-not-b.txt"))?;
    let two_cap = session.note_external(&two).ok_or_else(|| anyhow::anyhow!("the second opposition was not stored"))?;
    let blocked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the opposed question was refused"))?;
    if blocked.decision != "missing" || session.live_witnesses("n1010", "dawn", "is", "hot") < 2 { bail!("two opposing witnesses did not block only the license") }
    if !session.withdraw(&one, &one_cap) || !session.withdraw(&two, &two_cap) { bail!("the opposition did not withdraw") }
    let cleared = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the cleared question was not answered"))?;
    if cleared.decision != "licensed" { bail!("withdrawing the opposition did not restore the license") }
    let started = Instant::now();
    for _ in 0..200 {
        let again = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("a timed question was refused"))?;
        if again.decision != "licensed" || again.weights_loaded { bail!("a timed ask left the license") }
    }
    let elapsed_us = started.elapsed().as_micros();
    if !session.withdraw(&first_bytes, &first_cap) { bail!("the rule witness did not withdraw") }
    let dropped = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the withdrawn question was refused"))?;
    if dropped.decision != "missing" || session.live_witnesses("kept", &rule.0, "rule", &rule.1) != 1 || session.live_witnesses("n1010", "dawn", "is", "hot") < 2 || session.live_witnesses("n1010", "frost", "is", "shut") < 2 {
        bail!("the withdrawn rule did not stay out of the answer");
    }
    session.save(&dir.join(MEMORY))?;
    for name in ["form", "guard"] {
        let _ = std::fs::remove_dir_all(dir.join(name));
    }
    println!("proposal admitted false. copied rule document false. source independence false.");
    println!("external witnesses 2. ask licensed {}. stored false.", asked.surface);
    println!("one opposing witness blocked false. two opposing witnesses blocked true. opposition withdrawn. ask licensed.");
    println!("structural lookup 200 calls in {elapsed_us} us. neural opens 0. forwards 0.");
    println!("rule witness withdrawn. ask missing. saved after withdrawal. antecedents kept true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the guard read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if dir.join("form").exists() || dir.join("guard").exists() { bail!("reload found evidence files") }
    let mut session = Session::load(&dir.join(MEMORY))?;
    let asked = session.ask("what is n1010 at market").ok_or_else(|| anyhow::anyhow!("the reloaded question was refused"))?;
    if asked.decision != "missing" || asked.weights_loaded || session.live_witnesses("n1010", "market", "is", "open") != 0 {
        bail!("reload restored a withdrawn license: [{}]", asked.decision);
    }
    if session.live_witnesses("n1010", "dawn", "is", "hot") < 2 || session.live_witnesses("n1010", "frost", "is", "shut") < 2 {
        bail!("reload lost the antecedents");
    }
    let rules = session.facts().iter().filter(|fact| fact.2 == "rule").count();
    if rules != 1 { bail!("reload lost the rule record") }
    println!("=== GUARD RELOAD v0.10.63 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("withdrawn license still missing. stored false. antecedents kept true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the guard reload held.");
    Ok(())
}

fn admit_rule(path: &Path, session: &mut Session, rule: &(String, String)) -> Result<(Vec<u8>, String)> {
    let bytes = std::fs::read(path)?;
    let (when, then) = read_rule(&bytes).ok_or_else(|| anyhow::anyhow!("a rule file did not state the relation"))?;
    if when != rule.0 || then != rule.1 { bail!("a rule file did not match the searched relation") }
    let capability = session.note_bound(&bytes, &[claim(rule)]).ok_or_else(|| anyhow::anyhow!("a rule file was not a new witness"))?;
    Ok((bytes, capability))
}

fn claim(rule: &(String, String)) -> BoundClaim {
    BoundClaim { entity: "kept".into(), context: rule.0.clone(), relation: "rule".into(), outcome: rule.1.clone() }
}

fn read_rule(bytes: &[u8]) -> Option<(String, String)> {
    let text = std::str::from_utf8(bytes).ok()?;
    let mut when = None;
    let mut then = None;
    for line in text.lines() {
        let line = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if let Some(rest) = line.strip_prefix("when ") { when = Some(rest.to_string()); }
        if let Some(rest) = line.strip_prefix("then ") { then = Some(rest.to_string()); }
    }
    Some((when?, then?))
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
    fn ask_keeps_a_withdrawn_license_withdrawn() {
        let root = std::env::temp_dir().join(format!("maslow_v0163_guard_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("form"), &root.join("form")).unwrap();
        crate::form::copy_tree(&crate_root.join("examples").join("guard"), &root.join("guard")).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
