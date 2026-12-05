//! v0.10.68 validates every discovered candidate.
//! The expected rule is not an argument. Ground files are opened only after admission.
//! A global contradiction rejects a candidate. An outside context does not.
//! The v0.10.67 five-seed reference is repeated unchanged. The reader is not opened.

use crate::form;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::mklb;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const MEMORY: &str = "maslow_v0168.json";
const GROUND: &str = "maslow_v0168_ground.txt";
const REFERENCE_DISCOVERY: &str = "seeds 5. discovery 18/45 precision 0.40 recall 1.00. selection 10/10 precision 1.00 recall 1.00.";
const REFERENCE_FLOORS: &str = "floor1 incorrect 0 refusal 15 of 30. floor2 incorrect 0 refusal 15 of 30.";

struct Clause {
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let needed = dir.join("examples").join("exact").join("reference").join("7").join("ground.txt");
    if !needed.is_file() { bail!("the exact folders are missing") }
    let root = dir.join("maslow_v0168_exact");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    form::copy_tree(&dir.join("examples").join("exact"), &root.join("exact"))?;
    let exe = std::env::current_exe()?;
    println!("=== EXACT v0.10.68 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let reference_root = root.join("reference-check");
    std::fs::create_dir_all(&reference_root)?;
    let reference = spawn(&exe, &reference_root, "mklb-read")?;
    if !reference.contains(REFERENCE_DISCOVERY) || !reference.contains(REFERENCE_FLOORS) || !reference.contains("PASS: the mklb read held.") {
        bail!("the frozen five-seed reference moved");
    }
    println!("frozen reference held. {REFERENCE_DISCOVERY}");
    println!("frozen reference held. {REFERENCE_FLOORS}");
    let read = spawn(&exe, &root, "exact-read")?;
    println!("{read}");
    if !read.contains("PASS: the exact read held.") { bail!("exact read did not hold") }
    let reload = spawn(&exe, &root, "exact-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the exact reload held.") { bail!("exact reload did not hold") }
    println!("PASS: the exact protocol held. An exact sentence is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let reference_root = dir.join("reference-check");
    std::fs::create_dir_all(&reference_root)?;
    mklb::read(&reference_root)?;
    let frozen = std::fs::read_to_string(reference_root.join("mklb_reference.txt"))?;
    if !frozen.contains(REFERENCE_DISCOVERY) || !frozen.contains(REFERENCE_FLOORS) { bail!("the frozen five-seed reference moved") }
    let mut last_ground = String::new();
    for kind in ["reference", "unseen"] {
        let mut seeds = 0usize;
        let mut candidates = 0usize;
        let mut admitted = 0usize;
        let mut exact = 0usize;
        let mut asked = 0usize;
        let mut folders = std::fs::read_dir(dir.join("exact").join(kind))?.filter_map(|entry| entry.ok().map(|found| found.path())).filter(|path| path.is_dir()).collect::<Vec<_>>();
        folders.sort();
        for folder in folders {
            let (found, kept, matched, total, ground) = judge(dir, &folder)?;
            candidates += found;
            admitted += kept;
            exact += matched;
            asked += total;
            seeds += 1;
            last_ground = ground;
        }
        if seeds == 0 || exact != asked { bail!("{kind} did not match the ground") }
        println!("{kind} seeds {seeds}. candidates {candidates}. admitted {admitted}. exact {exact}/{asked}.");
    }
    std::fs::write(dir.join(GROUND), last_ground)?;
    println!("expected rule supplied false. source marks govern admission false. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the exact read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let session = Session::load(&dir.join(MEMORY))?;
    let (matched, total) = score(&session, &std::fs::read_to_string(dir.join(GROUND))?)?;
    if matched != total || total == 0 { bail!("reload did not keep the exact answers") }
    println!("=== EXACT RELOAD v0.10.68 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("exact {matched}/{total}. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the exact reload held.");
    Ok(())
}

fn judge(work: &Path, folder: &Path) -> Result<(usize, usize, usize, usize, String)> {
    let mut session = Session::blank();
    admit_tree(&folder.join("discovery"), &mut session)?;
    let found = form::search(&session);
    let discovery = entities(&session);
    admit_tree(&folder.join("hold"), &mut session)?;
    let admitted = accept(&mut session, &discovery, &found)?;
    let ground = std::fs::read_to_string(folder.join("ground.txt"))?;
    let expected = ground.lines().filter(|line| line.starts_with("rule ")).map(|line| line.trim().to_string()).collect::<BTreeSet<_>>();
    let got = admitted.iter().map(|(when, then)| format!("rule {when} -> {then}")).collect::<BTreeSet<_>>();
    if got != expected { bail!("admitted rules did not match the ground at {}", folder.display()) }
    let (matched, total) = score(&session, &ground)?;
    if matched != total { bail!("an answer did not match the ground at {}", folder.display()) }
    session.save(&work.join(MEMORY))?;
    for name in ["discovery", "hold"] {
        let _ = std::fs::remove_dir_all(folder.join(name));
    }
    Ok((found.len(), admitted.len(), matched, total, ground))
}

fn accept(session: &mut Session, discovery: &BTreeSet<String>, found: &[(String, String)]) -> Result<Vec<(String, String)>> {
    let mut admitted = Vec::new();
    for (when_key, then_key) in found {
        let when = decode_many(when_key)?;
        let then = decode(then_key).ok_or_else(|| anyhow::anyhow!("a candidate did not decode"))?;
        let supporters = outsiders(session, discovery).into_iter().filter(|entity| holds(session, entity, &when, &then)).collect::<Vec<_>>();
        let global = outsiders(session, discovery).into_iter().filter(|entity| global_conflict(session, entity, &when, &then)).count();
        if supporters.len() < 2 || global > 0 { continue; }
        let basis = discovery.iter().filter(|entity| holds(session, entity, &when, &then)).cloned().collect::<Vec<_>>();
        let first = document(&supporters[0], &when[0]);
        let second = document(&supporters[1], &when[0]);
        if !session.retain_screened(when_key, then_key, &basis, &supporters, &[&first, &second]) { bail!("a supported candidate was not retained") }
        admitted.push((when_key.clone(), then_key.clone()));
    }
    Ok(admitted)
}

fn score(session: &Session, ground: &str) -> Result<(usize, usize)> {
    let mut lines = ground.lines().filter(|line| !line.trim().is_empty());
    let mut matched = 0usize;
    let mut total = 0usize;
    let mut pending = None;
    while let Some(line) = lines.next() {
        if let Some(question) = line.strip_prefix("ask ") {
            pending = Some(question.to_string());
        } else if let Some(answer) = line.strip_prefix("answer ") {
            let question = pending.take().ok_or_else(|| anyhow::anyhow!("an answer had no question"))?;
            let found = session_ask(session, &question)?;
            let good = if answer == "withheld" { found.0 == "missing" && found.1.is_empty() } else { found.1 == answer };
            if good { matched += 1; }
            total += 1;
        }
    }
    Ok((matched, total))
}

fn session_ask(session: &Session, question: &str) -> Result<(String, String)> {
    let mut owned = session_clone(session)?;
    let found = owned.ask(question).ok_or_else(|| anyhow::anyhow!("a question was refused"))?;
    Ok((found.decision.to_string(), found.surface))
}

fn session_clone(session: &Session) -> Result<Session> {
    let path = std::env::temp_dir().join(format!("maslow_v0168_clone_{}.json", std::process::id()));
    session.save(&path)?;
    let loaded = Session::load(&path)?;
    let _ = std::fs::remove_file(path);
    Ok(loaded)
}

fn holds(session: &Session, entity: &str, when: &[Clause], then: &Clause) -> bool {
    when.iter().all(|clause| session.live_witnesses(entity, &clause.context, "is", &clause.outcome) >= 2) && session.live_witnesses(entity, &then.context, "is", &then.outcome) >= 2
}

fn global_conflict(session: &Session, entity: &str, when: &[Clause], then: &Clause) -> bool {
    let opposed = flip(&then.outcome);
    let antecedents = when.iter().all(|clause| session.live_witnesses(entity, &clause.context, "is", &clause.outcome) >= 2);
    let blocked = session.live_witnesses(entity, &then.context, "is", opposed) >= 2;
    antecedents && blocked && !outside(session, entity, when, then)
}

fn outside(session: &Session, entity: &str, when: &[Clause], then: &Clause) -> bool {
    let mut contexts: BTreeSet<&str> = when.iter().map(|clause| clause.context.as_str()).collect();
    contexts.insert(then.context.as_str());
    session.facts().iter().any(|fact| fact.0 == entity && fact.2 != "rule" && !contexts.contains(fact.1.as_str()) && session.live_witnesses(&fact.0, &fact.1, &fact.2, &fact.3) >= 2)
}

fn outsiders(session: &Session, discovery: &BTreeSet<String>) -> BTreeSet<String> {
    session.facts().into_iter().filter(|fact| fact.2 != "rule" && !discovery.contains(&fact.0)).map(|fact| fact.0).collect()
}

fn entities(session: &Session) -> BTreeSet<String> {
    session.facts().into_iter().filter(|fact| fact.2 != "rule").map(|fact| fact.0).collect()
}

fn decode_many(key: &str) -> Result<Vec<Clause>> {
    let parts: Vec<Clause> = key.split('+').filter_map(decode).collect();
    if parts.len() < 2 { bail!("a candidate antecedent did not decode") }
    Ok(parts)
}

fn decode(key: &str) -> Option<Clause> {
    let mut parts = key.split(':');
    let relation = parts.next()?;
    if relation != "is" { return None; }
    Some(Clause { context: parts.next()?.to_string(), outcome: parts.next()?.to_string() })
}

fn flip(outcome: &str) -> &str {
    match outcome { "hot" => "cold", "cold" => "hot", "open" => "shut", "shut" => "open", _ => "cold" }
}

fn document(entity: &str, clause: &Clause) -> Vec<u8> {
    format!("{entity} is {} at {}\n", clause.outcome, clause.context).into_bytes()
}

fn admit_tree(dir: &Path, session: &mut Session) -> Result<()> {
    let mut files: Vec<PathBuf> = Vec::new();
    collect(dir, &mut files)?;
    files.sort();
    if files.is_empty() { bail!("there was no observation") }
    for path in files {
        let bytes = std::fs::read(&path)?;
        if session.note_observation(&bytes).is_none() { bail!("an observation was not new: {}", path.display()) }
    }
    Ok(())
}

fn collect(dir: &Path, files: &mut Vec<PathBuf>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.is_dir() { collect(&path, files)?; }
        else if path.extension().and_then(|ext| ext.to_str()) == Some("txt") { files.push(path); }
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
    use super::reload;
    use std::path::Path;

    #[test]
    fn every_candidate_is_judged_against_the_ground() {
        let root = std::env::temp_dir().join(format!("maslow_v0168_exact_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("exact"), &root.join("exact")).unwrap();
        read(&root).unwrap();
        let _ = std::fs::remove_dir_all(root.join("exact"));
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
