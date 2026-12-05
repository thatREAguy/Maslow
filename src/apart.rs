//! v0.10.69. An extra context excuses a contradiction only when no validator carries it.
//! Application entities are admitted after that decision. The families are fill and sound.
//! v0.10.67 and v0.10.68 are repeated and have to stay put. The reader is not opened.

use crate::exact;
use crate::form;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

const MEMORY: &str = "maslow_v0169.json";
const GROUND: &str = "maslow_v0169_ground.txt";

struct Clause {
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let needed = dir.join("examples").join("apart").join("43").join("ground.txt");
    if !needed.is_file() { bail!("the apart folders are missing") }
    let root = dir.join("maslow_v0169_apart");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    form::copy_tree(&dir.join("examples").join("exact"), &root.join("exact"))?;
    form::copy_tree(&dir.join("examples").join("apart"), &root.join("apart"))?;
    let exe = std::env::current_exe()?;
    println!("=== APART v0.10.69 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let read = spawn(&exe, &root, "apart-read")?;
    println!("{read}");
    if !read.contains("reference seeds 5. candidates 75. admitted 15. exact 15/15.") || !read.contains("unseen seeds 5. candidates 75. admitted 15. exact 15/15.") {
        bail!("the v0.10.68 reference moved");
    }
    if !read.contains("PASS: the apart read held.") { bail!("apart read did not hold") }
    let reload = spawn(&exe, &root, "apart-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the apart reload held.") { bail!("apart reload did not hold") }
    println!("PASS: the apart protocol held. A separating context is not a cause.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    exact::read(dir)?;
    let mut seeds = 0usize;
    let mut candidates = 0usize;
    let mut admitted = 0usize;
    let mut exact_n = 0usize;
    let mut asked = 0usize;
    let mut last_ground = String::new();
    let mut folders = std::fs::read_dir(dir.join("apart"))?.filter_map(|entry| entry.ok().map(|found| found.path())).filter(|path| path.is_dir()).collect::<Vec<_>>();
    folders.sort();
    for folder in folders {
        let (found, kept, matched, total, ground) = judge(dir, &folder)?;
        candidates += found;
        admitted += kept;
        exact_n += matched;
        asked += total;
        seeds += 1;
        last_ground = ground;
    }
    if seeds == 0 || exact_n != asked { bail!("an apart answer missed the ground") }
    std::fs::write(dir.join(GROUND), last_ground)?;
    println!("seeds {seeds}. candidates {candidates}. admitted {admitted}. exact {exact_n}/{asked}.");
    println!("application before admission false. irrelevant context excused false. temperature and openness reused false.");
    println!("expected rule supplied false. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the apart read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let session = Session::load(&dir.join(MEMORY))?;
    let (matched, total) = score(&session, &std::fs::read_to_string(dir.join(GROUND))?)?;
    if matched != total || total == 0 { bail!("reload did not keep the exact answers") }
    println!("=== APART RELOAD v0.10.69 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("exact {matched}/{total}. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the apart reload held.");
    Ok(())
}

fn judge(work: &Path, folder: &Path) -> Result<(usize, usize, usize, usize, String)> {
    let mut session = Session::blank();
    admit_tree(&folder.join("discovery"), &mut session)?;
    let found = form::search(&session);
    let discovery = entities(&session);
    admit_tree(&folder.join("validation"), &mut session)?;
    let admitted = accept(&mut session, &discovery, &found)?;
    if admitted.iter().any(|(when, then)| when.contains("hot") || when.contains("cold") || when.contains("open") || when.contains("shut") || then.contains("hot") || then.contains("cold") || then.contains("open") || then.contains("shut")) {
        bail!("a temperature or openness rule was reused");
    }
    let present = entities(&session);
    let applied = file_entities(&folder.join("application"))?;
    if applied.is_empty() || applied.iter().any(|entity| present.contains(entity)) { bail!("an application entity was visible at admission") }
    admit_tree(&folder.join("application"), &mut session)?;
    let ground = std::fs::read_to_string(folder.join("ground.txt"))?;
    let expected = ground.lines().filter(|line| line.starts_with("rule ")).map(|line| line.trim().to_string()).collect::<BTreeSet<_>>();
    let got = admitted.iter().map(|(when, then)| format!("rule {when} -> {then}")).collect::<BTreeSet<_>>();
    if got != expected { bail!("admitted rules did not match the ground at {}", folder.display()) }
    let (matched, total) = score(&session, &ground)?;
    if matched != total { bail!("an answer did not match the ground at {}", folder.display()) }
    session.save(&work.join(MEMORY))?;
    for name in ["discovery", "validation", "application"] {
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
        let global = outsiders(session, discovery).into_iter().filter(|entity| global_conflict(session, entity, when_key, then_key, &supporters)).count();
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
    let mut matched = 0usize;
    let mut total = 0usize;
    let mut pending = None;
    for line in ground.lines().filter(|line| !line.trim().is_empty()) {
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
    let path = std::env::temp_dir().join(format!("maslow_v0169_clone_{}.json", std::process::id()));
    session.save(&path)?;
    let loaded = Session::load(&path)?;
    let _ = std::fs::remove_file(path);
    Ok(loaded)
}

fn holds(session: &Session, entity: &str, when: &[Clause], then: &Clause) -> bool {
    when.iter().all(|clause| session.live_witnesses(entity, &clause.context, "is", &clause.outcome) >= 2) && session.live_witnesses(entity, &then.context, "is", &then.outcome) >= 2
}

fn global_conflict(session: &Session, entity: &str, when_key: &str, then_key: &str, supporters: &[String]) -> bool {
    let Ok(when) = decode_many(when_key) else { return false };
    let Some(then) = decode(then_key) else { return false };
    let opposed = flip(&then.outcome);
    let antecedents = when.iter().all(|clause| session.live_witnesses(entity, &clause.context, "is", &clause.outcome) >= 2);
    let blocked = session.live_witnesses(entity, &then.context, "is", opposed) >= 2;
    antecedents && blocked && !session.separating_context(entity, when_key, then_key, supporters)
}

fn outsiders(session: &Session, discovery: &BTreeSet<String>) -> BTreeSet<String> {
    session.facts().into_iter().filter(|fact| fact.2 != "rule" && !discovery.contains(&fact.0)).map(|fact| fact.0).collect()
}

fn entities(session: &Session) -> BTreeSet<String> {
    session.facts().into_iter().filter(|fact| fact.2 != "rule").map(|fact| fact.0).collect()
}

fn file_entities(dir: &Path) -> Result<BTreeSet<String>> {
    let mut names = BTreeSet::new();
    let mut files = Vec::new();
    collect(dir, &mut files)?;
    for path in files {
        let text = std::fs::read_to_string(&path)?;
        if let Some(entity) = text.split_whitespace().next() { names.insert(entity.to_string()); }
    }
    Ok(names)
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
    match outcome { "full" => "empty", "empty" => "full", "loud" => "quiet", "quiet" => "loud", _ => "empty" }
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
    fn irrelevant_context_does_not_excuse_and_application_comes_after() {
        let root = std::env::temp_dir().join(format!("maslow_v0169_apart_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("exact"), &root.join("exact")).unwrap();
        crate::form::copy_tree(&crate_root.join("examples").join("apart"), &root.join("apart")).unwrap();
        read(&root).unwrap();
        let _ = std::fs::remove_dir_all(root.join("apart"));
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
