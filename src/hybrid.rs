//! v0.10.79. The structural rule answers first. The reader opens only when that rule abstains.
//! The reader is still one block. This command does not split it and does not train it.

use crate::acquire::find_checkpoint;
use crate::compiler::{Assign, LocalModel};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::path::Path;

const MEMORY: &str = "maslow_v0179.json";

struct Gold {
    sentence: String,
    entity: String,
    kind: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0179_hybrid");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("hybrid"), &root.join("hybrid"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== HYBRID v0.10.79 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "hybrid-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the hybrid read held.") { bail!("hybrid read did not hold") }
    let reload = spawn(&exe, &root, "hybrid-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the hybrid reload held.") { bail!("hybrid reload did not hold") }
    println!("PASS: the hybrid protocol held. A closed reader is not a learned role.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let gold = load_gold(&dir.join("hybrid").join("score.txt"))?;
    let clear = gold.iter().filter(|row| row.kind == "clear").count();
    let head = gold.iter().filter(|row| row.kind == "head").count();
    let distractor = gold.iter().filter(|row| row.kind == "distractor").count();
    if clear != 12 || head != 12 || distractor != 6 { bail!("the hybrid split moved") }
    let mut structural = 0usize;
    let mut abstain = 0usize;
    let mut opened = false;
    let mut calls = 0usize;
    let mut forwards = 0u64;
    let mut reader_entity = 0usize;
    let mut model = None;
    for row in &gold {
        let parsed = head_rule(&row.sentence);
        if !parsed.is_empty() {
            if opened { bail!("the reader was already open when the rule could answer") }
            if parsed == row.entity { structural += 1; }
            continue;
        }
        abstain += 1;
        if model.is_none() {
            model = Some(LocalModel::open(&path)?);
            opened = true;
            if model.as_ref().unwrap().parameters() != LEADING_PARAMETERS { bail!("the opened reader is not the locked size") }
        }
        let model = model.as_ref().unwrap();
        let before_forward = model.forwards();
        let read = model.point_assign(&row.sentence, true, Assign::Greedy)?;
        forwards += model.forwards() - before_forward;
        calls += 1;
        if read.entity == row.entity { reader_entity += 1; }
    }
    if structural != clear + head || abstain != distractor || calls != abstain || !opened { bail!("the hybrid did not keep the sequence") }
    if forwards == 0 { bail!("an abstention did not run the reader") }
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    keep_evidence(dir)?;
    println!("The reader is one block. It stays closed while the rule answers. It opens only on an abstention.");
    println!("structural {structural}. abstentions {abstain}. reader calls {calls}. forwards {forwards}. reader entity {reader_entity}/{abstain}.");
    println!("neural admitted 0. parameters added 0. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the hybrid read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    let rejected = std::fs::read_to_string(dir.join("hybrid").join("rejected.txt"))?;
    if session.standing("n9001", "dawn", "is", "hot") != Some("consistent") || stored.contains("\"neural\"") || stored.contains(rejected.trim()) {
        bail!("the reloaded ledger did not keep the separation")
    }
    println!("evidence retained true. a route answer stored false. neural facts stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the hybrid reload held.");
    Ok(())
}

fn head_rule(sentence: &str) -> String {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let context = words.iter().position(|word| *word == "at").and_then(|index| words.get(index + 1).copied()).unwrap_or("");
    let marker = if words.iter().any(|word| *word == "not") { "not" } else { "is" };
    let outcome = words.iter().position(|word| *word == marker).and_then(|index| words.get(index + 1).copied()).unwrap_or("");
    let mut runs: Vec<Vec<&str>> = Vec::new();
    let mut current = Vec::new();
    for word in &words {
        let skip = *word == "at" || *word == "is" || *word == "not" || *word == context || *word == outcome;
        if skip {
            if !current.is_empty() { runs.push(std::mem::take(&mut current)); }
        } else {
            current.push(*word);
        }
    }
    if !current.is_empty() { runs.push(current); }
    if runs.len() == 1 { runs[0].last().copied().unwrap_or("").to_string() } else { String::new() }
}

fn keep_evidence(dir: &Path) -> Result<()> {
    let mut evidence = Session::blank();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir.join("hybrid").join("ledger"))? {
        let found = entry?.path();
        if found.extension().and_then(|ext| ext.to_str()) == Some("txt") { files.push(found); }
    }
    files.sort();
    if files.len() != 2 { bail!("the external evidence was not two documents") }
    for file in &files {
        if evidence.note_observation(&std::fs::read(file)?).is_none() { bail!("an evidence document was not new") }
    }
    evidence.save(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    let rejected = std::fs::read_to_string(dir.join("hybrid").join("rejected.txt"))?;
    if stored.contains("\"neural\"") || stored.contains(rejected.trim()) { bail!("a route answer entered the ledger") }
    Ok(())
}

fn load_gold(path: &Path) -> Result<Vec<Gold>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut parts = line.split('\t');
        let sentence = parts.next().unwrap_or("").to_string();
        let entity = parts.next().unwrap_or("").to_string();
        let kind = parts.nth(3).unwrap_or("").to_string();
        if sentence.is_empty() || kind.is_empty() { bail!("a score line was incomplete") }
        rows.push(Gold { sentence, entity, kind });
    }
    Ok(rows)
}

fn copy_tree(from: &Path, to: &Path) -> Result<()> {
    std::fs::create_dir_all(to)?;
    for entry in std::fs::read_dir(from)? {
        let path = entry?.path();
        let name = path.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
        if path.is_dir() { copy_tree(&path, &to.join(name))?; }
        else { std::fs::copy(&path, to.join(name))?; }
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
    fn hybrid_keeps_the_reader_closed_until_the_rule_abstains() {
        let root = std::env::temp_dir().join(format!("maslow_v0179_hybrid_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("hybrid"), &root.join("hybrid")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
