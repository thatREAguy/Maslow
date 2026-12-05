//! v0.10.70. The locked reader is the only writer of an unfamiliar sentence.
//! A parser is not used. A mismatch is not corrected. Two agreeing pointers
//! are kept only when they already are the original fields.

use crate::acquire::find_checkpoint;
use crate::compiler::{trained_sentences, LocalModel};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const MEMORY: &str = "maslow_v0170.json";
const KEPT: &str = "maslow_v0170.txt";

struct Fields {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Reading {
    sentence: String,
    sum: Fields,
    mean: Fields,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0170_carry");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("carry"), &root.join("carry"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== CARRY v0.10.70 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "carry-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the carry read held.") { bail!("carry read did not hold") }
    std::fs::remove_file(&stored)?;
    let reload = spawn(&exe, &root, "carry-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the carry reload held.") { bail!("carry reload opened the reader") }
    println!("PASS: the carry protocol held. A parser is not a reading.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let sentences = load_lines(&dir.join("carry").join("sentences.txt"))?;
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    if sentences.iter().any(|sentence| trained.contains(sentence.as_str())) { bail!("a lesson sentence was reused") }
    let mut gate = MaslowGate::new(100_000);
    gate.authorize_local_reader()?;
    gate.begin_reader(&path, LEADING_PARAMETERS)?;
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the reader was not the locked one") }
    let mut readings = Vec::new();
    for sentence in &sentences {
        if crate::foundation::structurally_parsed(sentence) { bail!("the parser could read an unfamiliar sentence") }
        gate.charge_reader_forward()?;
        let (sum, mean) = model.point_split(sentence)?;
        readings.push(Reading {
            sentence: sentence.clone(),
            sum: Fields { entity: sum.entity, context: sum.context, relation: sum.relation, outcome: sum.outcome },
            mean: Fields { entity: mean.entity, context: mean.context, relation: mean.relation, outcome: mean.outcome },
        });
    }
    let forwards = model.forwards();
    if forwards == 0 { bail!("the reader did not run") }
    drop(model);
    gate.release_language();
    if gate.active_language_parameters() != 0 || std::fs::read(&path)? != before { bail!("the reader was not released unchanged") }
    let gold = load_gold(&dir.join("carry").join("score.txt"))?;
    if gold.len() != sentences.len() { bail!("the score file does not cover the sentences") }
    let mut session = Session::blank();
    let mut parser_admitted = 0usize;
    for sentence in &sentences {
        if session.admit_evidence(sentence) || session.supply_structural(sentence) { parser_admitted += 1; }
    }
    if parser_admitted != 0 { bail!("the parser wrote a sentence") }
    let mut carried = Vec::new();
    let mut agreed = 0usize;
    for reading in &readings {
        let expected = gold.get(&reading.sentence).ok_or_else(|| anyhow::anyhow!("a sentence was not scored"))?;
        if reading.sum != reading.mean { continue; }
        agreed += 1;
        if &reading.sum != expected { continue; }
        if !session.carry_agreed(&reading.sum.entity, &reading.sum.context, &reading.sum.relation, &reading.sum.outcome, &reading.sentence) {
            bail!("an agreed original reading was not carried");
        }
        let recalled = session.ask(&reading.sentence).ok_or_else(|| anyhow::anyhow!("a carried sentence was not recalled"))?;
        if recalled.weights_loaded || recalled.decision != "reconstructed" || recalled.surface != reading.sentence {
            bail!("a carried sentence loaded weights or changed its surface");
        }
        carried.push(reading.sentence.clone());
    }
    let sum_full = count_full(&readings, &gold, true);
    let mean_full = count_full(&readings, &gold, false);
    session.save(&dir.join(MEMORY))?;
    std::fs::write(dir.join(KEPT), carried.join("\n"))?;
    let necessary = !carried.is_empty();
    println!("sentences {}. parser admitted {parser_admitted}. supplied correction false.", sentences.len());
    println!("sum full {sum_full}/{}. mean full {mean_full}/{}. agreed {agreed}. carried {}.", sentences.len(), sentences.len(), carried.len());
    println!("second neural open false. neural forwards {forwards}. neural necessary {necessary}. neural sufficient {}.", carried.len() == sentences.len());
    println!("checkpoint loads 1. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the carry read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if find_checkpoint(dir).is_some() { bail!("the checkpoint was still available") }
    let session = Session::load(&dir.join(MEMORY))?;
    let sentences = load_lines(&dir.join("carry").join("sentences.txt"))?;
    let kept = load_lines(&dir.join(KEPT))?;
    let kept_set: BTreeSet<&str> = kept.iter().map(String::as_str).collect();
    let mut recalled = 0usize;
    for sentence in &sentences {
        let found = {
            let mut owned = session_clone(&session)?;
            owned.ask(sentence)
        };
        if kept_set.contains(sentence.as_str()) {
            let found = found.ok_or_else(|| anyhow::anyhow!("a carried sentence was not retained"))?;
            if found.weights_loaded || found.decision != "reconstructed" || found.surface != *sentence { bail!("restart missed a carried sentence") }
            recalled += 1;
        } else if found.as_ref().is_some_and(|item| item.decision == "reconstructed") {
            bail!("an uncarried sentence was recalled");
        }
    }
    if recalled != kept.len() { bail!("restart did not keep every carried sentence") }
    println!("=== CARRY RELOAD v0.10.70 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("carried retained {recalled}. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the carry reload held.");
    Ok(())
}

fn count_full(readings: &[Reading], gold: &BTreeMap<String, Fields>, sum: bool) -> usize {
    readings.iter().filter(|reading| {
        let found = if sum { &reading.sum } else { &reading.mean };
        gold.get(&reading.sentence).is_some_and(|expected| found == expected)
    }).count()
}

fn session_clone(session: &Session) -> Result<Session> {
    let path = std::env::temp_dir().join(format!("maslow_v0170_clone_{}.json", std::process::id()));
    session.save(&path)?;
    let loaded = Session::load(&path)?;
    let _ = std::fs::remove_file(path);
    Ok(loaded)
}

fn load_lines(path: &Path) -> Result<Vec<String>> {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    Ok(text.lines().map(str::trim).filter(|line| !line.is_empty()).map(str::to_string).collect())
}

fn load_gold(path: &Path) -> Result<BTreeMap<String, Fields>> {
    let mut gold = BTreeMap::new();
    for line in load_lines(path)? {
        let mut parts = line.split('\t');
        let sentence = parts.next().unwrap_or("").to_string();
        let entity = parts.next().unwrap_or("").to_string();
        let context = parts.next().unwrap_or("").to_string();
        let relation = parts.next().unwrap_or("").to_string();
        let outcome = parts.next().unwrap_or("").to_string();
        if sentence.is_empty() || entity.is_empty() { bail!("a score line was incomplete") }
        gold.insert(sentence, Fields { entity, context, relation, outcome });
    }
    Ok(gold)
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

impl PartialEq for Fields {
    fn eq(&self, other: &Self) -> bool {
        self.entity == other.entity && self.context == other.context && self.relation == other.relation && self.outcome == other.outcome
    }
}

#[cfg(test)]
mod tests {
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn the_reader_is_the_only_writer_and_a_mismatch_is_not_corrected() {
        let root = std::env::temp_dir().join(format!("maslow_v0170_carry_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("carry"), &root.join("carry")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        read(&root).unwrap();
        std::fs::remove_file(&checkpoint).unwrap();
        let _ = std::fs::remove_file(root.join("carry").join("score.txt"));
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
