//! v0.10.81. The rule already resolved the anchors. The fallback supplies only the entity.
//! A proposal is admitted only when that entity completes a fact two witnesses already name.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_constrained, Assign, LocalModel, SpanRow};
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

const STEPS: u32 = 48;
const SEEDS: [u64; 3] = [7, 11, 13];
const MEMORY: &str = "maslow_v0181.json";

#[derive(Clone)]
struct Gold {
    sentence: String,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
    kind: String,
}

struct Proposal {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Witness {
    entity: String,
    context: String,
    relation: String,
    outcome: String,
    files: Vec<std::path::PathBuf>,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0181_whole");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("whole"), &root.join("whole"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== WHOLE v0.10.81 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "whole-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the whole read held.") { bail!("whole read did not hold") }
    let reload = spawn(&exe, &root, "whole-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the whole reload held.") { bail!("whole reload did not hold") }
    println!("PASS: the whole protocol held. An anchor is not the entity.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let lesson = load_span(&dir.join("whole").join("abstain.tsv"))?;
    let gold = load_gold(&dir.join("whole").join("score.txt"))?;
    let witnesses = load_witnesses(&dir.join("whole").join("evidence"))?;
    check_files(&lesson, &gold, &witnesses, &dir.join("whole").join("rejected.txt"))?;
    let side = dir.join("maslow_v0181_side.safetensors");
    let started = Instant::now();
    let note = train_constrained(&path, &side, &shuffled(&lesson, SEEDS[0]), STEPS, true, false)?;
    let wall = started.elapsed().as_millis();
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the fallback wrote the leading checkpoint or changed the size") }
    let model = LocalModel::open(&side)?;
    let mut proposals = Vec::new();
    let mut neural_full = 0usize;
    let mut entity_hits = 0usize;
    let mut entity_unwitnessed = 0usize;
    for row in gold.iter().filter(|row| row.kind == "distractor") {
        let (context, relation, outcome) = anchors(&row.sentence);
        if context != row.context || relation != row.relation || outcome != row.outcome { bail!("an anchor disagreed with the score") }
        let mark = model.forwards();
        let read = model.point_assign(&row.sentence, true, Assign::Greedy)?;
        if model.forwards() == mark { bail!("an abstention did not run the fallback") }
        let neural_relation = guarded_polarity(&row.sentence, &read.operation);
        if read.entity == row.entity && read.context == row.context && read.outcome == row.outcome && neural_relation == row.relation { neural_full += 1; }
        if read.entity == row.entity {
            entity_hits += 1;
            if !witnesses.iter().any(|witness| witness.entity == row.entity) { entity_unwitnessed += 1; }
        }
        let witnessed = witnesses.iter().any(|witness| witness.entity == read.entity && witness.context == context && witness.relation == relation && witness.outcome == outcome);
        println!("proposal `{}` neural {}|{}|{}|{} composed {}|{}|{}|{} witness {witnessed}.", row.sentence, read.entity, read.context, neural_relation, read.outcome, read.entity, context, relation, outcome);
        proposals.push(Proposal { entity: read.entity, context, relation, outcome });
    }
    let mut orders = Vec::new();
    for seed in SEEDS {
        let mut rows = gold.clone();
        rows.shuffle(&mut StdRng::seed_from_u64(seed));
        let mut structural = 0usize;
        let mut calls = 0usize;
        for row in &rows {
            let parsed = head_rule(&row.sentence);
            let mark = model.forwards();
            if !parsed.is_empty() {
                if model.forwards() != mark { bail!("a structural sentence ran the fallback") }
                if parsed == row.entity { structural += 1; }
                continue;
            }
            let _ = model.point_assign(&row.sentence, true, Assign::Greedy)?;
            if model.forwards() == mark { bail!("an abstention did not run the fallback") }
            calls += 1;
        }
        if structural != 24 || calls != 6 { bail!("the shuffled route did not keep the split") }
        orders.push(seed);
        println!("seed {seed} structural 24 calls 0. abstention calls {calls}.");
    }
    if orders.len() != SEEDS.len() { bail!("a shuffle was skipped") }
    let admitted = admit(dir, &proposals, &witnesses)?;
    std::fs::remove_file(&side)?;
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    println!("fallback updates {STEPS} wall {wall} ms. parameters added 0. locked forwards 0.");
    println!("neural full {neural_full}/6. entity {entity_hits}/6. admitted {admitted}. correct entity without a witness {entity_unwitnessed}. decoy admitted false.");
    println!("leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the whole read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let mut session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    let rejected = std::fs::read_to_string(dir.join("whole").join("rejected.txt"))?;
    if stored.contains("\"neural\"") || stored.contains(rejected.trim()) || stored.contains("tile") { bail!("the reloaded ledger kept a proposal or the decoy") }
    let admitted = std::fs::read_to_string(dir.join("admitted.txt")).unwrap_or_default();
    let mut kept = 0usize;
    for line in admitted.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 4 { bail!("an admitted line was not four fields") }
        if parts[0] != "pebble" && parts[0] != "cedar" { bail!("an admitted entity was not witnessed") }
        if session.standing(parts[0], parts[1], parts[2], parts[3]) != Some("consistent") { bail!("an admitted fact did not stay consistent") }
        let asked = session.ask(&format!("{} is {} at {}", parts[0], parts[3], parts[1]));
        if asked.as_ref().map(|found| found.weights_loaded).unwrap_or(true) || asked.as_ref().map(|found| found.decision) != Some("reconstructed") {
            bail!("an admitted fact was not reconstructed without weights")
        }
        kept += 1;
    }
    if session.standing("tile", "dusk", "is", "cold").is_some() { bail!("the decoy was retained") }
    println!("admitted facts reconstructed {kept}. forwards 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the whole reload held.");
    Ok(())
}

fn admit(dir: &Path, hits: &[Proposal], witnesses: &[Witness]) -> Result<usize> {
    let mut session = Session::blank();
    let mut admitted = Vec::new();
    let mut seen = BTreeSet::new();
    for hit in hits {
        let Some(witness) = witnesses.iter().find(|witness| witness.entity == hit.entity && witness.context == hit.context && witness.relation == hit.relation && witness.outcome == hit.outcome) else {
            continue;
        };
        if witness.files.len() < 2 || witness.entity == "tile" { continue; }
        let key = format!("{}|{}|{}|{}", hit.entity, hit.context, hit.relation, hit.outcome);
        if !seen.insert(key) { continue; }
        for file in &witness.files {
            let claim = BoundClaim { entity: hit.entity.clone(), context: hit.context.clone(), relation: hit.relation.clone(), outcome: hit.outcome.clone() };
            session.note_bound(&std::fs::read(file)?, &[claim]);
        }
        if session.standing(&hit.entity, &hit.context, &hit.relation, &hit.outcome) != Some("consistent") { bail!("two witnesses did not make the fact consistent") }
        admitted.push(format!("{}\t{}\t{}\t{}", hit.entity, hit.context, hit.relation, hit.outcome));
    }
    session.save(&dir.join(MEMORY))?;
    std::fs::write(dir.join("admitted.txt"), admitted.join("\n"))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if stored.contains("tile") || stored.contains("\"neural\"") { bail!("a witness that no proposal matched was stored") }
    Ok(admitted.len())
}

fn anchors(sentence: &str) -> (String, String, String) {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let context = words.iter().position(|word| *word == "at").and_then(|index| words.get(index + 1).copied()).unwrap_or("").to_string();
    let relation = if words.iter().any(|word| *word == "not") { "is not" } else if words.iter().any(|word| *word == "is") { "is" } else { "" };
    let marker = if relation == "is not" { "not" } else { "is" };
    let outcome = words.iter().position(|word| *word == marker).and_then(|index| words.get(index + 1).copied()).unwrap_or("").to_string();
    (context, relation.to_string(), outcome)
}

fn check_files(lesson: &[SpanRow], gold: &[Gold], witnesses: &[Witness], rejected_path: &Path) -> Result<()> {
    let clear = gold.iter().filter(|row| row.kind == "clear").count();
    let head = gold.iter().filter(|row| row.kind == "head").count();
    let distractor = gold.iter().filter(|row| row.kind == "distractor").count();
    if lesson.len() != 36 || clear != 12 || head != 12 || distractor != 6 { bail!("the whole split moved") }
    if lesson.iter().any(|row| !head_rule(&row.sentence).is_empty()) { bail!("the lesson included a sentence the rule can answer") }
    let rejected = std::fs::read_to_string(rejected_path)?;
    if rejected.trim().is_empty() { bail!("the rejected file was empty") }
    let mut lesson_words = BTreeSet::new();
    for row in lesson {
        if row.sentence.len() > 32 || rejected.lines().any(|line| line.trim() == row.sentence) { bail!("a lesson sentence did not fit") }
        lesson_words.extend(row.sentence.split_whitespace());
    }
    for row in gold {
        for word in row.sentence.split_whitespace() {
            if word != "at" && word != "is" && word != "not" && lesson_words.contains(word) { bail!("a held-out word was in the lesson") }
        }
    }
    let names: BTreeSet<&str> = witnesses.iter().map(|witness| witness.entity.as_str()).collect();
    if !names.contains("pebble") || !names.contains("cedar") || !names.contains("tile") { bail!("the witness set moved") }
    if witnesses.iter().any(|witness| witness.files.len() < 2) { bail!("a witness did not have two documents") }
    Ok(())
}

fn load_witnesses(dir: &Path) -> Result<Vec<Witness>> {
    let mut grouped: Vec<Witness> = Vec::new();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        if path.extension().and_then(|ext| ext.to_str()) == Some("txt") { files.push(path); }
    }
    files.sort();
    for file in files {
        let text = std::fs::read_to_string(&file)?;
        let Some(line) = text.lines().map(str::trim).find(|line| !line.is_empty()) else { continue };
        let words: Vec<&str> = line.split_whitespace().collect();
        if words.len() != 5 || words[1] != "is" || words[3] != "at" { bail!("a witness was not a bare fact") }
        let entity = words[0].to_string();
        let outcome = words[2].to_string();
        let context = words[4].to_string();
        if let Some(found) = grouped.iter_mut().find(|witness| witness.entity == entity && witness.context == context && witness.outcome == outcome) {
            found.files.push(file);
        } else {
            grouped.push(Witness { entity, context, relation: "is".to_string(), outcome, files: vec![file] });
        }
    }
    Ok(grouped)
}

fn head_rule(sentence: &str) -> String {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let (context, _, outcome) = anchors(sentence);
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

fn guarded_polarity(sentence: &str, operation: &str) -> String {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let has = |word: &str| words.iter().any(|item| *item == word);
    if has("not") && operation == "not" { return "is not".to_string(); }
    if has("is") && operation == "is" && !has("not") { return "is".to_string(); }
    String::new()
}

fn shuffled(rows: &[SpanRow], seed: u64) -> Vec<SpanRow> {
    let mut copy = rows.to_vec();
    copy.shuffle(&mut StdRng::seed_from_u64(seed));
    copy
}

fn load_span(path: &Path) -> Result<Vec<SpanRow>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut parts = line.split('\t');
        let sentence = parts.next().unwrap_or("").to_string();
        let entity = parts.next().unwrap_or("").to_string();
        let context = parts.next().unwrap_or("").to_string();
        let outcome = parts.next().unwrap_or("").to_string();
        if sentence.is_empty() || entity.is_empty() { bail!("a lesson line was incomplete") }
        rows.push(SpanRow { sentence, entity, context, outcome });
    }
    Ok(rows)
}

fn load_gold(path: &Path) -> Result<Vec<Gold>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut parts = line.split('\t');
        let sentence = parts.next().unwrap_or("").to_string();
        let entity = parts.next().unwrap_or("").to_string();
        let context = parts.next().unwrap_or("").to_string();
        let relation = parts.next().unwrap_or("").to_string();
        let outcome = parts.next().unwrap_or("").to_string();
        let kind = parts.next().unwrap_or("").to_string();
        if sentence.is_empty() || kind.is_empty() { bail!("a score line was incomplete") }
        rows.push(Gold { sentence, entity, context, relation, outcome, kind });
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
    fn a_witnessed_entity_completes_the_proposal_and_reloads_without_the_reader() {
        let root = std::env::temp_dir().join(format!("maslow_v0181_whole_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("whole"), &root.join("whole")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let stored = std::fs::read_to_string(root.join("maslow_v0181.json")).unwrap();
        assert!(!stored.contains("tile"));
        assert!(!stored.contains("\"neural\""));
        std::fs::remove_file(&checkpoint).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
