//! v0.10.77. Masked greedy assignment is the reference.
//! Polarity is scored two ways: the operation pointer, guarded by the sentence,
//! and a structural reading of `is` and `not`. The structural reading is not neural.
//! No parameter is added.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_constrained, trained_sentences, Assign, BoundRead, LocalModel, SpanRow};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

const STEPS: u32 = 48;
const SEEDS: [u64; 3] = [7, 11, 13];
const MEMORY: &str = "maslow_v0177.json";

struct Gold {
    sentence: String,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
    kind: String,
}

struct Bag {
    entity: usize,
    context: usize,
    outcome: usize,
    neural: usize,
    structural: usize,
    guarded_empty: usize,
    neural_full: usize,
    structural_full: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0177_polar");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("polar"), &root.join("polar"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== POLAR v0.10.77 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "polar-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the polar read held.") { bail!("polar read did not hold") }
    let reload = spawn(&exe, &root, "polar-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the polar reload held.") { bail!("polar reload did not hold") }
    println!("PASS: the polar protocol held. A structural polarity is not a neural relation.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    check_polarity_rules()?;
    let varied = load_lesson(&dir.join("polar").join("varied.tsv"))?;
    let mixed = load_lesson(&dir.join("polar").join("mixed.tsv"))?;
    let gold = load_gold(&dir.join("polar").join("score.txt"))?;
    let clear: Vec<&Gold> = gold.iter().filter(|row| row.kind == "clear").collect();
    let extra: Vec<&Gold> = gold.iter().filter(|row| row.kind == "extra").collect();
    let natural: Vec<&Gold> = gold.iter().filter(|row| row.kind == "natural").collect();
    if clear.len() != 12 || extra.len() != 6 || natural.len() != 6 { bail!("the polar split moved") }
    check_files(&varied, &mixed, &clear, &extra, &natural, &dir.join("polar").join("rejected.txt"))?;
    if anchor_full(&clear) != clear.len() { bail!("the anchor rule missed a clear sentence") }
    if anchor_full(&extra) == extra.len() { bail!("the extra word did not break the anchor") }
    println!("sentences 12. extra words 6. natural reorderings 6. seeds are shuffles, not 36 sentences. updates {STEPS}. parameters added 0.");
    println!("anchor clear full 12/12. anchor extra full {}/6. anchor natural full {}/6.", anchor_full(&extra), anchor_full(&natural));
    println!("rejected proposal checked true. structural polarity is not the pointer.");
    let mut best_neural = 0usize;
    let mut mixed_beats = 0usize;
    for seed in SEEDS {
        let mask_path = dir.join(format!("maslow_v0177_mask_{seed}.safetensors"));
        let mixed_path = dir.join(format!("maslow_v0177_mixed_{seed}.safetensors"));
        let mask_wall = train_one(&path, &mask_path, &shuffled(&varied, seed))?;
        let mixed_wall = train_one(&path, &mixed_path, &shuffled(&mixed, seed))?;
        println!("seed {seed} mask-weights updates {STEPS} wall {mask_wall} ms. mixed-weights updates {STEPS} wall {mixed_wall} ms.");
        let mask = LocalModel::open(&mask_path)?;
        let mixed_model = LocalModel::open(&mixed_path)?;
        let reference = score(&mask, &clear, Assign::Greedy)?;
        best_neural = best_neural.max(reference.neural_full);
        println!("seed {seed} reference {}", show(&reference, clear.len()));
        if seed == SEEDS[0] { print_misses(seed, "reference", &mask, &clear, Assign::Greedy)?; }
        println!("seed {seed} extra reference {}", show(&score(&mask, &extra, Assign::Greedy)?, extra.len()));
        if seed == SEEDS[0] { print_misses(seed, "extra", &mask, &extra, Assign::Greedy)?; }
        println!("seed {seed} natural reference {}", show(&score(&mask, &natural, Assign::Greedy)?, natural.len()));
        let mixed_greedy = score(&mixed_model, &clear, Assign::Greedy)?;
        let mixed_joint = score(&mixed_model, &clear, Assign::Joint)?;
        if mixed_greedy.neural_full > reference.neural_full { mixed_beats += 1; }
        println!("seed {seed} mixed-greedy {}", show(&mixed_greedy, clear.len()));
        println!("seed {seed} mixed-joint {}", show(&mixed_joint, clear.len()));
        println!("seed {seed} extra mixed-greedy {}", show(&score(&mixed_model, &extra, Assign::Greedy)?, extra.len()));
        println!("seed {seed} natural mixed-greedy {}", show(&score(&mixed_model, &natural, Assign::Greedy)?, natural.len()));
        println!("seed {seed} natural mixed-joint {}", show(&score(&mixed_model, &natural, Assign::Joint)?, natural.len()));
        std::fs::remove_file(&mask_path)?;
        std::fs::remove_file(&mixed_path)?;
    }
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    keep_evidence(dir)?;
    println!("mixed-greedy beats the reference on {mixed_beats} of 3 seeds.");
    println!("above anchor {}. best neural full {best_neural}/12. structural polarity is not the pointer. neural admitted 0. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.", best_neural > 12);
    println!("PASS: the polar read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    let rejected = std::fs::read_to_string(dir.join("polar").join("rejected.txt"))?;
    if session.standing("n9001", "dawn", "is", "hot") != Some("consistent") || stored.contains("\"neural\"") || stored.contains(rejected.trim()) {
        bail!("the reloaded ledger did not keep the separation")
    }
    println!("evidence retained true. rejected proposal stored false. neural facts stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the polar reload held.");
    Ok(())
}

fn check_polarity_rules() -> Result<()> {
    if structural_polarity("pebble at ridge is not pale") != "is not" || structural_polarity("at marsh pebble is warm") != "is" || !structural_polarity("inlet flint damp").is_empty() {
        bail!("the structural polarity rule moved")
    }
    if !guarded_polarity("pebble at ridge is not pale", "is").is_empty() || guarded_polarity("pebble at ridge is not pale", "not") != "is not" || guarded_polarity("at marsh pebble is warm", "is") != "is" {
        bail!("the guarded polarity rule moved")
    }
    if unguarded_polarity("is") != "is" || unguarded_polarity("not") != "is not" { bail!("the direct polarity map moved") }
    Ok(())
}

fn guarded_polarity(sentence: &str, operation: &str) -> String {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let has = |word: &str| words.iter().any(|item| *item == word);
    if !has("is") && !has("not") { return String::new(); }
    if has("not") && operation == "not" { return "is not".to_string(); }
    if has("is") && operation == "is" && !has("not") { return "is".to_string(); }
    String::new()
}

fn structural_polarity(sentence: &str) -> String {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let has = |word: &str| words.iter().any(|item| *item == word);
    if has("not") { "is not".to_string() } else if has("is") { "is".to_string() } else { String::new() }
}

fn unguarded_polarity(operation: &str) -> String {
    if operation == "not" { "is not".to_string() } else if operation == "is" { "is".to_string() } else { String::new() }
}

fn score(model: &LocalModel, rows: &[&Gold], assign: Assign) -> Result<Bag> {
    let mut bag = Bag { entity: 0, context: 0, outcome: 0, neural: 0, structural: 0, guarded_empty: 0, neural_full: 0, structural_full: 0 };
    for row in rows {
        let read = model.point_assign(&row.sentence, true, assign)?;
        let guarded = guarded_polarity(&row.sentence, &read.operation);
        let structural = structural_polarity(&row.sentence);
        let content = read.entity == row.entity && read.context == row.context && read.outcome == row.outcome;
        if read.entity == row.entity { bag.entity += 1; }
        if read.context == row.context { bag.context += 1; }
        if read.outcome == row.outcome { bag.outcome += 1; }
        if guarded.is_empty() && !structural.is_empty() { bag.guarded_empty += 1; }
        if guarded == row.relation { bag.neural += 1; }
        if structural == row.relation { bag.structural += 1; }
        if content && guarded == row.relation { bag.neural_full += 1; }
        if content && structural == row.relation { bag.structural_full += 1; }
    }
    Ok(bag)
}

fn print_misses(seed: u64, label: &str, model: &LocalModel, rows: &[&Gold], assign: Assign) -> Result<()> {
    for row in rows {
        let read = model.point_assign(&row.sentence, true, assign)?;
        let guarded = guarded_polarity(&row.sentence, &read.operation);
        let structural = structural_polarity(&row.sentence);
        let content = read.entity == row.entity && read.context == row.context && read.outcome == row.outcome;
        if content && guarded == row.relation { continue; }
        println!("seed {seed} {label} miss `{}` chose {}/{}/{} pointer {} guarded {} structural {}", row.sentence, read.entity, read.context, read.outcome, token(&read), empty(&guarded), empty(&structural));
    }
    Ok(())
}

fn token(read: &BoundRead) -> &str { if read.operation.is_empty() { "none" } else { &read.operation } }
fn empty(value: &str) -> &str { if value.is_empty() { "empty" } else { value } }

fn show(bag: &Bag, total: usize) -> String {
    format!("entity {}/{total} context {}/{total} outcome {}/{total} neural-relation {}/{total} guarded-empty {} structural-relation {}/{total} neural-full {}/{total} structural-full {}/{total}", bag.entity, bag.context, bag.outcome, bag.neural, bag.guarded_empty, bag.structural, bag.neural_full, bag.structural_full)
}

fn train_one(source: &Path, dest: &Path, rows: &[SpanRow]) -> Result<u128> {
    let started = Instant::now();
    let note = train_constrained(source, dest, rows, STEPS, true, false)?;
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("a side file wrote the leading checkpoint or changed the size") }
    Ok(started.elapsed().as_millis())
}

fn check_files(varied: &[SpanRow], mixed: &[SpanRow], clear: &[&Gold], extra: &[&Gold], natural: &[&Gold], rejected_path: &Path) -> Result<()> {
    if mixed.len() != varied.len() { bail!("the mixed lesson was not the same length") }
    let negations = mixed.iter().filter(|row| row.sentence.contains(" is not ")).count();
    if negations * 2 != mixed.len() { bail!("the mixed lesson was not balanced") }
    let outcome_last = mixed.iter().filter(|row| row.sentence.split_whitespace().last() == Some(row.outcome.as_str())).count();
    if outcome_last * 2 != mixed.len() { bail!("the mixed lesson did not split the outcome position") }
    let rejected = std::fs::read_to_string(rejected_path)?;
    if rejected.trim().is_empty() { bail!("the rejected file was empty") }
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut lesson_words = BTreeSet::new();
    for row in varied.iter().chain(mixed.iter()) {
        if row.sentence.len() > 32 || trained.contains(row.sentence.as_str()) { bail!("a lesson sentence did not fit") }
        if rejected.lines().any(|line| line.trim() == row.sentence) { bail!("a rejected proposal was a training target") }
        lesson_words.extend(row.sentence.split_whitespace());
    }
    for row in clear.iter().chain(extra.iter()).chain(natural.iter()) {
        if row.sentence.len() > 32 { bail!("a score sentence does not fit the window") }
        for word in row.sentence.split_whitespace() {
            if word != "at" && word != "is" && word != "not" && lesson_words.contains(word) { bail!("a held-out word was in the lesson") }
        }
        let content = row.sentence.split_whitespace().filter(|word| *word != "at" && *word != "is" && *word != "not").count();
        let expected = if row.kind == "extra" { 4 } else { 3 };
        if content != expected { bail!("a sentence did not have the stated content words") }
    }
    Ok(())
}

fn anchor_full(rows: &[&Gold]) -> usize {
    rows.iter().filter(|row| {
        let words: Vec<&str> = row.sentence.split_whitespace().collect();
        let context = words.iter().position(|word| *word == "at").and_then(|index| words.get(index + 1)).copied().unwrap_or("");
        let marker = if words.iter().any(|word| *word == "not") { "not" } else if words.iter().any(|word| *word == "is") { "is" } else { "" };
        let outcome = if marker.is_empty() { "" } else { words.iter().position(|word| *word == marker).and_then(|index| words.get(index + 1)).copied().unwrap_or("") };
        let relation = if marker == "not" { "is not" } else if marker == "is" { "is" } else { "" };
        let entity = words.iter().copied().find(|word| *word != context && *word != outcome && *word != "at" && *word != "is" && *word != "not").unwrap_or("");
        entity == row.entity && context == row.context && outcome == row.outcome && relation == row.relation
    }).count()
}

fn keep_evidence(dir: &Path) -> Result<()> {
    let mut evidence = Session::blank();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir.join("polar").join("ledger"))? {
        let found = entry?.path();
        if found.extension().and_then(|ext| ext.to_str()) == Some("txt") { files.push(found); }
    }
    files.sort();
    if files.len() != 2 { bail!("the external evidence was not two documents") }
    for file in &files {
        if evidence.note_observation(&std::fs::read(file)?).is_none() { bail!("an evidence document was not new") }
    }
    if evidence.standing("n9001", "dawn", "is", "hot") != Some("consistent") { bail!("the external evidence did not stand on its own") }
    evidence.save(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    let rejected = std::fs::read_to_string(dir.join("polar").join("rejected.txt"))?;
    if stored.contains("\"neural\"") || stored.contains(rejected.trim()) { bail!("a rejected proposal entered the ledger") }
    Ok(())
}

fn shuffled(rows: &[SpanRow], seed: u64) -> Vec<SpanRow> {
    let mut copy = rows.to_vec();
    copy.shuffle(&mut StdRng::seed_from_u64(seed));
    copy
}

fn load_lesson(path: &Path) -> Result<Vec<SpanRow>> {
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
    if rows.is_empty() { bail!("there was no lesson") }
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
    fn polarity_keeps_the_locked_reader_and_reloads() {
        let root = std::env::temp_dir().join(format!("maslow_v0177_polar_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("polar"), &root.join("polar")).unwrap();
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
