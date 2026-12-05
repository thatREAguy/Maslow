//! v0.10.74. Role errors, an anchor baseline, and an equal step budget.
//! Twelve sentences are the sample. Three seeds only shuffle them.
//! The locked reader is not written.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_anchored, train_operation_column, trained_sentences, FieldPoint, LocalModel, SpanRow};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::BTreeSet;
use std::path::Path;

const SHORT: u32 = 24;
const LONG: u32 = 48;
const SEEDS: [u64; 3] = [7, 11, 13];
const MEMORY: &str = "maslow_v0174.json";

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
    relation: usize,
    outcome: usize,
    full: usize,
    negation: usize,
    negation_total: usize,
}

struct Miss {
    both: usize,
    swap: usize,
    outcome: usize,
    function: usize,
    other: usize,
    entity: usize,
    context: usize,
    n: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0174_roles");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("roles"), &root.join("roles"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== ASSIGN v0.10.74 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "assign-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the assign read held.") { bail!("assign read did not hold") }
    let reload = spawn(&exe, &root, "assign-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the assign reload held.") { bail!("assign reload did not hold") }
    println!("PASS: the assign protocol held. An anchor is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let varied_rows = load_lesson(&dir.join("roles").join("varied.tsv"))?;
    let gold = load_gold(&dir.join("roles").join("score.txt"))?;
    let clear: Vec<&Gold> = gold.iter().filter(|row| row.kind == "clear").collect();
    let probe: Vec<&Gold> = gold.iter().filter(|row| row.kind == "probe").collect();
    let apart: Vec<&Gold> = gold.iter().filter(|row| row.kind == "apart").collect();
    let at_first: Vec<&Gold> = clear.iter().copied().filter(|row| row.sentence.starts_with("at ")).collect();
    let entity_first: Vec<&Gold> = clear.iter().copied().filter(|row| !row.sentence.starts_with("at ")).collect();
    if clear.len() != 12 || at_first.len() != 6 || entity_first.len() != 6 || probe.len() != 4 || apart.len() != 6 {
        bail!("the role split moved")
    }
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    for row in &varied_rows {
        if row.sentence.len() > 32 { bail!("a lesson sentence does not fit the window") }
        if trained.contains(row.sentence.as_str()) { bail!("a lesson sentence was already in the old corpus") }
    }
    let lesson_words: BTreeSet<&str> = varied_rows.iter().flat_map(|row| row.sentence.split_whitespace()).collect();
    for row in clear.iter().chain(probe.iter()).chain(apart.iter()) {
        for word in [&row.entity, &row.context, &row.outcome] {
            if lesson_words.contains(word.as_str()) { bail!("a held-out word was in the lesson") }
        }
    }
    for row in &apart {
        if outcome_follows_cue(&row.sentence, &row.outcome) { bail!("an apart outcome is still in a trained position") }
    }
    let rejected = std::fs::read_to_string(dir.join("roles").join("rejected.txt"))?;
    if varied_rows.iter().any(|row| rejected.lines().any(|line| line.trim() == row.sentence)) { bail!("a rejected proposal was a training target") }
    let anchor = score_fields(&clear, &anchor_fields)?;
    if anchor.full != clear.len() { bail!("the anchor rule missed a clear sentence") }
    let mut stage_above = 0usize;
    let mut best_full = 0usize;
    println!("sentences 12. seeds are shuffles, not 36 sentences. steps {SHORT} and {LONG}. parameters added 0.");
    println!("anchor clear {}", show(&anchor, clear.len()));
    for seed in SEEDS {
        let pool24_path = dir.join(format!("maslow_v0174_pool24_{seed}.safetensors"));
        let pool48_path = dir.join(format!("maslow_v0174_pool48_{seed}.safetensors"));
        let stage_path = dir.join(format!("maslow_v0174_stage_{seed}.safetensors"));
        let combined_path = dir.join(format!("maslow_v0174_combined_{seed}.safetensors"));
        let note24 = train_anchored(&path, &pool24_path, &shuffled(&varied_rows, seed), SHORT)?;
        let note48 = train_anchored(&path, &pool48_path, &shuffled(&varied_rows, seed), LONG)?;
        let stage = train_anchored(&path, &stage_path, &shuffled(&varied_rows, seed), SHORT)?;
        let combined_note = train_operation_column(&stage_path, &combined_path, &shuffled(&varied_rows, seed.wrapping_add(1)), SHORT)?;
        for note in [&note24, &note48, &stage, &combined_note] {
            if !note.source_unchanged || note.parameters != LEADING_PARAMETERS { bail!("a side file wrote the leading checkpoint or changed the size") }
        }
        let pool24 = LocalModel::open(&pool24_path)?;
        let pool48 = LocalModel::open(&pool48_path)?;
        let combined = LocalModel::open(&combined_path)?;
        let bag24 = score_model(&pool24, &clear)?;
        let bag48 = score_model(&pool48, &clear)?;
        let bag_combined = score_model(&combined, &clear)?;
        if bag_combined.relation > bag48.relation { stage_above += 1; }
        best_full = best_full.max(bag24.full).max(bag48.full).max(bag_combined.full);
        println!("seed {seed} pool24 {}", show(&bag24, clear.len()));
        print_frames(&pool24, seed, "pool24", &at_first, &entity_first)?;
        println!("seed {seed} pool48 {}", show(&bag48, clear.len()));
        print_frames(&pool48, seed, "pool48", &at_first, &entity_first)?;
        println!("seed {seed} combined {}", show(&bag_combined, clear.len()));
        print_frames(&combined, seed, "combined", &at_first, &entity_first)?;
        println!("seed {seed} relation pool48 {}/12 combined {}/12 stage above {}", bag48.relation, bag_combined.relation, bag_combined.relation > bag48.relation);
        println!("seed {seed} probe pool48 {}", show(&score_model(&pool48, &probe)?, probe.len()));
        println!("seed {seed} probe combined {}", show(&score_model(&combined, &probe)?, probe.len()));
        println!("seed {seed} apart pool48 {}", show(&score_model(&pool48, &apart)?, apart.len()));
        println!("seed {seed} apart combined {}", show(&score_model(&combined, &apart)?, apart.len()));
        for file in [&pool24_path, &pool48_path, &stage_path, &combined_path] { std::fs::remove_file(file)?; }
    }
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let mut evidence = Session::blank();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir.join("roles").join("ledger"))? {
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
    if stored.contains("\"neural\"") || stored.contains("cobble") { bail!("a neural proposal entered the ledger") }
    println!("content weights frozen true. stage above the equal pool on {stage_above} of 3 seeds.");
    println!("above anchor {}. best full {best_full}/12. neural admitted 0. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.", best_full > anchor.full);
    println!("PASS: the assign read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if session.standing("n9001", "dawn", "is", "hot") != Some("consistent") || stored.contains("\"neural\"") || stored.contains("cobble") {
        bail!("the reloaded ledger did not keep the separation")
    }
    println!("evidence retained true. neural facts stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the assign reload held.");
    Ok(())
}

fn print_frames(model: &LocalModel, seed: u64, arm: &str, at_first: &[&Gold], entity_first: &[&Gold]) -> Result<()> {
    let at_miss = miss_model(model, at_first)?;
    let entity_miss = miss_model(model, entity_first)?;
    println!("seed {seed} {arm} at-first {}", show_miss(&at_miss));
    println!("seed {seed} {arm} entity-first {}", show_miss(&entity_miss));
    Ok(())
}

fn anchor_fields(sentence: &str) -> (String, String, String, String) {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let context = words.iter().position(|word| *word == "at").and_then(|index| words.get(index + 1)).copied().unwrap_or("");
    let marker = if words.iter().any(|word| *word == "not") { "not" } else if words.iter().any(|word| *word == "is") { "is" } else { "" };
    let outcome = if marker.is_empty() { "" } else { words.iter().position(|word| *word == marker).and_then(|index| words.get(index + 1)).copied().unwrap_or("") };
    let relation = if marker == "not" { "is not" } else if marker == "is" { "is" } else { "" };
    let entity = words.iter().copied().find(|word| *word != context && *word != outcome && *word != "at" && *word != "is" && *word != "not").unwrap_or("");
    (entity.to_string(), context.to_string(), relation.to_string(), outcome.to_string())
}

fn outcome_follows_cue(sentence: &str, outcome: &str) -> bool {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    if words.last().copied() == Some(outcome) { return true; }
    let marker = if words.iter().any(|word| *word == "not") { "not" } else { "is" };
    words.iter().position(|word| *word == marker).and_then(|index| words.get(index + 1)).copied() == Some(outcome)
}

fn polarity(sentence: &str, operation: &str) -> String {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let has = |word: &str| words.iter().any(|item| *item == word);
    if has("not") && operation == "not" { return "is not".to_string(); }
    if has("is") && operation == "is" && !has("not") { return "is".to_string(); }
    String::new()
}

fn score_model(model: &LocalModel, rows: &[&Gold]) -> Result<Bag> {
    let mut bag = Bag::default();
    for row in rows {
        let point = model.point_anchored(&row.sentence)?;
        if !slices(&row.sentence, &point) { bail!("a proposal was not a slice of its sentence") }
        let relation = polarity(&row.sentence, &point.operation);
        tally(&mut bag, row, &point.entity, &point.context, &relation, &point.outcome);
    }
    Ok(bag)
}

fn score_fields(rows: &[&Gold], rule: &dyn Fn(&str) -> (String, String, String, String)) -> Result<Bag> {
    let mut bag = Bag::default();
    for row in rows {
        let (entity, context, relation, outcome) = rule(&row.sentence);
        tally(&mut bag, row, &entity, &context, &relation, &outcome);
    }
    Ok(bag)
}

fn miss_model(model: &LocalModel, rows: &[&Gold]) -> Result<Miss> {
    let mut miss = Miss::default();
    for row in rows {
        let point = model.point_anchored(&row.sentence)?;
        if point.entity == row.entity { miss.entity += 1; }
        if point.context == row.context { miss.context += 1; }
        match bucket(row, &point.entity, &point.context) {
            "both" => miss.both += 1,
            "swap" => miss.swap += 1,
            "outcome" => miss.outcome += 1,
            "function" => miss.function += 1,
            _ => miss.other += 1,
        }
        miss.n += 1;
    }
    if miss.both + miss.swap + miss.outcome + miss.function + miss.other != miss.n { bail!("the error buckets did not cover the frame") }
    Ok(miss)
}

fn bucket(row: &Gold, entity: &str, context: &str) -> &'static str {
    if entity == row.entity && context == row.context { return "both"; }
    if !row.entity.is_empty() && entity == row.context && context == row.entity { return "swap"; }
    if entity == row.outcome || context == row.outcome { return "outcome"; }
    let function = |word: &str| word == "at" || word == "is" || word == "not";
    if function(entity) || function(context) { return "function"; }
    "other"
}

fn tally(bag: &mut Bag, row: &Gold, entity: &str, context: &str, relation: &str, outcome: &str) {
    if entity == row.entity { bag.entity += 1; }
    if context == row.context { bag.context += 1; }
    let relation_ok = relation == row.relation || (row.relation == "absent" && relation.is_empty());
    if relation_ok { bag.relation += 1; }
    if outcome == row.outcome { bag.outcome += 1; }
    if entity == row.entity && context == row.context && outcome == row.outcome && relation_ok { bag.full += 1; }
    if row.relation == "is not" {
        bag.negation_total += 1;
        if relation == "is not" { bag.negation += 1; }
    }
}

fn slices(sentence: &str, point: &FieldPoint) -> bool {
    let inside = |word: &str| word.is_empty() || sentence.split_whitespace().any(|item| item == word);
    inside(&point.entity) && inside(&point.context) && inside(&point.outcome) && inside(&point.operation)
}

fn shuffled(rows: &[SpanRow], seed: u64) -> Vec<SpanRow> {
    let mut copy = rows.to_vec();
    copy.shuffle(&mut StdRng::seed_from_u64(seed));
    copy
}

fn show(bag: &Bag, total: usize) -> String {
    format!("entity {}/{total} context {}/{total} relation {}/{total} outcome {}/{total} full {}/{total} negation {}/{}", bag.entity, bag.context, bag.relation, bag.outcome, bag.full, bag.negation, bag.negation_total)
}

fn show_miss(miss: &Miss) -> String {
    format!("entity {}/{} context {}/{} both {} swap {} outcome {} function {} other {}", miss.entity, miss.n, miss.context, miss.n, miss.both, miss.swap, miss.outcome, miss.function, miss.other)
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

impl Default for Bag {
    fn default() -> Self {
        Self { entity: 0, context: 0, relation: 0, outcome: 0, full: 0, negation: 0, negation_total: 0 }
    }
}

impl Default for Miss {
    fn default() -> Self {
        Self { both: 0, swap: 0, outcome: 0, function: 0, other: 0, entity: 0, context: 0, n: 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn role_errors_keep_the_locked_reader_and_reload() {
        let root = std::env::temp_dir().join(format!("maslow_v0174_roles_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("roles"), &root.join("roles")).unwrap();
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
