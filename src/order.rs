//! v0.10.73. Four arms, one positional baseline, three seeds.
//! The clear set is word orders the first-word rule does not solve.
//! Polarity training may change only the operation query. The locked reader is not written.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_anchored, train_operation_column, trained_sentences, FieldPoint, LocalModel, SpanRow};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use std::collections::BTreeSet;
use std::path::Path;

const STEPS: u32 = 24;
const SEEDS: [u64; 3] = [7, 11, 13];
const MEMORY: &str = "maslow_v0173.json";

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

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0173_order");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("order"), &root.join("order"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== ORDER v0.10.73 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "order-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the order read held.") { bail!("order read did not hold") }
    let reload = spawn(&exe, &root, "order-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the order reload held.") { bail!("order reload did not hold") }
    println!("PASS: the order protocol held. A word order is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let reference_rows = load_lesson(&dir.join("order").join("reference.tsv"))?;
    let varied_rows = load_lesson(&dir.join("order").join("varied.tsv"))?;
    let gold = load_gold(&dir.join("order").join("score.txt"))?;
    let old = load_gold(&dir.join("order").join("score-old.txt"))?;
    let clear: Vec<&Gold> = gold.iter().filter(|row| row.kind == "clear").collect();
    let canonical: Vec<&Gold> = gold.iter().filter(|row| row.kind == "canonical").collect();
    let probe: Vec<&Gold> = gold.iter().filter(|row| row.kind == "probe").collect();
    let old_explicit: Vec<&Gold> = old.iter().filter(|row| row.kind == "explicit").collect();
    if clear.len() != 12 || canonical.len() != 4 || probe.len() != 4 || old_explicit.len() != 8 { bail!("the order split moved") }
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    for row in reference_rows.iter().chain(varied_rows.iter()) {
        if row.sentence.len() > 32 { bail!("a lesson sentence does not fit the window") }
        if trained.contains(row.sentence.as_str()) { bail!("a lesson sentence was already in the old corpus") }
        if word_missing(&row.sentence, &row.entity) || word_missing(&row.sentence, &row.context) || word_missing(&row.sentence, &row.outcome) {
            bail!("a lesson span was not in its sentence")
        }
    }
    let rejected = std::fs::read_to_string(dir.join("order").join("rejected.txt"))?;
    if reference_rows.iter().chain(varied_rows.iter()).any(|row| rejected.lines().any(|line| line.trim() == row.sentence)) {
        bail!("a rejected proposal was a training target")
    }
    for row in &gold {
        if reference_rows.iter().chain(varied_rows.iter()).any(|lesson| lesson.sentence.split_whitespace().any(|word| word == row.entity || word == row.context || word == row.outcome)) {
            bail!("a held-out word was in a lesson")
        }
    }
    let baseline = score_rule(&clear, positional);
    let canonical_base = score_rule(&canonical, positional);
    if baseline.full >= clear.len() { bail!("the clear set did not break the positional rule") }
    if canonical_base.full != canonical.len() { bail!("the positional rule missed a canonical sentence") }
    let locked = LocalModel::open(&path)?;
    if locked.parameters() != LEADING_PARAMETERS { bail!("the reader was not the locked size") }
    let locked_clear = score_model(&locked, &clear)?;
    let mut reference = Bag::default();
    let mut polarity = Bag::default();
    let mut varied = Bag::default();
    let mut combined = Bag::default();
    let mut old_reference = Bag::default();
    let mut probe_varied = Bag::default();
    for seed in SEEDS {
        let reference_path = dir.join(format!("maslow_v0173_reference_{seed}.safetensors"));
        let polarity_path = dir.join(format!("maslow_v0173_polarity_{seed}.safetensors"));
        let varied_path = dir.join(format!("maslow_v0173_varied_{seed}.safetensors"));
        let stage_path = dir.join(format!("maslow_v0173_stage_{seed}.safetensors"));
        let combined_path = dir.join(format!("maslow_v0173_combined_{seed}.safetensors"));
        let reference_note = train_anchored(&path, &reference_path, &shuffled(&reference_rows, seed), STEPS)?;
        let polarity_note = train_operation_column(&path, &polarity_path, &shuffled(&varied_rows, seed), STEPS)?;
        let varied_note = train_anchored(&path, &varied_path, &shuffled(&varied_rows, seed), STEPS)?;
        let stage_note = train_anchored(&path, &stage_path, &shuffled(&varied_rows, seed), STEPS)?;
        let combined_note = train_operation_column(&stage_path, &combined_path, &shuffled(&varied_rows, seed.wrapping_add(1)), STEPS)?;
        for note in [&reference_note, &polarity_note, &varied_note, &stage_note, &combined_note] {
            if !note.source_unchanged || note.parameters != LEADING_PARAMETERS { bail!("a side file wrote the leading checkpoint or changed the size") }
        }
        let reference_model = LocalModel::open(&reference_path)?;
        let polarity_model = LocalModel::open(&polarity_path)?;
        let varied_model = LocalModel::open(&varied_path)?;
        let combined_model = LocalModel::open(&combined_path)?;
        add_bag(&mut reference, &score_model(&reference_model, &clear)?);
        add_bag(&mut polarity, &score_model(&polarity_model, &clear)?);
        add_bag(&mut varied, &score_model(&varied_model, &clear)?);
        add_bag(&mut combined, &score_model(&combined_model, &clear)?);
        add_bag(&mut old_reference, &score_model(&reference_model, &old_explicit)?);
        add_bag(&mut probe_varied, &score_model(&varied_model, &probe)?);
        for file in [&reference_path, &polarity_path, &varied_path, &stage_path, &combined_path] {
            std::fs::remove_file(file)?;
        }
    }
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    let mut evidence = Session::blank();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir.join("order").join("ledger"))? {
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
    if stored.contains("\"neural\"") || stored.contains("pebble") { bail!("a neural proposal entered the ledger") }
    let passes = SEEDS.len();
    let baseline_total = baseline.full * passes;
    let best = [
        ("reference", reference.full),
        ("polarity", polarity.full),
        ("varied", varied.full),
        ("combined", combined.full),
    ]
    .into_iter()
    .max_by_key(|item| item.1)
    .unwrap();
    let above = best.1 > baseline_total;
    let negation_moved = polarity.negation > locked_clear.negation * passes;
    println!("seeds 3. steps {STEPS}. parameters added 0. content weights frozen true.");
    println!("positional clear {}", show(&baseline, clear.len()));
    println!("positional canonical full {}/{}.", canonical_base.full, canonical.len());
    println!("locked clear {}", show(&locked_clear, clear.len()));
    println!("reference {}", show_total(&reference, clear.len(), passes));
    println!("polarity {}", show_total(&polarity, clear.len(), passes));
    println!("varied {}", show_total(&varied, clear.len(), passes));
    println!("combined {}", show_total(&combined, clear.len(), passes));
    println!("probe varied {}", show_total(&probe_varied, probe.len(), passes));
    println!("old explicit reference {}", show_total(&old_reference, old_explicit.len(), passes));
    println!("above baseline {above}. best {} full {}/{}. negation moved {negation_moved}.", best.0, best.1, clear.len() * passes);
    println!("neural admitted 0. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the order read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    if session.standing("n9001", "dawn", "is", "hot") != Some("consistent") || stored.contains("\"neural\"") || stored.contains("pebble") {
        bail!("the reloaded ledger did not keep the separation")
    }
    println!("evidence retained true. neural facts stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the order reload held.");
    Ok(())
}

fn positional(sentence: &str) -> (String, String, String, String) {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let has_not = words.iter().any(|word| *word == "not");
    let has_is = words.iter().any(|word| *word == "is");
    if !has_is && !has_not {
        return (words.get(1).copied().unwrap_or("").to_string(), words.last().copied().unwrap_or("").to_string(), String::new(), words.first().copied().unwrap_or("").to_string());
    }
    let marker = if has_not { "not" } else { "is" };
    let outcome = words.iter().position(|word| *word == marker).and_then(|index| words.get(index + 1)).copied().unwrap_or("");
    let relation = if has_not { "is not" } else { "is" };
    (words.first().copied().unwrap_or("").to_string(), words.last().copied().unwrap_or("").to_string(), relation.to_string(), outcome.to_string())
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

fn score_rule(rows: &[&Gold], rule: fn(&str) -> (String, String, String, String)) -> Bag {
    let mut bag = Bag::default();
    for row in rows {
        let (entity, context, relation, outcome) = rule(&row.sentence);
        tally(&mut bag, row, &entity, &context, &relation, &outcome);
    }
    bag
}

fn tally(bag: &mut Bag, row: &Gold, entity: &str, context: &str, relation: &str, outcome: &str) {
    if entity == row.entity { bag.entity += 1; }
    if context == row.context { bag.context += 1; }
    if relation == row.relation || (row.relation == "absent" && relation.is_empty()) { bag.relation += 1; }
    if outcome == row.outcome { bag.outcome += 1; }
    let relation_ok = relation == row.relation || (row.relation == "absent" && relation.is_empty());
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

fn add_bag(total: &mut Bag, next: &Bag) {
    total.entity += next.entity;
    total.context += next.context;
    total.relation += next.relation;
    total.outcome += next.outcome;
    total.full += next.full;
    total.negation += next.negation;
    total.negation_total += next.negation_total;
}

fn show(bag: &Bag, total: usize) -> String {
    format!("entity {}/{total} context {}/{total} relation {}/{total} outcome {}/{total} full {}/{total} negation {}/{}", bag.entity, bag.context, bag.relation, bag.outcome, bag.full, bag.negation, bag.negation_total)
}

fn show_total(bag: &Bag, each: usize, passes: usize) -> String {
    show(bag, each * passes)
}

fn word_missing(sentence: &str, word: &str) -> bool {
    let bytes = sentence.as_bytes();
    let mut from = 0usize;
    while let Some(found) = sentence[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before = start == 0 || !bytes[start - 1].is_ascii_alphabetic();
        let after = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
        if before && after { return false; }
        from = start + 1;
    }
    true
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

#[cfg(test)]
mod tests {
    use super::read;
    use super::reload;
    use std::path::Path;

    #[test]
    fn four_arms_keep_the_locked_reader_and_reload() {
        let root = std::env::temp_dir().join(format!("maslow_v0173_order_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("order"), &root.join("order")).unwrap();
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
