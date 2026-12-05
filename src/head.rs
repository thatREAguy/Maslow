//! v0.10.78. The entity target is the head noun.
//! Four candidates share the update count. A prenominal rule is the baseline.
//! Matching that rule is not a learned role. No parameter is added.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_constrained, train_head, trained_sentences, Assign, HeadRow, LocalModel, SpanRow};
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
const MEMORY: &str = "maslow_v0178.json";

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
    neural_full: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0178_head");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("head"), &root.join("head"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== HEAD v0.10.78 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    let read = spawn(&exe, &root, "head-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("PASS: the head read held.") { bail!("head read did not hold") }
    let reload = spawn(&exe, &root, "head-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the head reload held.") { bail!("head reload did not hold") }
    println!("PASS: the head protocol held. A head noun rule is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let varied = load_span(&dir.join("head").join("varied.tsv"))?;
    let modifier = load_head(&dir.join("head").join("modifier.tsv"))?;
    let balanced = load_span(&dir.join("head").join("balanced.tsv"))?;
    let gold = load_gold(&dir.join("head").join("score.txt"))?;
    let clear: Vec<&Gold> = gold.iter().filter(|row| row.kind == "clear").collect();
    let head: Vec<&Gold> = gold.iter().filter(|row| row.kind == "head").collect();
    let distractor: Vec<&Gold> = gold.iter().filter(|row| row.kind == "distractor").collect();
    if clear.len() != 12 || head.len() != 12 || distractor.len() != 6 { bail!("the head split moved") }
    check_files(&varied, &modifier, &balanced, &clear, &head, &distractor, &dir.join("head").join("rejected.txt"))?;
    let first_head = count_parser(&head, false);
    let rule_head = count_parser(&head, true);
    let rule_distractor = count_parser(&distractor, true);
    if first_head != 0 || rule_head != head.len() || rule_distractor != 0 { bail!("the head noun rule did not separate the sets") }
    println!("sentences 12. head nouns 12. distractors 6. seeds are shuffles, not 36 sentences. updates {STEPS}. parameters added 0.");
    println!("first-word head entity {first_head}/12. head-rule head entity {rule_head}/12. head-rule distractor entity {rule_distractor}/6.");
    println!("first-word clear entity {}/12. head-rule clear entity {}/12.", count_parser(&clear, false), count_parser(&clear, true));
    let mut above_reference = 0usize;
    let mut above_rule_head = 0usize;
    let mut above_rule_distractor = 0usize;
    let mut best_head = 0usize;
    for seed in SEEDS {
        let reference_path = dir.join(format!("maslow_v0178_reference_{seed}.safetensors"));
        let modifier_path = dir.join(format!("maslow_v0178_modifier_{seed}.safetensors"));
        let avoid_path = dir.join(format!("maslow_v0178_avoid_{seed}.safetensors"));
        let balanced_path = dir.join(format!("maslow_v0178_balanced_{seed}.safetensors"));
        let reference_wall = train_mask(&path, &reference_path, &shuffled_span(&varied, seed))?;
        let modifier_wall = train_mask(&path, &modifier_path, &shuffled_span(&head_as_span(&modifier), seed))?;
        let avoid_wall = train_avoid(&path, &avoid_path, &shuffled_head(&modifier, seed))?;
        let balanced_wall = train_mask(&path, &balanced_path, &shuffled_span(&balanced, seed))?;
        println!("seed {seed} reference wall {reference_wall} ms. modifier wall {modifier_wall} ms. avoid wall {avoid_wall} ms. balanced wall {balanced_wall} ms.");
        let models = [
            ("reference", LocalModel::open(&reference_path)?),
            ("modifier", LocalModel::open(&modifier_path)?),
            ("avoid", LocalModel::open(&avoid_path)?),
            ("balanced", LocalModel::open(&balanced_path)?),
        ];
        let mut reference_head = 0usize;
        for (name, model) in &models {
            let clear_bag = score(model, &clear)?;
            let head_bag = score(model, &head)?;
            let distractor_bag = score(model, &distractor)?;
            if *name == "reference" { reference_head = head_bag.entity; }
            if *name == "avoid" {
                if head_bag.entity > reference_head { above_reference += 1; }
                if head_bag.entity > rule_head { above_rule_head += 1; }
                if distractor_bag.entity > rule_distractor { above_rule_distractor += 1; }
            }
            best_head = best_head.max(head_bag.entity);
            println!("seed {seed} {name} clear {} head {} distractor {}", show(&clear_bag, clear.len()), show(&head_bag, head.len()), show(&distractor_bag, distractor.len()));
            if seed == SEEDS[0] && (*name == "reference" || *name == "avoid") { print_misses(seed, name, model, &head)?; }
        }
        for file in [&reference_path, &modifier_path, &avoid_path, &balanced_path] { std::fs::remove_file(file)?; }
    }
    if std::fs::read(&path)? != before { bail!("the reader checkpoint changed") }
    keep_evidence(dir)?;
    println!("avoid beats the reference on the head noun on {above_reference} of 3 seeds. avoid above the head rule on the head noun on {above_rule_head} of 3 seeds. avoid above the head rule on distractors on {above_rule_distractor} of 3 seeds.");
    println!("best head entity {best_head}/12. tying the head rule is not a learned role. neural admitted 0. leading bytes unchanged true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the head read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let session = Session::load(&dir.join(MEMORY))?;
    let stored = std::fs::read_to_string(dir.join(MEMORY))?;
    let rejected = std::fs::read_to_string(dir.join("head").join("rejected.txt"))?;
    if session.standing("n9001", "dawn", "is", "hot") != Some("consistent") || stored.contains("\"neural\"") || stored.contains(rejected.trim()) {
        bail!("the reloaded ledger did not keep the separation")
    }
    println!("evidence retained true. rejected proposal stored false. neural facts stored false. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the head reload held.");
    Ok(())
}

fn train_mask(source: &Path, dest: &Path, rows: &[SpanRow]) -> Result<u128> {
    let started = Instant::now();
    let note = train_constrained(source, dest, rows, STEPS, true, false)?;
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("a side file wrote the leading checkpoint or changed the size") }
    Ok(started.elapsed().as_millis())
}

fn train_avoid(source: &Path, dest: &Path, rows: &[HeadRow]) -> Result<u128> {
    let started = Instant::now();
    let note = train_head(source, dest, rows, STEPS)?;
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the avoid file wrote the leading checkpoint or changed the size") }
    Ok(started.elapsed().as_millis())
}

fn score(model: &LocalModel, rows: &[&Gold]) -> Result<Bag> {
    let mut bag = Bag { entity: 0, neural_full: 0 };
    for row in rows {
        let read = model.point_assign(&row.sentence, true, Assign::Greedy)?;
        let relation = guarded_polarity(&row.sentence, &read.operation);
        if read.entity == row.entity { bag.entity += 1; }
        if read.entity == row.entity && read.context == row.context && read.outcome == row.outcome && relation == row.relation { bag.neural_full += 1; }
    }
    Ok(bag)
}

fn print_misses(seed: u64, name: &str, model: &LocalModel, rows: &[&Gold]) -> Result<()> {
    for row in rows {
        let read = model.point_assign(&row.sentence, true, Assign::Greedy)?;
        if read.entity == row.entity { continue; }
        println!("seed {seed} {name} miss `{}` chose {}/{}/{} mass {:.2}", row.sentence, read.entity, read.context, read.outcome, read.entity_mass);
    }
    Ok(())
}

fn guarded_polarity(sentence: &str, operation: &str) -> String {
    let words: Vec<&str> = sentence.split_whitespace().collect();
    let has = |word: &str| words.iter().any(|item| *item == word);
    if has("not") && operation == "not" { return "is not".to_string(); }
    if has("is") && operation == "is" && !has("not") { return "is".to_string(); }
    String::new()
}

fn count_parser(rows: &[&Gold], head_rule: bool) -> usize {
    rows.iter().filter(|row| parse_entity(&row.sentence, head_rule) == row.entity).count()
}

fn parse_entity(sentence: &str, head_rule: bool) -> String {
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
    if head_rule {
        if runs.len() == 1 { runs[0].last().copied().unwrap_or("").to_string() } else { String::new() }
    } else {
        runs.first().and_then(|run| run.first().copied()).unwrap_or("").to_string()
    }
}

fn show(bag: &Bag, total: usize) -> String {
    format!("entity {}/{total} neural-full {}/{total}", bag.entity, bag.neural_full)
}

fn check_files(varied: &[SpanRow], modifier: &[HeadRow], balanced: &[SpanRow], clear: &[&Gold], head: &[&Gold], distractor: &[&Gold], rejected_path: &Path) -> Result<()> {
    if varied.len() != 36 || modifier.len() != 36 || balanced.len() != 36 { bail!("the lessons were not the same length") }
    let avoided = modifier.iter().filter(|row| !row.avoid.is_empty()).count();
    if avoided == 0 || avoided == modifier.len() { bail!("the modifier lesson did not keep a bare proposition") }
    for row in modifier {
        if !row.avoid.is_empty() && (row.avoid == row.entity || !row.sentence.split_whitespace().any(|word| word == row.avoid)) {
            bail!("an avoid span was not a separate word")
        }
    }
    if !balanced.iter().any(|row| row.sentence.split_whitespace().last() == Some("now")) { bail!("the balanced lesson had no distractor") }
    if !balanced.iter().any(|row| row.sentence.split_whitespace().next() == Some(row.outcome.as_str())) { bail!("the balanced lesson had no rearrangement") }
    let rejected = std::fs::read_to_string(rejected_path)?;
    if rejected.trim().is_empty() { bail!("the rejected file was empty") }
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut lesson_words = BTreeSet::new();
    for sentence in varied.iter().map(|row| row.sentence.as_str()).chain(modifier.iter().map(|row| row.sentence.as_str())).chain(balanced.iter().map(|row| row.sentence.as_str())) {
        if sentence.len() > 32 || trained.contains(sentence) { bail!("a lesson sentence did not fit") }
        if rejected.lines().any(|line| line.trim() == sentence) { bail!("a rejected proposal was a training target") }
        lesson_words.extend(sentence.split_whitespace());
    }
    for row in clear.iter().chain(head.iter()).chain(distractor.iter()) {
        if row.sentence.len() > 32 { bail!("a score sentence does not fit the window") }
        for word in row.sentence.split_whitespace() {
            if word != "at" && word != "is" && word != "not" && lesson_words.contains(word) { bail!("a held-out word was in the lesson") }
        }
    }
    Ok(())
}

fn head_as_span(rows: &[HeadRow]) -> Vec<SpanRow> {
    rows.iter().map(|row| SpanRow { sentence: row.sentence.clone(), entity: row.entity.clone(), context: row.context.clone(), outcome: row.outcome.clone() }).collect()
}

fn keep_evidence(dir: &Path) -> Result<()> {
    let mut evidence = Session::blank();
    let mut files = Vec::new();
    for entry in std::fs::read_dir(dir.join("head").join("ledger"))? {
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
    let rejected = std::fs::read_to_string(dir.join("head").join("rejected.txt"))?;
    if stored.contains("\"neural\"") || stored.contains(rejected.trim()) { bail!("a rejected proposal entered the ledger") }
    Ok(())
}

fn shuffled_span(rows: &[SpanRow], seed: u64) -> Vec<SpanRow> {
    let mut copy = rows.to_vec();
    copy.shuffle(&mut StdRng::seed_from_u64(seed));
    copy
}

fn shuffled_head(rows: &[HeadRow], seed: u64) -> Vec<HeadRow> {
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

fn load_head(path: &Path) -> Result<Vec<HeadRow>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let mut parts = line.split('\t');
        let sentence = parts.next().unwrap_or("").to_string();
        let entity = parts.next().unwrap_or("").to_string();
        let context = parts.next().unwrap_or("").to_string();
        let outcome = parts.next().unwrap_or("").to_string();
        let avoid = parts.next().unwrap_or("").to_string();
        if sentence.is_empty() || entity.is_empty() { bail!("a head line was incomplete") }
        rows.push(HeadRow { sentence, entity, context, outcome, avoid });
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
    fn head_keeps_the_locked_reader_and_reloads() {
        let root = std::env::temp_dir().join(format!("maslow_v0178_head_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        crate::form::copy_tree(&crate_root.join("examples").join("head"), &root.join("head")).unwrap();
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
