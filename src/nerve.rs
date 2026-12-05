//! v0.10.90. Validated interpretations are spans from two documents.
//! The locked reader is scored before any update. A same-size side file may train on those spans.
//! Held-out entities and relations are not in the lesson. The side file is not promoted.

use crate::acquire::find_checkpoint;
use crate::compiler::{train_constrained, Assign, LocalModel, SpanRow};
use crate::foundation::{canonical_document, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

const STEPS: u32 = 24;
const SIDE: &str = "maslow_v0190_side.safetensors";
const MEMORY: &str = "maslow_v0190.json";

#[derive(Clone, PartialEq, Eq)]
pub(crate) struct Fact {
    pub entity: String,
    pub context: String,
    pub relation: String,
    pub outcome: String,
}

pub(crate) struct Gold {
    pub sentence: String,
    pub entity: String,
    pub context: String,
    pub relation: String,
    pub outcome: String,
    pub kind: String,
}

#[derive(Clone, PartialEq, Eq)]
struct Seen {
    entity: String,
    relation: String,
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0190_nerve");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== NERVE v0.10.90 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("A lesson span comes from two documents. A held-out word is not in the lesson. A side file is not a promotion.");
    let read = spawn(&exe, &root, "nerve-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("one witness was not a lesson.")
        || !read.contains("lesson from the reader false.")
        || !read.contains("held-out word in the lesson false.")
        || !read.contains("ledger experience changed the proposal false.")
        || !read.contains("leading bytes unchanged true.")
        || !read.contains("side parameters 70235.")
        || !read.contains("promoted false.")
        || !read.contains("neural proposal admitted 0.")
        || !read.contains("base entity matched ")
        || !read.contains("side entity matched ")
        || !read.contains("base relation matched ")
        || !read.contains("side relation matched ")
        || !read.contains("entity improved ")
        || !read.contains("relation improved ")
        || !read.contains("train steps 24 ")
        || !read.contains("PASS: the nerve read held.")
    {
        bail!("nerve read did not hold")
    }
    let reload = spawn(&exe, &root, "nerve-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("side promoted false.")
        || !reload.contains("ann kept.")
        || !reload.contains("reconstruct events ")
        || !reload.contains("PASS: the nerve reload held.")
    {
        bail!("nerve reload did not hold")
    }
    println!("PASS: the nerve protocol held. A side file is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let evidence = load_evidence(&dir.join("nerve").join("evidence"))?;
    let lesson = load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let gold = load_gold(&dir.join("nerve").join("score.txt"))?;
    if lesson.is_empty() || gold.is_empty() { bail!("the lesson or the score was empty") }
    let labeled: Vec<&Gold> = gold.iter().filter(|row| row.kind != "unlabeled").collect();
    let unlabeled: Vec<&Gold> = gold.iter().filter(|row| row.kind == "unlabeled").collect();
    if labeled.iter().filter(|row| row.kind == "same").count() != 2
        || labeled.iter().filter(|row| row.kind == "moved").count() != 1
        || labeled.iter().filter(|row| row.kind == "negation").count() != 1
        || unlabeled.len() != 1
    {
        bail!("the held-out split moved")
    }
    let mut lesson_words = BTreeSet::new();
    for row in &lesson {
        if row.sentence.len() > 32 { bail!("a lesson sentence does not fit the window") }
        if !row.sentence.split_whitespace().any(|word| word == row.entity)
            || !row.sentence.split_whitespace().any(|word| word == row.context)
            || !row.sentence.split_whitespace().any(|word| word == row.outcome)
        {
            bail!("a lesson span was not in its sentence")
        }
        let fact = fact_of_row(&row.sentence, &row.entity, &row.context, &row.outcome);
        if count_fact(&evidence, &fact) < 2 { bail!("a lesson fact had fewer than two documents") }
        for word in content_words(&row.sentence) { lesson_words.insert(word); }
    }
    if lesson.iter().any(|row| row.sentence.contains("brass")) { bail!("a one-witness fact was a lesson") }
    let brass = evidence.iter().filter(|doc| doc.fact.entity == "brass").count();
    if brass != 1 { bail!("the rejected witness was not one document") }
    println!("one witness was not a lesson.");
    for row in &gold {
        if row.sentence.len() > 32 { bail!("a held-out sentence does not fit the window") }
        if lesson.iter().any(|item| item.sentence == row.sentence) { bail!("a held-out sentence was a lesson") }
        for word in content_words(&row.sentence) {
            if lesson_words.contains(&word) { bail!("a held-out word was in the lesson") }
        }
        if row.kind == "unlabeled" {
            if row.entity != "none" { bail!("an unlabeled sentence had a gold entity") }
            continue;
        }
        let fact = Fact { entity: row.entity.clone(), context: row.context.clone(), relation: row.relation.clone(), outcome: row.outcome.clone() };
        if count_fact(&evidence, &fact) < 2 { bail!("a held-out fact had fewer than two documents") }
    }
    println!("lesson from the reader false.");
    println!("held-out word in the lesson false.");
    let locked = LocalModel::open(&path)?;
    if locked.parameters() != LEADING_PARAMETERS { bail!("the reader size moved") }
    let base = score_rows(&locked, &gold)?;
    let mut session = Session::blank();
    store_lesson(&mut session, &lesson, &evidence)?;
    let after_ledger = score_rows(&locked, &gold)?;
    if after_ledger != base { bail!("the ledger changed a locked proposal") }
    println!("ledger experience changed the proposal false.");
    drop(locked);
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let rows: Vec<SpanRow> = lesson.iter().map(|row| SpanRow {
        sentence: row.sentence.clone(),
        entity: row.entity.clone(),
        context: row.context.clone(),
        outcome: row.outcome.clone(),
    }).collect();
    let started = Instant::now();
    let note = train_constrained(&path, &side_path, &rows, STEPS, true, true)?;
    let train_us = started.elapsed().as_micros();
    if std::fs::read(&path)? != before || !note.source_unchanged { bail!("the side file wrote the leading checkpoint") }
    if note.parameters != LEADING_PARAMETERS { bail!("the side file changed the parameter count") }
    let side_model = LocalModel::open(&side_path)?;
    if side_model.parameters() != LEADING_PARAMETERS { bail!("the side reader size moved") }
    let side = score_rows(&side_model, &gold)?;
    drop(side_model);
    let locked_again = LocalModel::open(&path)?;
    let still = score_rows(&locked_again, &gold)?;
    if still != base { bail!("the locked proposal moved after the side update") }
    let locked_forwards = locked_again.forwards();
    drop(locked_again);
    let mut base_entity = 0usize;
    let mut side_entity = 0usize;
    let mut base_relation = 0usize;
    let mut side_relation = 0usize;
    let mut labeled_count = 0usize;
    for (row, (before_read, after_read)) in gold.iter().zip(base.iter().zip(side.iter())) {
        println!(
            "nerve `{}` base entity {} relation {} context {} outcome {}.",
            row.sentence, shown(&before_read.entity), shown(&before_read.relation), shown(&before_read.context), shown(&before_read.outcome)
        );
        println!(
            "nerve `{}` side entity {} relation {} context {} outcome {} kind {}.",
            row.sentence, shown(&after_read.entity), shown(&after_read.relation), shown(&after_read.context), shown(&after_read.outcome), row.kind
        );
        if row.kind == "unlabeled" { continue; }
        labeled_count += 1;
        if before_read.entity == row.entity { base_entity += 1; }
        if after_read.entity == row.entity { side_entity += 1; }
        if relationship(before_read, row) { base_relation += 1; }
        if relationship(after_read, row) { side_relation += 1; }
    }
    if labeled_count != labeled.len() { bail!("a labeled sentence was not scored") }
    for row in &gold {
        if row.kind == "unlabeled" { continue; }
        if session.standing(&row.entity, &row.context, &row.relation, &row.outcome).is_some() {
            bail!("a held-out fact was stored")
        }
    }
    if session.standing("oak", "glen", "is", "cool").is_some() || session.standing("brass", "quay", "is", "warm").is_some() {
        bail!("a refused fact was stored")
    }
    session.save(&dir.join(MEMORY))?;
    println!("base entity matched {base_entity} of {labeled_count}. side entity matched {side_entity} of {labeled_count}.");
    println!("base relation matched {base_relation} of {labeled_count}. side relation matched {side_relation} of {labeled_count}.");
    println!("entity improved {}. relation improved {}.", side_entity > base_entity, side_relation > base_relation);
    println!("train steps {STEPS} {train_us} us. locked forwards {locked_forwards}. side parameters {}.", note.parameters);
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true. parameters added 0. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the nerve read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let started = Instant::now();
    let lesson = load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let mut session = Session::load(&dir.join(MEMORY))?;
    for row in &lesson {
        let fact = fact_of_row(&row.sentence, &row.entity, &row.context, &row.outcome);
        if !reconstructed(&mut session, &fact) { bail!("a lesson fact was not reconstructed") }
    }
    if session.standing("ann", "bay", "is", "warm") != Some("consistent") { bail!("a lesson fact did not survive") }
    if session.standing("oak", "glen", "is", "cool").is_some() { bail!("a held-out fact was stored") }
    let reconstruct_us = started.elapsed().as_micros();
    println!("side promoted false. ann kept. forwards 0.");
    println!("reconstruct events {reconstruct_us} us. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the nerve reload held.");
    Ok(())
}

fn score_rows(model: &LocalModel, gold: &[Gold]) -> Result<Vec<Seen>> {
    let mut seen = Vec::new();
    for row in gold {
        let read = model.point_assign(&row.sentence, true, Assign::Greedy)?;
        if !read.entity.is_empty() && !row.sentence.split_whitespace().any(|word| word == read.entity) {
            bail!("a proposal was not a slice of its sentence")
        }
        seen.push(Seen { entity: read.entity, relation: read.relation, context: read.context, outcome: read.outcome });
    }
    Ok(seen)
}

fn relationship(seen: &Seen, gold: &Gold) -> bool {
    seen.relation == gold.relation && seen.context == gold.context && seen.outcome == gold.outcome
}

pub(crate) fn store_lesson(session: &mut Session, lesson: &[SpanRow], evidence: &[Doc]) -> Result<()> {
    for row in lesson {
        let fact = fact_of_row(&row.sentence, &row.entity, &row.context, &row.outcome);
        let mut files = 0usize;
        for doc in evidence.iter().filter(|doc| doc.fact == fact) {
            let bytes = std::fs::read(&doc.path)?;
            let claim = BoundClaim { entity: fact.entity.clone(), context: fact.context.clone(), relation: fact.relation.clone(), outcome: fact.outcome.clone() };
            if session.note_bound(&bytes, &[claim]).is_none() { bail!("a lesson witness did not enter") }
            files += 1;
        }
        if files < 2 { bail!("the gate stored a lesson fact with fewer than two documents") }
        if session.standing(&fact.entity, &fact.context, &fact.relation, &fact.outcome) != Some("consistent") {
            bail!("two lesson documents did not make the fact consistent")
        }
    }
    Ok(())
}

pub(crate) fn fact_of_row(sentence: &str, entity: &str, context: &str, outcome: &str) -> Fact {
    let relation = if sentence.split_whitespace().any(|word| word == "not") { "is not" } else { "is" };
    Fact { entity: entity.into(), context: context.into(), relation: relation.into(), outcome: outcome.into() }
}

fn count_fact(evidence: &[Doc], fact: &Fact) -> usize {
    evidence.iter().filter(|doc| doc.fact == *fact).count()
}

pub(crate) fn content_words(sentence: &str) -> Vec<String> {
    sentence.split_whitespace().filter(|word| *word != "is" && *word != "at" && *word != "not").map(|word| word.to_string()).collect()
}

pub(crate) fn reconstructed(session: &mut Session, fact: &Fact) -> bool {
    let sentence = if fact.relation == "is not" {
        format!("{} is not {} at {}", fact.entity, fact.outcome, fact.context)
    } else {
        format!("{} is {} at {}", fact.entity, fact.outcome, fact.context)
    };
    let asked = session.ask(&sentence);
    session.standing(&fact.entity, &fact.context, &fact.relation, &fact.outcome) == Some("consistent")
        && asked.as_ref().map(|found| found.decision) == Some("reconstructed")
        && asked.as_ref().map(|found| !found.weights_loaded).unwrap_or(false)
}

pub(crate) struct Doc {
    pub path: PathBuf,
    pub fact: Fact,
}

pub(crate) fn load_evidence(dir: &Path) -> Result<Vec<Doc>> {
    let mut docs = Vec::new();
    let mut seen = BTreeSet::new();
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)?.filter_map(|entry| entry.ok().map(|found| found.path())).collect();
    files.sort();
    for path in files {
        if path.extension().and_then(|ext| ext.to_str()) != Some("txt") { continue; }
        let bytes = std::fs::read(&path)?;
        let Some(canonical) = canonical_document(&bytes) else { bail!("a document stated nothing") };
        if !seen.insert(canonical) { continue; }
        let text = String::from_utf8_lossy(&bytes);
        let Some(fact) = text.lines().find_map(fact_of) else { bail!("a document stated no fact") };
        docs.push(Doc { path, fact });
    }
    Ok(docs)
}

fn fact_of(line: &str) -> Option<Fact> {
    let words: Vec<&str> = line.split_whitespace().collect();
    if words.len() == 6 && words[1] == "is" && words[2] == "not" && words[4] == "at" {
        return Some(Fact { entity: words[0].into(), context: words[5].into(), relation: "is not".into(), outcome: words[3].into() });
    }
    if words.len() == 5 && words[1] == "is" && words[3] == "at" {
        return Some(Fact { entity: words[0].into(), context: words[4].into(), relation: "is".into(), outcome: words[2].into() });
    }
    None
}

pub(crate) fn load_lesson(path: &Path) -> Result<Vec<SpanRow>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 4 { bail!("a lesson line was not four fields") }
        rows.push(SpanRow { sentence: parts[0].into(), entity: parts[1].into(), context: parts[2].into(), outcome: parts[3].into() });
    }
    Ok(rows)
}

pub(crate) fn load_gold(path: &Path) -> Result<Vec<Gold>> {
    let mut rows = Vec::new();
    for line in std::fs::read_to_string(path)?.lines().map(str::trim).filter(|line| !line.is_empty()) {
        let parts: Vec<&str> = line.split('\t').collect();
        if parts.len() != 6 { bail!("a score line was not six fields") }
        rows.push(Gold { sentence: parts[0].into(), entity: parts[1].into(), context: parts[2].into(), relation: parts[3].into(), outcome: parts[4].into(), kind: parts[5].into() });
    }
    Ok(rows)
}

pub(crate) fn lesson_views(row: &SpanRow) -> Result<Vec<SpanRow>> {
    let negated = row.sentence.split_whitespace().any(|word| word == "not");
    let mut sentences = vec![row.sentence.clone()];
    if negated {
        sentences.push(format!("at {} {} is not {}", row.context, row.entity, row.outcome));
        sentences.push(format!("{} at {} is not {}", row.outcome, row.context, row.entity));
    } else {
        sentences.push(format!("at {} {} is {}", row.context, row.entity, row.outcome));
        sentences.push(format!("{} at {} is {}", row.outcome, row.context, row.entity));
        sentences.push(format!("{} is not {} at {}", row.entity, row.outcome, row.context));
    }
    let mut views = Vec::new();
    for sentence in sentences {
        if sentence.len() > 32 {
            bail!("a lesson view does not fit the window");
        }
        for word in [&row.entity, &row.context, &row.outcome] {
            if !sentence.split_whitespace().any(|item| item == word.as_str()) {
                bail!("a lesson view lost a span");
            }
        }
        views.push(SpanRow { sentence, entity: row.entity.clone(), context: row.context.clone(), outcome: row.outcome.clone() });
    }
    Ok(views)
}

fn shown(value: &str) -> &str {
    if value.is_empty() { "abstain" } else { value }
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
    fn validated_spans_do_not_write_the_locked_reader_and_held_out_words_stay_out_of_the_lesson() {
        let root = std::env::temp_dir().join(format!("maslow_v0190_nerve_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v0190.json")).unwrap();
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("yew", "lip", "is not", "pale"), Some("consistent"));
        assert_eq!(session.standing("oak", "glen", "is", "cool"), None);
        assert_eq!(session.standing("brass", "quay", "is", "warm"), None);
        assert!(root.join("maslow_v0190_side.safetensors").is_file());
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
