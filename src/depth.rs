//! v0.10.91. A second block, at the same width, trained on permuted spans.
//! The lesson views are not stored. The locked reader stays one block.

use crate::compiler::{train_deep, Assign, LocalModel, DEEP_PARAMETERS};
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::nerve::{self, lesson_views};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Instant;

const STEPS: u32 = 24;
const SIDE: &str = "maslow_v0191_side.safetensors";
const MEMORY: &str = "maslow_v0191.json";

#[derive(PartialEq, Eq)]
struct Seen {
    entity: String,
    relation: String,
    context: String,
    outcome: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v0191_depth");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    copy_tree(&dir.join("examples").join("nerve"), &root.join("nerve"))?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let exe = std::env::current_exe()?;
    println!("=== DEPTH v0.10.91 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The checkpoint stays fixed.");
    println!("A second block stays at width 64. A permuted sentence is not a stored fact. A closed word is not a role.");
    let read = spawn(&exe, &root, "depth-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before { bail!("the reader checkpoint changed") }
    if !read.contains("blocks 2. width 64.")
        || !read.contains("one witness was not a lesson.")
        || !read.contains("lesson from the reader false.")
        || !read.contains("held-out word in the lesson false.")
        || !read.contains("ledger experience changed the proposal false.")
        || !read.contains("synthetic negation stored false.")
        || !read.contains("closed word assigned false.")
        || !read.contains("leading bytes unchanged true.")
        || !read.contains(&format!("side parameters {DEEP_PARAMETERS}."))
        || !read.contains("locked parameters 70235.")
        || !read.contains("promoted false.")
        || !read.contains("neural proposal admitted 0.")
        || !read.contains("base entity matched ")
        || !read.contains("side entity matched ")
        || !read.contains("base relation matched ")
        || !read.contains("side relation matched ")
        || !read.contains("entity improved ")
        || !read.contains("relation improved ")
        || !read.contains("train steps 24 ")
        || !read.contains("PASS: the depth read held.")
    {
        bail!("depth read did not hold")
    }
    let reload = spawn(&exe, &root, "depth-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.")
        || !reload.contains("side promoted false.")
        || !reload.contains("ann kept.")
        || !reload.contains("synthetic negation stored false.")
        || !reload.contains("PASS: the depth reload held.")
    {
        bail!("depth reload did not hold")
    }
    println!("PASS: the depth protocol held. A second block is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let before = std::fs::read(&path)?;
    let evidence = nerve::load_evidence(&dir.join("nerve").join("evidence"))?;
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let gold = nerve::load_gold(&dir.join("nerve").join("score.txt"))?;
    let mut views = Vec::new();
    let mut positive = 0usize;
    let mut negative = 0usize;
    for row in &lesson {
        let grown = lesson_views(row)?;
        if row.sentence.split_whitespace().any(|word| word == "not") {
            negative += 1;
            if grown.len() != 3 { bail!("a negation did not keep three views") }
        } else {
            positive += 1;
            if grown.len() != 4 { bail!("a positive witness did not keep four views") }
        }
        views.extend(grown);
    }
    if positive != 6 || negative != 1 { bail!("the lesson split moved") }
    println!("blocks 2. width 64. positive views 4. negative views 3. lesson views {}.", views.len());
    let labeled: Vec<_> = gold.iter().filter(|row| row.kind != "unlabeled").collect();
    if labeled.len() != 4 || gold.iter().filter(|row| row.kind == "unlabeled").count() != 1 { bail!("the held-out split moved") }
    let mut lesson_words = BTreeSet::new();
    for view in &views {
        for word in nerve::content_words(&view.sentence) {
            lesson_words.insert(word);
        }
    }
    for row in &gold {
        if views.iter().any(|view| view.sentence == row.sentence) { bail!("a held-out sentence was a lesson view") }
        for word in nerve::content_words(&row.sentence) {
            if lesson_words.contains(&word) { bail!("a held-out word was in the lesson") }
        }
    }
    if lesson.iter().any(|row| row.sentence.contains("brass")) { bail!("a one-witness fact was a lesson") }
    println!("one witness was not a lesson.");
    println!("lesson from the reader false.");
    println!("held-out word in the lesson false.");
    let locked = LocalModel::open(&path)?;
    if locked.parameters() != LEADING_PARAMETERS { bail!("the reader size moved") }
    let base = score_locked(&locked, &gold)?;
    let mut session = Session::blank();
    nerve::store_lesson(&mut session, &lesson, &evidence)?;
    let after_ledger = score_locked(&locked, &gold)?;
    if after_ledger != base { bail!("the ledger changed a locked proposal") }
    println!("ledger experience changed the proposal false.");
    drop(locked);
    let side_path = dir.join(SIDE);
    let _ = std::fs::remove_file(&side_path);
    let started = Instant::now();
    let note = train_deep(&path, &side_path, &views, STEPS)?;
    let train_us = started.elapsed().as_micros();
    if std::fs::read(&path)? != before || !note.source_unchanged { bail!("the side file wrote the leading checkpoint") }
    if note.parameters != DEEP_PARAMETERS { bail!("the side file was not the deep size") }
    let side_model = LocalModel::open_deep(&side_path)?;
    if side_model.parameters() != DEEP_PARAMETERS { bail!("the side reader size moved") }
    let side = score_closed(&side_model, &gold)?;
    drop(side_model);
    let locked_again = LocalModel::open(&path)?;
    let still = score_locked(&locked_again, &gold)?;
    if still != base { bail!("the locked proposal moved after the side update") }
    let locked_forwards = locked_again.forwards();
    drop(locked_again);
    let mut base_entity = 0usize;
    let mut side_entity = 0usize;
    let mut base_relation = 0usize;
    let mut side_relation = 0usize;
    for (row, (before_read, after_read)) in gold.iter().zip(base.iter().zip(side.iter())) {
        if closed_role(after_read) { bail!("a closed word was a role") }
        println!(
            "depth `{}` base entity {} relation {} context {} outcome {}.",
            row.sentence, shown(&before_read.entity), shown(&before_read.relation), shown(&before_read.context), shown(&before_read.outcome)
        );
        println!(
            "depth `{}` side entity {} relation {} context {} outcome {} kind {}.",
            row.sentence, shown(&after_read.entity), shown(&after_read.relation), shown(&after_read.context), shown(&after_read.outcome), row.kind
        );
        if row.kind == "unlabeled" { continue; }
        if before_read.entity == row.entity { base_entity += 1; }
        if after_read.entity == row.entity { side_entity += 1; }
        if relationship(before_read, row) { base_relation += 1; }
        if relationship(after_read, row) { side_relation += 1; }
    }
    for row in &lesson {
        if row.sentence.split_whitespace().any(|word| word == "not") { continue; }
        if session.standing(&row.entity, &row.context, "is not", &row.outcome).is_some() {
            bail!("a synthetic negation was stored")
        }
    }
    println!("synthetic negation stored false.");
    println!("closed word assigned false.");
    session.save(&dir.join(MEMORY))?;
    println!("base entity matched {base_entity} of 4. side entity matched {side_entity} of 4.");
    println!("base relation matched {base_relation} of 4. side relation matched {side_relation} of 4.");
    println!("entity improved {}. relation improved {}.", side_entity > base_entity, side_relation > base_relation);
    println!("train steps {STEPS} {train_us} us. locked forwards {locked_forwards}. side parameters {}. locked parameters {LEADING_PARAMETERS}.", note.parameters);
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true. parameters added 0.");
    println!("PASS: the depth read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let lesson = nerve::load_lesson(&dir.join("nerve").join("lesson.tsv"))?;
    let mut session = Session::load(&dir.join(MEMORY))?;
    for row in &lesson {
        let fact = nerve::fact_of_row(&row.sentence, &row.entity, &row.context, &row.outcome);
        if !nerve::reconstructed(&mut session, &fact) { bail!("a lesson fact was not reconstructed") }
        if !row.sentence.split_whitespace().any(|word| word == "not")
            && session.standing(&row.entity, &row.context, "is not", &row.outcome).is_some()
        {
            bail!("a synthetic negation was stored")
        }
    }
    if session.standing("ann", "bay", "is", "warm") != Some("consistent") { bail!("a lesson fact did not survive") }
    println!("side promoted false. ann kept. synthetic negation stored false. forwards 0.");
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the depth reload held.");
    Ok(())
}

fn score_locked(model: &LocalModel, gold: &[nerve::Gold]) -> Result<Vec<Seen>> {
    let mut seen = Vec::new();
    for row in gold {
        let read = model.point_assign(&row.sentence, true, Assign::Greedy)?;
        seen.push(Seen { entity: read.entity, relation: read.relation, context: read.context, outcome: read.outcome });
    }
    Ok(seen)
}

fn score_closed(model: &LocalModel, gold: &[nerve::Gold]) -> Result<Vec<Seen>> {
    let mut seen = Vec::new();
    for row in gold {
        let read = model.point_assign_closed(&row.sentence, Assign::Greedy)?;
        seen.push(Seen { entity: read.entity, relation: read.relation, context: read.context, outcome: read.outcome });
    }
    Ok(seen)
}

fn relationship(seen: &Seen, gold: &nerve::Gold) -> bool {
    seen.relation == gold.relation && seen.context == gold.context && seen.outcome == gold.outcome
}

fn closed_role(seen: &Seen) -> bool {
    [seen.entity.as_str(), seen.context.as_str(), seen.outcome.as_str()].into_iter().any(|word| word == "at" || word == "is" || word == "not" || word == "upon" || word == "the")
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
    fn a_second_block_does_not_write_the_locked_reader_or_store_a_synthetic_negation() {
        let root = std::env::temp_dir().join(format!("maslow_v0191_depth_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        let crate_root = Path::new(env!("CARGO_MANIFEST_DIR"));
        super::copy_tree(&crate_root.join("examples").join("nerve"), &root.join("nerve")).unwrap();
        let checkpoint = root.join("maslow_v0947_reader.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), crate::foundation::LEADING_PARAMETERS);
        let before = std::fs::read(&checkpoint).unwrap();
        read(&root).unwrap();
        assert_eq!(std::fs::read(&checkpoint).unwrap(), before);
        let session = crate::foundation::Session::load(&root.join("maslow_v0191.json")).unwrap();
        assert_eq!(session.standing("ann", "bay", "is", "warm"), Some("consistent"));
        assert_eq!(session.standing("ann", "bay", "is not", "warm"), None);
        assert_eq!(session.standing("oak", "glen", "is", "cool"), None);
        assert!(root.join("maslow_v0191_side.safetensors").is_file());
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
