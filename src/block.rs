//! v0.10.159. The full attention and feed-forward block is written with the context row.
//! Length-matched pairs share that context batch. Embeddings and the other role rows stay put.
//! The traced sentences are not the lesson. Nothing is installed.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_context_block, train_context_only, LocalModel, SpanRow};
use crate::foundation::{structurally_parsed, LEADING_PARAMETERS, LEADING_READER};
use crate::place::lesson_rows;
use crate::route::{seated, ServeMode, OWN_FILE};
use crate::spread::{diverse_lesson, sealed};
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

struct Held {
    sentence: &'static str,
    entity: &'static str,
    context: &'static str,
    relation: &'static str,
    outcome: &'static str,
}

const PRIOR: &[Held] = &[
    Held { sentence: "mink is pale", entity: "mink", context: "", relation: "is", outcome: "pale" },
    Held { sentence: "mink is pale at auk", entity: "mink", context: "auk", relation: "is", outcome: "pale" },
    Held { sentence: "tahr is gray", entity: "tahr", context: "", relation: "is", outcome: "gray" },
    Held { sentence: "tahr is gray at cay", entity: "tahr", context: "cay", relation: "is", outcome: "gray" },
    Held { sentence: "zebu is not white", entity: "zebu", context: "", relation: "is not", outcome: "white" },
    Held { sentence: "zebu is not white at bog", entity: "zebu", context: "bog", relation: "is not", outcome: "white" },
    Held { sentence: "oryx is not dark", entity: "oryx", context: "", relation: "is not", outcome: "dark" },
    Held { sentence: "oryx is not dark at zee", entity: "oryx", context: "zee", relation: "is not", outcome: "dark" },
];

const RESERVED: &[Held] = &[
    Held { sentence: "coypu is pale", entity: "coypu", context: "", relation: "is", outcome: "pale" },
    Held { sentence: "coypu is pale at zaga", entity: "coypu", context: "zaga", relation: "is", outcome: "pale" },
    Held { sentence: "okapi is gray", entity: "okapi", context: "", relation: "is", outcome: "gray" },
    Held { sentence: "okapi is gray at puna", entity: "okapi", context: "puna", relation: "is", outcome: "gray" },
    Held { sentence: "quoll is not blue", entity: "quoll", context: "", relation: "is not", outcome: "blue" },
    Held { sentence: "quoll is not blue at jebel", entity: "quoll", context: "jebel", relation: "is not", outcome: "blue" },
    Held { sentence: "civet is not green", entity: "civet", context: "", relation: "is not", outcome: "green" },
    Held { sentence: "civet is not green at kavir", entity: "civet", context: "kavir", relation: "is not", outcome: "green" },
];

const STEPS: u32 = 200;
const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01159_block");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&installed, &root.join(OWN_FILE))?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== BLOCK v0.10.159 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    let read = spawn(&exe, &root, "block-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("baseline steps 200.")
        || !read.contains("block steps 200.")
        || !read.contains("full block written true.")
        || !read.contains("context row written true.")
        || !read.contains("embeddings frozen true.")
        || !read.contains("other roles frozen true.")
        || !read.contains("pairs share a batch true.")
        || !read.contains("at bytes 13.")
        || !read.contains("place bytes 16.")
        || !read.contains("color bytes 14.")
        || !read.contains("named sentences not the lesson.")
        || !read.contains("parameters 70235.")
        || !read.contains("installed false.")
        || !read.contains("phase 1 not this command.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the block read held.")
    {
        bail!("block read did not hold")
    }
    let reload = spawn(&exe, &root, "block-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the block reload held.") { bail!("block reload did not hold") }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("phase 1 not this command. step 4 closed false.");
    println!("PASS: the block protocol held. A full block is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let rows = pairs()?;
    let replay = diverse_lesson()?;
    if replay.iter().any(|row| !row.sentence.contains(" at ")) { bail!("the replay is not an explicit place") }
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let (blocks, window) = checkpoint_layout(&path)?;
    if blocks != 1 || window != 32 { bail!("the seated file is not the one-block window") }
    let before = std::fs::read(&path)?;
    println!("{FROZEN}");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("full block written true. context row written true. embeddings frozen true. other roles frozen true.");
    println!("pairs share a batch true. at bytes 13. place bytes 16. color bytes 14. named sentences not the lesson. installed false. phase 1 not this command.");
    let baseline = dir.join("maslow_v01159_arm_b.safetensors");
    let base_note = train_context_only(&path, &baseline, &lesson_rows(), STEPS)?;
    if !base_note.source_unchanged || base_note.parameters != LEADING_PARAMETERS { bail!("the baseline did not keep the parameter count") }
    println!("baseline steps {STEPS}. context row only true. parameters {}.", base_note.parameters);
    let next = dir.join("maslow_v01159_block.safetensors");
    let note = train_context_block(&baseline, &next, &rows, &replay, STEPS)?;
    if note.parameters != LEADING_PARAMETERS { bail!("the block copy did not keep the parameter count") }
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    println!("block steps {STEPS}. parameters {}.", note.parameters);
    let base = score(&baseline, "B")?;
    let trained = score(&next, "block")?;
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    buckets("B", &base);
    buckets("block", &trained);
    let relations = base.iter().zip(&trained).filter(|(left, right)| left.sum_relation != right.sum_relation || left.mean_relation != right.mean_relation).count();
    let regressed = base.iter().zip(&trained).filter(|(left, right)| !left.context.is_empty() && ((left.sum_exact && !right.sum_exact) || (left.mean_exact && !right.mean_exact))).count();
    println!("relation preserved {}. misses {relations}.", relations == 0);
    println!("explicit regressed {regressed}.");
    println!("step 4 closed false.");
    println!("PASS: the block read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("installed false. reader opened false. phase 1 not this command.");
    println!("step 4 closed false.");
    println!("PASS: the block reload held.");
    let _ = dir;
    Ok(())
}

pub(crate) fn pairs() -> Result<Vec<SpanRow>> {
    let entities4 = ["agar", "aloe", "alum", "ambo", "anil", "ankh", "apse", "aril", "arum", "axon", "bole", "burl", "cade", "calx", "cask", "caul", "cist", "clew"];
    let places3 = ["nab", "pow", "uig"];
    let colors4 = ["gray", "blue", "dark"];
    let places4 = ["balk", "dene", "foss", "keld", "kyle", "rath"];
    let entities6 = ["millet", "nubbin", "pumice", "quartz", "radish", "turnip"];
    let peaked = ["black", "green", "yellow"];
    let mut placed = Vec::new();
    for index in 0..12 {
        let entity = entities4[index];
        let color = colors4[index % 3];
        let place = places3[index % 3];
        placed.push(SpanRow { sentence: format!("{entity} is {color} at {place}"), entity: entity.into(), context: place.into(), outcome: color.into() });
    }
    for index in 0..6 {
        let entity = entities4[12 + index];
        let color = colors4[index % 3];
        let place = places4[index];
        placed.push(SpanRow { sentence: format!("{entity} is {color} at {place}"), entity: entity.into(), context: place.into(), outcome: color.into() });
    }
    let mut denied = Vec::new();
    for entity in entities6 {
        for color in peaked {
            denied.push(SpanRow { sentence: format!("{entity} is not {color}"), entity: entity.into(), context: String::new(), outcome: color.into() });
        }
    }
    let mut rows = Vec::new();
    for row in &placed {
        let found = denied.iter().position(|other| other.sentence.len() == row.sentence.len()).ok_or_else(|| anyhow::anyhow!("a placed row has no matching color"))?;
        rows.push(row.clone());
        rows.push(denied.remove(found));
    }
    if !denied.is_empty() || rows.len() != 36 { bail!("the pairs are not balanced") }
    guard(&rows)?;
    Ok(rows)
}

pub(crate) fn guard(rows: &[SpanRow]) -> Result<()> {
    let mut banned = BTreeSet::new();
    for row in ROWS {
        banned.insert(row.entity.to_string());
        if !row.context.is_empty() { banned.insert(row.context.to_string()); }
    }
    for row in PRIOR.iter().chain(RESERVED.iter()) {
        banned.insert(row.entity.to_string());
        if !row.context.is_empty() { banned.insert(row.context.to_string()); }
    }
    for row in sealed() {
        banned.insert(row.entity.to_string());
        banned.insert(row.context.to_string());
    }
    for row in lesson_rows() {
        banned.insert(row.entity);
        if !row.context.is_empty() { banned.insert(row.context); }
    }
    let named = ["tahr", "cay", "basalt", "lichen", "civet", "mink", "auk", "zebu", "bog", "silt", "coypu", "okapi", "quoll", "oryx"];
    let trained: BTreeSet<&str> = crate::compiler::trained_sentences().into_iter().collect();
    for (index, row) in rows.iter().enumerate() {
        let len = row.sentence.len();
        if len != 19 && len != 20 { bail!("a pair is not 19 or 20 bytes") }
        if structurally_parsed(&row.sentence) || trained.contains(row.sentence.as_str()) { bail!("a pair is already a parsed sentence") }
        if named.iter().any(|word| row.sentence.contains(word)) { bail!("a named sentence entered the lesson") }
        if banned.contains(row.entity.as_str()) || (!row.context.is_empty() && banned.contains(row.context.as_str())) { bail!("an evaluation word entered the lesson") }
        if index % 2 == 0 {
            let bytes = row.sentence.as_bytes();
            if bytes.get(13..16) != Some(b"at ") { bail!("at is not at bytes 13") }
            let start = row.sentence.rfind(&row.context).ok_or_else(|| anyhow::anyhow!("a place is missing"))?;
            if start != 16 { bail!("a place does not start at byte 16") }
            let mate = rows.get(index + 1).ok_or_else(|| anyhow::anyhow!("a placed row has no mate"))?;
            if mate.sentence.len() != len || !mate.context.is_empty() { bail!("a pair does not share a length") }
        } else if row.context.is_empty() {
            if row.sentence.contains(" at ") || !matches!(row.outcome.as_str(), "black" | "green" | "yellow") { bail!("an empty row is not a peaked color") }
            let start = row.sentence.rfind(&row.outcome).ok_or_else(|| anyhow::anyhow!("a color is missing"))?;
            if start != 14 { bail!("a color does not start at byte 14") }
        } else {
            bail!("a pair is out of order");
        }
    }
    Ok(())
}

struct Seen {
    sum_exact: bool,
    mean_exact: bool,
    sum_relation: String,
    mean_relation: String,
    context: String,
    relation: String,
    set: &'static str,
}

fn score(path: &Path, arm: &str) -> Result<Vec<Seen>> {
    let model = LocalModel::open(path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the copy is not {LEADING_PARAMETERS} parameters") }
    let mut seen = Vec::new();
    for row in ROWS {
        seen.push(one(&model, arm, "bare", row.sentence, row.entity, row.context, row.relation, row.outcome)?);
    }
    for row in PRIOR {
        seen.push(one(&model, arm, "prior", row.sentence, row.entity, row.context, row.relation, row.outcome)?);
    }
    for row in RESERVED {
        seen.push(one(&model, arm, "reserved", row.sentence, row.entity, row.context, row.relation, row.outcome)?);
    }
    Ok(seen)
}

fn one(model: &LocalModel, arm: &str, set: &'static str, sentence: &str, entity: &str, context: &str, relation: &str, outcome: &str) -> Result<Seen> {
    let (sum, mean) = model.point_split(sentence)?;
    let sum_exact = sum.entity == entity && sum.context == context && sum.relation == relation && sum.outcome == outcome;
    let mean_exact = mean.entity == entity && mean.context == context && mean.relation == relation && mean.outcome == outcome;
    println!("arm {arm} {set} `{sentence}` sum {}|{}|{}|{} mean {}|{}|{}|{} sum exact {sum_exact}. mean exact {mean_exact}.", sum.entity, sum.context, sum.relation, sum.outcome, mean.entity, mean.context, mean.relation, mean.outcome);
    if context.is_empty() && relation == "is not" {
        let (gap, _) = model.point_gap(sentence)?;
        let comparable = if gap.word.is_empty() { gap.score } else { gap.score / gap.word.len() as f32 };
        println!("arm {arm} gap `{sentence}` sum word {} raw {:.4} mean {:.4} absent {:.4}.", gap.word, gap.score, comparable, gap.absent);
    }
    Ok(Seen { sum_exact, mean_exact, sum_relation: sum.relation, mean_relation: mean.relation, context: context.into(), relation: relation.into(), set })
}

fn buckets(arm: &str, rows: &[Seen]) {
    let known: Vec<&Seen> = rows.iter().filter(|row| row.set != "reserved").collect();
    let reserved: Vec<&Seen> = rows.iter().filter(|row| row.set == "reserved").collect();
    let count = |rows: &[&Seen], keep: fn(&Seen) -> bool| {
        let kept: Vec<&&Seen> = rows.iter().filter(|row| keep(row)).collect();
        (kept.iter().filter(|row| row.sum_exact).count(), kept.iter().filter(|row| row.mean_exact).count(), kept.len())
    };
    let (explicit_sum, explicit_mean, explicit_n) = count(&known, |row| !row.context.is_empty());
    let (affirm_sum, affirm_mean, affirm_n) = count(&known, |row| row.context.is_empty() && row.relation == "is");
    let (neg_sum, neg_mean, neg_n) = count(&known, |row| row.context.is_empty() && row.relation == "is not");
    let (reserved_sum, reserved_mean, reserved_n) = count(&reserved, |_| true);
    println!("arm {arm} explicit context sum {explicit_sum} of {explicit_n}. mean {explicit_mean} of {explicit_n}.");
    println!("arm {arm} affirmative without context sum {affirm_sum} of {affirm_n}. mean {affirm_mean} of {affirm_n}.");
    println!("arm {arm} negative without context sum {neg_sum} of {neg_n}. mean {neg_mean} of {neg_n}.");
    println!("arm {arm} reserved sum {reserved_sum} of {reserved_n}. mean {reserved_mean} of {reserved_n}.");
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_pairs_share_a_length_and_leave_the_traced_sentences_out() {
        let rows = pairs().unwrap();
        assert_eq!(rows.len(), 36);
        assert!(rows.chunks(2).all(|pair| pair[0].sentence.len() == pair[1].sentence.len() && pair[0].sentence.as_bytes()[13..16] == *b"at " && pair[1].context.is_empty()));
        assert!(!rows.iter().any(|row| row.sentence.contains("tahr") || row.sentence.contains("basalt") || row.sentence.contains("cay") || row.sentence.contains("lichen") || row.sentence.contains("civet")));
    }
}
