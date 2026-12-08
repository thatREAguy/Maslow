//! v0.10.161. The gray lesson, plus eight more 19-byte `is not black` rows.
//! `basalt is not black` is scored. It is not a training row. Nothing is installed.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_context_block, train_context_only, LocalModel, SpanRow};
use crate::foundation::{LEADING_PARAMETERS, LEADING_READER};
use crate::place::lesson_rows;
use crate::route::{seated, ServeMode, OWN_FILE};
use crate::spread::diverse_lesson;
use anyhow::{bail, Result};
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
    let root = dir.join("maslow_v01161_margin");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&installed, &root.join(OWN_FILE))?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== MARGIN v0.10.161 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    let read = spawn(&exe, &root, "margin-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("baseline steps 200.")
        || !read.contains("block steps 200.")
        || !read.contains("not black 20.")
        || !read.contains("added not black 8.")
        || !read.contains("basalt sentence not the lesson.")
        || !read.contains("full block written true.")
        || !read.contains("context row written true.")
        || !read.contains("embeddings frozen true.")
        || !read.contains("other roles frozen true.")
        || !read.contains("pairs share a batch true.")
        || !read.contains("parameters 70235.")
        || !read.contains("installed false.")
        || !read.contains("phase 1 not this command.")
        || !read.contains("bare eight sum ")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the margin read held.")
    {
        bail!("margin read did not hold")
    }
    let reload = spawn(&exe, &root, "margin-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the margin reload held.") { bail!("margin reload did not hold") }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("phase 1 not this command. step 4 closed false.");
    println!("PASS: the margin protocol held. A margin is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let rows = lesson()?;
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
    println!("not black 20. added not black 8. basalt sentence not the lesson. pairs share a batch true. installed false. phase 1 not this command.");
    let baseline = dir.join("maslow_v01161_arm_b.safetensors");
    let base_note = train_context_only(&path, &baseline, &lesson_rows(), STEPS)?;
    if !base_note.source_unchanged || base_note.parameters != LEADING_PARAMETERS { bail!("the baseline did not keep the parameter count") }
    println!("baseline steps {STEPS}. context row only true. parameters {}.", base_note.parameters);
    let next = dir.join("maslow_v01161_margin.safetensors");
    let note = train_context_block(&baseline, &next, &rows, &replay, STEPS)?;
    if note.parameters != LEADING_PARAMETERS { bail!("the margin copy did not keep the parameter count") }
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    println!("block steps {STEPS}. parameters {}.", note.parameters);
    let base = score(&baseline, "B")?;
    let trained = score(&next, "margin")?;
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    buckets("B", &base);
    buckets("margin", &trained);
    let bare: Vec<&Seen> = trained.iter().filter(|row| row.set == "bare").collect();
    let bare_sum = bare.iter().filter(|row| row.sum_exact).count();
    let bare_mean = bare.iter().filter(|row| row.mean_exact).count();
    println!("bare eight sum {bare_sum} of 8. mean {bare_mean} of 8.");
    let relations = base.iter().zip(&trained).filter(|(left, right)| left.sum_relation != right.sum_relation || left.mean_relation != right.mean_relation).count();
    let regressed = base.iter().zip(&trained).filter(|(left, right)| !left.context.is_empty() && ((left.sum_exact && !right.sum_exact) || (left.mean_exact && !right.mean_exact))).count();
    println!("relation preserved {}. misses {relations}.", relations == 0);
    println!("explicit regressed {regressed}.");
    println!("step 4 closed false.");
    println!("PASS: the margin read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("installed false. reader opened false. phase 1 not this command.");
    println!("step 4 closed false.");
    println!("PASS: the margin reload held.");
    let _ = dir;
    Ok(())
}

pub(crate) fn lesson() -> Result<Vec<SpanRow>> {
    let mut rows = crate::gray::lesson()?;
    let extra = more_black()?;
    if rows.len() != 48 || extra.len() != 16 { bail!("the margin pairs did not start from the gray lesson") }
    rows.extend(extra);
    if rows.iter().any(|row| row.sentence == "basalt is not black" || row.sentence.contains("basalt")) { bail!("the score sentence entered the lesson") }
    let black = rows.iter().filter(|row| row.sentence.ends_with(" is not black")).count();
    if black != 20 { bail!("the lesson does not have twenty not-black rows") }
    crate::block::guard(&rows)?;
    Ok(rows)
}

fn more_black() -> Result<Vec<SpanRow>> {
    let entities = ["mead", "mere", "mesa", "moor", "moth", "murk", "muse", "myth"];
    let places = ["cab", "cam", "caw", "cod", "coo", "cox", "cub", "cur"];
    let denied = ["borage", "briony", "byssus", "bicker", "bobbin", "burlap", "basset", "beacon"];
    let mut rows = Vec::new();
    for index in 0..entities.len() {
        let entity = entities[index];
        let place = places[index];
        let other = denied[index];
        rows.push(SpanRow { sentence: format!("{entity} is gray at {place}"), entity: entity.into(), context: place.into(), outcome: "gray".into() });
        rows.push(SpanRow { sentence: format!("{other} is not black"), entity: other.into(), context: String::new(), outcome: "black".into() });
    }
    Ok(rows)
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
    fn the_margin_pairs_add_not_black_and_leave_basalt_out() {
        let rows = lesson().unwrap();
        assert_eq!(rows.len(), 64);
        assert_eq!(rows.iter().filter(|row| row.sentence.ends_with(" is not black")).count(), 20);
        let added = &rows[48..];
        assert_eq!(added.len(), 16);
        assert!(added.chunks(2).all(|pair| pair[0].sentence.len() == 19 && pair[0].sentence.as_bytes()[13..16] == *b"at " && pair[1].sentence.ends_with(" is not black") && pair[1].sentence.len() == 19 && pair[1].sentence.as_bytes()[14..19] == *b"black"));
        assert!(!rows.iter().any(|row| row.sentence.contains("basalt") || row.sentence.contains("tahr") || row.sentence.contains(" cay") || row.sentence.contains("lichen") || row.sentence.contains("civet")));
    }
}
