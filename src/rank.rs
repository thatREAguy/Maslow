//! v0.10.152. On a negative sentence with no place, the absent logit must clear
//! the highest other word logit by a margin of 1. A sentence with `at` does not
//! get that term. Longer subjects are mixed into the negative pairs. The decoder
//! does not look for `at`. The installed file is not written.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_context_only, train_context_rank, trained_sentences, LocalModel, SpanRow};
use crate::foundation::{structurally_parsed, LEADING_PARAMETERS, LEADING_READER};
use crate::norm::negative_pairs;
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

const LONGER: &[(&str, &str)] = &[
    ("brine", "balk"),
    ("cider", "dene"),
    ("grout", "foss"),
    ("jute", "keld"),
    ("knurl", "kyle"),
    ("loden", "rath"),
    ("millet", "rean"),
    ("nubbin", "vlei"),
    ("pumice", "coed"),
    ("quartz", "howe"),
    ("radish", "howf"),
    ("turnip", "yair"),
];

const COLORS: [&str; 8] = ["blue", "green", "white", "black", "yellow", "gray", "dark", "orange"];
const STEPS: u32 = 200;
const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let root = dir.join("maslow_v01152_rank");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&installed, &root.join(OWN_FILE))?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== RANK v0.10.152 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    let read = spawn(&exe, &root, "rank-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("baseline steps 200.")
        || !read.contains("rank steps 200.")
        || !read.contains("rank margin 1.")
        || !read.contains("empty rows only.")
        || !read.contains("longer subjects true.")
        || !read.contains("parameters 70235.")
        || !read.contains("installed false.")
        || !read.contains("phase 1 not this command.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the rank read held.")
    {
        bail!("rank read did not hold")
    }
    let reload = spawn(&exe, &root, "rank-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the rank reload held.") { bail!("rank reload did not hold") }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("phase 1 not this command. step 4 closed false.");
    println!("PASS: the rank protocol held. A margin is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let rows = rank_rows()?;
    guard(&rows)?;
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let (blocks, window) = checkpoint_layout(&path)?;
    if blocks != 1 || window != 32 { bail!("the seated file is not the one-block window") }
    let before = std::fs::read(&path)?;
    println!("{FROZEN}");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("rank margin 1. empty rows only. installed false. phase 1 not this command.");
    let baseline = dir.join("maslow_v01152_arm_b.safetensors");
    let base_note = train_context_only(&path, &baseline, &lesson_rows(), STEPS)?;
    if !base_note.source_unchanged || base_note.parameters != LEADING_PARAMETERS { bail!("the baseline did not keep the parameter count") }
    println!("baseline steps {STEPS}. context row only true. parameters {}.", base_note.parameters);
    let next = dir.join("maslow_v01152_rank.safetensors");
    let note = train_context_rank(&baseline, &next, &rows, STEPS)?;
    if note.parameters != LEADING_PARAMETERS { bail!("the rank copy did not keep the parameter count") }
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    println!("rank steps {STEPS}. longer subjects true. parameters {}.", note.parameters);
    let base = score(&baseline, "B")?;
    let trained = score(&next, "rank")?;
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    buckets("B", &base);
    buckets("rank", &trained);
    let relations = base.iter().zip(&trained).filter(|(left, right)| left.sum_relation != right.sum_relation || left.mean_relation != right.mean_relation).count();
    let regressed = base.iter().zip(&trained).filter(|(left, right)| !left.context.is_empty() && ((left.sum_exact && !right.sum_exact) || (left.mean_exact && !right.mean_exact))).count();
    println!("relation preserved {}. misses {relations}.", relations == 0);
    println!("explicit regressed {regressed}.");
    println!("step 4 closed false.");
    println!("PASS: the rank read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("installed false. reader opened false. phase 1 not this command.");
    println!("step 4 closed false.");
    println!("PASS: the rank reload held.");
    let _ = dir;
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

pub(crate) fn rank_rows() -> Result<Vec<SpanRow>> {
    let base = negative_pairs(&diverse_lesson()?)?;
    let extra = longer_pairs()?;
    let mut rows = Vec::with_capacity(base.len() + extra.len());
    let mut extra_at = 0usize;
    for (index, pair) in base.chunks(2).enumerate() {
        rows.extend_from_slice(pair);
        if index % 8 == 7 && extra_at + 1 < extra.len() {
            rows.push(extra[extra_at].clone());
            rows.push(extra[extra_at + 1].clone());
            extra_at += 2;
        }
    }
    rows.extend(extra.into_iter().skip(extra_at));
    Ok(rows)
}

fn longer_pairs() -> Result<Vec<SpanRow>> {
    let mut rows = Vec::new();
    for (entity, place) in LONGER {
        for color in COLORS {
            let bare = format!("{entity} is not {color}");
            let placed = format!("{entity} is not {color} at {place}");
            if bare.len() > 32 || placed.len() > 32 { bail!("a longer subject does not fit") }
            rows.push(SpanRow { sentence: bare, entity: (*entity).into(), context: String::new(), outcome: color.into() });
            rows.push(SpanRow { sentence: placed, entity: (*entity).into(), context: (*place).into(), outcome: color.into() });
        }
    }
    Ok(rows)
}

fn guard(rows: &[SpanRow]) -> Result<()> {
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
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    let mut initials = BTreeSet::new();
    let mut long = 0usize;
    for (entity, place) in LONGER {
        if banned.contains(*entity) || banned.contains(*place) { bail!("a longer subject is already reserved") }
        if entity.len() >= 6 { long += 1; }
        initials.insert(entity.as_bytes()[0]);
    }
    if long < 4 || initials.len() < 8 { bail!("the longer subjects are not diverse") }
    if rows.iter().any(|row| row.sentence.contains("coypu") || row.sentence.contains("basalt") || row.sentence.contains("lichen") || row.sentence.contains("civet")) {
        bail!("an evaluation sentence entered the lesson");
    }
    for row in rows {
        if row.sentence.len() > 32 || structurally_parsed(&row.sentence) || trained.contains(row.sentence.as_str()) { bail!("a rank sentence is already readable") }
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
    use super::*;

    #[test]
    fn the_rank_lesson_keeps_coypu_out_and_varies_the_subject() {
        let rows = rank_rows().unwrap();
        guard(&rows).unwrap();
        assert!(rows.iter().any(|row| row.entity == "millet" && row.context.is_empty() && row.outcome == "black"));
        assert!(rows.iter().any(|row| row.entity == "quartz" && row.context == "howe"));
    }
}
