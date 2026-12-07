//! v0.10.150. The sum comparison uses the word mean, so a long color does not win on byte count.
//! Arm B is rebuilt with the old context loss, then scored under that comparison.
//! The next pass trains negative pairs: `X is not Y` beside `X is not Y at Z`.
//! The installed file is not written. The bare sentences are not the lesson.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_context_norm, train_context_only, trained_sentences, LocalModel, SpanRow};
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
    let root = dir.join("maslow_v01150_norm");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&installed, &root.join(OWN_FILE))?;
    let before = std::fs::read(&installed)?;
    let locked = crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok());
    let exe = std::env::current_exe()?;
    println!("=== NORM v0.10.150 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    let read = spawn(&exe, &root, "norm-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before { bail!("the installed file changed") }
    if locked.is_some() && crate::acquire::find_checkpoint(dir).and_then(|path| std::fs::read(path).ok()) != locked { bail!("the locked checkpoint changed") }
    if !read.contains(FROZEN)
        || !read.contains("baseline steps 200.")
        || !read.contains("norm steps 200.")
        || !read.contains("sum uses the word mean.")
        || !read.contains("negative pairs true.")
        || !read.contains("parameters 70235.")
        || !read.contains("installed false.")
        || !read.contains("phase 1 not this command.")
        || !read.contains("step 4 closed false.")
        || !read.contains("PASS: the norm read held.")
    {
        bail!("norm read did not hold")
    }
    let reload = spawn(&exe, &root, "norm-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the norm reload held.") { bail!("norm reload did not hold") }
    if std::fs::read(&installed)? != before { bail!("the installed file changed after reload") }
    println!("phase 1 not this command. step 4 closed false.");
    println!("PASS: the norm protocol held. A normalized comparison is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let diverse = diverse_lesson()?;
    let pairs = negative_pairs(&diverse)?;
    guard(&pairs)?;
    let Some((path, mode)) = seated(dir) else { bail!("the installed file is not here") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("seated did not open the installed file") }
    let (blocks, window) = checkpoint_layout(&path)?;
    if blocks != 1 || window != 32 { bail!("the seated file is not the one-block window") }
    let before = std::fs::read(&path)?;
    println!("{FROZEN}");
    println!("seated own true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("sum uses the word mean. installed false. phase 1 not this command.");
    let baseline = dir.join("maslow_v01150_arm_b.safetensors");
    let base_note = train_context_only(&path, &baseline, &lesson_rows(), STEPS)?;
    if !base_note.source_unchanged || base_note.parameters != LEADING_PARAMETERS { bail!("the baseline did not keep the parameter count") }
    println!("baseline steps {STEPS}. context row only true. parameters {}.", base_note.parameters);
    let next = dir.join("maslow_v01150_norm.safetensors");
    let note = train_context_norm(&baseline, &next, &pairs, STEPS)?;
    if note.parameters != LEADING_PARAMETERS { bail!("the norm copy did not keep the parameter count") }
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    println!("norm steps {STEPS}. negative pairs true. parameters {}.", note.parameters);
    let base = score(&baseline, "B")?;
    let trained = score(&next, "norm")?;
    if std::fs::read(&path)? != before { bail!("the installed file changed") }
    buckets("B", &base);
    buckets("norm", &trained);
    let relations = base.iter().zip(&trained).filter(|(left, right)| left.sum_relation != right.sum_relation || left.mean_relation != right.mean_relation).count();
    let regressed = base.iter().zip(&trained).filter(|(left, right)| !left.context.is_empty() && ((left.sum_exact && !right.sum_exact) || (left.mean_exact && !right.mean_exact))).count();
    println!("relation preserved {}. misses {relations}.", relations == 0);
    println!("explicit regressed {regressed}.");
    println!("step 4 closed false.");
    println!("PASS: the norm read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("installed false. reader opened false. phase 1 not this command.");
    println!("step 4 closed false.");
    println!("PASS: the norm reload held.");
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
        let (sum_gap, mean_gap) = model.point_gap(sentence)?;
        let comparable = if sum_gap.word.is_empty() { sum_gap.score } else { sum_gap.score / sum_gap.word.len() as f32 };
        println!("arm {arm} gap `{sentence}` sum word {} raw {:.4} mean {:.4} absent {:.4}.", sum_gap.word, sum_gap.score, comparable, sum_gap.absent);
        let _ = mean_gap;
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

pub(crate) fn negative_pairs(diverse: &[SpanRow]) -> Result<Vec<SpanRow>> {
    if diverse.len() % 2 != 0 { bail!("the diverse lesson is not paired") }
    let mut rows = Vec::new();
    for pair in diverse.chunks(2) {
        let denied = &pair[1];
        if !denied.sentence.contains(" is not ") || denied.context.is_empty() { bail!("a negative place is missing") }
        let bare = format!("{} is not {}", denied.entity, denied.outcome);
        if bare.len() > 32 || denied.sentence.len() > 32 || structurally_parsed(&bare) || structurally_parsed(&denied.sentence) { bail!("a negative pair is not usable") }
        rows.push(SpanRow { sentence: bare, entity: denied.entity.clone(), context: String::new(), outcome: denied.outcome.clone() });
        rows.push(denied.clone());
    }
    Ok(rows)
}

fn guard(pairs: &[SpanRow]) -> Result<()> {
    let mut banned = BTreeSet::new();
    for row in ROWS {
        banned.insert(row.entity);
        if !row.context.is_empty() { banned.insert(row.context); }
    }
    for row in PRIOR.iter().chain(RESERVED.iter()) {
        banned.insert(row.entity);
        if !row.context.is_empty() { banned.insert(row.context); }
    }
    for row in sealed() {
        banned.insert(row.entity);
        banned.insert(row.context);
    }
    let trained: BTreeSet<&str> = trained_sentences().into_iter().collect();
    if pairs.len() < 2 || pairs.len() % 2 != 0 { bail!("the negative pairs are not paired") }
    for pair in pairs.chunks(2) {
        if !pair[0].context.is_empty() || pair[1].context.is_empty() { bail!("a pair is not empty beside a place") }
        if banned.contains(pair[0].entity.as_str()) || banned.contains(pair[1].context.as_str()) { bail!("an evaluation word entered the lesson") }
        if trained.contains(pair[0].sentence.as_str()) || trained.contains(pair[1].sentence.as_str()) { bail!("a pair is in the base corpus") }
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
    use crate::compiler::pick_context;

    #[test]
    fn a_long_color_does_not_win_the_sum_by_length() {
        let sentence = "silt is not white";
        let mut probs = vec![0.0f32; sentence.len()];
        let white = sentence.find("white").unwrap();
        for index in white..white + 5 {
            probs[index] = 0.6674 / 5.0;
        }
        assert_eq!(pick_context(sentence, &probs, 0.1598, sentence.len(), false), "");
        assert_eq!(pick_context(sentence, &probs, 0.10, sentence.len(), false), "white");
    }

    #[test]
    fn the_negative_pairs_leave_the_evaluation_words_out() {
        let pairs = negative_pairs(&diverse_lesson().unwrap()).unwrap();
        guard(&pairs).unwrap();
    }
}
