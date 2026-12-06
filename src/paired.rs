//! v0.10.125. Same slot loss. No margin is added.
//! Seed 0 is the current lesson for both arms. Later seeds keep each pair together
//! only in the paired arm. The reserved suite is the acquisition gate.

use crate::ablate::{guard_rows, FRESH};
use crate::compiler::{exposure_counts, trained_sentences, FieldPoint, LocalModel, SpanRow};
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{blank, flip, lesson, same, Held, HELD};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const STEPS: u32 = 200;
const SEEDS: [u64; 3] = [0, 1, 2];
const ARMS: [&str; 2] = ["paired", "existing"];

pub(crate) const RESERVED: &[Held] = &[
    Held { sentence: "pike is gray at bay", entity: "pike", context: "bay", relation: "is", outcome: "gray" },
    Held { sentence: "wisp is green at gap", entity: "wisp", context: "gap", relation: "is", outcome: "green" },
    Held { sentence: "clam is white at lea", entity: "clam", context: "lea", relation: "is", outcome: "white" },
    Held { sentence: "buck is dark at rim", entity: "buck", context: "rim", relation: "is", outcome: "dark" },
    Held { sentence: "fawn is not blue at cwm", entity: "fawn", context: "cwm", relation: "is not", outcome: "blue" },
    Held { sentence: "mole is not black at voe", entity: "mole", context: "voe", relation: "is not", outcome: "black" },
    Held { sentence: "grub is not yellow at naze", entity: "grub", context: "naze", relation: "is not", outcome: "yellow" },
    Held { sentence: "tern is not green at cay", entity: "tern", context: "cay", relation: "is not", outcome: "green" },
];

pub(crate) const ILLUSTRATIVE: &[&str] = &["granite", "silver", "dawn", "moss", "amber", "dusk"];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01125_paired");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let already = dir.join(OWN_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== PAIRED v0.10.125 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("No margin is added. The reserved suite is the gate. The fresh suite is not reused.");
    let read = spawn(&exe, &root, "paired-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("loss slot true.") || !read.contains("margin added false.") || !read.contains("blocks 1.") || !read.contains("window 32.") || !read.contains("parameters 70235.") || !read.contains("reference rows retained false.") || !read.contains("PASS: the paired read held.") {
        bail!("paired read did not hold")
    }
    let reload = spawn(&exe, &root, "paired-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the paired reload held.") { bail!("paired reload did not hold") }
    let mut chosen: Option<(String, u64)> = None;
    for arm in ARMS {
        for seed in SEEDS {
            let mark = format!("{arm} seed {seed}");
            let named = read.contains(&format!("{mark} candidate true."));
            let verified = reload.contains(&format!("{mark} contradiction blocked 8.")) && reload.contains(&format!("{mark} verified true.")) && reload.contains(&format!("{mark} reconstruction forwards 0."));
            if named && !verified { bail!("the {mark} contradiction test did not pass") }
            if named && verified && chosen.is_none() { chosen = Some((arm.to_string(), seed)); }
        }
    }
    if let Some((arm, seed)) = chosen {
        let from = root.join(weight_name(&arm, seed));
        if !from.is_file() { bail!("the verified reader was not written") }
        std::fs::copy(&from, dir.join(OWN_FILE))?;
        match seated(dir) {
            Some((path, ServeMode::Own)) if path == dir.join(OWN_FILE) => {}
            _ => bail!("the service file was not the reader that passed"),
        }
        if !identity(dir, &root.join(trace_name(&arm, seed)))? {
            let _ = std::fs::remove_file(dir.join(OWN_FILE));
            bail!("the service path did not match the decoded trace");
        }
        println!("service file installed {arm} seed {seed}. installed after contradiction true. service identity true.");
    } else {
        if !already && dir.join(OWN_FILE).is_file() { let _ = std::fs::remove_file(dir.join(OWN_FILE)); }
        println!("service file installed false.");
    }
    println!("PASS: the paired protocol held. A curriculum is not a larger model.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let base = lesson()?;
    let trained = trained_sentences().into_iter().collect();
    guard_rows(&base, &trained, HELD, "regression")?;
    guard_rows(&base, &trained, RESERVED, "reserved")?;
    for row in RESERVED {
        if FRESH.iter().any(|fresh| fresh.sentence == row.sentence || fresh.entity == row.entity || fresh.context == row.context) { bail!("the reserved suite touches the previous fresh suite") }
        if ILLUSTRATIVE.iter().any(|word| row.sentence.split_whitespace().any(|item| item == *word)) { bail!("an illustrative word was used as a test") }
    }
    let before = std::fs::read(&path)?;
    println!("loss slot true. margin added false. blocks 1. window 32. parameters {LEADING_PARAMETERS}. train steps {STEPS}.");
    println!("seeds 3. reference rows retained false. fresh suite reused false.");
    for seed in SEEDS {
        let existing = order_rows(&base, seed, false)?;
        let paired = order_rows(&base, seed, true)?;
        let (existing_pos, existing_neg) = exposure_counts(&existing, STEPS);
        let (paired_pos, paired_neg) = exposure_counts(&paired, STEPS);
        println!("existing seed {seed} pairs intact {}. positive {existing_pos}. negative {existing_neg}.", pairs_intact(&existing));
        println!("paired seed {seed} pairs intact {}. positive {paired_pos}. negative {paired_neg}.", pairs_intact(&paired));
        if paired_pos != paired_neg || existing_pos != existing_neg || existing_pos + existing_neg != (STEPS as usize) * 8 { bail!("the exposure count moved") }
        run_arm(dir, &path, &existing, "existing", seed)?;
        run_arm(dir, &path, &paired, "paired", seed)?;
    }
    if std::fs::read(&path)? != before { bail!("the locked file moved") }
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the paired read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    for arm in ARMS { for seed in SEEDS { verify(dir, arm, seed)?; } }
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the paired reload held.");
    Ok(())
}

fn run_arm(dir: &Path, locked: &Path, rows: &[SpanRow], arm: &str, seed: u64) -> Result<()> {
    let before = std::fs::read(locked)?;
    let dest = dir.join(weight_name(arm, seed));
    let note = crate::compiler::train_slot(locked, &dest, rows, STEPS)?;
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS || note.window != 32 { bail!("the {arm} seed {seed} train moved") }
    if std::fs::read(locked)? != before { bail!("the {arm} seed {seed} train wrote the locked checkpoint") }
    let model = LocalModel::open(&dest)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the {arm} file changed size") }
    println!("{arm} seed {seed} initialized from the locked file true.");
    let reserved = score(&model, RESERVED, arm, seed, "reserved")?;
    let regression = score(&model, HELD, arm, seed, "regression")?;
    println!("{arm} seed {seed} reserved mean {} of 8. reserved sum {} of 8. reserved affirmative {} of 4. reserved negative {} of 4.", reserved.full.0, reserved.full.1, reserved.positive, reserved.negative);
    println!("{arm} seed {seed} regression mean {} of 8. regression sum {} of 8. regression affirmative {} of 4. regression negative {} of 4.", regression.full.0, regression.full.1, regression.positive, regression.negative);
    if reserved.full.0 != 8 || reserved.full.1 != 8 || reserved.decoded.len() != 8 {
        println!("{arm} seed {seed} documents applied false. admitted 0. {arm} seed {seed} candidate false.");
        return Ok(());
    }
    let mut session = Session::blank();
    let mut lines = Vec::new();
    for (sentence, point) in &reserved.decoded {
        retain_decoded(&mut session, sentence, point)?;
        lines.push(format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome));
        println!("{arm} seed {seed} retained decoded {}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome);
    }
    session.save(&dir.join(memory_name(arm, seed)))?;
    std::fs::write(dir.join(trace_name(arm, seed)), lines.join("\n"))?;
    println!("{arm} seed {seed} documents applied true. admitted 8. {arm} seed {seed} candidate true.");
    Ok(())
}

struct Scored { full: (usize, usize), positive: usize, negative: usize, decoded: Vec<(String, FieldPoint)> }

fn score(model: &LocalModel, rows: &[Held], arm: &str, seed: u64, suite: &str) -> Result<Scored> {
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    let mut positive = 0usize;
    let mut negative = 0usize;
    let mut decoded = Vec::new();
    for row in rows {
        let ordered = model.point_order(row.sentence)?;
        let mean_exact = same(&ordered.mean.entity, &ordered.mean.context, &ordered.mean.relation, &ordered.mean.outcome, row);
        let sum_exact = same(&ordered.sum.entity, &ordered.sum.context, &ordered.sum.relation, &ordered.sum.outcome, row);
        if mean_exact { mean_full += 1; }
        if sum_exact { sum_full += 1; }
        if mean_exact && sum_exact && row.relation == "is" { positive += 1; }
        if mean_exact && sum_exact && row.relation == "is not" { negative += 1; }
        println!(
            "{arm} seed {seed} `{sentence}` suite {suite} operation sum {a} {aw:.4} {b} {bw:.4} operation mean {c} {cw:.4} {d} {dw:.4} outcome sum {e} {ew:.4} {f} {fw:.4} outcome mean {g} {gw:.4} {h} {hw:.4} decoded mean {}|{}|{}|{} sum {}|{}|{}|{}",
            blank(&ordered.mean.entity), blank(&ordered.mean.context), blank(&ordered.mean.relation), blank(&ordered.mean.outcome),
            blank(&ordered.sum.entity), blank(&ordered.sum.context), blank(&ordered.sum.relation), blank(&ordered.sum.outcome),
            sentence = row.sentence,
            a = rank(&ordered.operation_sum.winner), aw = ordered.operation_sum.winner_score,
            b = rank(&ordered.operation_sum.runner), bw = ordered.operation_sum.runner_score,
            c = rank(&ordered.operation_mean.winner), cw = ordered.operation_mean.winner_score,
            d = rank(&ordered.operation_mean.runner), dw = ordered.operation_mean.runner_score,
            e = rank(&ordered.outcome_sum.winner), ew = ordered.outcome_sum.winner_score,
            f = rank(&ordered.outcome_sum.runner), fw = ordered.outcome_sum.runner_score,
            g = rank(&ordered.outcome_mean.winner), gw = ordered.outcome_mean.winner_score,
            h = rank(&ordered.outcome_mean.runner), hw = ordered.outcome_mean.runner_score,
        );
        if suite == "reserved" && mean_exact && sum_exact { decoded.push((row.sentence.to_string(), ordered.mean)); }
    }
    Ok(Scored { full: (mean_full, sum_full), positive, negative, decoded })
}

fn verify(dir: &Path, arm: &str, seed: u64) -> Result<()> {
    let mark = format!("{arm} seed {seed}");
    let trace = dir.join(trace_name(arm, seed));
    if !trace.exists() { println!("{mark} contradiction not reached. {mark} verified false."); return Ok(()); }
    let mut session = Session::load(&dir.join(memory_name(arm, seed)))?;
    let mut blocked = 0usize;
    for line in std::fs::read_to_string(&trace)?.lines() {
        let mut parts = line.split('|');
        let entity = parts.next().unwrap_or("");
        let context = parts.next().unwrap_or("");
        let relation = parts.next().unwrap_or("");
        let outcome = parts.next().unwrap_or("");
        if entity.is_empty() { continue; }
        if session.standing(entity, context, relation, outcome) != Some("consistent") { bail!("a decoded fact was not consistent") }
        let against = BoundClaim { entity: entity.into(), context: context.into(), relation: flip(relation).into(), outcome: outcome.into() };
        let bytes = format!("document three\n{entity}|{context}|{}|{outcome}\n", flip(relation));
        if session.note_bound(bytes.as_bytes(), &[against]).is_none() { bail!("the contradicting document did not enter") }
        if session.standing(entity, context, relation, outcome) == Some("consistent") { bail!("one contradiction did not block the decoded fact") }
        blocked += 1;
    }
    if blocked != 8 { bail!("the decoded trace did not block eight facts") }
    println!("{mark} contradiction blocked {blocked}. {mark} verified true. {mark} reconstruction forwards 0.");
    Ok(())
}

fn identity(dir: &Path, trace: &Path) -> Result<bool> {
    let Some((path, ServeMode::Own)) = seated(dir) else { return Ok(false) };
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { return Ok(false) }
    for line in std::fs::read_to_string(trace)?.lines() {
        let mut parts = line.split('|');
        let entity = parts.next().unwrap_or("");
        let context = parts.next().unwrap_or("");
        let relation = parts.next().unwrap_or("");
        let outcome = parts.next().unwrap_or("");
        let Some(row) = RESERVED.iter().find(|row| row.entity == entity && row.context == context && row.relation == relation && row.outcome == outcome) else { return Ok(false) };
        let ordered = model.point_order(row.sentence)?;
        if ordered.mean.entity != entity || ordered.mean.context != context || ordered.mean.relation != relation || ordered.mean.outcome != outcome { return Ok(false) }
        if ordered.sum.entity != entity || ordered.sum.context != context || ordered.sum.relation != relation || ordered.sum.outcome != outcome { return Ok(false) }
    }
    Ok(true)
}

fn retain_decoded(session: &mut Session, sentence: &str, point: &FieldPoint) -> Result<()> {
    let claim = || BoundClaim { entity: point.entity.clone(), context: point.context.clone(), relation: point.relation.clone(), outcome: point.outcome.clone() };
    let one = format!("document one\n{sentence}\n");
    let two = format!("document two\n{sentence}\n");
    if session.note_bound(one.as_bytes(), &[claim()]).is_none() { bail!("the first document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) == Some("consistent") { bail!("one witness was enough") }
    if session.note_bound(one.as_bytes(), &[claim()]).is_some() { bail!("a copy counted") }
    if session.note_bound(two.as_bytes(), &[claim()]).is_none() { bail!("the second document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) != Some("consistent") { bail!("two documents did not make the fact consistent") }
    Ok(())
}

pub(crate) fn order_rows(rows: &[SpanRow], seed: u64, paired: bool) -> Result<Vec<SpanRow>> {
    if !paired {
        let mut rows = rows.to_vec();
        shuffle(&mut rows, seed);
        if seed != 0 {
            let extra = (STEPS as usize) * 8 % rows.len();
            equalize_prefix(&mut rows, extra);
        }
        return Ok(rows);
    }
    let mut pairs = pair_rows(rows)?;
    shuffle(&mut pairs, seed);
    let mut flat = Vec::with_capacity(rows.len());
    for (positive, negative) in pairs { flat.push(positive); flat.push(negative); }
    Ok(flat)
}

fn equalize_prefix(rows: &mut [SpanRow], prefix: usize) {
    if prefix == 0 || prefix > rows.len() { return; }
    let want = prefix / 2;
    let positive = |row: &SpanRow| !row.sentence.contains(" is not ");
    for _ in 0..prefix {
        let have = rows[..prefix].iter().filter(|row| positive(row)).count();
        if have == want { return; }
        if have > want {
            let out = rows[..prefix].iter().position(|row| positive(row)).expect("positive");
            let into = rows[prefix..].iter().position(|row| !positive(row)).expect("negative") + prefix;
            rows.swap(out, into);
        } else {
            let out = rows[..prefix].iter().position(|row| !positive(row)).expect("negative");
            let into = rows[prefix..].iter().position(|row| positive(row)).expect("positive") + prefix;
            rows.swap(out, into);
        }
    }
}

fn pair_rows(rows: &[SpanRow]) -> Result<Vec<(SpanRow, SpanRow)>> {
    if rows.len() % 2 != 0 { bail!("the lesson does not pair") }
    let mut pairs = Vec::with_capacity(rows.len() / 2);
    for chunk in rows.chunks(2) {
        let positive = &chunk[0];
        let negative = &chunk[1];
        if negative.sentence != positive.sentence.replacen(" is ", " is not ", 1) { bail!("a pair changed more than polarity") }
        if positive.entity != negative.entity || positive.context != negative.context || positive.outcome != negative.outcome { bail!("a pair changed a role") }
        pairs.push((positive.clone(), negative.clone()));
    }
    Ok(pairs)
}

pub(crate) fn pairs_intact(rows: &[SpanRow]) -> bool {
    !rows.is_empty() && rows.len() % 2 == 0 && rows.chunks(2).all(|chunk| chunk[1].sentence == chunk[0].sentence.replacen(" is ", " is not ", 1))
}

fn shuffle<T>(items: &mut [T], seed: u64) {
    if seed == 0 || items.len() < 2 { return; }
    let mut state = seed;
    for index in (1..items.len()).rev() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        items.swap(index, (state >> 33) as usize % (index + 1));
    }
}

fn weight_name(arm: &str, seed: u64) -> String { format!("maslow_v01125_{arm}_{seed}.safetensors") }
fn memory_name(arm: &str, seed: u64) -> String { format!("maslow_v01125_{arm}_{seed}.json") }
fn trace_name(arm: &str, seed: u64) -> String { format!("maslow_v01125_{arm}_{seed}.txt") }
fn rank(word: &str) -> &str { if word.is_empty() { "none" } else { word } }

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
    fn seed_zero_matches_and_the_reserved_suite_is_new() {
        let base = lesson().expect("lesson");
        let existing = order_rows(&base, 0, false).expect("existing");
        let paired = order_rows(&base, 0, true).expect("paired");
        assert!(existing.iter().zip(paired.iter()).all(|(left, right)| left.sentence == right.sentence));
        assert!(pairs_intact(&paired));
        let (positive, negative) = exposure_counts(&paired, STEPS);
        assert_eq!(positive, negative);
        let broken = order_rows(&base, 1, false).expect("broken");
        assert!(!pairs_intact(&broken));
        let (broken_pos, broken_neg) = exposure_counts(&broken, STEPS);
        assert_eq!(broken_pos, broken_neg);
        assert!(pairs_intact(&order_rows(&base, 1, true).expect("kept")));
        let trained = std::collections::BTreeSet::new();
        guard_rows(&base, &trained, RESERVED, "reserved").expect("reserved");
        for row in RESERVED {
            assert!(FRESH.iter().all(|fresh| fresh.entity != row.entity && fresh.context != row.context));
            assert!(HELD.iter().all(|held| held.entity != row.entity && held.context != row.context));
            assert!(ILLUSTRATIVE.iter().all(|word| !row.sentence.split_whitespace().any(|item| item == *word)));
            assert!(base.iter().all(|item| item.sentence != row.sentence));
        }
    }
}
