//! v0.10.124. Two arms, same lesson, same steps, same suites.
//! yield: slot loss plus the outcome margin. joint: slot loss plus both margins.
//! A decoded tuple is what can be retained. The fresh suite is not an install gate.

use crate::ablate::{guard_rows, FRESH};
use crate::compiler::{trained_sentences, FieldPoint, LocalModel};
use crate::foundation::{BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::own::{blank, flip, lesson, same, Held, HELD};
use crate::route::{seated, ServeMode, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const STEPS: u32 = 200;

struct Arm {
    name: &'static str,
    operation: bool,
    file: &'static str,
    memory: &'static str,
    trace: &'static str,
}

const YIELD: Arm = Arm { name: "yield", operation: false, file: "maslow_v01124_yield.safetensors", memory: "maslow_v01124_yield.json", trace: "maslow_v01124_yield.txt" };
const JOINT: Arm = Arm { name: "joint", operation: true, file: "maslow_v01124_joint.safetensors", memory: "maslow_v01124_joint.json", trace: "maslow_v01124_joint.txt" };

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let root = dir.join("maslow_v01124_factor");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?);
    std::fs::copy(&checkpoint, &stored)?;
    let before = std::fs::read(&stored)?;
    let locked_before = std::fs::read(&checkpoint)?;
    let already = dir.join(OWN_FILE).is_file();
    let exe = std::env::current_exe()?;
    println!("=== FACTOR v0.10.124 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The locked file is not the trained file.");
    println!("Slot control and the operation arm stay recorded. Fresh is not an install gate.");
    let read = spawn(&exe, &root, "factor-read")?;
    println!("{read}");
    if std::fs::read(&stored)? != before || std::fs::read(&checkpoint)? != locked_before { bail!("the locked reader changed") }
    if !read.contains("yield operation margin false.")
        || !read.contains("yield outcome margin true.")
        || !read.contains("joint operation margin true.")
        || !read.contains("joint outcome margin true.")
        || !read.contains("fresh gate false.")
        || !read.contains("reference rows retained false.")
        || !read.contains("PASS: the factor read held.")
    {
        bail!("factor read did not hold")
    }
    let reload = spawn(&exe, &root, "factor-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the factor reload held.") {
        bail!("factor reload did not hold")
    }
    let yield_ok = read.contains("yield candidate true.") && reload.contains("yield contradiction blocked 8.") && reload.contains("yield verified true.");
    let joint_ok = read.contains("joint candidate true.") && reload.contains("joint contradiction blocked 8.") && reload.contains("joint verified true.");
    if read.contains("yield candidate true.") && !yield_ok { bail!("the yield contradiction test did not pass") }
    if read.contains("joint candidate true.") && !joint_ok { bail!("the joint contradiction test did not pass") }
    let chosen = if joint_ok { Some(&JOINT) } else if yield_ok { Some(&YIELD) } else { None };
    if let Some(arm) = chosen {
        let from = root.join(arm.file);
        if !from.is_file() { bail!("the verified reader was not written") }
        std::fs::copy(&from, dir.join(OWN_FILE))?;
        match seated(dir) {
            Some((path, ServeMode::Own)) if path == dir.join(OWN_FILE) => println!("service file installed {}. installed after contradiction true.", arm.name),
            _ => bail!("the service file was not the reader that passed"),
        }
    } else {
        if !already && dir.join(OWN_FILE).is_file() { let _ = std::fs::remove_file(dir.join(OWN_FILE)); }
        println!("service file installed false.");
    }
    println!("PASS: the factor protocol held. A margin is not a larger model.");
    println!("This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = crate::acquire::find_checkpoint(dir) else { bail!("no local checkpoint") };
    let lesson = lesson()?;
    let trained = trained_sentences().into_iter().collect();
    guard_rows(&lesson, &trained, HELD, "regression")?;
    guard_rows(&lesson, &trained, FRESH, "fresh")?;
    let before = std::fs::read(&path)?;
    println!("parameters {LEADING_PARAMETERS}. train steps {STEPS}. fresh gate false. reference rows retained false.");
    run_arm(dir, &path, &lesson, &YIELD)?;
    run_arm(dir, &path, &lesson, &JOINT)?;
    if std::fs::read(&path)? != before { bail!("the locked file moved") }
    println!("neural proposal admitted 0. promoted false. leading bytes unchanged true.");
    println!("PASS: the factor read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    verify(dir, &YIELD)?;
    verify(dir, &JOINT)?;
    println!("parameters {LEADING_PARAMETERS}.");
    println!("PASS: the factor reload held.");
    Ok(())
}

fn run_arm(dir: &Path, locked: &Path, lesson: &[crate::compiler::SpanRow], arm: &Arm) -> Result<()> {
    let before = std::fs::read(locked)?;
    let dest = dir.join(arm.file);
    let note = if arm.operation {
        crate::compiler::train_joint(locked, &dest, lesson, STEPS)?
    } else {
        crate::compiler::train_yield(locked, &dest, lesson, STEPS)?
    };
    if !note.source_unchanged || note.parameters != LEADING_PARAMETERS || note.steps != STEPS { bail!("the {0} train moved", arm.name) }
    if std::fs::read(locked)? != before { bail!("the {0} train wrote the locked checkpoint", arm.name) }
    let model = LocalModel::open(&dest)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the {0} file changed size", arm.name) }
    println!("{0} slot terms kept true. {0} operation margin {1}. {0} outcome margin true.", arm.name, arm.operation);
    let regression = score(&model, HELD, arm.name, "regression")?;
    let fresh = score(&model, FRESH, arm.name, "fresh")?;
    println!("{0} regression mean full {1} of 8. {0} regression sum full {2} of 8.", arm.name, regression.len_matched.0, regression.len_matched.1);
    println!("{0} fresh mean full {1} of 8. {0} fresh sum full {2} of 8. {0} fresh stored false.", arm.name, fresh.len_matched.0, fresh.len_matched.1);
    let candidate = regression.len_matched.0 == 8 && regression.len_matched.1 == 8 && regression.decoded.len() == 8;
    if !candidate {
        println!("{0} documents applied false. {0} admitted 0. {0} candidate false.", arm.name);
        return Ok(());
    }
    let mut session = Session::blank();
    let mut lines = Vec::new();
    for (sentence, point) in &regression.decoded {
        retain_decoded(&mut session, sentence, point)?;
        lines.push(format!("{}|{}|{}|{}", point.entity, point.context, point.relation, point.outcome));
        println!("{0} retained decoded {1}|{2}|{3}|{4}", arm.name, point.entity, point.context, point.relation, point.outcome);
    }
    session.save(&dir.join(arm.memory))?;
    std::fs::write(dir.join(arm.trace), lines.join("\n"))?;
    println!("{0} documents applied true. {0} admitted 8. {0} candidate true.", arm.name);
    Ok(())
}

struct Scored {
    len_matched: (usize, usize),
    decoded: Vec<(String, FieldPoint)>,
}

fn score(model: &LocalModel, rows: &[Held], arm: &str, suite: &str) -> Result<Scored> {
    let mut mean_full = 0usize;
    let mut sum_full = 0usize;
    let mut decoded = Vec::new();
    for row in rows {
        let ordered = model.point_order(row.sentence)?;
        println!(
            "{arm} `{sentence}` suite {suite} operation sum {a} {aw:.4} {b} {bw:.4} operation mean {c} {cw:.4} {d} {dw:.4} outcome sum {e} {ew:.4} {f} {fw:.4} outcome mean {g} {gw:.4} {h} {hw:.4}",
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
        let mean_exact = same(&ordered.mean.entity, &ordered.mean.context, &ordered.mean.relation, &ordered.mean.outcome, row);
        let sum_exact = same(&ordered.sum.entity, &ordered.sum.context, &ordered.sum.relation, &ordered.sum.outcome, row);
        if mean_exact { mean_full += 1; }
        if sum_exact { sum_full += 1; }
        println!(
            "{arm} `{sentence}` decoded mean {}|{}|{}|{} sum {}|{}|{}|{}",
            blank(&ordered.mean.entity), blank(&ordered.mean.context), blank(&ordered.mean.relation), blank(&ordered.mean.outcome),
            blank(&ordered.sum.entity), blank(&ordered.sum.context), blank(&ordered.sum.relation), blank(&ordered.sum.outcome),
            sentence = row.sentence,
        );
        if suite == "regression" && mean_exact && sum_exact {
            decoded.push((row.sentence.to_string(), ordered.mean));
        }
    }
    Ok(Scored { len_matched: (mean_full, sum_full), decoded })
}

fn retain_decoded(session: &mut Session, sentence: &str, point: &FieldPoint) -> Result<()> {
    let claim = || BoundClaim {
        entity: point.entity.clone(),
        context: point.context.clone(),
        relation: point.relation.clone(),
        outcome: point.outcome.clone(),
    };
    let one = format!("document one\n{sentence}\n");
    let two = format!("document two\n{sentence}\n");
    if session.note_bound(one.as_bytes(), &[claim()]).is_none() { bail!("the first document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) == Some("consistent") { bail!("one witness was enough") }
    if session.note_bound(one.as_bytes(), &[claim()]).is_some() { bail!("a copy counted") }
    if session.note_bound(two.as_bytes(), &[claim()]).is_none() { bail!("the second document did not enter") }
    if session.standing(&point.entity, &point.context, &point.relation, &point.outcome) != Some("consistent") { bail!("two documents did not make the fact consistent") }
    Ok(())
}

fn verify(dir: &Path, arm: &Arm) -> Result<()> {
    let trace = dir.join(arm.trace);
    if !trace.exists() {
        println!("{0} contradiction not reached. {0} verified false.", arm.name);
        return Ok(());
    }
    let mut session = Session::load(&dir.join(arm.memory))?;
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
    println!("{0} contradiction blocked {blocked}. {0} verified true.", arm.name);
    Ok(())
}

fn rank(word: &str) -> &str {
    if word.is_empty() { "none" } else { word }
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
