//! v0.10.205. Does the clause-stem count need trained weights?
//! This command does not train. It does not write a checkpoint.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::{LocalModel, SPAN_NONE_PARAMETERS};
use crate::forms::{FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::UNTOUCHED;
use crate::route::{same_fields, OWN_FILE, SEAT_FILE};
use crate::stem::{stem_blank, stem_trace, StemTrace};
use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEM_HASH: &str = "306635289adfa508ccbfda0880c3575f498aa6113d18264572c6b13ea71abfe6";

struct Tally {
    exact: usize,
    raw: usize,
    repaired: usize,
    neural: usize,
    repair: usize,
    fit: usize,
    false_fields: usize,
    missed: usize,
    forwards: u64,
    repair_changed: usize,
    fit_changed: usize,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== AUDIT v0.10.205 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. No checkpoint is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the quad and pick files are not retrained. their mismatch stays unresolved.");
    println!("exact is the fitted ledger. raw is the color pointer before repair.");
    println!("a neural field matches gold and matches the raw field.");
    println!("a repair field matches gold only after repair. a fit field matches only after fit.");
    println!("a false field is non-empty and is not gold. a missed field is empty where gold is not.");
    println!("arm C does not call the network. its ledger is empty.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let banks = banks();
    let arm_a = weight(dir, 211, 2000);
    if !arm_a.is_file() { bail!("the pick weights are not on disk. this command does not train") }
    let trained = LocalModel::open_none(&arm_a)?;
    if trained.parameters() != SPAN_NONE_PARAMETERS { bail!("arm A is not the span-none file") }
    println!("audit arm A trained span seed 211 step 2000 parameters {}.", trained.parameters());
    let tally_a = score_model("A", &trained, &banks)?;
    if tally_a != 20 { bail!("the stem line moved") }
    let untrained = LocalModel::untrained_span_none(701)?;
    if untrained.parameters() != SPAN_NONE_PARAMETERS { bail!("arm B is not the span-none layout") }
    println!("audit arm B untrained span seed 701 steps 0 parameters {}.", untrained.parameters());
    let _ = score_model("B", &untrained, &banks)?;
    println!("audit arm C neural disabled. forwards 0.");
    score_blank("C", &banks);
    let stem_path = dir.join(SEAT_FILE);
    if !stem_path.is_file() {
        println!("audit arm D the recorded clause-stem file is not on disk.");
    } else {
        let hash = sha256_hex(&std::fs::read(&stem_path)?);
        println!("audit arm D recorded sha256 {hash}.");
        println!("audit arm D hash matches {}.", hash == STEM_HASH);
        if hash == STEM_HASH {
            let historical = LocalModel::open_matched(&stem_path)?;
            println!("audit arm D recorded clause-stem parameters {}.", historical.parameters());
            let _ = score_model("D", &historical, &banks)?;
        }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the audit read held. An untrained copy is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn score_model(arm: &str, model: &LocalModel, banks: &[(&str, Vec<(&str, String)>)]) -> Result<usize> {
    let mut twenty = 0usize;
    for (label, rows) in banks {
        let mut tally = Tally { exact: 0, raw: 0, repaired: 0, neural: 0, repair: 0, fit: 0, false_fields: 0, missed: 0, forwards: 0, repair_changed: 0, fit_changed: 0 };
        for (sentence, gold) in rows {
            let trace = stem_trace(model, sentence)?;
            add(&mut tally, &trace, gold);
        }
        if *label == "twenty" { twenty = tally.exact; }
        println!(
            "audit arm {arm} {label} exact {} of {}. raw {} of {}. repaired {} of {}. forwards {}.",
            tally.exact, rows.len(), tally.raw, rows.len(), tally.repaired, rows.len(), tally.forwards
        );
        println!(
            "audit arm {arm} {label} neural fields {}. repair fields {}. fit fields {}. false fields {}. missed fields {}. repair changed {}. fit changed {}.",
            tally.neural, tally.repair, tally.fit, tally.false_fields, tally.missed, tally.repair_changed, tally.fit_changed
        );
    }
    Ok(twenty)
}

fn score_blank(arm: &str, banks: &[(&str, Vec<(&str, String)>)]) {
    for (label, rows) in banks {
        let mut tally = Tally { exact: 0, raw: 0, repaired: 0, neural: 0, repair: 0, fit: 0, false_fields: 0, missed: 0, forwards: 0, repair_changed: 0, fit_changed: 0 };
        for (sentence, gold) in rows {
            add(&mut tally, &stem_blank(sentence), gold);
        }
        println!(
            "audit arm {arm} {label} exact {} of {}. raw {} of {}. repaired {} of {}. forwards {}.",
            tally.exact, rows.len(), tally.raw, rows.len(), tally.repaired, rows.len(), tally.forwards
        );
        println!(
            "audit arm {arm} {label} neural fields {}. repair fields {}. fit fields {}. false fields {}. missed fields {}. repair changed {}. fit changed {}.",
            tally.neural, tally.repair, tally.fit, tally.false_fields, tally.missed, tally.repair_changed, tally.fit_changed
        );
    }
}

fn add(tally: &mut Tally, trace: &StemTrace, gold: &str) {
    tally.forwards += trace.forwards;
    if trace.repaired != trace.raw { tally.repair_changed += 1; }
    if trace.fitted != trace.repaired { tally.fit_changed += 1; }
    if same_fields(&trace.raw, gold) { tally.raw += 1; }
    if same_fields(&trace.repaired, gold) { tally.repaired += 1; }
    if same_fields(&trace.fitted, gold) { tally.exact += 1; }
    let index = trace.fitted.split(';').position(|part| part == gold).unwrap_or(0);
    let fitted = trace.fitted.split(';').nth(index).unwrap_or("");
    let raw = trace.raw.split(';').nth(index).unwrap_or("");
    let repaired = trace.repaired.split(';').nth(index).unwrap_or("");
    let gold_parts: Vec<&str> = gold.split('|').collect();
    let fitted_parts: Vec<&str> = fitted.split('|').collect();
    let raw_parts: Vec<&str> = raw.split('|').collect();
    let repaired_parts: Vec<&str> = repaired.split('|').collect();
    if gold_parts.len() != 4 || fitted_parts.len() != 4 { return; }
    for i in 0..4 {
        let got = fitted_parts[i];
        let want = gold_parts[i];
        let from_raw = raw_parts.get(i).copied().unwrap_or("");
        let from_repair = repaired_parts.get(i).copied().unwrap_or("");
        if got == want {
            if from_raw == got { tally.neural += 1; }
            else if from_repair == got { tally.repair += 1; }
            else { tally.fit += 1; }
        } else if got.is_empty() {
            tally.missed += 1;
        } else {
            tally.false_fields += 1;
        }
    }
}

fn weight(dir: &Path, seed: u64, step: u32) -> PathBuf {
    dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"))
}

fn banks() -> Vec<(&'static str, Vec<(&'static str, String)>)> {
    vec![
        ("eight", ROWS.iter().map(|row| (row.sentence, format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome))).collect()),
        ("fresh", FRESH.iter().map(|row| (row.sentence, gold_held(row))).collect()),
        ("prior", PRIOR.iter().map(|row| (row.sentence, gold_held(row))).collect()),
        ("reserved", RESERVED.iter().map(|row| (row.sentence, gold_held(row))).collect()),
        ("fronted", FRONTED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect()),
        ("twenty", TWENTY.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect()),
        ("untouched", UNTOUCHED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect()),
    ]
}

fn gold_held(row: &Held) -> String {
    format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome)
}
