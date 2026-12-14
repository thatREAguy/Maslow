//! v0.10.227. The phase 1 copy is written unseated. No second loss is taken.

use crate::clip::banks;
use crate::compiler::LocalModel;
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SOURCE: &str = "quokka is not white";
const EVIDENCE: &str = "bintur is dark at fjeld";
const STEP: f64 = 0.0025;
const CHECKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];

struct Item {
    kind: &'static str,
    sentence: &'static str,
    gold: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    let folder = dir.join("maslow_v01227_unseated");
    println!("=== EVIDENCE v0.10.227 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command writes the phase 1 copy. It does not take a second loss.");
    println!("trained false. the phase 1 step is left in the unseated file. PEAK is not written.");
    println!("the copy uses loss sign at {STEP}. the gold tuple is that copy's source. it is not a phase 2 loss.");
    println!("a stored tuple is the raw pointer read. a lemma is not applied. a blank is not applied.");
    println!("phase 2 is not closed.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let items = items()?;
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    for (seed, step) in CHECKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} step {step} is not on disk") }
        let dest = folder.join(format!("watch-{seed}.safetensors"));
        if dest.exists() { bail!("the unseated file for seed {seed} is already on disk") }
        if dest == seated || dest == locked || dest == path { bail!("the copy would replace a preserved file") }
        let mut model = LocalModel::open_none(&path)?;
        let before_digest = model.parameter_digest()?;
        println!("evidence {seed} pick digest {before_digest}.");
        let views = model.keep_step(SOURCE, "quokka", "", "white", STEP, &texts)?;
        let mut broken = 0usize;
        let mut evidence_now = false;
        for (item, (before, after)) in items.iter().zip(&views) {
            let was = before.mean_line == item.gold && before.sum_line == item.gold;
            let now = after.mean_line == item.gold && after.sum_line == item.gold;
            if item.sentence == EVIDENCE {
                evidence_now = now;
                println!("evidence {seed} stored mean {} -> {}. sum {} -> {}.", before.mean_line, after.mean_line, before.sum_line, after.sum_line);
            }
            if item.kind == "source" { continue; }
            if was && !now {
                broken += 1;
                println!("evidence {seed} break `{}` mean {} -> {}. sum {} -> {}.", item.sentence, before.mean_line, after.mean_line, before.sum_line, after.sum_line);
            }
        }
        if !evidence_now || broken != 0 {
            bail!("seed {seed} did not keep the phase 1 copy. broken {broken}. evidence both {evidence_now}. nothing was written")
        }
        let kept = model.parameter_digest()?;
        model.write_weights(&dest)?;
        let loaded = LocalModel::open_none(&dest)?;
        let loaded_digest = loaded.parameter_digest()?;
        if loaded_digest != kept { bail!("seed {seed} reloaded a different file") }
        let mut agreements = Vec::new();
        let mut conflicts = Vec::new();
        let stored = loaded.read_tuple(EVIDENCE)?;
        println!("evidence {seed} reloaded mean {}. sum {}.", stored.0, stored.1);
        for item in &items {
            if item.sentence == EVIDENCE || item.kind == "source" { continue; }
            let (mean, sum) = loaded.read_tuple(item.sentence)?;
            if mean == stored.0 && sum == stored.1 {
                agreements.push(item.sentence);
                println!("evidence {seed} agrees `{mean}`.");
            }
            let left = fields(&stored.0);
            let right = fields(&mean);
            let sum_right = fields(&sum);
            if right[0] == left[0] && right[1] == left[1] && sum_right[0] == left[0] && sum_right[1] == left[1] && (right[2] != left[2] || right[3] != left[3]) {
                conflicts.push(item.sentence);
                println!("evidence {seed} conflict `{mean}` sum `{sum}`.");
            }
        }
        let untrained = LocalModel::untrained_span_none(701)?;
        let (raw_mean, raw_sum) = untrained.read_tuple(EVIDENCE)?;
        println!("evidence {seed} untrained mean {raw_mean}. sum {raw_sum}. not a phase 2 step.");
        println!("evidence {seed} agrees {}. conflicts {}. broken 0. written true. phase 2 loss false.", agreements.len(), conflicts.len());
        for sentence in agreements { println!("evidence {seed} agree `{sentence}`."); }
        for sentence in conflicts { println!("evidence {seed} conflict `{sentence}`."); }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("phase 2 closed false. PEAK stays seated. the copy is not installed.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the evidence read held. A stored read is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn fields(line: &str) -> [&str; 4] {
    let mut parts = line.split('|');
    [parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or("")]
}

fn items() -> Result<Vec<Item>> {
    let (diverse, anchors) = lesson(130)?;
    let mut known = BTreeSet::new();
    for row in diverse.iter().chain(anchors.iter()) {
        known.insert(row.sentence.clone());
    }
    if known.contains(SOURCE) { bail!("the source is in the lesson") }
    if known.contains(EVIDENCE) { bail!("the evidence sentence is in the lesson") }
    println!("evidence source in the lesson false. evidence sentence in the lesson false.");
    let mut rows = Vec::new();
    rows.push(Item { kind: "source", sentence: SOURCE, gold: "quokka||is not|white".to_string() });
    let mut suite = 0usize;
    let mut seen = false;
    for (_, bank) in banks() {
        for (sentence, gold) in bank {
            if sentence == SOURCE { continue; }
            suite += 1;
            if sentence == EVIDENCE { seen = true; }
            rows.push(Item { kind: "suite", sentence, gold });
        }
    }
    if suite != 69 { bail!("the transfer set is not 69") }
    if !seen { bail!("the evidence sentence is not in the suite") }
    Ok(rows)
}
