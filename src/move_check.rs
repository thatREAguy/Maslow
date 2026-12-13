//! v0.10.214. A restored step on one row, read on other rows. The loss is unchanged.

use crate::compiler::{LocalModel, MoveView};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEPS: [f64; 2] = [0.0005, 0.005];

struct Source {
    sentence: &'static str,
    entity: &'static str,
    context: &'static str,
    outcome: &'static str,
}

struct Eval {
    sentence: &'static str,
    gold: &'static str,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== MOVE v0.10.214 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. a contrastive arm is not authorized.");
    println!("a programmed rule is not applied.");
    println!("steps 0.0005 0.005. these are not a training setting.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let path = dir.join("maslow_v01202_pick").join("watch-211").join("watch-211-2000.safetensors");
    if !path.is_file() { bail!("the pick weights are not on disk. this command does not train") }
    let mut model = LocalModel::open_none(&path)?;
    println!("move arm A trained span seed 211 step 2000 parameters {}.", model.parameters());
    let evals = evals();
    let texts: Vec<&str> = evals.iter().map(|row| row.sentence).collect();
    for source in sources() {
        for lr in STEPS {
            println!("move {lr} source `{}`", source.sentence);
            let views = model.step_on(source.sentence, source.entity, source.context, source.outcome, lr, &texts)?;
            let mut direct_before = 0usize;
            let mut direct_after = 0usize;
            let mut related_before = 0usize;
            let mut related_after = 0usize;
            let mut unfamiliar_before = 0usize;
            let mut unfamiliar_after = 0usize;
            let mut kept_broken = 0usize;
            for (row, (before, after)) in evals.iter().zip(views) {
                let kind = kind(source.sentence, row.sentence);
                let mean_before = before.mean_line == row.gold;
                let mean_after = after.mean_line == row.gold;
                match kind {
                    "direct" => {
                        if mean_before { direct_before += 1; }
                        if mean_after { direct_after += 1; }
                    }
                    "related" => {
                        if mean_before { related_before += 1; }
                        if mean_after { related_after += 1; }
                    }
                    "unfamiliar" => {
                        if mean_before { unfamiliar_before += 1; }
                        if mean_after { unfamiliar_after += 1; }
                    }
                    "kept" => {
                        if mean_before && !mean_after { kept_broken += 1; }
                    }
                    _ => {}
                }
                println!("move {kind} `{}` slot {:.6} -> {:.6}. {}", row.sentence, before.slot, after.slot, mass_line(&before, &after));
                println!("move {kind} tuple mean {} -> {} gold {}. sum {} -> {}.", before.mean_line, after.mean_line, row.gold, before.sum_line, after.sum_line);
            }
            println!("move {lr} source `{}` direct mean {direct_before} -> {direct_after}. related {related_before} -> {related_after}. unfamiliar {unfamiliar_before} -> {unfamiliar_after}. kept broken {kept_broken}.", source.sentence);
        }
    }
    let restored = model.absence("tenrec is pale")?;
    println!("move memory tenrec slot {:.6}.", restored.slot_score);
    if (restored.slot_score - 0.002845).abs() > 0.0001 {
        bail!("the step was not restored")
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the move read held. A transferred step is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn mass_line(before: &MoveView, after: &MoveView) -> String {
    let mut parts = Vec::new();
    for (word, mass) in &before.mass {
        let next = after.mass.iter().find(|(text, _)| text == word).map(|(_, mass)| *mass).unwrap_or(0.0);
        parts.push(format!("{word} {mass:.6} -> {next:.6}"));
    }
    parts.join(". ")
}

fn kind(source: &str, sentence: &str) -> &'static str {
    if source == sentence {
        "direct"
    } else if sentence.contains("qivex") {
        "unfamiliar"
    } else if sentence.contains("tahr") || sentence.contains("fern") {
        "kept"
    } else {
        "related"
    }
}

fn sources() -> Vec<Source> {
    vec![
        Source { sentence: "tenrec is pale", entity: "tenrec", context: "", outcome: "pale" },
        Source { sentence: "tenrec is pale at sike", entity: "tenrec", context: "sike", outcome: "pale" },
    ]
}

fn evals() -> Vec<Eval> {
    vec![
        Eval { sentence: "tenrec is pale", gold: "tenrec||is|pale" },
        Eval { sentence: "tenrec is pale at sike", gold: "tenrec|sike|is|pale" },
        Eval { sentence: "numbat is pale", gold: "numbat||is|pale" },
        Eval { sentence: "qivex is blue at zorp", gold: "qivex|zorp|is|blue" },
        Eval { sentence: "tahr is gray", gold: "tahr||is|gray" },
        Eval { sentence: "fern is green at noon", gold: "fern|noon|is|green" },
    ]
}
