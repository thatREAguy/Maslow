//! v0.10.213. The same restored step at five magnitudes. No contrastive arm.

use crate::aim::{probes, signs};
use crate::compiler::LocalModel;
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEPS: [f64; 5] = [0.0, 0.00005, 0.0005, 0.005, 0.05];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== SIZE v0.10.213 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. a contrastive arm is not authorized.");
    println!("a programmed rule is not applied.");
    println!("steps 0 0.00005 0.0005 0.005 0.05.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let path = dir.join("maslow_v01202_pick").join("watch-211").join("watch-211-2000.safetensors");
    if !path.is_file() { bail!("the pick weights are not on disk. this command does not train") }
    let mut model = LocalModel::open_none(&path)?;
    println!("size arm A trained span seed 211 step 2000 parameters {}.", model.parameters());
    let rows = probes();
    for lr in STEPS {
        let mut aligned = 0usize;
        let mut bare_slot_up = 0usize;
        let mut bare_entity_down = 0usize;
        let mut placed_context_up = 0usize;
        let mut placed_slot_down = 0usize;
        let mut placed_entity_down = 0usize;
        let mut moved = 0usize;
        for probe in &rows {
            let read = model.aim_at(probe.sentence, probe.entity, probe.context, probe.outcome, lr)?;
            if signs(&read) { aligned += 1; }
            if moved_mass(&read) { moved += 1; }
            if probe.context.is_empty() {
                if read.slot_after > read.slot_before { bare_slot_up += 1; }
                if read.entity_sum_after < read.entity_sum_before { bare_entity_down += 1; }
            } else {
                if read.context_sum_after > read.context_sum_before { placed_context_up += 1; }
                if read.slot_after < read.slot_before { placed_slot_down += 1; }
                if read.entity_sum_after < read.entity_sum_before { placed_entity_down += 1; }
            }
            println!(
                "size {lr} {} `{}` slot {:.6} -> {:.6}. entity {:.6} -> {:.6}. context {:.6} -> {:.6}.",
                probe.kind, probe.sentence, read.slot_before, read.slot_after, read.entity_sum_before, read.entity_sum_after, read.context_sum_before, read.context_sum_after
            );
        }
        println!("size {lr} aligned {aligned} of 12. moved {moved}.");
        println!("size {lr} bare slot up {bare_slot_up} of 6. bare entity down {bare_entity_down} of 6.");
        println!("size {lr} placed context up {placed_context_up} of 6. placed slot down {placed_slot_down} of 6. placed entity down {placed_entity_down} of 6.");
    }
    let restored = model.absence("tenrec is pale")?;
    println!("size memory tenrec slot {:.6}.", restored.slot_score);
    if (restored.slot_score - 0.0028).abs() > 0.0001 {
        bail!("the step was not restored")
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the size read held. A smaller step is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn moved_mass(read: &crate::compiler::AimRead) -> bool {
    (read.slot_after - read.slot_before).abs() > 1e-6
        || (read.entity_sum_after - read.entity_sum_before).abs() > 1e-6
        || (read.context_sum_after - read.context_sum_before).abs() > 1e-6
}
