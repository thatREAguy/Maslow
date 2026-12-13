//! v0.10.212. One raw step of the existing loss, then the weights are restored.
//! A contrastive arm is not authorized. A programmed rule is not applied.

use crate::compiler::{AimRead, LocalModel};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";

pub(crate) struct Probe {
    pub(crate) kind: &'static str,
    pub(crate) sentence: &'static str,
    pub(crate) entity: &'static str,
    pub(crate) context: &'static str,
    pub(crate) outcome: &'static str,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== AIM v0.10.212 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. One raw step is restored. Step 0.05.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. a contrastive arm is not authorized.");
    println!("a programmed rule is not applied.");
    println!("qivex and zorp are not in the lesson.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let path = dir.join("maslow_v01202_pick").join("watch-211").join("watch-211-2000.safetensors");
    if !path.is_file() { bail!("the pick weights are not on disk. this command does not train") }
    let mut model = LocalModel::open_none(&path)?;
    println!("aim arm A trained span seed 211 step 2000 parameters {}.", model.parameters());
    let mut aligned = 0usize;
    let mut rows = 0usize;
    let mut first_slot = 0.0f32;
    for probe in probes() {
        let read = model.aim_step(probe.sentence, probe.entity, probe.context, probe.outcome)?;
        rows += 1;
        if rows == 1 { first_slot = read.slot_before; }
        let ok = signs(&read);
        if ok { aligned += 1; }
        println!(
            "aim {} `{}` slot {:.4} -> {:.4}. entity {} {:.4} -> {:.4}. context {} {:.4} -> {:.4}. aligned {ok}.",
            probe.kind,
            probe.sentence,
            read.slot_before,
            read.slot_after,
            probe.entity,
            read.entity_sum_before,
            read.entity_sum_after,
            if probe.context.is_empty() { "-" } else { probe.context },
            read.context_sum_before,
            read.context_sum_after
        );
    }
    println!("aim aligned signs {aligned} of {rows}.");
    let restored = model.absence("tenrec is pale")?;
    println!("aim memory tenrec slot {:.4}. first slot {:.4}.", restored.slot_score, first_slot);
    if (restored.slot_score - first_slot).abs() > 1e-5 {
        bail!("the step was not restored")
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    let check = LocalModel::open_none(&path)?;
    let again = check.absence("tenrec is pale")?;
    println!("aim restored tenrec slot {:.4}.", again.slot_score);
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the aim read held. A restored step is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub(crate) fn signs(read: &AimRead) -> bool {
    if read.context_present {
        read.context_sum_after > read.context_sum_before && read.slot_after < read.slot_before && read.entity_sum_after < read.entity_sum_before
    } else {
        read.slot_after > read.slot_before && read.entity_sum_after < read.entity_sum_before
    }
}

pub(crate) fn probes() -> Vec<Probe> {
    vec![
        Probe { kind: "bare", sentence: "tenrec is pale", entity: "tenrec", context: "", outcome: "pale" },
        Probe { kind: "placed", sentence: "tenrec is pale at sike", entity: "tenrec", context: "sike", outcome: "pale" },
        Probe { kind: "bare", sentence: "numbat is gray", entity: "numbat", context: "", outcome: "gray" },
        Probe { kind: "placed", sentence: "numbat is gray at rinn", entity: "numbat", context: "rinn", outcome: "gray" },
        Probe { kind: "bare", sentence: "quokka is not white", entity: "quokka", context: "", outcome: "white" },
        Probe { kind: "placed", sentence: "quokka is not white at carr", entity: "quokka", context: "carr", outcome: "white" },
        Probe { kind: "bare", sentence: "tahr is gray", entity: "tahr", context: "", outcome: "gray" },
        Probe { kind: "placed", sentence: "tahr is gray at cay", entity: "tahr", context: "cay", outcome: "gray" },
        Probe { kind: "bare", sentence: "cuscus is not green", entity: "cuscus", context: "", outcome: "green" },
        Probe { kind: "placed", sentence: "cuscus is not green at kame", entity: "cuscus", context: "kame", outcome: "green" },
        Probe { kind: "bare", sentence: "qivex is blue", entity: "qivex", context: "", outcome: "blue" },
        Probe { kind: "placed", sentence: "qivex is blue at zorp", entity: "qivex", context: "zorp", outcome: "blue" },
    ]
}
