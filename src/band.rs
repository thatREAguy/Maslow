//! v0.10.203. Rescore the pick files on a 48-row structural dev split. This command does not train.
//! The clause-and-stem path is not this reader. Seed 223 at step 4824 is already fresh 5 of 8.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::LocalModel;
use crate::forms::{FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::pick::DEV;
use crate::quad::UNTOUCHED;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SEEDS: [u64; 3] = [199, 211, 223];
const FLOOR: u32 = 3200;

const STRUCTURAL: [(&str, &str); 48] = [
    ("jird is dark", "jird||is|dark"),
    ("dikdik is blue", "dikdik||is|blue"),
    ("oncilla is orange", "oncilla||is|orange"),
    ("tarsier is white", "tarsier||is|white"),
    ("jird is black", "jird||is|black"),
    ("dikdik is yellow", "dikdik||is|yellow"),
    ("oncilla is pale", "oncilla||is|pale"),
    ("tarsier is gray", "tarsier||is|gray"),
    ("jird is not blue", "jird||is not|blue"),
    ("dikdik is not green", "dikdik||is not|green"),
    ("oncilla is not white", "oncilla||is not|white"),
    ("tarsier is not black", "tarsier||is not|black"),
    ("jird is not orange", "jird||is not|orange"),
    ("dikdik is not dark", "dikdik||is not|dark"),
    ("oncilla is not yellow", "oncilla||is not|yellow"),
    ("tarsier is not pale", "tarsier||is not|pale"),
    ("jird is dark at polje", "jird|polje|is|dark"),
    ("dikdik is blue at graben", "dikdik|graben|is|blue"),
    ("oncilla is orange at polje", "oncilla|polje|is|orange"),
    ("tarsier is white at graben", "tarsier|graben|is|white"),
    ("jird is black at graben", "jird|graben|is|black"),
    ("dikdik is yellow at polje", "dikdik|polje|is|yellow"),
    ("oncilla is pale at polje", "oncilla|polje|is|pale"),
    ("tarsier is gray at graben", "tarsier|graben|is|gray"),
    ("jird is not blue at graben", "jird|graben|is not|blue"),
    ("dikdik is not green at polje", "dikdik|polje|is not|green"),
    ("oncilla is not white at polje", "oncilla|polje|is not|white"),
    ("tarsier is not black at graben", "tarsier|graben|is not|black"),
    ("jird is not orange at polje", "jird|polje|is not|orange"),
    ("dikdik is not dark at graben", "dikdik|graben|is not|dark"),
    ("oncilla is not yellow at graben", "oncilla|graben|is not|yellow"),
    ("tarsier is not pale at polje", "tarsier|polje|is not|pale"),
    ("during graben the jird is dark", "jird|graben|is|dark"),
    ("during polje the dikdik is blue", "dikdik|polje|is|blue"),
    ("during graben the oncilla is orange", "oncilla|graben|is|orange"),
    ("during polje the tarsier is white", "tarsier|polje|is|white"),
    ("during polje the jird is black", "jird|polje|is|black"),
    ("during graben the dikdik is yellow", "dikdik|graben|is|yellow"),
    ("during polje the oncilla is pale", "oncilla|polje|is|pale"),
    ("during graben the tarsier is gray", "tarsier|graben|is|gray"),
    ("during polje the jird is not blue", "jird|polje|is not|blue"),
    ("during graben the dikdik is not green", "dikdik|graben|is not|green"),
    ("during polje the oncilla is not white", "oncilla|polje|is not|white"),
    ("during graben the tarsier is not black", "tarsier|graben|is not|black"),
    ("during graben the jird is not orange", "jird|graben|is not|orange"),
    ("during polje the dikdik is not dark", "dikdik|polje|is not|dark"),
    ("during graben the oncilla is not yellow", "oncilla|graben|is not|yellow"),
    ("during polje the tarsier is not pale", "tarsier|polje|is not|pale"),
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== BAND v0.10.203 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. The pick files are opened.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("structural rows 48. bare 16. placed 16. fronted 16. negated 24.");
    println!("the old dev does not choose.");
    println!("a floor of 3200 is printed. it is not the choice.");
    println!("the clause stem path is not this reader.");
    println!("seed 223 at step 4824 is already fresh 5 of 8. fronted 6 of 6.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let mut chosen_steps = Vec::new();
    for seed in SEEDS {
        let mut best_step = 0u32;
        let mut best_hits = 0usize;
        let mut floor_step = 0u32;
        let mut floor_hits = 0usize;
        for step in steps() {
            let path = weight(dir, seed, step);
            if !path.is_file() { bail!("the pick weights are not on disk. this command does not train") }
            let model = LocalModel::open_none(&path)?;
            let structural = hits(&model, &STRUCTURAL)?;
            let fronted = hits(&model, &STRUCTURAL[32..])?;
            let negated = hits(&model, &STRUCTURAL[8..16])? + hits(&model, &STRUCTURAL[24..32])? + hits(&model, &STRUCTURAL[40..])?;
            let old = hits(&model, &DEV)?;
            println!("band seed {seed} step {step} structural {structural} of 48. fronted {fronted} of 16. negated {negated} of 24. old dev {old} of 16.");
            if structural >= best_hits {
                best_hits = structural;
                best_step = step;
            }
            if step >= FLOOR && structural >= floor_hits {
                floor_hits = structural;
                floor_step = step;
            }
        }
        println!("band seed {seed} chosen step {best_step} structural {best_hits} of 48.");
        println!("band seed {seed} floor step {floor_step} structural {floor_hits} of 48.");
        chosen_steps.push((seed, best_step, floor_step));
    }
    for (seed, chosen, floor) in chosen_steps {
        score_file(dir, seed, "chosen", chosen)?;
        if floor != chosen {
            score_file(dir, seed, "floor", floor)?;
        } else {
            println!("band seed {seed} floor is the chosen step.");
        }
    }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the band read held. A wider dev split is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn steps() -> impl Iterator<Item = u32> {
    (1..=12).map(|index| index * 400).chain(std::iter::once(4824))
}

fn weight(dir: &Path, seed: u64, step: u32) -> PathBuf {
    dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"))
}

fn hits(model: &LocalModel, rows: &[(&str, &str)]) -> Result<usize> {
    let mut count = 0usize;
    for (sentence, gold) in rows {
        let (_sum, mean) = model.point_none(sentence)?;
        if format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome) == *gold {
            count += 1;
        }
    }
    Ok(count)
}

fn score_file(dir: &Path, seed: u64, which: &str, step: u32) -> Result<()> {
    let model = LocalModel::open_none(&weight(dir, seed, step))?;
    println!("band seed {seed} {which} step {step}.");
    score_bank(seed, which, "eight", ROWS.len(), ROWS.iter().map(|row| (row.sentence, format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome))), &model)?;
    score_bank(seed, which, "fresh", FRESH.len(), FRESH.iter().map(|row| (row.sentence, gold_held(row))), &model)?;
    score_bank(seed, which, "prior", PRIOR.len(), PRIOR.iter().map(|row| (row.sentence, gold_held(row))), &model)?;
    score_bank(seed, which, "reserved", RESERVED.len(), RESERVED.iter().map(|row| (row.sentence, gold_held(row))), &model)?;
    score_bank(seed, which, "fronted", FRONTED.len(), FRONTED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), &model)?;
    score_bank(seed, which, "twenty", 20, TWENTY.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), &model)?;
    score_bank(seed, which, "untouched", 12, UNTOUCHED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), &model)?;
    Ok(())
}

fn gold_held(row: &Held) -> String {
    format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome)
}

fn score_bank<'a>(seed: u64, which: &str, label: &str, n: usize, items: impl Iterator<Item = (&'a str, String)>, model: &LocalModel) -> Result<()> {
    let mut scored = [0usize; 4];
    for (sentence, gold) in items {
        let (sum, mean) = model.point_none(sentence)?;
        let pole = if model.polarity_logit(sentence)? > 0.0 { "is" } else { "is not" };
        let lines = [
            format!("{}|{}|{}|{}", sum.entity, sum.context, sum.relation, sum.outcome),
            format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome),
            format!("{}|{}|{pole}|{}", sum.entity, sum.context, sum.outcome),
            format!("{}|{}|{pole}|{}", mean.entity, mean.context, mean.outcome),
        ];
        for (index, line) in lines.iter().enumerate() {
            if line == &gold { scored[index] += 1; }
        }
    }
    println!("band seed {seed} {which} {label} decoder sum {} of {n}. mean {} of {n}. polarity sum {} of {n}. mean {} of {n}.", scored[0], scored[1], scored[2], scored[3]);
    Ok(())
}
