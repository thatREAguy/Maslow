//! v0.10.200. Eight reads of the half weights. This command does not train.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::LocalModel;
use crate::forms::{FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::half::prepared_rows;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::{Path, PathBuf};

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";

struct Tally {
    decoder: [usize; 8],
    polarity: [usize; 8],
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    let weights = find_weights(dir)?;
    let weight_bytes = std::fs::read(&weights)?;
    println!("=== MODES v0.10.200 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. The half weights are opened. Eight reads.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("presence is the decoder. it is not a third read.");
    println!("sum is one pooling. mean is the other.");
    println!("refusal is a programmed rule.");
    println!("the gate is a programmed rule.");
    println!("pair 3 4 and the article cap are not separated here.");
    println!("weights {}", weights.display());
    println!("weights sha256 {}", sha256_hex(&weight_bytes));
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let rows = prepared_rows()?;
    if rows.len() != 3775 { bail!("the half lesson was not 3775 rows") }
    let model = LocalModel::open_none(&weights)?;
    if std::fs::read(&weights)? != weight_bytes { bail!("the half weights changed") }
    score_probes(&rows, &model)?;
    score_rows("eight", ROWS.len(), ROWS.iter().map(|row| (row.sentence, format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome))), &model)?;
    score_held("peak prior", PRIOR, &model)?;
    score_held("peak reserved", RESERVED, &model)?;
    score_held("fresh", FRESH, &model)?;
    score_front(&model)?;
    score_twenty(&rows, &model)?;
    println!("twenty denominator 20.");
    println!("reproduction is the check. a mismatch means these are not the recorded weights.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before || std::fs::read(&weights)? != weight_bytes {
        bail!("a preserved file changed")
    }
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the modes read held. Eight reads are not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn find_weights(dir: &Path) -> Result<PathBuf> {
    let candidates = [dir.join("maslow_v01199_half").join("span-half.safetensors"), dir.join("span-half.safetensors")];
    candidates.into_iter().find(|path| path.is_file()).ok_or_else(|| anyhow::anyhow!("the half weights are not on disk. this command does not train"))
}

fn score_probes(rows: &[crate::compiler::SpanRow], model: &LocalModel) -> Result<()> {
    let probes: Vec<_> = rows.iter().step_by(rows.len() / 16).take(16).collect();
    let mut tally = Tally { decoder: [0; 8], polarity: [0; 8] };
    for row in &probes {
        let relation = if row.sentence.split_whitespace().any(|word| word == "not") { "is not" } else { "is" };
        add(model, &row.sentence, &format!("{}|{}|{relation}|{}", row.entity, row.context, row.outcome), &mut tally)?;
    }
    emit("probes", probes.len(), &tally)
}

fn score_held(label: &str, rows: &[Held], model: &LocalModel) -> Result<()> {
    score_rows(label, rows.len(), rows.iter().map(|row| (row.sentence, format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome))), model)
}

fn score_front(model: &LocalModel) -> Result<()> {
    score_rows("fronted", FRONTED.len(), FRONTED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), model)
}

fn score_twenty(rows: &[crate::compiler::SpanRow], model: &LocalModel) -> Result<()> {
    let lesson = TWENTY.iter().filter(|(sentence, _)| rows.iter().any(|row| row.sentence == *sentence)).count();
    println!("modes twenty lesson rows {lesson}.");
    score_rows("twenty", 20, TWENTY.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), model)
}

fn score_rows<'a>(label: &str, n: usize, items: impl Iterator<Item = (&'a str, String)>, model: &LocalModel) -> Result<()> {
    let mut tally = Tally { decoder: [0; 8], polarity: [0; 8] };
    for (sentence, gold) in items {
        add(model, sentence, &gold, &mut tally)?;
    }
    emit(label, n, &tally)
}

fn add(model: &LocalModel, sentence: &str, gold: &str, tally: &mut Tally) -> Result<()> {
    let read = model.point_none_modes(sentence)?;
    let positive = model.polarity_logit(sentence)? > 0.0;
    for mean in [false, true] {
        let raw = if mean { &read.mean } else { &read.sum };
        let refused = if mean { &read.mean_refused } else { &read.sum_refused };
        for refuse in [false, true] {
            let context = if refuse { refused } else { &raw.context };
            let decoder = format!("{}|{context}|{}|{}", raw.entity, raw.relation, raw.outcome);
            let off = cell(mean, refuse, false);
            let on = cell(mean, refuse, true);
            if decoder == gold {
                tally.decoder[off] += 1;
                tally.decoder[on] += 1;
            }
            for (gate, index) in [(false, off), (true, on)] {
                let relation = if gate && raw.relation == "is not" { "is not" } else if positive { "is" } else { "is not" };
                if format!("{}|{context}|{relation}|{}", raw.entity, raw.outcome) == gold {
                    tally.polarity[index] += 1;
                }
            }
        }
    }
    Ok(())
}

fn emit(label: &str, n: usize, tally: &Tally) -> Result<()> {
    for mean in [false, true] {
        for refuse in [false, true] {
            let off = cell(mean, refuse, false);
            let on = cell(mean, refuse, true);
            if tally.decoder[off] != tally.decoder[on] { bail!("the gate changed the decoder") }
            let pooling = if mean { "mean" } else { "sum" };
            let refusal = if refuse { "on" } else { "off" };
            println!("modes {label} {pooling} refusal {refusal} gate off decoder {} of {n}. polarity {} of {n}.", tally.decoder[off], tally.polarity[off]);
            println!("modes {label} {pooling} refusal {refusal} gate on decoder {} of {n}. polarity {} of {n}.", tally.decoder[on], tally.polarity[on]);
        }
    }
    let dec = |mean, refuse| tally.decoder[cell(mean, refuse, false)] as i32;
    let pol = |mean, refuse, gate| tally.polarity[cell(mean, refuse, gate)] as i32;
    println!("modes {label} pooling delta refusal off {}.", dec(true, false) - dec(false, false));
    println!("modes {label} refusal delta sum {}.", dec(false, true) - dec(false, false));
    println!("modes {label} refusal delta mean {}.", dec(true, true) - dec(true, false));
    println!("modes {label} gate delta sum refusal off {}.", pol(false, false, true) - pol(false, false, false));
    println!("modes {label} gate delta mean refusal on {}.", pol(true, true, true) - pol(true, true, false));
    Ok(())
}

fn cell(mean: bool, refuse: bool, gate: bool) -> usize {
    (mean as usize) * 4 + (refuse as usize) * 2 + (gate as usize)
}
