//! v0.10.182. At warm step 20, thorn was below basalt.
//! A longer warm is measured. The sum rule is not fit to the scores.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, ledger_alias, train_span_climb, write_span_carry, LocalModel, SpanRow};
use crate::foundation::{sha256_hex, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01182_climb");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== CLIMB v0.10.182 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Warm step 20 left thorn below basalt. Forty steps and a zero-threshold sum are separate scores.");
    let read = spawn(&exe, &root, "climb-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "step 20 is not a known climb.",
        "sum rule not fit.",
        "old decoder is the score.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the climb read held.",
    ] {
        if !read.contains(line) { bail!("climb read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "climb-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the climb reload held.") {
        bail!("climb reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the climb protocol held. A longer warm is not the seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_bytes = std::fs::read(&seated_path)?;
    let locked_bytes = std::fs::read(&locked_path)?;
    if sha256_hex(&seated_bytes) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_bytes) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    let (blocks, window) = checkpoint_layout(&seated_path)?;
    if blocks != 1 || window != 32 { bail!("the seated architecture moved") }
    println!("{FROZEN}");
    println!("seated blocks {blocks}. seated window {window}. parameters {LEADING_PARAMETERS}.");
    println!("presence starts at zero. not random. step 20 is not a known climb.");
    println!("sum rule is presence plus word mean minus absent. threshold zero. sum rule not fit.");
    println!("old decoder is the score.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let carry = dir.join("span-carry.safetensors");
    let carry_params = write_span_carry(&seated_path, &carry)?;
    println!("carry parameters {carry_params}. joint rate tenth true. joint steps 60. warm rate full. backbone detached true. penalty false.");
    let (entity, context, relation, outcome, span_context) = corroborated()?;
    println!("ledger {entity}|{context}|{relation}|{outcome} standing consistent.");
    println!("documents are fixtures. sentence withheld from the documents true.");
    let old = eight_rows();
    let snow = SpanRow { sentence: SNOW.into(), entity: entity.clone(), context: span_context, outcome: outcome.clone() };
    one(dir, "short", &carry, &old, &snow, 20)?;
    one(dir, "long", &carry, &old, &snow, 40)?;
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the climb read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. installed false.");
    println!("PASS: the climb reload held.");
    Ok(())
}

fn one(dir: &Path, label: &str, source: &Path, old: &[SpanRow], snow: &SpanRow, warm_steps: u32) -> Result<()> {
    let dest = dir.join(format!("span-{label}.safetensors"));
    let note = train_span_climb(source, &dest, old, std::slice::from_ref(snow), 60, warm_steps, 0.1)?;
    if !note.source_unchanged { bail!("the source file was rewritten") }
    println!("{label} warm steps {}. parameters {}.", note.warm_steps, note.parameters);
    println!("{label} trace {}", note.trace);
    let model = LocalModel::open_matched(&dest)?;
    let (sum, mean) = fields(&model, SNOW)?;
    let (sum_hit, mean_hit) = count(&model, fields)?;
    println!("{label} decoder `{SNOW}` sum {sum}. mean {mean}.");
    println!("{label} eight sum {sum_hit} of 8. mean {mean_hit} of 8.");
    for row in ROWS {
        let wanted = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (row_sum, row_mean) = fields(&model, row.sentence)?;
        if row_sum != wanted || row_mean != wanted {
            println!("{label} miss `{}` sum {row_sum}. mean {row_mean}.", row.sentence);
        }
    }
    drop(model);
    let gated = LocalModel::open_gate(&dest)?;
    score_gate(label, &gated)?;
    score_sum(label, &gated)?;
    Ok(())
}

fn score_gate(label: &str, model: &LocalModel) -> Result<()> {
    let (sum, mean) = gate_fields(model, SNOW)?;
    let (sum_hit, mean_hit) = count_gate(model)?;
    println!("{label} decision `{SNOW}` sum {sum}. mean {mean}.");
    println!("{label} decision eight sum {sum_hit} of 8. mean {mean_hit} of 8.");
    for row in ROWS {
        let wanted = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (row_sum, row_mean) = gate_fields(model, row.sentence)?;
        if row_sum != wanted || row_mean != wanted {
            println!("{label} decision miss `{}` sum {row_sum}. mean {row_mean}.", row.sentence);
        }
    }
    Ok(())
}

fn score_sum(label: &str, model: &LocalModel) -> Result<()> {
    for sentence in watched() {
        let part = combined(model, sentence)?;
        println!("{label} sum `{sentence}` word {} mean {:.4} absent {:.4} presence {:.4} margin {:.4} combined {:.4}.", part.word, part.mean, part.absent, part.presence, part.margin, part.combined);
    }
    let (snow_sum, snow_mean) = sum_fields(model, SNOW)?;
    let (sum_hit, mean_hit) = count_sum(model)?;
    println!("{label} added `{SNOW}` sum {snow_sum}. mean {snow_mean}.");
    println!("{label} added eight sum {sum_hit} of 8. mean {mean_hit} of 8.");
    for row in ROWS {
        let wanted = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (row_sum, row_mean) = sum_fields(model, row.sentence)?;
        if row_sum != wanted || row_mean != wanted {
            println!("{label} added miss `{}` sum {row_sum}. mean {row_mean}.", row.sentence);
        }
    }
    Ok(())
}

struct Mix {
    word: String,
    mean: f32,
    absent: f32,
    presence: f32,
    margin: f32,
    combined: f32,
}

fn combined(model: &LocalModel, sentence: &str) -> Result<Mix> {
    let (_, gap) = model.point_gap(sentence)?;
    let presence = model.presence_logit(sentence)?;
    let margin = gap.score - gap.absent;
    Ok(Mix { word: gap.word, mean: gap.score, absent: gap.absent, presence, margin, combined: presence + margin })
}

fn watched() -> [&'static str; 5] {
    ["yew is dark at dusk", "fern is green at noon", "thorn is not blue at noon", "basalt is not black", SNOW]
}

fn sum_fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_split(sentence)?;
    let mix = combined(model, sentence)?;
    let context = if mix.combined > 0.0 { mix.word } else { String::new() };
    Ok((
        format!("{}|{context}|{}|{}", sum.entity, sum.relation, sum.outcome),
        format!("{}|{context}|{}|{}", mean.entity, mean.relation, mean.outcome),
    ))
}

fn count(model: &LocalModel, read: fn(&LocalModel, &str) -> Result<(String, String)>) -> Result<(usize, usize)> {
    let mut sum_hit = 0usize;
    let mut mean_hit = 0usize;
    for row in ROWS {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (sum, mean) = read(model, row.sentence)?;
        if sum == gold { sum_hit += 1; }
        if mean == gold { mean_hit += 1; }
    }
    Ok((sum_hit, mean_hit))
}

fn count_gate(model: &LocalModel) -> Result<(usize, usize)> {
    count(model, gate_fields)
}

fn count_sum(model: &LocalModel) -> Result<(usize, usize)> {
    count(model, sum_fields)
}

fn corroborated() -> Result<(String, String, String, String, String)> {
    let entity = "snow";
    let context = "day";
    let relation = "is not";
    let outcome = "green";
    let one = b"alpha account\nseparate from the sentence\nalpha snow green\n";
    let two = b"beta account\nseparate from the sentence\nbeta snow green\n";
    if one.windows(SNOW.len()).any(|window| window == SNOW.as_bytes()) || two.windows(SNOW.len()).any(|window| window == SNOW.as_bytes()) {
        bail!("a document repeated the sentence")
    }
    let claim = BoundClaim { entity: entity.into(), context: context.into(), relation: relation.into(), outcome: outcome.into() };
    let mut session = Session::blank();
    if session.note_bound(one, &[claim]).is_none() { bail!("the first document did not enter") }
    let claim = BoundClaim { entity: entity.into(), context: context.into(), relation: relation.into(), outcome: outcome.into() };
    if session.standing(entity, context, relation, outcome) == Some("consistent") { bail!("one document was enough") }
    if session.note_bound(two, &[claim]).is_none() { bail!("the second document did not enter") }
    if session.live_witnesses(entity, context, relation, outcome) != 2 { bail!("two documents did not stay two witnesses") }
    if session.standing(entity, context, relation, outcome) != Some("consistent") { bail!("two documents did not corroborate the tuple") }
    let span_context = SNOW.split_whitespace().find(|word| ledger_alias(word) == context).unwrap_or("").to_string();
    if span_context.is_empty() { bail!("no word in the sentence aliases to the ledger context") }
    Ok((entity.into(), context.into(), relation.into(), outcome.into(), span_context))
}

fn eight_rows() -> Vec<SpanRow> {
    ROWS.iter().map(|row| SpanRow { sentence: row.sentence.into(), entity: row.entity.into(), context: row.context.into(), outcome: row.outcome.into() }).collect()
}

fn fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_split(sentence)?;
    Ok((format!("{}|{}|{}|{}", sum.entity, sum.context, sum.relation, sum.outcome), format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome)))
}

fn gate_fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_gated(sentence)?;
    Ok((format!("{}|{}|{}|{}", sum.entity, sum.context, sum.relation, sum.outcome), format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome)))
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
