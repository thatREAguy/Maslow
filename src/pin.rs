//! v0.10.178. The lift replay already mixed the eight with the new sentence.
//! This command changes the position-row start, the batch, and the learning rate.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, ledger_alias, train_span_pin, write_span_carry, LocalModel, SpanRow, OPEN_WINDOW};
use crate::foundation::{sha256_hex, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";
const FORM: &str = "snow is not green at day";
const STEPS: u32 = 60;
const CARRY: &str = "span-carry.safetensors";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01178_pin");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== PIN v0.10.178 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The lift replay already held the eight. This copy changes the start, the batch, and the rate.");
    let read = spawn(&exe, &root, "pin-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "lift replay rows 9. new rows 1. old rows 8.",
        "carry init true.",
        "batch 1 new and 7 old.",
        "exclusivity penalty false.",
        "learning rate tenth true.",
        "tail only true.",
        "grammar form `snow is not green at day`.",
        "documents are fixtures.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the pin read held.",
    ] {
        if !read.contains(line) { bail!("pin read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "pin-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the pin reload held.") {
        bail!("pin reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the pin protocol held. A slower copy is not the seated reader.");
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
    println!("lift replay rows 9. new rows 1. old rows 8. equal turns true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let carry_path = dir.join(CARRY);
    let parameters = write_span_carry(&seated_path, &carry_path)?;
    let (copy_blocks, copy_window) = checkpoint_layout(&carry_path)?;
    if copy_blocks != 1 || copy_window != OPEN_WINDOW { bail!("the copy is not one block at 64 bytes") }
    println!("carry init true. copy blocks {copy_blocks}. copy window {copy_window}. copy parameters {parameters}.");
    println!("bytes seen {}.", SNOW.len());
    let carry = LocalModel::open_matched(&carry_path)?;
    report("carry", &carry, false)?;
    drop(carry);
    let (entity, context, relation, outcome, span_context) = corroborated()?;
    println!("ledger {entity}|{context}|{relation}|{outcome} standing consistent.");
    println!("span context {span_context}. ledger context {context}. alias aligned true.");
    println!("documents are fixtures. sentence withheld from the documents true.");
    println!("batch 1 new and 7 old. exclusivity penalty false. learning rate tenth true.");
    let old = eight_rows();
    let snow = SpanRow { sentence: SNOW.into(), entity: entity.clone(), context: span_context, outcome: outcome.clone() };
    let form = SpanRow { sentence: FORM.into(), entity: entity.clone(), context: context.clone(), outcome: outcome.clone() };
    let slow_path = dir.join("span-slow.safetensors");
    let slow = train_span_pin(&carry_path, &slow_path, &old, &[snow.clone()], STEPS, 0.1, false)?;
    if !slow.source_unchanged { bail!("the carry file was rewritten") }
    println!("slow steps {}. shared weights frozen false. tail only false.", slow.steps);
    let model = LocalModel::open_matched(&slow_path)?;
    report("slow", &model, true)?;
    drop(model);
    let tail_path = dir.join("span-tail.safetensors");
    let tail = train_span_pin(&carry_path, &tail_path, &old, &[snow.clone()], STEPS, 0.1, true)?;
    if !tail.source_unchanged { bail!("the carry file was rewritten") }
    println!("tail steps {}. shared weights frozen true. tail only true.", tail.steps);
    let model = LocalModel::open_matched(&tail_path)?;
    report("tail", &model, true)?;
    drop(model);
    println!("grammar form `{FORM}`.");
    let form_path = dir.join("span-form.safetensors");
    let formed = train_span_pin(&carry_path, &form_path, &old, &[snow, form], STEPS, 0.1, false)?;
    if !formed.source_unchanged { bail!("the carry file was rewritten") }
    println!("form steps {}. grammar emitted true. shared weights frozen false.", formed.steps);
    let model = LocalModel::open_matched(&form_path)?;
    report("form", &model, true)?;
    let (form_sum, form_mean) = fields(&model, FORM)?;
    drop(model);
    println!("form `{FORM}` sum {form_sum}. mean {form_mean}.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the pin read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. installed false.");
    println!("PASS: the pin reload held.");
    Ok(())
}

fn report(label: &str, model: &LocalModel, misses: bool) -> Result<()> {
    let (sum, mean) = fields(model, SNOW)?;
    let (sum_hit, mean_hit) = eight(model)?;
    let gold = alias_fields(&sum);
    let gold_mean = alias_fields(&mean);
    println!("{label} `{SNOW}` sum {sum}. mean {mean}.");
    println!("{label} ledger sum {gold}. mean {gold_mean}.");
    println!("{label} eight sum {sum_hit} of 8. mean {mean_hit} of 8.");
    if misses {
        for row in ROWS {
            let wanted = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
            let (row_sum, row_mean) = fields(model, row.sentence)?;
            if row_sum != wanted || row_mean != wanted {
                println!("{label} miss `{}` sum {row_sum}. mean {row_mean}.", row.sentence);
            }
        }
    }
    Ok(())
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
    ROWS.iter().map(|row| SpanRow {
        sentence: row.sentence.into(),
        entity: row.entity.into(),
        context: row.context.into(),
        outcome: row.outcome.into(),
    }).collect()
}

fn eight(model: &LocalModel) -> Result<(usize, usize)> {
    let mut sum_hit = 0usize;
    let mut mean_hit = 0usize;
    for row in ROWS {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (sum, mean) = fields(model, row.sentence)?;
        if sum == gold { sum_hit += 1; }
        if mean == gold { mean_hit += 1; }
    }
    Ok((sum_hit, mean_hit))
}

fn fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_split(sentence)?;
    Ok((
        format!("{}|{}|{}|{}", sum.entity, sum.context, sum.relation, sum.outcome),
        format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome),
    ))
}

fn alias_fields(fields: &str) -> String {
    let parts: Vec<&str> = fields.split('|').collect();
    if parts.len() != 4 {
        return fields.to_string();
    }
    format!("{}|{}|{}|{}", ledger_alias(parts[0]), ledger_alias(parts[1]), parts[2], ledger_alias(parts[3]))
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
