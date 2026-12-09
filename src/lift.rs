//! v0.10.177. The position table grows on a copy. The seated file stays at 32 bytes.
//! A corroborated ledger tuple is the only new lesson. No part-of-speech mask.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, ledger_alias, train_span_replay, write_span_graft, LocalModel, SpanRow, OPEN_WINDOW};
use crate::foundation::{sha256_hex, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";
const STEPS: u32 = 60;
const SEEN: &str = "span-seen.safetensors";
const REPLAY: &str = "span-replay.safetensors";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01177_lift");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== LIFT v0.10.177 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The position table grows on a copy. The ledger tuple is the new lesson. Scale of the block count is not this command.");
    let read = spawn(&exe, &root, "lift-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated window 32.",
        "copy window 64.",
        "blocks 1.",
        "bytes seen 33.",
        "standing consistent.",
        "exclusivity penalty true.",
        "hard mask false.",
        "contrastive not this command.",
        "documents are fixtures.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the lift read held.",
    ] {
        if !read.contains(line) { bail!("lift read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "lift-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the lift reload held.") {
        bail!("lift reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the lift protocol held. A wider copy is not the seated reader.");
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
    println!("contrastive not this command. no unlabeled corpus.");
    println!("hard mask false. exclusivity penalty true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let seen = dir.join(SEEN);
    let parameters = write_span_graft(&seated_path, &seen)?;
    let (copy_blocks, copy_window) = checkpoint_layout(&seen)?;
    if copy_blocks != 1 || copy_window != OPEN_WINDOW { bail!("the copy is not one block at 64 bytes") }
    println!("copy blocks {copy_blocks}. copy window {copy_window}. copy parameters {parameters}.");
    if SNOW.len() > 32 && SNOW.len() <= OPEN_WINDOW {
        println!("bytes seen {}.", SNOW.len());
    } else {
        bail!("the snow sentence is not inside the copy window")
    }
    let seen_model = LocalModel::open_matched(&seen)?;
    let (seen_sum, seen_mean) = fields(&seen_model, SNOW)?;
    let seen_eight = eight(&seen_model)?;
    drop(seen_model);
    println!("seen `{SNOW}` sum {seen_sum}. mean {seen_mean}. positions trained false.");
    println!("seen eight sum {} of 8. mean {} of 8.", seen_eight.0, seen_eight.1);
    let (entity, context, relation, outcome, span_context) = corroborated()?;
    println!("ledger {entity}|{context}|{relation}|{outcome} standing consistent.");
    println!("span context {span_context}. ledger context {context}. alias aligned true.");
    println!("documents are fixtures. sentence withheld from the documents true.");
    let mut rows = eight_rows();
    rows.push(SpanRow { sentence: SNOW.into(), entity: entity.clone(), context: span_context, outcome: outcome.clone() });
    let replay = dir.join(REPLAY);
    let note = train_span_replay(&seen, &replay, &rows, STEPS)?;
    if !note.source_unchanged { bail!("the grafted file was rewritten") }
    println!("replay steps {}. copy parameters {}. exclusivity penalty true.", note.steps, note.parameters);
    let model = LocalModel::open_matched(&replay)?;
    let (sum, mean) = fields(&model, SNOW)?;
    let after_eight = eight(&model)?;
    drop(model);
    let ledger_sum = alias_fields(&sum);
    let ledger_mean = alias_fields(&mean);
    let gold = format!("{entity}|{context}|{relation}|{outcome}");
    println!("replay `{SNOW}` sum {sum}. mean {mean}.");
    println!("replay ledger sum {ledger_sum}. mean {ledger_mean}. gold {gold}.");
    println!("replay gold sum exact {}. mean exact {}.", ledger_sum == gold, ledger_mean == gold);
    println!("replay eight sum {} of 8. mean {} of 8.", after_eight.0, after_eight.1);
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the lift read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. installed false.");
    println!("PASS: the lift reload held.");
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
