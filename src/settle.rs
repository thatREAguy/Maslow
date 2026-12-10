//! v0.10.179. The penalty, the step count, and a second block, each on its own copy.
//! The pin slow result is the control. It is not rerun.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, ledger_alias, train_span_settle, write_span_carry, write_span_deep, LocalModel, SpanRow, LONG_PARAMETERS};
use crate::foundation::{sha256_hex, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";
const YEW: &str = "yew is dark at dusk";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01179_settle");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== SETTLE v0.10.179 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The penalty, the step count, and a second block are separate copies.");
    let read = spawn(&exe, &root, "settle-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "pin slow is the control. not rerun.",
        "batch 1 new and 7 old.",
        "learning rate tenth true.",
        "second block output zeroed true.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the settle read held.",
    ] {
        if !read.contains(line) { bail!("settle read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "settle-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the settle reload held.") {
        bail!("settle reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the settle protocol held. A second block is not the seated reader.");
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
    println!("pin slow is the control. not rerun. pin slow eight 7 of 8. pin slow yew exact false.");
    println!("the penalty was off when the eight rose from 5 of 8 to 7 of 8.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let carry = dir.join("span-carry.safetensors");
    let carry_params = write_span_carry(&seated_path, &carry)?;
    println!("carry parameters {carry_params}. batch 1 new and 7 old. learning rate tenth true.");
    let (entity, context, relation, outcome, span_context) = corroborated()?;
    println!("ledger {entity}|{context}|{relation}|{outcome} standing consistent.");
    println!("documents are fixtures. sentence withheld from the documents true.");
    let old = eight_rows();
    let snow = SpanRow { sentence: SNOW.into(), entity: entity.clone(), context: span_context, outcome: outcome.clone() };
    train_one(dir, "pen", &carry, &old, &snow, 60, true, false)?;
    train_one(dir, "budget", &carry, &old, &snow, 120, false, false)?;
    train_one(dir, "both", &carry, &old, &snow, 120, true, false)?;
    let deep = dir.join("span-deep.safetensors");
    let deep_params = write_span_deep(&seated_path, &deep)?;
    if deep_params != LONG_PARAMETERS { bail!("the two-block copy is not the long count") }
    let (deep_blocks, deep_window) = checkpoint_layout(&deep)?;
    println!("second block output zeroed true. blocks {deep_blocks}. window {deep_window}. parameters {deep_params}.");
    let unread = LocalModel::open_matched(&deep)?;
    report("deep unread", &unread)?;
    drop(unread);
    train_one(dir, "layer", &deep, &old, &snow, 60, false, true)?;
    train_one(dir, "stack", &deep, &old, &snow, 120, true, true)?;
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the settle read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. installed false.");
    println!("PASS: the settle reload held.");
    Ok(())
}

fn train_one(dir: &Path, label: &str, source: &Path, old: &[SpanRow], snow: &SpanRow, steps: u32, penalty: bool, deep: bool) -> Result<()> {
    let dest = dir.join(format!("span-{label}.safetensors"));
    let note = train_span_settle(source, &dest, old, std::slice::from_ref(snow), steps, 0.1, penalty, deep)?;
    if !note.source_unchanged { bail!("the source file was rewritten") }
    let blocks = if deep { 2 } else { 1 };
    println!("{label} steps {steps}. blocks {blocks}. exclusivity penalty {penalty}. parameters {}.", note.parameters);
    let model = LocalModel::open_matched(&dest)?;
    report(label, &model)?;
    Ok(())
}

fn report(label: &str, model: &LocalModel) -> Result<()> {
    let (sum, mean) = fields(model, SNOW)?;
    let (sum_hit, mean_hit) = eight(model)?;
    let (yew_sum, yew_mean) = fields(model, YEW)?;
    let yew_gold = yew_wanted();
    println!("{label} `{SNOW}` sum {sum}. mean {mean}.");
    println!("{label} ledger sum {}. mean {}.", alias_fields(&sum), alias_fields(&mean));
    println!("{label} eight sum {sum_hit} of 8. mean {mean_hit} of 8.");
    println!("{label} yew sum {yew_sum}. mean {yew_mean}. yew exact {}.", yew_sum == yew_gold && yew_mean == yew_gold);
    for row in ROWS {
        let wanted = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (row_sum, row_mean) = fields(model, row.sentence)?;
        if row_sum != wanted || row_mean != wanted {
            println!("{label} miss `{}` sum {row_sum}. mean {row_mean}.", row.sentence);
        }
    }
    Ok(())
}

fn yew_wanted() -> String {
    for row in ROWS {
        if row.sentence == YEW {
            return format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        }
    }
    String::new()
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
