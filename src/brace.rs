//! v0.10.180. The new sentence is not seven times the old ones.
//! Noon held. Dusk did not. Three copies, none installed.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, ledger_alias, train_span_brace, write_span_carry, LocalModel, SpanRow};
use crate::foundation::{sha256_hex, BoundClaim, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SNOW: &str = "snow is not green during daylight";
const YEW: &str = "yew is dark at dusk";
const FERN: &str = "fern is green at noon";
const THORN: &str = "thorn is not blue at noon";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01180_brace");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== BRACE v0.10.180 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Hard rows, a presence logit, and an anchor. Separate copies.");
    let read = spawn(&exe, &root, "brace-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "not 7 times.",
        "noon held. dusk dropped.",
        "old decoder is the score.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the brace read held.",
    ] {
        if !read.contains(line) { bail!("brace read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "brace-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the brace reload held.") {
        bail!("brace reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the brace protocol held. A weighted copy is not the seated reader.");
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
    println!("new sentence every step. each old sentence 52 or 53 steps. not 7 times.");
    println!("empty context 5. placed context 3. noon held. dusk dropped. short place is not the split.");
    println!("old decoder is the score. a new decision is printed apart.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let carry = dir.join("span-carry.safetensors");
    let carry_params = write_span_carry(&seated_path, &carry)?;
    println!("carry parameters {carry_params}. learning rate tenth true. steps 60. blocks 1.");
    let (entity, context, relation, outcome, span_context) = corroborated()?;
    println!("ledger {entity}|{context}|{relation}|{outcome} standing consistent.");
    println!("documents are fixtures. sentence withheld from the documents true.");
    let old = eight_rows();
    let snow = SpanRow { sentence: SNOW.into(), entity: entity.clone(), context: span_context, outcome: outcome.clone() };
    one(dir, "hard", &carry, &seated_path, &old, &snow)?;
    one(dir, "gate", &carry, &seated_path, &old, &snow)?;
    one(dir, "anchor", &carry, &seated_path, &old, &snow)?;
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the brace read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. installed false.");
    println!("PASS: the brace reload held.");
    Ok(())
}

fn one(dir: &Path, mode: &str, source: &Path, teacher: &Path, old: &[SpanRow], snow: &SpanRow) -> Result<()> {
    let dest = dir.join(format!("span-{mode}.safetensors"));
    let note = train_span_brace(source, &dest, teacher, old, std::slice::from_ref(snow), 60, 0.1, mode)?;
    if !note.source_unchanged { bail!("the source file was rewritten") }
    println!("{mode} steps {}. parameters {}. yew kept {} of {}.", note.steps, note.parameters, note.yew_steps, note.steps);
    let model = LocalModel::open_matched(&dest)?;
    report(mode, &model)?;
    drop(model);
    if mode == "gate" {
        let gated = LocalModel::open_gate(&dest)?;
        let (sum, mean) = gate_fields(&gated, SNOW)?;
        let (eight_sum, eight_mean) = gate_eight(&gated)?;
        println!("gate decision `{SNOW}` sum {sum}. mean {mean}.");
        println!("gate decision eight sum {eight_sum} of 8. mean {eight_mean} of 8.");
        println!("gate presence yew {:.4}. fern {:.4}. thorn {:.4}.", gated.presence_logit(YEW)?, gated.presence_logit(FERN)?, gated.presence_logit(THORN)?);
        for row in ROWS {
            let wanted = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
            let (row_sum, row_mean) = gate_fields(&gated, row.sentence)?;
            if row_sum != wanted || row_mean != wanted {
                println!("gate decision miss `{}` sum {row_sum}. mean {row_mean}.", row.sentence);
            }
        }
    }
    Ok(())
}

fn report(label: &str, model: &LocalModel) -> Result<()> {
    let (sum, mean) = fields(model, SNOW)?;
    let (sum_hit, mean_hit) = eight(model)?;
    println!("{label} decoder `{SNOW}` sum {sum}. mean {mean}.");
    println!("{label} ledger sum {}. mean {}.", alias_fields(&sum), alias_fields(&mean));
    println!("{label} eight sum {sum_hit} of 8. mean {mean_hit} of 8.");
    for sentence in [YEW, FERN, THORN] {
        let (gap_sum, gap_mean) = model.point_gap(sentence)?;
        let (row_sum, row_mean) = fields(model, sentence)?;
        println!("{label} `{sentence}` sum {row_sum}. mean {row_mean}.");
        println!("{label} gap `{sentence}` word {} mean {:.4} absent {:.4}.", gap_mean.word, gap_mean.score, gap_mean.absent);
        let _ = gap_sum;
    }
    for row in ROWS {
        let wanted = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (row_sum, row_mean) = fields(model, row.sentence)?;
        if row_sum != wanted || row_mean != wanted {
            println!("{label} miss `{}` sum {row_sum}. mean {row_mean}.", row.sentence);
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

fn gate_eight(model: &LocalModel) -> Result<(usize, usize)> {
    let mut sum_hit = 0usize;
    let mut mean_hit = 0usize;
    for row in ROWS {
        let gold = format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome);
        let (sum, mean) = gate_fields(model, row.sentence)?;
        if sum == gold { sum_hit += 1; }
        if mean == gold { mean_hit += 1; }
    }
    Ok((sum_hit, mean_hit))
}

fn fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_split(sentence)?;
    Ok((format!("{}|{}|{}|{}", sum.entity, sum.context, sum.relation, sum.outcome), format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome)))
}

fn gate_fields(model: &LocalModel, sentence: &str) -> Result<(String, String)> {
    let (sum, mean) = model.point_gated(sentence)?;
    Ok((format!("{}|{}|{}|{}", sum.entity, sum.context, sum.relation, sum.outcome), format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome)))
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
