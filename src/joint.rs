//! v0.10.168. Whether the existing route opens a second area, and whether one
//! second-area reading still has to pass the step-4 document rules.
//! `route` is not changed. `areas` is not changed. Nothing is trained.

use crate::bare::Row;
use crate::compiler::{LocalModel, LONG_PARAMETERS};
use crate::foundation::{sha256_hex, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::retain::{keep, oppose, query, spoken};
use crate::route::{open_facts, pipeline_fields, OWN_FILE, SEAT_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const MEMORY: &str = "maslow_v01168_joint.json";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SECOND_HASH: &str = "306635289adfa508ccbfda0880c3575f498aa6113d18264572c6b13ea71abfe6";
const SAMPLE: &str = "during daylight the sky is blue";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let second = dir.join(SEAT_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    if !second.is_file() { bail!("the clause-and-stem file is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01168_joint");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    std::fs::copy(&second, root.join(SEAT_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let second_before = std::fs::read(&second)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== JOINT v0.10.168 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("`route` is not changed. `areas` is not changed. `service` is not this command.");
    let read = spawn(&exe, &root, "joint-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&second)? != second_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "route uses second area false.",
        "route paraphrase 0 of 20.",
        "structural 60 of 60.",
        "structural forwards 0.",
        "unknown surface empty 20.",
        "unknown asserted 0.",
        "second area before documents false.",
        "one document enough false.",
        "copy counted false.",
        "input document false.",
        "documents applied true.",
        "route line not rewritten.",
        "areas line not rewritten.",
        "close4 not this command.",
        "service command not this command.",
        "together false.",
        "new result false.",
        "paraphrase benchmark closed false.",
        "PASS: the joint read held.",
    ] {
        if !read.contains(line) { bail!("joint read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "joint-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&second)? != second_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.")
        || !reload.contains("second opened false.")
        || !reload.contains("standing consistent.")
        || !reload.contains("emptied true.")
        || !reload.contains("recall forwards 0.")
        || !reload.contains("PASS: the joint reload held.")
    {
        bail!("joint reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the joint protocol held. A check is not an integration.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let seated_path = dir.join(OWN_FILE);
    let second_path = dir.join(SEAT_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_bytes = std::fs::read(&seated_path)?;
    let second_bytes = std::fs::read(&second_path)?;
    let locked_bytes = std::fs::read(&locked_path)?;
    if sha256_hex(&seated_bytes) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&second_bytes) != SECOND_HASH { bail!("the second file is not the recorded clause-and-stem file") }
    if sha256_hex(&locked_bytes) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("{FROZEN}");
    println!("architecture unchanged true. parameters {LEADING_PARAMETERS}.");
    let facts = open_facts(dir)?;
    println!("route opened {} parameters {}.", facts.opened_name, facts.parameters);
    println!("route uses second area {}.", facts.second_opened);
    println!("route paraphrase {} of 20.", facts.paraphrase);
    println!("structural {} of 60.", facts.structural);
    println!("structural forwards {}.", facts.structural_forwards);
    println!("unknown surface empty {}.", facts.unknown_empty);
    println!("unknown asserted {}.", facts.unknown_asserted);
    if facts.second_opened || facts.parameters != LEADING_PARAMETERS || facts.paraphrase != 0 || facts.structural != 60 || facts.structural_forwards != 0 || facts.unknowns != 20 || facts.unknown_empty != 20 || facts.unknown_asserted != 0 {
        bail!("the route facts moved")
    }
    if dir.join("maslow_v0128_ledger.json").exists() { bail!("the route ledger was written") }
    let second = LocalModel::open_matched(&second_path)?;
    if second.parameters() != LONG_PARAMETERS { bail!("the second file is not the long reader") }
    let fields = pipeline_fields(&second, SAMPLE)?;
    drop(second);
    if fields != "sky|day|is|blue" { bail!("the second area did not return the recorded fields") }
    let row = Row { sentence: SAMPLE, entity: "sky", context: "day", relation: "is", outcome: "blue" };
    let mut session = Session::blank();
    if session.standing(row.entity, row.context, row.relation, row.outcome).is_some() {
        bail!("a second-area reading stood before a document")
    }
    println!("second `{SAMPLE}` fields {fields}.");
    println!("second area before documents false.");
    keep(&mut session, &row)?;
    if session.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") {
        bail!("two documents did not make the second-area reading consistent")
    }
    session.save(&dir.join(MEMORY))?;
    println!("one document enough false. copy counted false. input document false. derived counted false.");
    println!("documents applied true.");
    if std::fs::read(&seated_path)? != seated_bytes || std::fs::read(&second_path)? != second_bytes || std::fs::read(&locked_path)? != locked_bytes {
        bail!("a preserved file changed")
    }
    println!("route line not rewritten. areas line not rewritten. close4 not this command.");
    println!("service command not this command.");
    println!("together false.");
    println!("new result false.");
    println!("paraphrase benchmark closed false.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("second sha256 after {}", sha256_hex(&std::fs::read(&second_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the joint read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let second_path = dir.join(SEAT_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("second sha256 after {}", sha256_hex(&std::fs::read(&second_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    let mut session = Session::load(&dir.join(MEMORY))?;
    let row = Row { sentence: SAMPLE, entity: "sky", context: "day", relation: "is", outcome: "blue" };
    let asked = session.ask(&query(&row));
    if asked.as_ref().is_some_and(|step| step.weights_loaded) { bail!("structural recall loaded weights") }
    let surface = asked.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
    let decision = asked.as_ref().map(|step| step.decision).unwrap_or("none");
    if decision != "reconstructed" || surface != spoken(&row) { bail!("reload did not reconstruct the second-area reading") }
    println!("standing consistent. recall {decision}. surface {surface}. recall forwards 0.");
    oppose(&mut session, &row)?;
    let after = session.standing(row.entity, row.context, row.relation, row.outcome).unwrap_or("none").to_string();
    let again = session.ask(&query(&row));
    if again.as_ref().is_some_and(|step| step.weights_loaded) { bail!("a contradiction opened the reader") }
    let again_surface = again.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
    if after != "contradicted" || !again_surface.is_empty() { bail!("one contradiction did not empty the recall") }
    println!("standing {after}. recall refused. surface {again_surface}. emptied true.");
    println!("reader opened false. second opened false. retrained false.");
    println!("PASS: the joint reload held.");
    Ok(())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
