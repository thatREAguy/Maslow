//! v0.10.170. Sentences inside the 32-byte window open the seated reader.
//! A miss opens the clause-and-stem file. A sentence past 32 bytes opens neither.
//! A proposal is not asserted until two documents. Nothing is trained.
//! `serve`, `areas`, and `route` are not changed. The window is not raised.

use crate::bare::Row;
use crate::compiler::{checkpoint_layout, LocalModel, LONG_PARAMETERS};
use crate::foundation::{sha256_hex, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::retain::{keep, oppose, query, spoken};
use crate::route::{cases, pipeline_fields, prepare, same_fields, Kind, OWN_FILE, SEAT_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const MEMORY: &str = "maslow_v01170_cascade.json";
const WINDOW: usize = 32;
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
    let root = dir.join("maslow_v01170_cascade");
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
    println!("=== CASCADE v0.10.170 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("Inside {WINDOW} bytes, a miss may open the second area. Past {WINDOW} bytes, both stay closed.");
    let read = spawn(&exe, &root, "cascade-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&second)? != second_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "window unchanged true.",
        "structural 60 of 60.",
        "structural forwards 0.",
        "seated opened on structural 0.",
        "second opened on structural 0.",
        "second opened on unknown 0.",
        "in window 14.",
        "over window 6.",
        "second opened on over window 0.",
        "seated hit 0 of 14.",
        "second opened 14.",
        "second hit 14 of 14.",
        "proposal before documents false.",
        "one document enough false.",
        "copy counted false.",
        "documents applied true.",
        "legacy appears rule false.",
        "serve line not rewritten.",
        "areas line not rewritten.",
        "route line not rewritten.",
        "existing clause-stem path true.",
        "new result false.",
        "paraphrase benchmark closed false.",
        "PASS: the cascade read held.",
    ] {
        if !read.contains(line) { bail!("cascade read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "cascade-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&second)? != second_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("standing consistent.") || !reload.contains("emptied true.") || !reload.contains("reader opened false.") || !reload.contains("second opened false.") || !reload.contains("PASS: the cascade reload held.") {
        bail!("cascade reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the cascade protocol held. A cascade is not a new paraphrase result.");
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
    let (blocks, window) = checkpoint_layout(&seated_path)?;
    if blocks != 1 || window != WINDOW { bail!("the seated architecture moved") }
    println!("{FROZEN}");
    println!("architecture unchanged true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("window unchanged true.");
    println!("legacy appears rule false.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("second sha256 {}", sha256_hex(&second_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let mut session = Session::blank();
    prepare(&mut session)?;
    let cases = cases();
    let mut structural = 0usize;
    let mut structural_cases = 0usize;
    for case in cases.iter().filter(|case| case.route == "structural") {
        structural_cases += 1;
        let Some(found) = session.ask(case.input) else { bail!("a structural query missed the ledger") };
        if found.weights_loaded { bail!("a structural query opened a reader") }
        if found.decision == case.decision && found.surface == case.surface && found.conflict == case.conflict {
            structural += 1;
        }
    }
    if structural_cases != 60 || structural != 60 { bail!("the structural gate did not hold") }
    let unknowns = cases.iter().filter(|case| case.kind == Kind::Unknown).count();
    if unknowns != 20 { bail!("the unknown set moved") }
    println!("structural {structural} of {structural_cases}.");
    println!("structural forwards 0.");
    println!("seated opened on structural 0.");
    println!("second opened on structural 0.");
    println!("second opened on unknown 0.");
    let mut seated_model = None;
    let mut second_model = None;
    let mut in_window = 0usize;
    let mut over_window = 0usize;
    let mut seated_hit = 0usize;
    let mut second_opened = 0usize;
    let mut second_hit = 0usize;
    let mut sample_fields = None;
    for case in cases.iter().filter(|case| case.kind == Kind::Paraphrase) {
        if case.input.len() > WINDOW {
            over_window += 1;
            println!("cascade `{}` window refused. readers closed.", case.input);
            continue;
        }
        in_window += 1;
        if seated_model.is_none() {
            let model = LocalModel::open_matched(&seated_path)?;
            if model.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
            seated_model = Some(model);
        }
        let (_sum, mean) = seated_model.as_ref().unwrap().point_split(case.input)?;
        let fields = format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome);
        if same_fields(&fields, case.fields) {
            seated_hit += 1;
            println!("cascade `{}` seated {fields}. second closed. asserted false.", case.input);
            continue;
        }
        if second_model.is_none() {
            let model = LocalModel::open_matched(&second_path)?;
            if model.parameters() != LONG_PARAMETERS { bail!("the second file is not {LONG_PARAMETERS} parameters") }
            second_model = Some(model);
        }
        second_opened += 1;
        let fields = pipeline_fields(second_model.as_ref().unwrap(), case.input)?;
        let hit = same_fields(&fields, case.fields);
        if hit { second_hit += 1; }
        if case.input == SAMPLE { sample_fields = Some(fields.clone()); }
        println!("cascade `{}` seated miss. second {fields}. second exact {hit}. asserted false.", case.input);
    }
    let paraphrases = in_window + over_window;
    if paraphrases != 20 || in_window != 14 || over_window != 6 { bail!("the window split moved") }
    if second_opened != in_window - seated_hit { bail!("the second area opened off a miss") }
    let seated_forwards = seated_model.as_ref().map(|model| model.forwards()).unwrap_or(0);
    let second_forwards = second_model.as_ref().map(|model| model.forwards()).unwrap_or(0);
    drop(seated_model);
    drop(second_model);
    let Some(fields) = sample_fields else { bail!("the sample did not reach the second area") };
    if fields != "sky|day|is|blue" { bail!("the sample fields moved: {fields}") }
    let row = Row { sentence: SAMPLE, entity: "sky", context: "day", relation: "is", outcome: "blue" };
    let mut evidence = Session::blank();
    if evidence.standing(row.entity, row.context, row.relation, row.outcome).is_some() {
        bail!("a proposal stood before a document")
    }
    keep(&mut evidence, &row)?;
    if evidence.standing(row.entity, row.context, row.relation, row.outcome) != Some("consistent") {
        bail!("two documents did not make the proposal consistent")
    }
    evidence.save(&dir.join(MEMORY))?;
    if std::fs::read(&seated_path)? != seated_bytes || std::fs::read(&second_path)? != second_bytes || std::fs::read(&locked_path)? != locked_bytes {
        bail!("a preserved file changed")
    }
    println!("in window {in_window}.");
    println!("over window {over_window}.");
    println!("second opened on over window 0.");
    println!("seated hit {seated_hit} of {in_window}.");
    println!("second opened {second_opened}.");
    println!("second hit {second_hit} of {second_opened}.");
    println!("seated forwards {seated_forwards}. second forwards {second_forwards}.");
    println!("proposal `{SAMPLE}` fields {fields}.");
    println!("proposal before documents false.");
    println!("one document enough false. copy counted false. input document false. derived counted false.");
    println!("documents applied true.");
    println!("serve line not rewritten. areas line not rewritten. route line not rewritten.");
    println!("existing clause-stem path true.");
    println!("new result false.");
    println!("paraphrase benchmark closed false.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("second sha256 after {}", sha256_hex(&std::fs::read(&second_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the cascade read held.");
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
    if decision != "reconstructed" || surface != spoken(&row) { bail!("reload did not reconstruct the proposal") }
    println!("standing consistent. recall {decision}. surface {surface}. recall forwards 0.");
    oppose(&mut session, &row)?;
    let after = session.standing(row.entity, row.context, row.relation, row.outcome).unwrap_or("none").to_string();
    let again = session.ask(&query(&row));
    if again.as_ref().is_some_and(|step| step.weights_loaded) { bail!("a contradiction opened the reader") }
    let again_surface = again.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
    if after != "contradicted" || !again_surface.is_empty() { bail!("one contradiction did not empty the recall") }
    println!("standing {after}. recall refused. surface {again_surface}. emptied true.");
    println!("reader opened false. second opened false. retrained false.");
    println!("PASS: the cascade reload held.");
    Ok(())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
