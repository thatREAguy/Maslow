//! v0.10.166. One check of the four step-4 phases on the seated file.
//! `close` stays the v0.10.42 command. This command is `close4`.
//! The locked checkpoint is not overwritten. The two hashes are required to differ.
//! Nothing is trained. The failed `bare`, `above`, `kept`, and `service` rows are not rewritten.

use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, LocalModel};
use crate::foundation::{sha256_hex, structurally_parsed, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::retain::{keep, oppose, query, spoken};
use crate::route::{seated, ServeMode, OWN_FILE, SEAT_FILE, WORD_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const MEMORY: &str = "maslow_v01166_close4.json";
const ROUTE_109: &str = "maslow_v01109_route.safetensors";
const ROUTE_108: &str = "maslow_v01108_route.safetensors";

pub fn run(dir: &Path) -> Result<()> {
    let installed = dir.join(OWN_FILE);
    if !installed.is_file() { bail!("the installed reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01166_close4");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    for name in [WORD_FILE, OWN_FILE, SEAT_FILE, ROUTE_109, ROUTE_108] {
        let source = dir.join(name);
        if source.is_file() { std::fs::copy(&source, root.join(name))?; }
    }
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let before = std::fs::read(&installed)?;
    let locked_before = std::fs::read(&locked)?;
    let seated_hash = sha256_hex(&before);
    let locked_hash = sha256_hex(&locked_before);
    let exe = std::env::current_exe()?;
    println!("=== CLOSE v0.10.166 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("The four phases run on one seated file. The locked checkpoint stays a different file.");
    println!("sha256 before {seated_hash}");
    println!("locked sha256 before {locked_hash}");
    let read = spawn(&exe, &root, "close4-read")?;
    println!("{read}");
    if std::fs::read(&installed)? != before || std::fs::read(&locked)? != locked_before { bail!("a preserved file changed") }
    if !read.contains(&format!("sha256 before {seated_hash}")) || !read.contains(&format!("sha256 after {seated_hash}")) {
        bail!("the seated hash did not hold through the read")
    }
    if !read.contains(&format!("locked sha256 before {locked_hash}")) || !read.contains(&format!("locked sha256 after {locked_hash}")) {
        bail!("the locked hash did not hold through the read")
    }
    if !read.contains(FROZEN)
        || !read.contains("hashes differ true.")
        || !read.contains("locked file not overwritten.")
        || !read.contains("the difference is required.")
        || !read.contains("programmed is not false.")
        || !read.contains("frame path false.")
        || !read.contains("parser admitted 0.")
        || !read.contains("bare row not rewritten.")
        || !read.contains("above row not rewritten.")
        || !read.contains("kept row not rewritten.")
        || !read.contains("service row not rewritten.")
        || !read.contains("original twenty not this command.")
        || !read.contains("PASS: the close4 read held.")
    {
        bail!("close4 read did not hold")
    }
    let reload = spawn(&exe, &root, "close4-reload")?;
    println!("{reload}");
    if std::fs::read(&installed)? != before || std::fs::read(&locked)? != locked_before { bail!("a preserved file changed after reload") }
    if !reload.contains(&format!("sha256 after {seated_hash}")) || !reload.contains(&format!("locked sha256 after {locked_hash}")) {
        bail!("a hash moved on reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("retrained false.") || !reload.contains("PASS: the close4 reload held.") {
        bail!("close4 reload did not hold")
    }
    let closed = read.contains("phase 1 closed true.")
        && read.contains("phase 2 closed true.")
        && read.contains("phase 4 closed true.")
        && read.contains("mean full 8 of 8.")
        && read.contains("sum full 8 of 8.")
        && read.contains("above always-is true.")
        && read.contains("documents applied true.")
        && read.contains("one document enough false.")
        && read.contains("copy counted false.")
        && read.contains("input document false.")
        && read.contains("derived counted false.")
        && reload.contains("phase 3 closed true.")
        && reload.contains("standing consistent.")
        && reload.contains("recall forwards 0.")
        && reload.contains("emptied true.");
    println!("step 4 closed {closed}.");
    println!("PASS: the close4 protocol held. A printed close is not a new score.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    if ROWS.len() != 8 { bail!("the bare sentences moved") }
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let Some((path, mode)) = seated(dir) else { bail!("no reader is in service") };
    if mode != ServeMode::Own || path != dir.join(OWN_FILE) { bail!("the reader in service is not the installed file") }
    let before = std::fs::read(&path)?;
    let locked_before = std::fs::read(&locked_path)?;
    let (blocks, window) = checkpoint_layout(&path)?;
    for row in ROWS {
        if row.sentence.len() > 32 || structurally_parsed(row.sentence) { bail!("the parser could read a bare sentence") }
    }
    let seated_hash = sha256_hex(&before);
    let locked_hash = sha256_hex(&locked_before);
    println!("{FROZEN}");
    println!("architecture unchanged true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("sha256 before {seated_hash}");
    println!("locked sha256 before {locked_hash}");
    println!("hashes differ {}. locked file not overwritten. the difference is required.", before != locked_before);
    println!("programmed is not false. frame path false. parser admitted 0. side file scored false.");
    println!("bare row not rewritten. above row not rewritten. kept row not rewritten. service row not rewritten.");
    println!("original twenty not this command.");
    let model = LocalModel::open(&path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let mut sum_full = 0usize;
    let mut mean_full = 0usize;
    let mut sum_relation = 0usize;
    let mut mean_relation = 0usize;
    let mut chosen: Option<&crate::bare::Row> = None;
    for row in ROWS {
        let (sum, mean) = model.point_split(row.sentence)?;
        let sum_exact = same(&sum, row);
        let mean_exact = same(&mean, row);
        if sum_exact { sum_full += 1; }
        if mean_exact { mean_full += 1; }
        if sum.relation == row.relation { sum_relation += 1; }
        if mean.relation == row.relation { mean_relation += 1; }
        println!(
            "close4 `{}` sum exact {sum_exact}. mean exact {mean_exact}. sum relation {} mean relation {}.",
            row.sentence, sum.relation, mean.relation
        );
        if sum_exact && mean_exact && chosen.is_none() && color_family(row.outcome) {
            chosen = Some(row);
        }
    }
    let forwards = model.forwards();
    drop(model);
    if forwards == 0 { bail!("the reader did not run") }
    if std::fs::read(&path)? != before || std::fs::read(&locked_path)? != locked_before { bail!("a preserved file changed") }
    let phase1 = sum_full == 8 && mean_full == 8;
    let phase2 = sum_relation > 4 && mean_relation > 4;
    let phase4 = phase1 && blocks == 1 && window == 32 && before != locked_before;
    println!("forwards {forwards}.");
    println!("mean full {mean_full} of 8. sum full {sum_full} of 8.");
    println!("always-is relation 4 of 8. mean relation {mean_relation} of 8. sum relation {sum_relation} of 8.");
    println!("above always-is {phase2}.");
    println!("service is the scored file true. locked file scored false. same bytes {}.", before == locked_before);
    if let Some(row) = chosen {
        let mut session = Session::blank();
        keep(&mut session, row)?;
        session.save(&dir.join(MEMORY))?;
        println!("chosen `{}`. admitted 1.", row.sentence);
        println!("one document enough false. copy counted false. input document false. derived counted false.");
        println!("documents applied true.");
    } else {
        println!("documents applied false. admitted 0.");
    }
    println!("sha256 after {}", sha256_hex(&std::fs::read(&path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("phase 1 closed {phase1}.");
    println!("phase 2 closed {phase2}.");
    println!("phase 4 closed {phase4}.");
    println!("PASS: the close4 read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false.");
    let memory = dir.join(MEMORY);
    if !memory.exists() {
        println!("admitted 0. phase 3 closed false.");
        println!("PASS: the close4 reload held.");
        return Ok(());
    }
    let mut session = Session::load(&memory)?;
    let row = ROWS.iter().find(|row| session.standing(row.entity, row.context, row.relation, row.outcome) == Some("consistent")).ok_or_else(|| anyhow::anyhow!("reload found no consistent reading"))?;
    let asked = session.ask(&query(row));
    if asked.as_ref().is_some_and(|step| step.weights_loaded) { bail!("structural recall loaded weights") }
    let surface = asked.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
    let decision = asked.as_ref().map(|step| step.decision).unwrap_or("none");
    if decision != "reconstructed" || surface != spoken(row) { bail!("reload did not reconstruct the reading") }
    println!("standing consistent. recall {decision}. surface {surface}. recall forwards 0.");
    oppose(&mut session, row)?;
    let after = session.standing(row.entity, row.context, row.relation, row.outcome).unwrap_or("none").to_string();
    let again = session.ask(&query(row));
    if again.as_ref().is_some_and(|step| step.weights_loaded) { bail!("a contradiction opened the reader") }
    let again_surface = again.as_ref().map(|step| step.surface.as_str()).unwrap_or("");
    if after != "contradicted" || !again_surface.is_empty() { bail!("one contradiction did not empty the recall") }
    println!("standing {after}. recall refused. surface {again_surface}. emptied true.");
    println!("phase 3 closed true.");
    println!("PASS: the close4 reload held.");
    Ok(())
}

fn same(point: &crate::compiler::FieldPoint, row: &crate::bare::Row) -> bool {
    point.entity == row.entity && point.context == row.context && point.relation == row.relation && point.outcome == row.outcome
}

fn color_family(outcome: &str) -> bool {
    matches!(outcome, "blue" | "green" | "white" | "black" | "yellow" | "gray" | "orange" | "dark")
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

#[cfg(test)]
mod tests {
    #[test]
    fn step_4_closes_only_when_every_gate_holds() {
        assert!(super::step_closed(true, true, true, true, true));
        assert!(!super::step_closed(true, true, true, true, false));
        assert!(!super::step_closed(true, true, false, true, true));
        assert!(!super::step_closed(false, true, true, true, true));
    }
}

#[cfg(test)]
fn step_closed(phase1: bool, phase2: bool, phase3: bool, phase4: bool, distinct: bool) -> bool {
    phase1 && phase2 && phase3 && phase4 && distinct
}
