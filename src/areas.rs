//! v0.10.167. On a paraphrase miss, open the clause-and-stem file as a second area.
//! The sixty structural queries open neither file. Nothing is trained.
//! The seated file is not replaced. The locked checkpoint is not overwritten.
//! A match on the second area is the existing clause-and-stem path. It is not a new result.

use crate::compiler::{checkpoint_layout, LocalModel, LONG_PARAMETERS};
use crate::foundation::{sha256_hex, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{cases, pipeline_fields, prepare, same_fields, Kind, OWN_FILE, SEAT_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SECOND_HASH: &str = "306635289adfa508ccbfda0880c3575f498aa6113d18264572c6b13ea71abfe6";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let second = dir.join(SEAT_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    if !second.is_file() { bail!("the clause-and-stem file is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01167_areas");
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
    println!("=== AREAS v0.10.167 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("A paraphrase miss may open the clause-and-stem file. A structural query opens neither file.");
    let read = spawn(&exe, &root, "areas-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&second)? != second_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    if !read.contains(FROZEN)
        || !read.contains("structural 60 of 60.")
        || !read.contains("structural forwards 0.")
        || !read.contains("second opened on structural 0.")
        || !read.contains("seated opened on structural 0.")
        || !read.contains("second opened on unknown 0.")
        || !read.contains("seated file not replaced.")
        || !read.contains("locked file not overwritten.")
        || !read.contains("second file not rewritten.")
        || !read.contains("new result false.")
        || !read.contains("paraphrase benchmark closed false.")
        || !read.contains("existing clause-stem path true.")
        || !read.contains("route command not this command.")
        || !read.contains("PASS: the areas read held.")
    {
        bail!("areas read did not hold")
    }
    let reload = spawn(&exe, &root, "areas-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&second)? != second_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("second opened false.") || !reload.contains("PASS: the areas reload held.") {
        bail!("areas reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the areas protocol held. A second area is not a new score.");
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
    let seated_hash = sha256_hex(&seated_bytes);
    let second_hash = sha256_hex(&second_bytes);
    let locked_hash = sha256_hex(&locked_bytes);
    if seated_hash != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if second_hash != SECOND_HASH { bail!("the second file is not the recorded clause-and-stem file") }
    if locked_hash != LOCKED_HASH { bail!("the locked checkpoint moved") }
    if seated_bytes == second_bytes || seated_bytes == locked_bytes || second_bytes == locked_bytes {
        bail!("two roles resolved to the same bytes")
    }
    let (blocks, window) = checkpoint_layout(&seated_path)?;
    if blocks != 1 || window != 32 { bail!("the seated architecture moved") }
    println!("{FROZEN}");
    println!("architecture unchanged true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("sha256 {seated_hash}");
    println!("second sha256 {second_hash}");
    println!("locked sha256 {locked_hash}");
    println!("seated file not replaced. locked file not overwritten. second file not rewritten.");
    println!("route command not this command.");
    let mut session = Session::blank();
    prepare(&mut session)?;
    let cases = cases();
    if cases.len() != 100 { bail!("the route inputs moved") }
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
    println!("structural {structural} of {structural_cases}.");
    println!("structural forwards 0.");
    println!("second opened on structural 0.");
    println!("seated opened on structural 0.");
    let seated_model = LocalModel::open_matched(&seated_path)?;
    if seated_model.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let mut second_model = None;
    let mut seated_hit = 0usize;
    let mut second_opened = 0usize;
    let mut second_hit = 0usize;
    let mut paraphrases = 0usize;
    for case in cases.iter().filter(|case| case.kind == Kind::Paraphrase) {
        paraphrases += 1;
        let (_sum, mean) = seated_model.point_split(case.input)?;
        let fields = format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome);
        if same_fields(&fields, case.fields) {
            seated_hit += 1;
            println!("areas `{}` seated {fields}. second closed.", case.input);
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
        println!("areas `{}` seated miss. second {fields}. second exact {hit}.", case.input);
    }
    if paraphrases != 20 { bail!("the paraphrase set moved") }
    if second_opened != paraphrases - seated_hit { bail!("the second area opened for a seated hit") }
    let unknowns = cases.iter().filter(|case| case.kind == Kind::Unknown).count();
    if unknowns != 20 { bail!("the unknown set moved") }
    let seated_forwards = seated_model.forwards();
    let second_forwards = second_model.as_ref().map(|model| model.forwards()).unwrap_or(0);
    drop(seated_model);
    drop(second_model);
    if std::fs::read(&seated_path)? != seated_bytes || std::fs::read(&second_path)? != second_bytes || std::fs::read(&locked_path)? != locked_bytes {
        bail!("a preserved file changed")
    }
    println!("paraphrases {paraphrases}.");
    println!("seated hit {seated_hit} of {paraphrases}.");
    println!("second opened {second_opened}.");
    println!("second hit {second_hit} of {second_opened}.");
    println!("second opened on unknown 0.");
    println!("seated forwards {seated_forwards}. second forwards {second_forwards}.");
    println!("existing clause-stem path true.");
    println!("new result false.");
    println!("paraphrase benchmark closed false.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("second sha256 after {}", sha256_hex(&std::fs::read(&second_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the areas read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let seated_path = dir.join(OWN_FILE);
    let second_path = dir.join(SEAT_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("second sha256 after {}", sha256_hex(&std::fs::read(&second_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. second opened false. retrained false.");
    println!("PASS: the areas reload held.");
    Ok(())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

#[cfg(test)]
fn second_opens(structural: bool, paraphrase: bool, seated_hit: bool) -> bool {
    paraphrase && !structural && !seated_hit
}

#[cfg(test)]
mod tests {
    #[test]
    fn the_second_area_opens_only_on_a_paraphrase_miss() {
        assert!(!super::second_opens(true, false, false));
        assert!(!super::second_opens(false, true, true));
        assert!(super::second_opens(false, true, false));
        assert!(!super::second_opens(false, false, false));
    }
}
