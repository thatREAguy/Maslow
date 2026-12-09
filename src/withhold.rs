//! v0.10.171. Documents only. No labeled field row. The test sentence is withheld.
//! The copy is not trained, because every weight trainer requires a span target.
//! Nothing is installed. The window stays 32. The second area is not opened.

use crate::compiler::{checkpoint_layout, LocalModel};
use crate::foundation::{sha256_hex, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{same_fields, OWN_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const WINDOW: usize = 32;
const COPY: &str = "maslow_v01171_withhold.safetensors";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const WITHHELD: &str = "during daylight the sky is blue";
const WITHHELD_GOLD: &str = "sky|day|is|blue";
const KNOWN: &str = "chert is gray";
const KNOWN_GOLD: &str = "chert||is|gray";
const DOC_A: &str = "alpha account\ndaylight is a time\nthe sky has a color then\nthe color named apart from the sentence is blue\n";
const DOC_B: &str = "beta account\na second witness\ndaylight again\nsky again\nblue again\n";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01171_withhold");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== WITHHOLD v0.10.171 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Documents only. The withheld sentence is not a lesson row. Scale is not this command.");
    let read = spawn(&exe, &root, "withhold-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "window unchanged true.",
        "second opened false.",
        "labeled rows false.",
        "span target false.",
        "gold not the lesson.",
        "weight trainer called false.",
        "weights moved false.",
        "withheld miss true.",
        "withheld miss moved false.",
        "known exact true.",
        "known regressed false.",
        "new field false.",
        "installed false.",
        "copy not seated.",
        "autonomous learning false.",
        "scale not run.",
        "PASS: the withhold read held.",
    ] {
        if !read.contains(line) { bail!("withhold read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "withhold-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("weights moved false.") || !reload.contains("PASS: the withhold reload held.") {
        bail!("withhold reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the withhold protocol held. A document is not a trained row.");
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
    if blocks != 1 || window != WINDOW { bail!("the seated architecture moved") }
    if WITHHELD.len() > WINDOW || KNOWN.len() > WINDOW { bail!("a measured sentence leaves the window") }
    if DOC_A.contains(WITHHELD) || DOC_B.contains(WITHHELD) || DOC_A.contains(KNOWN) || DOC_B.contains(KNOWN) {
        bail!("a document contains a measured sentence")
    }
    if DOC_A.contains('|') || DOC_B.contains('|') || DOC_A == DOC_B { bail!("a document is a field row or a copy") }
    println!("{FROZEN}");
    println!("architecture unchanged true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("window unchanged true.");
    println!("second opened false.");
    println!("labeled rows false. span target false. gold not the lesson.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let before = LocalModel::open_matched(&seated_path)?;
    if before.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let withheld_before = fields_of(&before, WITHHELD)?;
    let known_before = fields_of(&before, KNOWN)?;
    if same_fields(&withheld_before, WITHHELD_GOLD) { bail!("the withheld sentence is no longer a miss") }
    if !same_fields(&known_before, KNOWN_GOLD) { bail!("the known row is no longer exact") }
    drop(before);
    let copy_path = dir.join(COPY);
    std::fs::copy(&seated_path, &copy_path)?;
    let copy_bytes = std::fs::read(&copy_path)?;
    if copy_bytes != seated_bytes { bail!("the copy was not the seated file") }
    println!("weight trainer called false. steps 0.");
    println!("weights moved false.");
    let after = LocalModel::open_matched(&copy_path)?;
    let withheld_after = fields_of(&after, WITHHELD)?;
    let known_after = fields_of(&after, KNOWN)?;
    drop(after);
    if withheld_after != withheld_before { bail!("the withheld fields moved without a trainer") }
    if known_after != known_before { bail!("the known fields moved without a trainer") }
    let mut session = Session::blank();
    if session.note_bound(DOC_A.as_bytes(), &[]).is_some() { bail!("an empty document created a record") }
    if session.note_bound(DOC_B.as_bytes(), &[]).is_some() { bail!("the second empty document created a record") }
    if session.standing("sky", "day", "is", "blue").is_some() { bail!("a document induced a field") }
    if std::fs::read(&seated_path)? != seated_bytes || std::fs::read(&locked_path)? != locked_bytes || std::fs::read(&copy_path)? != copy_bytes {
        bail!("a file changed after the read")
    }
    println!("withheld `{WITHHELD}` before {withheld_before}.");
    println!("withheld miss true.");
    println!("withheld miss moved false.");
    println!("known `{KNOWN}` before {known_before}.");
    println!("known exact true.");
    println!("known regressed false.");
    println!("documents 2. sentence withheld true. pipe row false.");
    println!("new field false. two-document gate not reached.");
    println!("installed false. copy not seated.");
    println!("autonomous learning false.");
    println!("scale not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the withhold read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let copy_path = dir.join(COPY);
    if std::fs::read(&copy_path)? != std::fs::read(&seated_path)? { bail!("the copy diverged") }
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. weights moved false. retrained false.");
    println!("PASS: the withhold reload held.");
    Ok(())
}

fn fields_of(model: &LocalModel, sentence: &str) -> Result<String> {
    let (_sum, mean) = model.point_split(sentence)?;
    Ok(format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome))
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
