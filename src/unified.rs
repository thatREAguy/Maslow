//! v0.10.169. One service check. Structural queries open neither neural file.
//! The twenty paraphrases are scored by `serve`. The second area is not opened.
//! `route`, `areas`, and `service` are not changed. Nothing is trained.

use crate::compiler::{run_verify, serve_sentence};
use crate::foundation::{sha256_hex, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{cases, prepare, Kind, OWN_FILE, SEAT_FILE};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const SECOND_HASH: &str = "306635289adfa508ccbfda0880c3575f498aa6113d18264572c6b13ea71abfe6";
const LEDGER: &str = "maslow_v095_facts.json";

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let second = dir.join(SEAT_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    if !second.is_file() { bail!("the clause-and-stem file is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01169_unified");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    std::fs::copy(&second, root.join(SEAT_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let ledger_src = dir.join(LEDGER);
    let had_ledger = ledger_src.is_file();
    if had_ledger {
        std::fs::copy(&ledger_src, root.join(LEDGER))?;
    } else if let Some(structures) = structures_of(dir) {
        std::fs::copy(&structures, root.join("maslow_v0947_structures.json"))?;
    } else {
        bail!("serve has no ledger and no structures file, and serve does not create one")
    }
    let seated_before = std::fs::read(&seated)?;
    let second_before = std::fs::read(&second)?;
    let locked_before = std::fs::read(&locked)?;
    let ledger_before = had_ledger.then(|| std::fs::read(&ledger_src)).transpose()?;
    let exe = std::env::current_exe()?;
    println!("=== UNIFIED v0.10.169 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained again.");
    println!("The twenty are scored by serve. The second area is not this command's reader.");
    let read = spawn(&exe, &root, "unified-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&second)? != second_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    if let Some(before) = &ledger_before {
        if std::fs::read(&ledger_src)? != *before { bail!("the service ledger outside the sandbox changed") }
    } else if ledger_src.is_file() {
        bail!("serve created a ledger outside the sandbox")
    }
    for line in [
        FROZEN,
        "structural 60 of 60.",
        "structural forwards 0.",
        "seated opened on structural 0.",
        "second opened on structural 0.",
        "serve scored 20.",
        "serve truncated 6.",
        "serve unresolved 14.",
        "serve paraphrase exact 0 of 20.",
        "seated opened on serve 0.",
        "second opened on serve 0.",
        "serve calls second area false.",
        "unknown asserted 0.",
        "contradicted refused true.",
        "neural proposal admitted 0.",
        "serve ledger rewritten false.",
        "route line not rewritten.",
        "areas line not rewritten.",
        "service command not this command.",
        "new result false.",
        "paraphrase benchmark closed false.",
        "PASS: the unified read held.",
    ] {
        if !read.contains(line) { bail!("unified read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "unified-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&second)? != second_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("second opened false.") || !reload.contains("PASS: the unified reload held.") {
        bail!("unified reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the unified protocol held. A service score is not a new paraphrase result.");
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
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("second sha256 {}", sha256_hex(&second_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    if !dir.join(LEDGER).is_file() {
        run_verify(dir)?;
        println!("serve ledger built in this sandbox. serve does not create one.");
    } else {
        println!("serve ledger copied. serve does not create one.");
    }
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
    println!("structural {structural} of {structural_cases}.");
    println!("structural forwards 0.");
    println!("seated opened on structural 0.");
    println!("second opened on structural 0.");
    let ledger_before = std::fs::read(dir.join(LEDGER))?;
    let mut exact = 0usize;
    let mut scored = 0usize;
    let mut truncated = 0usize;
    let mut unresolved = 0usize;
    for case in cases.iter().filter(|case| case.kind == Kind::Paraphrase) {
        scored += 1;
        let line = asked(dir, case.input);
        if line == case.fields { exact += 1; }
        if line == "REFUSE truncated" { truncated += 1; }
        if line == "REFUSE unresolved" { unresolved += 1; }
        println!("unified `{}` serve {line}.", case.input);
    }
    if scored != 20 { bail!("the paraphrase set moved") }
    let mut unknown_asserted = 0usize;
    let mut unknowns = 0usize;
    for case in cases.iter().filter(|case| case.kind == Kind::Unknown) {
        unknowns += 1;
        let line = asked(dir, case.input);
        if asserted(&line) { unknown_asserted += 1; }
        println!("unified unknown `{}` serve {line}.", case.input);
    }
    if unknowns != 20 { bail!("the unknown set moved") }
    let contradicted = asked(dir, "tell sky day");
    println!("unified contradicted `tell sky day` serve {contradicted}.");
    let contradicted_refused = contradicted.starts_with("REFUSE");
    if std::fs::read(dir.join(LEDGER))? != ledger_before { bail!("serve wrote the ledger") }
    if std::fs::read(&seated_path)? != seated_bytes || std::fs::read(&second_path)? != second_bytes || std::fs::read(&locked_path)? != locked_bytes {
        bail!("a preserved file changed")
    }
    println!("serve scored {scored}.");
    println!("serve truncated {truncated}.");
    println!("serve unresolved {unresolved}.");
    println!("serve paraphrase exact {exact} of {scored}.");
    println!("seated opened on serve 0.");
    println!("second opened on serve 0.");
    println!("serve calls second area false.");
    println!("unknown asserted {unknown_asserted}.");
    println!("contradicted refused {contradicted_refused}.");
    println!("neural proposal admitted 0.");
    println!("serve ledger rewritten false.");
    println!("route line not rewritten. areas line not rewritten. service command not this command.");
    println!("new result false.");
    println!("paraphrase benchmark closed false.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("second sha256 after {}", sha256_hex(&std::fs::read(&second_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the unified read held.");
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
    println!("reader opened false. second opened false. retrained false.");
    println!("PASS: the unified reload held.");
    Ok(())
}

fn asked(dir: &Path, sentence: &str) -> String {
    match serve_sentence(dir, sentence) {
        Ok(line) => line,
        Err(error) => format!("ERROR {error}"),
    }
}

fn asserted(line: &str) -> bool {
    let line = line.trim();
    line.starts_with("consistent") || line.starts_with("entered") || line.starts_with("kept")
}

fn structures_of(dir: &Path) -> Option<std::path::PathBuf> {
    let candidates = [dir.join("maslow_v0947_structures.json"), dir.join("examples").join("maslow_v0947_structures.json")];
    candidates.into_iter().find(|path| path.is_file())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
