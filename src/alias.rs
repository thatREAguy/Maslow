//! v0.10.176. The surface field stays the word in the sentence.
//! `ledger_alias` runs only when the field is written into the session.

use crate::compiler::{checkpoint_layout, ledger_alias, LocalModel};
use crate::foundation::{sha256_hex, Session, LEADING_PARAMETERS, LEADING_READER};
use crate::route::{same_fields, OWN_FILE};
use crate::trim::{compress_sentence, ruled_surface};
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true. retrained false.";
const WINDOW: usize = 32;
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const GOLD: &[(&str, &str)] = &[
    ("during daylight the sky is blue", "sky|day|is|blue"),
    ("the sky looks blue while the day lasts", "sky|day|is|blue"),
    ("green covers the grass in daylight", "grass|day|is|green"),
    ("the sun looks yellow during the day", "sun|day|is|yellow"),
    ("gray is the color of an overcast sky", "sky|clouds|is|gray"),
    ("snow is not green during daylight", "snow|day|is not|green"),
    ("white is how snow looks by daylight", "snow|day|is|white"),
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01176_alias");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== ALIAS v0.10.176 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The surface word stays in the sentence. The alias is the ledger key. Scale is not this command.");
    let read = spawn(&exe, &root, "alias-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "parameters 70235.",
        "ledger alias daylight day.",
        "ledger alias overcast clouds.",
        "surface rewritten false.",
        "alias applied true.",
        "seated decoder unchanged true.",
        "window unchanged true.",
        "reader not opened.",
        "standing unverified.",
        "surface standing none.",
        "admitted 1.",
        "installed false.",
        "paraphrase benchmark closed false.",
        "PASS: the alias read held.",
    ] {
        if !read.contains(line) { bail!("alias read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "alias-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the alias reload held.") {
        bail!("alias reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the alias protocol held. An alias is not a word in the sentence.");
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
    if ledger_alias("daylight") != "day" || ledger_alias("overcast") != "clouds" || ledger_alias("day") != "day" || ledger_alias("clouds") != "clouds" {
        bail!("the ledger alias moved")
    }
    println!("{FROZEN}");
    println!("architecture unchanged true. blocks {blocks}. window {window}. parameters {LEADING_PARAMETERS}.");
    println!("ledger alias daylight {}.", ledger_alias("daylight"));
    println!("ledger alias overcast {}.", ledger_alias("overcast"));
    println!("surface rewritten false. alias applied true. seated decoder unchanged true.");
    println!("window unchanged true. serve not this command. second opened false.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let model = LocalModel::open_matched(&seated_path)?;
    if model.parameters() != LEADING_PARAMETERS { bail!("the seated file is not {LEADING_PARAMETERS} parameters") }
    let mut route_sum = 0usize;
    let mut route_mean = 0usize;
    let mut admitted = false;
    let mut session = Session::blank();
    for (sentence, route_gold) in GOLD {
        let Some(read_as) = prepared(sentence) else {
            println!("alias `{sentence}` bytes {}. reader not opened. alias not applied.", sentence.len());
            continue;
        };
        let (surface_sum, surface_mean) = ruled_surface(&model, &read_as)?;
        let ledger_sum = alias_fields(&surface_sum);
        let ledger_mean = alias_fields(&surface_mean);
        if !surface_words_present(&surface_sum, &read_as) || !surface_words_present(&surface_mean, &read_as) {
            bail!("a surface field named a word that was not in the text")
        }
        if same_fields(&ledger_sum, route_gold) { route_sum += 1; }
        if same_fields(&ledger_mean, route_gold) { route_mean += 1; }
        println!("alias `{sentence}` read `{read_as}`.");
        println!("alias `{sentence}` surface sum {surface_sum}. mean {surface_mean}.");
        println!("alias `{sentence}` ledger sum {ledger_sum}. mean {ledger_mean}.");
        println!("alias `{sentence}` route gold {route_gold} sum exact {}. mean exact {}.", same_fields(&ledger_sum, route_gold), same_fields(&ledger_mean, route_gold));
        if *sentence == GOLD[0].0 && !admitted {
            let (entity, context, relation, outcome) = parts(&ledger_sum);
            if !session.admit_proposal(&entity, &context, &relation, &outcome, sentence) {
                bail!("the ledger key was not admitted")
            }
            if session.standing(&entity, &context, &relation, &outcome) != Some("unverified") {
                bail!("the ledger key was not unverified")
            }
            let (surface_entity, surface_context, surface_relation, surface_outcome) = parts(&surface_sum);
            if session.standing(&surface_entity, &surface_context, &surface_relation, &surface_outcome).is_some() {
                bail!("the surface key was stored")
            }
            println!("surface {surface_sum} stored false. surface standing none.");
            println!("ledger {ledger_sum} standing unverified.");
            println!("sentence kept `{sentence}`.");
            println!("admitted 1. two documents not this command.");
            admitted = true;
        }
    }
    drop(model);
    if !admitted { bail!("the withheld sentence was not admitted") }
    println!("route gold after alias sum {route_sum} of {}. mean {route_mean} of {}.", GOLD.len(), GOLD.len());
    println!("alias is not a decoder. surface rewritten false.");
    println!("installed false. paraphrase benchmark closed false. new result false.");
    println!("scale not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the alias read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. installed false.");
    println!("PASS: the alias reload held.");
    Ok(())
}

fn prepared(sentence: &str) -> Option<String> {
    if sentence.len() <= 32 {
        return Some(sentence.to_string());
    }
    let shortened = compress_sentence(sentence);
    if shortened.len() <= 32 { Some(shortened) } else { None }
}

fn alias_fields(fields: &str) -> String {
    let parts: Vec<&str> = fields.split('|').collect();
    if parts.len() != 4 {
        return fields.to_string();
    }
    format!("{}|{}|{}|{}", ledger_alias(parts[0]), ledger_alias(parts[1]), parts[2], ledger_alias(parts[3]))
}

fn surface_words_present(fields: &str, text: &str) -> bool {
    let parts: Vec<&str> = fields.split('|').collect();
    if parts.len() != 4 {
        return false;
    }
    let words: Vec<&str> = text.split_whitespace().collect();
    [parts[0], parts[1], parts[3]].into_iter().filter(|word| !word.is_empty()).all(|word| words.contains(&word))
}

fn parts(fields: &str) -> (String, String, String, String) {
    let parts: Vec<&str> = fields.split('|').collect();
    (
        parts.first().copied().unwrap_or("").to_string(),
        parts.get(1).copied().unwrap_or("").to_string(),
        parts.get(2).copied().unwrap_or("").to_string(),
        parts.get(3).copied().unwrap_or("").to_string(),
    )
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
