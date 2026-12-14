//! v0.10.224. The manifest check is a count. The term measurement continues.
//! No new objective. No new parameter. Each step is restored.

use crate::clip::banks;
use crate::compiler::LocalModel;
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEP: f64 = 0.002;
const PIECES: [&str; 12] = ["full", "pole", "gate", "overlap", "verb", "subject", "place", "empty", "pair12", "pair13", "pair14", "margin"];

struct Source {
    sentence: &'static str,
    entity: &'static str,
    context: &'static str,
    outcome: &'static str,
    gold: &'static str,
}

const SOURCES: [Source; 3] = [
    Source { sentence: "tenrec is pale", entity: "tenrec", context: "", outcome: "pale", gold: "tenrec||is|pale" },
    Source { sentence: "numbat is gray at rinn", entity: "numbat", context: "rinn", outcome: "gray", gold: "numbat|rinn|is|gray" },
    Source { sentence: "quoll is not blue at jebel", entity: "quoll", context: "jebel", outcome: "blue", gold: "quoll|jebel|is not|blue" },
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== TERM v0.10.224 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Each step is restored. Nothing is written.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the loss is loss sign. a term is a piece of that sum. no piece is new.");
    println!("no parameter is added. a contrastive term is not added.");
    println!("seed 223 step 1600. step {STEP}. this is the recorded flip. it is not a search.");
    println!("a scored lesson row is counted. it does not stop the read. it is not dropped.");
    println!("the candidate gate is unchanged. a flip is not a candidate.");
    println!("PEAK stays seated.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (rows, texts) = rows()?;
    let path = dir.join("maslow_v01202_pick").join("watch-223").join("watch-223-1600.safetensors");
    if !path.is_file() { bail!("the pick file for seed 223 step 1600 is not on disk. this command does not train") }
    let mut model = LocalModel::open_none(&path)?;
    let digest = model.parameter_digest()?;
    println!("term 223 step 1600 parameters {}. digest {digest}.", model.parameters());
    for source in SOURCES {
        println!("term source `{}` gold {}.", source.sentence, source.gold);
        for piece in PIECES {
            let (loss, views, coupling) = model.step_piece(source.sentence, source.entity, source.context, source.outcome, STEP, &texts, piece)?;
            let again = model.parameter_digest()?;
            if again != digest { bail!("seed 223 was not restored on {piece}") }
            let mut flips = 0usize;
            let mut lesson_flips = 0usize;
            let mut held_flips = 0usize;
            let mut returns = 0usize;
            let mut contexts = 0usize;
            for ((row, in_lesson), (before, after)) in rows.iter().zip(&views) {
                let before_relation = field(&before.mean_line, 2);
                let after_relation = field(&after.mean_line, 2);
                let before_context = field(&before.mean_line, 1);
                let after_context = field(&after.mean_line, 1);
                if *row == source.sentence {
                    println!("term {piece} source relation {before_relation} -> {after_relation}. context {before_context} -> {after_context}. not a transfer count.");
                }
                if before_relation != after_relation {
                    let lesson = if *in_lesson { "true" } else { "false" };
                    if before_relation == "is not" && after_relation == "is" {
                        flips += 1;
                        if *in_lesson { lesson_flips += 1; } else { held_flips += 1; }
                        println!("term {piece} flip `{row}` is not -> is. lesson {lesson}.");
                    } else if before_relation == "is" && after_relation == "is not" {
                        returns += 1;
                        println!("term {piece} return `{row}` is -> is not. lesson {lesson}.");
                    } else {
                        println!("term {piece} relation `{row}` {before_relation} -> {after_relation}. lesson {lesson}.");
                    }
                }
                if before_context != after_context && *row != source.sentence {
                    contexts += 1;
                    println!("term {piece} context `{row}` {before_context} -> {after_context}. lesson {}.", if *in_lesson { "true" } else { "false" });
                }
            }
            println!("term {piece} loss {loss:.6}. flips {flips}. lesson flips {lesson_flips}. held flips {held_flips}. returns {returns}. context moves {contexts}. digest match true.");
            for line in coupling {
                println!("term full {line}.");
            }
        }
    }
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("candidate gate unchanged. written false. PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the term read held. A loss piece is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn field(line: &str, index: usize) -> &str {
    line.split('|').nth(index).unwrap_or("")
}

fn rows() -> Result<(Vec<(&'static str, bool)>, Vec<&'static str>)> {
    let (diverse, anchors) = lesson(130)?;
    let mut known = BTreeSet::new();
    for row in diverse.iter().chain(anchors.iter()) {
        known.insert(row.sentence.clone());
    }
    let mut golds = BTreeMap::new();
    let mut hits = 0usize;
    let mut marked = Vec::new();
    let mut texts = Vec::new();
    for (_, bank) in banks() {
        for (sentence, gold) in bank {
            golds.insert(sentence, gold);
            let in_lesson = known.contains(sentence);
            if in_lesson {
                hits += 1;
                println!("term scored in the lesson `{sentence}`.");
            }
            marked.push((sentence, in_lesson));
            texts.push(sentence);
        }
    }
    if texts.len() != 70 { bail!("the suite is not 70 sentences") }
    for source in SOURCES {
        match golds.get(source.sentence) {
            Some(gold) if *gold == source.gold => {}
            Some(gold) => bail!("the source gold does not match the suite: {gold}"),
            None => bail!("the source is not in the suite"),
        }
        if known.contains(source.sentence) { bail!("{} is in the lesson", source.sentence) }
        println!("term source in the lesson false. `{}`.", source.sentence);
    }
    println!("term lesson rows {}. scored in the lesson {hits}. the check does not stop the read.", known.len());
    Ok((marked, texts))
}
