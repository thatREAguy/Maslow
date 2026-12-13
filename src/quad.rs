//! v0.10.201. Four training arms. Two caps. The context-outcome pair on or off.
//! Three seeds. The same step budget. Both programmed rules stay off.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_span_quad, LocalModel, SpanRow, SPAN_NONE_PARAMETERS};
use crate::crisp::parts;
use crate::forms::{FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::keep::{bare_prenominal, push_orders};
use crate::noun::{drop_daylight, names_daylight, push_nouns};
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEPS: u32 = 4824;
const SEEDS: [u64; 3] = [199, 211, 223];
const HALF_WEIGHTS: &str = "3eb6b9c504d6d8b98a17da78bde312a021603fbb1dc377166a52cc8293854cc8";
const CLOSED: [&str; 5] = ["daylight", "day", "night", "clouds", "overcast"];
const NEW_WORDS: [&str; 7] = ["tapir", "quagga", "paca", "bintur", "fjeld", "karst", "selva"];
pub(crate) const UNTOUCHED: [(&str, &str); 12] = [
    ("tapir is pale", "tapir||is|pale"),
    ("tapir is pale at fjeld", "tapir|fjeld|is|pale"),
    ("quagga is gray", "quagga||is|gray"),
    ("quagga is not blue at karst", "quagga|karst|is not|blue"),
    ("paca is not green", "paca||is not|green"),
    ("paca is not green at selva", "paca|selva|is not|green"),
    ("bintur is dark at fjeld", "bintur|fjeld|is|dark"),
    ("tapir is not white", "tapir||is not|white"),
    ("during fjeld the quagga is gray", "quagga|fjeld|is|gray"),
    ("the fjeld tapir looks pale", "tapir|fjeld|is|pale"),
    ("karst makes the paca green", "paca|karst|is|green"),
    ("pale covers the tapir in fjeld", "tapir|fjeld|is|pale"),
];

struct Arm {
    name: char,
    cap: usize,
    pair34: bool,
}

const ARMS: [Arm; 4] = [
    Arm { name: 'A', cap: 259, pair34: false },
    Arm { name: 'B', cap: 130, pair34: false },
    Arm { name: 'C', cap: 259, pair34: true },
    Arm { name: 'D', cap: 130, pair34: true },
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01201_quad");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== QUAD v0.10.201 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Four arms. Three seeds. Rules off. The cap and the pair are the factors.");
    let read = spawn(&exe, &root, "quad-read")?;
    println!("{read}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "steps 4824.",
        "seeds 199 211 223.",
        "blocks 2. width 64.",
        "rules off.",
        "refusal off.",
        "gate off.",
        "pair 3 4 is the factor.",
        "article cap is the factor.",
        "untouched words not in the lesson.",
        "eval sentences not in the lesson.",
        "anchor per batch 2. diverse per batch 14.",
        "cosine true.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the quad read held.",
    ] {
        if !read.contains(line) { bail!("quad read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "quad-reload")?;
    println!("{reload}");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the quad reload held.") {
        bail!("quad reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the quad protocol held. A factor is not a seated reader.");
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
    println!("seated weights loaded false.");
    println!("blocks 2. width 64.");
    println!("steps {STEPS}.");
    println!("seeds 199 211 223.");
    println!("rules off.");
    println!("refusal off.");
    println!("gate off.");
    println!("pair 3 4 is the factor.");
    println!("article cap is the factor.");
    println!("anchor per batch 2. diverse per batch 14.");
    println!("cosine true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let wide = lesson(259)?;
    let short = lesson(130)?;
    if wide.0.len() + wide.1.len() != 4033 || short.0.len() + short.1.len() != 3775 {
        bail!("the arm lessons are not 4033 and 3775");
    }
    for (diverse, anchors) in [&wide, &short] {
        let mut rows = diverse.clone();
        rows.extend(anchors.iter().cloned());
        if leaked(&rows) { bail!("an untouched word entered the lesson") }
        if rows.iter().any(|row| FRONTED.iter().any(|item| item.0 == row.sentence) || TWENTY.iter().any(|item| item.0 == row.sentence) || PRIOR.iter().chain(RESERVED).chain(FRESH).any(|item| item.sentence == row.sentence)) {
            bail!("an eval sentence entered the lesson");
        }
    }
    println!("cap 259 rows 4033.");
    println!("cap 130 rows 3775.");
    println!("untouched words not in the lesson.");
    println!("eval sentences not in the lesson.");
    let half_file = Path::new("../maslow_v01199_half/span-half.safetensors");
    for arm in ARMS {
        let (diverse, anchors) = if arm.cap == 259 { &wide } else { &short };
        for seed in SEEDS {
            let dest = dir.join(format!("quad-{}-{seed}.safetensors", arm.name));
            println!("quad arm {} cap {} pair 3 4 {} seed {seed} training.", arm.name, arm.cap, if arm.pair34 { "on" } else { "off" });
            let note = train_span_quad(&dest, diverse, anchors, STEPS, seed, arm.pair34)?;
            if note.parameters != SPAN_NONE_PARAMETERS || note.steps != STEPS { bail!("the quad copy moved") }
            println!("quad arm {} seed {seed} parameters {}. rows {}. steps {}.", arm.name, note.parameters, note.rows, note.steps);
            if arm.name == 'D' && seed == 199 {
                let got = sha256_hex(&std::fs::read(&dest)?);
                println!("quad arm D seed 199 sha256 {got}.");
                if half_file.is_file() {
                    let on_disk = sha256_hex(&std::fs::read(half_file)?);
                    println!("quad half file on disk is the recorded file {}.", on_disk == HALF_WEIGHTS);
                    println!("quad arm D seed 199 matches the recorded half file {}.", got == HALF_WEIGHTS);
                } else {
                    println!("quad recorded half file is not on disk.");
                }
            }
            let model = LocalModel::open_none(&dest)?;
            let mut rows = diverse.clone();
            rows.extend(anchors.iter().cloned());
            score_arm(arm.name, seed, &rows, &model)?;
        }
    }
    println!("target is not a result.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the quad read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the quad reload held.");
    Ok(())
}

pub(crate) fn lesson(cap: usize) -> Result<(Vec<SpanRow>, Vec<SpanRow>)> {
    let (mut diverse, mut anchors) = parts()?;
    let _ = drop_daylight(&mut diverse) + drop_daylight(&mut anchors);
    let nouns = push_nouns(&mut diverse)?;
    if nouns != 135 { bail!("the noun rows were not 135") }
    let _ = push_orders(&mut diverse)?;
    if diverse.iter().any(bare_prenominal) { bail!("a bare prenominal entered before the article rows") }
    let (an_rows, the_rows) = push_capped(&mut diverse, cap)?;
    if an_rows != cap || the_rows != cap { bail!("the article cap was not {cap}") }
    if diverse.iter().chain(anchors.iter()).any(names_daylight) { bail!("daylight entered the lesson") }
    Ok((diverse, anchors))
}

fn push_capped(rows: &mut Vec<SpanRow>, cap: usize) -> Result<(usize, usize)> {
    let source: Vec<SpanRow> = rows.iter().filter(|row| !row.context.is_empty()).cloned().collect();
    let mut seen = BTreeSet::new();
    let mut an_rows = 0usize;
    let mut the_rows = 0usize;
    for row in source {
        if seen.len() >= cap { break; }
        if CLOSED.contains(&row.context.as_str()) || row.entity == row.context || row.entity == row.outcome || row.context == row.outcome { continue; }
        if row.sentence.split_whitespace().any(|word| word == "not") { continue; }
        if !seen.insert((row.entity.clone(), row.context.clone(), row.outcome.clone())) { continue; }
        let entity = row.entity.as_str();
        let place = row.context.as_str();
        let color = row.outcome.as_str();
        an_rows += push(rows, &format!("an {place} {entity} looks {color}"), entity, place, color);
        the_rows += push(rows, &format!("the {place} {entity} looks {color}"), entity, place, color);
    }
    Ok((an_rows, the_rows))
}

fn push(rows: &mut Vec<SpanRow>, sentence: &str, entity: &str, context: &str, outcome: &str) -> usize {
    if rows.iter().any(|row| row.sentence == sentence) { return 0; }
    rows.push(SpanRow { sentence: sentence.into(), entity: entity.into(), context: context.into(), outcome: outcome.into() });
    1
}

fn leaked(rows: &[SpanRow]) -> bool {
    rows.iter().any(|row| row.sentence.split_whitespace().any(|word| NEW_WORDS.contains(&word)) || NEW_WORDS.contains(&row.entity.as_str()) || NEW_WORDS.contains(&row.context.as_str()))
}

fn score_arm(name: char, seed: u64, rows: &[SpanRow], model: &LocalModel) -> Result<()> {
    score_named(name, seed, "eight", ROWS.len(), ROWS.iter().map(|row| (row.sentence, format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome))), model)?;
    score_named(name, seed, "fresh", FRESH.len(), FRESH.iter().map(|row| (row.sentence, gold_held(row))), model)?;
    score_named(name, seed, "twenty", 20, TWENTY.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), model)?;
    let lesson = UNTOUCHED.iter().filter(|(sentence, _)| rows.iter().any(|row| row.sentence == *sentence)).count();
    println!("quad arm {name} seed {seed} untouched lesson rows {lesson}.");
    score_named(name, seed, "untouched", UNTOUCHED.len(), UNTOUCHED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), model)?;
    score_named(name, seed, "prior", PRIOR.len(), PRIOR.iter().map(|row| (row.sentence, gold_held(row))), model)?;
    score_named(name, seed, "reserved", RESERVED.len(), RESERVED.iter().map(|row| (row.sentence, gold_held(row))), model)?;
    score_named(name, seed, "fronted", FRONTED.len(), FRONTED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), model)?;
    Ok(())
}

fn gold_held(row: &Held) -> String {
    format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome)
}

fn score_named<'a>(name: char, seed: u64, label: &str, n: usize, items: impl Iterator<Item = (&'a str, String)>, model: &LocalModel) -> Result<()> {
    let mut hits = [0usize; 4];
    for (sentence, gold) in items {
        let (sum, mean) = model.point_none(sentence)?;
        let pole = if model.polarity_logit(sentence)? > 0.0 { "is" } else { "is not" };
        let lines = [
            format!("{}|{}|{}|{}", sum.entity, sum.context, sum.relation, sum.outcome),
            format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome),
            format!("{}|{}|{pole}|{}", sum.entity, sum.context, sum.outcome),
            format!("{}|{}|{pole}|{}", mean.entity, mean.context, mean.outcome),
        ];
        for (index, line) in lines.iter().enumerate() {
            if line == &gold { hits[index] += 1; }
        }
    }
    println!("quad arm {name} seed {seed} {label} decoder sum {} of {n}. mean {} of {n}. polarity sum {} of {n}. mean {} of {n}.", hits[0], hits[1], hits[2], hits[3]);
    Ok(())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}
