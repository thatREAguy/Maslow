//! v0.10.202. Arm B only. A checkpoint is chosen on a dev split that is not a reported suite.
//! The clause-and-stem path is not this reader. A seed is not chosen after the suite.

use crate::align::{FRESH, PRIOR, RESERVED, Held};
use crate::bare::ROWS;
use crate::compiler::{checkpoint_layout, train_span_watch, LocalModel, SPAN_NONE_PARAMETERS};
use crate::forms::{FRONTED, TWENTY};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::path::Path;

const FROZEN: &str = "trained false. steps 0. file rewritten false. checkpoint frozen true.";
const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEPS: u32 = 4824;
const EVERY: u32 = 400;
const SEEDS: [u64; 3] = [199, 211, 223];
const DEV_WORDS: [&str; 6] = ["jird", "dikdik", "oncilla", "tarsier", "graben", "polje"];
pub(crate) const DEV: [(&str, &str); 16] = [
    ("jird is pale", "jird||is|pale"),
    ("jird is pale at graben", "jird|graben|is|pale"),
    ("dikdik is gray", "dikdik||is|gray"),
    ("dikdik is not blue at polje", "dikdik|polje|is not|blue"),
    ("oncilla is not green", "oncilla||is not|green"),
    ("oncilla is not green at graben", "oncilla|graben|is not|green"),
    ("tarsier is dark at polje", "tarsier|polje|is|dark"),
    ("jird is not white", "jird||is not|white"),
    ("dikdik is orange at graben", "dikdik|graben|is|orange"),
    ("oncilla is black", "oncilla||is|black"),
    ("tarsier is not yellow", "tarsier||is not|yellow"),
    ("jird is gray at polje", "jird|polje|is|gray"),
    ("dikdik is pale", "dikdik||is|pale"),
    ("oncilla is white at graben", "oncilla|graben|is|white"),
    ("tarsier is green", "tarsier||is|green"),
    ("oncilla is not dark", "oncilla||is not|dark"),
];

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    if !seated.is_file() { bail!("the seated reader is not on disk") }
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let root = dir.join("maslow_v01202_pick");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    std::fs::copy(&seated, root.join(OWN_FILE))?;
    let locked_name = locked.file_name().ok_or_else(|| anyhow::anyhow!("a path had no name"))?;
    std::fs::copy(&locked, root.join(locked_name))?;
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    let exe = std::env::current_exe()?;
    println!("=== PICK v0.10.202 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("Arm B only. The dev split chooses the step. The suites are scored after that choice.");
    let read = spawn(&exe, &root, "pick-read")?;
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    for line in [
        FROZEN,
        "seated weights loaded false.",
        "steps 4824.",
        "every 400.",
        "seeds 199 211 223.",
        "cap 130.",
        "pair 3 4 off.",
        "rules off is the choice.",
        "the clause stem path is not this reader.",
        "a suite does not choose the seed.",
        "dev words not in the lesson.",
        "eval sentences not in the lesson.",
        "installed false.",
        "autonomous learning false.",
        "PASS: the pick read held.",
    ] {
        if !read.contains(line) { bail!("pick read did not hold: {line}") }
    }
    let reload = spawn(&exe, &root, "pick-reload")?;
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed after reload")
    }
    if !reload.contains("reader opened false.") || !reload.contains("PASS: the pick reload held.") {
        bail!("pick reload did not hold")
    }
    println!("step 4 not this command.");
    println!("PASS: the pick protocol held. A chosen step is not a seated reader.");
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
    println!("every {EVERY}.");
    println!("seeds 199 211 223.");
    println!("cap 130.");
    println!("pair 3 4 off.");
    println!("rules off is the choice.");
    println!("the clause stem path is not this reader.");
    println!("a suite does not choose the seed.");
    println!("anchor per batch 2. diverse per batch 14.");
    println!("cosine true.");
    println!("sha256 {}", sha256_hex(&seated_bytes));
    println!("locked sha256 {}", sha256_hex(&locked_bytes));
    let (diverse, anchors) = lesson(130)?;
    let mut rows = diverse.clone();
    rows.extend(anchors.iter().cloned());
    if rows.len() != 3775 { bail!("the arm B lesson was not 3775") }
    if rows.iter().any(|row| row.sentence.split_whitespace().any(|word| DEV_WORDS.contains(&word))) { bail!("a dev word entered the lesson") }
    if rows.iter().any(|row| FRONTED.iter().any(|item| item.0 == row.sentence) || TWENTY.iter().any(|item| item.0 == row.sentence) || PRIOR.iter().chain(RESERVED).chain(FRESH).any(|item| item.sentence == row.sentence) || DEV.iter().any(|item| item.0 == row.sentence)) {
        bail!("an eval sentence entered the lesson");
    }
    println!("rows 3775.");
    println!("dev words not in the lesson.");
    println!("eval sentences not in the lesson.");
    for seed in SEEDS {
        let watch = dir.join(format!("watch-{seed}"));
        println!("pick seed {seed} training.");
        let note = train_span_watch(&watch, &diverse, &anchors, STEPS, seed, false, EVERY)?;
        if note.parameters != SPAN_NONE_PARAMETERS || note.steps != STEPS { bail!("the watch copy moved") }
        let mut best_step = 0u32;
        let mut best_hits = 0usize;
        let mut step = EVERY;
        while step < STEPS {
            let hits = dev_hits(&watch.join(format!("watch-{seed}-{step}.safetensors")))?;
            println!("pick seed {seed} step {step} dev mean {hits} of 16.");
            if hits >= best_hits {
                best_hits = hits;
                best_step = step;
            }
            step += EVERY;
        }
        let final_hits = dev_hits(&watch.join(format!("watch-{seed}-{STEPS}.safetensors")))?;
        println!("pick seed {seed} step {STEPS} dev mean {final_hits} of 16.");
        if final_hits >= best_hits {
            best_hits = final_hits;
            best_step = STEPS;
        }
        println!("pick seed {seed} chosen step {best_step} dev mean {best_hits} of 16.");
        println!("pick seed {seed} final step {STEPS} dev mean {final_hits} of 16.");
        let chosen = LocalModel::open_none(&watch.join(format!("watch-{seed}-{best_step}.safetensors")))?;
        let final_model = LocalModel::open_none(&watch.join(format!("watch-{seed}-{STEPS}.safetensors")))?;
        score_seed(seed, "chosen", &chosen)?;
        score_seed(seed, "final", &final_model)?;
        score_rules(seed, &chosen)?;
    }
    println!("target is not a result.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("PASS: the pick read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    println!("Checkpoint loaded: false. Forwards 0.");
    let seated_path = dir.join(OWN_FILE);
    let Some(locked_path) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated_path)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked_path)?));
    println!("reader opened false. retrained false. seated weights loaded false. installed false.");
    println!("PASS: the pick reload held.");
    Ok(())
}

fn dev_hits(path: &Path) -> Result<usize> {
    let model = LocalModel::open_none(path)?;
    let mut hits = 0usize;
    for (sentence, gold) in DEV {
        let (_sum, mean) = model.point_none(sentence)?;
        if format!("{}|{}|{}|{}", mean.entity, mean.context, mean.relation, mean.outcome) == gold {
            hits += 1;
        }
    }
    Ok(hits)
}

fn score_seed(seed: u64, which: &str, model: &LocalModel) -> Result<()> {
    score_bank(seed, which, "eight", ROWS.len(), ROWS.iter().map(|row| (row.sentence, format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome))), model)?;
    score_bank(seed, which, "fresh", FRESH.len(), FRESH.iter().map(|row| (row.sentence, gold_held(row))), model)?;
    score_bank(seed, which, "prior", PRIOR.len(), PRIOR.iter().map(|row| (row.sentence, gold_held(row))), model)?;
    score_bank(seed, which, "reserved", RESERVED.len(), RESERVED.iter().map(|row| (row.sentence, gold_held(row))), model)?;
    score_bank(seed, which, "fronted", FRONTED.len(), FRONTED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), model)?;
    score_bank(seed, which, "twenty", 20, TWENTY.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), model)?;
    score_bank(seed, which, "untouched", 12, crate::quad::UNTOUCHED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())), model)?;
    Ok(())
}

fn gold_held(row: &Held) -> String {
    format!("{}|{}|{}|{}", row.entity, row.context, row.relation, row.outcome)
}

fn score_bank<'a>(seed: u64, which: &str, label: &str, n: usize, items: impl Iterator<Item = (&'a str, String)>, model: &LocalModel) -> Result<()> {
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
    println!("pick seed {seed} {which} {label} decoder sum {} of {n}. mean {} of {n}. polarity sum {} of {n}. mean {} of {n}.", hits[0], hits[1], hits[2], hits[3]);
    Ok(())
}

fn score_rules(seed: u64, model: &LocalModel) -> Result<()> {
    let banks: [(&str, usize); 4] = [("fresh", FRESH.len()), ("reserved", RESERVED.len()), ("fronted", FRONTED.len()), ("twenty", 20)];
    let mut index = 0usize;
    for (label, n) in banks {
        let items: Vec<(&str, String)> = match index {
            0 => FRESH.iter().map(|row| (row.sentence, gold_held(row))).collect(),
            1 => RESERVED.iter().map(|row| (row.sentence, gold_held(row))).collect(),
            2 => FRONTED.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect(),
            _ => TWENTY.iter().map(|(sentence, gold)| (*sentence, (*gold).to_string())).collect(),
        };
        index += 1;
        let mut hits = 0usize;
        for (sentence, gold) in items {
            let read = model.point_none_modes(sentence)?;
            let positive = model.polarity_logit(sentence)? > 0.0;
            let relation = if read.mean.relation == "is not" { "is not" } else if positive { "is" } else { "is not" };
            if format!("{}|{}|{relation}|{}", read.mean.entity, read.mean_refused, read.mean.outcome) == gold {
                hits += 1;
            }
        }
        println!("pick seed {seed} chosen rules on {label} mean {hits} of {n}. that line is a programmed rule.");
    }
    Ok(())
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    use std::io::{BufRead, BufReader};
    use std::process::Stdio;
    let mut child = std::process::Command::new(exe).arg(command).current_dir(root).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn()?;
    let stdout = child.stdout.take().ok_or_else(|| anyhow::anyhow!("no stdout"))?;
    let stderr = child.stderr.take().ok_or_else(|| anyhow::anyhow!("no stderr"))?;
    let err_task = std::thread::spawn(move || std::io::read_to_string(stderr));
    let mut text = String::new();
    for line in BufReader::new(stdout).lines() {
        let line = line?;
        println!("{line}");
        text.push_str(&line);
        text.push('\n');
    }
    let err = err_task.join().map_err(|_| anyhow::anyhow!("the error stream did not join"))??;
    if !err.is_empty() {
        eprint!("{err}");
        text.push_str(&err);
    }
    let status = child.wait()?;
    if !status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

// v0.10.271 opt-in made-up word share. Default off: `train_span_watch` is unchanged.
// This runner is ignored so the default suite is unchanged. It writes only under target/step2b_runs.
#[cfg(test)]
mod step2b {
    use super::{DEV, DEV_WORDS};
    use crate::clip::banks;
    use crate::compiler::{madeup_words, train_span_watch_words, SpanRow, MADEUP_SEED};
    use crate::quad::lesson;
    use anyhow::{bail, Result};
    use std::collections::BTreeSet;
    use std::path::Path;

    const RUNS: [(bool, u64, u32); 4] = [(true, 211, 2000), (true, 223, 1600), (false, 211, 2000), (false, 223, 1600)];
    const POOL: usize = 64;

    /// Every word in the eval banks and the dev rows, the lesson itself, and the frame words.
    /// The same disjointness check as `read` (lines 122-124), done before any training runs.
    fn banned_words(rows: &[SpanRow]) -> BTreeSet<String> {
        let mut banned: BTreeSet<String> = BTreeSet::new();
        for word in DEV_WORDS {
            banned.insert(word.to_string());
        }
        for (sentence, _) in DEV {
            for word in sentence.split_whitespace() {
                banned.insert(word.to_string());
            }
        }
        for (_, bank) in banks() {
            for (sentence, _) in bank {
                for word in sentence.split_whitespace() {
                    banned.insert(word.to_string());
                }
            }
        }
        for row in rows {
            for word in row.sentence.split_whitespace() {
                banned.insert(word.to_string());
            }
        }
        for word in ["is", "not", "the", "an", "a", "at", "in", "during", "looks", "appears", "stays", "seems", "covers", "makes", "of"] {
            banned.insert(word.to_string());
        }
        banned
    }

    fn check_words(pool: &[String], banned: &BTreeSet<String>) -> Result<()> {
        if pool.len() != POOL {
            bail!("the made-up pool is {} words, not {POOL}", pool.len());
        }
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for word in pool {
            if !seen.insert(word.as_str()) {
                bail!("a made-up word repeated: `{word}`");
            }
            if banned.contains(word) {
                bail!("a made-up word matched an eval or dev word: `{word}`");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn train_step2b_runs() -> Result<()> {
        let (diverse, anchors) = lesson(130)?;
        let mut all_rows = diverse.clone();
        all_rows.extend(anchors.iter().cloned());
        if all_rows.len() != 3775 {
            bail!("the step2b lesson was {} rows, not 3775", all_rows.len());
        }
        let pool = madeup_words(POOL, MADEUP_SEED);
        let banned = banned_words(&all_rows);
        check_words(&pool, &banned)?;
        println!("STEP2B_WORDS seed={MADEUP_SEED} count={} words={:?}", pool.len(), pool);
        println!("STEP2B_CHECK eval_bank_matches=0 dev_word_matches=0 lesson_word_matches=0");
        let root = Path::new("target/step2b_runs");
        for (made, seed, steps) in RUNS {
            let arm = if made { "on" } else { "off" };
            let dir = root.join(arm);
            std::fs::create_dir_all(&dir)?;
            let dest = dir.join(format!("watch-{seed}-{steps}.safetensors"));
            if dest.exists() {
                bail!("refusing to overwrite {}", dest.display());
            }
            let words: Vec<String> = if made { pool.clone() } else { Vec::new() };
            let started = std::time::Instant::now();
            let note = train_span_watch_words(&dir, &diverse, &anchors, steps, seed, false, steps, &words, 7)?;
            println!(
                "STEP2B_RUN arm={arm} made={made} seed={seed} steps={steps} parameters={} rows={} sec={:.1} file={}",
                note.parameters, note.rows, started.elapsed().as_secs_f32(), dest.display()
            );
        }
        println!("STEP2B_DONE four runs written under target/step2b_runs");
        Ok(())
    }
}

// Step 2d. Made-up word share sweep, share 2 and 4 of the 14 diverse rows per batch.
// Share 0 or an empty pool is the OFF path, and share 7 is the step 2b run. Nothing else moved:
// the loss, the optimizer, the cosine schedule, the shuffle RNG and the save cadence are the
// same as step 2b. This runner is ignored so the default suite is unchanged. It writes only
// under target/step2d_runs and refuses to overwrite an existing file.
#[cfg(test)]
mod step2d {
    use super::{DEV, DEV_WORDS};
    use crate::clip::banks;
    use crate::compiler::{madeup_words, train_span_watch_words, SpanRow, MADEUP_SEED};
    use crate::quad::lesson;
    use anyhow::{bail, Result};
    use std::collections::BTreeSet;
    use std::path::Path;

    const RUNS: [(usize, u64, u32); 4] = [(2, 211, 2000), (2, 223, 1600), (4, 211, 2000), (4, 223, 1600)];
    const POOL: usize = 64;

    /// The same banned set as the step 2b runner: the dev words and rows, the eval banks, the
    /// lesson itself, and the frame words.
    fn banned_words(rows: &[SpanRow]) -> BTreeSet<String> {
        let mut banned: BTreeSet<String> = BTreeSet::new();
        for word in DEV_WORDS {
            banned.insert(word.to_string());
        }
        for (sentence, _) in DEV {
            for word in sentence.split_whitespace() {
                banned.insert(word.to_string());
            }
        }
        for (_, bank) in banks() {
            for (sentence, _) in bank {
                for word in sentence.split_whitespace() {
                    banned.insert(word.to_string());
                }
            }
        }
        for row in rows {
            for word in row.sentence.split_whitespace() {
                banned.insert(word.to_string());
            }
        }
        for word in ["is", "not", "the", "an", "a", "at", "in", "during", "looks", "appears", "stays", "seems", "covers", "makes", "of"] {
            banned.insert(word.to_string());
        }
        banned
    }

    fn check_words(pool: &[String], banned: &BTreeSet<String>) -> Result<()> {
        if pool.len() != POOL {
            bail!("the made-up pool is {} words, not {POOL}", pool.len());
        }
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        for word in pool {
            if !seen.insert(word.as_str()) {
                bail!("a made-up word repeated: `{word}`");
            }
            if banned.contains(word) {
                bail!("a made-up word matched an eval or dev word: `{word}`");
            }
        }
        Ok(())
    }

    #[test]
    #[ignore]
    fn train_step2d_runs() -> Result<()> {
        let (diverse, anchors) = lesson(130)?;
        let mut all_rows = diverse.clone();
        all_rows.extend(anchors.iter().cloned());
        if all_rows.len() != 3775 {
            bail!("the step2d lesson was {} rows, not 3775", all_rows.len());
        }
        let pool = madeup_words(POOL, MADEUP_SEED);
        let banned = banned_words(&all_rows);
        check_words(&pool, &banned)?;
        println!("STEP2D_POOL seed={MADEUP_SEED} count={}", pool.len());
        println!("STEP2D_CHECK eval_bank_matches=0 dev_word_matches=0 lesson_word_matches=0");
        let root = Path::new("target/step2d_runs");
        for (share, seed, steps) in RUNS {
            let dir = root.join(format!("share{share}"));
            std::fs::create_dir_all(&dir)?;
            let dest = dir.join(format!("watch-{seed}-{steps}.safetensors"));
            if dest.exists() {
                bail!("refusing to overwrite {}", dest.display());
            }
            let started = std::time::Instant::now();
            let note = train_span_watch_words(&dir, &diverse, &anchors, steps, seed, false, steps, &pool, share)?;
            println!(
                "STEP2D_RUN share={share} seed={seed} steps={steps} parameters={} rows={} sec={:.1} file={}",
                note.parameters, note.rows, started.elapsed().as_secs_f32(), dest.display()
            );
        }
        println!("STEP2D_DONE four runs written under target/step2d_runs");
        Ok(())
    }
}

