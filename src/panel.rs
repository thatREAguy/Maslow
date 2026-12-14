//! v0.10.231. A lesson sentence is marked. The check does not stop the read.
//! The admission rule is not changed. The collapsed pairs stay.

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
const CHECKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];
const MISSED: &str = "bintur is not dark at fjeld";

struct Case {
    kind: &'static str,
    left: &'static str,
    right: &'static str,
    left_gold: &'static str,
    right_gold: &'static str,
    control: bool,
}

const CASES: &[Case] = &[
    Case { kind: "equivalent", left: "during puna the okapi is gray", right: "okapi is gray at puna", left_gold: "okapi|puna|is|gray", right_gold: "okapi|puna|is|gray", control: false },
    Case { kind: "equivalent", left: "the sky looks dark at night", right: "the night sky appears dark", left_gold: "sky|night|is|dark", right_gold: "sky|night|is|dark", control: false },
    Case { kind: "equivalent", left: "night makes the sky dark", right: "the sky looks dark at night", left_gold: "sky|night|is|dark", right_gold: "sky|night|is|dark", control: false },
    Case { kind: "same-outcome", left: "silt is not white", right: "tapir is not white", left_gold: "silt||is not|white", right_gold: "tapir||is not|white", control: true },
    Case { kind: "same-outcome", left: "silt is not white", right: "zebu is not white", left_gold: "silt||is not|white", right_gold: "zebu||is not|white", control: true },
    Case { kind: "same-outcome", left: "tapir is not white", right: "zebu is not white", left_gold: "tapir||is not|white", right_gold: "zebu||is not|white", control: true },
    Case { kind: "same-outcome", left: "numbat is gray", right: "tahr is gray", left_gold: "numbat||is|gray", right_gold: "tahr||is|gray", control: false },
    Case { kind: "same-outcome", left: "tahr is gray", right: "okapi is gray", left_gold: "tahr||is|gray", right_gold: "okapi||is|gray", control: false },
    Case { kind: "same-outcome", left: "chert is gray", right: "numbat is gray", left_gold: "chert||is|gray", right_gold: "numbat||is|gray", control: false },
    Case { kind: "different-context", left: "numbat is gray", right: "numbat is gray at rinn", left_gold: "numbat||is|gray", right_gold: "numbat|rinn|is|gray", control: true },
    Case { kind: "different-context", left: "tahr is gray", right: "tahr is gray at cay", left_gold: "tahr||is|gray", right_gold: "tahr|cay|is|gray", control: true },
    Case { kind: "different-context", left: "tenrec is pale", right: "tenrec is pale at sike", left_gold: "tenrec||is|pale", right_gold: "tenrec|sike|is|pale", control: true },
    Case { kind: "different-context", left: "mink is pale", right: "mink is pale at auk", left_gold: "mink||is|pale", right_gold: "mink|auk|is|pale", control: false },
    Case { kind: "different-context", left: "okapi is gray", right: "okapi is gray at puna", left_gold: "okapi||is|gray", right_gold: "okapi|puna|is|gray", control: false },
    Case { kind: "different-context", left: "coypu is pale", right: "coypu is pale at zaga", left_gold: "coypu||is|pale", right_gold: "coypu|zaga|is|pale", control: false },
    Case { kind: "compatible-negative", left: "quokka is not white", right: "quokka is not white at carr", left_gold: "quokka||is not|white", right_gold: "quokka|carr|is not|white", control: true },
    Case { kind: "compatible-negative", left: "silt is not white", right: "basalt is not black", left_gold: "silt||is not|white", right_gold: "basalt||is not|black", control: false },
    Case { kind: "compatible-negative", left: "tapir is pale", right: "tapir is not white", left_gold: "tapir||is|pale", right_gold: "tapir||is not|white", control: false },
    Case { kind: "compatible-negative", left: "the daylight snow is white", right: "daylight snow is not green", left_gold: "snow|day|is|white", right_gold: "snow|day|is not|green", control: false },
    Case { kind: "compatible-negative", left: "zebu is not white", right: "zebu is not white at bog", left_gold: "zebu||is not|white", right_gold: "zebu|bog|is not|white", control: false },
    Case { kind: "contradiction", left: "during scaw the nard is gray", right: "during scaw the nard is not gray", left_gold: "nard|scaw|is|gray", right_gold: "nard|scaw|is not|gray", control: false },
    Case { kind: "contradiction", left: "bintur is dark at fjeld", right: "bintur is pale at fjeld", left_gold: "bintur|fjeld|is|dark", right_gold: "bintur|fjeld|is|pale", control: false },
    Case { kind: "contradiction", left: "bintur is dark at fjeld", right: MISSED, left_gold: "bintur|fjeld|is|dark", right_gold: "bintur|fjeld|is not|dark", control: false },
];

struct Read {
    mean: String,
    sum: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== PANEL v0.10.231 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("This command does not train. Nothing is written. No loss is taken.");
    println!("trained false. steps 0. file rewritten false. checkpoint frozen true.");
    println!("the admission rule is the one that admitted the collapsed pairs. it is not changed.");
    println!("gold is a score. gold is not the admission rule. a collapsed pair is a negative control.");
    println!("a lesson sentence is marked. the mark is not the admission rule. the check does not stop the read.");
    println!("context is not substituted. the missed contradiction is not repaired.");
    println!("the admitted groups are not trained on. phase 2 is not closed.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (known, lesson_rows) = suite_sentences()?;
    for case in CASES {
        if case.right != "bintur is pale at fjeld" && case.right != MISSED && !known.contains(case.left) {
            bail!("`{}` is not in the suite", case.left);
        }
        if case.right != "bintur is pale at fjeld" && case.right != MISSED && !known.contains(case.right) {
            bail!("`{}` is not in the suite", case.right);
        }
        if (case.right == "bintur is pale at fjeld" || case.right == MISSED) && !known.contains(case.left) {
            bail!("`{}` is not in the suite", case.left);
        }
    }
    println!("panel cases {}. probes are not suite sentences.", CASES.len());
    let mut marked = BTreeSet::new();
    for case in CASES {
        for sentence in [case.left, case.right] {
            if lesson_rows.contains(sentence) && marked.insert(sentence) {
                println!("panel lesson `{sentence}`.");
            }
        }
    }
    println!("panel lesson marks {}. the check does not stop the read.", marked.len());
    let mut shared_false = BTreeMap::<String, usize>::new();
    for (seed, step) in CHECKS {
        let pick_path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        let unseated_path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if !pick_path.is_file() { bail!("the pick file for seed {seed} is not on disk") }
        if !unseated_path.is_file() { bail!("the unseated file for seed {seed} is not on disk. this command does not train") }
        let before = std::fs::read(&unseated_path)?;
        let pick = LocalModel::open_none(&pick_path)?;
        let unseated = LocalModel::open_none(&unseated_path)?;
        println!("panel {seed} pick digest {}. file sha256 {}.", pick.parameter_digest()?, sha256_hex(&before));
        let mut reads = BTreeMap::new();
        for case in CASES {
            if !reads.contains_key(case.left) { reads.insert(case.left, read_of(&pick, case.left)?); }
            if !reads.contains_key(case.right) { reads.insert(case.right, read_of(&pick, case.right)?); }
        }
        let mut false_admission = BTreeMap::<&str, usize>::new();
        let mut grouped_equivalent = 0usize;
        let mut equivalent_count = 0usize;
        let mut control_grouped = 0usize;
        let mut control_count = 0usize;
        for case in CASES {
            let left = &reads[case.left];
            let right = &reads[case.right];
            let equal = left.mean == left.sum && right.mean == right.sum && left.mean == right.mean;
            let grounded = equal && grounded(case.left, &left.mean) && grounded(case.right, &right.mean);
            let grouped = grounded;
            if case.kind == "equivalent" {
                equivalent_count += 1;
                if grouped { grouped_equivalent += 1; }
            } else if grouped {
                *false_admission.entry(case.kind).or_insert(0) += 1;
                *shared_false.entry(format!("{}|{}|{}", case.kind, case.left, case.right)).or_insert(0) += 1;
            }
            if case.control {
                control_count += 1;
                if grouped { control_grouped += 1; }
            }
            let read_bank = equal && left.mean == case.left_gold && right.mean == case.right_gold;
            let in_lesson = lesson_rows.contains(case.left) || lesson_rows.contains(case.right);
            println!(
                "panel {seed} {} `{}` `{}` equal {equal}. grounded {grounded}. grouped {grouped}. bank same {}. read bank {read_bank}. control {}. lesson {in_lesson}.",
                case.kind, case.left, case.right, case.left_gold == case.right_gold, case.control
            );
            println!("panel {seed} left mean {}. sum {}. right mean {}. sum {}.", left.mean, left.sum, right.mean, right.sum);
        }
        let missed = unseated.read_tuple(MISSED)?;
        let stored = unseated.read_tuple("bintur is dark at fjeld")?;
        let detected = is_conflict(&stored.0, &missed.0, &missed.1);
        println!("panel {seed} missed `{MISSED}` mean {}. sum {}. conflict {detected}. not repaired. written false.", missed.0, missed.1);
        let after = std::fs::read(&unseated_path)?;
        if after != before { bail!("the unseated file for seed {seed} changed") }
        println!("panel {seed} equivalent grouped {grouped_equivalent} of {equivalent_count}.");
        for kind in ["same-outcome", "different-context", "compatible-negative", "contradiction"] {
            let count = CASES.iter().filter(|case| case.kind == kind).count();
            println!("panel {seed} {kind} false admissions {} of {count}.", false_admission.get(kind).copied().unwrap_or(0));
        }
        println!("panel {seed} negative controls grouped {control_grouped} of {control_count}.");
        println!("panel {seed} file sha256 after {}.", sha256_hex(&after));
    }
    println!("panel shared false admissions {}.", shared_false.values().filter(|count| **count == 2).count());
    for (name, count) in &shared_false {
        if *count == 2 { println!("panel shared false `{name}`."); }
    }
    println!("panel update taken false. gold supplied to a loss false.");
    if std::fs::read(&seated)? != seated_before || std::fs::read(&locked)? != locked_before {
        bail!("a preserved file changed")
    }
    println!("phase 2 closed false. written false. PEAK stays seated.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(&seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(&locked)?));
    println!("PASS: the panel read held. A negative control is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn read_of(model: &LocalModel, sentence: &str) -> Result<Read> {
    let (mean, sum) = model.read_tuple(sentence)?;
    Ok(Read { mean, sum })
}

fn is_conflict(stored: &str, mean: &str, sum: &str) -> bool {
    let left = fields(stored);
    let mean = fields(mean);
    let sum = fields(sum);
    mean[0] == left[0] && mean[1] == left[1] && sum[0] == left[0] && sum[1] == left[1] && (mean[2] != left[2] || mean[3] != left[3])
}

fn grounded(sentence: &str, tuple: &str) -> bool {
    let [entity, context, relation, outcome] = fields(tuple);
    if entity.is_empty() || outcome.is_empty() || !has_word(sentence, entity) || !has_word(sentence, outcome) { return false; }
    if !context.is_empty() && !has_word(sentence, context) { return false; }
    match relation {
        "is" => has_word(sentence, "is"),
        "is not" => has_word(sentence, "is") && has_word(sentence, "not"),
        _ => false,
    }
}

fn has_word(sentence: &str, word: &str) -> bool {
    sentence.split_whitespace().any(|token| token == word)
}

fn fields(line: &str) -> [&str; 4] {
    let mut parts = line.split('|');
    [parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or("")]
}

fn suite_sentences() -> Result<(BTreeSet<&'static str>, BTreeSet<String>)> {
    let (diverse, anchors) = lesson(130)?;
    let mut lesson_rows = BTreeSet::new();
    for row in diverse.iter().chain(anchors.iter()) {
        lesson_rows.insert(row.sentence.clone());
    }
    let mut known = BTreeSet::new();
    for (_, bank) in banks() {
        for (sentence, _) in bank { known.insert(sentence); }
    }
    Ok((known, lesson_rows))
}
