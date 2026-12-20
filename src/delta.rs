//! v0.10.242. The written displacement is projected against every retained margin at once.
//! The retention sentences are not the evaluation set. Gold is not an argument.

use crate::clip::banks;
use crate::compiler::{LocalModel, SpanRow, SPAN_NONE_PARAMETERS};
use crate::foundation::{sha256_hex, LEADING_PARAMETERS, LEADING_READER};
use crate::quad::lesson;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

const SEATED_HASH: &str = "2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30";
const LOCKED_HASH: &str = "1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942";
const STEP: f64 = 0.01;
const SEEDS: [u64; 2] = [211, 223];
const PICKS: [(u64, u32); 2] = [(211, 2000), (223, 1600)];
const WINDOW: usize = 32;
const KINDS: [&str; 4] = ["affirmative unplaced", "affirmative placed", "negative unplaced", "negative placed"];
const OUTSIDE: &[&str] = &[
    "the civet is gray at butte",
    "at butte the civet is gray",
    "the kudu is not white at gulch",
    "at gulch the kudu is not white",
    "the saiga is dark at ridge",
    "at ridge the saiga is dark",
];

struct Item {
    sentence: &'static str,
    gold: String,
}

struct Kept {
    kind: &'static str,
    sentence: String,
    tuple: String,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let Some(locked) = crate::acquire::find_checkpoint(dir) else { bail!("the locked checkpoint is not on disk") };
    let seated_before = std::fs::read(&seated)?;
    let locked_before = std::fs::read(&locked)?;
    if sha256_hex(&seated_before) != SEATED_HASH { bail!("the seated file is not the recorded reader") }
    if sha256_hex(&locked_before) != LOCKED_HASH { bail!("the locked checkpoint moved") }
    println!("=== DELTA v0.10.242 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. The installed file is not trained.");
    println!("The retention sentences are not the evaluation set. The lesson label is not the target.");
    println!("The written displacement is projected against every retained margin together. Nothing is rescaled after that.");
    println!("This is not a new loss. A sequential projection is not this step.");
    println!("trained false. the seated file is not the target.");
    println!("the loss is loss sign. gold is a score. gold is not an argument. magnitude {STEP}. a larger magnitude is not tried.");
    println!("no parameter is added.");
    println!("sha256 {}", sha256_hex(&seated_before));
    println!("locked sha256 {}", sha256_hex(&locked_before));
    let (items, lesson_rows) = load()?;
    let eval: BTreeSet<&str> = items.iter().map(|item| item.sentence).collect();
    let texts: Vec<&str> = items.iter().map(|item| item.sentence).collect();
    for sentence in OUTSIDE {
        if sentence.len() > WINDOW { bail!("`{sentence}` does not fit the window") }
        if eval.contains(sentence) { bail!("`{sentence}` is an evaluation sentence") }
    }
    let mut prior_bytes = Vec::new();
    let mut models = Vec::new();
    let mut pick_lines = Vec::new();
    for (seed, step) in PICKS {
        let path = dir.join("maslow_v01202_pick").join(format!("watch-{seed}")).join(format!("watch-{seed}-{step}.safetensors"));
        if !path.is_file() { bail!("the pick file for seed {seed} is not on disk") }
        let model = LocalModel::open_none(&path)?;
        let mut lines = Vec::new();
        for item in &items { lines.push(model.read_tuple(item.sentence)?); }
        pick_lines.push(lines);
    }
    for seed in SEEDS {
        let path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if !path.is_file() { bail!("the phase 1 copy for seed {seed} is not on disk") }
        prior_bytes.push(std::fs::read(&path)?);
        let model = LocalModel::open_none(&path)?;
        if model.parameters() != SPAN_NONE_PARAMETERS { bail!("seed {seed} is not the span reader") }
        println!("delta {seed} unseated digest {}.", model.parameter_digest()?);
        models.push(model);
    }
    let mut base = Vec::new();
    for model in &models {
        let mut lines = Vec::new();
        for item in &items { lines.push(model.read_tuple(item.sentence)?); }
        base.push(lines);
    }
    let mut carried = Vec::new();
    for (index, item) in items.iter().enumerate() {
        let left = &base[0][index];
        let right = &base[1][index];
        if left.0 != left.1 || right.0 != right.1 || left.0 != right.0 { continue; }
        if !grounded(item.sentence, &left.0) || context_kind(&left.0) != "placed" { continue; }
        let moved = pick_lines[0][index].0 != left.0 || pick_lines[0][index].1 != left.1 || pick_lines[1][index].0 != right.0 || pick_lines[1][index].1 != right.1;
        if !moved { continue; }
        println!("delta carried `{}` `{}`. lesson {}.", item.sentence, left.0, lesson_rows.contains(item.sentence));
        carried.push((item.sentence, left.0.clone()));
    }
    println!("delta carried rows {}.", carried.len());
    let buckets = retention_candidates(&lesson_rows, &eval);
    for (kind, sentences) in KINDS.iter().zip(&buckets) {
        println!("delta candidates `{kind}` {}.", sentences.len());
    }
    let kept = freeze_retention(&models, &buckets)?;
    let kinds = kept.iter().map(|row| row.kind).collect::<BTreeSet<_>>().len();
    let mut entities = BTreeMap::<&str, BTreeSet<&str>>::new();
    for row in &kept {
        entities.entry(row.kind).or_default().insert(fields(&row.tuple)[0]);
    }
    for kind in KINDS {
        let count = entities.get(kind).map(BTreeSet::len).unwrap_or(0);
        println!("delta retained `{kind}` entities {count}.");
    }
    println!("delta retained kinds {kinds} of 4. rows {}.", kept.len());
    let covered = KINDS.iter().all(|kind| entities.get(kind).map(BTreeSet::len).unwrap_or(0) >= 4);
    if !covered {
        println!("delta step taken false. written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    let mut usable = Vec::new();
    for sentence in OUTSIDE {
        if lesson_rows.contains(*sentence) {
            println!("delta outside `{sentence}` lesson true.");
            continue;
        }
        let left = models[0].read_tuple(sentence)?;
        let right = models[1].read_tuple(sentence)?;
        println!("delta outside `{sentence}` 211 mean {} sum {}. 223 mean {} sum {}.", left.0, left.1, right.0, right.1);
        if left.0 == left.1 && right.0 == right.1 && left.0 == right.0 && grounded(sentence, &left.0) && context_kind(&left.0) == "placed" {
            usable.push((*sentence, left.0.clone()));
        }
    }
    let mut groups: BTreeMap<String, BTreeSet<&str>> = BTreeMap::new();
    for (sentence, tuple) in &usable { groups.entry(tuple.clone()).or_default().insert(*sentence); }
    groups.retain(|tuple, members| members.len() >= 2 && copula(tuple));
    println!("delta outside groups {}.", groups.len());
    if groups.is_empty() {
        println!("delta step taken false. written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    let mut evidence = Vec::new();
    let mut outside_sentences = Vec::new();
    for (tuple, members) in &groups {
        for sentence in members {
            evidence.push(span_row(sentence, tuple));
            outside_sentences.push(*sentence);
            println!("delta evidence `{sentence}` `{tuple}`.");
        }
    }
    let mut retained = Vec::new();
    let mut relations = Vec::new();
    for row in &kept {
        retained.push(span_row(&row.sentence, &row.tuple));
        relations.push(fields(&row.tuple)[2].to_string());
    }
    let mut probes = Vec::new();
    for tuple in groups.keys() {
        let probe = oppose(tuple);
        if probe.len() <= WINDOW { probes.push(probe); }
    }
    for probe in &probes { println!("delta probe `{probe}`. the probe is not a loss row."); }
    let mut evals = texts.clone();
    evals.extend(outside_sentences.iter().copied());
    evals.extend(kept.iter().map(|row| row.sentence.as_str()));
    evals.extend(probes.iter().map(String::as_str));
    let mut afters = Vec::new();
    let mut rejected_step = false;
    for (seed, model) in SEEDS.iter().zip(models.iter_mut()) {
        let digest = model.parameter_digest()?;
        let (loss, raw_bad, held, applied, views) = model.bound_step(&evidence, &retained, &relations, STEP, &evals, true)?;
        if model.parameter_digest()? != digest { bail!("seed {seed} was not restored") }
        afters.push(views.into_iter().map(|(_, after)| (after.mean_line, after.sum_line)).collect::<Vec<_>>());
        println!("delta {seed} loss {loss:.6}. raw margin violations {raw_bad} of {}. displacement held {held} of {}. applied {applied}.", kept.len(), kept.len());
        if !applied { rejected_step = true; }
    }
    let mut rejected = rejected_step;
    let mut gained: Option<BTreeSet<&str>> = None;
    for (seed, (before, after)) in SEEDS.iter().zip(base.iter().zip(&afters)) {
        let mut broken = 0usize;
        let mut fresh_hits = BTreeSet::new();
        for (index, item) in items.iter().enumerate() {
            let was = before[index].0 == item.gold && before[index].1 == item.gold;
            let now = after[index].0 == item.gold && after[index].1 == item.gold;
            if was && !now {
                broken += 1;
                rejected = true;
                println!("delta {seed} break `{}` mean {} -> {}. sum {} -> {}.", item.sentence, before[index].0, after[index].0, before[index].1, after[index].1);
            }
            if !was && now {
                fresh_hits.insert(item.sentence);
                println!("delta {seed} gained `{}` mean {} sum {}.", item.sentence, after[index].0, after[index].1);
            }
        }
        for (sentence, tuple) in &carried {
            let index = texts.iter().position(|text| text == sentence).unwrap();
            if after[index].0 != *tuple || after[index].1 != *tuple {
                rejected = true;
                println!("delta {seed} carried `{sentence}` moved. stored `{tuple}`. got mean {} sum {}.", after[index].0, after[index].1);
            }
        }
        println!("delta {seed} broken {broken}. gained {}.", fresh_hits.len());
        gained = Some(match gained {
            None => fresh_hits,
            Some(shared) => shared.intersection(&fresh_hits).copied().collect(),
        });
    }
    let shared_gain = gained.unwrap_or_default();
    for sentence in &shared_gain { println!("delta shared gained `{sentence}`."); }
    if shared_gain.is_empty() { rejected = true; }
    let outside_at = texts.len();
    let kept_at = outside_at + outside_sentences.len();
    for (seed, after) in SEEDS.iter().zip(&afters) {
        for (offset, sentence) in outside_sentences.iter().enumerate() {
            let tuple = groups.iter().find(|(_, members)| members.contains(sentence)).map(|(tuple, _)| tuple.as_str()).unwrap_or("");
            let got = &after[outside_at + offset];
            if got.0 != tuple || got.1 != tuple {
                rejected = true;
                println!("delta {seed} evidence `{sentence}` moved. stored `{tuple}`. got mean {} sum {}.", got.0, got.1);
            }
        }
        for (offset, row) in kept.iter().enumerate() {
            let got = &after[kept_at + offset];
            if got.0 != row.tuple || got.1 != row.tuple {
                rejected = true;
                println!("delta {seed} retained `{}` moved. stored `{}`. got mean {} sum {}.", row.sentence, row.tuple, got.0, got.1);
            }
        }
        let probe_at = kept_at + kept.len();
        for (offset, probe) in probes.iter().enumerate() {
            let got = &after[probe_at + offset];
            println!("delta {seed} probe `{probe}` mean {}. sum {}. not trained.", got.0, got.1);
        }
    }
    let mut fresh = LocalModel::untrained_span_none(701)?;
    if fresh.parameters() != SPAN_NONE_PARAMETERS { bail!("the untrained copy is not the span reader") }
    let (_loss, _raw, _held, _applied, fresh_views) = fresh.bound_step(&evidence, &retained, &relations, STEP, &texts, true)?;
    let mut untrained_match = false;
    for sentence in &shared_gain {
        let index = texts.iter().position(|text| text == sentence).unwrap();
        let now = fresh_views[index].1.mean_line == items[index].gold && fresh_views[index].1.sum_line == items[index].gold;
        println!("delta untrained `{sentence}` mean {} sum {}. matches {now}.", fresh_views[index].1.mean_line, fresh_views[index].1.sum_line);
        if now { untrained_match = true; }
    }
    if untrained_match { rejected = true; }
    if rejected {
        println!("delta written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    let folder = dir.join("maslow_v01242_unseated");
    if folder.exists() { bail!("the delta folder is already on disk") }
    std::fs::create_dir_all(&folder)?;
    let mut reload_failed = false;
    for ((seed, model), before) in SEEDS.iter().zip(models.iter_mut()).zip(&base) {
        let digest = model.parameter_digest()?;
        let (_loss, _raw, _held, applied, _) = model.bound_step(&evidence, &retained, &relations, STEP, &[], false)?;
        if !applied { bail!("seed {seed} had no feasible displacement to keep") }
        if model.parameter_digest()? == digest { bail!("seed {seed} did not keep the step") }
        let dest = folder.join(format!("watch-{seed}.safetensors"));
        model.write_weights(&dest)?;
        let loaded = LocalModel::open_none(&dest)?;
        if loaded.parameter_digest()? != model.parameter_digest()? {
            println!("delta {seed} reload digest mismatch.");
            reload_failed = true;
            break;
        }
        for (index, item) in items.iter().enumerate() {
            let (mean, sum) = loaded.read_tuple(item.sentence)?;
            let was = before[index].0 == item.gold && before[index].1 == item.gold;
            let now = mean == item.gold && sum == item.gold;
            if (was || shared_gain.contains(item.sentence)) && !now {
                println!("delta {seed} reload lost `{}` mean {mean} sum {sum}.", item.sentence);
                reload_failed = true;
            }
            if let Some((_, tuple)) = carried.iter().find(|(sentence, _)| *sentence == item.sentence) {
                if mean != *tuple || sum != *tuple {
                    println!("delta {seed} reload carried `{}` mean {mean} sum {sum}.", item.sentence);
                    reload_failed = true;
                }
            }
        }
        println!("delta {seed} reloaded digest {}.", loaded.parameter_digest()?);
    }
    if reload_failed {
        let _ = std::fs::remove_dir_all(&folder);
        println!("delta written false. phase 2 closed false.");
        return finish(dir, &seated, &locked, &seated_before, &locked_before, false);
    }
    for (seed, bytes) in SEEDS.iter().zip(&prior_bytes) {
        let path = dir.join("maslow_v01227_unseated").join(format!("watch-{seed}.safetensors"));
        if std::fs::read(&path)? != *bytes { bail!("the phase 1 copy for seed {seed} was overwritten") }
    }
    println!("delta written true. phase 2 closed true. PEAK stays seated. the copy is not installed.");
    finish(dir, &seated, &locked, &seated_before, &locked_before, true)
}

fn finish(dir: &Path, seated: &Path, locked: &Path, seated_before: &[u8], locked_before: &[u8], closed: bool) -> Result<()> {
    if std::fs::read(seated)? != seated_before || std::fs::read(locked)? != locked_before { bail!("a preserved file changed") }
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    println!("sha256 after {}", sha256_hex(&std::fs::read(seated)?));
    println!("locked sha256 after {}", sha256_hex(&std::fs::read(locked)?));
    if closed {
        println!("PASS: the delta transaction held. The copy is not a seated reader.");
    } else {
        println!("PASS: the delta read held. A failed check is not a seated reader.");
    }
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    let _ = dir;
    Ok(())
}

fn retention_candidates(lesson_rows: &BTreeSet<String>, eval: &BTreeSet<&str>) -> [Vec<String>; 4] {
    let mut buckets = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut seen = [BTreeSet::new(), BTreeSet::new(), BTreeSet::new(), BTreeSet::new()];
    let mut prep_count = [BTreeMap::new(), BTreeMap::new(), BTreeMap::new(), BTreeMap::new()];
    let outside: BTreeSet<&str> = OUTSIDE.iter().copied().collect();
    let mut rows: Vec<&String> = lesson_rows.iter().collect();
    rows.sort_by_key(|sentence| (sample_key(sentence), (*sentence).clone()));
    for sentence in rows {
        if sentence.len() > WINDOW || eval.contains(sentence.as_str()) || outside.contains(sentence.as_str()) { continue; }
        let negative = sentence.split_whitespace().any(|word| word == "not");
        let prep = preposition(sentence);
        let placed = prep != "none";
        let index = match (negative, placed) {
            (false, false) => 0,
            (false, true) => 1,
            (true, false) => 2,
            (true, true) => 3,
        };
        let key = format!("{}|{prep}", sample_key(sentence));
        if key.starts_with('|') || !seen[index].insert(key) { continue; }
        let count = prep_count[index].get(prep).copied().unwrap_or(0);
        if placed && count >= 6 { continue; }
        if buckets[index].len() >= 16 { continue; }
        buckets[index].push(sentence.clone());
        *prep_count[index].entry(prep).or_insert(0) += 1;
    }
    buckets
}

fn freeze_retention(models: &[LocalModel], buckets: &[Vec<String>; 4]) -> Result<Vec<Kept>> {
    let mut kept = Vec::new();
    for (kind, sentences) in KINDS.iter().zip(buckets) {
        let mut stable = Vec::new();
        for sentence in sentences {
            let left = models[0].read_tuple(sentence)?;
            let right = models[1].read_tuple(sentence)?;
            if left.0 != left.1 || right.0 != right.1 || left.0 != right.0 || !grounded(sentence, &left.0) { continue; }
            let relation = fields(&left.0)[2];
            let placed = context_kind(&left.0) == "placed";
            let matches = match *kind {
                "affirmative unplaced" => relation == "is" && !placed,
                "affirmative placed" => relation == "is" && placed,
                "negative unplaced" => relation == "is not" && !placed,
                "negative placed" => relation == "is not" && placed,
                _ => false,
            };
            if matches { stable.push((sentence.clone(), left.0)); }
        }
        let mut used_entity = BTreeSet::new();
        let mut used_prep: BTreeMap<&str, i32> = BTreeMap::new();
        while used_entity.len() < 4 {
            let mut choice: Option<(String, String)> = None;
            let mut best_count = i32::MAX;
            for (sentence, tuple) in &stable {
                let entity = fields(tuple)[0];
                if used_entity.contains(entity) { continue; }
                let prep = preposition(sentence);
                let count = used_prep.get(prep).copied().unwrap_or(0);
                if choice.is_none() || count < best_count || (count == best_count && sentence.as_str() < choice.as_ref().unwrap().0.as_str()) {
                    best_count = count;
                    choice = Some((sentence.clone(), tuple.clone()));
                }
            }
            let Some((sentence, tuple)) = choice else { break };
            let entity = fields(&tuple)[0].to_string();
            let prep = preposition(&sentence);
            println!("delta retained `{kind}` `{sentence}` `{tuple}` entity `{entity}`.");
            kept.push(Kept { kind, sentence, tuple });
            used_entity.insert(entity);
            *used_prep.entry(prep).or_insert(0) += 1;
        }
        if used_entity.len() < 4 {
            println!("delta retained `{kind}` entities {}.", used_entity.len());
        }
    }
    Ok(kept)
}

fn sample_key(sentence: &str) -> String {
    const SKIP: &[&str] = &["the", "a", "an", "at", "during", "in", "is", "not", "by", "while", "looks", "how"];
    sentence.split_whitespace().find(|word| !SKIP.contains(word)).unwrap_or("").to_string()
}

fn preposition(sentence: &str) -> &'static str {
    if sentence.split_whitespace().any(|word| word == "during") { "during" }
    else if sentence.split_whitespace().any(|word| word == "in") { "in" }
    else if sentence.split_whitespace().any(|word| word == "at") { "at" }
    else { "none" }
}

fn span_row(sentence: &str, tuple: &str) -> SpanRow {
    let [entity, context, _, outcome] = fields(tuple);
    SpanRow { sentence: sentence.to_string(), entity: entity.to_string(), context: context.to_string(), outcome: outcome.to_string() }
}

fn oppose(tuple: &str) -> String {
    let [entity, context, relation, outcome] = fields(tuple);
    if relation == "is" { format!("{entity} is not {outcome} at {context}") } else { format!("{entity} is {outcome} at {context}") }
}

fn copula(tuple: &str) -> bool { matches!(fields(tuple)[2], "is" | "is not") }

fn context_kind(tuple: &str) -> &'static str {
    if fields(tuple)[1].is_empty() { "absent" } else { "placed" }
}

fn load() -> Result<(Vec<Item>, BTreeSet<String>)> {
    let (diverse, anchors) = lesson(130)?;
    let mut lesson_rows = BTreeSet::new();
    for row in diverse.iter().chain(anchors.iter()) { lesson_rows.insert(row.sentence.clone()); }
    let mut items = Vec::new();
    let mut seen = BTreeSet::new();
    for (_, bank) in banks() {
        for (sentence, gold) in bank {
            if !seen.insert(sentence) { bail!("`{sentence}` is in two suites") }
            items.push(Item { sentence, gold });
        }
    }
    if items.len() != 70 { bail!("the suite is not 70 sentences") }
    Ok((items, lesson_rows))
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
    let bytes = sentence.as_bytes();
    let mut from = 0usize;
    while let Some(found) = sentence[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before = start == 0 || !bytes[start - 1].is_ascii_alphabetic();
        let after = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
        if before && after { return true; }
        from = start + 1;
    }
    false
}

fn fields(line: &str) -> [&str; 4] {
    let mut parts = line.split('|');
    [parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or(""), parts.next().unwrap_or("")]
}
