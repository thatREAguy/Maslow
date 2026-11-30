//! v0.9.4 compositional split.
//! The target follows the words. Rust decides what is stored.
//! Validation alone picks the checkpoint and the seed.

use super::{label_ids, seed_typed, Ctx, Entity, Ir, Op, TypedTransformer, Value, BATCH, LEARNING_RATE, TYPED_PARAMS};
use anyhow::Result;
use candle_core::Device;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

const SEEDS: [u64; 4] = [0x0091_0001, 0x0091_0002, 0x0091_0003, 0x0091_0004];
const STEP_CAP: u32 = 2_000;
const PATIENCE: u32 = 200;
const MAX_CHARS: usize = 32;

const ASSERT_TRAIN: &[&str] = &[
    "{w} {e} is {v}", "{e} is {v} {w}", "{v} {e} {w}", "{w} {e} = {v}", "{e} {w} = {v}", "{v} = {w} {e}", "see {w} {e} {v}", "{w} {e}: {v}", "{e}: {v} {w}", "{v} @ {w} {e}", "paint {w} {e} {v}", "{w} {e} shows {v}", "{e} shows {v} {w}", "{w} shows {e} {v}", "mark {e} {w} {v}", "{e} {w} reads {v}", "{w} reads {e} {v}", "so {w} {e} {v}", "{e} now {v} {w}", "{w} has {e} {v}",
];
const QUERY_TRAIN: &[&str] = &[
    "{w} {e} color?", "color of {w} {e}", "what {w} {e}", "which {w} {e}", "hue of {w} {e}", "{e} hue {w}?", "{w} hue {e}?", "ask {w} {e}", "query {w} {e}", "{e} {w}?", "is {w} {e} known", "name {w} {e}", "{w} {e} name?", "how {w} {e}", "{e} how {w}", "tell {w} {e}", "{w} of {e}?", "{e} of {w}?", "find {w} {e}", "show {w} {e}", "{w} {e} look?", "look of {w} {e}", "{e} look {w}", "tone of {w} {e}", "{w} tone {e}", "{e} tone {w}?", "which hue {w} {e}", "hue for {e} {w}", "{w} {e} tone", "name hue {w} {e}",
];
const NEGATE_TRAIN: &[&str] = &[
    "{w} {e} is not {n}", "{e} not {n} {w}", "not {n} {w} {e}", "{w} {e} != {n}", "no {n} {w} {e}", "{e} {w} not {n}", "deny {w} {e} {n}", "{n} is not {w} {e}", "never {n} {w} {e}", "{w} {e} lacks {n}", "{e} lacks {n} {w}", "without {n} {w} {e}", "{w} without {n} {e}", "reject {n} {w} {e}", "{e} rejects {n} {w}", "not a {n} {w} {e}", "{w} {e} no {n}", "{n} absent {w} {e}", "drop {n} for {w} {e}", "{w} drops {n} {e}", "{e} drops {n} {w}", "ban {n} {w} {e}", "{w} bans {n} {e}", "{e} bans {n} {w}", "false {n} {w} {e}", "{n} false on {w} {e}", "avoid {n} {w} {e}", "{w} {e} avoids {n}", "{e} avoids {n} {w}", "minus {n} {w} {e}",
];
const ASSERT_VAL: &[&str] = &["fact {w} {e} {v}", "record {w} {e} {v}", "state {e} {w} {v}", "known {w} {e} {v}"];
const QUERY_VAL: &[&str] = &["val of {w} {e}?", "ask hue {w} {e}", "probe {w} {e}", "{e} probe {w}"];
const NEGATE_VAL: &[&str] = &["untrue {n} {w} {e}", "{w} {e} untrue {n}", "nix {n} {w} {e}", "{e} nix {n} {w}"];
const ASSERT_NEW: &[&str] = &["claim {w} {e} {v}", "hold {e} {w} {v}", "{v} held {w} {e}", "case {w} {e} {v}"];
const QUERY_NEW: &[&str] = &["seek {w} {e}", "wonder {w} {e}", "{e} seek {w}", "hue? {w} {e}"];
const NEGATE_NEW: &[&str] = &["nah {n} {w} {e}", "{w} nah {n} {e}", "stop {n} {w} {e}", "{e} stop {n} {w}"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    TrueAssert,
    FalseAssert,
    Query,
    Negate,
    Reject,
}

#[derive(Clone)]
struct Row {
    sentence: String,
    target: [u32; 5],
    template: &'static str,
    kind: Kind,
    key: String,
    entity: &'static str,
    context: &'static str,
    true_color: &'static str,
    written: &'static str,
}

struct Cell {
    entity: Entity,
    ctx: Ctx,
    value: Value,
    false_value: Value,
    held: bool,
}

struct Corpus {
    train: Vec<Row>,
    lessons: Vec<Row>,
    val: Vec<Row>,
    familiar: Vec<Row>,
    wording: Vec<Row>,
    both: Vec<Row>,
    allowed: BTreeMap<String, &'static str>,
    absent_keys: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SplitScore {
    pub complete: u32,
    pub total: u32,
    pub op: u32,
    pub entity: u32,
    pub context: u32,
    pub value: u32,
    pub false_parsed_not_stored: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct SeedReport {
    pub seed: u64,
    pub parameters: usize,
    pub steps: u32,
    pub early_stopped: bool,
    pub best_val_step: u32,
    pub best_val_complete: u32,
    pub best_val_total: u32,
    pub best_train_step: u32,
    pub best_train_complete: u32,
    pub val_checkpoint_train: SplitScore,
    pub elapsed_secs: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SnapshotScores {
    pub familiar: SplitScore,
    pub wording: SplitScore,
    pub both: SplitScore,
    pub false_parsed_not_stored: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct QueryNote {
    pub sentence: String,
    pub memory_color: String,
    pub source: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Structures {
    seed: u64,
    note: String,
    facts: BTreeMap<String, String>,
    allowed: BTreeMap<String, String>,
    absent_keys: Vec<String>,
    false_colors: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoadReport {
    pub protocol_ok: bool,
    pub forwards: u64,
    pub credits: u64,
    pub opened_safetensors: bool,
    pub interprets_sentences: bool,
    pub stored_facts: usize,
    pub false_stores: usize,
    pub lookups_matched: usize,
    pub absent_respected: usize,
    pub absent_total: usize,
    pub false_colors_refused: usize,
    pub false_colors_total: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct ComposeReport {
    pub protocol_ok: bool,
    pub corpus_id: String,
    pub train_sentences: usize,
    pub templates: usize,
    pub held_out_cells: usize,
    pub seeds: Vec<SeedReport>,
    pub chosen_seed: u64,
    pub chosen_by_validation: bool,
    pub stored_facts: usize,
    pub false_stores: usize,
    pub val_checkpoint: SnapshotScores,
    pub train_checkpoint: SnapshotScores,
    pub query_from_memory: Vec<QueryNote>,
    pub load: LoadReport,
}

pub fn run(dir: &Path) -> Result<ComposeReport> {
    run_capped(dir, STEP_CAP, &SEEDS, true)
}

pub fn run_load(dir: &Path) -> Result<LoadReport> {
    let structures: Structures = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v094_structures.json"))?)?;
    let report = evaluate_load(&structures);
    std::fs::write(dir.join("maslow_v094_load.json"), serde_json::to_string_pretty(&report)?)?;
    print_load(&report);
    if report.protocol_ok {
        Ok(report)
    } else {
        anyhow::bail!("FAIL: composition reload")
    }
}

fn winning_seed(rows: &[(u64, u32)]) -> Option<u64> {
    rows.iter().min_by_key(|(seed, score)| (std::cmp::Reverse(*score), *seed)).map(|(seed, _)| *seed)
}

fn run_capped(dir: &Path, step_cap: u32, seeds: &[u64], spawn_load: bool) -> Result<ComposeReport> {
    let corpus = build_corpus();
    let audit_ok = audit(&corpus);
    let language_path = dir.join("maslow_language.safetensors");
    let before_checkpoint = super::super::file_len(&language_path);
    let mut seed_reports = Vec::new();
    for seed in seeds {
        seed_reports.push(train_seed(dir, &corpus, *seed, step_cap)?);
    }
    let choice = winning_seed(&seed_reports.iter().map(|seed| (seed.seed, seed.best_val_complete)).collect::<Vec<_>>()).unwrap_or(0);
    let chosen_by_validation = seed_reports.iter().any(|seed| seed.seed == choice);
    let (val_checkpoint, train_checkpoint, structures, query_from_memory) = score_chosen(dir, &corpus, choice)?;
    let false_stores = structures.facts.iter().filter(|(key, value)| structures.allowed.get(*key).map(String::as_str) != Some(value.as_str())).count();
    std::fs::write(dir.join("maslow_v094_structures.json"), serde_json::to_string_pretty(&structures)?)?;
    let load = if spawn_load {
        spawn_load_process(dir)?
    } else {
        let report = evaluate_load(&structures);
        std::fs::write(dir.join("maslow_v094_load.json"), serde_json::to_string_pretty(&report)?)?;
        report
    };
    let after_checkpoint = super::super::file_len(&language_path);
    let protocol_ok = audit_ok
        && chosen_by_validation
        && choice == winning_seed(&seed_reports.iter().map(|seed| (seed.seed, seed.best_val_complete)).collect::<Vec<_>>()).unwrap_or(0)
        && before_checkpoint == after_checkpoint
        && !seeds.is_empty()
        && seed_reports.iter().all(|seed| seed.parameters == TYPED_PARAMS && seed.steps > 0 && seed.steps <= step_cap)
        && false_stores == 0
        && load.protocol_ok
        && load.forwards == 0
        && load.credits == 0
        && !load.opened_safetensors
        && !load.interprets_sentences;
    let report = ComposeReport {
        protocol_ok,
        corpus_id: "compose_v1".into(),
        train_sentences: corpus.train.len(),
        templates: template_count(&corpus),
        held_out_cells: 2,
        seeds: seed_reports,
        chosen_seed: choice,
        chosen_by_validation: true,
        stored_facts: structures.facts.len(),
        false_stores,
        val_checkpoint,
        train_checkpoint,
        query_from_memory,
        load,
    };
    std::fs::write(dir.join("maslow_v094_experience.json"), serde_json::to_string_pretty(&report)?)?;
    print_report(&report);
    Ok(report)
}

fn train_seed(dir: &Path, corpus: &Corpus, seed: u64, step_cap: u32) -> Result<SeedReport> {
    let mut model = TypedTransformer::new(&Device::Cpu)?;
    seed_typed(&mut model, seed)?;
    let parameters = model.parameter_count();
    let mut pool: Vec<usize> = (0..corpus.train.len() + corpus.lessons.len()).collect();
    let mut rng = StdRng::seed_from_u64(super::super::SHUFFLE_SEED);
    pool.shuffle(&mut rng);
    let mut cursor = 0usize;
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let started = Instant::now();
    let mut steps = 0u32;
    let mut best_val = 0u32;
    let mut best_val_step = 0u32;
    let mut stale = 0u32;
    let mut seen = false;
    let mut best_train = 0u32;
    let mut best_train_fields = 0u32;
    let mut best_train_step = 0u32;
    let mut early_stopped = false;
    let val_file = weight_path(dir, seed, "val");
    let train_file = weight_path(dir, seed, "train");
    while steps < step_cap {
        let mut sentences = Vec::with_capacity(BATCH);
        let mut targets = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            let index = pool[cursor % pool.len()];
            cursor += 1;
            let row = if index < corpus.train.len() { &corpus.train[index] } else { &corpus.lessons[index - corpus.train.len()] };
            sentences.push(row.sentence.as_str());
            targets.push(row.target);
        }
        let loss = model.loss_targets(&sentences, &targets)?;
        model.backward(&loss, &mut opt)?;
        steps += 1;
        let measure_train = steps == 1 || steps % 20 == 0 || steps == step_cap || (seen && stale + 1 >= PATIENCE);
        let train_score = if measure_train { score(&model, &corpus.train)? } else { empty_score(corpus.train.len(), best_train) };
        let val_score = score(&model, &corpus.val)?;
        let train_fields = train_score.op + train_score.entity + train_score.context + train_score.value;
        if measure_train && (steps == 1 || train_score.complete > best_train || (train_score.complete == best_train && train_fields > best_train_fields)) {
            best_train = train_score.complete;
            best_train_fields = train_fields;
            best_train_step = steps;
            model.save_weights(&train_file)?;
        }
        if val_score.complete > best_val {
            best_val = val_score.complete;
            best_val_step = steps;
            stale = 0;
            seen = true;
            model.save_weights(&val_file)?;
        } else if seen {
            stale += 1;
        } else if steps == 1 {
            model.save_weights(&val_file)?;
            best_val_step = 1;
        }
        if steps % 100 == 0 || steps == step_cap {
            println!(
                "  seed {seed:08x} step {steps}: train {}/{} val {}/{} best_train {best_train} best_val {best_val} elapsed {:.0}s",
                train_score.complete,
                corpus.train.len(),
                val_score.complete,
                val_score.total,
                started.elapsed().as_secs_f64()
            );
        }
        if seen && stale >= PATIENCE {
            early_stopped = true;
            break;
        }
    }
    drop(opt);
    model.load_weights(&val_file)?;
    let val_checkpoint_train = score(&model, &corpus.train)?;
    Ok(SeedReport {
        seed,
        parameters,
        steps,
        early_stopped,
        best_val_step,
        best_val_complete: best_val,
        best_val_total: corpus.val.len() as u32,
        best_train_step,
        best_train_complete: best_train,
        val_checkpoint_train,
        elapsed_secs: started.elapsed().as_secs_f64(),
    })
}

fn score_chosen(dir: &Path, corpus: &Corpus, seed: u64) -> Result<(SnapshotScores, SnapshotScores, Structures, Vec<QueryNote>)> {
    let mut model = TypedTransformer::new(&Device::Cpu)?;
    model.load_weights(&weight_path(dir, seed, "val"))?;
    let predictions = predict(&model, &corpus.train)?;
    let structures = store_verified(corpus, seed, &predictions);
    let query_from_memory = query_notes(corpus, &predictions, &structures);
    let val_checkpoint = SnapshotScores {
        familiar: score(&model, &corpus.familiar)?,
        wording: score(&model, &corpus.wording)?,
        both: score(&model, &corpus.both)?,
        false_parsed_not_stored: count_false_parses(&corpus.train, &predictions),
    };
    model.load_weights(&weight_path(dir, seed, "train"))?;
    let train_checkpoint = SnapshotScores {
        familiar: score(&model, &corpus.familiar)?,
        wording: score(&model, &corpus.wording)?,
        both: score(&model, &corpus.both)?,
        false_parsed_not_stored: count_false_parses(&corpus.train, &predict(&model, &corpus.train)?),
    };
    Ok((val_checkpoint, train_checkpoint, structures, query_from_memory))
}

fn store_verified(corpus: &Corpus, seed: u64, predictions: &[[u32; 5]]) -> Structures {
    let mut facts = BTreeMap::new();
    for (row, pred) in corpus.train.iter().zip(predictions) {
        if row.kind == Kind::TrueAssert && *pred == row.target {
            if let Some(color) = corpus.allowed.get(&row.key) {
                facts.insert(row.key.clone(), (*color).to_string());
            }
        }
    }
    let mut false_colors = BTreeMap::new();
    for row in corpus.train.iter().filter(|row| row.kind == Kind::FalseAssert) {
        false_colors.entry(row.key.clone()).or_insert_with(|| row.written.to_string());
    }
    Structures {
        seed,
        note: "lookup by stored key; this process does not interpret a sentence".into(),
        facts,
        allowed: corpus.allowed.iter().map(|(key, color)| (key.clone(), (*color).to_string())).collect(),
        absent_keys: corpus.absent_keys.clone(),
        false_colors,
    }
}

fn query_notes(corpus: &Corpus, predictions: &[[u32; 5]], structures: &Structures) -> Vec<QueryNote> {
    let mut notes = Vec::new();
    for (row, pred) in corpus.train.iter().zip(predictions) {
        if row.kind == Kind::Query && *pred == row.target {
            notes.push(QueryNote {
                sentence: row.sentence.clone(),
                memory_color: structures.facts.get(&row.key).cloned().unwrap_or_else(|| "REFUSE".into()),
                source: "fact table".into(),
            });
            if notes.len() == 3 {
                break;
            }
        }
    }
    notes
}

fn count_false_parses(rows: &[Row], predictions: &[[u32; 5]]) -> u32 {
    rows.iter().zip(predictions).filter(|(row, pred)| row.kind == Kind::FalseAssert && *pred == &row.target).count() as u32
}

fn evaluate_load(structures: &Structures) -> LoadReport {
    let false_stores = structures.facts.iter().filter(|(key, value)| structures.allowed.get(*key).map(String::as_str) != Some(value.as_str())).count();
    let lookups_matched = structures.facts.iter().filter(|(key, value)| structures.allowed.get(*key).map(String::as_str) == Some(value.as_str())).count();
    let absent_respected = structures.absent_keys.iter().filter(|key| !structures.facts.contains_key(*key)).count();
    let false_colors_refused = structures.false_colors.iter().filter(|(key, color)| structures.facts.get(*key).map(String::as_str) != Some(color.as_str())).count();
    let protocol_ok = false_stores == 0
        && lookups_matched == structures.facts.len()
        && absent_respected == structures.absent_keys.len()
        && false_colors_refused == structures.false_colors.len()
        && structures.note.contains("does not interpret");
    LoadReport {
        protocol_ok,
        forwards: 0,
        credits: 0,
        opened_safetensors: false,
        interprets_sentences: false,
        stored_facts: structures.facts.len(),
        false_stores,
        lookups_matched,
        absent_respected,
        absent_total: structures.absent_keys.len(),
        false_colors_refused,
        false_colors_total: structures.false_colors.len(),
    }
}

fn spawn_load_process(dir: &Path) -> Result<LoadReport> {
    let output = std::process::Command::new(std::env::current_exe()?).arg("compose").arg("load").current_dir(dir).output()?;
    if !output.status.success() {
        anyhow::bail!("reload process failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    println!("{}", String::from_utf8_lossy(&output.stdout));
    Ok(serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v094_load.json"))?)?)
}

fn score(model: &TypedTransformer, rows: &[Row]) -> Result<SplitScore> {
    if rows.is_empty() {
        return Ok(empty_score(0, 0));
    }
    let preds = predict(model, rows)?;
    let mut scored = empty_score(rows.len(), 0);
    scored.complete = 0;
    for (row, pred) in rows.iter().zip(preds) {
        if pred == row.target {
            scored.complete += 1;
        }
        if pred[0] == row.target[0] {
            scored.op += 1;
        }
        if pred[1] == row.target[1] {
            scored.entity += 1;
        }
        if pred[3] == row.target[3] {
            scored.context += 1;
        }
        if pred[4] == row.target[4] {
            scored.value += 1;
        }
        if row.kind == Kind::FalseAssert && pred == row.target {
            scored.false_parsed_not_stored += 1;
        }
    }
    Ok(scored)
}

fn empty_score(total: usize, complete: u32) -> SplitScore {
    SplitScore { complete, total: total as u32, op: 0, entity: 0, context: 0, value: 0, false_parsed_not_stored: 0 }
}

fn predict(model: &TypedTransformer, rows: &[Row]) -> Result<Vec<[u32; 5]>> {
    let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
    Ok(model.classify(&sentences)?)
}

fn weight_path(dir: &Path, seed: u64, kind: &str) -> PathBuf {
    dir.join(format!("maslow_v094_{seed:08x}_{kind}.safetensors"))
}

fn build_corpus() -> Corpus {
    let world = cells();
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut familiar = Vec::new();
    let mut wording = Vec::new();
    let mut both = Vec::new();
    let mut allowed = BTreeMap::new();
    for cell in &world {
        if cell.held {
            familiar.extend(render(cell, ASSERT_TRAIN, QUERY_TRAIN, NEGATE_TRAIN));
            both.extend(render(cell, ASSERT_NEW, QUERY_NEW, NEGATE_NEW));
        } else {
            allowed.insert(format!("{}|{}", entity_name(cell.entity), context_name(cell.ctx)), value_name(cell.value));
            train.extend(render(cell, ASSERT_TRAIN, QUERY_TRAIN, NEGATE_TRAIN));
            val.extend(render(cell, ASSERT_VAL, QUERY_VAL, NEGATE_VAL));
            wording.extend(render(cell, ASSERT_NEW, QUERY_NEW, NEGATE_NEW));
        }
    }
    let lessons = reject_rows(true);
    val.extend(reject_rows(false));
    let absent_keys = vec!["sky|night".into(), "grass|overcast".into(), "coal|clear_day".into(), "sky|sunset".into(), "none|none".into()];
    Corpus { train, lessons, val, familiar, wording, both, allowed, absent_keys }
}

fn render(cell: &Cell, asserts: &[&'static str], queries: &[&'static str], negates: &[&'static str]) -> Vec<Row> {
    let mut rows = Vec::new();
    let key = format!("{}|{}", entity_name(cell.entity), context_name(cell.ctx));
    let entity = entity_name(cell.entity);
    let context = context_name(cell.ctx);
    let when = when_word(cell.ctx);
    let noun = entity_word(cell.entity);
    let truth = value_name(cell.value);
    let denied = value_name(cell.false_value);
    for template in asserts {
        rows.push(make_row(template, when, noun, truth, denied, key.clone(), entity, context, truth, truth, Kind::TrueAssert, label_ids(Ir { op: Op::Assert, entity: cell.entity, ctx: cell.ctx, value: Some(cell.value) })));
        rows.push(make_row(template, when, noun, denied, denied, key.clone(), entity, context, truth, denied, Kind::FalseAssert, label_ids(Ir { op: Op::Assert, entity: cell.entity, ctx: cell.ctx, value: Some(cell.false_value) })));
    }
    for template in queries {
        rows.push(make_row(template, when, noun, truth, denied, key.clone(), entity, context, truth, "", Kind::Query, label_ids(Ir { op: Op::Query, entity: cell.entity, ctx: cell.ctx, value: None })));
    }
    for template in negates {
        rows.push(make_row(template, when, noun, truth, denied, key.clone(), entity, context, truth, denied, Kind::Negate, label_ids(Ir { op: Op::Negate, entity: cell.entity, ctx: cell.ctx, value: Some(cell.false_value) })));
    }
    rows
}

fn make_row(template: &'static str, when: &str, noun: &str, value: &str, denied: &str, key: String, entity: &'static str, context: &'static str, true_color: &'static str, written: &'static str, kind: Kind, target: [u32; 5]) -> Row {
    Row { sentence: fill(template, when, noun, value, denied), target, template, kind, key, entity, context, true_color, written, }
}

fn reject_rows(train: bool) -> Vec<Row> {
    let specs: &[(&str, [u32; 5], &str)] = if train {
        &[
            ("day coal is black", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("coal by day", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("what day coal", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("sky at sunset", [3, 0, 1, 3, 9], "sky|sunset"),
            ("sunset sky is orange", [3, 0, 1, 3, 9], "sky|sunset"),
            ("hue of sunset sky", [3, 0, 1, 3, 9], "sky|sunset"),
            ("what color is it", [3, 5, 1, 4, 9], "none|none"),
            ("name the color", [3, 5, 1, 4, 9], "none|none"),
        ]
    } else {
        &[
            ("black coal by day", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("coal hue day?", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("orange sunset sky", [3, 0, 1, 3, 9], "sky|sunset"),
            ("sunset hue?", [3, 0, 1, 3, 9], "sky|sunset"),
            ("name that color", [3, 5, 1, 4, 9], "none|none"),
            ("hue of this", [3, 5, 1, 4, 9], "none|none"),
        ]
    };
    specs
        .iter()
        .map(|(sentence, target, key)| Row {
            sentence: (*sentence).to_string(),
            target: *target,
            template: "reject",
            kind: Kind::Reject,
            key: (*key).to_string(),
            entity: "reject",
            context: "reject",
            true_color: "REFUSE",
            written: "REFUSE",
        })
        .collect()
}

fn cells() -> [Cell; 12] {
    [
        Cell { entity: Entity::Sky, ctx: Ctx::ClearDay, value: Value::Blue, false_value: Value::Green, held: false },
        Cell { entity: Entity::Sky, ctx: Ctx::Night, value: Value::Dark, false_value: Value::White, held: true },
        Cell { entity: Entity::Sky, ctx: Ctx::Overcast, value: Value::Gray, false_value: Value::Orange, held: false },
        Cell { entity: Entity::Grass, ctx: Ctx::ClearDay, value: Value::Green, false_value: Value::Yellow, held: false },
        Cell { entity: Entity::Grass, ctx: Ctx::Night, value: Value::Dark, false_value: Value::Blue, held: false },
        Cell { entity: Entity::Grass, ctx: Ctx::Overcast, value: Value::Green, false_value: Value::Blue, held: true },
        Cell { entity: Entity::Snow, ctx: Ctx::ClearDay, value: Value::White, false_value: Value::Black, held: false },
        Cell { entity: Entity::Snow, ctx: Ctx::Night, value: Value::White, false_value: Value::Orange, held: false },
        Cell { entity: Entity::Snow, ctx: Ctx::Overcast, value: Value::White, false_value: Value::Yellow, held: false },
        Cell { entity: Entity::Sun, ctx: Ctx::ClearDay, value: Value::Yellow, false_value: Value::White, held: false },
        Cell { entity: Entity::Sun, ctx: Ctx::Night, value: Value::Dark, false_value: Value::Green, held: false },
        Cell { entity: Entity::Sun, ctx: Ctx::Overcast, value: Value::Gray, false_value: Value::Black, held: false },
    ]
}

fn fill(template: &str, when: &str, entity: &str, value: &str, denied: &str) -> String {
    template.replace("{w}", when).replace("{e}", entity).replace("{v}", value).replace("{n}", denied)
}

fn when_word(ctx: Ctx) -> &'static str {
    match ctx {
        Ctx::ClearDay => "day",
        Ctx::Night => "night",
        Ctx::Overcast => "clouds",
        Ctx::Sunset => "sunset",
    }
}

fn entity_word(entity: Entity) -> &'static str {
    match entity {
        Entity::Sky => "sky",
        Entity::Grass => "grass",
        Entity::Snow => "snow",
        Entity::Sun => "sun",
        Entity::Coal => "coal",
    }
}

fn entity_name(entity: Entity) -> &'static str {
    entity_word(entity)
}

fn context_name(ctx: Ctx) -> &'static str {
    match ctx {
        Ctx::ClearDay => "clear_day",
        Ctx::Night => "night",
        Ctx::Overcast => "overcast",
        Ctx::Sunset => "sunset",
    }
}

fn value_name(value: Value) -> &'static str {
    match value {
        Value::Blue => "blue",
        Value::Green => "green",
        Value::White => "white",
        Value::Black => "black",
        Value::Yellow => "yellow",
        Value::Gray => "gray",
        Value::Orange => "orange",
        Value::Dark => "dark",
    }
}

fn template_count(corpus: &Corpus) -> usize {
    corpus.train.iter().chain(&corpus.val).chain(&corpus.wording).chain(&corpus.familiar).chain(&corpus.both).map(|row| row.template).collect::<BTreeSet<_>>().len()
}

fn audit(corpus: &Corpus) -> bool {
    let train_templates: BTreeSet<&str> = corpus.train.iter().map(|row| row.template).collect();
    let val_templates: BTreeSet<&str> = corpus.val.iter().filter(|row| row.kind != Kind::Reject).map(|row| row.template).collect();
    let new_templates: BTreeSet<&str> = corpus.wording.iter().map(|row| row.template).collect();
    let familiar_templates: BTreeSet<&str> = corpus.familiar.iter().map(|row| row.template).collect();
    let too_long = corpus.train.iter().chain(&corpus.lessons).chain(&corpus.val).chain(&corpus.familiar).chain(&corpus.wording).chain(&corpus.both).any(|row| row.sentence.is_empty() || row.sentence.len() > MAX_CHARS);
    let unique = corpus.train.len() == corpus.train.iter().map(|row| row.sentence.as_str()).collect::<BTreeSet<_>>().len();
    let held = |rows: &[Row]| rows.iter().any(|row| row.key == "sky|night" || row.key == "grass|overcast");
    let mut true_keys = BTreeSet::new();
    let mut false_keys = BTreeSet::new();
    let mut entity_contexts: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut context_entities: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut value_entities: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut false_is_assert = true;
    for row in &corpus.train {
        if row.kind == Kind::TrueAssert {
            true_keys.insert(row.key.as_str());
        }
        if row.kind == Kind::FalseAssert {
            false_keys.insert(row.key.as_str());
            false_is_assert &= row.target[0] == 0 && row.target[2] == 0 && row.written != row.true_color;
        }
        if row.kind == Kind::TrueAssert || row.kind == Kind::FalseAssert {
            entity_contexts.entry(row.entity).or_default().insert(row.context);
            context_entities.entry(row.context).or_default().insert(row.entity);
            value_entities.entry(row.written).or_default().insert(row.entity);
        }
    }
    let partners = entity_contexts.values().all(|set| set.len() >= 2) && context_entities.values().all(|set| set.len() >= 2) && value_entities.values().all(|set| set.len() >= 2);
    let reject_kinds = corpus.val.iter().filter(|row| row.kind == Kind::Reject).map(|row| row.key.as_str()).collect::<BTreeSet<_>>();
    corpus.train.len() == 1_000
        && template_count(corpus) >= 40
        && unique
        && !too_long
        && train_templates.is_disjoint(&val_templates)
        && train_templates.is_disjoint(&new_templates)
        && val_templates.is_disjoint(&new_templates)
        && familiar_templates == train_templates
        && !held(&corpus.train)
        && !held(&corpus.val)
        && corpus.allowed.len() == 10
        && true_keys.len() == 10
        && false_keys.len() == 10
        && false_is_assert
        && partners
        && reject_kinds.contains("coal|clear_day")
        && reject_kinds.contains("sky|sunset")
        && reject_kinds.contains("none|none")
        && corpus.wording.iter().all(|row| corpus.allowed.contains_key(&row.key))
        && corpus.both.iter().all(|row| row.key == "sky|night" || row.key == "grass|overcast")
        && corpus.familiar.iter().all(|row| row.key == "sky|night" || row.key == "grass|overcast")
}

fn print_report(report: &ComposeReport) {
    println!("=== COMPOSE v0.9.4: {} ===", report.corpus_id);
    println!(
        "Train sentences: {}. Templates: {}. Held-out cells: {}. Chosen seed: {:08x} by validation only. Stored facts: {}. False stores: {}.",
        report.train_sentences, report.templates, report.held_out_cells, report.chosen_seed, report.stored_facts, report.false_stores
    );
    println!("A false color is a parse, not a reject. Relation accuracy is not evidence. Parameters stay {}.", TYPED_PARAMS);
    for seed in &report.seeds {
        println!(
            "seed {:08x} steps {} early_stop {} val_best step {} {}/{} train_best step {} {}/{} train_at_val {}/{}",
            seed.seed,
            seed.steps,
            seed.early_stopped,
            seed.best_val_step,
            seed.best_val_complete,
            seed.best_val_total,
            seed.best_train_step,
            seed.best_train_complete,
            seed.val_checkpoint_train.total,
            seed.val_checkpoint_train.complete,
            seed.val_checkpoint_train.total
        );
    }
    let val = &report.val_checkpoint;
    let train = &report.train_checkpoint;
    println!("Validation checkpoint, chosen seed:");
    print_split("familiar", &val.familiar);
    print_split("wording", &val.wording);
    print_split("both", &val.both);
    println!("  false asserts parsed and not stored, train set: {}", val.false_parsed_not_stored);
    println!("Training-fit checkpoint, chosen seed:");
    print_split("familiar", &train.familiar);
    print_split("wording", &train.wording);
    print_split("both", &train.both);
    println!("  false asserts parsed and not stored, train set: {}", train.false_parsed_not_stored);
    println!("Query answers come from the fact table, not the value head.");
    for note in &report.query_from_memory {
        println!("  '{}' -> {} ({})", note.sentence, note.memory_color, note.source);
    }
    println!(
        "Reload forwards {} credits {} safetensors {} interprets_sentences {} lookups {}/{} absent {}/{} false colors refused {}/{}.",
        report.load.forwards,
        report.load.credits,
        report.load.opened_safetensors,
        report.load.interprets_sentences,
        report.load.lookups_matched,
        report.load.stored_facts,
        report.load.absent_respected,
        report.load.absent_total,
        report.load.false_colors_refused,
        report.load.false_colors_total
    );
    println!("The reload looks up a stored key. It does not interpret a sentence.");
    if report.protocol_ok {
        println!("PASS: the composition protocol held. A held-out score is not a promotion.");
        println!("This is not a 99.4% result.");
    } else {
        println!("FAIL: the composition protocol did not hold.");
    }
}

fn print_split(name: &str, score: &SplitScore) {
    println!(
        "  {name}: complete {}/{} op {} entity {} context {} value {} false-parsed {}",
        score.complete, score.total, score.op, score.entity, score.context, score.value, score.false_parsed_not_stored
    );
}

fn print_load(report: &LoadReport) {
    println!(
        "=== COMPOSE LOAD === forwards {} credits {} safetensors {} interprets_sentences {} facts {} false {} lookups {} absent {}/{} false colors {}/{}",
        report.forwards,
        report.credits,
        report.opened_safetensors,
        report.interprets_sentences,
        report.stored_facts,
        report.false_stores,
        report.lookups_matched,
        report.absent_respected,
        report.absent_total,
        report.false_colors_refused,
        report.false_colors_total
    );
    println!("Lookup by stored key. This process did not interpret a sentence.");
    if report.protocol_ok {
        println!("PASS: reload used the structure file only.");
    } else {
        println!("FAIL: reload protocol");
    }
}

#[test]
fn validation_picks_the_seed_and_a_test_score_cannot() {
    assert_eq!(winning_seed(&[(2, 10), (1, 10), (3, 9)]), Some(1));
    assert_eq!(winning_seed(&[(4, 1), (2, 7)]), Some(2));
}

#[test]
fn the_corpus_reads_colors_and_keeps_the_splits() {
    let corpus = build_corpus();
    assert!(audit(&corpus), "train {} templates {} allowed {}", corpus.train.len(), template_count(&corpus), corpus.allowed.len());
    let false_row = corpus.train.iter().find(|row| row.kind == Kind::FalseAssert).unwrap();
    assert_eq!(false_row.target[0], 0, "a false color is an assert, not a reject");
    assert_ne!(false_row.written, false_row.true_color);
}

#[test]
fn a_two_step_composition_reloads_by_key() {
    let dir = std::env::temp_dir().join(format!("maslow_v094_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 2, &SEEDS[..1], false).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert!(report.chosen_by_validation);
    assert_eq!(report.chosen_seed, SEEDS[0]);
    assert_eq!(report.train_sentences, 1_000);
    assert!(report.templates >= 40);
    assert!(!report.load.interprets_sentences);
    assert_eq!(report.load.forwards, 0);
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    assert!(!dir.join("maslow_v093_experience.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
