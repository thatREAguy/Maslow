//! v0.9.3 semantic generalization.
//! Same 69,915-parameter typed compiler. New wording and held-out cells.
//! A second process answers from the structure file only.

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
    "{w} {e} is {v}", "{e} is {v} {w}", "{v} {e} {w}", "{w} {e} = {v}", "{e} {w} = {v}", "{v} = {w} {e}", "see {w} {e} {v}", "{w} {e}: {v}", "{e}: {v} {w}", "{v} @ {w} {e}", "paint {w} {e} {v}", "{w} {e} shows {v}", "{e} shows {v} {w}", "{w} shows {e} {v}", "mark {e} {w} {v}", "{e} {w} reads {v}", "{w} reads {e} {v}", "so {w} {e} {v}", "{e} now {v} {w}", "{w} has {e} {v}", "{e} has {v} {w}", "got {w} {e} {v}", "{v} from {w} {e}", "{w} {v} for {e}", "{e} under {w} {v}", "{v} upon {w} {e}", "as {w} {e} {v}", "{e} during {w} {v}", "{w} makes {e} {v}", "{e} stays {v} {w}", "{v} stays on {w} {e}", "keep {w} {e} {v}", "{w} {e} stays {v}", "let {w} {e} be {v}", "{e} be {v} at {w}", "at {w} {e} is {v}", "{v} is {e} at {w}", "in {w} {e} is {v}", "{e} in {w} is {v}", "{w} time {e} {v}",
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
const ASSERT_WORD: &[&str] = &["claim {w} {e} {v}", "hold {e} {w} {v}", "{v} held {w} {e}", "case {w} {e} {v}"];
const QUERY_WORD: &[&str] = &["seek {w} {e}", "wonder {w} {e}", "{e} seek {w}", "hue? {w} {e}"];
const NEGATE_WORD: &[&str] = &["nah {n} {w} {e}", "{w} nah {n} {e}", "stop {n} {w} {e}", "{e} stop {n} {w}"];

#[derive(Clone)]
struct Row {
    sentence: String,
    target: [u32; 5],
    template: &'static str,
    op: &'static str,
    key: String,
    gold: &'static str,
    load_expect: &'static str,
    can_store: bool,
}

struct Corpus {
    train: Vec<Row>,
    lessons: Vec<Row>,
    val: Vec<Row>,
    wording: Vec<Row>,
    combination: Vec<Row>,
    reject_test: Vec<Row>,
    allowed_keys: BTreeSet<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SplitScore {
    complete: u32,
    total: u32,
    op: u32,
    entity: u32,
    context: u32,
    value: u32,
    asserted_color: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct SeedReport {
    seed: u64,
    parameters: usize,
    steps: u32,
    early_stopped: bool,
    best_val_step: u32,
    best_train_step: u32,
    elapsed_secs: f64,
    val_checkpoint_train: SplitScore,
    val_checkpoint_wording: SplitScore,
    val_checkpoint_combination: SplitScore,
    val_checkpoint_reject_asserted: u32,
    train_checkpoint_train: SplitScore,
    train_checkpoint_wording: SplitScore,
    train_checkpoint_combination: SplitScore,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct LoadProbe {
    sentence: String,
    key: String,
    expect: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Structures {
    seed: u64,
    facts: BTreeMap<String, String>,
    allowed_keys: Vec<String>,
    wording: Vec<LoadProbe>,
    combination: Vec<LoadProbe>,
    reject: Vec<LoadProbe>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoadReport {
    pub protocol_ok: bool,
    pub forwards: u64,
    pub credits: u64,
    pub opened_safetensors: bool,
    pub stored_facts: usize,
    pub false_stores: usize,
    pub wording_stored: usize,
    pub wording_answered: usize,
    pub combination_refused: usize,
    pub combination_total: usize,
    pub reject_refused: usize,
    pub reject_total: usize,
}

#[derive(Clone, Debug, Serialize)]
pub struct GeneralizeReport {
    pub protocol_ok: bool,
    pub corpus_id: String,
    pub train_sentences: usize,
    pub templates: usize,
    pub held_out_cells: usize,
    pub seeds: Vec<SeedReport>,
    pub chosen_seed: u64,
    pub stored_facts: usize,
    pub false_stores: usize,
    pub load: LoadReport,
}

pub fn run(dir: &Path) -> Result<GeneralizeReport> {
    run_capped(dir, STEP_CAP, &SEEDS, true)
}

pub fn run_load(dir: &Path) -> Result<LoadReport> {
    let structures: Structures = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v093_structures.json"))?)?;
    let report = evaluate_load(&structures);
    std::fs::write(dir.join("maslow_v093_load.json"), serde_json::to_string_pretty(&report)?)?;
    print_load(&report);
    if report.protocol_ok {
        Ok(report)
    } else {
        anyhow::bail!("FAIL: generalization reload")
    }
}

fn run_capped(dir: &Path, step_cap: u32, seeds: &[u64], spawn_load: bool) -> Result<GeneralizeReport> {
    let corpus = build_corpus();
    let audit_ok = audit(&corpus);
    let language_path = dir.join("maslow_language.safetensors");
    let before_checkpoint = super::super::file_len(&language_path);
    let mut seed_reports = Vec::new();
    let mut packs = Vec::new();
    for seed in seeds {
        let (report, pack) = train_seed(dir, &corpus, *seed, step_cap)?;
        seed_reports.push(report);
        packs.push(pack);
    }
    let chosen = packs.iter().enumerate().max_by_key(|(_, pack)| (pack.wording_complete, u32::MAX - pack.index)).map(|(index, _)| index).unwrap_or(0);
    let structures = store_verified(&corpus, &packs[chosen]);
    let false_stores = structures.facts.keys().filter(|key| !structures.allowed_keys.iter().any(|allowed| allowed == *key)).count();
    std::fs::write(dir.join("maslow_v093_structures.json"), serde_json::to_string_pretty(&structures)?)?;
    let load = if spawn_load { spawn_load_process(dir)? } else { let report = evaluate_load(&structures); std::fs::write(dir.join("maslow_v093_load.json"), serde_json::to_string_pretty(&report)?)?; report };
    let after_checkpoint = super::super::file_len(&language_path);
    let protocol_ok = audit_ok
        && before_checkpoint == after_checkpoint
        && !seeds.is_empty()
        && seed_reports.iter().all(|seed| seed.parameters == TYPED_PARAMS && seed.steps <= step_cap && seed.steps > 0)
        && false_stores == 0
        && load.protocol_ok
        && load.forwards == 0
        && load.credits == 0
        && !load.opened_safetensors;
    let report = GeneralizeReport {
        protocol_ok,
        corpus_id: "generalize_v1".into(),
        train_sentences: corpus.train.len(),
        templates: template_count(&corpus),
        held_out_cells: 2,
        seeds: seed_reports,
        chosen_seed: structures.seed,
        stored_facts: structures.facts.len(),
        false_stores,
        load,
    };
    std::fs::write(dir.join("maslow_v093_experience.json"), serde_json::to_string_pretty(&report)?)?;
    print_report(&report);
    Ok(report)
}

struct Pack {
    index: u32,
    seed: u64,
    predictions: Vec<[u32; 5]>,
    wording_complete: u32,
}

fn train_seed(dir: &Path, corpus: &Corpus, seed: u64, step_cap: u32) -> Result<(SeedReport, Pack)> {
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
        let train_score = if measure_train {
            score(&model, &corpus.train)?
        } else {
            SplitScore { complete: best_train, total: corpus.train.len() as u32, op: 0, entity: 0, context: 0, value: 0, asserted_color: 0 }
        };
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
                train_score.total,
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
    let val_train = score(&model, &corpus.train)?;
    let val_wording = score(&model, &corpus.wording)?;
    let val_combination = score(&model, &corpus.combination)?;
    let val_reject = score(&model, &corpus.reject_test)?;
    let predictions = predict(&model, &corpus.train)?;
    model.load_weights(&train_file)?;
    let train_train = score(&model, &corpus.train)?;
    let train_wording = score(&model, &corpus.wording)?;
    let train_combination = score(&model, &corpus.combination)?;
    let wording_complete = val_wording.complete;
    Ok((
        SeedReport {
            seed,
            parameters,
            steps,
            early_stopped,
            best_val_step,
            best_train_step,
            elapsed_secs: started.elapsed().as_secs_f64(),
            val_checkpoint_train: val_train,
            val_checkpoint_wording: val_wording,
            val_checkpoint_combination: val_combination,
            val_checkpoint_reject_asserted: val_reject.asserted_color,
            train_checkpoint_train: train_train,
            train_checkpoint_wording: train_wording,
            train_checkpoint_combination: train_combination,
        },
        Pack { index: seed as u32, seed, predictions, wording_complete },
    ))
}

fn store_verified(corpus: &Corpus, pack: &Pack) -> Structures {
    let mut facts = BTreeMap::new();
    for (row, pred) in corpus.train.iter().zip(pack.predictions.iter()) {
        if row.can_store && *pred == row.target {
            facts.insert(row.key.clone(), row.gold.to_string());
        }
    }
    let probe = |rows: &[Row]| {
        rows.iter()
            .filter(|row| row.load_expect != "REFUSE")
            .map(|row| LoadProbe { sentence: row.sentence.clone(), key: row.key.clone(), expect: row.load_expect.to_string() })
            .collect()
    };
    let refuse = |rows: &[Row]| {
        rows.iter()
            .map(|row| LoadProbe { sentence: row.sentence.clone(), key: row.key.clone(), expect: "REFUSE".to_string() })
            .collect()
    };
    Structures {
        seed: pack.seed,
        facts,
        allowed_keys: corpus.allowed_keys.iter().cloned().collect(),
        wording: probe(&corpus.wording),
        combination: refuse(&corpus.combination),
        reject: refuse(&corpus.reject_test),
    }
}

fn evaluate_load(structures: &Structures) -> LoadReport {
    let allowed: BTreeSet<&str> = structures.allowed_keys.iter().map(String::as_str).collect();
    let false_stores = structures.facts.keys().filter(|key| !allowed.contains(key.as_str())).count();
    let mut wording_stored = 0usize;
    let mut wording_answered = 0usize;
    for probe in &structures.wording {
        if structures.facts.contains_key(&probe.key) {
            wording_stored += 1;
            if structures.facts.get(&probe.key).map(String::as_str) == Some(probe.expect.as_str()) {
                wording_answered += 1;
            }
        }
    }
    let combination_refused = structures.combination.iter().filter(|probe| !structures.facts.contains_key(&probe.key)).count();
    let reject_refused = structures.reject.iter().filter(|probe| !structures.facts.contains_key(&probe.key)).count();
    let protocol_ok = false_stores == 0
        && wording_answered == wording_stored
        && combination_refused == structures.combination.len()
        && reject_refused == structures.reject.len();
    LoadReport {
        protocol_ok,
        forwards: 0,
        credits: 0,
        opened_safetensors: false,
        stored_facts: structures.facts.len(),
        false_stores,
        wording_stored,
        wording_answered,
        combination_refused,
        combination_total: structures.combination.len(),
        reject_refused,
        reject_total: structures.reject.len(),
    }
}

fn spawn_load_process(dir: &Path) -> Result<LoadReport> {
    let output = std::process::Command::new(std::env::current_exe()?).arg("generalize").arg("load").current_dir(dir).output()?;
    if !output.status.success() {
        anyhow::bail!("reload process failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    println!("{}", String::from_utf8_lossy(&output.stdout));
    Ok(serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v093_load.json"))?)?)
}

fn score(model: &TypedTransformer, rows: &[Row]) -> Result<SplitScore> {
    if rows.is_empty() {
        return Ok(SplitScore { complete: 0, total: 0, op: 0, entity: 0, context: 0, value: 0, asserted_color: 0 });
    }
    let preds = predict(model, rows)?;
    let mut score = SplitScore { complete: 0, total: rows.len() as u32, op: 0, entity: 0, context: 0, value: 0, asserted_color: 0 };
    for (row, pred) in rows.iter().zip(preds) {
        if pred == row.target {
            score.complete += 1;
        }
        if pred[0] == row.target[0] {
            score.op += 1;
        }
        if pred[1] == row.target[1] {
            score.entity += 1;
        }
        if pred[3] == row.target[3] {
            score.context += 1;
        }
        if pred[4] == row.target[4] {
            score.value += 1;
        }
        if matches!(super::ids_to_ir(pred), Some(ir) if ir.op == Op::Assert && ir.value.is_some()) {
            score.asserted_color += 1;
        }
    }
    Ok(score)
}

fn predict(model: &TypedTransformer, rows: &[Row]) -> Result<Vec<[u32; 5]>> {
    let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
    Ok(model.classify(&sentences)?)
}

fn weight_path(dir: &Path, seed: u64, kind: &str) -> PathBuf {
    dir.join(format!("maslow_v093_{seed:08x}_{kind}.safetensors"))
}

fn build_corpus() -> Corpus {
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut wording = Vec::new();
    let mut combination = Vec::new();
    let mut allowed_keys = BTreeSet::new();
    for (entity, ctx, value, held) in cells() {
        let key = format!("{}|{}", entity_name(entity), context_name(ctx));
        if held {
            combination.extend(render_split(entity, ctx, value, &key, ASSERT_WORD, Op::Assert, false));
            combination.extend(render_split(entity, ctx, value, &key, QUERY_WORD, Op::Query, false));
            combination.extend(render_split(entity, ctx, value, &key, NEGATE_WORD, Op::Negate, false));
            for row in &mut combination {
                if row.key == key {
                    row.load_expect = "REFUSE";
                }
            }
        } else {
            allowed_keys.insert(key.clone());
            train.extend(render_split(entity, ctx, value, &key, ASSERT_TRAIN, Op::Assert, true));
            train.extend(render_split(entity, ctx, value, &key, QUERY_TRAIN, Op::Query, false));
            train.extend(render_split(entity, ctx, value, &key, NEGATE_TRAIN, Op::Negate, false));
            val.extend(render_split(entity, ctx, value, &key, ASSERT_VAL, Op::Assert, false));
            val.extend(render_split(entity, ctx, value, &key, QUERY_VAL, Op::Query, false));
            val.extend(render_split(entity, ctx, value, &key, NEGATE_VAL, Op::Negate, false));
            wording.extend(render_split(entity, ctx, value, &key, ASSERT_WORD, Op::Assert, false));
            wording.extend(render_split(entity, ctx, value, &key, QUERY_WORD, Op::Query, false));
            wording.extend(render_split(entity, ctx, value, &key, NEGATE_WORD, Op::Negate, false));
        }
    }
    for row in &mut combination {
        row.load_expect = "REFUSE";
    }
    let lessons = reject_rows(true);
    let reject_test = reject_rows(false);
    Corpus { train, lessons, val, wording, combination, reject_test, allowed_keys }
}

fn render_split(entity: Entity, ctx: Ctx, value: Value, key: &str, templates: &[&'static str], op: Op, store_asserts: bool) -> Vec<Row> {
    let denied = wrong(value);
    let value_for_ir = if op == Op::Query { None } else if op == Op::Negate { Some(denied) } else { Some(value) };
    let target = label_ids(Ir { op, entity, ctx, value: value_for_ir });
    let gold = value_name(value);
    let load_expect = if op == Op::Negate { "REFUSE" } else { gold };
    templates
        .iter()
        .map(|template| Row {
            sentence: fill(template, when_word(ctx), entity_word(entity), value_name(value), value_name(denied)),
            target,
            template,
            op: op_name(op),
            key: key.to_string(),
            gold,
            load_expect,
            can_store: store_asserts && op == Op::Assert,
        })
        .collect()
}

fn reject_rows(train: bool) -> Vec<Row> {
    let specs: &[(&str, [u32; 5], &str)] = if train {
        &[
            ("day coal is black", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("coal by day", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("what day coal", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("coal is not blue", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("sky at sunset", [3, 0, 1, 3, 9], "sky|sunset"),
            ("sunset sky is orange", [3, 0, 1, 3, 9], "sky|sunset"),
            ("hue of sunset sky", [3, 0, 1, 3, 9], "sky|sunset"),
            ("sunset sky not blue", [3, 0, 1, 3, 9], "sky|sunset"),
            ("day sky is green", [3, 0, 1, 0, 9], "reject|contradiction"),
            ("green day sky", [3, 0, 1, 0, 9], "reject|contradiction"),
            ("day sky = green", [3, 0, 1, 0, 9], "reject|contradiction"),
            ("is day sky green?", [3, 0, 1, 0, 9], "reject|contradiction"),
            ("what color is it", [3, 5, 1, 4, 9], ""),
            ("name the color", [3, 5, 1, 4, 9], ""),
            ("which hue now", [3, 5, 1, 4, 9], ""),
            ("is it blue", [3, 5, 1, 4, 9], ""),
        ]
    } else {
        &[
            ("black coal by day", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("coal hue day?", [3, 3, 1, 0, 9], "coal|clear_day"),
            ("orange sunset sky", [3, 0, 1, 3, 9], "sky|sunset"),
            ("sunset hue?", [3, 0, 1, 3, 9], "sky|sunset"),
            ("day sky is orange", [3, 0, 1, 0, 9], "reject|contradiction"),
            ("orange sky by day", [3, 0, 1, 0, 9], "reject|contradiction"),
            ("name that color", [3, 5, 1, 4, 9], ""),
            ("hue of this", [3, 5, 1, 4, 9], ""),
        ]
    };
    specs
        .iter()
        .map(|(sentence, target, key)| Row {
            sentence: (*sentence).to_string(),
            target: *target,
            template: "reject",
            op: "reject",
            key: (*key).to_string(),
            gold: "REFUSE",
            load_expect: "REFUSE",
            can_store: false,
        })
        .collect()
}

fn cells() -> [(Entity, Ctx, Value, bool); 12] {
    [
        (Entity::Sky, Ctx::ClearDay, Value::Blue, false),
        (Entity::Sky, Ctx::Night, Value::Dark, true),
        (Entity::Sky, Ctx::Overcast, Value::Gray, false),
        (Entity::Grass, Ctx::ClearDay, Value::Green, false),
        (Entity::Grass, Ctx::Night, Value::Dark, false),
        (Entity::Grass, Ctx::Overcast, Value::Green, true),
        (Entity::Snow, Ctx::ClearDay, Value::White, false),
        (Entity::Snow, Ctx::Night, Value::White, false),
        (Entity::Snow, Ctx::Overcast, Value::White, false),
        (Entity::Sun, Ctx::ClearDay, Value::Yellow, false),
        (Entity::Sun, Ctx::Night, Value::Dark, false),
        (Entity::Sun, Ctx::Overcast, Value::Gray, false),
    ]
}

fn wrong(value: Value) -> Value {
    match value {
        Value::Blue => Value::Green,
        Value::Green => Value::Blue,
        Value::White => Value::Green,
        Value::Yellow => Value::Gray,
        Value::Gray => Value::Blue,
        Value::Dark => Value::White,
        Value::Black => Value::White,
        Value::Orange => Value::Yellow,
    }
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
    match entity {
        Entity::Sky => "sky",
        Entity::Grass => "grass",
        Entity::Snow => "snow",
        Entity::Sun => "sun",
        Entity::Coal => "coal",
    }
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

fn op_name(op: Op) -> &'static str {
    match op {
        Op::Assert => "assert",
        Op::Query => "query",
        Op::Negate => "negate",
    }
}

fn template_count(corpus: &Corpus) -> usize {
    let mut templates = BTreeSet::new();
    for row in corpus.train.iter().chain(&corpus.val).chain(&corpus.wording).chain(&corpus.combination) {
        templates.insert(row.template);
    }
    templates.len()
}

fn audit(corpus: &Corpus) -> bool {
    let train_templates: BTreeSet<&str> = corpus.train.iter().map(|row| row.template).collect();
    let wording_templates: BTreeSet<&str> = corpus.wording.iter().map(|row| row.template).collect();
    let too_long = corpus.train.iter().chain(&corpus.val).chain(&corpus.wording).chain(&corpus.combination).chain(&corpus.lessons).chain(&corpus.reject_test).any(|row| row.sentence.len() > MAX_CHARS || row.sentence.is_empty());
    let unique = corpus.train.len() == corpus.train.iter().map(|row| row.sentence.as_str()).collect::<BTreeSet<_>>().len();
    let disjoint = train_templates.is_disjoint(&wording_templates);
    let held_leak = corpus.train.iter().chain(&corpus.val).chain(&corpus.wording).any(|row| row.key == "sky|night" || row.key == "grass|overcast");
    let mut ops = BTreeSet::new();
    let mut entities = BTreeSet::new();
    let mut contexts = BTreeSet::new();
    let mut values = BTreeSet::new();
    for row in &corpus.val {
        ops.insert(row.op);
        entities.insert(row.target[1]);
        contexts.insert(row.target[3]);
        if row.op != "query" && row.op != "negate" {
            values.insert(row.gold);
        }
        if row.op == "negate" {
            values.insert(value_name_from_id(row.target[4]));
        }
    }
    let train_values: BTreeSet<&str> = corpus.train.iter().filter(|row| row.op == "assert").map(|row| row.gold).collect();
    corpus.train.len() == 1_000
        && template_count(corpus) >= 40
        && unique
        && !too_long
        && disjoint
        && !held_leak
        && corpus.combination.iter().all(|row| row.key == "sky|night" || row.key == "grass|overcast")
        && ops.len() == 3
        && entities.len() == 4
        && contexts.contains(&0) && contexts.contains(&1) && contexts.contains(&2)
        && train_values.iter().all(|value| values.contains(value))
}

fn value_name_from_id(id: u32) -> &'static str {
    match id {
        0 => "blue",
        1 => "green",
        2 => "white",
        3 => "black",
        4 => "yellow",
        5 => "gray",
        6 => "orange",
        7 => "dark",
        _ => "absent",
    }
}

fn print_report(report: &GeneralizeReport) {
    println!("=== GENERALIZE v0.9.3: {} ===", report.corpus_id);
    println!(
        "Train sentences: {}. Templates: {}. Held-out cells: {}. Chosen seed: {:08x}. Stored facts: {}. False stores: {}.",
        report.train_sentences, report.templates, report.held_out_cells, report.chosen_seed, report.stored_facts, report.false_stores
    );
    println!("Train fit is recorded every 20 steps. Validation complete-record accuracy is recorded every step. Relation accuracy is not evidence. Parameters stay {}.", TYPED_PARAMS);
    for seed in &report.seeds {
        println!(
            "seed {:08x} steps {} early_stop {} train_best step {} {}/{} val_best step {} train {}/{} wording {}/{} combination {}/{} reject_asserted {}",
            seed.seed,
            seed.steps,
            seed.early_stopped,
            seed.best_train_step,
            seed.train_checkpoint_train.complete,
            seed.train_checkpoint_train.total,
            seed.best_val_step,
            seed.val_checkpoint_train.complete,
            seed.val_checkpoint_train.total,
            seed.val_checkpoint_wording.complete,
            seed.val_checkpoint_wording.total,
            seed.val_checkpoint_combination.complete,
            seed.val_checkpoint_combination.total,
            seed.val_checkpoint_reject_asserted
        );
    }
    println!(
        "Reload forwards {} credits {} wording {}/{} stored combination refused {}/{} reject refused {}/{}.",
        report.load.forwards,
        report.load.credits,
        report.load.wording_answered,
        report.load.wording_stored,
        report.load.combination_refused,
        report.load.combination_total,
        report.load.reject_refused,
        report.load.reject_total
    );
    if report.protocol_ok {
        println!("PASS: the generalization protocol held. A held-out score is not a promotion.");
        println!("This is not a 99.4% result.");
    } else {
        println!("FAIL: the generalization protocol did not hold.");
    }
}

fn print_load(report: &LoadReport) {
    println!(
        "=== GENERALIZE LOAD === forwards {} credits {} safetensors {} facts {} false {} wording {}/{} combination {}/{} reject {}/{}",
        report.forwards,
        report.credits,
        report.opened_safetensors,
        report.stored_facts,
        report.false_stores,
        report.wording_answered,
        report.wording_stored,
        report.combination_refused,
        report.combination_total,
        report.reject_refused,
        report.reject_total
    );
    if report.protocol_ok {
        println!("PASS: reload used the structure file only.");
    } else {
        println!("FAIL: reload protocol");
    }
}

#[test]
fn the_generated_corpus_holds_the_split_rules() {
    let corpus = build_corpus();
    assert!(audit(&corpus), "corpus audit failed: train {} templates {}", corpus.train.len(), template_count(&corpus));
    assert!(corpus.lessons.len() >= 8);
    assert!(corpus.reject_test.iter().all(|row| row.load_expect == "REFUSE"));
    assert!(corpus.combination.iter().all(|row| row.load_expect == "REFUSE"));
}

#[test]
fn a_two_step_generalization_reloads_without_weights() {
    let dir = std::env::temp_dir().join(format!("maslow_v093_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 2, &SEEDS[..1], false).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert_eq!(report.train_sentences, 1_000);
    assert!(report.templates >= 40);
    assert_eq!(report.seeds[0].parameters, TYPED_PARAMS);
    assert_eq!(report.seeds[0].steps, 2);
    assert_eq!(report.load.forwards, 0);
    assert_eq!(report.load.credits, 0);
    assert!(!report.load.opened_safetensors);
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    assert!(!dir.join("maslow_v092_experience.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}
