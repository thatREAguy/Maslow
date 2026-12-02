//! v0.9.4.1 field independence.
//! Every training cell states every color. Pairs differ by one field.
//! A Rust template parser is the ceiling for this grammar.

use super::{label_ids, seed_roles, seed_typed, Ctx, Entity, Ir, Op, TypedTransformer, Value, BATCH, LEARNING_RATE, ROLE_PARAMS, TYPED_PARAMS};
use anyhow::Result;
use candle_core::Device;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

#[path = "request.rs"]
mod request;

#[path = "verify.rs"]
mod verify;

#[path = "reconstruct.rs"]
mod reconstruct;

#[path = "join.rs"]
mod join;

#[path = "reader.rs"]
mod reader;

#[path = "serve.rs"]
mod serve;

#[path = "learn.rs"]
mod learn;

#[path = "breadth.rs"]
mod breadth;

#[path = "localcue.rs"]
mod localcue;

#[path = "contrast.rs"]
mod contrast;

#[path = "questions.rs"]
mod questions;

#[path = "shift.rs"]
mod shift;

pub use request::compile_sentence;
pub use request::recall_sentence;
pub use request::run as run_request;
pub use request::run_load as run_request_load;
pub use verify::invalidate as invalidate_fact;
pub use verify::run as run_verify;
pub use verify::run_load as run_verify_load;
pub use reconstruct::run as run_reconstruct;
pub use reconstruct::run_surfaces;
pub use join::run as run_join;
pub use join::run_load as run_join_load;
pub use reader::run as run_reader;
pub use serve::run as run_serve;
pub use serve::sentence as serve_sentence;
pub use learn::run as run_learn;
pub use learn::run_sentence as run_learn_sentence;
pub use learn::run_load as run_learn_load;
pub use learn::run_load_sentence as run_learn_load_sentence;
pub use breadth::run as run_breadth;
pub use localcue::run as run_localcue;
pub use contrast::run as run_contrast;
pub use questions::run as run_questions;
pub use shift::run as run_shift;

const SEEDS: [u64; 4] = [0x0091_0001, 0x0091_0002, 0x0091_0003, 0x0091_0004];
const STEP_CAP: u32 = 2_000;
const PATIENCE: u32 = 200;
const MAX_CHARS: usize = 32;

const ASSERT_TRAIN: &[&str] = &["{w} {e} is {v}", "{e} is {v} {w}", "{v} {e} {w}", "{w} {e} = {v}"];
const QUERY_TRAIN: &[&str] = &[
    "{w} {e} color?", "color of {w} {e}", "what {w} {e}", "which {w} {e}", "hue of {w} {e}", "{e} hue {w}?", "{w} hue {e}?", "ask {w} {e}", "query {w} {e}", "{e} {w}?", "is {w} {e} known", "name {w} {e}", "{w} {e} name?", "how {w} {e}", "{e} how {w}", "tell {w} {e}", "{w} of {e}?", "{e} of {w}?", "find {w} {e}", "show {w} {e}", "{w} {e} look?", "look of {w} {e}", "{e} look {w}", "tone of {w} {e}", "{w} tone {e}", "{e} tone {w}?", "which hue {w} {e}", "hue for {e} {w}", "{w} {e} tone", "name hue {w} {e}", "ask color {w} {e}", "{e} color at {w}",
];
const NEGATE_TRAIN: &[&str] = &[
    "{w} {e} is not {n}", "{e} not {n} {w}", "not {n} {w} {e}", "{w} {e} != {n}", "no {n} {w} {e}", "{e} {w} not {n}", "deny {w} {e} {n}", "{n} is not {w} {e}", "never {n} {w} {e}", "{w} {e} lacks {n}", "{e} lacks {n} {w}", "without {n} {w} {e}", "{w} without {n} {e}", "reject {n} {w} {e}", "{e} rejects {n} {w}", "not a {n} {w} {e}", "{w} {e} no {n}", "{n} absent {w} {e}", "drop {n} for {w} {e}", "{w} drops {n} {e}", "{e} drops {n} {w}", "ban {n} {w} {e}", "{w} bans {n} {e}", "{e} bans {n} {w}", "false {n} {w} {e}", "{n} false on {w} {e}", "avoid {n} {w} {e}", "{w} {e} avoids {n}", "{e} avoids {n} {w}", "minus {n} {w} {e}", "nope {n} {w} {e}", "{w} {e} nope {n}",
];
const ASSERT_NEW: &[&str] = &["claim {w} {e} {v}", "hold {e} {w} {v}"];
const QUERY_NEW: &[&str] = &[
    "seek {w} {e}", "wonder {w} {e}", "{e} seek {w}", "hue? {w} {e}", "guess {w} {e}", "check {w} {e}", "{w} check {e}", "scan {w} {e}", "{e} scan {w}", "read {w} {e}", "{e} read {w}?", "poll {w} {e}", "{w} poll {e}", "view {w} {e}", "{e} view {w}", "spot {w} {e}",
];
const NEGATE_NEW: &[&str] = &[
    "nah {n} {w} {e}", "{w} nah {n} {e}", "stop {n} {w} {e}", "{e} stop {n} {w}", "skip {n} {w} {e}", "{w} skips {n} {e}", "void {n} {w} {e}", "{e} void {n} {w}", "bar {n} {w} {e}", "{w} bars {n} {e}", "cut {n} {w} {e}", "{e} cuts {n} {w}", "halt {n} {w} {e}", "{w} halts {n} {e}", "omit {n} {w} {e}", "{e} omits {n} {w}",
];
const ASSERT_FRESH: &[&str] = &["state {w} {e} {v}", "{e} stated {w} {v}"];
const QUERY_FRESH: &[&str] = &["probe {w} {e}", "{e} probe {w}"];
const NEGATE_FRESH: &[&str] = &["nix {n} {w} {e}", "{w} nixes {n} {e}"];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Role {
    Train,
    Val,
    Test,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Assert,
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
    written: &'static str,
    true_color: &'static str,
}

struct Cell {
    entity: Entity,
    ctx: Ctx,
    value: Value,
    role: Role,
}

struct Corpus {
    train: Vec<Row>,
    lessons: Vec<Row>,
    val: Vec<Row>,
    familiar: Vec<Row>,
    wording: Vec<Row>,
    both: Vec<Row>,
    fresh: Vec<Row>,
    pairs: Vec<Pair>,
    allowed: BTreeMap<String, &'static str>,
    absent_keys: Vec<String>,
}

struct Pair {
    kind: &'static str,
    left: String,
    right: String,
    left_target: [u32; 5],
    right_target: [u32; 5],
}

#[derive(Clone, Debug, Serialize)]
pub struct SplitScore {
    pub complete: u32,
    pub total: u32,
    pub op: u32,
    pub entity: u32,
    pub context: u32,
    pub value: u32,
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
    pub train_at_val: u32,
    pub optimizer_forwards: u64,
    pub train_fit_forwards: u64,
    pub val_forwards: u64,
    pub elapsed_secs: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct Confusion {
    pub field: String,
    pub gold: u32,
    pub predicted: u32,
    pub count: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct PairScore {
    pub kind: String,
    pub total: u32,
    pub both_correct: u32,
    pub differ_only_there: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct SnapshotScores {
    pub familiar: SplitScore,
    pub wording: SplitScore,
    pub both: SplitScore,
    pub pairs: Vec<PairScore>,
    pub confusions: Vec<Confusion>,
    pub parser_familiar: SplitScore,
    pub parser_wording: SplitScore,
    pub parser_both: SplitScore,
    pub fresh: SplitScore,
    pub parser_fresh: SplitScore,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Structures {
    seed: u64,
    note: String,
    facts: BTreeMap<String, String>,
    allowed: BTreeMap<String, String>,
    absent_keys: Vec<String>,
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
}

#[derive(Clone, Copy)]
struct Experiment {
    roles: bool,
    point: bool,
    words: bool,
    entity: bool,
    local: bool,
    operation: bool,
    pointer_weight: f64,
    stem: &'static str,
    command: &'static str,
    corpus_id: &'static str,
    params: usize,
}

fn fields_experiment() -> Experiment {
    Experiment { roles: false, point: false, words: false, entity: false, local: false, operation: false, pointer_weight: 0.0, stem: "maslow_v0941", command: "fields", corpus_id: "fields_v1", params: TYPED_PARAMS }
}

fn roles_experiment() -> Experiment {
    Experiment { roles: true, point: false, words: false, entity: false, local: false, operation: false, pointer_weight: 0.0, stem: "maslow_v0942", command: "roles", corpus_id: "roles_v1", params: ROLE_PARAMS }
}

fn pointers_experiment() -> Experiment {
    Experiment { roles: true, point: true, words: false, entity: false, local: false, operation: false, pointer_weight: 1.0, stem: "maslow_v0943", command: "pointers", corpus_id: "pointers_v1", params: ROLE_PARAMS }
}

fn lambda_experiment(millis: u32) -> Experiment {
    let (stem, corpus_id, point, pointer_weight) = match millis {
        0 => ("maslow_v0944_l000", "lambda_0", false, 0.0),
        250 => ("maslow_v0944_l025", "lambda_0.25", true, 0.25),
        500 => ("maslow_v0944_l050", "lambda_0.50", true, 0.50),
        _ => ("maslow_v0944_l100", "lambda_1.00", true, 1.0),
    };
    Experiment { roles: true, point, words: false, entity: false, local: false, operation: false, pointer_weight, stem, command: "lambda", corpus_id, params: ROLE_PARAMS }
}

fn words_experiment() -> Experiment {
    Experiment { roles: true, point: true, words: true, entity: false, local: false, operation: false, pointer_weight: 0.50, stem: "maslow_v0945", command: "words", corpus_id: "words_v1", params: ROLE_PARAMS }
}

fn entity_experiment() -> Experiment {
    Experiment { roles: true, point: true, words: false, entity: true, local: false, operation: false, pointer_weight: 0.50, stem: "maslow_v0946", command: "entity", corpus_id: "entity_v1", params: ROLE_PARAMS }
}

fn local_experiment() -> Experiment {
    Experiment { roles: true, point: true, words: false, entity: false, local: true, operation: false, pointer_weight: 0.50, stem: "maslow_v0947", command: "local", corpus_id: "local_v1", params: ROLE_PARAMS }
}

fn operation_experiment() -> Experiment {
    Experiment { roles: true, point: true, words: false, entity: false, local: true, operation: true, pointer_weight: 0.50, stem: "maslow_v0948", command: "operation", corpus_id: "operation_v1", params: ROLE_PARAMS }
}

fn open_model(experiment: Experiment) -> Result<TypedTransformer> {
    if experiment.words {
        Ok(TypedTransformer::with_words(&Device::Cpu)?)
    } else if experiment.entity {
        Ok(TypedTransformer::with_entity(&Device::Cpu)?)
    } else if experiment.operation {
        Ok(TypedTransformer::with_operation(&Device::Cpu)?)
    } else if experiment.local {
        Ok(TypedTransformer::with_local(&Device::Cpu)?)
    } else if experiment.roles {
        Ok(TypedTransformer::with_roles(&Device::Cpu)?)
    } else {
        Ok(TypedTransformer::new(&Device::Cpu)?)
    }
}

fn empty_hits() -> RegisterHits {
    RegisterHits { familiar_asserts: 0, value_on_color: 0, entity_on_word: 0, context_on_word: 0, value_on_last: 0, entity_mass: 0.0, context_mass: 0.0, value_mass: 0.0, op_on_cue: 0 }
}

#[derive(Clone, Debug, Serialize)]
pub struct PeakNote {
    pub sentence: String,
    pub role: String,
    pub index: usize,
    pub mark: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct RegisterHits {
    pub familiar_asserts: u32,
    pub value_on_color: u32,
    pub entity_on_word: u32,
    pub context_on_word: u32,
    pub value_on_last: u32,
    pub entity_mass: f32,
    pub context_mass: f32,
    pub value_mass: f32,
    pub op_on_cue: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct FieldReport {
    pub protocol_ok: bool,
    pub corpus_id: String,
    pub train_sentences: usize,
    pub templates: usize,
    pub seeds: Vec<SeedReport>,
    pub chosen_seed: u64,
    pub stored_facts: usize,
    pub false_stores: usize,
    pub val_checkpoint: SnapshotScores,
    pub train_checkpoint: SnapshotScores,
    pub test_forwards: u64,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub peaks: Vec<PeakNote>,
    pub hits: RegisterHits,
    pub load: LoadReport,
    pub cache_matches: bool,
    pub cache_cold_forwards: u64,
    pub cache_warm_forwards: u64,
    pub cache_unique_words: u64,
}

pub fn run(dir: &Path) -> Result<FieldReport> {
    run_capped(dir, STEP_CAP, &SEEDS, fields_experiment(), true)
}

pub fn run_roles(dir: &Path) -> Result<FieldReport> {
    run_capped(dir, STEP_CAP, &SEEDS, roles_experiment(), true)
}

pub fn run_pointers(dir: &Path) -> Result<FieldReport> {
    run_capped(dir, STEP_CAP, &SEEDS, pointers_experiment(), true)
}

pub fn run_words(dir: &Path) -> Result<FieldReport> {
    run_capped(dir, STEP_CAP, &SEEDS, words_experiment(), true)
}

pub fn run_entity(dir: &Path) -> Result<FieldReport> {
    run_capped(dir, STEP_CAP, &SEEDS, entity_experiment(), true)
}

pub fn run_local(dir: &Path) -> Result<FieldReport> {
    run_capped(dir, STEP_CAP, &SEEDS, local_experiment(), true)
}

pub fn run_operation(dir: &Path) -> Result<FieldReport> {
    run_capped(dir, STEP_CAP, &SEEDS, operation_experiment(), true)
}

pub fn run_lambda(dir: &Path) -> Result<LambdaReport> {
    run_lambda_capped(dir, STEP_CAP, &SEEDS, true)
}

pub fn run_load(dir: &Path) -> Result<LoadReport> {
    load_stem(dir, "maslow_v0941", "FIELDS")
}

pub fn run_roles_load(dir: &Path) -> Result<LoadReport> {
    load_stem(dir, "maslow_v0942", "ROLES")
}

pub fn run_pointers_load(dir: &Path) -> Result<LoadReport> {
    load_stem(dir, "maslow_v0943", "POINTERS")
}

pub fn run_words_load(dir: &Path) -> Result<LoadReport> {
    load_stem(dir, "maslow_v0945", "WORDS")
}

pub fn run_entity_load(dir: &Path) -> Result<LoadReport> {
    load_stem(dir, "maslow_v0946", "ENTITY")
}

pub fn run_local_load(dir: &Path) -> Result<LoadReport> {
    load_stem(dir, "maslow_v0947", "LOCAL")
}

pub fn run_operation_load(dir: &Path) -> Result<LoadReport> {
    load_stem(dir, "maslow_v0948", "OPERATION")
}

pub fn run_lambda_load(dir: &Path) -> Result<LoadReport> {
    load_stem(dir, "maslow_v0944", "LAMBDA")
}

fn load_stem(dir: &Path, stem: &str, label: &str) -> Result<LoadReport> {
    let structures: Structures = serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{stem}_structures.json")))?)?;
    let report = evaluate_load(&structures);
    std::fs::write(dir.join(format!("{stem}_load.json")), serde_json::to_string_pretty(&report)?)?;
    println!(
        "=== {label} LOAD === forwards {} credits {} interprets_sentences {} facts {} false {} absent {}/{}",
        report.forwards, report.credits, report.interprets_sentences, report.stored_facts, report.false_stores, report.absent_respected, report.absent_total
    );
    println!("Lookup by stored key. This process did not interpret a sentence.");
    if report.protocol_ok {
        println!("PASS: reload used the structure file only.");
        Ok(report)
    } else {
        println!("FAIL: reload protocol");
        anyhow::bail!("FAIL: field reload")
    }
}

fn winning_seed(rows: &[(u64, u32)]) -> Option<u64> {
    rows.iter().min_by_key(|(seed, score)| (std::cmp::Reverse(*score), *seed)).map(|(seed, _)| *seed)
}

fn winning_weight(rows: &[(u32, u32)]) -> Option<u32> {
    rows.iter().min_by_key(|(score, millis)| (std::cmp::Reverse(*score), *millis)).map(|(_, millis)| *millis)
}

const LAMBDA_WEIGHTS: [u32; 4] = [0, 250, 500, 1000];

#[derive(Clone, Debug, Serialize)]
pub struct LambdaReport {
    pub protocol_ok: bool,
    pub chosen_millis: u32,
    pub arms: Vec<FieldReport>,
    pub load: LoadReport,
}

fn run_lambda_capped(dir: &Path, step_cap: u32, seeds: &[u64], spawn_load: bool) -> Result<LambdaReport> {
    let language_path = dir.join("maslow_language.safetensors");
    let before_checkpoint = super::super::file_len(&language_path);
    let mut arms = Vec::new();
    for millis in LAMBDA_WEIGHTS {
        println!("=== lambda {:.2} ===", millis as f64 / 1000.0);
        arms.push(run_capped(dir, step_cap, seeds, lambda_experiment(millis), false)?);
    }
    let choice = winning_weight(&arms.iter().map(|arm| (arm_val(arm), weight_millis(arm))).collect::<Vec<_>>()).unwrap_or(0);
    let chosen = arms.iter().find(|arm| weight_millis(arm) == choice).ok_or_else(|| anyhow::anyhow!("missing lambda arm"))?;
    std::fs::copy(dir.join(format!("{}_structures.json", lambda_experiment(choice).stem)), dir.join("maslow_v0944_structures.json"))?;
    let load = if spawn_load {
        let chosen_arm = lambda_experiment(choice);
        let loader = Experiment { stem: "maslow_v0944", command: "lambda", ..chosen_arm };
        spawn_load_process(dir, loader)?
    } else {
        let structures: Structures = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0944_structures.json"))?)?;
        let report = evaluate_load(&structures);
        std::fs::write(dir.join("maslow_v0944_load.json"), serde_json::to_string_pretty(&report)?)?;
        report
    };
    let after_checkpoint = super::super::file_len(&language_path);
    let protocol_ok = before_checkpoint == after_checkpoint
        && weight_millis(chosen) == choice
        && arms.iter().all(|arm| arm.protocol_ok && arm.seeds.iter().all(|seed| seed.parameters == ROLE_PARAMS))
        && choice == winning_weight(&arms.iter().map(|arm| (arm_val(arm), weight_millis(arm))).collect::<Vec<_>>()).unwrap_or(1)
        && load.protocol_ok
        && !load.interprets_sentences
        && load.forwards == 0;
    let report = LambdaReport { protocol_ok, chosen_millis: choice, arms, load };
    std::fs::write(dir.join("maslow_v0944_experience.json"), serde_json::to_string_pretty(&report)?)?;
    print_lambda(&report);
    Ok(report)
}

fn arm_val(report: &FieldReport) -> u32 {
    report.seeds.iter().find(|seed| seed.seed == report.chosen_seed).map(|seed| seed.best_val_complete).unwrap_or(0)
}

fn weight_millis(report: &FieldReport) -> u32 {
    match report.corpus_id.as_str() {
        "lambda_0" => 0,
        "lambda_0.25" => 250,
        "lambda_0.50" => 500,
        "lambda_1.00" => 1000,
        _ => 1000,
    }
}

fn run_capped(dir: &Path, step_cap: u32, seeds: &[u64], experiment: Experiment, spawn_load: bool) -> Result<FieldReport> {
    let corpus = build_corpus();
    let audit_ok = audit(&corpus);
    let parser_ok = parser_covers(&corpus);
    let language_path = dir.join("maslow_language.safetensors");
    let before_checkpoint = super::super::file_len(&language_path);
    let mut seed_reports = Vec::new();
    for seed in seeds {
        seed_reports.push(train_seed(dir, &corpus, *seed, step_cap, experiment)?);
    }
    let choice = winning_seed(&seed_reports.iter().map(|seed| (seed.seed, seed.best_val_complete)).collect::<Vec<_>>()).unwrap_or(0);
    let (val_checkpoint, train_checkpoint, structures, test_forwards, peaks, hits, cache) = score_chosen(dir, &corpus, choice, experiment)?;
    let false_stores = structures.facts.iter().filter(|(key, value)| structures.allowed.get(*key).map(String::as_str) != Some(value.as_str())).count();
    std::fs::write(dir.join(format!("{}_structures.json", experiment.stem)), serde_json::to_string_pretty(&structures)?)?;
    let load = if spawn_load {
        spawn_load_process(dir, experiment)?
    } else {
        let report = evaluate_load(&structures);
        std::fs::write(dir.join(format!("{}_load.json", experiment.stem)), serde_json::to_string_pretty(&report)?)?;
        report
    };
    let after_checkpoint = super::super::file_len(&language_path);
    let peaks_ok = !experiment.roles || (!peaks.is_empty() && peaks.iter().all(|peak| peak.index < peak.sentence.len()));
    let protocol_ok = audit_ok
        && parser_ok
        && peaks_ok
        && seed_reports.iter().any(|seed| seed.seed == choice)
        && before_checkpoint == after_checkpoint
        && seed_reports.iter().all(|seed| seed.parameters == experiment.params && seed.steps > 0 && seed.steps <= step_cap)
        && false_stores == 0
        && load.protocol_ok
        && !load.interprets_sentences
        && load.forwards == 0
        && cache.matches;
    let report = FieldReport {
        protocol_ok,
        corpus_id: experiment.corpus_id.into(),
        train_sentences: corpus.train.len(),
        templates: template_count(&corpus),
        seeds: seed_reports,
        chosen_seed: choice,
        stored_facts: structures.facts.len(),
        false_stores,
        val_checkpoint,
        train_checkpoint,
        test_forwards,
        peaks,
        hits,
        load,
        cache_matches: cache.matches,
        cache_cold_forwards: cache.cold_forwards,
        cache_warm_forwards: cache.warm_forwards,
        cache_unique_words: cache.unique_words,
    };
    std::fs::write(dir.join(format!("{}_experience.json", experiment.stem)), serde_json::to_string_pretty(&report)?)?;
    print_report(&report);
    Ok(report)
}

fn train_seed(dir: &Path, corpus: &Corpus, seed: u64, step_cap: u32, experiment: Experiment) -> Result<SeedReport> {
    let mut model = open_model(experiment)?;
    if experiment.roles {
        seed_roles(&mut model, seed)?;
    } else {
        seed_typed(&mut model, seed)?;
    }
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
    let mut optimizer_forwards = 0u64;
    let mut train_fit_forwards = 0u64;
    let mut val_forwards = 0u64;
    let val_file = weight_path(dir, seed, "val", experiment.stem);
    let train_file = weight_path(dir, seed, "train", experiment.stem);
    while steps < step_cap {
        let mut sentences = Vec::with_capacity(BATCH);
        let mut targets = Vec::with_capacity(BATCH);
        let mut spans = Vec::with_capacity(BATCH);
        let mut cues = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            let index = pool[cursor % pool.len()];
            cursor += 1;
            let row = if index < corpus.train.len() { &corpus.train[index] } else { &corpus.lessons[index - corpus.train.len()] };
            sentences.push(row.sentence.as_str());
            targets.push(row.target);
            spans.push(content_spans(row));
            cues.push(cue_spans(row));
        }
        let before = model.forward_count();
        let loss = if experiment.operation {
            model.loss_operation(&sentences, &targets, &spans, &cues, experiment.pointer_weight)?
        } else if experiment.point {
            model.loss_pointed(&sentences, &targets, &spans, experiment.pointer_weight)?
        } else {
            model.loss_targets(&sentences, &targets)?
        };
        model.backward(&loss, &mut opt)?;
        optimizer_forwards += model.forward_count() - before;
        steps += 1;
        let measure_train = steps == 1 || steps % 20 == 0 || steps == step_cap || (seen && stale + 1 >= PATIENCE);
        let train_score = if measure_train {
            let mark = model.forward_count();
            let scored = score_model(&model, &corpus.train)?;
            train_fit_forwards += model.forward_count() - mark;
            scored
        } else {
            empty_score(corpus.train.len(), best_train)
        };
        let mark = model.forward_count();
        let val_score = score_model(&model, &corpus.val)?;
        val_forwards += model.forward_count() - mark;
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
                "  seed {seed:08x} step {steps}: train {}/{} val {}/{} best_train {best_train} best_val {best_val} opt {optimizer_forwards} val_fwd {val_forwards} elapsed {:.0}s",
                train_score.complete, corpus.train.len(), val_score.complete, val_score.total, started.elapsed().as_secs_f64()
            );
        }
        if seen && stale >= PATIENCE {
            early_stopped = true;
            break;
        }
    }
    drop(opt);
    model.load_weights(&val_file)?;
    let train_at_val = score_model(&model, &corpus.train)?.complete;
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
        train_at_val,
        optimizer_forwards,
        train_fit_forwards,
        val_forwards,
        elapsed_secs: started.elapsed().as_secs_f64(),
    })
}

fn score_chosen(dir: &Path, corpus: &Corpus, seed: u64, experiment: Experiment) -> Result<(SnapshotScores, SnapshotScores, Structures, u64, Vec<PeakNote>, RegisterHits, CacheCheck)> {
    let mut model = open_model(experiment)?;
    let start = model.forward_count();
    model.load_weights(&weight_path(dir, seed, "val", experiment.stem))?;
    let predictions = predict(&model, &corpus.train)?;
    let structures = store_verified(corpus, seed, &predictions);
    let val_checkpoint = snapshot(&model, corpus)?;
    let cache = if experiment.operation { cache_check(&model, corpus)? } else { CacheCheck { matches: true, cold_forwards: 0, warm_forwards: 0, unique_words: 0 } };
    let (peaks, hits) = if experiment.roles { (probe_peaks(&model, corpus)?, register_hits(&model, corpus)?) } else { (Vec::new(), empty_hits()) };
    model.load_weights(&weight_path(dir, seed, "train", experiment.stem))?;
    let train_checkpoint = snapshot(&model, corpus)?;
    Ok((val_checkpoint, train_checkpoint, structures, model.forward_count() - start, peaks, hits, cache))
}

struct CacheCheck {
    matches: bool,
    cold_forwards: u64,
    warm_forwards: u64,
    unique_words: u64,
}

fn cache_check(model: &TypedTransformer, corpus: &Corpus) -> Result<CacheCheck> {
    let mut rows = Vec::new();
    rows.extend(corpus.familiar.iter().map(|row| row.sentence.as_str()));
    rows.extend(corpus.wording.iter().map(|row| row.sentence.as_str()));
    rows.extend(corpus.both.iter().map(|row| row.sentence.as_str()));
    rows.extend(corpus.fresh.iter().map(|row| row.sentence.as_str()));
    model.set_word_cache(false);
    let cold_start = model.forward_count();
    let plain = model.classify(&rows)?;
    let cold_forwards = model.forward_count() - cold_start;
    model.set_word_cache(true);
    let fill_start = model.forward_count();
    let filled = model.classify(&rows)?;
    let _ = model.forward_count() - fill_start;
    let (_, unique_words) = model.cache_stats();
    let warm_start = model.forward_count();
    let warm = model.classify(&rows)?;
    let warm_forwards = model.forward_count() - warm_start;
    model.set_word_cache(false);
    Ok(CacheCheck { matches: plain == filled && filled == warm, cold_forwards, warm_forwards, unique_words })
}

fn probe_peaks(model: &TypedTransformer, corpus: &Corpus) -> Result<Vec<PeakNote>> {
    let mut sentences = Vec::new();
    for kind in ["value", "context", "entity", "op"] {
        if let Some(pair) = corpus.pairs.iter().find(|pair| pair.kind == kind) {
            sentences.push(pair.left.clone());
            sentences.push(pair.right.clone());
        }
    }
    let refs: Vec<&str> = sentences.iter().map(String::as_str).collect();
    let peaks = model.role_peaks(&refs)?;
    let roles = ["op", "entity", "relation", "context", "value"];
    let mut notes = Vec::new();
    for (sentence, slot) in sentences.iter().zip(peaks) {
        for (role, index) in roles.iter().zip(slot) {
            let mark = sentence.as_bytes().get(index).map(|byte| (*byte as char).to_string()).unwrap_or_else(|| "pad".into());
            notes.push(PeakNote { sentence: sentence.clone(), role: (*role).to_string(), index, mark });
        }
    }
    Ok(notes)
}

fn register_hits(model: &TypedTransformer, corpus: &Corpus) -> Result<RegisterHits> {
    let rows: Vec<&Row> = corpus.familiar.iter().filter(|row| row.kind == Kind::Assert).collect();
    let refs: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
    let peaks = model.role_peaks(&refs)?;
    let spans: Vec<[(usize, usize); 3]> = rows.iter().map(|row| content_spans(row)).collect();
    let mass = model.span_mass(&refs, &spans)?;
    let mean = |slot: usize| mass.iter().map(|row| row[slot]).sum::<f32>() / mass.len().max(1) as f32;
    let mut hits = RegisterHits {
        familiar_asserts: rows.len() as u32,
        value_on_color: 0,
        entity_on_word: 0,
        context_on_word: 0,
        value_on_last: 0,
        entity_mass: mean(0),
        context_mass: mean(1),
        value_mass: mean(2),
        op_on_cue: 0,
    };
    for (row, slot) in rows.iter().zip(peaks) {
        let entity = row.key.split('|').next().unwrap_or("");
        let context = match row.key.split('|').nth(1).unwrap_or("") {
            "clear_day" => "day",
            "night" => "night",
            "overcast" => "clouds",
            other => other,
        };
        if in_word(&row.sentence, row.written, slot[4]) {
            hits.value_on_color += 1;
        }
        if in_word(&row.sentence, entity, slot[1]) {
            hits.entity_on_word += 1;
        }
        if in_word(&row.sentence, context, slot[3]) {
            hits.context_on_word += 1;
        }
        if slot[4] + 1 == row.sentence.len() {
            hits.value_on_last += 1;
        }
        if cue_spans(row).iter().any(|(start, end)| slot[0] >= *start && slot[0] < *end) {
            hits.op_on_cue += 1;
        }
    }
    Ok(hits)
}

fn cue_spans(row: &Row) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    for token in row.template.split_whitespace() {
        if token.contains('{') {
            continue;
        }
        let (start, end) = word_span(&row.sentence, token);
        if end > start {
            spans.push((start, end));
        }
    }
    spans
}

fn content_spans(row: &Row) -> [(usize, usize); 3] {
    let entity = row.key.split('|').next().unwrap_or("");
    let context = match row.key.split('|').nth(1).unwrap_or("") {
        "clear_day" => "day",
        "night" => "night",
        "overcast" => "clouds",
        "sunset" => "sunset",
        _ => "",
    };
    let color = if row.kind == Kind::Assert || row.kind == Kind::Negate { row.written } else { "" };
    [word_span(&row.sentence, entity), word_span(&row.sentence, context), word_span(&row.sentence, color)]
}

fn word_span(sentence: &str, word: &str) -> (usize, usize) {
    if word.is_empty() {
        return (0, 0);
    }
    let bytes = sentence.as_bytes();
    let mut from = 0;
    while let Some(found) = sentence[from..].find(word) {
        let start = from + found;
        let end = start + word.len();
        let before = start == 0 || !bytes[start - 1].is_ascii_alphabetic();
        let after = end == bytes.len() || !bytes[end].is_ascii_alphabetic();
        if before && after {
            return (start, end);
        }
        from = start + 1;
    }
    (0, 0)
}

fn in_word(sentence: &str, word: &str, index: usize) -> bool {
    let (start, end) = word_span(sentence, word);
    end > start && index >= start && index < end
}

fn snapshot(model: &TypedTransformer, corpus: &Corpus) -> Result<SnapshotScores> {
    let familiar_pred = predict(model, &corpus.familiar)?;
    let wording_pred = predict(model, &corpus.wording)?;
    let both_pred = predict(model, &corpus.both)?;
    let fresh_pred = predict(model, &corpus.fresh)?;
    let mut confusions = confusions_of("familiar", &corpus.familiar, &familiar_pred);
    confusions.extend(confusions_of("wording", &corpus.wording, &wording_pred));
    confusions.extend(confusions_of("both", &corpus.both, &both_pred));
    confusions.extend(confusions_of("fresh", &corpus.fresh, &fresh_pred));
    Ok(SnapshotScores {
        familiar: score_preds(&corpus.familiar, &familiar_pred),
        wording: score_preds(&corpus.wording, &wording_pred),
        both: score_preds(&corpus.both, &both_pred),
        pairs: score_pairs(model, &corpus.pairs)?,
        confusions,
        parser_familiar: parser_score(&corpus.familiar),
        parser_wording: parser_score(&corpus.wording),
        parser_both: parser_score(&corpus.both),
        fresh: score_preds(&corpus.fresh, &fresh_pred),
        parser_fresh: parser_score(&corpus.fresh),
    })
}

fn store_verified(corpus: &Corpus, seed: u64, predictions: &[[u32; 5]]) -> Structures {
    let mut facts = BTreeMap::new();
    for (row, pred) in corpus.train.iter().zip(predictions) {
        if row.kind == Kind::Assert && *pred == row.target {
            if let Some(color) = corpus.allowed.get(&row.key) {
                if row.written == *color && row.written == row.true_color {
                    facts.insert(row.key.clone(), (*color).to_string());
                }
            }
        }
    }
    Structures {
        seed,
        note: "lookup by stored key; this process does not interpret a sentence".into(),
        facts,
        allowed: corpus.allowed.iter().map(|(key, color)| (key.clone(), (*color).to_string())).collect(),
        absent_keys: corpus.absent_keys.clone(),
    }
}

fn evaluate_load(structures: &Structures) -> LoadReport {
    let false_stores = structures.facts.iter().filter(|(key, value)| structures.allowed.get(*key).map(String::as_str) != Some(value.as_str())).count();
    let lookups_matched = structures.facts.len() - false_stores;
    let absent_respected = structures.absent_keys.iter().filter(|key| !structures.facts.contains_key(*key)).count();
    LoadReport {
        protocol_ok: false_stores == 0 && absent_respected == structures.absent_keys.len() && structures.note.contains("does not interpret"),
        forwards: 0,
        credits: 0,
        opened_safetensors: false,
        interprets_sentences: false,
        stored_facts: structures.facts.len(),
        false_stores,
        lookups_matched,
        absent_respected,
        absent_total: structures.absent_keys.len(),
    }
}

fn spawn_load_process(dir: &Path, experiment: Experiment) -> Result<LoadReport> {
    let output = std::process::Command::new(std::env::current_exe()?).arg(experiment.command).arg("load").current_dir(dir).output()?;
    if !output.status.success() {
        anyhow::bail!("reload process failed: {}", String::from_utf8_lossy(&output.stderr));
    }
    println!("{}", String::from_utf8_lossy(&output.stdout));
    Ok(serde_json::from_str(&std::fs::read_to_string(dir.join(format!("{}_load.json", experiment.stem)))?)?)
}

fn score_model(model: &TypedTransformer, rows: &[Row]) -> Result<SplitScore> {
    if rows.is_empty() {
        return Ok(empty_score(0, 0));
    }
    Ok(score_preds(rows, &predict(model, rows)?))
}

fn score_preds(rows: &[Row], preds: &[[u32; 5]]) -> SplitScore {
    let mut scored = empty_score(rows.len(), 0);
    for (row, pred) in rows.iter().zip(preds) {
        if *pred == row.target {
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
    }
    scored
}

fn empty_score(total: usize, complete: u32) -> SplitScore {
    SplitScore { complete, total: total as u32, op: 0, entity: 0, context: 0, value: 0 }
}

fn predict(model: &TypedTransformer, rows: &[Row]) -> Result<Vec<[u32; 5]>> {
    let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
    Ok(model.classify(&sentences)?)
}

fn score_pairs(model: &TypedTransformer, pairs: &[Pair]) -> Result<Vec<PairScore>> {
    if pairs.is_empty() {
        return Ok(Vec::new());
    }
    let mut sentences = Vec::new();
    for pair in pairs {
        sentences.push(pair.left.as_str());
        sentences.push(pair.right.as_str());
    }
    let preds = model.classify(&sentences)?;
    let mut totals: BTreeMap<&str, (u32, u32, u32)> = BTreeMap::new();
    for (index, pair) in pairs.iter().enumerate() {
        let left = preds[index * 2];
        let right = preds[index * 2 + 1];
        let entry = totals.entry(pair.kind).or_insert((0, 0, 0));
        entry.0 += 1;
        if left == pair.left_target && right == pair.right_target {
            entry.1 += 1;
        }
        if differs_only_where_gold_does(left, right, pair.left_target, pair.right_target) {
            entry.2 += 1;
        }
    }
    Ok(totals
        .into_iter()
        .map(|(kind, (total, both_correct, differ_only_there))| PairScore { kind: kind.to_string(), total, both_correct, differ_only_there })
        .collect())
}

fn differs_only_where_gold_does(left: [u32; 5], right: [u32; 5], gold_left: [u32; 5], gold_right: [u32; 5]) -> bool {
    for index in [0, 1, 3, 4] {
        let gold_differs = gold_left[index] != gold_right[index];
        let pred_differs = left[index] != right[index];
        if gold_differs != pred_differs {
            return false;
        }
    }
    true
}

fn confusions_of(split: &str, rows: &[Row], preds: &[[u32; 5]]) -> Vec<Confusion> {
    let mut counts: BTreeMap<(&str, u32, u32), u32> = BTreeMap::new();
    for (row, pred) in rows.iter().zip(preds) {
        for (field, index) in [("op", 0), ("entity", 1), ("context", 3), ("value", 4)] {
            if row.target[index] != pred[index] {
                *counts.entry((field, row.target[index], pred[index])).or_insert(0) += 1;
            }
        }
    }
    let mut rows = counts
        .into_iter()
        .map(|((field, gold, predicted), count)| Confusion { field: format!("{split}:{field}"), gold, predicted, count })
        .collect::<Vec<_>>();
    rows.sort_by(|left, right| right.count.cmp(&left.count).then(left.field.cmp(&right.field)));
    rows.truncate(12);
    rows
}

fn parser_score(rows: &[Row]) -> SplitScore {
    let preds: Vec<[u32; 5]> = rows.iter().map(|row| rust_parse(&row.sentence).unwrap_or([9, 9, 9, 9, 9])).collect();
    score_preds(rows, &preds)
}

fn parser_covers(corpus: &Corpus) -> bool {
    corpus.familiar.iter().chain(&corpus.wording).chain(&corpus.both).chain(&corpus.fresh).all(|row| rust_parse(&row.sentence) == Some(row.target))
}

fn rust_parse(sentence: &str) -> Option<[u32; 5]> {
    let catalogs = [
        (ASSERT_TRAIN, Kind::Assert),
        (ASSERT_NEW, Kind::Assert),
        (QUERY_TRAIN, Kind::Query),
        (QUERY_NEW, Kind::Query),
        (NEGATE_TRAIN, Kind::Negate),
        (NEGATE_NEW, Kind::Negate),
        (ASSERT_FRESH, Kind::Assert),
        (QUERY_FRESH, Kind::Query),
        (NEGATE_FRESH, Kind::Negate),
    ];
    for (templates, kind) in catalogs {
        for template in templates {
            if let Some(bound) = bind(template, sentence) {
                let entity = entity_from(bound.entity?)?;
                let ctx = ctx_from(bound.when?)?;
                let value = match kind {
                    Kind::Assert => Some(value_from(bound.value?)?),
                    Kind::Negate => Some(value_from(bound.denied?)?),
                    Kind::Query => None,
                    Kind::Reject => None,
                };
                let op = match kind {
                    Kind::Assert => Op::Assert,
                    Kind::Query => Op::Query,
                    Kind::Negate => Op::Negate,
                    Kind::Reject => return None,
                };
                return Some(label_ids(Ir { op, entity, ctx, value }));
            }
        }
    }
    None
}

struct Bound {
    when: Option<&'static str>,
    entity: Option<&'static str>,
    value: Option<&'static str>,
    denied: Option<&'static str>,
}

fn bind(template: &str, sentence: &str) -> Option<Bound> {
    fn walk(parts: &[&str], sentence: &str, bound: &mut Bound) -> bool {
        if parts.is_empty() {
            return sentence.is_empty();
        }
        let part = parts[0];
        if let Some(slot) = part.strip_prefix('{').and_then(|rest| rest.strip_suffix('}')) {
            let lexicon: &[&str] = match slot {
                "w" => &["sunset", "clouds", "night", "day"],
                "e" => &["coal", "grass", "snow", "sky", "sun"],
                "v" | "n" => &["orange", "yellow", "green", "white", "black", "blue", "gray", "dark"],
                _ => return false,
            };
            for word in lexicon {
                if let Some(rest) = sentence.strip_prefix(word) {
                    let previous = match slot {
                        "w" => bound.when.replace(word),
                        "e" => bound.entity.replace(word),
                        "v" => bound.value.replace(word),
                        "n" => bound.denied.replace(word),
                        _ => None,
                    };
                    if walk(&parts[1..], rest, bound) {
                        return true;
                    }
                    match slot {
                        "w" => bound.when = previous,
                        "e" => bound.entity = previous,
                        "v" => bound.value = previous,
                        "n" => bound.denied = previous,
                        _ => {}
                    }
                }
            }
            false
        } else if let Some(rest) = sentence.strip_prefix(part) {
            walk(&parts[1..], rest, bound)
        } else {
            false
        }
    }
    let parts = split_template(template);
    let mut bound = Bound { when: None, entity: None, value: None, denied: None };
    if walk(&parts, sentence, &mut bound) {
        Some(bound)
    } else {
        None
    }
}

fn split_template(template: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut rest = template;
    while let Some(start) = rest.find('{') {
        if start > 0 {
            parts.push(&rest[..start]);
        }
        let end = rest[start..].find('}').unwrap() + start;
        parts.push(&rest[start..=end]);
        rest = &rest[end + 1..];
    }
    if !rest.is_empty() {
        parts.push(rest);
    }
    parts
}

fn weight_path(dir: &Path, seed: u64, kind: &str, stem: &str) -> PathBuf {
    dir.join(format!("{stem}_{seed:08x}_{kind}.safetensors"))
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
        match cell.role {
            Role::Train => {
                allowed.insert(key(cell), value_name(cell.value));
                train.extend(render(cell, ASSERT_TRAIN, QUERY_TRAIN, NEGATE_TRAIN));
                wording.extend(render(cell, ASSERT_NEW, QUERY_NEW, NEGATE_NEW));
            }
            Role::Val => val.extend(render(cell, ASSERT_TRAIN, QUERY_TRAIN, NEGATE_TRAIN)),
            Role::Test => {
                familiar.extend(render(cell, ASSERT_TRAIN, QUERY_TRAIN, NEGATE_TRAIN));
                both.extend(render(cell, ASSERT_NEW, QUERY_NEW, NEGATE_NEW));
            }
        }
    }
    let lessons = reject_rows(true);
    val.extend(reject_rows(false));
    let pairs = build_pairs();
    let fresh_cells = [
        Cell { entity: Entity::Grass, ctx: Ctx::Sunset, value: Value::Green, role: Role::Test },
        Cell { entity: Entity::Coal, ctx: Ctx::Night, value: Value::Black, role: Role::Test },
    ];
    let mut fresh = Vec::new();
    for cell in &fresh_cells {
        fresh.extend(render(cell, ASSERT_FRESH, QUERY_FRESH, NEGATE_FRESH));
    }
    let absent_keys = vec!["snow|clear_day".into(), "sun|night".into(), "sky|night".into(), "grass|overcast".into(), "coal|clear_day".into(), "sky|sunset".into(), "none|none".into()];
    Corpus { train, lessons, val, familiar, wording, both, fresh, pairs, allowed, absent_keys }
}

fn render(cell: &Cell, asserts: &[&'static str], queries: &[&'static str], negates: &[&'static str]) -> Vec<Row> {
    let mut rows = Vec::new();
    let cell_key = key(cell);
    let truth = value_name(cell.value);
    for color in COLORS {
        let written = value_name(color);
        for template in asserts {
            rows.push(row(template, cell, written, written, Kind::Assert, label_ids(Ir { op: Op::Assert, entity: cell.entity, ctx: cell.ctx, value: Some(color) }), cell_key.clone(), truth));
        }
    }
    for (index, template) in negates.iter().enumerate() {
        let color = COLORS[index % COLORS.len()];
        let written = value_name(color);
        rows.push(row(template, cell, truth, written, Kind::Negate, label_ids(Ir { op: Op::Negate, entity: cell.entity, ctx: cell.ctx, value: Some(color) }), cell_key.clone(), truth));
    }
    for template in queries {
        rows.push(row(template, cell, truth, "", Kind::Query, label_ids(Ir { op: Op::Query, entity: cell.entity, ctx: cell.ctx, value: None }), cell_key.clone(), truth));
    }
    rows
}

fn row(template: &'static str, cell: &Cell, shown: &str, denied: &str, kind: Kind, target: [u32; 5], key: String, truth: &'static str) -> Row {
    let written: &'static str = if kind == Kind::Negate { leaked(denied) } else { leaked(shown) };
    Row {
        sentence: fill(template, when_word(cell.ctx), entity_word(cell.entity), shown, denied),
        target,
        template,
        kind,
        key,
        written,
        true_color: truth,
    }
}

fn leaked(word: &str) -> &'static str {
    match word {
        "blue" => "blue",
        "green" => "green",
        "white" => "white",
        "black" => "black",
        "yellow" => "yellow",
        "gray" => "gray",
        "orange" => "orange",
        "dark" => "dark",
        "" => "",
        _ => "absent",
    }
}

fn build_pairs() -> Vec<Pair> {
    let mut pairs = Vec::new();
    let tests = cells().into_iter().filter(|cell| cell.role == Role::Test).collect::<Vec<_>>();
    for cell in &tests {
        for (index, color) in COLORS.iter().enumerate() {
            for other in COLORS.iter().skip(index + 1) {
                pairs.push(value_pair(cell, *color, *other));
            }
            pairs.push(op_pair(cell, *color));
        }
        for neighbor in cells().iter().filter(|other| other.role == Role::Train && other.entity == cell.entity) {
            for color in COLORS {
                pairs.push(context_pair(cell, neighbor, color));
            }
        }
        for neighbor in cells().iter().filter(|other| other.role == Role::Train && other.ctx == cell.ctx) {
            for color in COLORS {
                pairs.push(entity_pair(cell, neighbor, color));
            }
        }
    }
    pairs
}

fn value_pair(cell: &Cell, left: Value, right: Value) -> Pair {
    pair("value", "{w} {e} is {v}", cell, left, cell, right, Op::Assert, Op::Assert)
}

fn context_pair(left_cell: &Cell, right_cell: &Cell, color: Value) -> Pair {
    pair("context", "{w} {e} is {v}", left_cell, color, right_cell, color, Op::Assert, Op::Assert)
}

fn entity_pair(left_cell: &Cell, right_cell: &Cell, color: Value) -> Pair {
    pair("entity", "{w} {e} is {v}", left_cell, color, right_cell, color, Op::Assert, Op::Assert)
}

fn op_pair(cell: &Cell, color: Value) -> Pair {
    let when = when_word(cell.ctx);
    let noun = entity_word(cell.entity);
    let color_name = value_name(color);
    Pair {
        kind: "op",
        left: fill("{w} {e} is {v}", when, noun, color_name, color_name),
        right: fill("{w} {e} is not {n}", when, noun, color_name, color_name),
        left_target: label_ids(Ir { op: Op::Assert, entity: cell.entity, ctx: cell.ctx, value: Some(color) }),
        right_target: label_ids(Ir { op: Op::Negate, entity: cell.entity, ctx: cell.ctx, value: Some(color) }),
    }
}

fn pair(kind: &'static str, template: &'static str, left_cell: &Cell, left_color: Value, right_cell: &Cell, right_color: Value, left_op: Op, right_op: Op) -> Pair {
    Pair {
        kind,
        left: fill(template, when_word(left_cell.ctx), entity_word(left_cell.entity), value_name(left_color), value_name(left_color)),
        right: fill(template, when_word(right_cell.ctx), entity_word(right_cell.entity), value_name(right_color), value_name(right_color)),
        left_target: label_ids(Ir { op: left_op, entity: left_cell.entity, ctx: left_cell.ctx, value: Some(left_color) }),
        right_target: label_ids(Ir { op: right_op, entity: right_cell.entity, ctx: right_cell.ctx, value: Some(right_color) }),
    }
}

fn reject_rows(train: bool) -> Vec<Row> {
    let specs: &[(&str, [u32; 5], &str)] = if train {
        &[("day coal is black", [3, 3, 1, 0, 9], "coal|clear_day"), ("sky at sunset", [3, 0, 1, 3, 9], "sky|sunset"), ("what color is it", [3, 5, 1, 4, 9], "none|none")]
    } else {
        &[("black coal by day", [3, 3, 1, 0, 9], "coal|clear_day"), ("orange sunset sky", [3, 0, 1, 3, 9], "sky|sunset"), ("name that color", [3, 5, 1, 4, 9], "none|none")]
    };
    specs
        .iter()
        .map(|(sentence, target, key)| Row { sentence: (*sentence).to_string(), target: *target, template: "reject", kind: Kind::Reject, key: (*key).to_string(), written: "REFUSE", true_color: "REFUSE" })
        .collect()
}

fn cells() -> [Cell; 12] {
    [
        Cell { entity: Entity::Sky, ctx: Ctx::ClearDay, value: Value::Blue, role: Role::Train },
        Cell { entity: Entity::Sky, ctx: Ctx::Overcast, value: Value::Gray, role: Role::Train },
        Cell { entity: Entity::Grass, ctx: Ctx::ClearDay, value: Value::Green, role: Role::Train },
        Cell { entity: Entity::Grass, ctx: Ctx::Night, value: Value::Dark, role: Role::Train },
        Cell { entity: Entity::Snow, ctx: Ctx::Night, value: Value::White, role: Role::Train },
        Cell { entity: Entity::Snow, ctx: Ctx::Overcast, value: Value::White, role: Role::Train },
        Cell { entity: Entity::Sun, ctx: Ctx::ClearDay, value: Value::Yellow, role: Role::Train },
        Cell { entity: Entity::Sun, ctx: Ctx::Overcast, value: Value::Gray, role: Role::Train },
        Cell { entity: Entity::Snow, ctx: Ctx::ClearDay, value: Value::White, role: Role::Val },
        Cell { entity: Entity::Sun, ctx: Ctx::Night, value: Value::Dark, role: Role::Val },
        Cell { entity: Entity::Sky, ctx: Ctx::Night, value: Value::Dark, role: Role::Test },
        Cell { entity: Entity::Grass, ctx: Ctx::Overcast, value: Value::Green, role: Role::Test },
    ]
}

const COLORS: [Value; 8] = [Value::Blue, Value::Green, Value::White, Value::Black, Value::Yellow, Value::Gray, Value::Orange, Value::Dark];

pub(super) fn reconstruct_clause(subject: &str, context: &str, value: &str) -> Option<String> {
    let entity = entity_from(subject)?;
    let ctx = match context {
        "clear_day" => Ctx::ClearDay,
        "night" => Ctx::Night,
        "overcast" => Ctx::Overcast,
        "sunset" => Ctx::Sunset,
        _ => return None,
    };
    let color = value_from(value)?;
    Some(fill(ASSERT_TRAIN[0], when_word(ctx), entity_word(entity), value_name(color), ""))
}

pub(super) fn surface_clauses(subject: &str, context: &str, value: &str) -> (Vec<String>, u64) {
    let Some(entity) = entity_from(subject) else {
        return (Vec::new(), 0);
    };
    let ctx = match context {
        "clear_day" => Ctx::ClearDay,
        "night" => Ctx::Night,
        "overcast" => Ctx::Overcast,
        "sunset" => Ctx::Sunset,
        _ => return (Vec::new(), 0),
    };
    let Some(color) = value_from(value) else {
        return (Vec::new(), 0);
    };
    let mut kept = Vec::new();
    let mut validations = 0u64;
    for template in ASSERT_TRAIN {
        let clause = fill(template, when_word(ctx), entity_word(entity), value_name(color), "");
        validations += 1;
        let Some(ids) = rust_parse(&clause) else {
            continue;
        };
        let Some((back_subject, back_context, Some(written))) = names_from_ids(ids) else {
            continue;
        };
        if ids[0] == 0 && back_subject == subject && back_context == context && written == value {
            kept.push(clause);
        }
    }
    (kept, validations)
}

pub(super) fn names_from_ids(ids: [u32; 5]) -> Option<(&'static str, &'static str, Option<&'static str>)> {
    let entity = match ids[1] {
        0 => Entity::Sky,
        1 => Entity::Grass,
        2 => Entity::Snow,
        3 => Entity::Coal,
        4 => Entity::Sun,
        _ => return None,
    };
    let ctx = match ids[3] {
        0 => Ctx::ClearDay,
        1 => Ctx::Night,
        2 => Ctx::Overcast,
        3 => Ctx::Sunset,
        _ => return None,
    };
    let value = match ids[4] {
        0 => Some(Value::Blue),
        1 => Some(Value::Green),
        2 => Some(Value::White),
        3 => Some(Value::Black),
        4 => Some(Value::Yellow),
        5 => Some(Value::Gray),
        6 => Some(Value::Orange),
        7 => Some(Value::Dark),
        8 if ids[0] == 1 => None,
        _ => return None,
    };
    Some((entity_name(entity), context_name(ctx), value.map(value_name)))
}

fn key(cell: &Cell) -> String {
    format!("{}|{}", entity_name(cell.entity), context_name(cell.ctx))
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

fn entity_from(word: &str) -> Option<Entity> {
    Some(match word {
        "sky" => Entity::Sky,
        "grass" => Entity::Grass,
        "snow" => Entity::Snow,
        "sun" => Entity::Sun,
        "coal" => Entity::Coal,
        _ => return None,
    })
}

fn ctx_from(word: &str) -> Option<Ctx> {
    Some(match word {
        "day" => Ctx::ClearDay,
        "night" => Ctx::Night,
        "clouds" => Ctx::Overcast,
        "sunset" => Ctx::Sunset,
        _ => return None,
    })
}

fn value_from(word: &str) -> Option<Value> {
    Some(match word {
        "blue" => Value::Blue,
        "green" => Value::Green,
        "white" => Value::White,
        "black" => Value::Black,
        "yellow" => Value::Yellow,
        "gray" => Value::Gray,
        "orange" => Value::Orange,
        "dark" => Value::Dark,
        _ => return None,
    })
}

fn template_count(corpus: &Corpus) -> usize {
    corpus.train.iter().chain(&corpus.val).chain(&corpus.wording).chain(&corpus.familiar).chain(&corpus.both).map(|row| row.template).collect::<BTreeSet<_>>().len()
}

fn audit(corpus: &Corpus) -> bool {
    let balanced = ASSERT_TRAIN.len() * COLORS.len() == QUERY_TRAIN.len() && QUERY_TRAIN.len() == NEGATE_TRAIN.len() && ASSERT_NEW.len() * COLORS.len() == QUERY_NEW.len() && QUERY_NEW.len() == NEGATE_NEW.len();
    let train_templates: BTreeSet<&str> = corpus.train.iter().map(|row| row.template).collect();
    let new_templates: BTreeSet<&str> = corpus.wording.iter().map(|row| row.template).collect();
    let too_long = corpus.train.iter().chain(&corpus.val).chain(&corpus.familiar).chain(&corpus.wording).chain(&corpus.both).chain(&corpus.lessons).any(|row| row.sentence.is_empty() || row.sentence.len() > MAX_CHARS);
    let unique = corpus.train.len() == corpus.train.iter().map(|row| row.sentence.as_str()).collect::<BTreeSet<_>>().len();
    let mut colors: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut ops = [0u32; 3];
    for row in &corpus.train {
        match row.kind {
            Kind::Assert => {
                ops[0] += 1;
                colors.entry(row.key.as_str()).or_default().insert(row.written);
            }
            Kind::Query => ops[1] += 1,
            Kind::Negate => ops[2] += 1,
            Kind::Reject => {}
        }
    }
    let rotated = colors.len() == 8 && colors.values().all(|set| set.len() == COLORS.len());
    let pairs_ok = corpus.pairs.iter().all(|pair| {
        let mut diffs = 0;
        for index in [0, 1, 3, 4] {
            if pair.left_target[index] != pair.right_target[index] {
                diffs += 1;
            }
        }
        diffs == 1
    });
    let train_has_held = corpus.train.iter().any(|row| row.key == "sky|night" || row.key == "grass|overcast" || row.key == "snow|clear_day" || row.key == "sun|night");
    let fresh_templates: BTreeSet<&str> = corpus.fresh.iter().map(|row| row.template).collect();
    let seen_sentences: BTreeSet<&str> = corpus.train.iter().chain(&corpus.val).chain(&corpus.wording).chain(&corpus.familiar).chain(&corpus.both).map(|row| row.sentence.as_str()).collect();
    let fresh_ok = corpus.fresh.len() == 40
        && fresh_templates.is_disjoint(&train_templates)
        && fresh_templates.is_disjoint(&new_templates)
        && corpus.fresh.iter().all(|row| row.key == "grass|sunset" || row.key == "coal|night")
        && corpus.fresh.iter().all(|row| !seen_sentences.contains(row.sentence.as_str()) && row.sentence.len() <= MAX_CHARS);
    corpus.train.len() == 768
        && balanced
        && unique
        && !too_long
        && rotated
        && ops[0] == ops[1]
        && ops[1] == ops[2]
        && train_templates.is_disjoint(&new_templates)
        && !train_has_held
        && corpus.val.iter().filter(|row| row.kind != Kind::Reject).all(|row| row.key == "snow|clear_day" || row.key == "sun|night")
        && corpus.familiar.iter().all(|row| row.key == "sky|night" || row.key == "grass|overcast")
        && corpus.allowed.len() == 8
        && pairs_ok
        && fresh_ok
        && template_count(corpus) >= 40
}

fn print_report(report: &FieldReport) {
    let title = if report.corpus_id.starts_with("operation") {
        "OPERATION v0.9.4.8"
    } else if report.corpus_id.starts_with("local") {
        "LOCAL v0.9.4.7"
    } else if report.corpus_id.starts_with("entity") {
        "ENTITY v0.9.4.6"
    } else if report.corpus_id.starts_with("words") {
        "WORDS v0.9.4.5"
    } else if report.corpus_id.starts_with("lambda") {
        "LAMBDA v0.9.4.4"
    } else if report.corpus_id.starts_with("pointers") {
        "POINTERS v0.9.4.3"
    } else if report.corpus_id.starts_with("roles") {
        "ROLES v0.9.4.2"
    } else {
        "FIELDS v0.9.4.1"
    };
    println!("=== {title}: {} ===", report.corpus_id);
    println!(
        "Train sentences: {}. Templates: {}. Chosen seed: {:08x} by validation cells only. Stored facts: {}. False stores: {}.",
        report.train_sentences, report.templates, report.chosen_seed, report.stored_facts, report.false_stores
    );
    let parameters = report.seeds.first().map(|seed| seed.parameters).unwrap_or(TYPED_PARAMS);
    if report.corpus_id.starts_with("operation") {
        println!("Operation reads one word at a time. Fresh cells do not choose the seed. Pointer weight stays 0.50. Parameters stay {parameters}.");
        println!("Recorded baselines, not rerun: no pointer wording 182/384 pairs 108/144; lambda 0.25 pairs 115/144; local operation 209/384 pairs 107/144.");
        println!(
            "Word cache matches {}: cold forwards {}, warm forwards {}, unique words {}.",
            report.cache_matches, report.cache_cold_forwards, report.cache_warm_forwards, report.cache_unique_words
        );
    } else if report.corpus_id.starts_with("local") {
        println!("Entity, context, and value read one word at a time. Pointer weight stays 0.50. Parameters stay {parameters}.");
    } else if report.corpus_id.starts_with("entity") {
        println!("Only the entity register stores the token embedding. Pointer weight stays 0.50. Parameters stay {parameters}.");
    } else if report.corpus_id.starts_with("words") {
        println!("The register stores the token embedding. Pointer weight stays 0.50. Parameters stay {parameters}.");
    } else if report.corpus_id.starts_with("lambda") {
        println!("Pointer weight is {}. Parameters stay {parameters}. Validation cells choose the weight.", report.corpus_id.trim_start_matches("lambda_"));
    } else if report.corpus_id.starts_with("pointers") {
        println!("Pointer loss on the entity, context, and color words. Parameters stay {parameters}. No new weights.");
    } else if report.corpus_id.starts_with("roles") {
        println!("Role queries add 320 parameters. Total {parameters}. The backbone is unchanged. The Rust parser is the ceiling.");
    } else {
        println!("Parameters stay {parameters}. The Rust parser knows the templates. It is a ceiling, not the compiler.");
    }
    for seed in &report.seeds {
        println!(
            "seed {:08x} steps {} early_stop {} val_best step {} {}/{} train_best {}/768 train_at_val {}/768 opt_fwd {} fit_fwd {} val_fwd {}",
            seed.seed, seed.steps, seed.early_stopped, seed.best_val_step, seed.best_val_complete, seed.best_val_total, seed.best_train_complete, seed.train_at_val, seed.optimizer_forwards, seed.train_fit_forwards, seed.val_forwards
        );
    }
    println!("Validation checkpoint:");
    print_snapshot(&report.val_checkpoint);
    println!("Training-fit checkpoint:");
    print_snapshot(&report.train_checkpoint);
    println!("Test forwards: {}.", report.test_forwards);
    if !report.peaks.is_empty() {
        println!(
            "Familiar asserts: value on the color word {}/{}, entity on its word {}/{}, context on its word {}/{}, value still on the last token {}/{}.",
            report.hits.value_on_color, report.hits.familiar_asserts, report.hits.entity_on_word, report.hits.familiar_asserts, report.hits.context_on_word, report.hits.familiar_asserts, report.hits.value_on_last, report.hits.familiar_asserts
        );
        println!("Operation peak inside the cue word {}/{}.", report.hits.op_on_cue, report.hits.familiar_asserts);
        println!(
            "Attention inside the word: entity {:.3} context {:.3} value {:.3}. Mass does not choose the seed.",
            report.hits.entity_mass, report.hits.context_mass, report.hits.value_mass
        );
        println!("Register peaks on one pair of each kind. The character is the token that register attended to.");
        let mut current = "";
        for peak in &report.peaks {
            if peak.sentence != current {
                current = &peak.sentence;
                println!("  '{}'", peak.sentence);
            }
            println!("    {} @{} '{}'", peak.role, peak.index, peak.mark);
        }
    }
    println!("The reload looks up a stored key. It does not interpret a sentence.");
    if report.protocol_ok {
        println!("PASS: the field protocol held. Beating the last run is not a promotion.");
        println!("This is not a 99.4% result.");
    } else {
        println!("FAIL: the field protocol did not hold.");
    }
}

fn print_snapshot(snapshot: &SnapshotScores) {
    print_split("familiar", &snapshot.familiar, &snapshot.parser_familiar);
    print_split("wording", &snapshot.wording, &snapshot.parser_wording);
    print_split("both", &snapshot.both, &snapshot.parser_both);
    if snapshot.fresh.total > 0 {
        print_split("fresh", &snapshot.fresh, &snapshot.parser_fresh);
    }
    for pair in &snapshot.pairs {
        println!("  pair {}: both correct {}/{} differ only in that field {}/{}", pair.kind, pair.both_correct, pair.total, pair.differ_only_there, pair.total);
    }
    for confusion in snapshot.confusions.iter().take(6) {
        println!("  confusion {} gold {} pred {} count {}", confusion.field, confusion.gold, confusion.predicted, confusion.count);
    }
    let sky_as_grass = snapshot.confusions.iter().find(|confusion| confusion.field == "familiar:entity" && confusion.gold == 0 && confusion.predicted == 1).map(|confusion| confusion.count).unwrap_or(0);
    if snapshot.familiar.total > 0 {
        println!("  sky read as grass: {sky_as_grass}");
    }
}

fn print_lambda(report: &LambdaReport) {
    println!("=== LAMBDA v0.9.4.4 ===");
    println!("Chosen lambda {:.2} by validation cells only. Wording, pairs, and operation accuracy did not vote.", report.chosen_millis as f64 / 1000.0);
    for arm in &report.arms {
        let wording = &arm.val_checkpoint.wording;
        let familiar = &arm.val_checkpoint.familiar;
        let both = &arm.val_checkpoint.both;
        println!(
            "lambda {:.2} seed {:08x} val {}/195 familiar {}/{} wording {}/{} op {}/{} both {}/{}",
            weight_millis(arm) as f64 / 1000.0,
            arm.chosen_seed,
            arm_val(arm),
            familiar.complete,
            familiar.total,
            wording.complete,
            wording.total,
            wording.op,
            wording.total,
            both.complete,
            both.total
        );
        for pair in &arm.val_checkpoint.pairs {
            println!("  pair {}: both correct {}/{} differ only in that field {}/{}", pair.kind, pair.both_correct, pair.total, pair.differ_only_there, pair.total);
        }
        println!(
            "  registers: value {}/{} entity {}/{} context {}/{}",
            arm.hits.value_on_color, arm.hits.familiar_asserts, arm.hits.entity_on_word, arm.hits.familiar_asserts, arm.hits.context_on_word, arm.hits.familiar_asserts
        );
    }
    if report.protocol_ok {
        println!("PASS: the lambda protocol held. The chosen weight is not a promotion.");
        println!("This is not a 99.4% result.");
    } else {
        println!("FAIL: the lambda protocol did not hold.");
    }
}

fn print_split(name: &str, neural: &SplitScore, parser: &SplitScore) {
    println!(
        "  {name}: neural {}/{} op {} entity {} context {} value {} | parser {}/{}",
        neural.complete, neural.total, neural.op, neural.entity, neural.context, neural.value, parser.complete, parser.total
    );
}

#[test]
fn the_grammar_parser_reads_every_generated_sentence() {
    let corpus = build_corpus();
    assert!(audit(&corpus), "train {} query {} negate {}", corpus.train.len(), QUERY_TRAIN.len(), NEGATE_TRAIN.len());
    assert!(parser_covers(&corpus));
    assert_eq!(rust_parse("day sky is green").unwrap()[0], 0);
    assert_eq!(rust_parse("day sky is green").unwrap()[4], 1);
    assert_ne!(rust_parse("day sky is green").unwrap()[4], label_ids(Ir { op: Op::Assert, entity: Entity::Sky, ctx: Ctx::ClearDay, value: Some(Value::Blue) })[4]);
}

#[test]
fn validation_cells_pick_the_seed() {
    assert_eq!(winning_seed(&[(2, 5), (1, 5), (9, 4)]), Some(1));
}

#[test]
fn a_two_step_field_run_keeps_the_protocol() {
    let dir = std::env::temp_dir().join(format!("maslow_v0941_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 2, &SEEDS[..1], fields_experiment(), false).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert_eq!(report.train_sentences, 768);
    assert_eq!(report.val_checkpoint.parser_familiar.complete, report.val_checkpoint.parser_familiar.total);
    assert!(report.seeds[0].optimizer_forwards > 0);
    assert!(report.seeds[0].val_forwards > 0);
    assert_eq!(report.seeds[0].optimizer_forwards, 2);
    assert!(!report.load.interprets_sentences);
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    assert!(!dir.join("maslow_v094_experience.json").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_role_register_does_not_read_padding() {
    let mut model = TypedTransformer::with_roles(&candle_core::Device::Cpu).unwrap();
    seed_roles(&mut model, 1).unwrap();
    assert_eq!(model.parameter_count(), ROLE_PARAMS);
    assert_eq!(TypedTransformer::new(&candle_core::Device::Cpu).unwrap().parameter_count(), TYPED_PARAMS);
    let sentences = ["ab", "abcdefghij"];
    let peaks = model.role_peaks(&sentences).unwrap();
    assert!(peaks[0].iter().all(|index| *index < 2), "{:?}", peaks[0]);
    assert!(peaks[1].iter().all(|index| *index < 10), "{:?}", peaks[1]);
}

#[test]
fn a_two_step_role_run_keeps_the_registers() {
    let dir = std::env::temp_dir().join(format!("maslow_v0942_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 2, &SEEDS[..1], roles_experiment(), false).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert_eq!(report.seeds[0].parameters, ROLE_PARAMS);
    assert!(!report.peaks.is_empty());
    assert_eq!(report.hits.familiar_asserts, 64);
    assert!(report.peaks.iter().all(|peak| peak.index < peak.sentence.len()));
    assert_eq!(report.val_checkpoint.parser_both.complete, report.val_checkpoint.parser_both.total);
    assert!(!dir.join("maslow_v0941_experience.json").exists());
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn pointer_spans_name_the_words_in_the_sentence() {
    let corpus = build_corpus();
    let row = corpus.train.iter().find(|row| row.sentence == "day sky is blue").unwrap();
    assert_eq!(content_spans(row), [(4, 7), (0, 3), (11, 15)]);
    assert!(corpus.train.iter().filter(|row| row.kind == Kind::Assert).all(|row| content_spans(row).iter().all(|(start, end)| end > start)));
    assert!(corpus.train.iter().filter(|row| row.kind == Kind::Query).all(|row| {
        let spans = content_spans(row);
        spans[0].1 > spans[0].0 && spans[1].1 > spans[1].0 && spans[2] == (0, 0)
    }));
}

#[test]
fn a_pointer_step_moves_the_role_queries() {
    let mut model = TypedTransformer::with_roles(&Device::Cpu).unwrap();
    seed_roles(&mut model, 1).unwrap();
    let before = model.read_tensor("role_q").unwrap().to_vec2::<f32>().unwrap();
    let row = build_corpus().train.into_iter().find(|row| row.sentence == "day sky is blue").unwrap();
    let mut opt = model.optimizer(LEARNING_RATE).unwrap();
    let loss = model.loss_pointed(&[&row.sentence], &[row.target], &[content_spans(&row)], 1.0).unwrap();
    model.backward(&loss, &mut opt).unwrap();
    let after = model.read_tensor("role_q").unwrap().to_vec2::<f32>().unwrap();
    assert!(before.iter().flatten().zip(after.iter().flatten()).any(|(left, right)| (left - right).abs() > 1e-8));
    assert_eq!(model.parameter_count(), ROLE_PARAMS);
    assert_eq!(model.forward_count(), 1);
}

#[test]
fn a_two_step_pointer_run_keeps_the_protocol() {
    let dir = std::env::temp_dir().join(format!("maslow_v0943_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 2, &SEEDS[..1], pointers_experiment(), false).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert_eq!(report.corpus_id, "pointers_v1");
    assert_eq!(report.seeds[0].parameters, ROLE_PARAMS);
    assert_eq!(report.seeds[0].optimizer_forwards, 2);
    assert_eq!(report.hits.familiar_asserts, 64);
    assert!(!dir.join("maslow_v0942_experience.json").exists());
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn validation_picks_the_pointer_weight_and_a_wording_score_cannot() {
    assert_eq!(winning_weight(&[(10, 0), (10, 250), (9, 1000)]), Some(0));
    assert_eq!(winning_weight(&[(10, 0), (11, 1000), (11, 250)]), Some(250));
}

#[test]
fn pointer_weight_scales_the_extra_loss() {
    let mut model = TypedTransformer::with_roles(&Device::Cpu).unwrap();
    seed_roles(&mut model, 1).unwrap();
    let row = build_corpus().train.into_iter().find(|row| row.sentence == "day sky is blue").unwrap();
    let spans = [content_spans(&row)];
    let full = model.loss_pointed(&[&row.sentence], &[row.target], &spans, 1.0).unwrap().to_scalar::<f32>().unwrap();
    let half = model.loss_pointed(&[&row.sentence], &[row.target], &spans, 0.5).unwrap().to_scalar::<f32>().unwrap();
    let quarter = model.loss_pointed(&[&row.sentence], &[row.target], &spans, 0.25).unwrap().to_scalar::<f32>().unwrap();
    let class_from_half = 2.0 * half - full;
    let class_from_quarter = 2.0 * quarter - half;
    assert!((class_from_half - class_from_quarter).abs() < 1e-4, "{class_from_half} {class_from_quarter}");
    assert!(full > half && half > quarter);
}

#[test]
fn a_one_step_lambda_sweep_keeps_validation_in_charge() {
    let dir = std::env::temp_dir().join(format!("maslow_v0944_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_lambda_capped(&dir, 1, &SEEDS[..1], false).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert_eq!(report.arms.len(), 4);
    assert_eq!(report.chosen_millis, winning_weight(&report.arms.iter().map(|arm| (arm_val(arm), weight_millis(arm))).collect::<Vec<_>>()).unwrap());
    assert!(report.arms.iter().all(|arm| arm.seeds[0].parameters == ROLE_PARAMS));
    assert!(!dir.join("maslow_v0943_experience.json").exists());
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_word_register_stores_the_token_not_the_context() {
    let mut words = TypedTransformer::with_words(&Device::Cpu).unwrap();
    let mut roles = TypedTransformer::with_roles(&Device::Cpu).unwrap();
    seed_roles(&mut words, 1).unwrap();
    seed_roles(&mut roles, 1).unwrap();
    let (token_gap, hidden_gap) = words.store_gap("night sky is blue").unwrap();
    assert!(token_gap < 1e-5, "token {token_gap}");
    assert!(hidden_gap > 1e-3, "hidden {hidden_gap}");
    let (token_gap, hidden_gap) = roles.store_gap("night sky is blue").unwrap();
    assert!(hidden_gap < 1e-5, "role hidden {hidden_gap}");
    assert!(token_gap > 1e-3, "role token {token_gap}");
    assert_eq!(words.parameter_count(), ROLE_PARAMS);
    assert_eq!(words_experiment().pointer_weight, 0.50);
}

#[test]
fn a_one_step_word_run_keeps_the_protocol() {
    let dir = std::env::temp_dir().join(format!("maslow_v0945_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 1, &SEEDS[..1], words_experiment(), false).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert_eq!(report.corpus_id, "words_v1");
    assert_eq!(report.seeds[0].parameters, ROLE_PARAMS);
    assert_eq!(report.seeds[0].optimizer_forwards, 1);
    assert_eq!(report.hits.familiar_asserts, 64);
    assert!(report.hits.entity_mass > 0.0 && report.hits.context_mass > 0.0 && report.hits.value_mass > 0.0);
    assert!(!dir.join("maslow_v0944_experience.json").exists());
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn an_entity_register_is_the_only_word_store() {
    let mut model = TypedTransformer::with_entity(&Device::Cpu).unwrap();
    seed_roles(&mut model, 1).unwrap();
    let (entity_token, entity_hidden, other_hidden, other_token) = model.entity_gap("night sky is blue").unwrap();
    assert!(entity_token < 1e-5, "entity token {entity_token}");
    assert!(entity_hidden > 1e-3, "entity hidden {entity_hidden}");
    assert!(other_hidden < 1e-4, "other hidden {other_hidden}");
    assert!(other_token > 1e-3, "other token {other_token}");
    assert_eq!(model.parameter_count(), ROLE_PARAMS);
    assert_eq!(entity_experiment().pointer_weight, 0.50);
    assert!(!entity_experiment().words);
}

#[test]
fn a_one_step_entity_run_keeps_the_protocol() {
    let dir = std::env::temp_dir().join(format!("maslow_v0946_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 1, &SEEDS[..1], entity_experiment(), false).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert_eq!(report.corpus_id, "entity_v1");
    assert_eq!(report.seeds[0].parameters, ROLE_PARAMS);
    assert_eq!(report.seeds[0].optimizer_forwards, 1);
    assert_eq!(report.hits.familiar_asserts, 64);
    assert!(!dir.join("maslow_v0945_experience.json").exists());
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_local_word_is_the_same_after_night_and_day() {
    let mut model = TypedTransformer::with_local(&Device::Cpu).unwrap();
    seed_roles(&mut model, 1).unwrap();
    let (same_word, same_sky, different, leaked) = model.local_check("night sky is blue", "day sky is blue").unwrap();
    assert!(same_word < 1e-5, "within {same_word}");
    assert!(same_sky < 1e-5, "across {same_sky}");
    assert!(different > 1e-3, "night vs sky {different}");
    assert!(leaked > 1e-3, "leak {leaked}");
    assert_eq!(model.parameter_count(), ROLE_PARAMS);
    assert_eq!(local_experiment().pointer_weight, 0.50);
}

#[test]
fn a_one_step_local_run_keeps_the_protocol() {
    let dir = std::env::temp_dir().join(format!("maslow_v0947_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 1, &SEEDS[..1], local_experiment(), false).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert_eq!(report.corpus_id, "local_v1");
    assert_eq!(report.seeds[0].parameters, ROLE_PARAMS);
    assert_eq!(report.seeds[0].optimizer_forwards, 2);
    assert!(!dir.join("maslow_v0946_experience.json").exists());
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_fresh_split_is_unseen_and_the_cache_repeats_the_reading() {
    let corpus = build_corpus();
    assert!(audit(&corpus), "fresh reserve failed the audit");
    assert!(parser_covers(&corpus));
    let cued = corpus.train.iter().find(|row| row.template == "{w} {e} is {v}").unwrap();
    assert_eq!(cue_spans(cued), vec![word_span(&cued.sentence, "is")]);
    let bare = corpus.train.iter().find(|row| row.template == "{v} {e} {w}").unwrap();
    assert!(cue_spans(bare).is_empty());
    let mut model = TypedTransformer::with_operation(&Device::Cpu).unwrap();
    seed_roles(&mut model, 1).unwrap();
    let sentences = ["night sky is blue", "day sky is blue"];
    let plain = model.classify(&sentences).unwrap();
    let cold = model.forward_count();
    model.set_word_cache(true);
    let filled = model.classify(&sentences).unwrap();
    let filled_at = model.forward_count();
    let warm_start = model.forward_count();
    let warm = model.classify(&sentences).unwrap();
    assert_eq!(plain, filled);
    assert_eq!(filled, warm);
    assert!(model.forward_count() - warm_start < filled_at - cold);
    assert_eq!(model.parameter_count(), ROLE_PARAMS);
    assert_eq!(operation_experiment().pointer_weight, 0.50);
    assert!(!operation_experiment().entity);
}

#[test]
fn a_one_step_operation_run_keeps_the_fresh_split_out_of_selection() {
    let dir = std::env::temp_dir().join(format!("maslow_v0948_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 1, &SEEDS[..1], operation_experiment(), false).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert!(report.cache_matches, "cache changed the reading");
    assert!(report.cache_warm_forwards < report.cache_cold_forwards);
    assert_eq!(report.val_checkpoint.fresh.total, 40);
    assert_eq!(report.val_checkpoint.parser_fresh.complete, 40);
    assert_eq!(report.seeds[0].best_val_total, 195);
    assert_eq!(report.seeds[0].parameters, ROLE_PARAMS);
    assert_eq!(report.seeds[0].optimizer_forwards, 2);
    assert!(!dir.join("maslow_v0947_experience.json").exists());
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    let _ = std::fs::remove_dir_all(&dir);
}
