//! v0.9.12.1 local reader with the existing operation cue.
//! Same 70,235 parameters. Entity, context, and value read one word.
//! The operation register stays contextual. `loss_operation` trains its pointer.
//! Validation wording chooses the checkpoint. Held-out wording does not.
//! The printed scores are the restored checkpoint, not a training maximum from another step.
//! The v0.9.11 reader and the v0.9.12 candidate are not replaced.

use super::reader::{bind, ordinary};
use super::super::{label_ids, seed_roles, Ctx, Entity, Ir, Op, TypedTransformer, Value, BATCH, LEARNING_RATE, ROLE_PARAMS};
use crate::gate::{ExtremeOutcome, MaslowGate};
use anyhow::Result;
use candle_core::Device;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};
use std::time::Instant;

const SEEDS: [u64; 4] = [0x0091_0001, 0x0091_0002, 0x0091_0003, 0x0091_0004];
const STEP_CAP: u32 = 320;
const PATIENCE: u32 = 60;
const VAL_EVERY: u32 = 10;
const LAMBDA: f64 = 0.5;
const TASK: &str = "reader_training";
const CORPUS: &str = "reader_v09121";
const STRATEGY: &str = "local-0.50-cue";
const PRIOR: &str = "maslow_v0911_reader.safetensors";
const BREADTH: &str = "maslow_v0912_reader.safetensors";
const CHECKPOINT: &str = "maslow_v09121_reader.safetensors";
const GATE_FILE: &str = "maslow_v09121_gate.json";
const LIVE_MISS: &str = "coal appears not black by sunset";
const WATCHED: [&str; 5] = [
    PRIOR,
    "maslow_v0911_gate.json",
    BREADTH,
    "maslow_v0912_gate.json",
    "maslow_v095_facts.json",
];

#[derive(Clone)]
struct Sample {
    sentence: String,
    target: [u32; 5],
    spans: [(usize, usize); 3],
    cues: Vec<(usize, usize)>,
    op: u32,
}

struct Corpus {
    train: Vec<Sample>,
    val: Vec<Sample>,
    held: Vec<Sample>,
    omitted: usize,
}

#[derive(Clone)]
struct SeedRun {
    seed: u64,
    steps: u32,
    val_first: u32,
    val_best: u32,
    val_best_step: u32,
    val_loss_first: f64,
    val_loss_best: f64,
    train_first: u32,
    elapsed_ms: u64,
    path: PathBuf,
    fault: Option<String>,
}

#[derive(Clone, Copy, Serialize)]
struct Fields {
    complete: u32,
    total: u32,
    op: u32,
    entity: u32,
    context: u32,
    value: u32,
}

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    parameters: usize,
    representation: &'static str,
    op_local: bool,
    replaced_prior: bool,
    replaced_breadth: bool,
    train: usize,
    val: usize,
    held: usize,
    train_assert: usize,
    train_negate: usize,
    train_query: usize,
    val_assert: usize,
    val_negate: usize,
    val_query: usize,
    held_assert: usize,
    held_negate: usize,
    held_query: usize,
    chosen_seed: u64,
    checkpoint_train: Fields,
    checkpoint_validation: Fields,
    checkpoint_held: Fields,
    live_sentence: &'static str,
    live_target: [u32; 5],
    live_predicted: [u32; 5],
    held_chose_the_seed: bool,
    candidate_committed: bool,
    omitted_over_32: usize,
    facts_stored: u64,
}

pub fn run(dir: &Path) -> Result<()> {
    run_capped(dir, STEP_CAP, &SEEDS)
}

fn run_capped(dir: &Path, step_cap: u32, seeds: &[u64]) -> Result<()> {
    let corpus = corpus();
    let before = watched(dir);
    let mut gate = MaslowGate::with_learning_steps(50_000, step_cap as u64 * seeds.len() as u64);
    let experience = dir.join(GATE_FILE);
    if experience.is_file() {
        gate.load_experience(&experience)?;
    }
    gate.learning_decision(step_cap as u64 * seeds.len() as u64, STRATEGY, CORPUS)?;
    let started = Instant::now();
    let mut runs = Vec::with_capacity(seeds.len());
    let mut training_fault = None;
    for seed in seeds {
        match train_seed(dir, &corpus, *seed, step_cap) {
            Ok(run) => {
                if training_fault.is_none() {
                    training_fault = run.fault.clone();
                }
                runs.push(run);
                if training_fault.is_some() {
                    break;
                }
            }
            Err(error) => {
                training_fault = Some(error.to_string());
                break;
            }
        }
    }
    if runs.is_empty() {
        anyhow::bail!("{}", training_fault.unwrap_or_else(|| "the reader did not start".into()));
    }
    let chosen_index = (0..runs.len())
        .max_by_key(|index| (runs[*index].val_best, std::cmp::Reverse(runs[*index].seed)))
        .unwrap_or(0);
    let chosen_path = runs[chosen_index].path.clone();
    let chosen_seed = runs[chosen_index].seed;
    let val_first = runs[chosen_index].val_first;
    let val_best = runs[chosen_index].val_best;
    let val_best_step = runs[chosen_index].val_best_step;
    let val_loss_first = runs[chosen_index].val_loss_first;
    let val_loss_best = runs[chosen_index].val_loss_best;
    let train_first = runs[chosen_index].train_first;
    let (loaded, load_fault) = match open_local(&chosen_path) {
        Ok(model) => (Some(model), None),
        Err(error) => (None, Some(error.to_string())),
    };
    let (train_now, val_now, held_now, live_predicted) = match &loaded {
        Some(model) => {
            let train_now = score(model, &corpus.train)?;
            let val_now = score(model, &corpus.val)?;
            let held_now = score(model, &corpus.held)?;
            let live_predicted = predict_one(model, LIVE_MISS)?;
            (train_now, val_now, held_now, live_predicted)
        }
        None => (empty_fields(corpus.train.len()), empty_fields(corpus.val.len()), empty_fields(corpus.held.len()), [9, 9, 9, 9, 9]),
    };
    drop(loaded);
    let fault = training_fault.or(load_fault);
    let live_target = corpus
        .held
        .iter()
        .find(|row| row.sentence == LIVE_MISS)
        .map(|row| row.target)
        .unwrap_or([9, 9, 9, 9, 9]);
    let steps_used: u64 = runs.iter().map(|run| run.steps as u64).sum();
    let improved = fault.is_none() && val_best > val_first && chosen_path.is_file() && val_now.complete == val_best;
    let rate_of = |complete: u32, total: u32| if total == 0 { 0.0 } else { complete as f64 / total as f64 };
    let outcome = ExtremeOutcome {
        task_type: TASK.into(),
        corpus_id: CORPUS.into(),
        strategy: STRATEGY.into(),
        success: improved,
        initial_loss: None,
        final_loss: None,
        held_out_accuracy: Some(rate_of(held_now.complete, held_now.total)),
        validation_loss_before: Some(val_loss_first),
        validation_loss_after: Some(val_loss_best),
        accuracy_before: Some(rate_of(val_first, corpus.val.len() as u32)),
        accuracy_after: Some(rate_of(val_now.complete, val_now.total)),
        improvement_per_step: if val_best_step == 0 {
            None
        } else {
            Some((val_loss_first - val_loss_best) / val_best_step as f64)
        },
        validation_predictions: Some(corpus.val.len() as u64),
        elapsed_ms: started.elapsed().as_millis() as u64,
        inference_credits_used: 0,
        learning_steps_used: steps_used,
        checkpoint_id: None,
        note: Some(match &fault {
            Some(reason) => format!("{reason}; restored val {}/{} held {}/{}", val_now.complete, corpus.val.len(), held_now.complete, corpus.held.len()),
            None => format!("restored val {}/{} held {}/{}", val_now.complete, corpus.val.len(), held_now.complete, corpus.held.len()),
        }),
        train_accuracy_before: Some(rate_of(train_first, corpus.train.len() as u32)),
        train_accuracy_after: Some(rate_of(train_now.complete, train_now.total)),
    };
    let attempt_path = dir.join("maslow_v09121_reader.attempt.safetensors");
    if chosen_path.is_file() {
        let _ = std::fs::copy(&chosen_path, &attempt_path);
    }
    let checkpoint = dir.join(CHECKPOINT);
    let committed = if improved {
        match gate.commit_acquired(&chosen_path, &checkpoint, &experience, outcome) {
            Ok(()) => {
                gate.spend_learning_steps(steps_used)?;
                let _ = std::fs::remove_file(&attempt_path);
                true
            }
            Err(error) => {
                let mut failed = failure_shell();
                failed.learning_steps_used = steps_used;
                failed.elapsed_ms = started.elapsed().as_millis() as u64;
                failed.note = Some(format!("commit failed: {error}"));
                failed.train_accuracy_after = Some(rate_of(train_now.complete, train_now.total));
                failed.accuracy_before = Some(rate_of(val_first, corpus.val.len() as u32));
                failed.accuracy_after = Some(rate_of(val_now.complete, val_now.total));
                failed.validation_loss_before = Some(val_loss_first);
                failed.validation_loss_after = Some(val_loss_best);
                failed.held_out_accuracy = Some(rate_of(held_now.complete, held_now.total));
                gate.record_failed_reader(&experience, failed)?;
                return Err(error);
            }
        }
    } else {
        let mut failed = outcome;
        failed.success = false;
        failed.checkpoint_id = None;
        gate.record_failed_reader(&experience, failed)?;
        false
    };
    for run in &runs {
        if run.path != checkpoint {
            let _ = std::fs::remove_file(&run.path);
        }
    }
    let after = watched(dir);
    let protocol_ok = corpus_holds(&corpus)
        && model_is_local()
        && before == after
        && val_now.complete == val_best
        && !dir.join("maslow_v09121_facts.json").exists();
    let report = Report {
        protocol_ok,
        parameters: ROLE_PARAMS,
        representation: "local",
        op_local: false,
        replaced_prior: before[0] != after[0],
        replaced_breadth: before[2] != after[2],
        train: corpus.train.len(),
        val: corpus.val.len(),
        held: corpus.held.len(),
        train_assert: op_count(&corpus.train, 0),
        train_negate: op_count(&corpus.train, 2),
        train_query: op_count(&corpus.train, 1),
        val_assert: op_count(&corpus.val, 0),
        val_negate: op_count(&corpus.val, 2),
        val_query: op_count(&corpus.val, 1),
        held_assert: op_count(&corpus.held, 0),
        held_negate: op_count(&corpus.held, 2),
        held_query: op_count(&corpus.held, 1),
        chosen_seed,
        checkpoint_train: train_now,
        checkpoint_validation: val_now,
        checkpoint_held: held_now,
        live_sentence: LIVE_MISS,
        live_target,
        live_predicted,
        held_chose_the_seed: false,
        candidate_committed: committed,
        omitted_over_32: corpus.omitted,
        facts_stored: 0,
    };
    std::fs::write(dir.join("maslow_v09121_experience.json"), serde_json::to_string_pretty(&report)?)?;
    println!("=== LOCAL CUE v0.9.12.1 ===");
    println!("Parameters {ROLE_PARAMS}. Representation local. Operation pointer uses the existing cue loss.");
    println!("Validation wording chooses the seed. Held-out wording does not. Scores are the restored checkpoint.");
    println!(
        "Train {} (assert {} negate {} query {}). Validation {} (assert {} negate {} query {}). Held-out {} (assert {} negate {} query {}). Omitted {}.",
        corpus.train.len(),
        report.train_assert,
        report.train_negate,
        report.train_query,
        corpus.val.len(),
        report.val_assert,
        report.val_negate,
        report.val_query,
        corpus.held.len(),
        report.held_assert,
        report.held_negate,
        report.held_query,
        corpus.omitted
    );
    for run in &runs {
        println!(
            "  seed {:08x} steps {} val {}/{} elapsed {}ms",
            run.seed, run.steps, run.val_best, corpus.val.len(), run.elapsed_ms
        );
    }
    print_fields("train", &train_now);
    print_fields("validation", &val_now);
    print_fields("held", &held_now);
    println!("Chosen seed {chosen_seed:08x} by validation complete count only. Candidate committed: {committed}.");
    println!("  {LIVE_MISS}");
    println!("  predicted {live_predicted:?} target {live_target:?}");
    println!("The v0.9.11 reader was not replaced. The v0.9.12 candidate was not replaced.");
    if !committed {
        println!("The attempt was spent and recorded. It did not receive a checkpoint. Another lesson can still run within the learning budget.");
    }
    if protocol_ok {
        println!("PASS: the local-cue protocol held. A score is not a promotion.");
        println!("The v0.9.11 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the local-cue protocol did not hold.");
        anyhow::bail!("localcue protocol")
    }
}

fn print_fields(name: &str, fields: &Fields) {
    println!(
        "  restored {name} {}/{} op {}/{} entity {}/{} context {}/{} value {}/{}",
        fields.complete, fields.total, fields.op, fields.total, fields.entity, fields.total, fields.context, fields.total, fields.value, fields.total
    );
}

fn failure_shell() -> ExtremeOutcome {
    ExtremeOutcome {
        task_type: TASK.into(),
        corpus_id: CORPUS.into(),
        strategy: STRATEGY.into(),
        success: false,
        initial_loss: None,
        final_loss: None,
        held_out_accuracy: None,
        validation_loss_before: None,
        validation_loss_after: None,
        accuracy_before: None,
        accuracy_after: None,
        improvement_per_step: None,
        validation_predictions: None,
        elapsed_ms: 0,
        inference_credits_used: 0,
        learning_steps_used: 0,
        checkpoint_id: None,
        note: None,
        train_accuracy_before: None,
        train_accuracy_after: None,
    }
}

fn train_seed(dir: &Path, corpus: &Corpus, seed: u64, step_cap: u32) -> Result<SeedRun> {
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    seed_roles(&mut model, seed)?;
    if !model.local_store || model.op_local || model.word_store || model.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("local reader was not opened");
    }
    let mut pools = [Vec::new(), Vec::new(), Vec::new()];
    for (index, sample) in corpus.train.iter().enumerate() {
        pools[op_slot(sample.op)].push(index);
    }
    if pools.iter().any(|pool| pool.is_empty()) {
        anyhow::bail!("an operation has no training sentences");
    }
    let mut cursors = [0usize; 3];
    let mut turn = 0usize;
    let mut order: Vec<usize> = (0..3).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    order.shuffle(&mut rng);
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let path = dir.join(format!("maslow_v09121_{seed:08x}.safetensors"));
    let mut steps = 0u32;
    let mut since_best = 0u32;
    let mut train_first = None;
    let mut val_first = None;
    let mut val_best = 0u32;
    let mut val_best_step = 0u32;
    let mut val_loss_first = None;
    let mut val_loss_best = None;
    let mut fault = None;
    let started = Instant::now();
    while steps < step_cap {
        let mut sentences = Vec::with_capacity(BATCH);
        let mut targets = Vec::with_capacity(BATCH);
        let mut spans = Vec::with_capacity(BATCH);
        let mut cues = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            let slot = order[turn % 3];
            turn += 1;
            let pool = &pools[slot];
            let sample = &corpus.train[pool[cursors[slot] % pool.len()]];
            cursors[slot] += 1;
            sentences.push(sample.sentence.as_str());
            targets.push(sample.target);
            spans.push(sample.spans);
            cues.push(sample.cues.clone());
        }
        let loss = match model.loss_operation(&sentences, &targets, &spans, &cues, LAMBDA) {
            Ok(loss) => loss,
            Err(error) => {
                steps += 1;
                fault = Some(error.to_string());
                break;
            }
        };
        if let Err(error) = model.backward(&loss, &mut opt) {
            steps += 1;
            fault = Some(error.to_string());
            break;
        }
        steps += 1;
        if steps % VAL_EVERY != 0 && steps != step_cap {
            continue;
        }
        let val_loss = match mean_loss(&model, &corpus.val) {
            Ok(loss) => loss,
            Err(error) => {
                fault = Some(error.to_string());
                break;
            }
        };
        let val_fields = match score(&model, &corpus.val) {
            Ok(fields) => fields,
            Err(error) => {
                fault = Some(error.to_string());
                break;
            }
        };
        if train_first.is_none() {
            train_first = score(&model, &corpus.train).ok().map(|fields| fields.complete);
        }
        if val_first.is_none() {
            val_first = Some(val_fields.complete);
            val_loss_first = Some(val_loss);
        }
        if val_fields.complete > val_best || val_loss_best.is_none() {
            val_best = val_fields.complete;
            val_best_step = steps;
            val_loss_best = Some(val_loss);
            since_best = 0;
            if let Err(error) = model.save_weights(&path) {
                fault = Some(error.to_string());
                break;
            }
        } else {
            since_best += VAL_EVERY;
        }
        if steps % 40 == 0 || steps == step_cap {
            println!(
                "  seed {seed:08x} step {steps}: val {}/{} op {}/{} best {val_best}",
                val_fields.complete, corpus.val.len(), val_fields.op, corpus.val.len()
            );
        }
        if since_best >= PATIENCE {
            break;
        }
    }
    Ok(SeedRun {
        seed,
        steps,
        val_first: val_first.unwrap_or(0),
        val_best,
        val_best_step,
        val_loss_first: val_loss_first.unwrap_or(0.0),
        val_loss_best: val_loss_best.unwrap_or(0.0),
        train_first: train_first.unwrap_or(0),
        elapsed_ms: started.elapsed().as_millis() as u64,
        path,
        fault,
    })
}

fn open_local(path: &Path) -> Result<TypedTransformer> {
    let mut model = TypedTransformer::with_local(&Device::Cpu)?;
    model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    if !model.local_store || model.op_local || model.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("restored reader is not the local configuration");
    }
    Ok(model)
}

fn score(model: &TypedTransformer, rows: &[Sample]) -> Result<Fields> {
    if rows.is_empty() {
        return Ok(empty_fields(0));
    }
    let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
    let preds = model.classify(&sentences).map_err(|error| anyhow::anyhow!("{error}"))?;
    let mut scored = empty_fields(rows.len());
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
    }
    Ok(scored)
}

fn predict_one(model: &TypedTransformer, sentence: &str) -> Result<[u32; 5]> {
    let preds = model.classify(&[sentence]).map_err(|error| anyhow::anyhow!("{error}"))?;
    preds.into_iter().next().ok_or_else(|| anyhow::anyhow!("the live sentence was not scored"))
}

fn mean_loss(model: &TypedTransformer, rows: &[Sample]) -> Result<f64> {
    if rows.is_empty() {
        return Ok(0.0);
    }
    let mut total = 0.0;
    let mut seen = 0usize;
    for chunk in rows.chunks(BATCH) {
        let sentences: Vec<&str> = chunk.iter().map(|row| row.sentence.as_str()).collect();
        let targets: Vec<[u32; 5]> = chunk.iter().map(|row| row.target).collect();
        let spans: Vec<[(usize, usize); 3]> = chunk.iter().map(|row| row.spans).collect();
        let cues: Vec<Vec<(usize, usize)>> = chunk.iter().map(|row| row.cues.clone()).collect();
        let loss = model.loss_operation(&sentences, &targets, &spans, &cues, LAMBDA).map_err(|error| anyhow::anyhow!("{error}"))?;
        total += loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))? as f64;
        seen += 1;
    }
    Ok(total / seen as f64)
}

fn empty_fields(total: usize) -> Fields {
    Fields { complete: 0, total: total as u32, op: 0, entity: 0, context: 0, value: 0 }
}

fn op_count(rows: &[Sample], op: u32) -> usize {
    rows.iter().filter(|row| row.op == op).count()
}

fn op_slot(op: u32) -> usize {
    match op {
        1 => 1,
        2 => 2,
        _ => 0,
    }
}

fn watched(dir: &Path) -> Vec<Option<Vec<u8>>> {
    WATCHED.iter().map(|name| std::fs::read(dir.join(name)).ok()).collect()
}

fn model_is_local() -> bool {
    TypedTransformer::with_local(&Device::Cpu)
        .ok()
        .map(|model| model.local_store && !model.op_local && !model.word_store && model.parameter_count() == ROLE_PARAMS)
        .unwrap_or(false)
}

fn corpus() -> Corpus {
    let entities = [Entity::Sky, Entity::Grass, Entity::Snow, Entity::Coal, Entity::Sun];
    let contexts = [Ctx::ClearDay, Ctx::Night, Ctx::Overcast, Ctx::Sunset];
    let colors = [Value::Black, Value::Green];
    let mut train = Vec::new();
    let mut val = Vec::new();
    let mut held = Vec::new();
    let mut omitted = 0usize;
    for entity in entities {
        for ctx in contexts {
            for color in colors {
                let other = if color == Value::Black { Value::Green } else { Value::Black };
                keep(&mut train, &mut omitted, appears(entity, color, ctx), Op::Assert, entity, ctx, Some(color), &["appears", "by"]);
                keep(&mut train, &mut omitted, is_sentence(ctx, entity, color), Op::Assert, entity, ctx, Some(color), &["is"]);
                keep(&mut train, &mut omitted, is_not(ctx, entity, other), Op::Negate, entity, ctx, Some(other), &["is", "not"]);
                keep(&mut train, &mut omitted, entity_not(entity, ctx, other), Op::Negate, entity, ctx, Some(other), &["not"]);
                keep(&mut val, &mut omitted, swapped_is(entity, color, ctx), Op::Assert, entity, ctx, Some(color), &["is"]);
                keep(&mut val, &mut omitted, equals(ctx, entity, color), Op::Assert, entity, ctx, Some(color), &["="]);
                keep(&mut val, &mut omitted, swapped_not(entity, other, ctx), Op::Negate, entity, ctx, Some(other), &["not"]);
                keep(&mut val, &mut omitted, no_color(other, ctx, entity), Op::Negate, entity, ctx, Some(other), &["no"]);
                keep(&mut held, &mut omitted, appears_not(entity, other, ctx), Op::Negate, entity, ctx, Some(other), &["appears", "not", "by"]);
                keep(&mut held, &mut omitted, nix(other, ctx, entity), Op::Negate, entity, ctx, Some(other), &["nix"]);
                keep(&mut held, &mut omitted, state(ctx, entity, color), Op::Assert, entity, ctx, Some(color), &["state"]);
                keep(&mut held, &mut omitted, hold(entity, ctx, color), Op::Assert, entity, ctx, Some(color), &["hold"]);
            }
            keep(&mut train, &mut omitted, what(ctx, entity), Op::Query, entity, ctx, None, &["what"]);
            keep(&mut train, &mut omitted, which(ctx, entity), Op::Query, entity, ctx, None, &["which"]);
            keep(&mut train, &mut omitted, how(ctx, entity), Op::Query, entity, ctx, None, &["how"]);
            keep(&mut train, &mut omitted, name(ctx, entity), Op::Query, entity, ctx, None, &["name"]);
            keep(&mut val, &mut omitted, color_of(ctx, entity), Op::Query, entity, ctx, None, &["color", "of"]);
            keep(&mut val, &mut omitted, ask(ctx, entity), Op::Query, entity, ctx, None, &["ask"]);
            keep(&mut val, &mut omitted, find(ctx, entity), Op::Query, entity, ctx, None, &["find"]);
            keep(&mut val, &mut omitted, show(ctx, entity), Op::Query, entity, ctx, None, &["show"]);
            keep(&mut held, &mut omitted, tell(ctx, entity), Op::Query, entity, ctx, None, &["tell"]);
            keep(&mut held, &mut omitted, probe(ctx, entity), Op::Query, entity, ctx, None, &["probe"]);
            keep(&mut held, &mut omitted, seek(ctx, entity), Op::Query, entity, ctx, None, &["seek"]);
            keep(&mut held, &mut omitted, scan(ctx, entity), Op::Query, entity, ctx, None, &["scan"]);
        }
    }
    Corpus { train, val, held, omitted }
}

fn keep(bucket: &mut Vec<Sample>, omitted: &mut usize, sentence: String, op: Op, entity: Entity, ctx: Ctx, value: Option<Value>, cue_words: &[&str]) {
    if sentence.len() > 32 {
        *omitted += 1;
        return;
    }
    let target = label_ids(Ir { op, entity, ctx, value });
    let third = value.map(color_word);
    let spans = [
        word_span(&sentence, entity_word(entity)),
        word_span(&sentence, when_word(ctx)),
        match third {
            Some(word) => word_span(&sentence, word),
            None => (0, 0),
        },
    ];
    let cues = cue_words.iter().filter_map(|word| {
        let span = word_span(&sentence, word);
        if span.1 > span.0 { Some(span) } else { None }
    }).collect();
    bucket.push(Sample { sentence, target, spans, cues, op: target[0] });
}

fn corpus_holds(corpus: &Corpus) -> bool {
    let mut seen = BTreeSet::new();
    let rows = corpus.train.iter().chain(&corpus.val).chain(&corpus.held);
    let unique = rows.clone().all(|row| seen.insert(row.sentence.clone()));
    let covered = [&corpus.train, &corpus.val, &corpus.held].iter().all(|split| {
        let ops = split.iter().map(|row| row.op).collect::<BTreeSet<_>>();
        ops.contains(&0) && ops.contains(&1) && ops.contains(&2) && split.iter().all(row_holds)
    });
    unique
        && covered
        && corpus.omitted == 4
        && corpus.held.iter().any(|row| row.sentence == LIVE_MISS)
        && corpus.train.iter().chain(&corpus.val).all(|row| row.sentence != LIVE_MISS)
        && !structural(LIVE_MISS)
}

fn row_holds(row: &Sample) -> bool {
    let words = word_spans(&row.sentence);
    row.sentence.len() <= 32
        && !row.cues.is_empty()
        && row.cues.iter().all(|span| words.contains(span))
        && words.contains(&row.spans[0])
        && words.contains(&row.spans[1])
        && (row.op == 1 || words.contains(&row.spans[2]))
}

fn structural(sentence: &str) -> bool {
    bind(sentence).is_ok() || ordinary(sentence).is_some() || super::rust_parse(sentence).is_some()
}

fn word_spans(sentence: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut offset = 0usize;
    for token in sentence.split_whitespace() {
        let start = sentence[offset..].find(token).map(|found| offset + found).unwrap_or(offset);
        spans.push((start, start + token.len()));
        offset = start + token.len();
    }
    spans
}

fn word_span(sentence: &str, word: &str) -> (usize, usize) {
    if word.is_empty() {
        return (0, 0);
    }
    let bytes = sentence.as_bytes();
    let mut from = 0usize;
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

fn appears(entity: Entity, value: Value, ctx: Ctx) -> String {
    format!("{} appears {} by {}", entity_word(entity), color_word(value), when_word(ctx))
}

fn is_sentence(ctx: Ctx, entity: Entity, value: Value) -> String {
    format!("{} {} is {}", when_word(ctx), entity_word(entity), color_word(value))
}

fn is_not(ctx: Ctx, entity: Entity, denied: Value) -> String {
    format!("{} {} is not {}", when_word(ctx), entity_word(entity), color_word(denied))
}

fn entity_not(entity: Entity, ctx: Ctx, denied: Value) -> String {
    format!("{} {} not {}", entity_word(entity), when_word(ctx), color_word(denied))
}

fn what(ctx: Ctx, entity: Entity) -> String {
    format!("what {} {}", when_word(ctx), entity_word(entity))
}

fn which(ctx: Ctx, entity: Entity) -> String {
    format!("which {} {}", when_word(ctx), entity_word(entity))
}

fn how(ctx: Ctx, entity: Entity) -> String {
    format!("how {} {}", when_word(ctx), entity_word(entity))
}

fn name(ctx: Ctx, entity: Entity) -> String {
    format!("name {} {}", when_word(ctx), entity_word(entity))
}

fn swapped_is(entity: Entity, value: Value, ctx: Ctx) -> String {
    format!("{} is {} {}", entity_word(entity), color_word(value), when_word(ctx))
}

fn equals(ctx: Ctx, entity: Entity, value: Value) -> String {
    format!("{} {} = {}", when_word(ctx), entity_word(entity), color_word(value))
}

fn swapped_not(entity: Entity, denied: Value, ctx: Ctx) -> String {
    format!("{} not {} {}", entity_word(entity), color_word(denied), when_word(ctx))
}

fn no_color(denied: Value, ctx: Ctx, entity: Entity) -> String {
    format!("no {} {} {}", color_word(denied), when_word(ctx), entity_word(entity))
}

fn color_of(ctx: Ctx, entity: Entity) -> String {
    format!("color of {} {}", when_word(ctx), entity_word(entity))
}

fn ask(ctx: Ctx, entity: Entity) -> String {
    format!("ask {} {}", when_word(ctx), entity_word(entity))
}

fn find(ctx: Ctx, entity: Entity) -> String {
    format!("find {} {}", when_word(ctx), entity_word(entity))
}

fn show(ctx: Ctx, entity: Entity) -> String {
    format!("show {} {}", when_word(ctx), entity_word(entity))
}

fn appears_not(entity: Entity, denied: Value, ctx: Ctx) -> String {
    format!("{} appears not {} by {}", entity_word(entity), color_word(denied), when_word(ctx))
}

fn nix(denied: Value, ctx: Ctx, entity: Entity) -> String {
    format!("nix {} {} {}", color_word(denied), when_word(ctx), entity_word(entity))
}

fn state(ctx: Ctx, entity: Entity, value: Value) -> String {
    format!("state {} {} {}", when_word(ctx), entity_word(entity), color_word(value))
}

fn hold(entity: Entity, ctx: Ctx, value: Value) -> String {
    format!("hold {} {} {}", entity_word(entity), when_word(ctx), color_word(value))
}

fn tell(ctx: Ctx, entity: Entity) -> String {
    format!("tell {} {}", when_word(ctx), entity_word(entity))
}

fn probe(ctx: Ctx, entity: Entity) -> String {
    format!("probe {} {}", when_word(ctx), entity_word(entity))
}

fn seek(ctx: Ctx, entity: Entity) -> String {
    format!("seek {} {}", when_word(ctx), entity_word(entity))
}

fn scan(ctx: Ctx, entity: Entity) -> String {
    format!("scan {} {}", when_word(ctx), entity_word(entity))
}

fn entity_word(entity: Entity) -> &'static str {
    match entity {
        Entity::Sky => "sky",
        Entity::Grass => "grass",
        Entity::Snow => "snow",
        Entity::Coal => "coal",
        Entity::Sun => "sun",
    }
}

fn when_word(ctx: Ctx) -> &'static str {
    match ctx {
        Ctx::ClearDay => "day",
        Ctx::Night => "night",
        Ctx::Overcast => "clouds",
        Ctx::Sunset => "sunset",
    }
}

fn color_word(value: Value) -> &'static str {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_local_reader_keeps_the_parameter_count() {
        let local = TypedTransformer::with_local(&Device::Cpu).unwrap();
        let roles = TypedTransformer::with_roles(&Device::Cpu).unwrap();
        assert_eq!(local.parameter_count(), ROLE_PARAMS);
        assert_eq!(roles.parameter_count(), ROLE_PARAMS);
        assert!(local.local_store);
        assert!(!local.op_local);
        assert!(!local.word_store);
        assert!(!roles.local_store);
    }

    #[test]
    fn the_splits_cover_three_operations_and_keep_the_live_negation_out() {
        let corpus = corpus();
        assert!(corpus_holds(&corpus));
        assert!(model_is_local());
        let sun = corpus.train.iter().find(|row| row.sentence == "sunset sun is black").unwrap();
        assert_eq!(&sun.sentence[sun.spans[0].0..sun.spans[0].1], "sun");
        assert_eq!(&sun.sentence[sun.spans[1].0..sun.spans[1].1], "sunset");
        assert!(sun.cues.iter().any(|span| &sun.sentence[span.0..span.1] == "is"));
        let live = corpus.held.iter().find(|row| row.sentence == LIVE_MISS).unwrap();
        assert_eq!(live.op, 2);
        assert!(live.cues.iter().any(|span| &live.sentence[span.0..span.1] == "not"));
        assert!(corpus.held.iter().any(|row| row.sentence.starts_with("state ")));
        assert!(corpus.train.iter().all(|row| !row.sentence.starts_with("state ") && !row.sentence.contains("appears not")));
        assert_eq!(op_count(&corpus.train, 0), op_count(&corpus.train, 1));
        assert_eq!(op_count(&corpus.train, 0), op_count(&corpus.train, 2));
    }

    #[test]
    fn a_one_step_run_does_not_replace_either_reader() {
        let dir = std::env::temp_dir().join(format!("maslow_v09121_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(PRIOR), b"prior reader").unwrap();
        std::fs::write(dir.join(BREADTH), b"breadth candidate").unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), b"{\"facts\":{}}").unwrap();
        std::fs::write(dir.join(CHECKPOINT), b"not yet a local reader").unwrap();
        run_capped(&dir, 1, &[SEEDS[0]]).unwrap();
        assert_eq!(std::fs::read(dir.join(PRIOR)).unwrap(), b"prior reader");
        assert_eq!(std::fs::read(dir.join(BREADTH)).unwrap(), b"breadth candidate");
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), b"{\"facts\":{}}");
        assert_eq!(std::fs::read(dir.join(CHECKPOINT)).unwrap(), b"not yet a local reader");
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v09121_experience.json")).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["representation"], "local");
        assert_eq!(saved["op_local"], false);
        assert_eq!(saved["parameters"], ROLE_PARAMS);
        assert_eq!(saved["replaced_prior"], false);
        assert_eq!(saved["replaced_breadth"], false);
        assert_eq!(saved["candidate_committed"], false);
        assert_eq!(saved["held_chose_the_seed"], false);
        assert_eq!(saved["facts_stored"], 0);
        assert!(saved["checkpoint_train"]["complete"].as_u64().is_some());
        assert!(saved["checkpoint_validation"]["op"].as_u64().is_some());
        assert!(saved["checkpoint_held"]["value"].as_u64().is_some());
        assert_eq!(saved["live_sentence"], LIVE_MISS);
        assert_eq!(saved["live_target"].as_array().unwrap().len(), 5);
        assert_eq!(saved["live_predicted"].as_array().unwrap().len(), 5);
        let gate: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(dir.join(GATE_FILE)).unwrap()).unwrap();
        assert_eq!(gate[0]["success"], false);
        assert!(gate[0]["checkpoint_id"].is_null());
        assert_eq!(gate[0]["learning_steps_used"], 1);
        assert!(gate[0]["train_accuracy_after"].as_f64().is_some());
        assert!(gate[0]["accuracy_before"].is_null() || gate[0]["accuracy_before"].as_f64().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
