//! v0.9.12 broader role reader.
//! Same 70,235 parameters. Assertions, negations, and questions are trained.
//! Validation wording chooses the checkpoint. Held-out wording does not.
//! The v0.9.11 reader stays in service.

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
const CORPUS: &str = "reader_v0912";
const STRATEGY: &str = "roles-0.50-breadth";
const PRIOR: &str = "maslow_v0911_reader.safetensors";
const CHECKPOINT: &str = "maslow_v0912_reader.safetensors";
const GATE_FILE: &str = "maslow_v0912_gate.json";
const LIVE_MISS: &str = "coal appears not black by sunset";

#[derive(Clone)]
struct Sample {
    sentence: String,
    target: [u32; 5],
    spans: [(usize, usize); 3],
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
    train_first: u32,
    train_best: u32,
    val_first: u32,
    val_best: u32,
    val_loss_first: f64,
    val_loss_best: f64,
    elapsed_ms: u64,
    path: PathBuf,
    fault: Option<String>,
}

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    parameters: usize,
    replaced_prior: bool,
    train: usize,
    val: usize,
    held: usize,
    chosen_seed: u64,
    train_accuracy_before: f64,
    train_accuracy_after: f64,
    validation_accuracy_before: f64,
    validation_accuracy_after: f64,
    held_out_accuracy: f64,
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
    let prior = dir.join(PRIOR);
    let facts = dir.join("maslow_v095_facts.json");
    let prior_before = std::fs::read(&prior).ok();
    let facts_before = std::fs::read(&facts).ok();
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
        anyhow::bail!(
            "{}",
            training_fault.unwrap_or_else(|| "the reader did not start".into())
        );
    }
    let chosen_index = (0..runs.len())
        .max_by_key(|index| (runs[*index].val_best, std::cmp::Reverse(runs[*index].seed)))
        .unwrap_or(0);
    let chosen_path = runs[chosen_index].path.clone();
    let chosen_seed = runs[chosen_index].seed;
    let chosen_steps_view = runs[chosen_index].steps;
    let train_first = runs[chosen_index].train_first;
    let train_best = runs[chosen_index].train_best;
    let val_first = runs[chosen_index].val_first;
    let val_best = runs[chosen_index].val_best;
    let val_loss_first = runs[chosen_index].val_loss_first;
    let val_loss_best = runs[chosen_index].val_loss_best;
    let (held_complete, val_now, load_fault) = score_saved(&chosen_path, &corpus);
    let fault = training_fault.or(load_fault);
    let held_accuracy = rate(held_complete, corpus.held.len());
    let steps_used: u64 = runs.iter().map(|run| run.steps as u64).sum();
    let improved = fault.is_none() && val_best > val_first && chosen_path.is_file() && val_now == val_best;
    let note = match &fault {
        Some(reason) => format!("{reason}; val {val_best}/{} held {held_complete}/{}", corpus.val.len(), corpus.held.len()),
        None => format!("val {val_best}/{} held {held_complete}/{}", corpus.val.len(), corpus.held.len()),
    };
    let outcome = ExtremeOutcome {
        task_type: TASK.into(),
        corpus_id: CORPUS.into(),
        strategy: STRATEGY.into(),
        success: improved,
        initial_loss: None,
        final_loss: None,
        held_out_accuracy: Some(held_accuracy),
        validation_loss_before: Some(val_loss_first),
        validation_loss_after: Some(val_loss_best),
        accuracy_before: Some(rate(val_first, corpus.val.len())),
        accuracy_after: Some(rate(val_best, corpus.val.len())),
        improvement_per_step: if chosen_steps_view == 0 {
            None
        } else {
            Some((val_loss_first - val_loss_best) / chosen_steps_view as f64)
        },
        validation_predictions: Some(corpus.val.len() as u64),
        elapsed_ms: started.elapsed().as_millis() as u64,
        inference_credits_used: 0,
        learning_steps_used: steps_used,
        checkpoint_id: None,
        note: Some(note),
        train_accuracy_before: Some(rate(train_first, corpus.train.len())),
        train_accuracy_after: Some(rate(train_best, corpus.train.len())),
    };
    let attempt_path = dir.join("maslow_v0912_reader.attempt.safetensors");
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
                failed.train_accuracy_before = Some(rate(train_first, corpus.train.len()));
                failed.train_accuracy_after = Some(rate(train_best, corpus.train.len()));
                failed.accuracy_before = Some(rate(val_first, corpus.val.len()));
                failed.accuracy_after = Some(rate(val_best, corpus.val.len()));
                failed.validation_loss_before = Some(val_loss_first);
                failed.validation_loss_after = Some(val_loss_best);
                failed.held_out_accuracy = Some(held_accuracy);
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
    let prior_after = std::fs::read(&prior).ok();
    let facts_after = std::fs::read(&facts).ok();
    let protocol_ok = corpus_holds(&corpus)
        && model_size_holds()
        && prior_before == prior_after
        && facts_before == facts_after
        && val_now == val_best
        && !dir.join("maslow_v0912_facts.json").exists();
    let report = Report {
        protocol_ok,
        parameters: ROLE_PARAMS,
        replaced_prior: prior_before != prior_after,
        train: corpus.train.len(),
        val: corpus.val.len(),
        held: corpus.held.len(),
        chosen_seed,
        train_accuracy_before: rate(train_first, corpus.train.len()),
        train_accuracy_after: rate(train_best, corpus.train.len()),
        validation_accuracy_before: rate(val_first, corpus.val.len()),
        validation_accuracy_after: rate(val_best, corpus.val.len()),
        held_out_accuracy: held_accuracy,
        held_chose_the_seed: false,
        candidate_committed: committed,
        omitted_over_32: corpus.omitted,
        facts_stored: 0,
    };
    std::fs::write(dir.join("maslow_v0912_experience.json"), serde_json::to_string_pretty(&report)?)?;
    println!("=== BREADTH v0.9.12 ===");
    println!("Parameters {ROLE_PARAMS}. Validation wording chooses the seed. Held-out wording does not.");
    println!(
        "Train {}. Validation {}. Held-out {}. Omitted {} sentences longer than 32 bytes.",
        corpus.train.len(),
        corpus.val.len(),
        corpus.held.len(),
        corpus.omitted
    );
    for run in &runs {
        println!(
            "  seed {:08x} steps {} train {}/{} val {}/{} elapsed {}ms",
            run.seed, run.steps, run.train_best, corpus.train.len(), run.val_best, corpus.val.len(), run.elapsed_ms
        );
    }
    println!(
        "Chosen seed {:08x} by validation only. Held-out {}/{}. Candidate committed: {committed}. The v0.9.11 reader was not replaced.",
        chosen_seed, held_complete, corpus.held.len()
    );
    if !committed {
        println!("The attempt was spent and recorded. It did not receive a checkpoint. Another lesson can still run within the learning budget.");
    }
    if protocol_ok {
        println!("PASS: the breadth protocol held. A score is not a promotion.");
        println!("The v0.9.11 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the breadth protocol did not hold.");
        anyhow::bail!("breadth protocol")
    }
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

fn score_saved(path: &Path, corpus: &Corpus) -> (u32, u32, Option<String>) {
    if !path.is_file() {
        return (0, 0, Some("the chosen seed did not save weights".into()));
    }
    let model = match open_best(path) {
        Ok(model) => model,
        Err(error) => return (0, 0, Some(error.to_string())),
    };
    match (count(&model, &corpus.held), count(&model, &corpus.val)) {
        (Ok(held), Ok(val)) => (held, val, None),
        (Err(error), _) | (_, Err(error)) => (0, 0, Some(error.to_string())),
    }
}

fn train_seed(dir: &Path, corpus: &Corpus, seed: u64, step_cap: u32) -> Result<SeedRun> {
    let mut model = TypedTransformer::with_roles(&Device::Cpu)?;
    seed_roles(&mut model, seed)?;
    if model.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("reader parameter count changed");
    }
    let mut pools = [Vec::new(), Vec::new(), Vec::new()];
    for (index, sample) in corpus.train.iter().enumerate() {
        pools[op_slot(sample.op)].push(index);
    }
    let mut cursors = [0usize; 3];
    let mut turn = 0usize;
    let mut order: Vec<usize> = (0..3).collect();
    let mut rng = StdRng::seed_from_u64(seed);
    order.shuffle(&mut rng);
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let path = dir.join(format!("maslow_v0912_{seed:08x}.safetensors"));
    let mut steps = 0u32;
    let mut since_best = 0u32;
    let mut train_first = None;
    let mut train_best = 0u32;
    let mut val_first = None;
    let mut val_best = 0u32;
    let mut val_loss_first = None;
    let mut val_loss_best = None;
    let mut fault = None;
    let started = Instant::now();
    while steps < step_cap && fault.is_none() {
        if pools.iter().any(|pool| pool.is_empty()) {
            fault = Some("a training operation has no sentences".into());
            break;
        }
        let mut sentences = Vec::with_capacity(BATCH);
        let mut targets = Vec::with_capacity(BATCH);
        let mut spans = Vec::with_capacity(BATCH);
        for _ in 0..BATCH {
            let slot = order[turn % 3];
            turn += 1;
            let pool = &pools[slot];
            let sample = &corpus.train[pool[cursors[slot] % pool.len()]];
            cursors[slot] += 1;
            sentences.push(sample.sentence.as_str());
            targets.push(sample.target);
            spans.push(sample.spans);
        }
        let loss = match model.loss_pointed(&sentences, &targets, &spans, LAMBDA) {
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
        let train_complete = match count(&model, &corpus.train) {
            Ok(complete) => complete,
            Err(error) => {
                fault = Some(error.to_string());
                break;
            }
        };
        let val_complete = match count(&model, &corpus.val) {
            Ok(complete) => complete,
            Err(error) => {
                fault = Some(error.to_string());
                break;
            }
        };
        let val_loss = match mean_loss(&model, &corpus.val) {
            Ok(loss) => loss,
            Err(error) => {
                fault = Some(error.to_string());
                break;
            }
        };
        if train_first.is_none() {
            train_first = Some(train_complete);
        }
        if val_first.is_none() {
            val_first = Some(val_complete);
            val_loss_first = Some(val_loss);
        }
        if train_complete > train_best {
            train_best = train_complete;
        }
        if val_complete > val_best || val_loss_best.is_none() {
            val_best = val_complete;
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
                "  seed {seed:08x} step {steps}: train {train_complete}/{} val {val_complete}/{} best {val_best}",
                corpus.train.len(),
                corpus.val.len()
            );
        }
        if since_best >= PATIENCE {
            break;
        }
    }
    Ok(SeedRun {
        seed,
        steps,
        train_first: train_first.unwrap_or(0),
        train_best,
        val_first: val_first.unwrap_or(0),
        val_best,
        val_loss_first: val_loss_first.unwrap_or(0.0),
        val_loss_best: val_loss_best.unwrap_or(0.0),
        elapsed_ms: started.elapsed().as_millis() as u64,
        path,
        fault,
    })
}

fn count(model: &TypedTransformer, rows: &[Sample]) -> Result<u32> {
    if rows.is_empty() {
        return Ok(0);
    }
    let sentences: Vec<&str> = rows.iter().map(|row| row.sentence.as_str()).collect();
    let preds = model.classify(&sentences).map_err(|error| anyhow::anyhow!("{error}"))?;
    Ok(rows.iter().zip(preds).filter(|(row, pred)| row.target == *pred).count() as u32)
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
        let loss = model.loss_pointed(&sentences, &targets, &spans, LAMBDA).map_err(|error| anyhow::anyhow!("{error}"))?;
        total += loss.to_scalar::<f32>().map_err(|error| anyhow::anyhow!("{error}"))? as f64;
        seen += 1;
    }
    Ok(total / seen as f64)
}

fn open_best(path: &Path) -> Result<TypedTransformer> {
    let mut model = TypedTransformer::with_roles(&Device::Cpu)?;
    model.load_weights(path).map_err(|error| anyhow::anyhow!("{error}"))?;
    if model.parameter_count() != ROLE_PARAMS {
        anyhow::bail!("reader parameter count changed");
    }
    Ok(model)
}

fn rate(complete: u32, total: usize) -> f64 {
    if total == 0 { 0.0 } else { complete as f64 / total as f64 }
}

fn op_slot(op: u32) -> usize {
    match op { 1 => 1, 2 => 2, _ => 0 }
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
                keep(&mut train, &mut omitted, sample(appears(entity, color, ctx), Op::Assert, entity, ctx, Some(color)));
                keep(&mut train, &mut omitted, sample(is_sentence(ctx, entity, color), Op::Assert, entity, ctx, Some(color)));
                keep(&mut train, &mut omitted, sample(is_not(ctx, entity, other), Op::Negate, entity, ctx, Some(other)));
                keep(&mut val, &mut omitted, sample(swapped_is(entity, color, ctx), Op::Assert, entity, ctx, Some(color)));
                keep(&mut val, &mut omitted, sample(swapped_not(entity, other, ctx), Op::Negate, entity, ctx, Some(other)));
                keep(&mut held, &mut omitted, sample(appears_not(entity, other, ctx), Op::Negate, entity, ctx, Some(other)));
            }
            keep(&mut train, &mut omitted, sample(what(ctx, entity), Op::Query, entity, ctx, None));
            keep(&mut val, &mut omitted, sample(color_of(ctx, entity), Op::Query, entity, ctx, None));
            keep(&mut held, &mut omitted, sample(tell(ctx, entity), Op::Query, entity, ctx, None));
        }
    }
    Corpus { train, val, held, omitted }
}

fn keep(bucket: &mut Vec<Sample>, omitted: &mut usize, row: Sample) {
    if row.sentence.len() > 32 {
        *omitted += 1;
        return;
    }
    bucket.push(row);
}

fn corpus_holds(corpus: &Corpus) -> bool {
    let mut seen = BTreeSet::new();
    let rows = corpus.train.iter().chain(&corpus.val).chain(&corpus.held);
    let unique = rows.clone().all(|row| seen.insert(row.sentence.clone()));
    let ops = corpus.train.iter().map(|row| row.op).collect::<BTreeSet<_>>();
    unique
        && ops.contains(&0)
        && ops.contains(&1)
        && ops.contains(&2)
        && corpus.held.iter().any(|row| row.sentence == LIVE_MISS)
        && corpus.train.iter().chain(&corpus.val).all(|row| row.sentence != LIVE_MISS)
        && !structural(LIVE_MISS)
        && corpus.train.iter().chain(&corpus.val).chain(&corpus.held).all(|row| row.sentence.len() <= 32 && whole_word_spans(row))
        && corpus.omitted == 4
}

fn whole_word_spans(row: &Sample) -> bool {
    let words = word_spans(&row.sentence);
    row.spans.iter().all(|span| *span == (0, 0) || words.contains(span))
}

fn word_spans(sentence: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut offset = 0usize;
    for token in sentence.split_whitespace() {
        spans.push((offset, offset + token.len()));
        offset += token.len() + 1;
    }
    spans
}

fn model_size_holds() -> bool {
    TypedTransformer::with_roles(&Device::Cpu).ok().map(|model| model.parameter_count() == ROLE_PARAMS).unwrap_or(false)
}

fn structural(sentence: &str) -> bool {
    bind(sentence).is_ok() || ordinary(sentence).is_some() || super::rust_parse(sentence).is_some()
}

fn sample(sentence: String, op: Op, entity: Entity, ctx: Ctx, value: Option<Value>) -> Sample {
    let target = label_ids(Ir { op, entity, ctx, value });
    let spans = [
        span(&sentence, entity_word(entity)),
        span(&sentence, when_word(ctx)),
        match value {
            Some(color) => span(&sentence, color_word(color)),
            None => (0, 0),
        },
    ];
    Sample { sentence, target, spans, op: target[0] }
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

fn what(ctx: Ctx, entity: Entity) -> String {
    format!("what {} {}", when_word(ctx), entity_word(entity))
}

fn swapped_is(entity: Entity, value: Value, ctx: Ctx) -> String {
    format!("{} is {} {}", entity_word(entity), color_word(value), when_word(ctx))
}

fn swapped_not(entity: Entity, denied: Value, ctx: Ctx) -> String {
    format!("{} not {} {}", entity_word(entity), color_word(denied), when_word(ctx))
}

fn color_of(ctx: Ctx, entity: Entity) -> String {
    format!("color of {} {}", when_word(ctx), entity_word(entity))
}

fn appears_not(entity: Entity, denied: Value, ctx: Ctx) -> String {
    format!("{} appears not {} by {}", entity_word(entity), color_word(denied), when_word(ctx))
}

fn tell(ctx: Ctx, entity: Entity) -> String {
    format!("tell {} {}", when_word(ctx), entity_word(entity))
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

fn span(sentence: &str, word: &str) -> (usize, usize) {
    let mut offset = 0usize;
    for token in sentence.split_whitespace() {
        if token == word {
            return (offset, offset + word.len());
        }
        offset += token.len() + 1;
    }
    (0, 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_splits_keep_the_live_negation_out_of_training() {
        let corpus = corpus();
        assert!(corpus_holds(&corpus));
        assert!(corpus.train.len() > corpus.val.len() / 2);
        assert_eq!(corpus.omitted, 4);
        assert!(corpus.held.iter().all(|row| row.sentence != "grass appears not black by sunset"));
        let sun = corpus.train.iter().find(|row| row.sentence == "sunset sun is black").unwrap();
        assert_eq!(&sun.sentence[sun.spans[0].0..sun.spans[0].1], "sun");
        assert_eq!(&sun.sentence[sun.spans[1].0..sun.spans[1].1], "sunset");
        assert_eq!(&sun.sentence[sun.spans[2].0..sun.spans[2].1], "black");
        let question = corpus.train.iter().find(|row| row.sentence == "what sunset coal").unwrap();
        assert_eq!(question.spans[2], (0, 0));
        assert!(model_size_holds());
    }

    #[test]
    fn a_one_step_run_does_not_replace_the_prior_reader() {
        let dir = std::env::temp_dir().join(format!("maslow_v0912_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join(PRIOR), b"prior reader").unwrap();
        std::fs::write(dir.join(CHECKPOINT), b"committed candidate").unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), b"{\"facts\":{}}").unwrap();
        run_capped(&dir, 1, &[SEEDS[0]]).unwrap();
        assert_eq!(std::fs::read(dir.join(PRIOR)).unwrap(), b"prior reader");
        assert_eq!(std::fs::read(dir.join(CHECKPOINT)).unwrap(), b"committed candidate");
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), b"{\"facts\":{}}");
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join("maslow_v0912_experience.json")).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["replaced_prior"], false);
        assert_eq!(saved["candidate_committed"], false);
        assert_eq!(saved["parameters"], ROLE_PARAMS);
        assert_eq!(saved["held_chose_the_seed"], false);
        assert_eq!(saved["facts_stored"], 0);
        assert_eq!(saved["omitted_over_32"], 4);
        assert!(saved["train_accuracy_after"].as_f64().is_some());
        assert!(saved["validation_accuracy_after"].as_f64().is_some());
        let gate: Vec<serde_json::Value> = serde_json::from_str(&std::fs::read_to_string(dir.join(GATE_FILE)).unwrap()).unwrap();
        assert_eq!(gate[0]["success"], false);
        assert!(gate[0]["checkpoint_id"].is_null());
        assert_eq!(gate[0]["learning_steps_used"], 1);
        assert!(gate[0]["accuracy_before"].as_f64().is_some());
        assert!(gate[0]["train_accuracy_before"].as_f64().is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
