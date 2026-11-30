//! v0.9.2 convergence diagnostic.
//! Spend the full step budget. Keep the best training-fit snapshot
//! apart from the best validation snapshot. Do not change the architecture.

use super::{
    byte_validation, ids_from_parsed, label_ids, same_backbone, take_indices, training_pair, typed_validation, FieldScore, TinyTransformer, TypedTransformer, BACKBONE, CORPUS_ID, EARLY_STOP, IR_LEN, LEARNING_RATE, STEP_CAP, TRAIN_COUNT, TRAINING, TYPED_PARAMS,
};
use anyhow::Result;
use candle_core::{Device, IndexOp, Tensor, D};
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use serde::Serialize;
use std::path::{Path, PathBuf};
use std::time::Instant;

const CONVERGE_SEEDS: [u64; 4] = [0x0091_0001, 0x0091_0002, 0x0091_0003, 0x0091_0004];

#[derive(Clone, Debug, Serialize)]
pub struct FitPoint {
    pub step: u32,
    pub train_complete: u32,
    pub train_op: u32,
    pub train_entity: u32,
    pub train_relation: u32,
    pub train_context: u32,
    pub train_value: u32,
    pub validation_loss: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct SentenceDump {
    pub sentence: String,
    pub expect: Vec<String>,
    pub predicted: Vec<String>,
    pub wrong: Vec<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct CheckpointDump {
    pub kind: String,
    pub step: u32,
    pub train_complete: u32,
    pub validation_loss: f64,
    pub sentences: Vec<SentenceDump>,
}

#[derive(Clone, Debug, Serialize)]
pub struct SeedReport {
    pub seed: u64,
    pub backbone_copied: bool,
    pub byte_parameters: usize,
    pub typed_parameters: usize,
    pub steps: u32,
    pub elapsed_secs: f64,
    pub peak_rss_bytes: u64,
    pub byte_curve: Vec<FitPoint>,
    pub typed_curve: Vec<FitPoint>,
    pub byte_train: CheckpointDump,
    pub byte_val: CheckpointDump,
    pub typed_train: CheckpointDump,
    pub typed_val: CheckpointDump,
    pub byte_reached: bool,
    pub typed_reached: bool,
}

#[derive(Clone, Debug, Serialize)]
pub struct ConvergeReport {
    pub protocol_ok: bool,
    pub corpus_id: String,
    pub step_cap: u32,
    pub seeds: Vec<SeedReport>,
    pub interpretation: String,
    pub typed_reached: bool,
    pub byte_reached: bool,
    pub validation_queries: Vec<String>,
}

pub fn run(dir: &Path) -> Result<ConvergeReport> {
    run_capped(dir, STEP_CAP, &CONVERGE_SEEDS)
}

fn run_capped(dir: &Path, step_cap: u32, seeds: &[u64]) -> Result<ConvergeReport> {
    let language_path = dir.join("maslow_language.safetensors");
    let before_checkpoint = super::super::file_len(&language_path);
    let mut seed_reports = Vec::new();
    for seed in seeds {
        seed_reports.push(run_one_seed(dir, step_cap, *seed)?);
    }
    let typed_reached = seed_reports.iter().any(|seed| seed.typed_reached);
    let byte_reached = seed_reports.iter().any(|seed| seed.byte_reached);
    let after_checkpoint = super::super::file_len(&language_path);
    let steps_ok = seed_reports.iter().all(|seed| seed.steps == step_cap && seed.byte_curve.len() == step_cap as usize && seed.typed_curve.len() == step_cap as usize);
    let params_ok = seed_reports.iter().all(|seed| seed.byte_parameters == 84_800 && seed.typed_parameters == TYPED_PARAMS && seed.backbone_copied);
    let dumps_ok = seed_reports.iter().all(|seed| {
        seed.byte_train.sentences.len() == TRAIN_COUNT
            && seed.byte_val.sentences.len() == TRAIN_COUNT
            && seed.typed_train.sentences.len() == TRAIN_COUNT
            && seed.typed_val.sentences.len() == TRAIN_COUNT
            && seed.byte_train.train_complete == curve_best(&seed.byte_curve).train_complete
            && seed.typed_train.train_complete == curve_best(&seed.typed_curve).train_complete
            && seed.byte_val.train_complete == curve_best_val(&seed.byte_curve).train_complete
            && seed.typed_val.train_complete == curve_best_val(&seed.typed_curve).train_complete
    });
    let files_ok = seeds.iter().all(|seed| {
        train_path(dir, *seed, "byte").is_file() && val_path(dir, *seed, "byte").is_file() && train_path(dir, *seed, "typed").is_file() && val_path(dir, *seed, "typed").is_file()
    });
    let report = ConvergeReport {
        protocol_ok: !seeds.is_empty() && before_checkpoint == after_checkpoint && steps_ok && params_ok && dumps_ok && files_ok,
        corpus_id: CORPUS_ID.into(),
        step_cap,
        seeds: seed_reports,
        interpretation: interpret(typed_reached, byte_reached).to_string(),
        typed_reached,
        byte_reached,
        validation_queries: EARLY_STOP.iter().map(|item| item.sentence.to_string()).collect(),
    };
    std::fs::write(dir.join("maslow_v092_experience.json"), serde_json::to_string_pretty(&report)?)?;
    print_report(&report);
    Ok(report)
}

fn run_one_seed(dir: &Path, step_cap: u32, seed: u64) -> Result<SeedReport> {
    let mut byte = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu)?;
    let mut typed = TypedTransformer::new(&Device::Cpu)?;
    seed_pair(&mut byte, &mut typed, seed)?;
    let backbone_copied = same_backbone(&byte, &typed)?;
    let byte_parameters = byte.parameter_count();
    let typed_parameters = typed.parameter_count();
    let started = Instant::now();
    let mut peak = super::super::rss_bytes();
    let byte_curve = train_byte_fixed(&mut byte, &train_path(dir, seed, "byte"), &val_path(dir, seed, "byte"), step_cap, &mut peak)?;
    let typed_curve = train_typed_fixed(&mut typed, &train_path(dir, seed, "typed"), &val_path(dir, seed, "typed"), step_cap, &mut peak)?;
    let byte_train_point = curve_best(&byte_curve);
    let typed_train_point = curve_best(&typed_curve);
    let byte_val_point = curve_best_val(&byte_curve);
    let typed_val_point = curve_best_val(&typed_curve);
    byte.load_weights(&train_path(dir, seed, "byte"))?;
    let byte_train = dump_byte(&byte, "train", &byte_train_point)?;
    byte.load_weights(&val_path(dir, seed, "byte"))?;
    let byte_val = dump_byte(&byte, "validation", &byte_val_point)?;
    typed.load_weights(&train_path(dir, seed, "typed"))?;
    let typed_train = dump_typed(&typed, "train", &typed_train_point)?;
    typed.load_weights(&val_path(dir, seed, "typed"))?;
    let typed_val = dump_typed(&typed, "validation", &typed_val_point)?;
    Ok(SeedReport {
        seed,
        backbone_copied,
        byte_parameters,
        typed_parameters,
        steps: step_cap,
        elapsed_secs: started.elapsed().as_secs_f64(),
        peak_rss_bytes: peak.max(super::super::rss_bytes()),
        byte_curve,
        typed_curve,
        byte_train,
        byte_val,
        typed_train,
        typed_val,
        byte_reached: byte_train_point.train_complete == TRAIN_COUNT as u32,
        typed_reached: typed_train_point.train_complete == TRAIN_COUNT as u32,
    })
}

fn train_byte_fixed(model: &mut TinyTransformer, train_file: &Path, val_file: &Path, step_cap: u32, peak: &mut u64) -> Result<Vec<FitPoint>> {
    let mut order: Vec<usize> = (0..TRAINING.len()).collect();
    let mut rng = StdRng::seed_from_u64(super::super::SHUFFLE_SEED);
    order.shuffle(&mut rng);
    let mut cursor = 0usize;
    let mut opt = model.new_optimizer(LEARNING_RATE)?;
    let mut curve = Vec::new();
    let mut best_val = f64::INFINITY;
    let mut best_complete = 0u32;
    let mut best_fields = 0u32;
    let mut saved_train = false;
    while curve.len() < step_cap as usize {
        let indices = take_indices(&order, &mut cursor);
        let pairs: Vec<(Vec<u32>, usize)> = indices.iter().map(|&index| training_pair(&TRAINING[index])).collect();
        let starts: Vec<usize> = pairs.iter().map(|pair| pair.1).collect();
        let sequences: Vec<Vec<u32>> = pairs.iter().map(|pair| pair.0.clone()).collect();
        let loss = model.loss_batch(&sequences, &starts)?;
        model.backward(&loss, &mut opt)?;
        let fit = score_byte(model)?;
        let validation = byte_validation(model)?;
        let step = curve.len() as u32 + 1;
        remember(model, train_file, val_file, &mut saved_train, &mut best_val, &mut best_complete, &mut best_fields, validation, &fit)?;
        if step % 80 == 0 || step == step_cap {
            println!("  byte step {step}: train {}/{TRAIN_COUNT} val {validation:.4} best_train {best_complete} best_val {best_val:.4}", fit.complete);
        }
        curve.push(point_from(step, &fit, validation));
        *peak = (*peak).max(super::super::rss_bytes());
    }
    drop(opt);
    Ok(curve)
}

fn train_typed_fixed(model: &mut TypedTransformer, train_file: &Path, val_file: &Path, step_cap: u32, peak: &mut u64) -> Result<Vec<FitPoint>> {
    let mut order: Vec<usize> = (0..TRAINING.len()).collect();
    let mut rng = StdRng::seed_from_u64(super::super::SHUFFLE_SEED);
    order.shuffle(&mut rng);
    let mut cursor = 0usize;
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut curve = Vec::new();
    let mut best_val = f64::INFINITY;
    let mut best_complete = 0u32;
    let mut best_fields = 0u32;
    let mut saved_train = false;
    while curve.len() < step_cap as usize {
        let indices = take_indices(&order, &mut cursor);
        let items: Vec<&super::Labeled> = indices.iter().map(|&index| &TRAINING[index]).collect();
        let loss = model.loss_on(&items)?;
        model.backward(&loss, &mut opt)?;
        let fit = score_typed(model)?;
        let validation = typed_validation(model)?;
        let step = curve.len() as u32 + 1;
        remember_typed(model, train_file, val_file, &mut saved_train, &mut best_val, &mut best_complete, &mut best_fields, validation, &fit)?;
        if step % 80 == 0 || step == step_cap {
            println!("  typed step {step}: train {}/{TRAIN_COUNT} val {validation:.4} best_train {best_complete} best_val {best_val:.4}", fit.complete);
        }
        curve.push(point_from(step, &fit, validation));
        *peak = (*peak).max(super::super::rss_bytes());
    }
    drop(opt);
    Ok(curve)
}

fn remember(model: &TinyTransformer, train_file: &Path, val_file: &Path, saved_train: &mut bool, best_val: &mut f64, best_complete: &mut u32, best_fields: &mut u32, validation: f64, fit: &FieldScore) -> Result<()> {
    if validation < *best_val - 1e-8 {
        *best_val = validation;
        model.save_weights(val_file)?;
    }
    let field_sum = fit.fields.iter().sum::<u32>();
    if !*saved_train || fit.complete > *best_complete || (fit.complete == *best_complete && field_sum > *best_fields) {
        *best_complete = fit.complete;
        *best_fields = field_sum;
        *saved_train = true;
        model.save_weights(train_file)?;
    }
    Ok(())
}

fn remember_typed(model: &TypedTransformer, train_file: &Path, val_file: &Path, saved_train: &mut bool, best_val: &mut f64, best_complete: &mut u32, best_fields: &mut u32, validation: f64, fit: &FieldScore) -> Result<()> {
    if validation < *best_val - 1e-8 {
        *best_val = validation;
        model.save_weights(val_file)?;
    }
    let field_sum = fit.fields.iter().sum::<u32>();
    if !*saved_train || fit.complete > *best_complete || (fit.complete == *best_complete && field_sum > *best_fields) {
        *best_complete = fit.complete;
        *best_fields = field_sum;
        *saved_train = true;
        model.save_weights(train_file)?;
    }
    Ok(())
}

fn point_from(step: u32, fit: &FieldScore, validation_loss: f64) -> FitPoint {
    FitPoint {
        step,
        train_complete: fit.complete,
        train_op: fit.fields[0],
        train_entity: fit.fields[1],
        train_relation: fit.fields[2],
        train_context: fit.fields[3],
        train_value: fit.fields[4],
        validation_loss,
    }
}

fn curve_best(curve: &[FitPoint]) -> FitPoint {
    curve
        .iter()
        .cloned()
        .max_by_key(|point| (point.train_complete, point.train_op + point.train_entity + point.train_relation + point.train_context + point.train_value, u32::MAX - point.step))
        .expect("curve")
}

fn curve_best_val(curve: &[FitPoint]) -> FitPoint {
    curve
        .iter()
        .cloned()
        .min_by(|left, right| left.validation_loss.partial_cmp(&right.validation_loss).unwrap_or(std::cmp::Ordering::Equal).then(left.step.cmp(&right.step)))
        .expect("curve")
}

fn score_byte(model: &TinyTransformer) -> Result<FieldScore> {
    let mut score = FieldScore::new();
    for (item, row) in TRAINING.iter().zip(byte_fit_ids(model)?) {
        score.push(row, item.ir);
    }
    Ok(score)
}

fn score_typed(model: &TypedTransformer) -> Result<FieldScore> {
    let sentences: Vec<&str> = TRAINING.iter().map(|item| item.sentence).collect();
    let mut score = FieldScore::new();
    for (item, row) in TRAINING.iter().zip(model.classify(&sentences)?) {
        score.push(row, item.ir);
    }
    Ok(score)
}

fn dump_byte(model: &TinyTransformer, kind: &str, point: &FitPoint) -> Result<CheckpointDump> {
    Ok(dump_ids(kind, point, &byte_fit_ids(model)?))
}

fn dump_typed(model: &TypedTransformer, kind: &str, point: &FitPoint) -> Result<CheckpointDump> {
    let sentences: Vec<&str> = TRAINING.iter().map(|item| item.sentence).collect();
    Ok(dump_ids(kind, point, &model.classify(&sentences)?))
}

fn dump_ids(kind: &str, point: &FitPoint, ids: &[[u32; 5]]) -> CheckpointDump {
    let mut sentences = Vec::new();
    let mut complete = 0u32;
    for (item, row) in TRAINING.iter().zip(ids) {
        let dump = sentence_dump(item.sentence, item.ir, *row);
        if dump.wrong.is_empty() {
            complete += 1;
        }
        sentences.push(dump);
    }
    CheckpointDump { kind: kind.into(), step: point.step, train_complete: complete, validation_loss: point.validation_loss, sentences }
}

fn sentence_dump(sentence: &str, label: super::Ir, ids: [u32; 5]) -> SentenceDump {
    let expect_ids = label_ids(label);
    let names = ["operation", "entity", "relation", "context", "value"];
    SentenceDump {
        sentence: sentence.to_string(),
        expect: expect_ids.iter().enumerate().map(|(index, id)| field_token(index, *id)).collect(),
        predicted: ids.iter().enumerate().map(|(index, id)| field_token(index, *id)).collect(),
        wrong: names.iter().enumerate().filter(|(index, _)| ids[*index] != expect_ids[*index]).map(|(_, name)| (*name).to_string()).collect(),
    }
}

fn field_token(field: usize, id: u32) -> String {
    let name = match (field, id) {
        (0, 0) => "assert",
        (0, 1) => "query",
        (0, 2) => "negate",
        (0, 3) => "reject",
        (1, 0) => "sky",
        (1, 1) => "grass",
        (1, 2) => "snow",
        (1, 3) => "coal",
        (1, 4) => "sun",
        (1, 5) => "reject",
        (2, 0) => "typical_color",
        (2, 1) => "reject",
        (3, 0) => "clear_day",
        (3, 1) => "night",
        (3, 2) => "overcast",
        (3, 3) => "sunset",
        (3, 4) => "reject",
        (4, 0) => "blue",
        (4, 1) => "green",
        (4, 2) => "white",
        (4, 3) => "black",
        (4, 4) => "yellow",
        (4, 5) => "gray",
        (4, 6) => "orange",
        (4, 7) => "dark",
        (4, 8) => "absent",
        (4, 9) => "reject",
        _ => "invalid",
    };
    name.to_string()
}

fn byte_fit_ids(model: &TinyTransformer) -> Result<Vec<[u32; 5]>> {
    let mut prefixes: Vec<Vec<u8>> = TRAINING
        .iter()
        .map(|item| {
            let mut bytes = item.sentence.as_bytes().to_vec();
            bytes.push(b'\n');
            bytes
        })
        .collect();
    for _ in 0..IR_LEN {
        let width = prefixes.iter().map(|row| row.len()).max().unwrap_or(1);
        let mut data = vec![0u32; prefixes.len() * width];
        for (row, prefix) in prefixes.iter().enumerate() {
            for (col, byte) in prefix.iter().enumerate() {
                data[row * width + col] = *byte as u32;
            }
        }
        let ids = Tensor::from_vec(data, (prefixes.len(), width), &Device::Cpu)?;
        let logits = model.forward(&ids)?;
        for row in 0..prefixes.len() {
            let len = prefixes[row].len();
            let next = logits.i((row, len - 1))?.argmax(D::Minus1)?.to_scalar::<u32>()? as u8;
            prefixes[row].push(next);
        }
    }
    let mut out = Vec::with_capacity(prefixes.len());
    for (item, prefix) in TRAINING.iter().zip(prefixes) {
        let start = item.sentence.len() + 1;
        let suffix = if prefix.len() >= start + IR_LEN { &prefix[start..start + IR_LEN] } else { &[] };
        let ir = super::super::parse_ir(suffix);
        out.push(ir.map(ids_from_parsed).unwrap_or([u32::MAX; 5]));
    }
    Ok(out)
}

pub(super) fn seed_pair(byte: &mut TinyTransformer, typed: &mut TypedTransformer, seed: u64) -> Result<()> {
    let mut rng = StdRng::seed_from_u64(seed);
    for name in BACKBONE {
        let value = draw_like(&mut rng, name, &byte.read_tensor(name)?)?;
        byte.write_tensor(name, &value)?;
        typed.write_tensor(name, &value)?;
    }
    for name in ["lm_head.weight", "lm_head.bias"] {
        let value = draw_like(&mut rng, name, &byte.read_tensor(name)?)?;
        byte.write_tensor(name, &value)?;
    }
    for name in ["head_op.weight", "head_op.bias", "head_entity.weight", "head_entity.bias", "head_relation.weight", "head_relation.bias", "head_context.weight", "head_context.bias", "head_value.weight", "head_value.bias"] {
        let value = draw_like(&mut rng, name, &typed.read_tensor(name)?)?;
        typed.write_tensor(name, &value)?;
    }
    Ok(())
}

fn draw_like(rng: &mut StdRng, name: &str, template: &Tensor) -> Result<Tensor> {
    let shape = template.dims().to_vec();
    let n = template.elem_count();
    let values = if name == "tok_emb" || name == "pos_emb" {
        draw_normal(rng, 0.02, n)
    } else if shape.len() == 2 {
        let fan_in = shape[1].max(1) as f64;
        draw_normal(rng, (2f64.sqrt() / fan_in.sqrt()) as f32, n)
    } else {
        let fan_in: f64 = if name == "ffn2.bias" { 256.0 } else { 64.0 };
        let bound = 1.0 / fan_in.sqrt();
        draw_uniform(rng, -(bound as f32), bound as f32, n)
    };
    Ok(Tensor::from_vec(values, shape, &Device::Cpu)?)
}

fn draw_normal(rng: &mut StdRng, std: f32, n: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = rng.gen::<f32>().clamp(1e-7, 1.0 - 1e-7);
        let u2 = rng.gen::<f32>();
        let mag = (-2.0 * u1.ln()).sqrt() * std;
        let angle = 2.0 * std::f32::consts::PI * u2;
        out.push(mag * angle.cos());
        if out.len() < n {
            out.push(mag * angle.sin());
        }
    }
    out
}

fn draw_uniform(rng: &mut StdRng, lo: f32, hi: f32, n: usize) -> Vec<f32> {
    (0..n).map(|_| lo + (hi - lo) * rng.gen::<f32>()).collect()
}

fn train_path(dir: &Path, seed: u64, arm: &str) -> PathBuf {
    dir.join(format!("maslow_v092_{seed:08x}_{arm}_train.safetensors"))
}

fn val_path(dir: &Path, seed: u64, arm: &str) -> PathBuf {
    dir.join(format!("maslow_v092_{seed:08x}_{arm}_val.safetensors"))
}

fn interpret(typed_reached: bool, byte_reached: bool) -> &'static str {
    if typed_reached {
        "TYPED FIT: the typed arm reached 35/35. The architecture can fit the corpus. Checkpoint selection and generalization are the remaining question."
    } else if byte_reached {
        "BYTE FIT ONLY: the byte arm reached 35/35 and the typed arm did not. Investigate the typed heads and loss."
    } else {
        "NO FIT: neither arm reached 35/35. Investigate the shared backbone, the optimizer, and the training pipeline."
    }
}

fn print_report(report: &ConvergeReport) {
    println!("=== CONVERGE v0.9.2: {} ===", report.corpus_id);
    println!("Fixed {} steps. No early stop. Validation queries: {}.", report.step_cap, report.validation_queries.join(" | "));
    println!("Those queries do not select the training-fit checkpoint. Relation is a constant label.");
    for seed in &report.seeds {
        println!(
            "seed {:08x} byte steps {} train_best step {} complete {}/{} val_best step {} train_at_val {}/{} elapsed {:.1}s",
            seed.seed, seed.steps, seed.byte_train.step, seed.byte_train.train_complete, TRAIN_COUNT, seed.byte_val.step, seed.byte_val.train_complete, TRAIN_COUNT, seed.elapsed_secs
        );
        let best = curve_best(&seed.typed_curve);
        println!(
            "seed {:08x} typed steps {} train_best step {} complete {}/{} val_best step {} train_at_val {}/{} fields op {} entity {} relation {} context {} value {}",
            seed.seed,
            seed.steps,
            seed.typed_train.step,
            seed.typed_train.train_complete,
            TRAIN_COUNT,
            seed.typed_val.step,
            seed.typed_val.train_complete,
            TRAIN_COUNT,
            best.train_op,
            best.train_entity,
            best.train_relation,
            best.train_context,
            best.train_value
        );
    }
    println!("{}", report.interpretation);
    println!("Saved: maslow_v092_experience.json and maslow_v092_<seed>_<arm>_<train|val>.safetensors");
    println!("Per-sentence predictions are in the experience file. v0.9.1 files were not replaced.");
    if report.protocol_ok {
        println!("PASS: the convergence protocol held. Reaching 35/35 is not a promotion.");
        println!("This is not a 99.4% result.");
    } else {
        println!("FAIL: the convergence protocol did not hold.");
    }
}

#[test]
fn convergence_interpretation_has_three_outcomes() {
    assert!(interpret(true, true).starts_with("TYPED FIT"));
    assert!(interpret(true, false).starts_with("TYPED FIT"));
    assert!(interpret(false, true).starts_with("BYTE FIT ONLY"));
    assert!(interpret(false, false).starts_with("NO FIT"));
}

#[test]
fn seeded_inits_match_and_a_different_seed_does_not() {
    let mut first_byte = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu).unwrap();
    let mut first_typed = TypedTransformer::new(&Device::Cpu).unwrap();
    seed_pair(&mut first_byte, &mut first_typed, CONVERGE_SEEDS[0]).unwrap();
    let mut second_byte = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu).unwrap();
    let mut second_typed = TypedTransformer::new(&Device::Cpu).unwrap();
    seed_pair(&mut second_byte, &mut second_typed, CONVERGE_SEEDS[0]).unwrap();
    assert_eq!(super::flat(&first_byte.read_tensor("tok_emb").unwrap()).unwrap(), super::flat(&second_byte.read_tensor("tok_emb").unwrap()).unwrap());
    assert_eq!(super::flat(&first_typed.read_tensor("head_value.weight").unwrap()).unwrap(), super::flat(&second_typed.read_tensor("head_value.weight").unwrap()).unwrap());
    assert!(same_backbone(&first_byte, &first_typed).unwrap());
    let mut other = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu).unwrap();
    let mut other_typed = TypedTransformer::new(&Device::Cpu).unwrap();
    seed_pair(&mut other, &mut other_typed, CONVERGE_SEEDS[1]).unwrap();
    assert_ne!(super::flat(&first_byte.read_tensor("tok_emb").unwrap()).unwrap(), super::flat(&other.read_tensor("tok_emb").unwrap()).unwrap());
}

#[test]
fn batched_byte_decode_matches_the_greedy_suffix() {
    let mut byte = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu).unwrap();
    let mut typed = TypedTransformer::new(&Device::Cpu).unwrap();
    seed_pair(&mut byte, &mut typed, CONVERGE_SEEDS[0]).unwrap();
    let batched = byte_fit_ids(&byte).unwrap();
    for (item, row) in TRAINING.iter().zip(batched) {
        let (ids, _, used) = super::byte_compile(&byte, item.sentence).unwrap();
        assert_eq!(used, IR_LEN as u64);
        assert_eq!(row, ids, "{}", item.sentence);
    }
}

#[test]
fn a_two_step_convergence_keeps_both_checkpoints() {
    let dir = std::env::temp_dir().join(format!("maslow_v092_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
    let report = run_capped(&dir, 2, &CONVERGE_SEEDS[..1]).unwrap();
    assert!(report.protocol_ok, "protocol failed");
    assert_eq!(report.seeds[0].steps, 2);
    assert_eq!(report.seeds[0].byte_parameters, 84_800);
    assert_eq!(report.seeds[0].typed_parameters, TYPED_PARAMS);
    assert_eq!(report.seeds[0].typed_train.sentences.len(), 35);
    assert!(report.validation_queries.iter().all(|text| text.contains("daytime")));
    assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
    assert!(!dir.join("maslow_v091_experience.json").exists());
    assert!(dir.join("maslow_v092_experience.json").is_file());
    let _ = std::fs::remove_dir_all(&dir);
}
