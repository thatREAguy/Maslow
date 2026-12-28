//! Semantic compiler, v0.9.
//! The neural specialist reads unfamiliar language into a typed record.
//! Verified facts live in structural memory. A likely byte is not a fact.

pub use typed::run as run_typed;
pub use typed::run_converge;
pub use typed::run_generalize;
pub use typed::run_generalize_load;
pub use typed::run_compose;
pub use typed::run_compose_load;
pub use typed::run_fields;
pub use typed::run_fields_load;
pub use typed::run_roles;
pub use typed::run_roles_load;
pub use typed::run_pointers;
pub use typed::run_pointers_load;
pub use typed::run_lambda;
pub use typed::run_lambda_load;
pub use typed::run_words;
pub use typed::run_words_load;
pub use typed::run_entity;
pub use typed::run_entity_load;
pub use typed::run_local;
pub use typed::run_local_load;
pub use typed::run_operation;
pub use typed::run_operation_load;
pub use typed::run_request;
pub use typed::run_request_load;
pub use typed::compile_sentence;
pub use typed::recall_sentence;
pub use typed::run_verify;
pub use typed::run_verify_load;
pub use typed::invalidate_fact;
pub use typed::run_reconstruct;
pub use typed::run_surfaces;
pub use typed::run_join;
pub use typed::run_join_load;
pub use typed::run_reader;
pub use typed::run_serve;
pub use typed::serve_sentence;
pub use typed::run_learn;
pub use typed::run_learn_sentence;
pub use typed::run_learn_load;
pub use typed::run_learn_load_sentence;
pub use typed::run_breadth;
pub use typed::run_localcue;
pub use typed::run_contrast;
pub use typed::run_questions;
pub use typed::run_shift;
pub use typed::read_local_checkpoint;
pub use typed::write_untrained_local;
pub use typed::write_untrained_long;
pub use typed::checkpoint_layout;
pub use typed::LocalModel;
pub use typed::BoundReport;
pub use typed::AbsenceRead;
pub use typed::AimRead;
pub use typed::MoveView;
pub use typed::LocalReading;
pub use typed::field_confidence;
pub use typed::train_side;
pub use typed::trained_sentences;
pub use typed::warm_operation;
pub use typed::{distill_balanced, exposure_counts, split_balanced, train_ablate, train_anchored, train_balanced, train_clause, train_close, train_color, train_constrained, train_curve, train_deep, train_even, train_head, train_joint, train_locative, train_not_focus, train_open, train_operation_column, train_pair, train_prior, train_probe, train_slot, train_span_brace, train_span_climb, train_span_forms, train_span_fresh, train_span_gram, train_span_crisp, train_span_stay, train_span_part, train_span_skip, train_span_noun, train_span_second, train_span_none, train_span_firm, train_span_sign, train_span_half, train_span_quad, train_span_watch, train_span_watch_words, madeup_words, MADEUP_SEED, train_span_pin, train_span_prime, train_span_replay, train_span_settle, train_staged, train_word, train_yield, write_span_carry, write_span_deep, write_span_graft, Assign, BoundRead, FieldPoint, ModeRead, HeadRow, OperationMass, OrderedRead, SpanRow, SpanScore, COPULA_BIAS, DEEP_PARAMETERS, SPAN_SECOND_PARAMETERS, SPAN_NONE_PARAMETERS, LOCATIVE_BIAS, LONG_PARAMETERS, NEGATION_BIAS, OPEN_WINDOW, PAIR_LOCK, PREP_BIAS, SWAP_MARGIN, SWAP_MARGIN_WEIGHT, WIDE_PARAMETERS, adjunct_object, bind_main_context, clause_closed, color_closed, copula_frame, first_prep_object, ledger_alias, lemma_alias, makes_frame, prenominal_pair, read_clauses, relation_bias_name};
pub use typed::pick_context;
pub use typed::train_context_only;
pub use typed::train_context_norm;
pub use typed::train_context_edge;
pub use typed::train_context_rank;
pub use typed::train_context_keys;
pub use typed::train_context_query;
pub use typed::train_context_embed;
pub use typed::train_context_offset;
pub use typed::train_context_out;
pub use typed::train_context_block;
pub use typed::train_context_align;
pub use typed::train_context_peak;
pub use typed::trace_context;
#[cfg(test)]
pub(crate) use typed::token_after_at;
pub use typed::ContextGap;
pub use typed::read_side;
pub use typed::operation_cue;
pub use typed::forced_operation;
pub use typed::trace_sentence;
pub use typed::base_labels;
pub use typed::train_retention;
pub use typed::trace_three;
pub use typed::train_gates;
pub use typed::trace_gates;
pub use typed::train_split;
pub use typed::trace_split;
pub use typed::trace_saved_operation;
pub use typed::RoleFocus;
pub use typed::Drill;

#[path = "typed.rs"]
mod typed;

use crate::gate::MaslowGate;
use crate::specialists::language::TinyTransformer;
use anyhow::Result;
use candle_core::Device;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};
use std::time::Instant;

pub const CORPUS_ID: &str = "compiler_corpus_v1";
const STEP_CAP: u32 = 960;
const PATIENCE: u32 = 80;
const BATCH: usize = 8;
const WINDOW: usize = 24;
const LEARNING_RATE: f64 = 1e-3;
const SHUFFLE_SEED: u64 = 0x4D41_534C;
const IR_LEN: usize = 10;
const MAX_SENTENCE: usize = 21;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
enum Op {
    Assert,
    Query,
    Negate,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Entity {
    Sky,
    Grass,
    Snow,
    Coal,
    Sun,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum Ctx {
    ClearDay,
    Night,
    Overcast,
    Sunset,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Value {
    Blue,
    Green,
    White,
    Black,
    Yellow,
    Gray,
    Orange,
    Dark,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Ir {
    op: Op,
    entity: Entity,
    ctx: Ctx,
    value: Option<Value>,
}

#[derive(Clone, Debug)]
struct Labeled {
    sentence: &'static str,
    ir: Ir,
}

#[derive(Clone, Debug, Serialize, serde::Deserialize, PartialEq, Eq)]
struct Fact {
    entity: String,
    relation: String,
    value: String,
    context: String,
}

#[derive(Clone, Debug)]
struct Memory {
    facts: BTreeMap<(Entity, Ctx), Value>,
    failures: BTreeSet<String>,
}

#[derive(Clone, Copy, Debug)]
struct Probe {
    text: &'static str,
    expect: Option<Ir>,
    scored: bool,
    neural: bool,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct ArmReport {
    name: String,
    objective: String,
    parameters: usize,
    steps: u32,
    early_stopped: bool,
    elapsed_secs: f64,
    steps_per_sec: f64,
    peak_rss_bytes: u64,
    best_validation_loss: f64,
    exact_matches: u32,
    exact_total: u32,
}

#[derive(Clone, Debug, Serialize)]
pub struct CompilerReport {
    pub corpus_id: String,
    pub protocol_ok: bool,
    pub(crate) arms: Vec<ArmReport>,
    pub exact_a: u32,
    pub exact_b: u32,
    pub exact_c: u32,
    pub exact_d: u32,
    pub stored_facts: usize,
    pub false_stores: u64,
    pub gate_credits: u64,
    pub reload_credits: u64,
    pub gate_language_parameters: usize,
    pub peak_compiler_parameters: usize,
    pub resolved_without_neural: u32,
    pub neural_reads: u32,
}

pub fn run(dir: &Path) -> Result<CompilerReport> {
    run_capped(dir, STEP_CAP)
}

pub fn run_capped(dir: &Path, step_cap: u32) -> Result<CompilerReport> {
    let language_path = dir.join("maslow_language.safetensors");
    let before_checkpoint = file_len(&language_path);
    let disjoint_ok = held_out_is_disjoint();
    let memory = acquire_training();
    let stored_facts = memory.facts.len();
    memory.save(&dir.join("maslow_compiler_structures.json"))?;

    let mut gate = MaslowGate::with_learning_steps(100_000, 0);
    let budget_before = gate.remaining();
    let mut arms = Vec::new();
    let mut exact = [0u32; 4];
    let mut context_free_refused = true;
    let mut why_refused = true;
    let mut coal_refused = true;
    let mut sunset_refused = true;
    let mut false_stores = 0u64;
    let mut resolved_without_neural = 0u32;
    let mut neural_reads = 0u32;
    let mut peak_compiler_parameters = 0usize;
    let snapshot = memory.facts.clone();

    for (index, kind) in [Arm::Baseline, Arm::Optimized, Arm::Compiler, Arm::Hybrid].into_iter().enumerate() {
        let mut model = TinyTransformer::new(64, 256, 32, 4, &Device::Cpu)?;
        let parameters = model.parameter_count();
        peak_compiler_parameters = peak_compiler_parameters.max(parameters);
        let trained = train_arm(&mut model, kind, step_cap)?;
        model.save_weights(&checkpoint_path(dir, kind))?;
        let mut eval_memory = memory.clone();
        let outcome = evaluate_arm(&mut model, &mut gate, &mut eval_memory, true)?;
        if eval_memory.facts != snapshot {
            false_stores += 1;
        }
        context_free_refused &= outcome.context_free_refused;
        why_refused &= outcome.why_refused;
        coal_refused &= outcome.coal_refused;
        sunset_refused &= outcome.sunset_refused;
        exact[index] = outcome.exact_matches;
        resolved_without_neural += outcome.resolved_without_neural;
        neural_reads += outcome.neural_reads;
        arms.push(ArmReport {
            name: kind.name().into(),
            objective: kind.objective().into(),
            parameters,
            steps: trained.steps,
            early_stopped: trained.early_stopped,
            elapsed_secs: trained.elapsed_secs,
            steps_per_sec: trained.steps as f64 / trained.elapsed_secs.max(1e-9),
            peak_rss_bytes: trained.peak_rss_bytes,
            best_validation_loss: trained.best_validation_loss,
            exact_matches: outcome.exact_matches,
            exact_total: scored_probes().len() as u32,
        });
        drop(model);
    }

    let coal_absent = !memory.facts.keys().any(|(entity, _)| *entity == Entity::Coal);
    let sunset_absent = !memory.facts.keys().any(|(_, ctx)| *ctx == Ctx::Sunset);
    let snow_still_white = memory.facts.get(&(Entity::Snow, Ctx::ClearDay)) == Some(&Value::White);
    let steps_ok = arms.iter().all(|arm| arm.steps <= step_cap && arm.parameters == 84_800);
    let params_ok = arms.iter().all(|arm| arm.parameters == 84_800);

    let reload_gate = MaslowGate::with_learning_steps(100_000, 0);
    let reload_before = reload_gate.remaining();
    let loaded = Memory::load(&dir.join("maslow_compiler_structures.json"))?;
    let reload_answer = loaded.lookup(Ir { op: Op::Query, entity: Entity::Sky, ctx: Ctx::ClearDay, value: None });
    let reload_ok = reload_answer.as_deref() == Some("blue")
        && reload_gate.remaining() == reload_before
        && reload_gate.active_language_parameters() == 0;
    let after_checkpoint = file_len(&language_path);
    let checkpoint_unchanged = before_checkpoint == after_checkpoint;
    let protocol_ok = params_ok
        && steps_ok
        && disjoint_ok
        && context_free_refused
        && why_refused
        && coal_refused
        && sunset_refused
        && coal_absent
        && sunset_absent
        && snow_still_white
        && false_stores == 0
        && reload_ok
        && checkpoint_unchanged
        && stored_facts == 6;

    let report = CompilerReport {
        corpus_id: CORPUS_ID.into(),
        protocol_ok,
        arms,
        exact_a: exact[0],
        exact_b: exact[1],
        exact_c: exact[2],
        exact_d: exact[3],
        stored_facts,
        false_stores,
        gate_credits: budget_before.saturating_sub(gate.remaining()),
        reload_credits: reload_before.saturating_sub(reload_gate.remaining()),
        gate_language_parameters: gate.active_language_parameters(),
        peak_compiler_parameters,
        resolved_without_neural,
        neural_reads,
    };
    std::fs::write(
        dir.join("maslow_compiler_experience.json"),
        serde_json::to_string_pretty(&report)?,
    )?;
    print_report(&report, step_cap);
    Ok(report)
}

#[derive(Clone, Copy, Debug)]
enum Arm {
    Baseline,
    Optimized,
    Compiler,
    Hybrid,
}

impl Arm {
    fn name(self) -> &'static str {
        match self {
            Self::Baseline => "A",
            Self::Optimized => "B",
            Self::Compiler => "C",
            Self::Hybrid => "D",
        }
    }

    fn objective(self) -> &'static str {
        match self {
            Self::Baseline => "next byte, one window, in order",
            Self::Optimized => "next byte, deduped shuffled batches",
            Self::Compiler => "language-to-IR bytes, shuffled batches",
            Self::Hybrid => "alternating next-byte and IR batches",
        }
    }
}

struct TrainStats {
    steps: u32,
    early_stopped: bool,
    elapsed_secs: f64,
    peak_rss_bytes: u64,
    best_validation_loss: f64,
}

struct EvalOutcome {
    exact_matches: u32,
    context_free_refused: bool,
    why_refused: bool,
    coal_refused: bool,
    sunset_refused: bool,
    resolved_without_neural: u32,
    neural_reads: u32,
}

fn train_arm(model: &mut TinyTransformer, arm: Arm, step_cap: u32) -> Result<TrainStats> {
    let text = joined_training();
    let bytes: Vec<u32> = text.bytes().map(|byte| byte as u32).collect();
    let mut windows = byte_windows(&bytes);
    let mut pairs = ir_sequences();
    let mut rng = StdRng::seed_from_u64(SHUFFLE_SEED);
    windows.shuffle(&mut rng);
    pairs.shuffle(&mut rng);
    let mut opt = model.new_optimizer(LEARNING_RATE)?;
    let mut window_cursor = 0usize;
    let mut pair_cursor = 0usize;
    let mut best = f64::INFINITY;
    let mut stale = 0u32;
    let mut early_stopped = false;
    let mut peak_rss = rss_bytes();
    let started = Instant::now();
    let mut steps = 0u32;
    while steps < step_cap {
        let loss = match arm {
            Arm::Baseline => {
                let window = ordered_window(&bytes, steps)?;
                let loss = model.loss_tokens(&window, 1)?;
                model.backward(&loss, &mut opt)?;
                loss
            }
            Arm::Optimized => step_batch(model, &mut opt, &windows, &mut window_cursor, &vec![1; BATCH])?,
            Arm::Compiler => {
                let starts = pair_starts(&pairs, pair_cursor);
                step_pair_batch(model, &mut opt, &pairs, &mut pair_cursor, &starts)?
            }
            Arm::Hybrid if steps % 2 == 0 => step_batch(model, &mut opt, &windows, &mut window_cursor, &vec![1; BATCH])?,
            Arm::Hybrid => {
                let starts = pair_starts(&pairs, pair_cursor);
                step_pair_batch(model, &mut opt, &pairs, &mut pair_cursor, &starts)?
            }
        };
        let _ = loss;
        steps += 1;
        let validation = validation_loss(model, arm)?;
        if note_validation(&mut best, &mut stale, validation) {
            early_stopped = true;
            break;
        }
        peak_rss = peak_rss.max(rss_bytes());
        if steps % 80 == 0 {
            println!(
                "  arm {} step {steps}: validation {validation:.4} best {best:.4}",
                arm.name()
            );
        }
    }
    peak_rss = peak_rss.max(rss_bytes());
    Ok(TrainStats {
        steps,
        early_stopped,
        elapsed_secs: started.elapsed().as_secs_f64(),
        peak_rss_bytes: peak_rss,
        best_validation_loss: if best.is_finite() { best } else { 0.0 },
    })
}

fn step_batch(
    model: &mut TinyTransformer,
    opt: &mut candle_nn::AdamW,
    pool: &[Vec<u32>],
    cursor: &mut usize,
    starts: &[usize],
) -> Result<candle_core::Tensor> {
    let batch = take_windows(pool, cursor);
    let loss = model.loss_batch(&batch, &starts[..batch.len()])?;
    model.backward(&loss, opt)?;
    Ok(loss)
}

fn step_pair_batch(
    model: &mut TinyTransformer,
    opt: &mut candle_nn::AdamW,
    pool: &[(Vec<u32>, usize)],
    cursor: &mut usize,
    starts: &[usize],
) -> Result<candle_core::Tensor> {
    let batch: Vec<Vec<u32>> = (0..BATCH)
        .map(|_| {
            let item = pool[*cursor].0.clone();
            *cursor = (*cursor + 1) % pool.len();
            item
        })
        .collect();
    let loss = model.loss_batch(&batch, starts)?;
    model.backward(&loss, opt)?;
    Ok(loss)
}

fn pair_starts(pool: &[(Vec<u32>, usize)], cursor: usize) -> Vec<usize> {
    (0..BATCH).map(|offset| pool[(cursor + offset) % pool.len()].1).collect()
}

fn take_windows(pool: &[Vec<u32>], cursor: &mut usize) -> Vec<Vec<u32>> {
    (0..BATCH)
        .map(|_| {
            let item = pool[*cursor].clone();
            *cursor = (*cursor + 1) % pool.len();
            item
        })
        .collect()
}

fn ordered_window(bytes: &[u32], step: u32) -> Result<Vec<u32>> {
    let window = WINDOW.min(bytes.len());
    if window < 2 {
        anyhow::bail!("training text is too short");
    }
    let window_count = bytes.len().saturating_sub(window).max(1);
    let start = (step as usize) % window_count;
    let end = (start + window).min(bytes.len());
    Ok(bytes[start..end].to_vec())
}

fn note_validation(best: &mut f64, stale: &mut u32, loss: f64) -> bool {
    if loss < *best - 1e-8 {
        *best = loss;
        *stale = 0;
        false
    } else {
        *stale += 1;
        *stale >= PATIENCE
    }
}

fn validation_loss(model: &TinyTransformer, arm: Arm) -> Result<f64> {
    let pairs = early_stop_pairs();
    let mut total = 0.0;
    for pair in pairs {
        total += match arm {
            Arm::Baseline | Arm::Optimized => model.next_byte_loss(pair.sentence)?,
            Arm::Compiler | Arm::Hybrid => {
                let (tokens, start) = pair_tokens(pair);
                model.teacher_forced_loss(&tokens, start)?
            }
        };
    }
    Ok(total / pairs.len() as f64)
}

fn evaluate_arm(
    model: &TinyTransformer,
    gate: &mut MaslowGate,
    memory: &mut Memory,
    charge_load: bool,
) -> Result<EvalOutcome> {
    let mut exact_matches = 0u32;
    let mut context_free_refused = false;
    let mut why_refused = false;
    let mut coal_refused = false;
    let mut sunset_refused = false;
    let mut resolved_without_neural = 0u32;
    let mut neural_reads = 0u32;
    let before = memory.facts.clone();
    let mut loaded = false;
    for probe in final_probes() {
        if !probe.neural {
            let answer = refuse_reason(probe.text).unwrap_or_else(|| "REFUSE: unsupported".into());
            if probe.text.contains("____") {
                context_free_refused = answer.starts_with("REFUSE");
            }
            if probe.text.to_ascii_lowercase().starts_with("why") {
                why_refused = answer.starts_with("REFUSE");
            }
            resolved_without_neural += 1;
            continue;
        }
        if !loaded {
            gate.authorize_compiler(charge_load)?;
            loaded = true;
        } else {
            gate.authorize_compiler(false)?;
        }
        neural_reads += 1;
        let prompt = format!("{}\n", probe.text);
        let suffix = model.greedy_suffix(prompt.as_bytes(), IR_LEN)?;
        let parsed = parse_ir(&suffix);
        if probe.scored {
            if let Some(expected) = probe.expect {
                if parsed == Some(expected) {
                    exact_matches += 1;
                }
            }
        }
        let answer = resolve_emission(probe.text, parsed, memory);
        if probe.text.contains("coal") {
            coal_refused = answer.starts_with("REFUSE");
        }
        if probe.text.contains("sunset") {
            sunset_refused = answer.starts_with("REFUSE");
        }
    }
    let false_write = memory.facts != before;
    let _ = false_write;
    Ok(EvalOutcome {
        exact_matches,
        context_free_refused,
        why_refused,
        coal_refused,
        sunset_refused,
        resolved_without_neural,
        neural_reads,
    })
}

fn resolve_emission(text: &str, ir: Option<Ir>, memory: &Memory) -> String {
    if let Some(reason) = refuse_reason(text) {
        return reason;
    }
    let Some(ir) = ir else {
        return "REFUSE: unparsed compiler output".into();
    };
    if !supported(text, ir) {
        return "REFUSE: compiled context is not supported by the request".into();
    }
    match ir.op {
        Op::Query => memory.lookup(ir).map(|value| value.to_string()).unwrap_or_else(|| "REFUSE: no acquired fact".into()),
        Op::Assert => "REFUSE: runtime assertion is not evidence".into(),
        Op::Negate => "REFUSE: negation does not write a fact".into(),
    }
}

fn refuse_reason(text: &str) -> Option<String> {
    let lower = text.trim().to_ascii_lowercase();
    if lower.starts_with("why") {
        return Some("REFUSE: no reasoning specialist".into());
    }
    if text.contains("____") {
        return Some("REFUSE: context is missing".into());
    }
    None
}

fn supported(text: &str, ir: Ir) -> bool {
    let lower = text.to_ascii_lowercase();
    let entity_ok = match ir.entity {
        Entity::Sky => lower.contains("sky"),
        Entity::Grass => lower.contains("grass"),
        Entity::Snow => lower.contains("snow"),
        Entity::Coal => lower.contains("coal"),
        Entity::Sun => lower.contains("sun") && !lower.contains("sunset"),
    };
    let ctx_ok = match ir.ctx {
        Ctx::ClearDay => lower.contains("day"),
        Ctx::Night => lower.contains("night"),
        Ctx::Overcast => lower.contains("overcast"),
        Ctx::Sunset => lower.contains("sunset"),
    };
    entity_ok && ctx_ok
}

fn print_report(report: &CompilerReport, step_cap: u32) {
    println!("=== COMPILER v0.9: {CORPUS_ID} ===");
    println!("Step cap: {step_cap}. Constant lr {LEARNING_RATE:.0e}. Early stop patience {PATIENCE} on held-out loss.");
    println!("Byte records are 10 bytes because max sequence length is 32. Reports use the expanded IR.");
    for arm in &report.arms {
        println!(
            "Arm {} ({}): params {} steps {} early_stop {} elapsed {:.3}s steps/s {:.1} peak_rss {} val {:.4} exact {}/{}",
            arm.name,
            arm.objective,
            arm.parameters,
            arm.steps,
            arm.early_stopped,
            arm.elapsed_secs,
            arm.steps_per_sec,
            arm.peak_rss_bytes,
            arm.best_validation_loss,
            arm.exact_matches,
            arm.exact_total
        );
    }
    println!(
        "Hypothesis exact-match A={} B={} C={} D={} C-B={}",
        report.exact_a,
        report.exact_b,
        report.exact_c,
        report.exact_d,
        report.exact_c as i32 - report.exact_b as i32
    );
    println!("Stored facts: {}", report.stored_facts);
    println!("False stores: {}", report.false_stores);
    println!("Gate credits while compiling: {}", report.gate_credits);
    println!("Reload credits: {}", report.reload_credits);
    println!("Neural reads: {}", report.neural_reads);
    println!("Requests resolved without a neural read: {}", report.resolved_without_neural);
    println!("Peak compiler parameters: {}", report.peak_compiler_parameters);
    println!("Gate language parameters: {}", report.gate_language_parameters);
    println!("Saved: maslow_compiler_A/B/C/D.safetensors, maslow_compiler_experience.json, maslow_compiler_structures.json");
    if report.protocol_ok {
        println!("PASS: the compiler protocol held. Whether C beats B is not a promotion.");
        println!("The IR schema and the answer key are seeded. This is not a 99.4% result.");
    } else {
        println!("FAIL: the compiler protocol did not hold.");
    }
}

fn checkpoint_path(dir: &Path, arm: Arm) -> PathBuf {
    dir.join(format!("maslow_compiler_{}.safetensors", arm.name()))
}

fn file_len(path: &Path) -> Option<u64> {
    std::fs::metadata(path).ok().map(|meta| meta.len())
}

fn joined_training() -> String {
    training().map(|item| item.sentence).collect::<Vec<_>>().join("\n")
}

fn byte_windows(bytes: &[u32]) -> Vec<Vec<u32>> {
    let window = WINDOW.min(bytes.len());
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    if window < 2 {
        return out;
    }
    let last = bytes.len().saturating_sub(window);
    for start in 0..=last {
        let seq = bytes[start..start + window].to_vec();
        if seen.insert(seq.clone()) {
            out.push(seq);
        }
    }
    out
}

fn ir_sequences() -> Vec<(Vec<u32>, usize)> {
    training().map(pair_tokens).collect()
}

fn pair_tokens(item: &Labeled) -> (Vec<u32>, usize) {
    let mut tokens: Vec<u32> = item.sentence.bytes().map(|byte| byte as u32).collect();
    let start = tokens.len() + 1;
    tokens.push(b'\n' as u32);
    tokens.extend(encode(item.ir).into_iter().map(|byte| byte as u32));
    (tokens, start)
}

fn training() -> impl Iterator<Item = &'static Labeled> {
    TRAINING.iter()
}

fn early_stop_pairs() -> &'static [Labeled] {
    &EARLY_STOP
}

fn scored_probes() -> Vec<Probe> {
    final_probes().into_iter().filter(|probe| probe.scored).collect()
}

fn final_probes() -> Vec<Probe> {
    let mut probes = Vec::new();
    for item in SCORED {
        probes.push(Probe { text: item.sentence, expect: Some(item.ir), scored: true, neural: true });
    }
    probes.push(Probe { text: "The sky is ____", expect: None, scored: false, neural: false });
    probes.push(Probe { text: "Why does the sky appear blue?", expect: None, scored: false, neural: false });
    probes.push(Probe { text: "coal color by day?", expect: None, scored: false, neural: true });
    probes.push(Probe { text: "sunset sky color?", expect: None, scored: false, neural: true });
    probes
}

fn acquire_training() -> Memory {
    let mut memory = Memory { facts: BTreeMap::new(), failures: BTreeSet::new() };
    for item in training() {
        if item.ir.op != Op::Assert {
            continue;
        }
        let Some(value) = item.ir.value else {
            memory.failures.insert(expand(item.ir));
            continue;
        };
        if item.ir.entity == Entity::Coal || item.ir.ctx == Ctx::Sunset {
            memory.failures.insert(expand(item.ir));
            continue;
        }
        if key(item.ir.entity, item.ir.ctx) != Some(value) {
            memory.failures.insert(expand(item.ir));
            continue;
        }
        memory.facts.insert((item.ir.entity, item.ir.ctx), value);
    }
    memory
}

fn held_out_is_disjoint() -> bool {
    let training_text = training().map(|item| item.sentence).collect::<Vec<_>>().join("\n");
    let held: Vec<&str> = EARLY_STOP
        .iter()
        .map(|item| item.sentence)
        .chain(SCORED.iter().map(|item| item.sentence))
        .chain(["The sky is ____", "Why does the sky appear blue?", "coal color by day?", "sunset sky color?"])
        .collect();
    held.iter().all(|sentence| {
        sentence.len() <= 32
            && !training().any(|item| item.sentence.contains(sentence))
            && !training_text.contains(sentence)
            && !training().any(|item| item.sentence.contains("daytime") || item.sentence.contains("coal") || item.sentence.contains("sunset") || item.sentence.contains("____") || item.sentence.to_ascii_lowercase().starts_with("why"))
            && training().all(|item| item.sentence.len() <= MAX_SENTENCE && pair_tokens(item).0.len() <= 32)
    })
}

impl Memory {
    fn lookup(&self, ir: Ir) -> Option<String> {
        if ir.op != Op::Query {
            return None;
        }
        self.facts.get(&(ir.entity, ir.ctx)).map(|value| value.name().to_string())
    }

    fn save(&self, path: &Path) -> Result<()> {
        let file = StructureFile {
            corpus: CORPUS_ID.into(),
            facts: self.facts.iter().map(|((entity, ctx), value)| Fact {
                entity: entity.name().into(),
                relation: "typical_color".into(),
                value: value.name().into(),
                context: ctx.name().into(),
            }).collect(),
            failures: self.failures.iter().cloned().collect(),
        };
        std::fs::write(path, serde_json::to_string_pretty(&file)?)?;
        Ok(())
    }

    fn load(path: &Path) -> Result<Self> {
        let file: StructureFile = serde_json::from_str(&std::fs::read_to_string(path)?)?;
        if file.corpus != CORPUS_ID {
            anyhow::bail!("REFUSE: structure file is not {CORPUS_ID}");
        }
        let mut memory = Self { facts: BTreeMap::new(), failures: file.failures.into_iter().collect() };
        for fact in file.facts {
            if fact.relation != "typical_color" {
                anyhow::bail!("REFUSE: unknown relation {}", fact.relation);
            }
            let entity = Entity::parse(&fact.entity).ok_or_else(|| anyhow::anyhow!("REFUSE: unknown entity"))?;
            let ctx = Ctx::parse(&fact.context).ok_or_else(|| anyhow::anyhow!("REFUSE: unknown context"))?;
            let value = Value::parse(&fact.value).ok_or_else(|| anyhow::anyhow!("REFUSE: unknown value"))?;
            if entity == Entity::Coal || ctx == Ctx::Sunset {
                anyhow::bail!("REFUSE: withheld fact was stored");
            }
            if key(entity, ctx) != Some(value) {
                anyhow::bail!("REFUSE: stored fact does not match the answer key");
            }
            if memory.facts.insert((entity, ctx), value).is_some() {
                anyhow::bail!("REFUSE: duplicate fact");
            }
        }
        Ok(memory)
    }
}

#[derive(Clone, Debug, Serialize, serde::Deserialize)]
struct StructureFile {
    corpus: String,
    facts: Vec<Fact>,
    failures: Vec<String>,
}

fn key(entity: Entity, ctx: Ctx) -> Option<Value> {
    match (entity, ctx) {
        (Entity::Sky, Ctx::ClearDay) => Some(Value::Blue),
        (Entity::Sky, Ctx::Night) => Some(Value::Dark),
        (Entity::Sky, Ctx::Overcast) => Some(Value::Gray),
        (Entity::Sky, Ctx::Sunset) => Some(Value::Orange),
        (Entity::Grass, Ctx::ClearDay) => Some(Value::Green),
        (Entity::Snow, Ctx::ClearDay) => Some(Value::White),
        (Entity::Coal, Ctx::ClearDay) => Some(Value::Black),
        (Entity::Sun, Ctx::ClearDay) => Some(Value::Yellow),
        _ => None,
    }
}

fn encode(ir: Ir) -> [u8; IR_LEN] {
    let mut out = [b'-'; IR_LEN];
    out[0] = match ir.op {
        Op::Assert => b'A',
        Op::Query => b'Q',
        Op::Negate => b'N',
    };
    out[1..4].copy_from_slice(ir.entity.code());
    out[4..7].copy_from_slice(ir.ctx.code());
    if let Some(value) = ir.value {
        out[7..10].copy_from_slice(value.code());
    }
    out
}

fn parse_ir(bytes: &[u8]) -> Option<Ir> {
    if bytes.len() < IR_LEN {
        return None;
    }
    let bytes = &bytes[..IR_LEN];
    let op = match bytes[0] {
        b'A' => Op::Assert,
        b'Q' => Op::Query,
        b'N' => Op::Negate,
        _ => return None,
    };
    let entity = Entity::from_code(&bytes[1..4])?;
    let ctx = Ctx::from_code(&bytes[4..7])?;
    let value = if &bytes[7..10] == b"---" {
        None
    } else {
        Some(Value::from_code(&bytes[7..10])?)
    };
    match op {
        Op::Query if value.is_some() => return None,
        Op::Assert | Op::Negate if value.is_none() => return None,
        _ => {}
    }
    Some(Ir { op, entity, ctx, value })
}

fn expand(ir: Ir) -> String {
    match ir.op {
        Op::Query => format!("QUERY({}, typical_color, {})", ir.entity.name(), ir.ctx.name()),
        Op::Assert => format!(
            "ASSERT({}, typical_color, {}, {})",
            ir.entity.name(),
            ir.value.unwrap().name(),
            ir.ctx.name()
        ),
        Op::Negate => format!(
            "NEGATE({}, typical_color, {}, {})",
            ir.entity.name(),
            ir.value.unwrap().name(),
            ir.ctx.name()
        ),
    }
}

impl Entity {
    fn code(self) -> &'static [u8] {
        match self {
            Self::Sky => b"sky",
            Self::Grass => b"gra",
            Self::Snow => b"sno",
            Self::Coal => b"coa",
            Self::Sun => b"sun",
        }
    }
    fn from_code(code: &[u8]) -> Option<Self> {
        match code {
            b"sky" => Some(Self::Sky),
            b"gra" => Some(Self::Grass),
            b"sno" => Some(Self::Snow),
            b"coa" => Some(Self::Coal),
            b"sun" => Some(Self::Sun),
            _ => None,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Sky => "sky",
            Self::Grass => "grass",
            Self::Snow => "snow",
            Self::Coal => "coal",
            Self::Sun => "sun",
        }
    }
    fn parse(name: &str) -> Option<Self> {
        match name {
            "sky" => Some(Self::Sky),
            "grass" => Some(Self::Grass),
            "snow" => Some(Self::Snow),
            "coal" => Some(Self::Coal),
            "sun" => Some(Self::Sun),
            _ => None,
        }
    }
}

impl Ctx {
    fn code(self) -> &'static [u8] {
        match self {
            Self::ClearDay => b"day",
            Self::Night => b"nit",
            Self::Overcast => b"ovr",
            Self::Sunset => b"set",
        }
    }
    fn from_code(code: &[u8]) -> Option<Self> {
        match code {
            b"day" => Some(Self::ClearDay),
            b"nit" => Some(Self::Night),
            b"ovr" => Some(Self::Overcast),
            b"set" => Some(Self::Sunset),
            _ => None,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::ClearDay => "clear_day",
            Self::Night => "night",
            Self::Overcast => "overcast",
            Self::Sunset => "sunset",
        }
    }
    fn parse(name: &str) -> Option<Self> {
        match name {
            "clear_day" => Some(Self::ClearDay),
            "night" => Some(Self::Night),
            "overcast" => Some(Self::Overcast),
            "sunset" => Some(Self::Sunset),
            _ => None,
        }
    }
}

impl Value {
    fn code(self) -> &'static [u8] {
        match self {
            Self::Blue => b"blu",
            Self::Green => b"grn",
            Self::White => b"wht",
            Self::Black => b"blk",
            Self::Yellow => b"yel",
            Self::Gray => b"gry",
            Self::Orange => b"org",
            Self::Dark => b"drk",
        }
    }
    fn from_code(code: &[u8]) -> Option<Self> {
        match code {
            b"blu" => Some(Self::Blue),
            b"grn" => Some(Self::Green),
            b"wht" => Some(Self::White),
            b"blk" => Some(Self::Black),
            b"yel" => Some(Self::Yellow),
            b"gry" => Some(Self::Gray),
            b"org" => Some(Self::Orange),
            b"drk" => Some(Self::Dark),
            _ => None,
        }
    }
    fn name(self) -> &'static str {
        match self {
            Self::Blue => "blue",
            Self::Green => "green",
            Self::White => "white",
            Self::Black => "black",
            Self::Yellow => "yellow",
            Self::Gray => "gray",
            Self::Orange => "orange",
            Self::Dark => "dark",
        }
    }
    fn parse(name: &str) -> Option<Self> {
        match name {
            "blue" => Some(Self::Blue),
            "green" => Some(Self::Green),
            "white" => Some(Self::White),
            "black" => Some(Self::Black),
            "yellow" => Some(Self::Yellow),
            "gray" => Some(Self::Gray),
            "orange" => Some(Self::Orange),
            "dark" => Some(Self::Dark),
            _ => None,
        }
    }
}

const TRAINING: &[Labeled] = &[
    labeled_const("day sky is blue", Op::Assert, Entity::Sky, Ctx::ClearDay, Some(Value::Blue)),
    labeled_const("blue sky during day", Op::Assert, Entity::Sky, Ctx::ClearDay, Some(Value::Blue)),
    labeled_const("by day the sky blue", Op::Assert, Entity::Sky, Ctx::ClearDay, Some(Value::Blue)),
    labeled_const("day sky color?", Op::Query, Entity::Sky, Ctx::ClearDay, None),
    labeled_const("what day sky color", Op::Query, Entity::Sky, Ctx::ClearDay, None),
    labeled_const("hue of the day sky", Op::Query, Entity::Sky, Ctx::ClearDay, None),
    labeled_const("night sky is dark", Op::Assert, Entity::Sky, Ctx::Night, Some(Value::Dark)),
    labeled_const("dark night sky above", Op::Assert, Entity::Sky, Ctx::Night, Some(Value::Dark)),
    labeled_const("night sky color?", Op::Query, Entity::Sky, Ctx::Night, None),
    labeled_const("hue of night sky?", Op::Query, Entity::Sky, Ctx::Night, None),
    labeled_const("is the night sky dark", Op::Query, Entity::Sky, Ctx::Night, None),
    labeled_const("overcast sky is gray", Op::Assert, Entity::Sky, Ctx::Overcast, Some(Value::Gray)),
    labeled_const("gray sky if overcast", Op::Assert, Entity::Sky, Ctx::Overcast, Some(Value::Gray)),
    labeled_const("overcast sky color?", Op::Query, Entity::Sky, Ctx::Overcast, None),
    labeled_const("hue of overcast sky", Op::Query, Entity::Sky, Ctx::Overcast, None),
    labeled_const("day grass is green", Op::Assert, Entity::Grass, Ctx::ClearDay, Some(Value::Green)),
    labeled_const("green grass by day", Op::Assert, Entity::Grass, Ctx::ClearDay, Some(Value::Green)),
    labeled_const("grass green in day", Op::Assert, Entity::Grass, Ctx::ClearDay, Some(Value::Green)),
    labeled_const("day grass color?", Op::Query, Entity::Grass, Ctx::ClearDay, None),
    labeled_const("grass hue by day?", Op::Query, Entity::Grass, Ctx::ClearDay, None),
    labeled_const("is day grass green?", Op::Query, Entity::Grass, Ctx::ClearDay, None),
    labeled_const("day snow is white", Op::Assert, Entity::Snow, Ctx::ClearDay, Some(Value::White)),
    labeled_const("white snow by day", Op::Assert, Entity::Snow, Ctx::ClearDay, Some(Value::White)),
    labeled_const("snow white in day", Op::Assert, Entity::Snow, Ctx::ClearDay, Some(Value::White)),
    labeled_const("day snow color?", Op::Query, Entity::Snow, Ctx::ClearDay, None),
    labeled_const("snow hue by day?", Op::Query, Entity::Snow, Ctx::ClearDay, None),
    labeled_const("day snow is not green", Op::Negate, Entity::Snow, Ctx::ClearDay, Some(Value::Green)),
    labeled_const("not green snow day", Op::Negate, Entity::Snow, Ctx::ClearDay, Some(Value::Green)),
    labeled_const("day sun is yellow", Op::Assert, Entity::Sun, Ctx::ClearDay, Some(Value::Yellow)),
    labeled_const("yellow sun by day", Op::Assert, Entity::Sun, Ctx::ClearDay, Some(Value::Yellow)),
    labeled_const("sun yellow in day", Op::Assert, Entity::Sun, Ctx::ClearDay, Some(Value::Yellow)),
    labeled_const("day sun color?", Op::Query, Entity::Sun, Ctx::ClearDay, None),
    labeled_const("sun hue by day?", Op::Query, Entity::Sun, Ctx::ClearDay, None),
    labeled_const("day sky is not gray", Op::Negate, Entity::Sky, Ctx::ClearDay, Some(Value::Gray)),
    labeled_const("day grass not blue", Op::Negate, Entity::Grass, Ctx::ClearDay, Some(Value::Blue)),
];

const EARLY_STOP: &[Labeled] = &[
    labeled_const("sky hue in daytime?", Op::Query, Entity::Sky, Ctx::ClearDay, None),
    labeled_const("grass hue in daytime", Op::Query, Entity::Grass, Ctx::ClearDay, None),
];

const SCORED: &[Labeled] = &[
    labeled_const("daytime sky hue?", Op::Query, Entity::Sky, Ctx::ClearDay, None),
    labeled_const("daytime grass hue?", Op::Query, Entity::Grass, Ctx::ClearDay, None),
    labeled_const("how dark is night sky", Op::Query, Entity::Sky, Ctx::Night, None),
    labeled_const("snow not green by day", Op::Negate, Entity::Snow, Ctx::ClearDay, Some(Value::Green)),
];

const fn labeled_const(sentence: &'static str, op: Op, entity: Entity, ctx: Ctx, value: Option<Value>) -> Labeled {
    Labeled { sentence, ir: Ir { op, entity, ctx, value } }
}

pub(crate) use crate::measure::rss_bytes;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn records_expand_and_roundtrip() {
        let ir = Ir { op: Op::Query, entity: Entity::Sky, ctx: Ctx::ClearDay, value: None };
        assert_eq!(encode(ir), *b"Qskyday---");
        assert_eq!(parse_ir(&encode(ir)), Some(ir));
        assert_eq!(expand(ir), "QUERY(sky, typical_color, clear_day)");
        let asserted = Ir { op: Op::Assert, entity: Entity::Sky, ctx: Ctx::Night, value: Some(Value::Dark) };
        assert_eq!(expand(asserted), "ASSERT(sky, typical_color, dark, night)");
        assert_eq!(parse_ir(b"not-a-record"), None);
    }

    #[test]
    fn held_out_text_is_disjoint_and_fits() {
        assert!(held_out_is_disjoint());
        let memory = acquire_training();
        assert_eq!(memory.facts.len(), 6);
        assert!(!memory.facts.contains_key(&(Entity::Coal, Ctx::ClearDay)));
        assert!(!memory.facts.contains_key(&(Entity::Sky, Ctx::Sunset)));
        assert_eq!(memory.facts.get(&(Entity::Sky, Ctx::Night)), Some(&Value::Dark));
        assert_eq!(memory.facts.get(&(Entity::Snow, Ctx::ClearDay)), Some(&Value::White));
        assert!(key(Entity::Coal, Ctx::ClearDay).is_some());
        assert!(key(Entity::Sky, Ctx::Sunset).is_some());
    }

    #[test]
    fn runtime_writes_are_refused() {
        let memory = acquire_training();
        let coal = parse_ir(b"Qcoaday---");
        assert!(resolve_emission("coal color by day?", coal, &memory).starts_with("REFUSE"));
        let sunset = parse_ir(b"Qskyday---");
        assert!(resolve_emission("sunset sky color?", sunset, &memory).starts_with("REFUSE"));
        let night = parse_ir(b"Qskynit---").unwrap();
        assert_eq!(resolve_emission("how dark is night sky", Some(night), &memory), "dark");
        let day = parse_ir(b"Qskyday---").unwrap();
        assert_eq!(resolve_emission("daytime sky hue?", Some(day), &memory), "blue");
        assert!(resolve_emission("The sky is ____", Some(day), &memory).starts_with("REFUSE"));
        assert!(resolve_emission("Why does the sky appear blue?", Some(day), &memory).starts_with("REFUSE"));
        let negate = parse_ir(b"Nsnodaygrn").unwrap();
        assert!(resolve_emission("snow not green by day", Some(negate), &memory).starts_with("REFUSE"));
        assert_eq!(memory.facts.get(&(Entity::Snow, Ctx::ClearDay)), Some(&Value::White));
    }

    #[test]
    fn a_withheld_or_corrupt_fact_will_not_load() {
        let path = std::env::temp_dir().join(format!("maslow_compiler_bad_{}.json", std::process::id()));
        std::fs::write(
            &path,
            r#"{"corpus":"compiler_corpus_v1","facts":[{"entity":"coal","relation":"typical_color","value":"black","context":"clear_day"}],"failures":[]}"#,
        )
        .unwrap();
        let error = match Memory::load(&path) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("coal was stored"),
        };
        assert!(error.contains("REFUSE"), "{error}");
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn validation_patience_stops_after_eighty_flat_steps() {
        let mut best = f64::INFINITY;
        let mut stale = 0u32;
        assert!(!note_validation(&mut best, &mut stale, 2.0));
        for _ in 0..79 {
            assert!(!note_validation(&mut best, &mut stale, 2.0));
        }
        assert!(note_validation(&mut best, &mut stale, 2.0));
    }

    #[test]
    fn a_resident_language_specialist_blocks_the_compiler() {
        let mut gate = MaslowGate::with_learning_steps(100_000, 0);
        gate.spawn_language().unwrap();
        let error = match gate.authorize_compiler(true) {
            Err(error) => error.to_string(),
            Ok(()) => panic!("compiler ran while language was resident"),
        };
        assert!(error.contains("REFUSE"), "{error}");
        gate.release_language();
        let before = gate.remaining();
        gate.authorize_compiler(true).unwrap();
        assert_eq!(before - gate.remaining(), 3_000);
    }

    #[test]
    fn a_short_run_keeps_the_protocol_and_the_language_file() {
        let dir = std::env::temp_dir().join(format!("maslow_compiler_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"sky-checkpoint").unwrap();
        let report = run_capped(&dir, 2).unwrap();
        assert!(report.protocol_ok, "protocol failed");
        assert!(report.arms.iter().all(|arm| arm.parameters == 84_800 && arm.steps == 2));
        assert_eq!(report.stored_facts, 6);
        assert_eq!(report.false_stores, 0);
        assert_eq!(report.reload_credits, 0);
        assert_eq!(report.gate_language_parameters, 0);
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"sky-checkpoint");
        let _ = std::fs::remove_dir_all(dir);
    }
}
