//! v0.9.9.8 stage-1 reader.
//! An established operator supplies the action. An unfamiliar cue is refused.

use super::super::super::SHUFFLE_SEED;
use super::super::{label_ids, seed_roles, Ctx, Entity, Ir, Op, TypedTransformer, Value, BATCH, LEARNING_RATE, ROLE_PARAMS};
use anyhow::Result;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::SeedableRng;
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::Path;

const STEP_CAP: u32 = 2_000;
const PATIENCE: u32 = 200;
const POINTER: f64 = 0.50;
const VAL_EVERY: u32 = 10;
const SEEDS: [u64; 4] = [0x0091_0001, 0x0091_0002, 0x0091_0003, 0x0091_0004];

pub fn run(dir: &Path) -> Result<()> {
    run_capped(dir, STEP_CAP, &SEEDS)
}

fn run_capped(dir: &Path, step_cap: u32, seeds: &[u64]) -> Result<()> {
    let corpus = corpus();
    let language = dir.join("maslow_language.safetensors");
    let facts = dir.join("maslow_v095_facts.json");
    let acts = dir.join("maslow_v097_acts.json");
    let before = std::fs::read(&language).ok();
    let before_facts = std::fs::read(&facts).ok();
    let before_acts = std::fs::read(&acts).ok();
    let mut reports = Vec::new();
    for seed in seeds {
        reports.push(train_seed(dir, &corpus, *seed, step_cap)?);
    }
    let chosen = reports.iter().min_by_key(|report| (std::cmp::Reverse(report.best_balance), report.seed)).map(|report| report.seed).unwrap_or(0);
    let known_score = score_file(dir, chosen, &corpus.known)?;
    let val_score = score_file(dir, chosen, &corpus.val)?;
    let held = score_file(dir, chosen, &corpus.held)?;
    let protocol_ok = corpus.train.len() >= 1_000
        && corpus.labels_trained()
        && corpus.disjoint()
        && corpus.unparsed()
        && corpus.fits()
        && before == std::fs::read(&language).ok()
        && before_facts == std::fs::read(&facts).ok()
        && before_acts == std::fs::read(&acts).ok()
        && reports.iter().all(|report| report.parameters == ROLE_PARAMS && report.steps > 0 && report.steps <= step_cap)
        && reports.iter().any(|report| report.seed == chosen)
        && !dir.join("maslow_v0998_structures.json").exists();
    let report = Report { protocol_ok, parameters: ROLE_PARAMS, train: corpus.train.len(), val: corpus.val.len(), held: corpus.held.len(), chosen_seed: chosen, facts_stored: 0, seeds: reports, known_score, val_score, held_out: held };
    std::fs::write(dir.join("maslow_v0998_experience.json"), serde_json::to_string_pretty(&report)?)?;
    print_report(&report);
    if protocol_ok { Ok(()) } else { anyhow::bail!("reader protocol") }
}

fn train_seed(dir: &Path, corpus: &Corpus, seed: u64, step_cap: u32) -> Result<SeedReport> {
    let mut model = TypedTransformer::with_apart(&candle_core::Device::Cpu)?;
    seed_roles(&mut model, seed)?;
    let parameters = model.parameter_count();
    let mut pools = [Vec::new(), Vec::new(), Vec::new()];
    for (index, row) in corpus.train.iter().enumerate() {
        pools[op_slot(row.target[0])].push(index);
    }
    let mut rng = StdRng::seed_from_u64(SHUFFLE_SEED);
    for pool in &mut pools {
        pool.shuffle(&mut rng);
    }
    let mut cursors = [0usize; 3];
    let mut turn = 0usize;
    let mut opt = model.optimizer(LEARNING_RATE)?;
    let mut steps = 0u32;
    let mut best_balance = 0u32;
    let mut best_step = 0u32;
    let mut best_counts = [0u32; 3];
    let mut stale = 0u32;
    let mut val_passes = 0u32;
    let path = dir.join(format!("maslow_v0998_{seed:08x}_val.safetensors"));
    while steps < step_cap {
        let mut sentences = Vec::with_capacity(BATCH);
        let mut targets = Vec::with_capacity(BATCH);
        let mut spans = Vec::with_capacity(BATCH);
        for index in take_balanced(&pools, &mut cursors, &mut turn) {
            let row = &corpus.train[index];
            sentences.push(row.sentence.as_str());
            targets.push(row.target);
            spans.push(row.spans);
        }
        let loss = model.loss_pointed_contract(&sentences, &targets, &spans, POINTER)?;
        model.backward(&loss, &mut opt)?;
        steps += 1;
        let scored = steps == 1 || steps % VAL_EVERY == 0;
        if scored {
            let known = assess(&model, &corpus.known)?;
            val_passes += 1;
            let balance = macro_balance(&known);
            if steps == 1 || balance > best_balance {
                best_balance = balance;
                best_step = steps;
                best_counts = operation_counts(&known);
                stale = 0;
                model.save_weights(&path)?;
            } else {
                stale += VAL_EVERY;
            }
            if steps % 100 == 0 {
                let assert = operation(&known, "assert");
                let negate = operation(&known, "negate");
                let query = operation(&known, "query");
                println!(
                    "  seed {seed:08x} step {steps}: known assert {}/{} negate {}/{} query {}/{} best {best_balance} val_passes {val_passes}",
                    assert.complete, assert.total, negate.complete, negate.total, query.complete, query.total
                );
            }
        }
        if stale >= PATIENCE {
            break;
        }
    }
    Ok(SeedReport {
        seed,
        parameters,
        steps,
        best_balance,
        best_step,
        best_assert: best_counts[0],
        best_query: best_counts[1],
        best_negate: best_counts[2],
        val_passes,
    })
}

fn take_balanced(pools: &[Vec<usize>; 3], cursors: &mut [usize; 3], turn: &mut usize) -> Vec<usize> {
    let mut picked = Vec::with_capacity(BATCH);
    for _ in 0..BATCH {
        let slot = *turn % 3;
        *turn += 1;
        let pool = &pools[slot];
        picked.push(pool[cursors[slot] % pool.len()]);
        cursors[slot] += 1;
    }
    picked
}

fn op_slot(op: u32) -> usize {
    match op {
        1 => 1,
        2 => 2,
        _ => 0,
    }
}

fn macro_balance(score: &SplitScore) -> u32 {
    let mut sum = 0u64;
    let mut seen = 0u64;
    for operation in &score.by_operation {
        if operation.total > 0 {
            sum += operation.complete as u64 * 1_000_000 / operation.total as u64;
            seen += 1;
        }
    }
    if seen == 0 { 0 } else { (sum / seen) as u32 }
}

fn operation<'a>(score: &'a SplitScore, name: &str) -> &'a OpScore {
    score.by_operation.iter().find(|operation| operation.operation == name).expect("operation")
}

fn operation_counts(score: &SplitScore) -> [u32; 3] {
    [operation(score, "assert").complete, operation(score, "query").complete, operation(score, "negate").complete]
}

const COLORS: [&str; 8] = ["blue", "green", "white", "black", "yellow", "gray", "orange", "dark"];

enum Verdict {
    Keep,
    Ambiguous,
    Ungrounded,
    Unfamiliar,
}

const OPERATORS: &[(&str, u32)] = &[
    ("looks", 0), ("shows", 0), ("sees", 0), ("spots", 0), ("holds", 0),
    ("skips", 2), ("shuns", 2), ("nixes", 2), ("voids", 2), ("halts", 2),
    ("which", 1), ("ask", 1), ("what", 1), ("find", 1), ("tell", 1),
];

fn established(sentence: &str) -> Result<u32, Verdict> {
    let mut cue = None;
    for word in sentence.split_whitespace() {
        if COLORS.contains(&word) || matches!(word, "sky" | "grass" | "snow" | "coal" | "sun" | "day" | "night" | "clouds" | "sunset") {
            continue;
        }
        if cue.is_some() {
            return Err(Verdict::Ambiguous);
        }
        cue = Some(word);
    }
    let Some(cue) = cue else {
        return Err(Verdict::Ambiguous);
    };
    OPERATORS.iter().find(|(name, _)| *name == cue).map(|(_, op)| *op).ok_or(Verdict::Unfamiliar)
}

fn contract(sentence: &str, pred: [u32; 5]) -> (Verdict, [u32; 5]) {
    let known = match established(sentence) {
        Ok(op) => op,
        Err(verdict) => return (verdict, pred),
    };
    let mut structural = pred;
    structural[0] = known;
    if known == 1 {
        structural[4] = 8;
    } else if pred[4] >= 8 || {
        let (start, end) = super::word_span(sentence, COLORS[pred[4] as usize]);
        end <= start
    } {
        return (Verdict::Ungrounded, pred);
    }
    if super::super::ids_to_ir(structural).is_none() {
        return (Verdict::Ambiguous, structural);
    }
    (Verdict::Keep, structural)
}

fn score_file(dir: &Path, seed: u64, rows: &[Row]) -> Result<SplitScore> {
    let mut model = TypedTransformer::with_apart(&candle_core::Device::Cpu)?;
    model.load_weights(&dir.join(format!("maslow_v0998_{seed:08x}_val.safetensors")))?;
    assess(&model, rows)
}

fn assess(model: &TypedTransformer, rows: &[Row]) -> Result<SplitScore> {
    let mut overall = Score { complete: 0, total: rows.len() as u32, op: 0, entity: 0, context: 0, value: 0 };
    let mut by_operation = [
        OpScore { operation: "assert".into(), complete: 0, op: 0, entity: 0, context: 0, value: 0, rejected: 0, labeled_other: 0, ambiguous: 0, ungrounded: 0, unfamiliar: 0, kept_wrong: 0, absent: 0, total: 0 },
        OpScore { operation: "query".into(), complete: 0, op: 0, entity: 0, context: 0, value: 0, rejected: 0, labeled_other: 0, ambiguous: 0, ungrounded: 0, unfamiliar: 0, kept_wrong: 0, absent: 0, total: 0 },
        OpScore { operation: "negate".into(), complete: 0, op: 0, entity: 0, context: 0, value: 0, rejected: 0, labeled_other: 0, ambiguous: 0, ungrounded: 0, unfamiliar: 0, kept_wrong: 0, absent: 0, total: 0 },
    ];
    for chunk in rows.chunks(32) {
        let sentences: Vec<&str> = chunk.iter().map(|row| row.sentence.as_str()).collect();
        let preds = model.classify(&sentences)?;
        for (row, pred) in chunk.iter().zip(preds) {
            let (verdict, structural) = contract(&row.sentence, pred);
            let operation = &mut by_operation[op_slot(row.target[0])];
            operation.total += 1;
            if row.target[0] == 1 && pred[0] != 1 {
                operation.labeled_other += 1;
            }
            if pred[0] == row.target[0] {
                overall.op += 1;
                operation.op += 1;
            }
            if pred[1] == row.target[1] {
                overall.entity += 1;
                operation.entity += 1;
            }
            if pred[3] == row.target[3] {
                overall.context += 1;
                operation.context += 1;
            }
            if pred[4] == row.target[4] {
                overall.value += 1;
                operation.value += 1;
            }
            match verdict {
                Verdict::Ambiguous => operation.ambiguous += 1,
                Verdict::Ungrounded => operation.ungrounded += 1,
                Verdict::Unfamiliar => operation.unfamiliar += 1,
                Verdict::Keep if structural == row.target => {
                    overall.complete += 1;
                    operation.complete += 1;
                    if structural[4] == 8 {
                        operation.absent += 1;
                    }
                }
                Verdict::Keep => operation.kept_wrong += 1,
            }
            operation.rejected = operation.ambiguous + operation.ungrounded + operation.unfamiliar;
        }
    }
    Ok(SplitScore { overall, by_operation: by_operation.into_iter().filter(|score| score.total > 0).collect() })
}

struct Corpus {
    train: Vec<Row>,
    known: Vec<Row>,
    val: Vec<Row>,
    held: Vec<Row>,
}

impl Corpus {
    fn labels_trained(&self) -> bool {
        let contexts: BTreeSet<_> = self.train.iter().map(|row| row.target[3]).collect();
        let entities: BTreeSet<_> = self.train.iter().map(|row| row.target[1]).collect();
        let operations: BTreeSet<_> = self.train.iter().map(|row| row.target[0]).collect();
        let values: BTreeSet<_> = self.train.iter().map(|row| row.target[4]).collect();
        (0..4).all(|id| contexts.contains(&id)) && (0..5).all(|id| entities.contains(&id)) && (0..3).all(|id| operations.contains(&id)) && (0..9).all(|id| values.contains(&id))
    }

    fn disjoint(&self) -> bool {
        let train: BTreeSet<_> = self.train.iter().map(|row| row.sentence.as_str()).collect();
        let known: BTreeSet<_> = self.known.iter().map(|row| row.sentence.as_str()).collect();
        let val: BTreeSet<_> = self.val.iter().map(|row| row.sentence.as_str()).collect();
        self.held.iter().all(|row| !train.contains(row.sentence.as_str()) && !known.contains(row.sentence.as_str()) && !val.contains(row.sentence.as_str()))
            && self.val.iter().all(|row| !train.contains(row.sentence.as_str()) && !known.contains(row.sentence.as_str()))
            && self.known.iter().all(|row| !train.contains(row.sentence.as_str()))
            && train.len() == self.train.len()
    }

    fn fits(&self) -> bool {
        self.train.iter().chain(&self.known).chain(&self.val).chain(&self.held).all(|row| row.sentence.len() <= 32 && row.sentence.len() > 0)
    }

    fn unparsed(&self) -> bool {
        self.train.iter().chain(&self.known).chain(&self.val).chain(&self.held).all(|row| super::rust_parse(&row.sentence).is_none())
    }
}

struct Row {
    sentence: String,
    target: [u32; 5],
    spans: [(usize, usize); 3],
}

fn corpus() -> Corpus {
    let mut train = Vec::new();
    let mut known = Vec::new();
    let mut val = Vec::new();
    let mut held = Vec::new();
    for form in FORMS {
        for entity in [Entity::Sky, Entity::Grass, Entity::Snow, Entity::Coal, Entity::Sun] {
            for ctx in [Ctx::ClearDay, Ctx::Night, Ctx::Overcast, Ctx::Sunset] {
                let values: &[Option<Value>] = if form.kind == Op::Query {
                    &[None]
                } else {
                    &[Some(Value::Blue), Some(Value::Green), Some(Value::White), Some(Value::Black), Some(Value::Yellow), Some(Value::Gray), Some(Value::Orange), Some(Value::Dark)]
                };
                for value in values {
                    let row = render(&form, entity, ctx, *value);
                    let bucket = match form.place {
                        Place::Held => &mut held,
                        Place::Val => &mut val,
                        Place::Known => &mut known,
                        Place::Train => &mut train,
                    };
                    bucket.push(row);
                }
            }
        }
    }
    Corpus { train, known, val, held }
}

fn render(form: &Form, entity: Entity, ctx: Ctx, value: Option<Value>) -> Row {
    let entity_word = match entity {
        Entity::Sky => "sky",
        Entity::Grass => "grass",
        Entity::Snow => "snow",
        Entity::Coal => "coal",
        Entity::Sun => "sun",
    };
    let when = match ctx {
        Ctx::ClearDay => "day",
        Ctx::Night => "night",
        Ctx::Overcast => "clouds",
        Ctx::Sunset => "sunset",
    };
    let color = match value {
        Some(Value::Blue) => "blue",
        Some(Value::Green) => "green",
        Some(Value::White) => "white",
        Some(Value::Black) => "black",
        Some(Value::Yellow) => "yellow",
        Some(Value::Gray) => "gray",
        Some(Value::Orange) => "orange",
        Some(Value::Dark) => "dark",
        None => "",
    };
    let sentence = form.template.replace("{e}", entity_word).replace("{w}", when).replace("{v}", color).replace("{c}", form.cue);
    let spans = [super::word_span(&sentence, entity_word), super::word_span(&sentence, when), super::word_span(&sentence, color)];
    Row { sentence, target: label_ids(Ir { op: form.kind, entity, ctx, value }), spans }
}

struct Form {
    kind: Op,
    template: &'static str,
    cue: &'static str,
    place: Place,
}

const VALUE_FRAME: &str = "{e} {c} {v} {w}";
const QUERY_FRAME: &str = "{c} {e} {w}";

const fn form(kind: Op, cue: &'static str, place: Place) -> Form {
    Form {
        kind,
        template: match kind {
            Op::Query => QUERY_FRAME,
            Op::Assert | Op::Negate => VALUE_FRAME,
        },
        cue,
        place,
    }
}

enum Place {
    Train,
    Known,
    Val,
    Held,
}

const FORMS: [Form; 21] = [
    form(Op::Assert, "looks", Place::Train),
    form(Op::Assert, "shows", Place::Train),
    form(Op::Assert, "sees", Place::Train),
    form(Op::Assert, "spots", Place::Train),
    form(Op::Assert, "holds", Place::Known),
    form(Op::Assert, "marks", Place::Val),
    form(Op::Assert, "seems", Place::Held),
    form(Op::Negate, "skips", Place::Train),
    form(Op::Negate, "shuns", Place::Train),
    form(Op::Negate, "nixes", Place::Train),
    form(Op::Negate, "voids", Place::Train),
    form(Op::Negate, "halts", Place::Known),
    form(Op::Negate, "never", Place::Val),
    form(Op::Negate, "refuses", Place::Held),
    form(Op::Query, "which", Place::Train),
    form(Op::Query, "ask", Place::Train),
    form(Op::Query, "what", Place::Train),
    form(Op::Query, "find", Place::Train),
    form(Op::Query, "tell", Place::Known),
    form(Op::Query, "shade", Place::Val),
    form(Op::Query, "name", Place::Held),
];

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    parameters: usize,
    train: usize,
    val: usize,
    held: usize,
    chosen_seed: u64,
    facts_stored: usize,
    seeds: Vec<SeedReport>,
    known_score: SplitScore,
    val_score: SplitScore,
    held_out: SplitScore,
}

#[derive(Serialize)]
struct SeedReport {
    seed: u64,
    parameters: usize,
    steps: u32,
    best_balance: u32,
    best_step: u32,
    best_assert: u32,
    best_query: u32,
    best_negate: u32,
    val_passes: u32,
}

#[derive(Clone, Serialize)]
struct Score {
    complete: u32,
    total: u32,
    op: u32,
    entity: u32,
    context: u32,
    value: u32,
}

#[derive(Clone, Serialize)]
struct SplitScore {
    overall: Score,
    by_operation: Vec<OpScore>,
}

#[derive(Clone, Serialize)]
struct OpScore {
    operation: String,
    complete: u32,
    op: u32,
    entity: u32,
    context: u32,
    value: u32,
    rejected: u32,
    labeled_other: u32,
    ambiguous: u32,
    ungrounded: u32,
    unfamiliar: u32,
    kept_wrong: u32,
    absent: u32,
    total: u32,
}

fn print_report(report: &Report) {
    println!("=== READER v0.9.9.8 ===");
    println!("Stage 1. The v0.9.4.7 block is unchanged. Parameters {}. Pointer weight 0.50.", report.parameters);
    println!("Train {}. Validation {}. Held-out wording {}. Facts stored {}.", report.train, report.val, report.held, report.facts_stored);
    println!("An established operator supplies the action. An unfamiliar cue is refused.");
    for seed in &report.seeds {
        println!(
            "  seed {:08x} steps {} best balance {} assert {} query {} negate {} at step {} val_passes {}",
            seed.seed, seed.steps, seed.best_balance, seed.best_assert, seed.best_query, seed.best_negate, seed.best_step, seed.val_passes
        );
    }
    println!("Chosen seed {:08x} by known operators. An unfamiliar cue did not rank it.", report.chosen_seed);
    print_split("Known", &report.known_score);
    print_split("Validation", &report.val_score);
    print_split("Held-out", &report.held_out);
    print_outcomes("Known", &report.known_score);
    print_outcomes("Validation", &report.val_score);
    print_outcomes("Held-out", &report.held_out);
    println!("The held-out score did not choose the seed. No fact was stored. The ledger was not read.");
    println!("A kept action came from the operator table. A color word did not supply one.");
    if report.protocol_ok {
        println!("PASS: the reader protocol held. A score is not a promotion.");
        println!("v0.9.4.7 stays the leading reader. This is not a 99.4% result.");
    } else {
        println!("FAIL: the reader protocol did not hold.");
    }
}

fn print_split(label: &str, score: &SplitScore) {
    println!(
        "{label} complete {}/{} value {}/{}.",
        score.overall.complete, score.overall.total, score.overall.value, score.overall.total
    );
    for operation in &score.by_operation {
        println!(
            "  {} complete {}/{} op {} entity {} context {} value {} ambiguous {} ungrounded {} unfamiliar {} kept_wrong {} absent {} label_other {}.",
            operation.operation, operation.complete, operation.total, operation.op, operation.entity, operation.context, operation.value, operation.ambiguous, operation.ungrounded, operation.unfamiliar, operation.kept_wrong, operation.absent, operation.labeled_other
        );
    }
}

fn print_outcomes(name: &str, score: &SplitScore) {
    let correct: u32 = score.by_operation.iter().map(|operation| operation.complete).sum();
    let refused: u32 = score.by_operation.iter().map(|operation| operation.rejected).sum();
    let kept_wrong: u32 = score.by_operation.iter().map(|operation| operation.kept_wrong).sum();
    println!("{name} outcomes correct {correct} refused {refused} kept_wrong {kept_wrong}.");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_one_trains_wording_and_stores_no_fact() {
        let built = corpus();
        assert!(built.train.len() >= 1_000);
        assert!(built.disjoint());
        assert!(built.fits());
        assert!(built.unparsed());
        assert!(built.train.iter().any(|row| row.target[0] == 0));
        assert!(built.train.iter().any(|row| row.target[0] == 1));
        assert!(built.train.iter().any(|row| row.target[0] == 2));
        assert!(built.labels_trained());
        assert!(built.train.iter().any(|row| row.sentence.contains("sunset")));
        assert!(built.val.iter().any(|row| row.target[0] == 0 && row.sentence.contains("marks")));
        assert!(built.val.iter().any(|row| row.target[0] == 2 && row.sentence.contains("never")));
        assert!(built.val.iter().any(|row| row.target[0] == 1 && row.sentence.contains("shade")));
        assert!(built.held.iter().any(|row| row.sentence == "sky seems blue day"));
        assert!(built.held.iter().any(|row| row.sentence == "name sky day"));
        assert!(built.held.iter().any(|row| row.sentence == "sky refuses blue day"));
        assert!(built.train.iter().any(|row| row.sentence == "sky looks blue day"));
        assert!(built.train.iter().any(|row| row.sentence == "which sky day"));
        assert!(built.train.iter().any(|row| row.sentence == "sky skips blue day"));
        assert!(built.train.iter().chain(&built.known).chain(&built.val).chain(&built.held).all(|row| {
            let words: Vec<_> = row.sentence.split_whitespace().collect();
            if row.target[0] == 1 {
                words.len() == 3
            } else {
                words.len() == 4 && words[0] != words[2]
            }
        }));
        assert!(built.known.iter().any(|row| row.sentence == "sky holds blue day"));
        assert!(built.train.iter().all(|row| !row.sentence.split_whitespace().any(|word| matches!(word, "holds" | "halts" | "tell" | "marks" | "never" | "shade" | "seems" | "refuses" | "name"))));
        let (kept, structural) = contract("which sky day", [0, 0, 0, 0, 3]);
        assert!(matches!(kept, Verdict::Keep));
        assert_eq!(structural[0], 1);
        assert_eq!(structural[4], 8);
        let (kept, structural) = contract("sky looks blue day", [1, 0, 0, 0, 0]);
        assert!(matches!(kept, Verdict::Keep));
        assert_eq!(structural[0], 0);
        assert!(matches!(contract("sky refuses blue day", [2, 0, 0, 0, 0]).0, Verdict::Unfamiliar));
        assert!(matches!(contract("sky seems blue day", [0, 0, 0, 0, 0]).0, Verdict::Unfamiliar));
        assert!(matches!(contract("name sky day", [1, 0, 0, 0, 8]).0, Verdict::Unfamiliar));
        assert!(matches!(contract("which sky by day", [1, 0, 0, 0, 8]).0, Verdict::Ambiguous));
        assert!(matches!(contract("sky looks blue day", [0, 0, 0, 0, 1]).0, Verdict::Ungrounded));
        let sun = built.train.iter().find(|row| row.sentence.contains("sunset") && row.sentence.contains(" sun ") == false && row.target[1] != 4).unwrap();
        assert_ne!(super::super::word_span(&sun.sentence, "sun"), (sun.sentence.find("sun").unwrap(), sun.sentence.find("sun").unwrap() + 3));
        let pools = [vec![10usize], vec![11], vec![12]];
        let mut cursors = [0usize; 3];
        let mut turn = 0usize;
        let mut counts = [0u32; 3];
        for _ in 0..3 {
            for id in take_balanced(&pools, &mut cursors, &mut turn) {
                counts[id - 10] += 1;
            }
        }
        assert_eq!(counts, [8, 8, 8]);
        assert!(super::super::super::ids_to_ir([1, 0, 0, 0, 0]).is_none());
        assert!(super::super::super::ids_to_ir([0, 0, 0, 0, 8]).is_none());
        assert!(super::super::super::ids_to_ir([1, 0, 0, 0, 8]).is_some());
        let apart = TypedTransformer::with_apart(&candle_core::Device::Cpu).unwrap();
        let local = TypedTransformer::with_local(&candle_core::Device::Cpu).unwrap();
        assert_eq!(apart.parameter_count(), local.parameter_count());
        assert!(apart.op_apart);
        assert!(!apart.op_local);
        let dir = std::env::temp_dir().join(format!("maslow_v0998_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("maslow_language.safetensors"), b"weights").unwrap();
        std::fs::write(dir.join("maslow_v095_facts.json"), b"ledger").unwrap();
        run_capped(&dir, 1, &[0x0091_0001]).unwrap();
        assert_eq!(std::fs::read(dir.join("maslow_language.safetensors")).unwrap(), b"weights");
        assert_eq!(std::fs::read(dir.join("maslow_v095_facts.json")).unwrap(), b"ledger");
        assert!(!dir.join("maslow_v0998_structures.json").exists());
        assert!(dir.join("maslow_v0998_00910001_val.safetensors").is_file());
        let saved = std::fs::read_to_string(dir.join("maslow_v0998_experience.json")).unwrap();
        let parsed: serde_json::Value = serde_json::from_str(&saved).unwrap();
        for operation in parsed["held_out"]["by_operation"].as_array().unwrap() {
            let accounted = operation["complete"].as_u64().unwrap() + operation["rejected"].as_u64().unwrap() + operation["kept_wrong"].as_u64().unwrap();
            assert_eq!(accounted, operation["total"].as_u64().unwrap());
        }
        assert!(saved.contains("\"val_passes\": 1"));
        assert!(saved.contains("\"facts_stored\": 0"));
        assert!(!saved.contains("night snow is white"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
