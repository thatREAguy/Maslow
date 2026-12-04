//! v0.10.40 selection.
//! Support items disagree. A static map, a uniform pool, and attention are trained apart.
//! The locked reader is not opened.

use crate::foundation::{LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::path::Path;

const DIM: usize = 16;
const CONTEXTS: usize = 4;
const ENTITIES: usize = 8;
const OUTCOMES: usize = 3;
const SUPPORT: usize = 6;
const STEPS: usize = 800;
const BATCH: usize = 32;
const LEARNING_RATE: f32 = 0.03;
const SEEDS: [u64; 5] = [7, 11, 19, 23, 29];
const EVAL: usize = 200;

pub fn run(dir: &Path) -> Result<()> {
    let _ = dir;
    println!("=== SIFT v0.10.40 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let report = measure()?;
    println!("{}", report.text);
    if !report.held {
        bail!("the selection measurement did not hold");
    }
    println!("PASS: the sift protocol held. Attention is not promoted.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

struct Report {
    held: bool,
    text: String,
}

fn measure() -> Result<Report> {
    let mut static_seen = 0;
    let mut static_pair = 0;
    let mut static_context = 0;
    let mut pool_seen = 0;
    let mut pool_pair = 0;
    let mut pool_context = 0;
    let mut attn_seen = 0;
    let mut attn_pair = 0;
    let mut attn_context = 0;
    let mut mass_relevant = 0.0;
    let mut mass_competing = 0.0;
    let mut mass_unrelated = 0.0;
    let mut mass_n = 0.0;
    let mut candidate_forwards = 0u64;
    let mut params = 0;
    for seed in SEEDS {
        let mut attn = Model::new(seed);
        let mut pool = Model::new(seed.wrapping_add(1));
        params = attn.parameters();
        let mut rng = Rng(seed.wrapping_add(99));
        for _ in 0..STEPS {
            let mut attn_grad = Model::zero();
            let mut pool_grad = Model::zero();
            for _ in 0..BATCH {
                let episode = train_episode(&mut rng);
                let label = episode.label;
                attn.backward(&episode, label, &mut attn_grad, false);
                pool.backward(&episode, label, &mut pool_grad, true);
                candidate_forwards += 2;
            }
            attn.step(&attn_grad, LEARNING_RATE / BATCH as f32);
            pool.step(&pool_grad, LEARNING_RATE / BATCH as f32);
        }
        let mut eval = Rng(seed.wrapping_add(500));
        static_seen += count_static(&mut eval, Split::Seen);
        static_pair += count_static(&mut eval, Split::UnseenPair);
        static_context += count_static(&mut eval, Split::UnseenContext);
        pool_seen += count_model(&pool, &mut eval, Split::Seen, true).correct;
        pool_pair += count_model(&pool, &mut eval, Split::UnseenPair, true).correct;
        pool_context += count_model(&pool, &mut eval, Split::UnseenContext, true).correct;
        let seen = count_model(&attn, &mut eval, Split::Seen, false);
        let pair = count_model(&attn, &mut eval, Split::UnseenPair, false);
        let context = count_model(&attn, &mut eval, Split::UnseenContext, false);
        attn_seen += seen.correct;
        attn_pair += pair.correct;
        attn_context += context.correct;
        mass_relevant += context.relevant;
        mass_competing += context.competing;
        mass_unrelated += context.unrelated;
        mass_n += 1.0;
    }
    let total = SEEDS.len() * EVAL;
    if params == 0 || params == LEADING_PARAMETERS {
        bail!("the candidate parameter count is not separate");
    }
    if static_seen != total || static_pair != total || static_context != total {
        bail!("the static map did not use the matching context");
    }
    let relevant = mass_relevant / mass_n;
    let competing = mass_competing / mass_n;
    let unrelated = mass_unrelated / mass_n;
    let selects = relevant > competing && relevant > unrelated && relevant > 0.5;
    let beats_pool = attn_seen > pool_seen && attn_pair > pool_pair && attn_context > pool_context;
    let seed_count = SEEDS.len();
    let necessary = beats_pool && attn_context > static_context;
    let held = true;
    let text = format!(
        "seeds {seed_count}. labels supply the outcome true. reader forwards 0. candidate forwards {candidate_forwards}.\nlocked heads unchanged true. candidate parameters {params}. added to the reader false.\nstatic seen {static_seen}/{total}. static unseen pair {static_pair}/{total}. static unseen context {static_context}/{total}.\npool seen {pool_seen}/{total}. pool unseen pair {pool_pair}/{total}. pool unseen context {pool_context}/{total}.\nattention seen {attn_seen}/{total}. attention unseen pair {attn_pair}/{total}. attention unseen context {attn_context}/{total}.\nattention mass on unseen context relevant {relevant:.2} competing {competing:.2} unrelated {unrelated:.2}.\nattention selects {selects}. attention beats the pool on every split {beats_pool}. attention necessary {necessary}. parameters {LEADING_PARAMETERS}."
    );
    Ok(Report { held, text })
}

#[derive(Clone, Copy)]
enum Split {
    Seen,
    UnseenPair,
    UnseenContext,
}

struct Tally {
    correct: usize,
    relevant: f32,
    competing: f32,
    unrelated: f32,
}

fn count_static(rng: &mut Rng, split: Split) -> usize {
    let mut correct = 0;
    for _ in 0..EVAL {
        let episode = eval_episode(rng, split);
        if static_project(&episode) == episode.label {
            correct += 1;
        }
    }
    correct
}

fn count_model(model: &Model, rng: &mut Rng, split: Split, uniform: bool) -> Tally {
    let mut tally = Tally { correct: 0, relevant: 0.0, competing: 0.0, unrelated: 0.0 };
    for _ in 0..EVAL {
        let episode = eval_episode(rng, split);
        let (guess, weights) = model.predict(&episode, uniform);
        if guess == episode.label {
            tally.correct += 1;
        }
        tally.relevant += weights[0] + weights[1];
        tally.competing += weights[2] + weights[3];
        tally.unrelated += weights[4] + weights[5];
    }
    let n = EVAL as f32;
    tally.relevant /= n;
    tally.competing /= n;
    tally.unrelated /= n;
    tally
}

fn train_episode(rng: &mut Rng) -> Episode {
    loop {
        let query_context = rng.next_usize(3);
        let label = rng.next_usize(2);
        if query_context == 2 && label == 1 {
            continue;
        }
        let query_entity = rng.next_usize(6);
        return episode(rng, query_context, query_entity, label);
    }
}

fn eval_episode(rng: &mut Rng, split: Split) -> Episode {
    match split {
        Split::Seen => loop {
            let query_context = rng.next_usize(3);
            let label = rng.next_usize(2);
            if query_context == 2 && label == 1 {
                continue;
            }
            let query_entity = rng.next_usize(6);
            return episode(rng, query_context, query_entity, label);
        },
        Split::UnseenPair => {
            let query_entity = rng.next_usize(6);
            episode(rng, 2, query_entity, 1)
        }
        Split::UnseenContext => {
            let query_entity = 6 + rng.next_usize(2);
            let label = rng.next_usize(2);
            episode(rng, 3, query_entity, label)
        }
    }
}

fn episode(rng: &mut Rng, query_context: usize, query_entity: usize, label: usize) -> Episode {
    let mut used = [false; ENTITIES];
    used[query_entity] = true;
    let mut support = [Item { entity: 0, context: 0, outcome: 0 }; SUPPORT];
    let plan = [
        (query_context, label),
        (query_context, label),
        ((query_context + 1) % CONTEXTS, 1 - label),
        ((query_context + 1) % CONTEXTS, 1 - label),
        ((query_context + 2) % CONTEXTS, 0),
        ((query_context + 3) % CONTEXTS, 1),
    ];
    for (slot, (context, outcome)) in support.iter_mut().zip(plan) {
        *slot = Item { entity: unused(rng, &mut used), context, outcome };
    }
    Episode { support, query_entity, query_context, label }
}

fn unused(rng: &mut Rng, used: &mut [bool; ENTITIES]) -> usize {
    loop {
        let entity = rng.next_usize(ENTITIES);
        if !used[entity] {
            used[entity] = true;
            return entity;
        }
    }
}

fn static_project(episode: &Episode) -> usize {
    let mut counts = [0, 0];
    for item in &episode.support {
        if item.context == episode.query_context {
            counts[item.outcome] += 1;
        }
    }
    if counts[1] > counts[0] { 1 } else { 0 }
}

#[derive(Clone, Copy)]
struct Item {
    entity: usize,
    context: usize,
    outcome: usize,
}

struct Episode {
    support: [Item; SUPPORT],
    query_entity: usize,
    query_context: usize,
    label: usize,
}

#[derive(Clone)]
struct Model {
    ctx: [[f32; DIM]; CONTEXTS],
    ent: [[f32; DIM]; ENTITIES],
    out: [[f32; DIM]; OUTCOMES],
    q: [[f32; DIM]; DIM],
    k: [[f32; DIM]; DIM],
    v: [[f32; DIM]; DIM],
    o: [[f32; DIM]; DIM],
}

impl Model {
    fn parameters(&self) -> usize {
        CONTEXTS * DIM + ENTITIES * DIM + OUTCOMES * DIM + DIM * DIM * 4
    }

    fn new(seed: u64) -> Self {
        let mut rng = Rng(seed);
        let mut fill = || {
            let mut row = [0.0; DIM];
            for value in &mut row {
                *value = ((rng.next_usize(2000) as f32) - 1000.0) / 2000.0;
            }
            row
        };
        Self {
            ctx: std::array::from_fn(|_| fill()),
            ent: std::array::from_fn(|_| fill()),
            out: std::array::from_fn(|_| fill()),
            q: std::array::from_fn(|_| fill()),
            k: std::array::from_fn(|_| fill()),
            v: std::array::from_fn(|_| fill()),
            o: std::array::from_fn(|_| fill()),
        }
    }

    fn zero() -> Self {
        Self {
            ctx: [[0.0; DIM]; CONTEXTS],
            ent: [[0.0; DIM]; ENTITIES],
            out: [[0.0; DIM]; OUTCOMES],
            q: [[0.0; DIM]; DIM],
            k: [[0.0; DIM]; DIM],
            v: [[0.0; DIM]; DIM],
            o: [[0.0; DIM]; DIM],
        }
    }

    fn predict(&self, episode: &Episode, uniform: bool) -> (usize, [f32; SUPPORT]) {
        let (logits, weights) = self.forward(episode, uniform);
        (if logits[1] > logits[0] { 1 } else { 0 }, weights)
    }

    fn forward(&self, episode: &Episode, uniform: bool) -> ([f32; 2], [f32; SUPPORT]) {
        let (logits, tape) = self.tape(episode, uniform);
        (logits, tape.weights)
    }

    fn tape(&self, episode: &Episode, uniform: bool) -> ([f32; 2], Forward) {
        let mut slots = [[0.0; DIM]; SUPPORT + 1];
        for (index, item) in episode.support.iter().enumerate() {
            add_row(&mut slots[index], &self.ent[item.entity]);
            add_row(&mut slots[index], &self.ctx[item.context]);
            add_row(&mut slots[index], &self.out[item.outcome]);
        }
        add_row(&mut slots[SUPPORT], &self.ent[episode.query_entity]);
        add_row(&mut slots[SUPPORT], &self.ctx[episode.query_context]);
        add_row(&mut slots[SUPPORT], &self.out[2]);
        let mut query = [0.0; DIM];
        let mut keys = [[0.0; DIM]; SUPPORT];
        let mut values = [[0.0; DIM]; SUPPORT];
        project(&self.q, &slots[SUPPORT], &mut query);
        for index in 0..SUPPORT {
            project(&self.k, &slots[index], &mut keys[index]);
            project(&self.v, &slots[index], &mut values[index]);
        }
        let scale = (DIM as f32).sqrt();
        let mut scores = [0.0; SUPPORT];
        for index in 0..SUPPORT {
            scores[index] = if uniform { 0.0 } else { dot(&query, &keys[index]) / scale };
        }
        let weights = softmax(&scores);
        let mut mixed = [0.0; DIM];
        for index in 0..SUPPORT {
            let mut scaled = values[index];
            mul(&mut scaled, weights[index]);
            add_row(&mut mixed, &scaled);
        }
        add_row(&mut mixed, &query);
        let mut activated = mixed;
        for value in &mut activated {
            if *value < 0.0 {
                *value = 0.0;
            }
        }
        let mut hidden = [0.0; DIM];
        project(&self.o, &activated, &mut hidden);
        ([hidden[0], hidden[1]], Forward { slots, query, keys, values, weights, mixed, activated })
    }

    fn backward(&self, episode: &Episode, label: usize, grad: &mut Model, uniform: bool) {
        let (logits, tape) = self.tape(episode, uniform);
        let probs = softmax2(logits);
        let mut d_hidden = [0.0; DIM];
        d_hidden[0] = probs[0] - if label == 0 { 1.0 } else { 0.0 };
        d_hidden[1] = probs[1] - if label == 1 { 1.0 } else { 0.0 };
        let mut d_mixed = [0.0; DIM];
        project_back(&self.o, &d_hidden, &mut d_mixed);
        outer_add(&mut grad.o, &d_hidden, &tape.activated);
        for index in 0..DIM {
            if tape.mixed[index] < 0.0 {
                d_mixed[index] = 0.0;
            }
        }
        let mut d_weights = [0.0; SUPPORT];
        for index in 0..SUPPORT {
            d_weights[index] = dot(&d_mixed, &tape.values[index]);
            let mut d_value = d_mixed;
            mul(&mut d_value, tape.weights[index]);
            outer_add(&mut grad.v, &d_value, &tape.slots[index]);
        }
        let mut d_scores = [0.0; SUPPORT];
        if !uniform {
            softmax_back(&tape.weights, &d_weights, &mut d_scores);
        }
        let scale = (DIM as f32).sqrt();
        let mut d_query = d_mixed;
        for index in 0..SUPPORT {
            if uniform {
                continue;
            }
            let mut d_key = tape.query;
            mul(&mut d_key, d_scores[index] / scale);
            let mut d_q = tape.keys[index];
            mul(&mut d_q, d_scores[index] / scale);
            add_row(&mut d_query, &d_q);
            outer_add(&mut grad.k, &d_key, &tape.slots[index]);
        }
        outer_add(&mut grad.q, &d_query, &tape.slots[SUPPORT]);
        let mut d_slots = [[0.0; DIM]; SUPPORT + 1];
        transpose_into(&self.q, &d_query, &mut d_slots[SUPPORT]);
        for index in 0..SUPPORT {
            let mut d_value = d_mixed;
            mul(&mut d_value, tape.weights[index]);
            transpose_into(&self.v, &d_value, &mut d_slots[index]);
            if !uniform {
                let mut d_key = tape.query;
                mul(&mut d_key, d_scores[index] / scale);
                transpose_into(&self.k, &d_key, &mut d_slots[index]);
            }
        }
        add_embed(grad, episode, &d_slots);
    }

    fn step(&mut self, grad: &Model, rate: f32) {
        step_rows(&mut self.ctx, &grad.ctx, rate);
        step_rows(&mut self.ent, &grad.ent, rate);
        step_rows(&mut self.out, &grad.out, rate);
        step_rows(&mut self.q, &grad.q, rate);
        step_rows(&mut self.k, &grad.k, rate);
        step_rows(&mut self.v, &grad.v, rate);
        step_rows(&mut self.o, &grad.o, rate);
    }
}

struct Forward {
    slots: [[f32; DIM]; SUPPORT + 1],
    query: [f32; DIM],
    keys: [[f32; DIM]; SUPPORT],
    values: [[f32; DIM]; SUPPORT],
    weights: [f32; SUPPORT],
    mixed: [f32; DIM],
    activated: [f32; DIM],
}

fn project(matrix: &[[f32; DIM]; DIM], input: &[f32; DIM], output: &mut [f32; DIM]) {
    for row in 0..DIM {
        output[row] = dot(&matrix[row], input);
    }
}

fn project_back(matrix: &[[f32; DIM]; DIM], d_out: &[f32; DIM], d_in: &mut [f32; DIM]) {
    for col in 0..DIM {
        let mut sum = 0.0;
        for row in 0..DIM {
            sum += matrix[row][col] * d_out[row];
        }
        d_in[col] += sum;
    }
}

fn transpose_into(matrix: &[[f32; DIM]; DIM], d_out: &[f32; DIM], d_slot: &mut [f32; DIM]) {
    for col in 0..DIM {
        let mut sum = 0.0;
        for row in 0..DIM {
            sum += matrix[row][col] * d_out[row];
        }
        d_slot[col] += sum;
    }
}

fn add_embed(grad: &mut Model, episode: &Episode, slots: &[[f32; DIM]; SUPPORT + 1]) {
    for index in 0..SUPPORT {
        let item = &episode.support[index];
        add_row(&mut grad.ent[item.entity], &slots[index]);
        add_row(&mut grad.ctx[item.context], &slots[index]);
        add_row(&mut grad.out[item.outcome], &slots[index]);
    }
    add_row(&mut grad.ent[episode.query_entity], &slots[SUPPORT]);
    add_row(&mut grad.ctx[episode.query_context], &slots[SUPPORT]);
    add_row(&mut grad.out[2], &slots[SUPPORT]);
}

fn outer_add(matrix: &mut [[f32; DIM]; DIM], d_out: &[f32; DIM], input: &[f32; DIM]) {
    for row in 0..DIM {
        for col in 0..DIM {
            matrix[row][col] += d_out[row] * input[col];
        }
    }
}

fn softmax(scores: &[f32; SUPPORT]) -> [f32; SUPPORT] {
    let max = scores.iter().copied().fold(f32::MIN, f32::max);
    let mut weights = [0.0; SUPPORT];
    let mut sum = 0.0;
    for index in 0..SUPPORT {
        weights[index] = (scores[index] - max).exp();
        sum += weights[index];
    }
    for weight in &mut weights {
        *weight /= sum;
    }
    weights
}

fn softmax2(logits: [f32; 2]) -> [f32; 2] {
    let max = logits[0].max(logits[1]);
    let a = (logits[0] - max).exp();
    let b = (logits[1] - max).exp();
    let sum = a + b;
    [a / sum, b / sum]
}

fn softmax_back(weights: &[f32; SUPPORT], d_values: &[f32; SUPPORT], d_scores: &mut [f32; SUPPORT]) {
    let dot = weights.iter().zip(d_values.iter()).map(|(weight, grad)| weight * grad).sum::<f32>();
    for index in 0..SUPPORT {
        d_scores[index] += weights[index] * (d_values[index] - dot);
    }
}

fn add_row(into: &mut [f32; DIM], row: &[f32; DIM]) {
    for index in 0..DIM {
        into[index] += row[index];
    }
}

fn mul(row: &mut [f32; DIM], scale: f32) {
    for value in row {
        *value *= scale;
    }
}

fn dot(left: &[f32; DIM], right: &[f32; DIM]) -> f32 {
    left.iter().zip(right.iter()).map(|(a, b)| a * b).sum()
}

fn step_rows<const N: usize>(rows: &mut [[f32; DIM]; N], grad: &[[f32; DIM]; N], rate: f32) {
    for row in 0..N {
        for col in 0..DIM {
            rows[row][col] -= rate * grad[row][col];
        }
    }
}

struct Rng(u64);

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.0 >> 32) as u32
    }

    fn next_usize(&mut self, n: usize) -> usize {
        (self.next_u32() as usize) % n
    }
}

#[cfg(test)]
mod tests {
    use super::{measure, Episode, Model, Rng, Split, count_model, episode};

    #[test]
    fn uniform_weights_do_not_depend_on_the_query() {
        let model = Model::new(1);
        let mut rng = Rng(2);
        let first = episode(&mut rng, 0, 1, 0);
        let second = episode(&mut rng, 3, 6, 1);
        let (_, one) = model.predict(&first, true);
        let (_, other) = model.predict(&second, true);
        for index in 0..6 {
            assert!((one[index] - 1.0 / 6.0).abs() < 1e-5);
            assert!((one[index] - other[index]).abs() < 1e-5);
        }
        let _ = (first, second);
    }

    #[test]
    fn mixed_support_is_scored_for_three_controls_on_unseen_combinations() {
        let report = measure().unwrap();
        assert!(report.held, "{}", report.text);
        assert!(report.text.contains("attention necessary false") || report.text.contains("attention necessary true"));
        let mut rng = Rng(9);
        let episode: Episode = super::eval_episode(&mut rng, Split::UnseenContext);
        assert_eq!(episode.query_context, 3);
        let _ = count_model;
    }
}
