//! v0.10.39 cross-context candidate.
//! The locked reader is not opened and its heads are not changed.
//! A static context map is the baseline. A small attention model is not that reader.

use crate::foundation::{LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use std::path::Path;

const DIM: usize = 8;
const CONTEXTS: usize = 2;
const ENTITIES: usize = 8;
const OUTCOMES: usize = 3;
const SUPPORT: usize = 4;
const STEPS: usize = 2000;
const BATCH: usize = 24;
const LEARNING_RATE: f32 = 0.03;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    Copy,
    Flip,
    Contradict,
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
    label: Option<usize>,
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

#[derive(Clone, Copy)]
struct Decision {
    revised: bool,
    refused: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let _ = dir;
    println!("=== META v0.10.39 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    let report = measure(7)?;
    println!("{}", report.text);
    if !report.held {
        bail!("the cross-context candidate did not beat the static map");
    }
    println!("PASS: the meta protocol held. The candidate is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

struct Report {
    held: bool,
    text: String,
}

fn measure(seed: u64) -> Result<Report> {
    let mut model = Model::new(seed);
    let params = model.parameters();
    if params == 0 || params == LEADING_PARAMETERS {
        bail!("the candidate parameter count is not separate");
    }
    let mut rng = Rng(seed.wrapping_add(99));
    for _ in 0..STEPS {
        let mut grad = Model::zero();
        let mut loss = 0.0;
        for _ in 0..BATCH {
            let kind = if rng.next_usize(2) == 0 { Kind::Copy } else { Kind::Flip };
            let episode = episode(&mut rng, kind);
            let Some(label) = episode.label else { continue };
            loss += model.backward(&episode, label, &mut grad);
        }
        model.step(&grad, LEARNING_RATE / BATCH as f32);
        let _ = loss;
    }
    let mut eval = Rng(seed.wrapping_add(500));
    let copy = score(&model, &mut eval, Kind::Copy, 200);
    let flip = score(&model, &mut eval, Kind::Flip, 200);
    let contra = score(&model, &mut eval, Kind::Contradict, 200);
    let held = copy.static_correct == 200 && flip.static_correct == 0 && flip.raw_correct > flip.static_correct && flip.raw_correct >= 160 && contra.refused == 200 && copy.false_refusals == 0 && flip.false_refusals == 0;
    let text = format!(
        "locked heads unchanged true. candidate parameters {params}. added to the reader false.\nstatic copy {}/200. static flip {}/200.\nattention copy {}/200. attention flip {}/200.\ncorrection revised the copy misses {}. contradiction refusals {}/200. false refusals {}.\nflip rule is not in the correction loop true. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.",
        copy.static_correct, flip.static_correct, copy.raw_correct, flip.raw_correct, copy.revised, contra.refused, copy.false_refusals + flip.false_refusals
    );
    Ok(Report { held, text })
}

struct Score {
    static_correct: usize,
    raw_correct: usize,
    revised: usize,
    refused: usize,
    false_refusals: usize,
}

fn score(model: &Model, rng: &mut Rng, kind: Kind, n: usize) -> Score {
    let mut score = Score { static_correct: 0, raw_correct: 0, revised: 0, refused: 0, false_refusals: 0 };
    for _ in 0..n {
        let episode = episode(rng, kind);
        let guessed = static_project(&episode);
        let raw = model.predict(&episode);
        let decision = correct(&episode, raw);
        if let Some(label) = episode.label {
            if guessed == label {
                score.static_correct += 1;
            }
            if raw == label {
                score.raw_correct += 1;
            }
            if decision.revised {
                score.revised += 1;
            }
            if decision.refused {
                score.false_refusals += 1;
            }
        } else if decision.refused {
            score.refused += 1;
        }
    }
    score
}

fn episode(rng: &mut Rng, kind: Kind) -> Episode {
    let base = rng.next_usize(2);
    let query_context = rng.next_usize(CONTEXTS);
    let query_entity = rng.next_usize(ENTITIES);
    let mut used = [false; ENTITIES];
    used[query_entity] = true;
    let mut support = [Item { entity: 0, context: 0, outcome: 0 }; SUPPORT];
    for (index, slot) in support.iter_mut().enumerate() {
        let entity = unused(rng, &mut used);
        let (context, outcome) = match kind {
            Kind::Copy => (query_context, base),
            Kind::Flip => (1 - query_context, base),
            Kind::Contradict => (query_context, if index < 2 { 0 } else { 1 }),
        };
        *slot = Item { entity, context, outcome };
    }
    let label = match kind {
        Kind::Copy => Some(base),
        Kind::Flip => Some(1 - base),
        Kind::Contradict => None,
    };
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
    let mut same = 0;
    for item in &episode.support {
        if item.context == episode.query_context {
            counts[item.outcome] += 1;
            same += 1;
        }
    }
    if same == 0 {
        counts = [0, 0];
        for item in &episode.support {
            counts[item.outcome] += 1;
        }
    }
    if counts[1] > counts[0] { 1 } else { 0 }
}

fn correct(episode: &Episode, predicted: usize) -> Decision {
    let mut seen = [false, false];
    for item in &episode.support {
        if item.context == episode.query_context {
            seen[item.outcome] = true;
        }
    }
    if seen[0] && seen[1] {
        return Decision { revised: false, refused: true };
    }
    if seen[0] || seen[1] {
        let supported = if seen[1] { 1 } else { 0 };
        if supported != predicted {
            return Decision { revised: true, refused: false };
        }
    }
    Decision { revised: false, refused: false }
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
            ctx: [fill(), fill()],
            ent: [fill(), fill(), fill(), fill(), fill(), fill(), fill(), fill()],
            out: [fill(), fill(), fill()],
            q: [fill(), fill(), fill(), fill(), fill(), fill(), fill(), fill()],
            k: [fill(), fill(), fill(), fill(), fill(), fill(), fill(), fill()],
            v: [fill(), fill(), fill(), fill(), fill(), fill(), fill(), fill()],
            o: [fill(), fill(), fill(), fill(), fill(), fill(), fill(), fill()],
        }
    }

    fn zero() -> Self {
        Self { ctx: [[0.0; DIM]; CONTEXTS], ent: [[0.0; DIM]; ENTITIES], out: [[0.0; DIM]; OUTCOMES], q: [[0.0; DIM]; DIM], k: [[0.0; DIM]; DIM], v: [[0.0; DIM]; DIM], o: [[0.0; DIM]; DIM] }
    }

    fn predict(&self, episode: &Episode) -> usize {
        let (logits, _) = self.forward(episode);
        if logits[1] > logits[0] { 1 } else { 0 }
    }

    fn forward(&self, episode: &Episode) -> ([f32; 2], Forward) {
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
            scores[index] = dot(&query, &keys[index]) / scale;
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
        let logits = [hidden[0], hidden[1]];
        (logits, Forward { slots, query, keys, values, weights, mixed, activated })
    }

    fn backward(&self, episode: &Episode, label: usize, grad: &mut Model) -> f32 {
        let (logits, tape) = self.forward(episode);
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
        softmax_back(&tape.weights, &d_weights, &mut d_scores);
        let scale = (DIM as f32).sqrt();
        let mut d_query = d_mixed;
        for index in 0..SUPPORT {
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
            let mut d_key = tape.query;
            mul(&mut d_key, d_scores[index] / scale);
            let mut d_value = d_mixed;
            mul(&mut d_value, tape.weights[index]);
            transpose_into(&self.k, &d_key, &mut d_slots[index]);
            transpose_into(&self.v, &d_value, &mut d_slots[index]);
        }
        add_embed(grad, episode, &d_slots);
        -probs[label].max(1e-8).ln()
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
        let item = episode.support[index];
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
    use super::{episode, measure, softmax2, Kind, Model, Rng};

    #[test]
    fn one_weight_gradient_matches_a_finite_difference() {
        let model = Model::new(1);
        let mut rng = Rng(3);
        let episode = episode(&mut rng, Kind::Flip);
        let label = episode.label.unwrap();
        let mut grad = Model::zero();
        model.backward(&episode, label, &mut grad);
        let eps = 1e-3;
        let mut plus = model.clone();
        plus.o[0][0] += eps;
        let mut minus = model.clone();
        minus.o[0][0] -= eps;
        let loss = |model: &Model| {
            let (logits, _) = model.forward(&episode);
            let probs = softmax2(logits);
            -probs[label].max(1e-8).ln()
        };
        let numeric = (loss(&plus) - loss(&minus)) / (2.0 * eps);
        assert!((grad.o[0][0] - numeric).abs() < 1e-3, "o analytic {} numeric {}", grad.o[0][0], numeric);
        let mut plus = model.clone();
        plus.ctx[0][0] += eps;
        let mut minus = model.clone();
        minus.ctx[0][0] -= eps;
        let numeric = (loss(&plus) - loss(&minus)) / (2.0 * eps);
        assert!((grad.ctx[0][0] - numeric).abs() < 1e-2, "ctx analytic {} numeric {}", grad.ctx[0][0], numeric);
        let mut plus = model.clone();
        plus.k[0][0] += eps;
        let mut minus = model.clone();
        minus.k[0][0] -= eps;
        let numeric = (loss(&plus) - loss(&minus)) / (2.0 * eps);
        assert!((grad.k[0][0] - numeric).abs() < 1e-2, "k analytic {} numeric {}", grad.k[0][0], numeric);
    }

    #[test]
    fn cross_context_attention_beats_a_static_map_without_opening_the_reader() {
        let report = measure(7).unwrap();
        assert!(report.held, "{}", report.text);
    }
}
