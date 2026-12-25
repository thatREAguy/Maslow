//! v0.10.270. A fixed neighbor window breaks when `the` moves a word.
//! The other reader attends to the words on each side. It does not use an offset.
//! This is not the seated reader. It cannot close Phase 2.

use crate::foundation::sha256_hex;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const TRIALS: usize = 64;
const READINGS: usize = 48;
const TESTS: usize = 160;
const DIM: usize = 16;
const LR: f32 = 0.4;

const TRAIN_ACTORS: [&str; 12] = ["neri", "sumi", "kela", "orin", "tavi", "lenn", "sora", "pim", "jori", "amos", "nesta", "quil"];
const TEST_ACTORS: [&str; 8] = ["vela", "brin", "yara", "cato", "milo", "idra", "noxa", "pell"];
const TRAIN_PLACES: [&str; 12] = ["dova", "tali", "merrow", "brant", "selby", "harth", "pinder", "ost", "venn", "cairn", "loden", "wisp"];
const TEST_PLACES: [&str; 8] = ["marel", "torin", "wex", "sul", "kev", "orra", "jin", "bast"];
const COLORS: [&str; 4] = ["blue", "red", "gold", "gray"];
const WINDOW: [isize; 8] = [-4, -3, -2, -1, 1, 2, 3, 4];

#[derive(Clone, Copy)]
enum Form { AtFront, AtEnd, DuringFront, DuringEnd }

const FORMS: [Form; 4] = [Form::AtFront, Form::AtEnd, Form::DuringFront, Form::DuringEnd];

#[derive(Clone, Copy, PartialEq, Eq)]
enum Ask { Setting, Actor, Both, Color, Omit, Restore }

struct Rng { state: u64 }

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.state >> 32) as u32
    }
    fn unit(&mut self) -> f64 { f64::from(self.next_u32()) / f64::from(u32::MAX) }
    fn index(&mut self, n: usize) -> usize { (self.next_u32() as usize) % n }
    fn normal(&mut self) -> f32 {
        let u = (self.unit() as f32).clamp(1e-6, 1.0 - 1e-6);
        let v = (self.unit() as f32).clamp(1e-6, 1.0 - 1e-6);
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
    }
}

struct Lex { embed: Vec<Vec<f32>>, words: Vec<String> }

impl Lex {
    fn id(&self, name: &str) -> usize { self.words.iter().position(|item| item == name).unwrap() }
}

struct WindowHead { actor: Vec<f32>, place: Vec<f32>, empty: Vec<f32> }
struct SideHead { q_left: Vec<f32>, q_right: Vec<f32>, actor: Vec<f32>, place: Vec<f32>, empty: Vec<f32>, embed: Vec<Vec<f32>> }

#[derive(Clone)]
struct Episode { actor: usize, at: usize, says: bool, color: usize }

struct Item { words: Vec<String>, actor: String, place: Option<String> }

struct Score {
    at: f64, bare: f64, during_front: f64, during_end: f64, during_the: f64,
    the_actor: f64, the_place: f64, the_empty: f64, swap_at: f64, swap_the: f64, bare_requests: f64,
}

impl Score {
    fn add(&mut self, other: &Score) {
        self.at += other.at; self.bare += other.bare; self.during_front += other.during_front;
        self.during_end += other.during_end; self.during_the += other.during_the;
        self.the_actor += other.the_actor; self.the_place += other.the_place; self.the_empty += other.the_empty;
        self.swap_at += other.swap_at; self.swap_the += other.swap_the; self.bare_requests += other.bare_requests;
    }
}

impl Default for Score {
    fn default() -> Self { Self { at: 0.0, bare: 0.0, during_front: 0.0, during_end: 0.0, during_the: 0.0, the_actor: 0.0, the_place: 0.0, the_empty: 0.0, swap_at: 0.0, swap_the: 0.0, bare_requests: 0.0 } }
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let before = if seated.exists() { Some(std::fs::read(&seated)?) } else { None };
    println!("=== SPAN v0.10.270 ===");
    println!("This is not the seated reader. The seated file is not the learner.");
    println!("Where the actor is and whether the sentence says it stay different states.");
    println!("The schedule removes the mention, restores it for the same actor, then follows the less certain role.");
    println!("Training uses at and during, at the front and at the end. One sentence is one sensor reading.");
    println!("Four rewrites of one reading are not a new observation. The word the is not in the training sentences.");
    println!("The window reader sees four neighbors on each side. A shift changes which slot a word lands in.");
    println!("The span reader attends over the words on each side. It does not store an offset.");
    println!("Name vectors stay frozen. A swapped name is a separate score. Relation and outcome are not scored.");
    println!("Phase 2 is not this command. A shared suite gain is not this score. PEAK is not written.");
    println!("span trials {TRIALS}. sensor readings {READINGS}. test {TESTS}.");
    let mut window = Score::default();
    let mut span = Score::default();
    for trial in 0..TRIALS {
        let lex = build_lex(&mut Rng { state: 21_000 + trial as u64 });
        let tests = build_tests(&mut Rng { state: 22_000 + trial as u64 }, false);
        let swapped = build_tests(&mut Rng { state: 23_000 + trial as u64 }, true);
        let mut window_head = WindowHead {
            actor: random_vec(&mut Rng { state: 24_000 + trial as u64 }, DIM * 8),
            place: random_vec(&mut Rng { state: 24_001 + trial as u64 }, DIM * 8),
            empty: random_vec(&mut Rng { state: 24_002 + trial as u64 }, DIM * 8),
        };
        let mut side_head = SideHead {
            q_left: random_vec(&mut Rng { state: 25_000 + trial as u64 }, DIM),
            q_right: random_vec(&mut Rng { state: 25_001 + trial as u64 }, DIM),
            actor: random_vec(&mut Rng { state: 25_002 + trial as u64 }, DIM * 2),
            place: random_vec(&mut Rng { state: 25_003 + trial as u64 }, DIM * 2),
            empty: random_vec(&mut Rng { state: 25_004 + trial as u64 }, DIM * 2),
            embed: lex.embed.clone(),
        };
        let requests = train(&lex, &mut Rng { state: 26_000 + trial as u64 }, &mut window_head, &mut side_head);
        let mut one = evaluate_window(&window_head, &lex, &tests, &swapped);
        one.bare_requests = requests as f64;
        window.add(&one);
        let mut two = evaluate_side(&side_head, &lex, &tests, &swapped);
        two.bare_requests = requests as f64;
        span.add(&two);
    }
    report("window", &window);
    report("attend", &span);
    println!("span the during-the row inserts the before the actor. that wording is not in training.");
    println!("span written false. phase 2 closed false.");
    println!("installed false. paraphrase benchmark closed false. autonomous learning false.");
    println!("scale of the seated file not run.");
    if let Some(before) = before {
        let after = std::fs::read(&seated)?;
        if after != before { bail!("the seated file was written") }
        println!("sha256 after {}", sha256_hex(&after));
        println!("the seated file was not written.");
    } else {
        println!("the seated file was not opened.");
    }
    println!("PASS: the span simulator finished. A finished simulator is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn report(name: &str, score: &Score) {
    let n = TRIALS as f64;
    println!(
        "span {name} bare requests {:.1}. at {:.1}%. bare {:.1}%. during-front {:.1}%. during-end {:.1}%. during-the {:.1}%.",
        score.bare_requests / n, 100.0 * score.at / n, 100.0 * score.bare / n,
        100.0 * score.during_front / n, 100.0 * score.during_end / n, 100.0 * score.during_the / n
    );
    println!(
        "span {name} during-the actor {:.1}%. place {:.1}%. empty {:.1}%. swap at {:.1}%. swap during-the {:.1}%.",
        100.0 * score.the_actor / n, 100.0 * score.the_place / n, 100.0 * score.the_empty / n,
        100.0 * score.swap_at / n, 100.0 * score.swap_the / n
    );
}

fn train(lex: &Lex, rng: &mut Rng, window: &mut WindowHead, side: &mut SideHead) -> usize {
    let mut colors = BTreeSet::new();
    let mut previous = Episode { actor: lex.id(TRAIN_ACTORS[0]), at: lex.id(TRAIN_PLACES[0]), says: true, color: lex.id(COLORS[0]) };
    let mut bare_requests = 0usize;
    let mut said = 0usize;
    for step in 0..READINGS {
        let ask = next_ask(lex, side, &previous, &colors, step);
        let episode = realize(lex, rng, &previous, ask);
        if previous.says && !episode.says { bare_requests += 1; }
        let (actor_changed, setting_changed) = (previous.actor != episode.actor, previous.at != episode.at);
        let reported = (noisy(rng, actor_changed), noisy(rng, setting_changed));
        let form = FORMS[said % 4];
        if episode.says { said += 1; }
        let view = render(lex, &episode, form, false);
        debug_assert!(!view.iter().any(|word| word == "the"));
        if let Some(bound) = observe(&render(lex, &previous, form, false), &view, reported.0, reported.1, &mut colors) {
            window_step(window, lex, &view, &bound);
            side_step(side, lex, &view, &bound);
        }
        previous = episode;
    }
    bare_requests
}

fn next_ask(lex: &Lex, side: &SideHead, previous: &Episode, colors: &BTreeSet<String>, step: usize) -> Ask {
    if colors.len() < 2 { return Ask::Color; }
    match step % 5 {
        0 if previous.says => Ask::Omit,
        1 if !previous.says => Ask::Restore,
        _ => {
            let sentence = render(lex, previous, Form::AtFront, false);
            let actor_margin = side_margin(&side.actor, side, lex, &sentence);
            let place_margin = side_margin_place(side, lex, &sentence);
            if place_margin < actor_margin { Ask::Setting } else { Ask::Actor }
        }
    }
}

fn window_step(head: &mut WindowHead, lex: &Lex, words: &[String], bound: &Binding) {
    let columns = window_columns(lex, words);
    if let Some(target) = columns.iter().position(|(_, word)| word == &bound.actor) {
        let cols: Vec<Vec<f32>> = columns.iter().map(|(vector, _)| vector.clone()).collect();
        let grad = softmax_grad(&head.actor, &cols, target);
        descend(&mut head.actor, &grad, LR);
    }
    let mut place_cols: Vec<Vec<f32>> = columns.iter().map(|(vector, _)| vector.clone()).collect();
    place_cols.push(head.empty.clone());
    let target = bound.place.as_ref().and_then(|place| columns.iter().position(|(_, word)| word == place)).unwrap_or(place_cols.len() - 1);
    let (grad, dlogits) = softmax_parts(&head.place, &place_cols, target);
    let dlogit = dlogits[place_cols.len() - 1];
    let empty_grad: Vec<f32> = head.place.iter().map(|value| dlogit * value).collect();
    descend(&mut head.place, &grad, LR);
    descend(&mut head.empty, &empty_grad, LR);
}

fn side_step(head: &mut SideHead, lex: &Lex, words: &[String], bound: &Binding) {
    let columns = side_columns(head, lex, words);
    let mut actor_grad = vec![0.0f32; head.actor.len()];
    let mut place_grad = vec![0.0f32; head.place.len()];
    let mut empty_grad = vec![0.0f32; head.empty.len()];
    let mut q_left = vec![0.0f32; DIM];
    let mut q_right = vec![0.0f32; DIM];
    let mut embed_grad = vec![vec![0.0f32; DIM]; head.embed.len()];
    if let Some(target) = columns.iter().position(|(_, word, _)| word == &bound.actor) {
        let cols: Vec<Vec<f32>> = columns.iter().map(|(vector, _, _)| vector.clone()).collect();
        let (grad, dlogits) = softmax_parts(&head.actor, &cols, target);
        add(&mut actor_grad, &grad);
        for (index, dlogit) in dlogits.iter().enumerate() {
            let dctx: Vec<f32> = head.actor.iter().map(|value| dlogit * value).collect();
            attend_backward(&head.embed, lex, words, columns[index].2, true, &head.q_left, &dctx[..DIM], &mut embed_grad, &mut q_left);
            attend_backward(&head.embed, lex, words, columns[index].2, false, &head.q_right, &dctx[DIM..], &mut embed_grad, &mut q_right);
        }
    }
    let mut place_cols: Vec<Vec<f32>> = columns.iter().map(|(vector, _, _)| vector.clone()).collect();
    place_cols.push(head.empty.clone());
    let target = bound.place.as_ref().and_then(|place| columns.iter().position(|(_, word, _)| word == place)).unwrap_or(place_cols.len() - 1);
    let (grad, dlogits) = softmax_parts(&head.place, &place_cols, target);
    add(&mut place_grad, &grad);
    let dlogit_empty = dlogits[columns.len()];
    for (slot, value) in empty_grad.iter_mut().zip(&head.place) { *slot += dlogit_empty * value; }
    for (index, dlogit) in dlogits.iter().take(columns.len()).enumerate() {
        let dctx: Vec<f32> = head.place.iter().map(|value| dlogit * value).collect();
        attend_backward(&head.embed, lex, words, columns[index].2, true, &head.q_left, &dctx[..DIM], &mut embed_grad, &mut q_left);
        attend_backward(&head.embed, lex, words, columns[index].2, false, &head.q_right, &dctx[DIM..], &mut embed_grad, &mut q_right);
    }
    descend(&mut head.actor, &actor_grad, LR);
    descend(&mut head.place, &place_grad, LR);
    descend(&mut head.empty, &empty_grad, LR);
    descend(&mut head.q_left, &q_left, LR);
    descend(&mut head.q_right, &q_right, LR);
    for (index, grad) in embed_grad.iter().enumerate() {
        if is_function(&lex.words[index]) { descend(&mut head.embed[index], grad, LR); }
    }
}

fn attend_backward(embed: &[Vec<f32>], lex: &Lex, words: &[String], candidate: usize, left: bool, q: &[f32], d_ctx: &[f32], embed_grad: &mut [Vec<f32>], q_grad: &mut [f32]) {
    let (start, end) = if left { (0, candidate) } else { (candidate + 1, words.len()) };
    if start >= end { return; }
    let scale = 1.0 / (DIM as f32).sqrt();
    let rows: Vec<usize> = (start..end).map(|index| lex.id(&words[index])).collect();
    let scores: Vec<f32> = rows.iter().map(|id| scale * dot(q, &embed[*id])).collect();
    let attn = softmax(&scores);
    let mut dattn = vec![0.0f32; rows.len()];
    for (n, id) in rows.iter().enumerate() {
        dattn[n] = dot(d_ctx, &embed[*id]);
        for (slot, value) in embed_grad[*id].iter_mut().zip(d_ctx) { *slot += attn[n] * value; }
    }
    let expected: f32 = dattn.iter().zip(&attn).map(|(dlogit, weight)| dlogit * weight).sum();
    for (n, id) in rows.iter().enumerate() {
        let dscore = attn[n] * (dattn[n] - expected);
        for (slot, value) in q_grad.iter_mut().zip(&embed[*id]) { *slot += dscore * scale * value; }
        for (slot, value) in embed_grad[*id].iter_mut().zip(q) { *slot += dscore * scale * value; }
    }
}

fn window_columns(lex: &Lex, words: &[String]) -> Vec<(Vec<f32>, String)> {
    words.iter().enumerate().filter_map(|(index, word)| {
        if is_function(word) { return None; }
        Some((window_feat(lex, words, index), word.clone()))
    }).collect()
}

fn window_feat(lex: &Lex, words: &[String], index: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(DIM * 8);
    for offset in WINDOW {
        let slot = index as isize + offset;
        if slot < 0 || slot >= words.len() as isize {
            out.extend(std::iter::repeat(0.0).take(DIM));
        } else {
            out.extend_from_slice(&lex.embed[lex.id(&words[slot as usize])]);
        }
    }
    out
}

fn side_columns(head: &SideHead, lex: &Lex, words: &[String]) -> Vec<(Vec<f32>, String, usize)> {
    words.iter().enumerate().filter_map(|(index, word)| {
        if is_function(word) { return None; }
        Some((side_feat(head, lex, words, index), word.clone(), index))
    }).collect()
}

fn side_feat(head: &SideHead, lex: &Lex, words: &[String], index: usize) -> Vec<f32> {
    let left = pool(&head.embed, lex, words, 0, index, &head.q_left);
    let right = pool(&head.embed, lex, words, index + 1, words.len(), &head.q_right);
    left.into_iter().chain(right).collect()
}

fn pool(embed: &[Vec<f32>], lex: &Lex, words: &[String], start: usize, end: usize, q: &[f32]) -> Vec<f32> {
    if start >= end { return vec![0.0; DIM]; }
    let scale = 1.0 / (DIM as f32).sqrt();
    let rows: Vec<usize> = (start..end).map(|index| lex.id(&words[index])).collect();
    let scores: Vec<f32> = rows.iter().map(|id| scale * dot(q, &embed[*id])).collect();
    let weights = softmax(&scores);
    let mut mixed = vec![0.0f32; DIM];
    for (weight, id) in weights.iter().zip(&rows) {
        for (slot, value) in mixed.iter_mut().zip(&embed[*id]) { *slot += weight * value; }
    }
    mixed
}

fn side_margin(head: &[f32], side: &SideHead, lex: &Lex, words: &[String]) -> f32 {
    margin(head, &side_columns(side, lex, words).into_iter().map(|(vector, word, _)| (vector, word)).collect::<Vec<_>>())
}

fn side_margin_place(side: &SideHead, lex: &Lex, words: &[String]) -> f32 {
    let mut columns: Vec<(Vec<f32>, String)> = side_columns(side, lex, words).into_iter().map(|(vector, word, _)| (vector, word)).collect();
    columns.push((side.empty.clone(), String::new()));
    margin(&side.place, &columns)
}

fn evaluate_window(head: &WindowHead, lex: &Lex, tests: &Tests, swapped: &Tests) -> Score {
    let at = exact_window(head, lex, &tests.at);
    let bare = exact_window(head, lex, &tests.bare);
    let during_front = exact_window(head, lex, &tests.during_front);
    let during_end = exact_window(head, lex, &tests.during_end);
    let (during_the, the_actor, the_place, the_empty) = parts_window(head, lex, &tests.during_the);
    Score {
        at, bare, during_front, during_end, during_the, the_actor, the_place, the_empty,
        swap_at: exact_window(head, lex, &swapped.at), swap_the: exact_window(head, lex, &swapped.during_the),
        bare_requests: 0.0,
    }
}

fn evaluate_side(head: &SideHead, lex: &Lex, tests: &Tests, swapped: &Tests) -> Score {
    let at = exact_side(head, lex, &tests.at);
    let bare = exact_side(head, lex, &tests.bare);
    let during_front = exact_side(head, lex, &tests.during_front);
    let during_end = exact_side(head, lex, &tests.during_end);
    let (during_the, the_actor, the_place, the_empty) = parts_side(head, lex, &tests.during_the);
    Score {
        at, bare, during_front, during_end, during_the, the_actor, the_place, the_empty,
        swap_at: exact_side(head, lex, &swapped.at), swap_the: exact_side(head, lex, &swapped.during_the),
        bare_requests: 0.0,
    }
}

struct Tests { at: Vec<Item>, bare: Vec<Item>, during_front: Vec<Item>, during_end: Vec<Item>, during_the: Vec<Item> }

fn exact_window(head: &WindowHead, lex: &Lex, items: &[Item]) -> f64 {
    parts_window(head, lex, items).0
}

fn parts_window(head: &WindowHead, lex: &Lex, items: &[Item]) -> (f64, f64, f64, f64) {
    let mut exact = 0.0;
    let mut actor_hits = 0.0;
    let mut place_hits = 0.0;
    let mut empty_hits = 0.0;
    for item in items {
        let columns = window_columns(lex, &item.words);
        let actor = &columns[argmax(&head.actor, &columns)].1;
        let mut place_columns = columns.clone();
        place_columns.push((head.empty.clone(), String::new()));
        let place = &place_columns[argmax(&head.place, &place_columns)].1;
        if actor == &item.actor { actor_hits += 1.0; }
        let place_ok = match &item.place { Some(expected) => place == expected, None => place.is_empty() };
        if place_ok { place_hits += 1.0; }
        if place.is_empty() { empty_hits += 1.0; }
        if actor == &item.actor && place_ok { exact += 1.0; }
    }
    let n = items.len() as f64;
    (exact / n, actor_hits / n, place_hits / n, empty_hits / n)
}

fn exact_side(head: &SideHead, lex: &Lex, items: &[Item]) -> f64 { parts_side(head, lex, items).0 }

fn parts_side(head: &SideHead, lex: &Lex, items: &[Item]) -> (f64, f64, f64, f64) {
    let mut exact = 0.0;
    let mut actor_hits = 0.0;
    let mut place_hits = 0.0;
    let mut empty_hits = 0.0;
    for item in items {
        let columns = side_columns(head, lex, &item.words);
        let flat: Vec<(Vec<f32>, String)> = columns.iter().map(|(vector, word, _)| (vector.clone(), word.clone())).collect();
        let actor = &flat[argmax(&head.actor, &flat)].1;
        let mut place_columns = flat.clone();
        place_columns.push((head.empty.clone(), String::new()));
        let place = &place_columns[argmax(&head.place, &place_columns)].1;
        if actor == &item.actor { actor_hits += 1.0; }
        let place_ok = match &item.place { Some(expected) => place == expected, None => place.is_empty() };
        if place_ok { place_hits += 1.0; }
        if place.is_empty() { empty_hits += 1.0; }
        if actor == &item.actor && place_ok { exact += 1.0; }
    }
    let n = items.len() as f64;
    (exact / n, actor_hits / n, place_hits / n, empty_hits / n)
}

fn render(lex: &Lex, episode: &Episode, form: Form, the: bool) -> Vec<String> {
    let actor = lex.words[episode.actor].clone();
    let color = lex.words[episode.color].clone();
    if !episode.says { return vec![actor, "is".into(), color]; }
    let place = lex.words[episode.at].clone();
    let loc = match form { Form::AtFront | Form::AtEnd => "at", Form::DuringFront | Form::DuringEnd => "during" };
    match form {
        Form::AtFront | Form::DuringFront if the => vec![loc.into(), place, "the".into(), actor, "is".into(), color],
        Form::AtFront | Form::DuringFront => vec![loc.into(), place, actor, "is".into(), color],
        Form::AtEnd | Form::DuringEnd => vec![actor, "is".into(), color, loc.into(), place],
    }
}

fn realize(lex: &Lex, rng: &mut Rng, previous: &Episode, ask: Ask) -> Episode {
    match ask {
        Ask::Setting => Episode { actor: previous.actor, at: draw_other(rng, previous.at, &TRAIN_PLACES, lex), says: true, color: previous.color },
        Ask::Actor => Episode { actor: draw_other(rng, previous.actor, &TRAIN_ACTORS, lex), at: previous.at, says: previous.says, color: previous.color },
        Ask::Both => Episode { actor: draw_other(rng, previous.actor, &TRAIN_ACTORS, lex), at: draw_other(rng, previous.at, &TRAIN_PLACES, lex), says: true, color: previous.color },
        Ask::Color => Episode { actor: previous.actor, at: previous.at, says: previous.says, color: draw_other(rng, previous.color, &COLORS, lex) },
        Ask::Omit => Episode { actor: previous.actor, at: previous.at, says: false, color: previous.color },
        Ask::Restore => Episode { actor: previous.actor, at: previous.at, says: true, color: previous.color },
    }
}

fn draw_other(rng: &mut Rng, current: usize, names: &[&str], lex: &Lex) -> usize {
    let mut next = lex.id(names[rng.index(names.len())]);
    while next == current { next = lex.id(names[rng.index(names.len())]); }
    next
}

fn noisy(rng: &mut Rng, bit: bool) -> bool { if rng.unit() < 0.08 { !bit } else { bit } }

#[derive(Clone, PartialEq, Eq, Debug)]
struct Binding { actor: String, place: Option<String> }

fn observe(before: &[String], after: &[String], actor_changed: bool, setting_changed: bool, colors: &mut BTreeSet<String>) -> Option<Binding> {
    let prev = content(before);
    let next = content(after);
    let new: Vec<&str> = next.iter().copied().filter(|word| !prev.contains(word)).collect();
    let gone: Vec<&str> = prev.iter().copied().filter(|word| !next.contains(word)).collect();
    let stable: Vec<&str> = next.iter().copied().filter(|word| prev.contains(word)).collect();
    if actor_changed && setting_changed { return None; }
    let role_new: Vec<&str> = new.iter().copied().filter(|word| !colors.contains(*word)).collect();
    let role_stable: Vec<&str> = stable.iter().copied().filter(|word| !colors.contains(*word)).collect();
    let role_gone: Vec<&str> = gone.iter().copied().filter(|word| !colors.contains(*word)).collect();
    if setting_changed && !actor_changed && role_new.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_stable[0].into(), place: Some(role_new[0].into()) });
    }
    if actor_changed && !setting_changed && role_new.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_new[0].into(), place: Some(role_stable[0].into()) });
    }
    if actor_changed && !setting_changed && role_new.len() == 1 && role_stable.is_empty() {
        return Some(Binding { actor: role_new[0].into(), place: None });
    }
    if !actor_changed && !setting_changed && new.len() == 1 && gone.len() == 1 {
        colors.insert(new[0].into());
        colors.insert(gone[0].into());
        return None;
    }
    if !actor_changed && !setting_changed && new.is_empty() && role_gone.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_stable[0].into(), place: None });
    }
    if !actor_changed && !setting_changed && gone.is_empty() && role_new.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_stable[0].into(), place: Some(role_new[0].into()) });
    }
    None
}

fn content(words: &[String]) -> Vec<&str> { words.iter().map(String::as_str).filter(|word| !is_function(word)).collect() }
fn is_function(word: &str) -> bool { matches!(word, "at" | "during" | "is" | "the") }

fn build_tests(rng: &mut Rng, crossed: bool) -> Tests {
    let mut tests = Tests { at: Vec::new(), bare: Vec::new(), during_front: Vec::new(), during_end: Vec::new(), during_the: Vec::new() };
    for _ in 0..TESTS {
        tests.at.push(item(rng, Form::AtFront, false, crossed));
        tests.bare.push(item(rng, Form::AtFront, false, crossed).bare());
        tests.during_front.push(item(rng, Form::DuringFront, false, crossed));
        tests.during_end.push(item(rng, Form::DuringEnd, false, crossed));
        tests.during_the.push(item(rng, Form::DuringFront, true, crossed));
    }
    tests
}

impl Item {
    fn bare(mut self) -> Item {
        self.words = vec![self.actor.clone(), "is".into(), self.words.iter().rev().find(|word| COLORS.contains(&word.as_str())).unwrap().clone()];
        self.place = None;
        self
    }
}

fn item(rng: &mut Rng, form: Form, the: bool, crossed: bool) -> Item {
    let (actor, place) = if crossed {
        (TRAIN_PLACES[rng.index(TRAIN_PLACES.len())].to_string(), TRAIN_ACTORS[rng.index(TRAIN_ACTORS.len())].to_string())
    } else {
        (TEST_ACTORS[rng.index(TEST_ACTORS.len())].to_string(), TEST_PLACES[rng.index(TEST_PLACES.len())].to_string())
    };
    let color = COLORS[rng.index(COLORS.len())].to_string();
    let loc = match form { Form::AtFront | Form::AtEnd => "at", Form::DuringFront | Form::DuringEnd => "during" };
    let words = match form {
        Form::AtFront | Form::DuringFront if the => vec![loc.into(), place.clone(), "the".into(), actor.clone(), "is".into(), color],
        Form::AtFront | Form::DuringFront => vec![loc.into(), place.clone(), actor.clone(), "is".into(), color],
        Form::AtEnd | Form::DuringEnd => vec![actor.clone(), "is".into(), color, loc.into(), place.clone()],
    };
    Item { words, actor, place: Some(place) }
}

fn build_lex(rng: &mut Rng) -> Lex {
    let mut words = Vec::new();
    let mut embed = Vec::new();
    for name in TRAIN_ACTORS.iter().chain(TEST_ACTORS.iter()).chain(TRAIN_PLACES.iter()).chain(TEST_PLACES.iter()).chain(COLORS.iter()) {
        words.push((*name).to_string());
        embed.push(random_vec(rng, DIM));
    }
    for name in ["at", "during", "is", "the"] {
        words.push(name.to_string());
        embed.push(random_vec(rng, DIM));
    }
    Lex { embed, words }
}

fn margin(head: &[f32], columns: &[(Vec<f32>, String)]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for (vector, _) in columns {
        let score = dot(head, vector);
        if score > best { second = best; best = score; } else if score > second { second = score; }
    }
    if second == f32::NEG_INFINITY { 1.0 } else { best - second }
}

fn argmax(head: &[f32], columns: &[(Vec<f32>, String)]) -> usize {
    columns.iter().enumerate().max_by(|(_, left), (_, right)| dot(head, &left.0).total_cmp(&dot(head, &right.0))).map(|(index, _)| index).unwrap()
}

fn softmax(scores: &[f32]) -> Vec<f32> {
    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = scores.iter().map(|score| (score - max).exp()).collect();
    let total = weights.iter().sum::<f32>().max(1e-8);
    weights.into_iter().map(|weight| weight / total).collect()
}

fn softmax_grad(head: &[f32], columns: &[Vec<f32>], target: usize) -> Vec<f32> {
    softmax_parts(head, columns, target).0
}

fn softmax_parts(head: &[f32], columns: &[Vec<f32>], target: usize) -> (Vec<f32>, Vec<f32>) {
    let scores: Vec<f32> = columns.iter().map(|column| dot(head, column)).collect();
    let weights = softmax(&scores);
    let mut grad = vec![0.0f32; head.len()];
    let mut dlogits = Vec::new();
    for (index, column) in columns.iter().enumerate() {
        let mark = if index == target { 1.0 } else { 0.0 };
        let dlogit = weights[index] - mark;
        dlogits.push(dlogit);
        for (slot, value) in grad.iter_mut().zip(column) { *slot += dlogit * value; }
    }
    (grad, dlogits)
}

fn random_vec(rng: &mut Rng, width: usize) -> Vec<f32> {
    let row: Vec<f32> = (0..width).map(|_| rng.normal()).collect();
    let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt().max(1e-8);
    row.into_iter().map(|value| value / norm).collect()
}

fn dot(left: &[f32], right: &[f32]) -> f32 { left.iter().zip(right).map(|(a, b)| a * b).sum() }
fn add(into: &mut [f32], row: &[f32]) { for (slot, value) in into.iter_mut().zip(row) { *slot += value; } }
fn descend(row: &mut [f32], grad: &[f32], scale: f32) {
    let mut norm = 0.0f32;
    for value in grad { norm += value * value; }
    let clip = if norm.sqrt() > 5.0 { 5.0 / norm.sqrt() } else { 1.0 };
    for (slot, value) in row.iter_mut().zip(grad) { *slot -= scale * clip * value; }
}

#[cfg(test)]
mod checks {
    use super::{observe, render, Binding, Episode, Form, Lex};

    #[test]
    fn training_sentences_do_not_contain_the() {
        let lex = sample_lex();
        let episode = Episode { actor: lex.id("neri"), at: lex.id("dova"), says: true, color: lex.id("blue") };
        for form in [Form::AtFront, Form::AtEnd, Form::DuringFront, Form::DuringEnd] {
            assert!(!render(&lex, &episode, form, false).iter().any(|word| word == "the"));
        }
        assert!(render(&lex, &episode, Form::DuringFront, true).iter().any(|word| word == "the"));
    }

    #[test]
    fn leaving_the_place_unsaid_is_not_a_move() {
        let before = words("during dova neri is blue");
        let after = words("neri is blue");
        let mut colors = std::collections::BTreeSet::from(["blue".to_string()]);
        let bound = observe(&before, &after, false, false, &mut colors).unwrap();
        assert_eq!(bound, Binding { actor: "neri".into(), place: None });
        assert!(!colors.contains("dova"));
    }

    fn sample_lex() -> Lex {
        let mut rng = super::Rng { state: 3 };
        super::build_lex(&mut rng)
    }
    fn words(line: &str) -> Vec<String> { line.split_whitespace().map(str::to_string).collect() }
}
