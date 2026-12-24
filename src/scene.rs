//! v0.10.268. A small simulator. Two heads. Sensors only while learning. Text at the test.
//! This is not the seated reader. It cannot close Phase 2.

use crate::foundation::sha256_hex;
use crate::route::OWN_FILE;
use anyhow::{bail, Result};
use std::collections::BTreeSet;
use std::path::Path;

const TRIALS: usize = 64;
const READINGS: usize = 48;
const PLACE_TESTS: usize = 160;
const BARE_TESTS: usize = 160;
const DURING_TESTS: usize = 160;
const DIM: usize = 16;
const LR: f32 = 0.35;
const NOISE: f64 = 0.08;
const VIEWS: usize = 4;

const TRAIN_ACTORS: [&str; 12] = ["neri", "sumi", "kela", "orin", "tavi", "lenn", "sora", "pim", "jori", "amos", "nesta", "quil"];
const TEST_ACTORS: [&str; 8] = ["vela", "brin", "yara", "cato", "milo", "idra", "noxa", "pell"];
const TRAIN_PLACES: [&str; 12] = ["dova", "tali", "merrow", "brant", "selby", "harth", "pinder", "ost", "venn", "cairn", "loden", "wisp"];
const TEST_PLACES: [&str; 8] = ["marel", "torin", "wex", "sul", "kev", "orra", "jin", "bast"];
const COLORS: [&str; 4] = ["blue", "red", "gold", "gray"];
const DISTRACTORS: [&str; 3] = ["now", "seen", "here"];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Ask {
    Setting,
    Actor,
    Both,
    Color,
    BareSame,
    BareNew,
    SettingAgain,
    ActorAgain,
}

struct Rng {
    state: u64,
}

impl Rng {
    fn next_u32(&mut self) -> u32 {
        self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1);
        (self.state >> 32) as u32
    }

    fn unit(&mut self) -> f64 {
        f64::from(self.next_u32()) / f64::from(u32::MAX)
    }

    fn index(&mut self, n: usize) -> usize {
        (self.next_u32() as usize) % n
    }

    fn normal(&mut self) -> f32 {
        let u = (self.unit() as f32).clamp(1e-6, 1.0 - 1e-6);
        let v = (self.unit() as f32).clamp(1e-6, 1.0 - 1e-6);
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
    }
}

struct Lex {
    embed: Vec<Vec<f32>>,
    empty: Vec<f32>,
    words: Vec<String>,
}

impl Lex {
    fn word(&self, name: &str) -> usize {
        self.words.iter().position(|item| item == name).unwrap()
    }
}

#[derive(Clone)]
struct Heads {
    actor: Vec<f32>,
    place: Vec<f32>,
}

#[derive(Clone)]
struct Episode {
    actor: usize,
    place: Option<usize>,
    color: usize,
}

struct Score {
    place_exact: f64,
    bare_exact: f64,
    during_exact: f64,
    place_entity: f64,
    bare_entity: f64,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let before = if seated.exists() { Some(std::fs::read(&seated)?) } else { None };
    println!("=== SCENE v0.10.268 ===");
    println!("This is not the seated reader. The seated file is not the learner.");
    println!("Two heads score the words. One head is the actor. One head is the setting, and the setting may be empty.");
    println!("A scene change is requested. The actor and the setting are tracked apart.");
    println!("Four views of one episode are combined before one update. A single view is the other condition.");
    println!("Sensors are noisy change bits. They are disconnected before the test. The test input is text.");
    println!("Names in one role share a direction. The test names are new. This is not the seated encoder.");
    println!("Relation and outcome are not scored. An exact pair is the actor and the setting.");
    println!("Place-first, a sentence with no place, and an unseen during form are three scores.");
    println!("Shuffled sensors are the control. Gold from the suite is not an argument.");
    println!("Phase 2 is not this command. A shared suite gain is not this score. PEAK is not written.");
    println!("A color change is requested until two colors have varied alone. Then the less certain role is requested.");
    println!("scene trials {TRIALS}. sensor readings {READINGS}. noise {NOISE:.2}. views {VIEWS}. test place-first {PLACE_TESTS}. bare {BARE_TESTS}. during {DURING_TESTS}.");
    let mut totals = [Score::default(), Score::default(), Score::default(), Score::default(), Score::default()];
    for trial in 0..TRIALS {
        let mut rng = Rng { state: 10_000 + trial as u64 };
        let lex = build_lex(&mut rng);
        let fresh = Heads { actor: random_vec(&mut rng), place: random_vec(&mut rng) };
        let tests = build_tests(&lex, &mut rng);
        totals[0].add(&evaluate(&fresh, &lex, &tests));
        totals[1].add(&evaluate(&train(&lex, &mut Rng { state: 20_000 + trial as u64 }, fresh.clone(), Mode::Random, false), &lex, &tests));
        totals[2].add(&evaluate(&train(&lex, &mut Rng { state: 30_000 + trial as u64 }, fresh.clone(), Mode::Shuffled, false), &lex, &tests));
        totals[3].add(&evaluate(&train(&lex, &mut Rng { state: 40_000 + trial as u64 }, fresh.clone(), Mode::Choose, false), &lex, &tests));
        totals[4].add(&evaluate(&train(&lex, &mut Rng { state: 50_000 + trial as u64 }, fresh, Mode::Choose, true), &lex, &tests));
    }
    let names = ["before", "signals", "shuffled", "choose", "grouped"];
    for (name, total) in names.iter().zip(&totals) {
        let n = TRIALS as f64;
        println!(
            "scene {name} place-first {:.1}%. bare {:.1}%. during {:.1}%. entity-as-context place-first {:.1}%. bare {:.1}%.",
            100.0 * total.place_exact / n,
            100.0 * total.bare_exact / n,
            100.0 * total.during_exact / n,
            100.0 * total.place_entity / n,
            100.0 * total.bare_entity / n
        );
    }
    println!("scene the during score is separate from the bare score. neither score is a suite gain.");
    println!("scene written false. phase 2 closed false.");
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
    println!("PASS: the scene simulator finished. A finished simulator is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

#[derive(Clone, Copy)]
enum Mode {
    Random,
    Shuffled,
    Choose,
}

impl Score {
    fn add(&mut self, other: &Score) {
        self.place_exact += other.place_exact;
        self.bare_exact += other.bare_exact;
        self.during_exact += other.during_exact;
        self.place_entity += other.place_entity;
        self.bare_entity += other.bare_entity;
    }
}

impl Default for Score {
    fn default() -> Self {
        Self { place_exact: 0.0, bare_exact: 0.0, during_exact: 0.0, place_entity: 0.0, bare_entity: 0.0 }
    }
}

fn train(lex: &Lex, rng: &mut Rng, mut heads: Heads, mode: Mode, grouped: bool) -> Heads {
    let mut colors = BTreeSet::new();
    let mut previous = sample_episode(lex, rng, true, true);
    for _ in 0..READINGS {
        let ask = match mode {
            Mode::Choose => choose(lex, &heads, &previous, &colors),
            _ => ASKS[rng.index(ASKS.len())],
        };
        let episode = realize(lex, rng, &previous, ask);
        let (actor_changed, setting_changed) = change_bits(&previous, &episode);
        let reported = match mode {
            Mode::Shuffled => (rng.unit() < 0.5, rng.unit() < 0.5),
            _ => (noisy(rng, actor_changed), noisy(rng, setting_changed)),
        };
        let views = views_of(lex, &episode, grouped);
        let mut grads_actor = vec![0.0f32; DIM];
        let mut grads_place = vec![0.0f32; DIM];
        let mut agreed = 0usize;
        let mut binding = None;
        for view in &views {
            match observe(&words_of(lex, &previous), view, reported.0, reported.1, &mut colors) {
                Some(bound) if binding.as_ref().map(|item: &Binding| item == &bound).unwrap_or(true) => {
                    binding = Some(bound);
                    agreed += 1;
                }
                Some(_) => agreed = 0,
                None => {}
            }
        }
        if agreed == views.len() {
            if let Some(bound) = binding {
                for view in &views {
                    let columns = columns_of(lex, view, false);
                    if let Some(target) = columns.iter().position(|(_, word)| word == &bound.actor) {
                        let cols: Vec<Vec<f32>> = columns.iter().map(|(vector, _)| vector.clone()).collect();
                        add(&mut grads_actor, &softmax_grad(&heads.actor, &cols, target));
                    }
                    let mut place_cols: Vec<Vec<f32>> = columns.iter().map(|(vector, _)| vector.clone()).collect();
                    place_cols.push(lex.empty.clone());
                    let place_target = bound.place.as_ref().and_then(|place| columns.iter().position(|(_, word)| word == place)).unwrap_or(place_cols.len() - 1);
                    add(&mut grads_place, &softmax_grad(&heads.place, &place_cols, place_target));
                }
                let scale = LR / views.len() as f32;
                descend(&mut heads.actor, &grads_actor, scale);
                descend(&mut heads.place, &grads_place, scale);
            }
        }
        previous = episode;
    }
    heads
}

const ASKS: [Ask; 8] = [Ask::Setting, Ask::Actor, Ask::Both, Ask::Color, Ask::BareSame, Ask::BareNew, Ask::SettingAgain, Ask::ActorAgain];

fn choose(lex: &Lex, heads: &Heads, previous: &Episode, colors: &BTreeSet<String>) -> Ask {
    if colors.len() < 2 { return Ask::Color; }
    let sentence = words_of(lex, previous);
    let actor_margin = margin(&heads.actor, &columns_of(lex, &sentence, false));
    let mut place_columns = columns_of(lex, &sentence, false);
    place_columns.push((lex.empty.clone(), String::new()));
    let place_margin = margin(&heads.place, &place_columns);
    let mut best = Ask::Setting;
    let mut best_score = f32::NEG_INFINITY;
    for ask in ASKS {
        let score = match ask {
            Ask::Setting | Ask::SettingAgain | Ask::BareSame => 1.0 / (1.0 + place_margin),
            Ask::Actor | Ask::ActorAgain | Ask::BareNew => 1.0 / (1.0 + actor_margin),
            Ask::Both => 0.2 / (1.0 + actor_margin.min(place_margin)),
            Ask::Color => 0.0,
        };
        if score > best_score {
            best = ask;
            best_score = score;
        }
    }
    best
}

fn noisy(rng: &mut Rng, bit: bool) -> bool {
    if rng.unit() < NOISE { !bit } else { bit }
}

fn realize(lex: &Lex, rng: &mut Rng, previous: &Episode, ask: Ask) -> Episode {
    match ask {
        Ask::Setting | Ask::SettingAgain => Episode {
            actor: previous.actor,
            place: Some(draw_other(rng, previous.place.unwrap_or(usize::MAX), &TRAIN_PLACES, lex)),
            color: previous.color,
        },
        Ask::Actor | Ask::ActorAgain => Episode {
            actor: draw_other(rng, previous.actor, &TRAIN_ACTORS, lex),
            place: previous.place,
            color: previous.color,
        },
        Ask::Both => Episode {
            actor: draw_other(rng, previous.actor, &TRAIN_ACTORS, lex),
            place: Some(draw_other(rng, previous.place.unwrap_or(usize::MAX), &TRAIN_PLACES, lex)),
            color: previous.color,
        },
        Ask::Color => Episode {
            actor: previous.actor,
            place: previous.place,
            color: draw_other(rng, previous.color, &COLORS, lex),
        },
        Ask::BareSame => Episode { actor: previous.actor, place: None, color: previous.color },
        Ask::BareNew => Episode { actor: draw_other(rng, previous.actor, &TRAIN_ACTORS, lex), place: None, color: previous.color },
    }
}

fn draw_other(rng: &mut Rng, current: usize, names: &[&str], lex: &Lex) -> usize {
    let mut next = lex.word(names[rng.index(names.len())]);
    while next == current { next = lex.word(names[rng.index(names.len())]); }
    next
}

fn change_bits(previous: &Episode, next: &Episode) -> (bool, bool) {
    (previous.actor != next.actor, previous.place != next.place)
}

fn views_of(lex: &Lex, episode: &Episode, grouped: bool) -> Vec<Vec<String>> {
    let actor = lex.words[episode.actor].clone();
    let color = lex.words[episode.color].clone();
    let mut views = Vec::new();
    if let Some(place) = episode.place {
        let place = lex.words[place].clone();
        views.push(vec!["at".into(), place.clone(), actor.clone(), "is".into(), color.clone()]);
        if grouped {
            views.push(vec![actor.clone(), "is".into(), color.clone(), "at".into(), place.clone(), "now".into()]);
            views.push(vec!["at".into(), place.clone(), "the".into(), actor.clone(), "is".into(), color.clone()]);
            views.push(vec!["seen".into(), actor, "is".into(), color, "at".into(), place]);
        }
    } else {
        views.push(vec![actor.clone(), "is".into(), color.clone()]);
        if grouped {
            views.push(vec!["the".into(), actor.clone(), "is".into(), color.clone()]);
            views.push(vec![actor.clone(), "is".into(), color.clone(), "now".into()]);
            views.push(vec!["seen".into(), actor, "is".into(), color]);
        }
    }
    views
}

fn words_of(lex: &Lex, episode: &Episode) -> Vec<String> {
    views_of(lex, episode, false).pop().unwrap()
}

#[derive(Clone, PartialEq, Eq, Debug)]
struct Binding {
    actor: String,
    place: Option<String>,
}

fn observe(before: &[String], after: &[String], actor_changed: bool, setting_changed: bool, colors: &mut BTreeSet<String>) -> Option<Binding> {
    let prev = content(before);
    let next = content(after);
    let new: Vec<&str> = next.iter().copied().filter(|word| !prev.contains(word)).collect();
    let gone: Vec<&str> = prev.iter().copied().filter(|word| !next.contains(word)).collect();
    let stable: Vec<&str> = next.iter().copied().filter(|word| prev.contains(word)).collect();
    if !actor_changed && !setting_changed {
        for word in new.into_iter().chain(gone) {
            colors.insert(word.to_string());
        }
        return None;
    }
    if actor_changed && setting_changed {
        return None;
    }
    let role_new: Vec<&str> = new.into_iter().filter(|word| !colors.contains(*word)).collect();
    let role_stable: Vec<&str> = stable.into_iter().filter(|word| !colors.contains(*word)).collect();
    let role_gone: Vec<&str> = gone.into_iter().filter(|word| !colors.contains(*word)).collect();
    if setting_changed && !actor_changed && role_new.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_stable[0].to_string(), place: Some(role_new[0].to_string()) });
    }
    if setting_changed && !actor_changed && role_new.is_empty() && role_gone.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_stable[0].to_string(), place: None });
    }
    if actor_changed && !setting_changed && role_new.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_new[0].to_string(), place: Some(role_stable[0].to_string()) });
    }
    if actor_changed && !setting_changed && role_new.len() == 1 && role_stable.is_empty() {
        return Some(Binding { actor: role_new[0].to_string(), place: None });
    }
    None
}

fn content(words: &[String]) -> Vec<&str> {
    words.iter().map(String::as_str).filter(|word| !matches!(*word, "at" | "during" | "is" | "the" | "now" | "seen" | "here")).collect()
}

struct Item {
    words: Vec<String>,
    actor: String,
    place: Option<String>,
}

fn build_tests(lex: &Lex, rng: &mut Rng) -> (Vec<Item>, Vec<Item>, Vec<Item>) {
    let mut place_first = Vec::new();
    let mut bare = Vec::new();
    let mut during = Vec::new();
    for _ in 0..PLACE_TESTS {
        place_first.push(test_item(lex, rng, true, false));
    }
    for _ in 0..BARE_TESTS {
        bare.push(test_item(lex, rng, false, false));
    }
    for _ in 0..DURING_TESTS {
        during.push(test_item(lex, rng, true, true));
    }
    (place_first, bare, during)
}

fn test_item(lex: &Lex, rng: &mut Rng, placed: bool, during: bool) -> Item {
    let actor = TEST_ACTORS[rng.index(TEST_ACTORS.len())].to_string();
    let color = COLORS[rng.index(COLORS.len())].to_string();
    let place = if placed { Some(TEST_PLACES[rng.index(TEST_PLACES.len())].to_string()) } else { None };
    let words = if let Some(place) = &place {
        if during {
            vec!["during".into(), place.clone(), actor.clone(), "is".into(), color]
        } else {
            vec!["at".into(), place.clone(), actor.clone(), "is".into(), color]
        }
    } else {
        vec![actor.clone(), "is".into(), color]
    };
    let _ = lex;
    Item { words, actor, place }
}

fn evaluate(heads: &Heads, lex: &Lex, tests: &(Vec<Item>, Vec<Item>, Vec<Item>)) -> Score {
    let (place_hits, place_entity) = rate(heads, lex, &tests.0);
    let (bare_hits, bare_entity) = rate(heads, lex, &tests.1);
    let (during_hits, _) = rate(heads, lex, &tests.2);
    Score { place_exact: place_hits, bare_exact: bare_hits, during_exact: during_hits, place_entity, bare_entity }
}

fn rate(heads: &Heads, lex: &Lex, items: &[Item]) -> (f64, f64) {
    let mut exact = 0.0;
    let mut copied = 0.0;
    for item in items {
        let columns = columns_of(lex, &item.words, true);
        let actor = &columns[argmax(&heads.actor, &columns)].1;
        let mut place_columns = columns.clone();
        place_columns.push((lex.empty.clone(), String::new()));
        let place = &place_columns[argmax(&heads.place, &place_columns)].1;
        let place_ok = match &item.place {
            Some(expected) => place == expected,
            None => place.is_empty(),
        };
        if actor == &item.actor && place_ok { exact += 1.0; }
        if item.place.is_some() && place == &item.actor { copied += 1.0; }
        if item.place.is_none() && place == &item.actor { copied += 1.0; }
    }
    (exact / items.len() as f64, copied / items.len() as f64)
}

fn columns_of(lex: &Lex, words: &[String], keep_during: bool) -> Vec<(Vec<f32>, String)> {
    words.iter().filter_map(|word| {
        if matches!(word.as_str(), "at" | "is" | "now" | "seen" | "here") { return None; }
        if word == "the" { return None; }
        if word == "during" && !keep_during { return None; }
        Some((lex.embed[lex.word(word)].clone(), word.clone()))
    }).collect()
}

fn margin(head: &[f32], columns: &[(Vec<f32>, String)]) -> f32 {
    let mut best = f32::NEG_INFINITY;
    let mut second = f32::NEG_INFINITY;
    for (vector, _) in columns {
        let score = dot(head, vector);
        if score > best {
            second = best;
            best = score;
        } else if score > second {
            second = score;
        }
    }
    if second == f32::NEG_INFINITY { 1.0 } else { best - second }
}

fn argmax(head: &[f32], columns: &[(Vec<f32>, String)]) -> usize {
    columns.iter().enumerate().max_by(|(_, left), (_, right)| dot(head, &left.0).total_cmp(&dot(head, &right.0))).map(|(index, _)| index).unwrap()
}

fn softmax_grad(head: &[f32], columns: &[Vec<f32>], target: usize) -> Vec<f32> {
    let scores: Vec<f32> = columns.iter().map(|column| dot(head, column)).collect();
    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let weights: Vec<f32> = scores.iter().map(|score| (score - max).exp()).collect();
    let total = weights.iter().sum::<f32>().max(1e-8);
    let mut grad = vec![0.0f32; head.len()];
    for (index, column) in columns.iter().enumerate() {
        let mark = if index == target { 1.0 } else { 0.0 };
        let share = weights[index] / total - mark;
        for (slot, value) in grad.iter_mut().zip(column) {
            *slot += share * value;
        }
    }
    grad
}

fn sample_episode(lex: &Lex, rng: &mut Rng, placed: bool, train: bool) -> Episode {
    let actors = if train { &TRAIN_ACTORS[..] } else { &TEST_ACTORS[..] };
    let places = if train { &TRAIN_PLACES[..] } else { &TEST_PLACES[..] };
    Episode {
        actor: lex.word(actors[rng.index(actors.len())]),
        place: if placed { Some(lex.word(places[rng.index(places.len())])) } else { None },
        color: lex.word(COLORS[rng.index(COLORS.len())]),
    }
}

fn build_lex(rng: &mut Rng) -> Lex {
    let actor = random_vec(rng);
    let place = random_vec(rng);
    let color = random_vec(rng);
    let other = random_vec(rng);
    let mut words = Vec::new();
    let mut embed = Vec::new();
    let mut push = |name: &str, prototype: &[f32]| {
        words.push(name.to_string());
        embed.push(normalize(&add_noise(prototype, rng)));
    };
    for name in TRAIN_ACTORS.iter().chain(TEST_ACTORS.iter()) { push(name, &actor); }
    for name in TRAIN_PLACES.iter().chain(TEST_PLACES.iter()) { push(name, &place); }
    for name in COLORS { push(name, &color); }
    for name in ["at", "during", "is", "the"].into_iter().chain(DISTRACTORS) { push(name, &other); }
    Lex { embed, empty: random_vec(rng), words }
}

fn add_noise(prototype: &[f32], rng: &mut Rng) -> Vec<f32> {
    prototype.iter().map(|value| value + 0.25 * rng.normal()).collect()
}

fn random_vec(rng: &mut Rng) -> Vec<f32> {
    normalize(&(0..DIM).map(|_| rng.normal()).collect::<Vec<_>>())
}

fn normalize(row: &[f32]) -> Vec<f32> {
    let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt().max(1e-8);
    row.iter().map(|value| value / norm).collect()
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn add(into: &mut [f32], row: &[f32]) {
    for (slot, value) in into.iter_mut().zip(row) { *slot += value; }
}

fn descend(head: &mut [f32], grad: &[f32], scale: f32) {
    for (slot, value) in head.iter_mut().zip(grad) { *slot -= scale * value; }
}

#[cfg(test)]
mod binding {
    use super::{observe, Binding};
    use std::collections::BTreeSet;

    #[test]
    fn a_setting_change_names_the_new_place_after_color_is_known() {
        let before = words("at dova neri is blue");
        let after = words("at tali neri is blue");
        let mut colors = BTreeSet::from(["blue".to_string()]);
        let bound = observe(&before, &after, false, true, &mut colors).unwrap();
        assert_eq!(bound, Binding { actor: "neri".into(), place: Some("tali".into()) });
    }

    #[test]
    fn a_color_change_is_not_a_role() {
        let before = words("at dova neri is blue");
        let after = words("at dova neri is red");
        let mut colors = BTreeSet::new();
        assert!(observe(&before, &after, false, false, &mut colors).is_none());
        assert!(colors.contains("red"));
    }

    #[test]
    fn both_changes_are_not_bound() {
        let before = words("at dova neri is blue");
        let after = words("at tali sumi is blue");
        let mut colors = BTreeSet::from(["blue".to_string()]);
        assert!(observe(&before, &after, true, true, &mut colors).is_none());
    }

    fn words(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_string).collect()
    }
}
