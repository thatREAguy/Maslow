//! v0.10.269. The place can stay while the sentence leaves it unsaid.
//! Four rewrites of one sentence are not a new observation.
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

const TRAIN_ACTORS: [&str; 12] = ["neri", "sumi", "kela", "orin", "tavi", "lenn", "sora", "pim", "jori", "amos", "nesta", "quil"];
const TEST_ACTORS: [&str; 8] = ["vela", "brin", "yara", "cato", "milo", "idra", "noxa", "pell"];
const TRAIN_PLACES: [&str; 12] = ["dova", "tali", "merrow", "brant", "selby", "harth", "pinder", "ost", "venn", "cairn", "loden", "wisp"];
const TEST_PLACES: [&str; 8] = ["marel", "torin", "wex", "sul", "kev", "orra", "jin", "bast"];
const COLORS: [&str; 4] = ["blue", "red", "gold", "gray"];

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
    Omit,
    Restore,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Policy {
    Starved,
    Scheduled,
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
    contextual: bool,
}

impl Lex {
    fn word(&self, name: &str) -> usize {
        self.words.iter().position(|item| item == name).unwrap()
    }
}

struct Heads {
    actor: Vec<f32>,
    place: Vec<f32>,
}

#[derive(Clone)]
struct Episode {
    actor: usize,
    at: usize,
    says: bool,
    color: usize,
}

struct Score {
    place_exact: f64,
    bare_exact: f64,
    during_exact: f64,
    bare_entity: f64,
    bare_requests: f64,
}

pub fn run(dir: &Path) -> Result<()> {
    let seated = dir.join(OWN_FILE);
    let before = if seated.exists() { Some(std::fs::read(&seated)?) } else { None };
    println!("=== OMIT v0.10.269 ===");
    println!("This is not the seated reader. The seated file is not the learner.");
    println!("Where the actor is and whether the sentence says it are different states.");
    println!("A tie in the old choice keeps the earlier action. The action that leaves the place unsaid never wins.");
    println!("This schedule removes the mention, restores it for the same actor, then follows the less certain role.");
    println!("Four rewrites of one sentence are not a new observation. This command does not score them.");
    println!("One reader uses a shared direction for a role. The other scores a word by its neighbors, not by that direction.");
    println!("Exchanging the names is a separate score. Relation and outcome are not scored.");
    println!("Phase 2 is not this command. A shared suite gain is not this score. PEAK is not written.");
    println!("omit trials {TRIALS}. sensor readings {READINGS}. noise {NOISE:.2}. test place-first {PLACE_TESTS}. bare {BARE_TESTS}. during {DURING_TESTS}.");
    let mut starved = Score::default();
    let mut scheduled = Score::default();
    let mut context = Score::default();
    let mut shuffled = Score::default();
    let mut swapped_class = Swap::default();
    let mut swapped_context = Swap::default();
    for trial in 0..TRIALS {
        let class_lex = build_lex(&mut Rng { state: 11_000 + trial as u64 }, false);
        let context_lex = build_lex(&mut Rng { state: 12_000 + trial as u64 }, true);
        let tests = build_tests(&mut Rng { state: 13_000 + trial as u64 }, false);
        let crossed = build_tests(&mut Rng { state: 14_000 + trial as u64 }, true);
        let class_head = |seed| Heads {
            actor: random_vec(&mut Rng { state: seed }, DIM),
            place: random_vec(&mut Rng { state: seed + 1 }, DIM),
        };
        let context_head = Heads {
            actor: random_vec(&mut Rng { state: 15_000 + trial as u64 }, DIM * 2),
            place: random_vec(&mut Rng { state: 15_001 + trial as u64 }, DIM * 2),
        };
        let (one, requests) = train(&class_lex, &mut Rng { state: 16_000 + trial as u64 }, class_head(16_000 + trial as u64), Policy::Starved, false);
        let mut row = evaluate(&one, &class_lex, &tests);
        row.bare_requests = requests as f64;
        starved.add(&row);
        let (two, requests) = train(&class_lex, &mut Rng { state: 16_000 + trial as u64 }, class_head(17_000 + trial as u64), Policy::Scheduled, false);
        let mut row = evaluate(&two, &class_lex, &tests);
        row.bare_requests = requests as f64;
        scheduled.add(&row);
        swapped_class.add(&evaluate_swap(&two, &class_lex, &crossed));
        let (three, requests) = train(&context_lex, &mut Rng { state: 16_000 + trial as u64 }, context_head, Policy::Scheduled, false);
        let mut row = evaluate(&three, &context_lex, &tests);
        row.bare_requests = requests as f64;
        context.add(&row);
        swapped_context.add(&evaluate_swap(&three, &context_lex, &crossed));
        let (four, requests) = train(&class_lex, &mut Rng { state: 16_000 + trial as u64 }, class_head(18_000 + trial as u64), Policy::Scheduled, true);
        let mut row = evaluate(&four, &class_lex, &tests);
        row.bare_requests = requests as f64;
        shuffled.add(&row);
    }
    report("starved class", &starved);
    report("scheduled class", &scheduled);
    report("scheduled context", &context);
    report("shuffled class", &shuffled);
    println!(
        "omit swapped class place-first {:.1}%. during {:.1}%.",
        100.0 * swapped_class.place / TRIALS as f64,
        100.0 * swapped_class.during / TRIALS as f64
    );
    println!(
        "omit swapped context place-first {:.1}%. during {:.1}%.",
        100.0 * swapped_context.place / TRIALS as f64,
        100.0 * swapped_context.during / TRIALS as f64
    );
    println!("omit a rewritten sentence is not counted. the bare score and the during score stay separate.");
    println!("omit written false. phase 2 closed false.");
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
    println!("PASS: the omit simulator finished. A finished simulator is not a seated reader.");
    println!("This is not a 99.4% result.");
    println!("This is not autonomous learning.");
    Ok(())
}

fn report(name: &str, score: &Score) {
    let n = TRIALS as f64;
    println!(
        "omit {name} bare requests {:.1}. place-first {:.1}%. bare {:.1}%. during {:.1}%. entity-as-bare {:.1}%.",
        score.bare_requests / n,
        100.0 * score.place_exact / n,
        100.0 * score.bare_exact / n,
        100.0 * score.during_exact / n,
        100.0 * score.bare_entity / n
    );
}

struct Swap {
    place: f64,
    during: f64,
}

impl Swap {
    fn add(&mut self, other: &Swap) {
        self.place += other.place;
        self.during += other.during;
    }
}

impl Default for Swap {
    fn default() -> Self { Self { place: 0.0, during: 0.0 } }
}

impl Score {
    fn add(&mut self, other: &Score) {
        self.place_exact += other.place_exact;
        self.bare_exact += other.bare_exact;
        self.during_exact += other.during_exact;
        self.bare_entity += other.bare_entity;
        self.bare_requests += other.bare_requests;
    }
}

impl Default for Score {
    fn default() -> Self {
        Self { place_exact: 0.0, bare_exact: 0.0, during_exact: 0.0, bare_entity: 0.0, bare_requests: 0.0 }
    }
}

fn train(lex: &Lex, rng: &mut Rng, mut heads: Heads, policy: Policy, shuffle: bool) -> (Heads, usize) {
    let mut colors = BTreeSet::new();
    let mut previous = Episode {
        actor: lex.word(TRAIN_ACTORS[0]),
        at: lex.word(TRAIN_PLACES[0]),
        says: true,
        color: lex.word(COLORS[0]),
    };
    let mut bare_requests = 0usize;
    for step in 0..READINGS {
        let ask = next_ask(lex, &heads, &previous, &colors, policy, step);
        let episode = realize(lex, rng, &previous, ask);
        if previous.says && !episode.says { bare_requests += 1; }
        let (actor_changed, setting_changed) = change_bits(&previous, &episode);
        let reported = if shuffle { (rng.unit() < 0.5, rng.unit() < 0.5) } else { (noisy(rng, actor_changed), noisy(rng, setting_changed)) };
        let view = words_of(lex, &episode);
        if let Some(bound) = observe(&words_of(lex, &previous), &view, reported.0, reported.1, &mut colors) {
            let columns = candidates(lex, &view);
            if let Some(target) = columns.iter().position(|(_, word)| word == &bound.actor) {
                let cols: Vec<Vec<f32>> = columns.iter().map(|(vector, _)| vector.clone()).collect();
                let grad = softmax_grad(&heads.actor, &cols, target);
                descend(&mut heads.actor, &grad, LR);
            }
            let mut place_cols: Vec<Vec<f32>> = columns.iter().map(|(vector, _)| vector.clone()).collect();
            place_cols.push(lex.empty.clone());
            let place_target = bound.place.as_ref().and_then(|place| columns.iter().position(|(_, word)| word == place)).unwrap_or(place_cols.len() - 1);
            let grad = softmax_grad(&heads.place, &place_cols, place_target);
            descend(&mut heads.place, &grad, LR);
        }
        previous = episode;
    }
    (heads, bare_requests)
}

fn next_ask(lex: &Lex, heads: &Heads, previous: &Episode, colors: &BTreeSet<String>, policy: Policy, step: usize) -> Ask {
    if colors.len() < 2 { return Ask::Color; }
    match policy {
        Policy::Scheduled => match step % 4 {
            0 if previous.says => Ask::Omit,
            1 if !previous.says => Ask::Restore,
            _ => pick(lex, heads, previous),
        },
        Policy::Starved => pick_starved(lex, heads, previous),
    }
}

fn pick(lex: &Lex, heads: &Heads, previous: &Episode) -> Ask {
    let sentence = words_of(lex, previous);
    let actor_margin = margin(&heads.actor, &candidates(lex, &sentence));
    let mut place_columns = candidates(lex, &sentence);
    place_columns.push((lex.empty.clone(), String::new()));
    let place_margin = margin(&heads.place, &place_columns);
    let mut best = Ask::Setting;
    let mut best_score = f32::NEG_INFINITY;
    for ask in [Ask::Setting, Ask::Actor, Ask::Both] {
        let score = match ask {
            Ask::Setting => 1.0 / (1.0 + place_margin),
            Ask::Actor => 1.0 / (1.0 + actor_margin),
            _ => 0.2 / (1.0 + actor_margin.min(place_margin)),
        };
        if score > best_score {
            best = ask;
            best_score = score;
        }
    }
    best
}

fn pick_starved(lex: &Lex, heads: &Heads, previous: &Episode) -> Ask {
    let sentence = words_of(lex, previous);
    let actor_margin = margin(&heads.actor, &candidates(lex, &sentence));
    let mut place_columns = candidates(lex, &sentence);
    place_columns.push((lex.empty.clone(), String::new()));
    let place_margin = margin(&heads.place, &place_columns);
    let asks = [Ask::Setting, Ask::Actor, Ask::Both, Ask::Color, Ask::BareSame, Ask::BareNew, Ask::SettingAgain, Ask::ActorAgain];
    let mut best = Ask::Setting;
    let mut best_score = f32::NEG_INFINITY;
    for ask in asks {
        let score = match ask {
            Ask::Setting | Ask::SettingAgain | Ask::BareSame => 1.0 / (1.0 + place_margin),
            Ask::Actor | Ask::ActorAgain | Ask::BareNew => 1.0 / (1.0 + actor_margin),
            Ask::Both => 0.2 / (1.0 + actor_margin.min(place_margin)),
            Ask::Color | Ask::Omit | Ask::Restore => 0.0,
        };
        if score > best_score {
            best = ask;
            best_score = score;
        }
    }
    best
}

fn realize(lex: &Lex, rng: &mut Rng, previous: &Episode, ask: Ask) -> Episode {
    match ask {
        Ask::Setting | Ask::SettingAgain => Episode {
            actor: previous.actor,
            at: draw_other(rng, previous.at, &TRAIN_PLACES, lex),
            says: true,
            color: previous.color,
        },
        Ask::Actor | Ask::ActorAgain => Episode {
            actor: draw_other(rng, previous.actor, &TRAIN_ACTORS, lex),
            at: previous.at,
            says: previous.says,
            color: previous.color,
        },
        Ask::Both => Episode {
            actor: draw_other(rng, previous.actor, &TRAIN_ACTORS, lex),
            at: draw_other(rng, previous.at, &TRAIN_PLACES, lex),
            says: true,
            color: previous.color,
        },
        Ask::Color => Episode { actor: previous.actor, at: previous.at, says: previous.says, color: draw_other(rng, previous.color, &COLORS, lex) },
        Ask::BareSame | Ask::Omit => Episode { actor: previous.actor, at: previous.at, says: false, color: previous.color },
        Ask::BareNew => Episode {
            actor: draw_other(rng, previous.actor, &TRAIN_ACTORS, lex),
            at: previous.at,
            says: false,
            color: previous.color,
        },
        Ask::Restore => Episode { actor: previous.actor, at: previous.at, says: true, color: previous.color },
    }
}

fn draw_other(rng: &mut Rng, current: usize, names: &[&str], lex: &Lex) -> usize {
    let mut next = lex.word(names[rng.index(names.len())]);
    while next == current { next = lex.word(names[rng.index(names.len())]); }
    next
}

fn noisy(rng: &mut Rng, bit: bool) -> bool {
    if rng.unit() < NOISE { !bit } else { bit }
}

fn change_bits(previous: &Episode, next: &Episode) -> (bool, bool) {
    (previous.actor != next.actor, previous.at != next.at)
}

fn words_of(lex: &Lex, episode: &Episode) -> Vec<String> {
    let actor = lex.words[episode.actor].clone();
    let color = lex.words[episode.color].clone();
    if episode.says {
        vec!["at".into(), lex.words[episode.at].clone(), actor, "is".into(), color]
    } else {
        vec![actor, "is".into(), color]
    }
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
    if actor_changed && setting_changed { return None; }
    let role_new: Vec<&str> = new.iter().copied().filter(|word| !colors.contains(*word)).collect();
    let role_stable: Vec<&str> = stable.iter().copied().filter(|word| !colors.contains(*word)).collect();
    let role_gone: Vec<&str> = gone.iter().copied().filter(|word| !colors.contains(*word)).collect();
    if setting_changed && !actor_changed && role_new.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_stable[0].to_string(), place: Some(role_new[0].to_string()) });
    }
    if actor_changed && !setting_changed && role_new.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_new[0].to_string(), place: Some(role_stable[0].to_string()) });
    }
    if actor_changed && !setting_changed && role_new.len() == 1 && role_stable.is_empty() {
        return Some(Binding { actor: role_new[0].to_string(), place: None });
    }
    if !actor_changed && !setting_changed && new.len() == 1 && gone.len() == 1 {
        colors.insert(new[0].to_string());
        colors.insert(gone[0].to_string());
        return None;
    }
    if !actor_changed && !setting_changed && new.is_empty() && role_gone.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_stable[0].to_string(), place: None });
    }
    if !actor_changed && !setting_changed && gone.is_empty() && role_new.len() == 1 && role_stable.len() == 1 {
        return Some(Binding { actor: role_stable[0].to_string(), place: Some(role_new[0].to_string()) });
    }
    None
}

fn content(words: &[String]) -> Vec<&str> {
    words.iter().map(String::as_str).filter(|word| !is_function(word)).collect()
}

fn is_function(word: &str) -> bool {
    matches!(word, "at" | "during" | "is" | "the")
}

struct Item {
    words: Vec<String>,
    actor: String,
    place: Option<String>,
}

fn build_tests(rng: &mut Rng, crossed: bool) -> (Vec<Item>, Vec<Item>, Vec<Item>) {
    let mut place_first = Vec::new();
    let mut bare = Vec::new();
    let mut during = Vec::new();
    for _ in 0..PLACE_TESTS { place_first.push(test_item(rng, true, false, crossed)); }
    for _ in 0..BARE_TESTS { bare.push(test_item(rng, false, false, crossed)); }
    for _ in 0..DURING_TESTS { during.push(test_item(rng, true, true, crossed)); }
    (place_first, bare, during)
}

fn test_item(rng: &mut Rng, placed: bool, during: bool, crossed: bool) -> Item {
    let (actor, place_name) = if crossed {
        (TRAIN_PLACES[rng.index(TRAIN_PLACES.len())].to_string(), TRAIN_ACTORS[rng.index(TRAIN_ACTORS.len())].to_string())
    } else {
        (TEST_ACTORS[rng.index(TEST_ACTORS.len())].to_string(), TEST_PLACES[rng.index(TEST_PLACES.len())].to_string())
    };
    let color = COLORS[rng.index(COLORS.len())].to_string();
    let place = if placed { Some(place_name.clone()) } else { None };
    let words = if let Some(place) = &place {
        if during {
            vec!["during".into(), place.clone(), actor.clone(), "is".into(), color]
        } else {
            vec!["at".into(), place.clone(), actor.clone(), "is".into(), color]
        }
    } else {
        vec![actor.clone(), "is".into(), color]
    };
    Item { words, actor, place }
}

fn evaluate(heads: &Heads, lex: &Lex, tests: &(Vec<Item>, Vec<Item>, Vec<Item>)) -> Score {
    let (place_hits, _) = rate(heads, lex, &tests.0);
    let (bare_hits, bare_entity) = rate(heads, lex, &tests.1);
    let (during_hits, _) = rate(heads, lex, &tests.2);
    Score { place_exact: place_hits, bare_exact: bare_hits, during_exact: during_hits, bare_entity, bare_requests: 0.0 }
}

fn evaluate_swap(heads: &Heads, lex: &Lex, tests: &(Vec<Item>, Vec<Item>, Vec<Item>)) -> Swap {
    let (place, _) = rate(heads, lex, &tests.0);
    let (during, _) = rate(heads, lex, &tests.2);
    Swap { place, during }
}

fn rate(heads: &Heads, lex: &Lex, items: &[Item]) -> (f64, f64) {
    let mut exact = 0.0;
    let mut copied = 0.0;
    for item in items {
        let columns = candidates(lex, &item.words);
        let actor = &columns[argmax(&heads.actor, &columns)].1;
        let mut place_columns = columns.clone();
        place_columns.push((lex.empty.clone(), String::new()));
        let place = &place_columns[argmax(&heads.place, &place_columns)].1;
        let place_ok = match &item.place {
            Some(expected) => place == expected,
            None => place.is_empty(),
        };
        if actor == &item.actor && place_ok { exact += 1.0; }
        if place == &item.actor { copied += 1.0; }
    }
    (exact / items.len() as f64, copied / items.len() as f64)
}

fn candidates(lex: &Lex, words: &[String]) -> Vec<(Vec<f32>, String)> {
    words.iter().enumerate().filter_map(|(index, word)| {
        if is_function(word) { return None; }
        let vector = if lex.contextual { neighbors(lex, words, index) } else { lex.embed[lex.word(word)].clone() };
        Some((vector, word.clone()))
    }).collect()
}

fn neighbors(lex: &Lex, words: &[String], index: usize) -> Vec<f32> {
    let left = if index == 0 { vec![0.0; DIM] } else { lex.embed[lex.word(&words[index - 1])].clone() };
    let right = if index + 1 == words.len() { vec![0.0; DIM] } else { lex.embed[lex.word(&words[index + 1])].clone() };
    left.into_iter().chain(right).collect()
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
        for (slot, value) in grad.iter_mut().zip(column) { *slot += share * value; }
    }
    grad
}

fn build_lex(rng: &mut Rng, contextual: bool) -> Lex {
    let actor = random_vec(rng, DIM);
    let place = random_vec(rng, DIM);
    let color = random_vec(rng, DIM);
    let other = random_vec(rng, DIM);
    let mut words = Vec::new();
    let mut embed = Vec::new();
    let mut push = |name: &str, prototype: &[f32]| {
        words.push(name.to_string());
        let row = if contextual { random_vec(rng, DIM) } else { normalize(&prototype.iter().map(|value| value + 0.25 * rng.normal()).collect::<Vec<_>>()) };
        embed.push(row);
    };
    for name in TRAIN_ACTORS.iter().chain(TEST_ACTORS.iter()) { push(name, &actor); }
    for name in TRAIN_PLACES.iter().chain(TEST_PLACES.iter()) { push(name, &place); }
    for name in COLORS { push(name, &color); }
    for name in ["at", "during", "is", "the"] { push(name, &other); }
    let empty = if contextual { random_vec(rng, DIM * 2) } else { random_vec(rng, DIM) };
    Lex { embed, empty, words, contextual }
}

fn random_vec(rng: &mut Rng, width: usize) -> Vec<f32> {
    normalize(&(0..width).map(|_| rng.normal()).collect::<Vec<_>>())
}

fn normalize(row: &[f32]) -> Vec<f32> {
    let norm = row.iter().map(|value| value * value).sum::<f32>().sqrt().max(1e-8);
    row.iter().map(|value| value / norm).collect()
}

fn dot(left: &[f32], right: &[f32]) -> f32 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn descend(head: &mut [f32], grad: &[f32], scale: f32) {
    for (slot, value) in head.iter_mut().zip(grad) { *slot -= scale * value; }
}

#[cfg(test)]
mod checks {
    use super::{change_bits, observe, pick_starved, Ask, Binding, Episode, Heads};
    use std::collections::BTreeSet;

    #[test]
    fn a_tie_keeps_the_earlier_action() {
        let mut rng = super::Rng { state: 7 };
        let lex = super::build_lex(&mut rng, false);
        let heads = Heads { actor: super::random_vec(&mut rng, super::DIM), place: lex.embed[0].clone() };
        let previous = Episode { actor: lex.word("neri"), at: lex.word("dova"), says: true, color: lex.word("blue") };
        let chosen = pick_starved(&lex, &heads, &previous);
        assert!(chosen != Ask::BareSame);
        assert!(chosen != Ask::BareNew);
    }

    #[test]
    fn leaving_a_place_unsaid_is_not_a_color_and_is_not_a_move() {
        let before = words("at dova neri is blue");
        let after = words("neri is blue");
        let mut colors = BTreeSet::from(["blue".to_string()]);
        let bound = observe(&before, &after, false, false, &mut colors).unwrap();
        assert_eq!(bound, Binding { actor: "neri".into(), place: None });
        assert!(!colors.contains("dova"));
        let previous = Episode { actor: 0, at: 1, says: true, color: 2 };
        let next = Episode { actor: 0, at: 1, says: false, color: 2 };
        assert_eq!(change_bits(&previous, &next), (false, false));
    }

    fn words(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_string).collect()
    }
}
