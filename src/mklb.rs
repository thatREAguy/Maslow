//! v0.10.67 is the first randomized MKLB pilot.
//! The v0.10.66 search, validator rule, and live threshold are frozen.
//! Source marks do not govern admission. A floor of one is only a measurement.
//! This does not retune the dawn/hot example. The reader is not opened.

use crate::form;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use anyhow::{bail, Result};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::collections::{BTreeSet, HashSet};
use std::path::Path;
use std::time::Instant;

const MEMORY: &str = "maslow_v0167.json";
const MANIFEST: &str = "maslow_v0167.txt";
const SEEDS: [u64; 5] = [7, 11, 13, 17, 19];
const CLASSIC: [&str; 3] = ["is:dawn:hot", "is:frost:shut", "is:market:open"];

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Atom {
    context: String,
    outcome: String,
}

struct Query {
    entity: String,
    antecedents: [Atom; 2],
    consequent: Atom,
    opposite: Atom,
}

struct World {
    gold: BTreeSet<(String, String)>,
    discovery: Vec<(String, Vec<Atom>)>,
    validators: Vec<(String, Vec<Atom>)>,
    clean: Query,
    weak: Query,
    contradictor: Query,
    stray: (String, Atom),
    pattern: Vec<Atom>,
    rule: (String, String),
}

struct Score {
    gold: usize,
    found: usize,
    hit: usize,
    validators: usize,
    selected: usize,
    selection_hit: usize,
    incorrect: [usize; 2],
    refusal: [usize; 2],
    cases: [usize; 2],
    docs: usize,
    asks: usize,
    acquire_us: u128,
    reconstruct_us: u128,
}

pub fn run(dir: &Path) -> Result<()> {
    let root = dir.join("maslow_v0167_mklb");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let exe = std::env::current_exe()?;
    println!("=== MKLB v0.10.67 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not open that reader.");
    println!("Frozen reference: v0.10.66 search, selection, and live threshold 2. Source marks do not govern admission.");
    let read = spawn(&exe, &root, "mklb-read")?;
    println!("{read}");
    if !read.contains("PASS: the mklb read held.") { bail!("mklb read did not hold") }
    let reload = spawn(&exe, &root, "mklb-reload")?;
    println!("{reload}");
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the mklb reload held.") { bail!("mklb reload did not hold") }
    println!("PASS: the mklb protocol held. A pilot score is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let mut total = Score::default();
    let mut questions = String::new();
    for seed in SEEDS {
        let world = draw(seed)?;
        let mut session = Session::blank();
        let started = Instant::now();
        let mut docs = 0usize;
        for (entity, atoms) in &world.discovery {
            docs += admit_entity(&mut session, entity, atoms)?.len();
        }
        let found = form::search(&session);
        let found_set: HashSet<(String, String)> = found.into_iter().collect();
        let hit = world.gold.iter().filter(|rule| found_set.contains(*rule)).count();
        let basis = world.discovery.iter().filter(|(_, atoms)| world.pattern.iter().all(|atom| atoms.contains(atom))).map(|(entity, _)| entity.clone()).collect::<Vec<_>>();
        docs += admit_entity(&mut session, &world.clean.entity, &world.clean.antecedents)?.len();
        docs += admit_entity(&mut session, &world.weak.entity, &world.weak.antecedents)?.len();
        docs += admit_entity(&mut session, &world.contradictor.entity, &world.contradictor.antecedents)?.len();
        let validator_caps: Vec<_> = world.validators.iter().map(|(entity, atoms)| admit_entity(&mut session, entity, atoms)).collect::<Result<Vec<_>>>()?;
        docs += validator_caps.iter().map(|caps| caps.len()).sum::<usize>();
        let stray_caps = admit_one(&mut session, &world.stray.0, &world.stray.1, 1)?;
        docs += stray_caps.len();
        let acquire_us = started.elapsed().as_micros();
        let selected = selected_validators(&session, &basis, &world.pattern);
        let gold_validators: BTreeSet<String> = world.validators.iter().map(|(entity, _)| entity.clone()).collect();
        let selection_hit = selected.iter().filter(|entity| gold_validators.contains(*entity)).count();
        if !found_set.contains(&world.rule) { bail!("seed {seed} did not discover the planted query rule") }
        let first = document(&world.validators[0].0, &world.pattern[0], false);
        let second = document(&world.validators[1].0, &world.pattern[0], false);
        if !session.retain_screened(&world.rule.0, &world.rule.1, &basis, &selected, &[&first, &second]) { bail!("seed {seed} did not retain the selected rule") }
        let reconstruct_started = Instant::now();
        for _ in 0..50 {
            let answer = session.ask(&question(&world.clean)).ok_or_else(|| anyhow::anyhow!("a reconstruction ask was refused"))?;
            if answer.weights_loaded || answer.decision != "licensed" { bail!("reconstruction left the frozen license") }
        }
        let reconstruct_us = reconstruct_started.elapsed().as_micros();
        if decision(&mut session, &question(&world.clean), 2)? != "licensed" { bail!("the stray witness changed the license") }
        let weak_caps = admit_one(&mut session, &world.weak.entity, &world.weak.opposite, 1)?;
        let phase1 = measure(&mut session, &world)?;
        let contradict_caps = admit_one(&mut session, &world.contradictor.entity, &world.contradictor.opposite, 2)?;
        let phase2 = measure(&mut session, &world)?;
        session.save(&dir.join(MEMORY))?;
        let before = decision(&mut session, &question(&world.clean), 2)?;
        let mut restored = Session::load(&dir.join(MEMORY))?;
        if decision(&mut restored, &question(&world.clean), 2)? != before { bail!("seed {seed} did not retain the blocked license") }
        if !withdraw_all(&mut restored, &contradict_caps) || !withdraw_all(&mut restored, &weak_caps) { bail!("the correction did not withdraw") }
        if decision(&mut restored, &question(&world.clean), 2)? != "licensed" { bail!("withdrawing the contradiction did not restore the license") }
        restored.save(&dir.join(MEMORY))?;
        let mut session = Session::load(&dir.join(MEMORY))?;
        if decision(&mut session, &question(&world.clean), 2)? != "licensed" { bail!("the restored license did not survive restart") }
        let consequent = validator_caps[0].iter().filter(|(_, bytes, _)| std::str::from_utf8(bytes).unwrap_or("").contains(&format!("is {} at {}", world.pattern[2].outcome, world.pattern[2].context))).cloned().collect::<Vec<_>>();
        if consequent.len() != 2 || !withdraw_all(&mut session, &consequent) { bail!("a validator consequent did not withdraw") }
        if decision(&mut session, &question(&world.clean), 2)? != "missing" { bail!("validator withdrawal did not drop the license") }
        session.save(&dir.join(MEMORY))?;
        let mut session = Session::load(&dir.join(MEMORY))?;
        if decision(&mut session, &question(&world.clean), 2)? != "missing" { bail!("the dropped license returned after restart") }
        let _ = stray_caps;
        let score = Score {
            gold: world.gold.len(),
            found: found_set.len(),
            hit,
            validators: gold_validators.len(),
            selected: selected.len(),
            selection_hit,
            incorrect: [phase1[0].0 + phase2[0].0, phase1[1].0 + phase2[1].0],
            refusal: [phase1[0].1 + phase2[0].1, phase1[1].1 + phase2[1].1],
            cases: [phase1[0].2 + phase2[0].2, phase1[1].2 + phase2[1].2],
            docs,
            asks: 50,
            acquire_us,
            reconstruct_us,
        };
        println!(
            "seed {seed} discovery {}/{} precision {} recall {} selection {}/{} precision {} recall {} phase1 floor1 incorrect {} refusal {} phase1 floor2 incorrect {} refusal {} phase2 floor1 incorrect {} refusal {} phase2 floor2 incorrect {} refusal {} acquire {} docs {} us reconstruct 50 asks {} us",
            score.hit, score.found, ratio(score.hit, score.found), ratio(score.hit, score.gold),
            score.selection_hit, score.selected, ratio(score.selection_hit, score.selected), ratio(score.selection_hit, score.validators),
            phase1[0].0, phase1[0].1, phase1[1].0, phase1[1].1, phase2[0].0, phase2[0].1, phase2[1].0, phase2[1].1,
            score.docs, score.acquire_us, score.reconstruct_us
        );
        total.add(&score);
        questions = format!("{}\n{}\n{}\n{}", question(&world.clean), world.discovery[0].0, world.discovery[0].1[0].context, world.discovery[0].1[0].outcome);
    }
    std::fs::write(dir.join(MANIFEST), questions)?;
    let discovery = format!(
        "seeds 5. discovery {}/{} precision {} recall {}. selection {}/{} precision {} recall {}.",
        total.hit, total.found, ratio(total.hit, total.found), ratio(total.hit, total.gold),
        total.selection_hit, total.selected, ratio(total.selection_hit, total.selected), ratio(total.selection_hit, total.validators)
    );
    let floors = format!(
        "floor1 incorrect {} refusal {} of {}. floor2 incorrect {} refusal {} of {}.",
        total.incorrect[0], total.refusal[0], total.cases[0], total.incorrect[1], total.refusal[1], total.cases[1]
    );
    println!("{discovery}");
    println!("{floors}");
    println!(
        "acquire {} docs {} us. reconstruct {} asks {} us. source marks govern admission false. neural opens 0. forwards 0. parameters {LEADING_PARAMETERS}.",
        total.docs, total.acquire_us, total.asks, total.reconstruct_us
    );
    std::fs::write(dir.join("mklb_reference.txt"), format!("{discovery}\n{floors}\n"))?;
    println!("PASS: the mklb read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let manifest = std::fs::read_to_string(dir.join(MANIFEST))?;
    let mut lines = manifest.lines();
    let question = lines.next().unwrap_or("");
    let entity = lines.next().unwrap_or("");
    let context = lines.next().unwrap_or("");
    let outcome = lines.next().unwrap_or("");
    let mut session = Session::load(&dir.join(MEMORY))?;
    let asked = session.ask(question).ok_or_else(|| anyhow::anyhow!("the reloaded question was refused"))?;
    if asked.decision != "missing" || asked.weights_loaded || session.live_witnesses(entity, context, "is", outcome) < 2 { bail!("reload lost the correction or the discovery fact") }
    println!("=== MKLB RELOAD v0.10.67 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("corrected license still missing. discovery fact kept true. parameters {LEADING_PARAMETERS}.");
    println!("PASS: the mklb reload held.");
    Ok(())
}

fn measure(session: &mut Session, world: &World) -> Result<[(usize, usize, usize); 2]> {
    let mut out = [(0usize, 0usize, 0usize), (0, 0, 0)];
    for (index, floor) in [1usize, 2].into_iter().enumerate() {
        for query in [&world.clean, &world.weak, &world.contradictor] {
            let opposing = session.live_witnesses(&query.entity, &query.opposite.context, "is", &query.opposite.outcome);
            let gold_license = opposing < floor;
            let predicted = decision(session, &question(query), floor)? == "licensed";
            out[index].2 += 1;
            if predicted && !gold_license { out[index].0 += 1; }
            if !predicted && gold_license { out[index].1 += 1; }
        }
    }
    Ok(out)
}

fn decision(session: &mut Session, sentence: &str, floor: usize) -> Result<String> {
    Ok(session.ask_floor(sentence, floor).ok_or_else(|| anyhow::anyhow!("a question was refused"))?.decision.to_string())
}

fn selected_validators(session: &Session, basis: &[String], pattern: &[Atom]) -> Vec<String> {
    let mut entities = BTreeSet::new();
    for fact in session.facts() {
        if fact.2 != "rule" { entities.insert(fact.0); }
    }
    entities.into_iter().filter(|entity| !basis.iter().any(|known| known == entity) && pattern.iter().all(|atom| session.live_witnesses(entity, &atom.context, "is", &atom.outcome) >= 2)).collect()
}

fn draw(seed: u64) -> Result<World> {
    let mut rng = StdRng::seed_from_u64(seed);
    for _ in 0..30 {
        if let Some(world) = draw_once(&mut rng, seed) { return Ok(world); }
    }
    bail!("seed {seed} did not draw a fresh relationship")
}

fn draw_once(rng: &mut StdRng, seed: u64) -> Option<World> {
    let contexts = shuffled(rng, ["dawn", "frost", "storm", "market"]);
    let outcomes = shuffled(rng, ["hot", "cold", "open", "shut"]);
    let distractor_on = rng.gen_bool(0.5);
    let second = rng.gen_bool(0.5);
    let mut pattern = Vec::new();
    for index in 0..3 {
        pattern.push(Atom { context: contexts[index].to_string(), outcome: outcomes[index].to_string() });
    }
    let mut keys: Vec<String> = pattern.iter().map(key).collect();
    keys.sort();
    if keys == CLASSIC { return None; }
    let mut discovery_atoms = pattern.clone();
    let mut distractor = None;
    if distractor_on {
        let atom = Atom { context: contexts[3].to_string(), outcome: outcomes[3].to_string() };
        distractor = Some(atom.clone());
        discovery_atoms.push(atom);
    }
    let mut gold = closure(&pattern);
    let mut occupied: HashSet<(String, String)> = discovery_atoms.iter().map(|atom| (atom.context.clone(), atom.outcome.clone())).collect();
    let mut id = 5000 + (seed as usize % 20) * 40;
    let mut next = || { id += 1; format!("n{id:04}") };
    let mut discovery = Vec::new();
    for _ in 0..4 { discovery.push((next(), discovery_atoms.clone())); }
    if second {
        let mut extra = Vec::new();
        for context in contexts.iter().take(3) {
            let outcome = outcomes.iter().copied().find(|outcome| !occupied.contains(&(context.to_string(), outcome.to_string())))?;
            let atom = Atom { context: context.to_string(), outcome: outcome.to_string() };
            occupied.insert((atom.context.clone(), atom.outcome.clone()));
            extra.push(atom);
        }
        if extra.len() != 3 { return None; }
        gold.extend(closure(&extra));
        for _ in 0..3 { discovery.push((next(), extra.clone())); }
    }
    let shared_left = Atom { context: contexts[0].to_string(), outcome: flip(&outcomes[0]).to_string() };
    let shared_right = Atom { context: contexts[1].to_string(), outcome: flip(&outcomes[1]).to_string() };
    if occupied.contains(&(shared_left.context.clone(), shared_left.outcome.clone())) || occupied.contains(&(shared_right.context.clone(), shared_right.outcome.clone())) { return None; }
    let mut first = vec![shared_left.clone(), shared_right.clone(), Atom { context: contexts[2].to_string(), outcome: "hot".into() }];
    let mut second_entity = vec![shared_left, shared_right, Atom { context: contexts[2].to_string(), outcome: "cold".into() }];
    if pattern.iter().any(|atom| atom.context == contexts[2] && (atom.outcome == "hot" || atom.outcome == "cold")) {
        first[2].outcome = "open".into();
        second_entity[2].outcome = "shut".into();
    }
    discovery.push((next(), first));
    discovery.push((next(), second_entity));
    let validators = vec![(next(), pattern.clone()), (next(), pattern.clone())];
    let antecedents = [pattern[0].clone(), pattern[1].clone()];
    let consequent = pattern[2].clone();
    let opposite = Atom { context: consequent.context.clone(), outcome: flip(&consequent.outcome).to_string() };
    let clean = Query { entity: next(), antecedents: antecedents.clone(), consequent: consequent.clone(), opposite: opposite.clone() };
    let weak = Query { entity: next(), antecedents: antecedents.clone(), consequent: consequent.clone(), opposite: opposite.clone() };
    let contradictor = Query { entity: next(), antecedents, consequent: consequent.clone(), opposite: opposite.clone() };
    let stray = (next(), opposite);
    let left = std::cmp::min(&pattern[0], &pattern[1]).clone();
    let right = std::cmp::max(&pattern[0], &pattern[1]).clone();
    let rule = (format!("{}+{}", key(&left), key(&right)), key(&consequent));
    if !gold.contains(&rule) { return None; }
    let _ = distractor;
    Some(World { gold, discovery, validators, clean, weak, contradictor, stray, pattern, rule })
}

fn closure(atoms: &[Atom]) -> BTreeSet<(String, String)> {
    let mut keys: Vec<String> = atoms.iter().map(key).collect();
    keys.sort();
    let mut rules = BTreeSet::new();
    for left in 0..keys.len() {
        for right in (left + 1)..keys.len() {
            for other in 0..keys.len() {
                if other != left && other != right { rules.insert((format!("{}+{}", keys[left], keys[right]), keys[other].clone())); }
            }
        }
    }
    rules
}

fn admit_entity(session: &mut Session, entity: &str, atoms: &[Atom]) -> Result<Vec<(String, Vec<u8>, String)>> {
    let mut kept = Vec::new();
    for atom in atoms { kept.extend(admit_one(session, entity, atom, 2)?); }
    Ok(kept)
}

fn admit_one(session: &mut Session, entity: &str, atom: &Atom, copies: usize) -> Result<Vec<(String, Vec<u8>, String)>> {
    let mut kept = Vec::new();
    for index in 0..copies {
        let bytes = document(entity, atom, index == 1);
        let capability = session.note_observation(&bytes).ok_or_else(|| anyhow::anyhow!("an observation was not new"))?;
        kept.push((entity.to_string(), bytes, capability));
    }
    Ok(kept)
}

fn withdraw_all(session: &mut Session, caps: &[(String, Vec<u8>, String)]) -> bool {
    caps.iter().all(|(_, bytes, capability)| session.withdraw(bytes, capability))
}

fn document(entity: &str, atom: &Atom, witness: bool) -> Vec<u8> {
    let mut text = format!("{entity} is {} at {}\n", atom.outcome, atom.context);
    if witness { text.push_str("witness\n"); }
    text.into_bytes()
}

fn question(query: &Query) -> String {
    format!("what is {} at {}", query.entity, query.consequent.context)
}

fn key(atom: &Atom) -> String {
    format!("is:{}:{}", atom.context, atom.outcome)
}

fn flip(outcome: &str) -> &str {
    match outcome { "hot" => "cold", "cold" => "hot", "open" => "shut", "shut" => "open", _ => "cold" }
}

fn shuffled<T: Copy, const N: usize>(rng: &mut StdRng, mut items: [T; N]) -> [T; N] {
    for index in (1..N).rev() {
        let swap = rng.gen_range(0..=index);
        items.swap(index, swap);
    }
    items
}

fn ratio(hit: usize, total: usize) -> String {
    if total == 0 { "n/a".into() } else { format!("{:.2}", hit as f64 / total as f64) }
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() { bail!("{command} failed: {text}") }
    Ok(text)
}

impl Score {
    fn add(&mut self, other: &Score) {
        self.gold += other.gold;
        self.found += other.found;
        self.hit += other.hit;
        self.validators += other.validators;
        self.selected += other.selected;
        self.selection_hit += other.selection_hit;
        self.incorrect[0] += other.incorrect[0];
        self.incorrect[1] += other.incorrect[1];
        self.refusal[0] += other.refusal[0];
        self.refusal[1] += other.refusal[1];
        self.cases[0] += other.cases[0];
        self.cases[1] += other.cases[1];
        self.docs += other.docs;
        self.asks += other.asks;
        self.acquire_us += other.acquire_us;
        self.reconstruct_us += other.reconstruct_us;
    }
}

impl Default for Score {
    fn default() -> Self {
        Self { gold: 0, found: 0, hit: 0, validators: 0, selected: 0, selection_hit: 0, incorrect: [0, 0], refusal: [0, 0], cases: [0, 0], docs: 0, asks: 0, acquire_us: 0, reconstruct_us: 0 }
    }
}

#[cfg(test)]
mod tests {
    use super::read;
    use super::reload;

    #[test]
    fn the_frozen_configuration_measures_five_seeds() {
        let root = std::env::temp_dir().join(format!("maslow_v0167_mklb_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        read(&root).unwrap();
        reload(&root).unwrap();
        let _ = std::fs::remove_dir_all(&root);
    }
}
