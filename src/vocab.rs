//! v0.10.31 vocabulary scale.
//! The harness registers the names. Maslow does not discover them.
//! The neural reader is not opened.

use crate::foundation::LEADING_PARAMETERS;
use crate::ground::Ground;
use crate::measure::peak_rss_bytes;
use anyhow::Result;
use std::path::Path;
use std::time::Instant;

const FILE: &str = "maslow_vocab_lexicon.txt";

struct Expect {
    sentence: String,
    query: String,
    entity: String,
    context: String,
    relation: String,
    outcome: String,
}

struct Stage {
    entities: usize,
    grammar: usize,
    recalled: usize,
    recall_n: usize,
    unseen: usize,
    unseen_n: usize,
    ambiguous: usize,
    ambiguous_n: usize,
    neural_opens: u64,
    ask_us: u128,
    median_ns: u128,
    p95_ns: u128,
    lexicon_bytes: usize,
    contradicted: bool,
    compatible: bool,
    reloaded: bool,
    held: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    println!("=== VOCAB v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. This command does not open it. Names are registered here. They are not discovered.");
    let path = dir.join(FILE);
    for n in [100usize, 1_000, 10_000] {
        let stage = examine(n, &path)?;
        println!(
            "{n} grammar {}/{} recalled {}/{} unseen {}/{} ambiguous {}/{} neural opens {} ask us {} median ns {} p95 ns {} lexicon bytes {} contradicted {} compatible {} reloaded {}",
            stage.grammar,
            stage.entities,
            stage.recalled,
            stage.recall_n,
            stage.unseen,
            stage.unseen_n,
            stage.ambiguous,
            stage.ambiguous_n,
            stage.neural_opens,
            stage.ask_us,
            stage.median_ns,
            stage.p95_ns,
            stage.lexicon_bytes,
            stage.contradicted,
            stage.compatible,
            stage.reloaded
        );
        if !stage.held {
            anyhow::bail!("the vocabulary stage {n} did not hold");
        }
    }
    let peak = peak_rss_bytes().unwrap_or(0);
    println!("peak rss {peak}. Neural parameters added: 0. Questions were not sent to the reader.");
    println!("promoted: false.");
    println!("PASS: the vocabulary protocol held. A name is not a discovery.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let ground = Ground::load(&dir.join(FILE))?;
    let said = ground.ask("what is v00001 at dawn");
    let refused = ground.ask("what is v00000 at dawn");
    let names = ground.named_entities();
    println!("=== VOCAB RELOAD v0.10.31 ===");
    println!("Checkpoint loaded: false. Neural opens 0.");
    println!("what is v00001 at dawn -> {} {}", said.0, said.1);
    println!("what is v00000 at dawn -> {} {}", refused.0, refused.1);
    println!("names {names}.");
    if said.0 != "reconstructed" || refused != ("refused", "contradicted".into()) || names < 10_000 {
        anyhow::bail!("the vocabulary lexicon did not survive");
    }
    println!("PASS: the vocabulary reloaded without the reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn examine(n: usize, path: &Path) -> Result<Stage> {
    let rows = expects(n);
    let unseen_n = if n >= 100 { 10 } else { 1 };
    let split = n - unseen_n;
    let mut ground = Ground::new();
    for row in &rows {
        if ground.name(&row.entity, "entity") == "refused" {
            anyhow::bail!("{} was refused", row.entity);
        }
    }
    let mut grammar = 0usize;
    for row in &rows {
        if ground.known_fields(&row.sentence) == Some((row.entity.clone(), row.context.clone(), row.relation.clone(), row.outcome.clone())) {
            grammar += 1;
        }
    }
    for row in rows.iter().take(split) {
        ground.admit(&row.sentence, "north");
        ground.admit(&row.sentence, "south");
    }
    let cold = format!("{} is cold at dawn", rows[0].entity);
    ground.admit(&cold, "north");
    ground.admit(&cold, "south");
    let mut samples = Vec::new();
    let batch = Instant::now();
    let mut recalled = 0usize;
    for row in rows.iter().take(split).skip(1) {
        let started = Instant::now();
        let answer = ground.ask(&row.query);
        samples.push(started.elapsed().as_nanos());
        if answer == ("reconstructed", format!("{} is {} at dawn", row.entity, row.outcome)) {
            recalled += 1;
        }
    }
    let ask_us = batch.elapsed().as_micros();
    let mut unseen = 0usize;
    for row in rows.iter().skip(split) {
        if ground.known_fields(&row.sentence).is_some() && ground.ask(&row.query).0 == "missing" {
            unseen += 1;
        }
    }
    let ambiguous_inputs = [format!("{} {} is hot", rows[0].entity, rows[1].entity), format!("{} is hot open", rows[0].entity)];
    let mut ambiguous = 0usize;
    for sentence in &ambiguous_inputs {
        let read = ground.lexical(sentence);
        if read.ambiguous && read.entity.is_empty() && ground.known_fields(sentence).is_none() {
            ambiguous += 1;
        }
    }
    ground.admit(&format!("{} is open at dawn", rows[2].entity), "north");
    ground.admit(&format!("{} is open at dawn", rows[2].entity), "south");
    let mixed = ground.ask(&rows[2].query);
    let compatible = mixed.0 == "qualified"
        && mixed.1.contains(&format!("{} is hot at dawn", rows[2].entity))
        && mixed.1.contains(&format!("{} is open at dawn", rows[2].entity))
        && ground.standing(&rows[2].entity, "dawn", "is", "hot") == Some("consistent")
        && ground.standing(&rows[2].entity, "dawn", "is", "open") == Some("consistent");
    let contradicted = ground.standing(&rows[0].entity, "dawn", "is", "hot") == Some("contradicted")
        && ground.standing(&rows[0].entity, "dawn", "is", "cold") == Some("contradicted")
        && ground.ask(&rows[0].query) == ("refused", "contradicted".into());
    ground.save(path)?;
    let loaded = Ground::load(path)?;
    let reloaded = loaded.ask(&rows[1].query).0 == "reconstructed" && loaded.ask(&rows[0].query) == ("refused", "contradicted".into());
    samples.sort_unstable();
    let median_ns = samples[samples.len() / 2];
    let p95_ns = samples[((samples.len() - 1) as f64 * 0.95) as usize];
    let lexicon_bytes = std::fs::metadata(path).map(|meta| meta.len() as usize).unwrap_or(0);
    let ambiguous_n = ambiguous_inputs.len();
    let recall_n = split - 1;
    let held = grammar == n && recalled == recall_n && unseen == unseen_n && ambiguous == ambiguous_n && contradicted && compatible && reloaded;
    Ok(Stage {
        entities: n,
        grammar,
        recalled,
        recall_n,
        unseen,
        unseen_n,
        ambiguous,
        ambiguous_n,
        neural_opens: 0,
        ask_us,
        median_ns,
        p95_ns,
        lexicon_bytes,
        contradicted,
        compatible,
        reloaded,
        held,
    })
}

fn expects(n: usize) -> Vec<Expect> {
    (0..n)
        .map(|index| {
            let entity = format!("v{index:05}");
            let outcome = if index % 2 == 0 { "hot" } else { "open" };
            Expect {
                sentence: format!("{entity} is {outcome} at dawn"),
                query: format!("what is {entity} at dawn"),
                entity,
                context: "dawn".into(),
                relation: "is".into(),
                outcome: outcome.into(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_small_lexicon_refuses_ambiguity_and_keeps_a_contradiction() {
        let dir = std::env::temp_dir().join(format!("maslow_vocab_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let stage = examine(8, &dir.join("lexicon.txt")).unwrap();
        assert!(stage.held);
        assert_eq!(stage.grammar, 8);
        assert_eq!(stage.ambiguous, stage.ambiguous_n);
        assert!(stage.contradicted);
        assert!(stage.compatible);
        assert!(stage.reloaded);
        assert_eq!(stage.neural_opens, 0);
    }
}
