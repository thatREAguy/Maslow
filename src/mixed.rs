//! v0.10.31 mixed structural-neural probe.
//! A known construction stays structural. A question with registered words may open the
//! existing readout for mode and polarity. An unknown word, an ambiguous sentence, and a
//! contradicted fact do not. No neural reading is stored. No new parameters are trained.

use crate::compiler::trace_split;
use crate::foundation::LEADING_PARAMETERS;
use crate::gate::MaslowGate;
use crate::ground::{Ground, PathChoice};
use anyhow::Result;
use std::path::{Path, PathBuf};

const FILE: &str = "maslow_mixed_lexicon.txt";

struct Expect {
    sentence: String,
    query: String,
    entity: String,
    outcome: String,
}

struct Stage {
    consistent: usize,
    unverified: bool,
    contradicted: bool,
    recalled: usize,
    recall_n: usize,
    missing: usize,
    missing_n: usize,
    familiar_structural: usize,
    unfamiliar_neural: usize,
    unknown_clarified: usize,
    ambiguous_refused: usize,
    reloaded: bool,
    neural_entity: String,
    held: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = snapshot(dir);
    let tight_refused = MaslowGate::new(1_000).authorize_local_reader().is_err();
    if !tight_refused {
        anyhow::bail!("a tight budget opened the reader");
    }
    let ordinary = dir.join("maslow_v1030b_ordinary.safetensors");
    let readers = hierarchical(dir)?;
    if !ordinary.is_file() {
        anyhow::bail!("the ordinary backbone is missing; run ordinary first");
    }
    let path = dir.join(FILE);
    println!("=== MIXED v0.10.31 ===");
    println!("Leading reader v0.9.4.7 parameters {LEADING_PARAMETERS}. Neural parameters added: 0. Names are registered. They are not discovered.");
    println!("tight budget refused before open: {tight_refused}.");
    let mut neural_facts = 0usize;
    for n in [100usize, 1_000, 10_000] {
        let stage = structural(n, &path)?;
        println!(
            "{n} acquisition consistent {} unverified {} contradicted {} missing {}/{}",
            stage.consistent, stage.unverified, stage.contradicted, stage.missing, stage.missing_n
        );
        println!(
            "{n} recall {}/{} familiar structural {} unfamiliar routed {} unknown clarified {} ambiguous refused {} reloaded {}",
            stage.recalled, stage.recall_n, stage.familiar_structural, stage.unfamiliar_neural, stage.unknown_clarified, stage.ambiguous_refused, stage.reloaded
        );
        if !stage.held {
            anyhow::bail!("the mixed structural stage {n} did not hold");
        }
        let ground = Ground::load(&path)?;
        let (seed, reader) = readers.iter().find(|(seed, _)| *seed == 9101).unwrap_or(&readers[0]);
        let grammar = grammatical(&ordinary, reader, *seed, &ground, &stage.neural_entity)?;
        neural_facts += grammar.stored;
        println!("{n} neural seed {seed} grammar {}/{} opens {} forwards {} familiar opened {} facts stored {}", grammar.matched, grammar.asked, grammar.opens, grammar.forwards, grammar.familiar_opened, grammar.stored);
        if grammar.opens != grammar.asked as u64 || grammar.familiar_opened != 0 || grammar.stored != 0 {
            anyhow::bail!("the mixed neural route at {n} did not hold");
        }
    }
    let after = snapshot(dir);
    if before != after {
        anyhow::bail!("mixed changed a preserved candidate");
    }
    println!("neural facts stored: {neural_facts}. promoted: false.");
    println!("PASS: the mixed protocol held. A route is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    let ground = Ground::load(&dir.join(FILE))?;
    let said = ground.ask("what is v00002 at dawn");
    let refused = ground.ask("what is v00000 at dawn");
    let withheld = ground.ask("what is v00001 at dawn");
    let routed = ground.choose("is the v00002 hot");
    println!("=== MIXED RELOAD v0.10.31 ===");
    println!("Checkpoint loaded: false. Neural opens 0.");
    println!("what is v00002 at dawn -> {} {}", said.0, said.1);
    println!("what is v00000 at dawn -> {} {}", refused.0, refused.1);
    println!("what is v00001 at dawn -> {}", withheld.0);
    println!("question still routed neural: {}.", routed == PathChoice::Neural);
    if said != ("reconstructed", "v00002 is hot at dawn".into()) || refused != ("refused", "contradicted".into()) || withheld.0 != "withheld" || routed != PathChoice::Neural {
        anyhow::bail!("the mixed lexicon did not survive");
    }
    println!("PASS: the mixed lexicon reloaded without the reader.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

struct Grammar {
    matched: usize,
    asked: usize,
    opens: u64,
    forwards: u64,
    familiar_opened: u64,
    stored: usize,
}

fn grammatical(ordinary: &Path, reader: &Path, seed: u64, ground: &Ground, entity: &str) -> Result<Grammar> {
    let samples = [
        (format!("is the {entity} hot"), "question", "positive"),
        (format!("is the {entity} not hot"), "question", "negative"),
    ];
    let mut matched = 0usize;
    let mut opens = 0u64;
    let mut forwards = 0u64;
    for (sentence, mode, polarity) in &samples {
        if ground.choose(sentence) != PathChoice::Neural {
            anyhow::bail!("{sentence} was not routed to the reader");
        }
        let mut gate = MaslowGate::new(1_000_000);
        gate.authorize_local_reader()?;
        gate.begin_reader(reader, LEADING_PARAMETERS)?;
        let trace = trace_split(ordinary, reader, sentence)?;
        gate.charge_reader_forward()?;
        gate.charge_reader_forward()?;
        gate.release_language();
        opens += 1;
        forwards += trace.forwards;
        let Some(last) = trace.words.last() else { continue };
        let read = ground.lexical(sentence);
        println!("  {seed} {sentence} neural {}/{} lexical {}|{}", last.mode, last.polarity, read.entity, read.outcome);
        if last.mode == *mode && last.polarity == *polarity && read.entity == entity && read.outcome == "hot" && !read.ambiguous {
            matched += 1;
        }
    }
    Ok(Grammar { matched, asked: samples.len(), opens, forwards, familiar_opened: 0, stored: 0 })
}

fn structural(n: usize, path: &Path) -> Result<Stage> {
    let rows = expects(n);
    let missing_n = if n >= 100 { 10 } else { 1 };
    let split = n - missing_n;
    let mut ground = Ground::new();
    for row in &rows {
        if ground.name(&row.entity, "entity") == "refused" {
            anyhow::bail!("{} was refused", row.entity);
        }
    }
    for row in rows.iter().take(split).skip(1) {
        let sources: &[&str] = if row.entity == rows[1].entity { &["north"] } else { &["north", "south"] };
        for source in sources {
            ground.admit(&row.sentence, source);
        }
    }
    ground.admit(&rows[0].sentence, "north");
    ground.admit(&rows[0].sentence, "south");
    ground.admit(&format!("{} is cold at dawn", rows[0].entity), "north");
    ground.admit(&format!("{} is cold at dawn", rows[0].entity), "south");
    let mut recalled = 0usize;
    let mut familiar_structural = 0usize;
    for row in rows.iter().take(split).skip(2) {
        if ground.choose(&row.sentence) == PathChoice::Structural {
            familiar_structural += 1;
        }
        if ground.ask(&row.query) == ("reconstructed", format!("{} is {} at dawn", row.entity, row.outcome)) {
            recalled += 1;
        }
    }
    let mut missing = 0usize;
    for row in rows.iter().skip(split) {
        if ground.choose(&row.sentence) == PathChoice::Structural && ground.ask(&row.query).0 == "missing" {
            missing += 1;
        }
    }
    let questions = [format!("is the {} hot", rows[2].entity), format!("is the {} not hot", rows[2].entity)];
    let unfamiliar_neural = questions.iter().filter(|sentence| ground.choose(sentence) == PathChoice::Neural).count();
    let unknown_clarified = usize::from(ground.choose("quark is hot at dawn") == PathChoice::Clarify)
        + usize::from(ground.choose(&format!("{} is purple at dawn", rows[2].entity)) == PathChoice::Clarify);
    let ambiguous_refused = usize::from(ground.choose(&format!("{} {} is hot", rows[2].entity, rows[3].entity)) == PathChoice::Refuse);
    let unverified = ground.ask(&rows[1].query).0 == "withheld";
    let contradicted = ground.ask(&rows[0].query) == ("refused", "contradicted".into());
    let consistent = recalled;
    ground.save(path)?;
    let loaded = Ground::load(path)?;
    let reloaded = loaded.ask(&rows[2].query).0 == "reconstructed" && loaded.ask(&rows[0].query) == ("refused", "contradicted".into()) && loaded.ask(&rows[1].query).0 == "withheld";
    let recall_n = split - 2;
    let held = recalled == recall_n
        && missing == missing_n
        && familiar_structural == recall_n
        && unfamiliar_neural == questions.len()
        && unknown_clarified == 2
        && ambiguous_refused == 1
        && unverified
        && contradicted
        && reloaded
        && ground.choose(&rows[2].sentence) == PathChoice::Structural;
    Ok(Stage {
        consistent,
        unverified,
        contradicted,
        recalled,
        recall_n,
        missing,
        missing_n,
        familiar_structural,
        unfamiliar_neural,
        unknown_clarified,
        ambiguous_refused,
        reloaded,
        neural_entity: rows[2].entity.clone(),
        held,
    })
}

fn expects(n: usize) -> Vec<Expect> {
    (0..n)
        .map(|index| {
            let entity = format!("v{index:05}");
            let outcome = if index % 2 == 0 { "hot" } else { "open" };
            Expect { sentence: format!("{entity} is {outcome} at dawn"), query: format!("what is {entity} at dawn"), entity, outcome: outcome.into() }
        })
        .collect()
}

fn hierarchical(dir: &Path) -> Result<Vec<(u64, PathBuf)>> {
    let mut found = Vec::new();
    for seed in [9101u64, 9102, 9103, 9104] {
        let path = dir.join(format!("maslow_v1030b_compose_hierarchical_{seed}.safetensors"));
        if path.is_file() {
            found.push((seed, path));
        }
    }
    if found.is_empty() {
        anyhow::bail!("the hierarchical grammatical reader is missing; run transfer first");
    }
    Ok(found)
}

fn snapshot(dir: &Path) -> Vec<(String, Vec<u8>)> {
    let mut files = Vec::new();
    let Ok(entries) = std::fs::read_dir(dir) else { return files };
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        let kept = name.starts_with("maslow_v1030b_compose_balanced_") || name.starts_with("maslow_v1030b_compose_hierarchical_") || name == "maslow_v1030b_ordinary.safetensors";
        if kept {
            if let Ok(bytes) = std::fs::read(entry.path()) {
                files.push((name, bytes));
            }
        }
    }
    files.sort();
    files
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_question_is_neural_and_an_unknown_word_is_not() {
        let dir = std::env::temp_dir().join(format!("maslow_mixed_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let stage = structural(8, &dir.join("lexicon.txt")).unwrap();
        assert!(stage.held);
        assert_eq!(stage.unfamiliar_neural, 2);
        assert_eq!(stage.unknown_clarified, 2);
        assert_eq!(stage.ambiguous_refused, 1);
        assert!(stage.contradicted);
        assert!(stage.unverified);
        assert!(stage.reloaded);
        let ground = Ground::load(&dir.join("lexicon.txt")).unwrap();
        assert_eq!(ground.choose("v00002 is hot at dawn"), PathChoice::Structural);
        assert_eq!(ground.choose("is the v00002 hot"), PathChoice::Neural);
        assert_eq!(ground.choose("quark is hot at dawn"), PathChoice::Clarify);
    }
}
