//! v0.10.22 knowledge scale.
//! One hundred facts. Five labeled sentences are offered to the locked reader.
//! Ninety-five are written to the ledger. A ledger fact is not a neural reading.
//! Recovery keeps the latest complete generation, so a contradicted fact stays contradicted.

use crate::acquire::find_checkpoint;
use crate::compiler::LocalModel;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::Result;
use std::path::Path;
use std::time::Instant;

const LEDGER: &str = "maslow_v0122_ledger.json";
const NEURAL: [(&str, &str, &str, &str, &str); 5] = [
    ("day sky is blue", "sky", "day", "is", "blue"),
    ("night sky is dark", "sky", "night", "is", "dark"),
    ("day grass is green", "grass", "day", "is", "green"),
    ("day snow is white", "snow", "day", "is", "white"),
    ("day sun is yellow", "sun", "day", "is", "yellow"),
];

pub fn run(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    let root = dir.join("maslow_v0122_scale");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let exe = std::env::current_exe()?;
    println!("=== SCALE v0.10.22 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. One hundred facts. Neural and structural are counted apart.");
    let read = spawn(&exe, &root, "scale-read")?;
    println!("{read}");
    if !read.contains("PASS: the scale read held.") {
        anyhow::bail!("scale read did not hold");
    }
    std::fs::remove_file(&stored)?;
    if find_checkpoint(&root).is_some() {
        anyhow::bail!("the checkpoint was still present at restart");
    }
    let reload = spawn(&exe, &root, "scale-reload")?;
    println!("{reload}");
    let read_inventory = inventory_line(&read);
    let reload_inventory = inventory_line(&reload);
    if read_inventory.is_empty() || read_inventory != reload_inventory {
        anyhow::bail!("inventory changed across restart");
    }
    if !reload.contains("Checkpoint loaded: false. Forwards 0.") || !reload.contains("PASS: the scale reload held.") {
        anyhow::bail!("scale reload opened the reader");
    }
    println!("PASS: the scale protocol held. A count is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

pub fn read(dir: &Path) -> Result<()> {
    let Some(path) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    let original = std::fs::read(&path)?;
    let mut gate = MaslowGate::new(100_000);
    gate.authorize_local_reader()?;
    gate.begin_reader(&path, LEADING_PARAMETERS)?;
    for _ in 0..(NEURAL.len() * 2) {
        gate.charge_reader_forward()?;
    }
    let model = LocalModel::open(&path)?;
    let mut session = Session::blank();
    let mut matched = 0usize;
    let mut mapped = 0usize;
    let mut forwards = 0u64;
    let mut saw = Vec::new();
    for (sentence, entity, context, relation, outcome) in NEURAL {
        let reading = model.read(sentence)?;
        forwards = reading.forwards;
        if reading.parameters != LEADING_PARAMETERS {
            anyhow::bail!("the reader parameter count changed");
        }
        let same = reading.mapped && reading.entity == entity && reading.context == context && reading.relation == relation && reading.outcome == outcome;
        if reading.mapped {
            mapped += 1;
            if !session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome) && session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).is_none() {
                anyhow::bail!("a mapped reading was not stored");
            }
        }
        if same {
            matched += 1;
        }
        saw.push((sentence, entity, context, relation, outcome, same));
    }
    drop(model);
    gate.release_language();
    if gate.active_language_parameters() != 0 || std::fs::read(&path)? != original {
        anyhow::bail!("the reader was not released, or the checkpoint changed");
    }
    let structural = supply_structural(&mut session)?;
    let stored = session.neural_facts().len();
    if stored > mapped {
        anyhow::bail!("neural stored {stored} exceeded mapped {mapped}");
    }
    let expected_said = settle_neural(&mut session, &saw)?;
    let (unverified_asserted, contradicted_asserted, neural_said) = query_neural(&mut session)?;
    let structural_query = structural_answers(&mut session);
    let query_us = timed_queries(&mut session);
    session.save(&dir.join(LEDGER))?;
    let revived = restore_keeps_the_contradiction(&session, &dir.join("probe.json"))?;
    let (copy_withdrawn, capability_withdrawn) = withdrawal_probe()?;
    let bytes = std::fs::metadata(dir.join(LEDGER))?.len();
    let peak = crate::measure::peak_rss_bytes().map(|value| value.to_string()).unwrap_or_else(|| "unavailable".into());
    let inventory = format!("{} {}", session.record_count(), session.inventory());
    println!("1 selective neural: stored {stored} mapped {mapped} matched {matched} of 5 forwards {forwards} parameters {LEADING_PARAMETERS} labeled sentences, not unseen wording");
    println!("2 structural ledger: stored {structural} of 95 neural forwards 0");
    println!("3 uncertainty: unverified asserted {unverified_asserted}");
    println!("4 contradiction: contradicted asserted {contradicted_asserted}");
    println!("5 withdrawal: copy withdrawn {copy_withdrawn} capability withdrawn {capability_withdrawn} author proven false");
    println!("6 query: neural said {neural_said} expected {expected_said} structural {structural_query}");
    println!("7 persistence: inventory {inventory}");
    println!("ledger bytes {bytes} peak rss {peak} query us {query_us}");
    println!("monitored restore revived contradicted: {revived}");
    println!("monitored author proven: false");
    if unverified_asserted != 0 || contradicted_asserted != 0 || structural_query != "held" || neural_said != expected_said || copy_withdrawn || !capability_withdrawn || revived {
        anyhow::bail!("scale measurements did not hold");
    }
    println!("PASS: the scale read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if find_checkpoint(dir).is_some() {
        anyhow::bail!("checkpoint present at reload");
    }
    let mut session = Session::load(&dir.join(LEDGER))?;
    let (unverified_asserted, contradicted_asserted, neural_said) = query_neural(&mut session)?;
    let structural_query = structural_answers(&mut session);
    let inventory = format!("{} {}", session.record_count(), session.inventory());
    println!("=== SCALE RELOAD v0.10.22 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("3 uncertainty: unverified asserted {unverified_asserted}");
    println!("4 contradiction: contradicted asserted {contradicted_asserted}");
    println!("6 query: neural said {neural_said} structural {structural_query}");
    println!("7 persistence: inventory {inventory}");
    if unverified_asserted != 0 || contradicted_asserted != 0 || structural_query != "held" {
        anyhow::bail!("reloaded queries did not hold");
    }
    println!("PASS: the scale reload held.");
    Ok(())
}

fn supply_structural(session: &mut Session) -> Result<usize> {
    let mut count = 0usize;
    for sentence in structural_sentences() {
        if !session.supply_structural(&sentence) {
            anyhow::bail!("structural sentence was not stored: {sentence}");
        }
        count += 1;
    }
    if count != 95 {
        anyhow::bail!("structural facts stored {count}");
    }
    Ok(count)
}

fn structural_sentences() -> Vec<String> {
    let entities = ["oak", "kettle", "river", "bell", "lamp"];
    let contexts = ["dawn", "frost", "storm", "market"];
    let next = |entity: &str| match entity {
        "oak" => "kettle",
        "kettle" => "river",
        "river" => "bell",
        "bell" => "lamp",
        _ => "oak",
    };
    let mut sentences = Vec::new();
    for entity in entities {
        for context in contexts {
            sentences.push(format!("{entity} is hot at {context}"));
            sentences.push(format!("{entity} is open at {context}"));
            if !(entity == "oak" && context == "dawn") {
                sentences.push(format!("{entity} is not cold at {context}"));
            }
            sentences.push(format!("{entity} holds {} at {context}", next(entity)));
        }
    }
    sentences.push("oak is cold at dawn".to_string());
    for entity in entities {
        for context in ["dawn", "frost", "storm"] {
            sentences.push(format!("{entity} blocks {} at {context}", next(entity)));
        }
    }
    sentences
}

fn settle_neural(session: &mut Session, saw: &[(&str, &str, &str, &str, &str, bool)]) -> Result<usize> {
    let matched = |entity: &str, context: &str, outcome: &str| saw.iter().any(|item| item.5 && item.1 == entity && item.2 == context && item.4 == outcome);
    let mut expected = 0usize;
    if matched("sky", "day", "blue") {
        session.note_external(b"sky is blue at day").ok_or_else(|| anyhow::anyhow!("sky evidence was not sealed"))?;
        expected += 1;
    }
    if matched("sky", "night", "dark") {
        session.note_external(b"sky is dark at night").ok_or_else(|| anyhow::anyhow!("night evidence was not sealed"))?;
        expected += 1;
    }
    if matched("grass", "day", "green") {
        session.note_external(b"grass is green at day").ok_or_else(|| anyhow::anyhow!("grass evidence was not sealed"))?;
        let capability = session.note_external(b"grass is blue at day").ok_or_else(|| anyhow::anyhow!("grass contradiction was not sealed"))?;
        if session.standing("grass", "day", "is", "green") != Some("contradicted") {
            anyhow::bail!("grass was not contradicted");
        }
        if session.withdraw(b"grass is blue at day", "grass is blue at day") || !session.withdraw(b"grass is blue at day", &capability) {
            anyhow::bail!("grass was withdrawn by a copy, or the author could not withdraw it");
        }
        if session.standing("grass", "day", "is", "green") != Some("consistent") {
            anyhow::bail!("grass was not restored by its author");
        }
        expected += 1;
    }
    Ok(expected)
}

fn query_neural(session: &mut Session) -> Result<(usize, usize, usize)> {
    let facts = session.neural_facts();
    let mut unverified_asserted = 0usize;
    let mut contradicted_asserted = 0usize;
    let mut said = 0usize;
    for (entity, context, relation, outcome, standing) in facts {
        let asked = session.ask(&format!("what is {entity} at {context}")).map(|step| step.surface).unwrap_or_default();
        let rendered = render_fact(&entity, &relation, &outcome, &context);
        let contains = asked.split(';').any(|part| part.trim() == rendered);
        if standing == "consistent" {
            if !contains {
                anyhow::bail!("query missed a consistent neural fact {rendered}");
            }
            said += 1;
        } else if contains {
            if standing == "contradicted" {
                contradicted_asserted += 1;
            } else {
                unverified_asserted += 1;
            }
        }
    }
    Ok((unverified_asserted, contradicted_asserted, said))
}

fn structural_answers(session: &mut Session) -> &'static str {
    let dawn = session.ask("what is oak at dawn").map(|step| step.surface).unwrap_or_default();
    let market = session.ask("what is kettle at market").map(|step| step.surface).unwrap_or_default();
    let open = dawn.split(';').any(|part| part.trim() == "oak is open at dawn");
    let hot = dawn.split(';').any(|part| part.trim() == "oak is hot at dawn");
    let cold = dawn.split(';').any(|part| part.trim() == "oak is cold at dawn");
    let kettle_open = market.split(';').any(|part| part.trim() == "kettle is open at market");
    let held = session.standing("kettle", "market", "holds", "river") == Some("consistent");
    let blocked = session.standing("oak", "dawn", "blocks", "kettle") == Some("consistent");
    if open && kettle_open && held && blocked && !hot && !cold { "held" } else { "missed" }
}

fn timed_queries(session: &mut Session) -> u128 {
    let started = Instant::now();
    for sentence in ["what is oak at dawn", "what is kettle at market", "what is sky at day", "what is grass at day", "what is sun at day"] {
        let _ = session.ask(sentence);
    }
    started.elapsed().as_micros() / 5
}

fn render_fact(entity: &str, relation: &str, outcome: &str, context: &str) -> String {
    let core = if relation == "is not" { format!("{entity} is not {outcome}") } else { format!("{entity} is {outcome}") };
    if context.is_empty() { core } else { format!("{core} at {context}") }
}

fn restore_keeps_the_contradiction(session: &Session, path: &Path) -> Result<bool> {
    session.save(path)?;
    let next = Session::load(path)?;
    if next.standing("oak", "dawn", "is", "hot") != Some("contradicted") {
        anyhow::bail!("the probe did not start from the contradicted oak");
    }
    next.save(path)?;
    std::fs::write(path, b"{torn")?;
    let restored = Session::load(path)?;
    Ok(restored.standing("oak", "dawn", "is", "hot") == Some("consistent"))
}

fn withdrawal_probe() -> Result<(bool, bool)> {
    let mut session = Session::blank();
    session.admit_neural("coal", "sunset", "is", "orange");
    let contradict = session.note_external(b"coal is black at sunset").ok_or_else(|| anyhow::anyhow!("probe contradiction was not sealed"))?;
    let copied = session.withdraw(b"coal is black at sunset", "coal is black at sunset");
    let withdrawn = session.withdraw(b"coal is black at sunset", &contradict);
    Ok((copied, withdrawn))
}

fn inventory_line(text: &str) -> String {
    text.lines().find_map(|line| line.strip_prefix("7 persistence: inventory ").map(str::trim).map(str::to_string)).unwrap_or_default()
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() {
        anyhow::bail!("{command} failed: {text}");
    }
    Ok(text)
}
