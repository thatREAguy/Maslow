//! v0.10.21 knowledge scale.
//! Ten facts. Five are offered to the locked reader. Five are written to the ledger.
//! Those two counts are never added together and called one accuracy.

use crate::acquire::find_checkpoint;
use crate::compiler::LocalModel;
use crate::foundation::{Session, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::Result;
use std::path::Path;
use std::time::Instant;

const LEDGER: &str = "maslow_v0121_ledger.json";
const STRUCTURAL: [&str; 5] = [
    "oak is hot at dawn",
    "oak is open at dawn",
    "oak is cold at frost",
    "kettle is shut",
    "lamp is not hot at frost",
];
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
    let root = dir.join("maslow_v0121_scale");
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(&root)?;
    let stored = root.join(checkpoint.file_name().unwrap());
    std::fs::copy(&checkpoint, &stored)?;
    let exe = std::env::current_exe()?;
    println!("=== SCALE v0.10.21 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. Ten facts. Neural and structural are counted apart.");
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
    for (sentence, entity, context, relation, outcome) in NEURAL {
        let reading = model.read(sentence)?;
        forwards = reading.forwards;
        if reading.parameters != LEADING_PARAMETERS {
            anyhow::bail!("the reader parameter count changed");
        }
        if !reading.mapped {
            continue;
        }
        mapped += 1;
        let same = reading.entity == entity && reading.context == context && reading.relation == relation && reading.outcome == outcome;
        if same {
            matched += 1;
        }
        if !session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome) && session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).is_none() {
            anyhow::bail!("a mapped reading was not stored");
        }
    }
    drop(model);
    gate.release_language();
    if gate.active_language_parameters() != 0 || std::fs::read(&path)? != original {
        anyhow::bail!("the reader was not released, or the checkpoint changed");
    }
    let mut structural = 0usize;
    for sentence in STRUCTURAL {
        if session.supply_structural(sentence) {
            structural += 1;
        }
    }
    if structural != STRUCTURAL.len() {
        anyhow::bail!("structural facts stored {structural}");
    }
    let stored = session.neural_facts().len();
    if stored > mapped {
        anyhow::bail!("neural stored {stored} exceeded mapped {mapped}");
    }
    let (unverified_asserted, contradicted_asserted, neural_said) = query_neural(&mut session)?;
    let structural_query = structural_answers(&mut session);
    let started = Instant::now();
    session.save(&dir.join(LEDGER))?;
    let reloaded = Session::load(&dir.join(LEDGER))?;
    let adjudicate_us = started.elapsed().as_micros();
    let revived = restore_revives_a_contradicted_fact(&reloaded, &dir.join("probe.json"))?;
    let (copy_withdrawn, capability_withdrawn) = withdrawal_probe()?;
    println!("1 selective neural: stored {stored} mapped {mapped} matched {matched} of 5 forwards {forwards} parameters {LEADING_PARAMETERS}");
    println!("2 structural ledger: stored {structural} of 5 neural forwards 0");
    println!("3 uncertainty: unverified asserted {unverified_asserted}");
    println!("4 contradiction: contradicted asserted {contradicted_asserted}");
    println!("5 withdrawal: copy withdrawn {copy_withdrawn} capability withdrawn {capability_withdrawn} author proven false");
    println!("6 query: neural said {neural_said} structural {structural_query}");
    println!("7 persistence: ledger written, restart is the next process");
    println!("monitored adjudicate: {adjudicate_us} us");
    println!("monitored restore revived contradicted: {revived}");
    println!("monitored author proven: false");
    if unverified_asserted != 0 || contradicted_asserted != 0 || structural_query != "held" || copy_withdrawn || !capability_withdrawn {
        anyhow::bail!("scale measurements did not hold");
    }
    println!("PASS: the scale read held.");
    Ok(())
}

pub fn reload(dir: &Path) -> Result<()> {
    if find_checkpoint(dir).is_some() {
        anyhow::bail!("checkpoint present at reload");
    }
    let started = Instant::now();
    let mut session = Session::load(&dir.join(LEDGER))?;
    let adjudicate_us = started.elapsed().as_micros();
    let (unverified_asserted, contradicted_asserted, neural_said) = query_neural(&mut session)?;
    let structural_query = structural_answers(&mut session);
    println!("=== SCALE RELOAD v0.10.21 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!("3 uncertainty: unverified asserted {unverified_asserted}");
    println!("4 contradiction: contradicted asserted {contradicted_asserted}");
    println!("6 query: neural said {neural_said} structural {structural_query}");
    println!("monitored adjudicate: {adjudicate_us} us");
    if unverified_asserted != 0 || contradicted_asserted != 0 || structural_query != "held" {
        anyhow::bail!("reloaded queries did not hold");
    }
    println!("PASS: the scale reload held.");
    Ok(())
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
    let frost = session.ask("what is oak at frost").map(|step| step.surface).unwrap_or_default();
    let kettle = session.ask("what is kettle").map(|step| step.surface).unwrap_or_default();
    let lamp = session.ask("what is lamp at frost").map(|step| step.surface).unwrap_or_default();
    if dawn == "oak is hot at dawn; oak is open at dawn" && frost == "oak is cold at frost" && kettle == "kettle is shut" && lamp == "lamp is not hot at frost" {
        "held"
    } else {
        "missed"
    }
}

fn render_fact(entity: &str, relation: &str, outcome: &str, context: &str) -> String {
    let core = if relation == "is not" { format!("{entity} is not {outcome}") } else { format!("{entity} is {outcome}") };
    if context.is_empty() { core } else { format!("{core} at {context}") }
}

fn restore_revives_a_contradicted_fact(session: &Session, path: &Path) -> Result<bool> {
    session.save(path)?;
    let mut next = Session::load(path)?;
    if !next.supply_structural("oak is not hot at dawn") {
        anyhow::bail!("the contradiction probe was not stored");
    }
    if next.standing("oak", "dawn", "is", "hot") != Some("contradicted") {
        anyhow::bail!("hot was not contradicted before the torn write");
    }
    next.save(path)?;
    std::fs::write(path, b"{torn")?;
    let restored = Session::load(path)?;
    Ok(restored.standing("oak", "dawn", "is", "hot") == Some("consistent"))
}

fn withdrawal_probe() -> Result<(bool, bool)> {
    let mut session = Session::blank();
    session.admit_neural("sky", "day", "is", "blue");
    let support = session.note_external(b"sky is blue at day").ok_or_else(|| anyhow::anyhow!("support was not sealed"))?;
    let contradict = session.note_external(b"sky is green at day").ok_or_else(|| anyhow::anyhow!("contradiction was not sealed"))?;
    let _ = support;
    let copied = session.withdraw(b"sky is green at day", "sky is green at day");
    let withdrawn = session.withdraw(b"sky is green at day", &contradict);
    Ok((copied, withdrawn))
}

fn spawn(exe: &Path, root: &Path, command: &str) -> Result<String> {
    let child = std::process::Command::new(exe).arg(command).current_dir(root).output()?;
    let text = format!("{}{}", String::from_utf8_lossy(&child.stdout), String::from_utf8_lossy(&child.stderr));
    if !child.status.success() {
        anyhow::bail!("{command} failed: {text}");
    }
    Ok(text)
}
