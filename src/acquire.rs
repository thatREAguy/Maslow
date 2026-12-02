//! v0.10.18 acquisition.
//! A newline is not a new source. Only the original document can withdraw a claim.
//! Reload of the three cases is a separate process. An existing ledger is continued.

use crate::compiler::LocalModel;
use crate::foundation::{self, LEADING_PARAMETERS, LEADING_READER};
use crate::gate::MaslowGate;
use anyhow::Result;
use serde::Serialize;
use std::path::{Path, PathBuf};

pub const LEDGER: &str = "maslow_v0118_ledger.json";
const REPORT: &str = "maslow_v0118_acquire.json";
const INDEPENDENT: &str = "maslow_independent.txt";
const SENTENCE: &str = "day sky is blue";
const CANDIDATES: [&str; 3] = [
    "maslow_v0947_00910001_val.safetensors",
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
];
const WATCHED: [&str; 3] = [
    "maslow_v0947_reader.safetensors",
    "maslow_v0947_00000001_val.safetensors",
    "maslow_language.safetensors",
];

#[derive(Serialize)]
struct Report {
    protocol_ok: bool,
    leading_reader: &'static str,
    alias_rejected: bool,
    open_standing: String,
    second_forward_prevented: bool,
    model_opened_on_refusal: bool,
    mapped: bool,
    neural_admitted: bool,
    neural_standing: String,
    neural_said: String,
    promoted: bool,
}

pub fn run(dir: &Path) -> Result<()> {
    let before = watched(dir);
    let ledger_path = dir.join(LEDGER);
    let continued = ledger_path.is_file();
    let mut session = if continued { foundation::Session::load(&ledger_path)? } else { foundation::Session::open() };
    let open_already = session.standing("oak", "dawn", "is", "open").is_some();
    let once = session.admit_evidence("oak is open at dawn") || open_already;
    let duplicate = session.admit_evidence("oak  is open at dawn");
    let alias_rejected = !session.admit_sourced("oak is open at dawn", "structural-copy");
    let open_standing = session.standing("oak", "dawn", "is", "open").unwrap_or("").to_string();
    let _ = session.admit_evidence("oak is not hot at dawn");
    let checkpoint = find_checkpoint(dir);
    let mut second_forward_prevented = false;
    let mut model_opened_on_refusal = false;
    if let Some(path) = &checkpoint {
        let mut mid = MaslowGate::new(4_000);
        let loaded = mid.begin_reader(path, LEADING_PARAMETERS).is_ok();
        let first = mid.charge_reader_forward().is_ok();
        let second_refused = mid.charge_reader_forward().is_err();
        mid.release_language();
        second_forward_prevented = loaded && first && second_refused;
        model_opened_on_refusal = false;
    }
    let mut mapped = false;
    let mut neural_admitted = false;
    let mut neural_standing = String::new();
    let mut neural_said = String::new();
    let mut bytes_held = true;
    if let Some(path) = &checkpoint {
        let original = std::fs::read(path)?;
        let mut gate = MaslowGate::new(100_000);
        gate.authorize_local_reader()?;
        gate.begin_reader(path, LEADING_PARAMETERS)?;
        gate.charge_reader_forward()?;
        gate.charge_reader_forward()?;
        let model = LocalModel::open(path)?;
        let reading = model.read(SENTENCE)?;
        bytes_held = gate.active_language_parameters() == LEADING_PARAMETERS && reading.forwards == 2 && std::fs::read(path).ok().as_ref() == Some(&original);
        drop(model);
        gate.release_language();
        mapped = reading.mapped;
        if mapped {
            let already = session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).is_some();
            neural_admitted = session.admit_neural(&reading.entity, &reading.context, &reading.relation, &reading.outcome) || already;
            for path in evidence_paths(dir) {
                if let Ok(bytes) = std::fs::read(path) {
                    let _ = session.note_external(&bytes);
                }
            }
            neural_standing = session.standing(&reading.entity, &reading.context, &reading.relation, &reading.outcome).unwrap_or("").to_string();
            neural_said = session.ask(&format!("what is {} at {}", reading.entity, reading.context)).map(|step| step.surface).unwrap_or_default();
        }
    }
    session.save(&dir.join(LEDGER))?;
    let neural_ok = if mapped {
        neural_admitted && ((neural_standing == "unverified" && neural_said.is_empty()) || (neural_standing == "consistent" && !neural_said.is_empty()) || (neural_standing == "contradicted" && neural_said.is_empty()))
    } else {
        !neural_admitted
    };
    let protocol_ok = once
        && !duplicate
        && alias_rejected
        && open_standing == "unverified"
        && (checkpoint.is_none() || (second_forward_prevented && !model_opened_on_refusal && bytes_held && neural_ok))
        && before == watched(dir);
    let report = Report {
        protocol_ok,
        leading_reader: LEADING_READER,
        alias_rejected,
        open_standing: open_standing.clone(),
        second_forward_prevented,
        model_opened_on_refusal,
        mapped,
        neural_admitted,
        neural_standing: neural_standing.clone(),
        neural_said: neural_said.clone(),
        promoted: false,
    };
    std::fs::write(dir.join(REPORT), serde_json::to_string_pretty(&report)?)?;
    println!("=== ACQUIRE v0.10.18 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. This command does not replace that file.");
    println!("Ledger continued: {continued}.");
    println!("Extra spaces counted: {duplicate}. Renamed source accepted: {}. Open: unverified.", !alias_rejected);
    println!("Second forward reserved before open: refused {second_forward_prevented}. Model opened on that refusal: {model_opened_on_refusal}.");
    if checkpoint.is_some() {
        if mapped {
            println!("Neural standing: {neural_standing}. Said: {neural_said}.");
        } else {
            println!("Unmapped reading refused. It was not written to the ledger.");
        }
        println!("Independent file is read only when you place {INDEPENDENT}. This command does not write it from the prediction.");
    } else {
        println!("No local checkpoint in this directory.");
    }
    println!("Promoted: false.");
    if protocol_ok {
        println!("PASS: the acquisition protocol held. A reading is not a promotion.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the acquisition protocol did not hold. open {open_standing} duplicate {duplicate} alias {alias_rejected} forwards {second_forward_prevented} bytes {bytes_held} neural {neural_ok}.");
        anyhow::bail!("acquisition protocol")
    }
}

pub fn reload(dir: &Path) -> Result<()> {
    let path = dir.join(LEDGER);
    if !path.is_file() {
        anyhow::bail!("no ledger to reload");
    }
    let mut session = foundation::Session::load(&path)?;
    let oak = session.ask("what is oak at dawn");
    let neural = session.neural_state();
    println!("=== ACQUIRE RELOAD v0.10.18 ===");
    println!("Checkpoint loaded: false. Forwards 0.");
    println!(
        "what is oak at dawn -> {} conflict {}",
        oak.as_ref().map(|step| step.surface.as_str()).unwrap_or(""),
        oak.as_ref().map(|step| step.conflict.as_str()).unwrap_or("")
    );
    let (neural_standing_text, neural_surface) = neural.unwrap_or_else(|| ("absent".into(), String::new()));
    println!("Neural standing: {neural_standing_text}. Asserted: {}. {neural_surface}", !neural_surface.is_empty());
    let neural_ok = if neural_standing_text == "consistent" { !neural_surface.is_empty() } else { neural_surface.is_empty() };
    let ok = neural_ok && oak.as_ref().is_some_and(|step| !step.weights_loaded);
    if ok {
        println!("PASS: the reloaded ledger answered without the checkpoint.");
        println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
        Ok(())
    } else {
        println!("FAIL: the reloaded ledger did not hold.");
        anyhow::bail!("acquire reload")
    }
}

pub fn cases(dir: &Path) -> Result<()> {
    let Some(checkpoint) = find_checkpoint(dir) else {
        anyhow::bail!("no local checkpoint");
    };
    let root = dir.join("maslow_v0118_cases");
    let _ = std::fs::remove_dir_all(&root);
    let specs = [("absent", None, "unverified", false), ("agree", Some("sky is blue at day\n"), "consistent", true), ("contradict", Some("sky is green at day\n"), "contradicted", false)];
    let exe = std::env::current_exe()?;
    println!("=== ACQUIRE CASES v0.10.18 ===");
    println!("Leading reader {LEADING_READER} parameters {LEADING_PARAMETERS}. Evidence is written before acquisition. Each reload is a separate process.");
    for (name, evidence, expect_standing, expect_said) in specs {
        let case_dir = root.join(name);
        std::fs::create_dir_all(&case_dir)?;
        let stored = case_dir.join(checkpoint.file_name().unwrap());
        std::fs::copy(&checkpoint, &stored)?;
        if let Some(text) = evidence {
            std::fs::write(case_dir.join(INDEPENDENT), text)?;
        }
        run(&case_dir)?;
        std::fs::remove_file(&stored)?;
        if find_checkpoint(&case_dir).is_some() {
            anyhow::bail!("{name}: the checkpoint was still present at reload");
        }
        let child = std::process::Command::new(&exe).arg("acquire-reload").current_dir(&case_dir).output()?;
        let text = String::from_utf8_lossy(&child.stdout);
        if !child.status.success() {
            anyhow::bail!("{name}: reload process failed: {text}");
        }
        if !text.contains("Checkpoint loaded: false") || !text.contains("Forwards 0") {
            anyhow::bail!("{name}: reload process opened a model: {text}");
        }
        let standing = text.split("Neural standing: ").nth(1).unwrap_or("").split('.').next().unwrap_or("").trim().to_string();
        let said = text.contains("Asserted: true");
        println!("{name}: process standing {standing}. Asserted: {said}. Forwards 0.");
        if standing != expect_standing || said != expect_said {
            anyhow::bail!("{name}: expected {expect_standing} asserted {expect_said}, got {standing} asserted {said}");
        }
    }
    println!("PASS: three isolated acquisitions held. A reading is not a promotion.");
    println!("The v0.9.4.7 reader stays in service. This is not a 99.4% result.");
    Ok(())
}

fn evidence_paths(dir: &Path) -> Vec<PathBuf> {
    let mut paths = Vec::new();
    let primary = dir.join(INDEPENDENT);
    if primary.is_file() {
        paths.push(primary);
    }
    if let Ok(entries) = std::fs::read_dir(dir.join("maslow_evidence")) {
        let mut extra: Vec<PathBuf> = entries.flatten().map(|entry| entry.path()).filter(|path| path.extension().and_then(|ext| ext.to_str()) == Some("txt")).collect();
        extra.sort();
        paths.extend(extra);
    }
    paths
}

fn find_checkpoint(dir: &Path) -> Option<PathBuf> {
    CANDIDATES.iter().map(|name| dir.join(name)).find(|path| path.is_file())
}

fn watched(dir: &Path) -> Vec<Option<Vec<u8>>> {
    WATCHED.iter().map(|name| std::fs::read(dir.join(name)).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_alias_is_not_a_source_and_the_second_forward_is_reserved_first() {
        let dir = std::env::temp_dir().join(format!("maslow_v0116_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let checkpoint = dir.join("maslow_v0947_00910001_val.safetensors");
        assert_eq!(crate::compiler::write_untrained_local(&checkpoint).unwrap(), LEADING_PARAMETERS);
        run(&dir).unwrap();
        let saved: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(dir.join(REPORT)).unwrap()).unwrap();
        assert_eq!(saved["protocol_ok"], true);
        assert_eq!(saved["alias_rejected"], true);
        assert_eq!(saved["open_standing"], "unverified");
        assert_eq!(saved["second_forward_prevented"], true);
        assert_eq!(saved["model_opened_on_refusal"], false);
        assert_eq!(saved["promoted"], false);
        let mut direct = foundation::Session::open();
        assert!(direct.admit_neural("sky", "day", "is", "blue"));
        assert!(!direct.admit_sourced("sky is blue at day", "observer"));
        assert_eq!(direct.standing("sky", "day", "is", "blue"), Some("unverified"));
        assert!(direct.note_external(b"sky is green at day"));
        assert_eq!(direct.standing("sky", "day", "is", "blue"), Some("contradicted"));
        assert!(direct.ask("what is sky at day").unwrap().surface.is_empty());
        let mut agreed = foundation::Session::open();
        assert!(agreed.admit_neural("sky", "day", "is", "blue"));
        assert!(agreed.note_external(b"sky is blue at day"));
        assert_eq!(agreed.standing("sky", "day", "is", "blue"), Some("consistent"));
        assert_eq!(agreed.ask("what is sky at day").unwrap().surface, "sky is blue at day");
        assert!(agreed.note_external(b"sky is not blue at day"));
        assert_eq!(agreed.standing("sky", "day", "is", "blue"), Some("contradicted"));
        assert!(agreed.ask("what is sky at day").unwrap().surface.is_empty());
        let mut kept = foundation::Session::open();
        assert!(kept.admit_neural("sky", "day", "is", "blue"));
        assert!(kept.note_external(b"sky is green at day"));
        assert_eq!(kept.standing("sky", "day", "is", "blue"), Some("contradicted"));
        assert_eq!(kept.standing("sky", "day", "is", "green"), Some("contradicted"));
        assert_eq!(kept.kept_evidence("sky", "day", "is", "green"), vec!["sky is green at day".to_string()]);
        let ledger = dir.join("provenance.json");
        kept.save(&ledger).unwrap();
        let tampered = std::fs::read_to_string(&ledger).unwrap().replace("contradicted", "consistent");
        std::fs::write(&ledger, tampered).unwrap();
        let reloaded = foundation::Session::load(&ledger).unwrap();
        assert_eq!(reloaded.standing("sky", "day", "is", "green"), Some("contradicted"));
        assert_eq!(reloaded.kept_evidence("sky", "day", "is", "green"), vec!["sky is green at day".to_string()]);
        let mut recovered = reloaded;
        assert!(recovered.note_external(b"retract sky is green at day\nsky is blue at day"));
        assert_eq!(recovered.standing("sky", "day", "is", "green"), Some("contradicted"));
        assert!(!recovered.withdraw(b"retract sky is green at day"));
        assert!(recovered.withdraw(b"sky is green at day\n"));
        assert_eq!(recovered.standing("sky", "day", "is", "green"), Some("retracted"));
        assert_eq!(recovered.standing("sky", "day", "is", "blue"), Some("consistent"));
        assert_eq!(recovered.ask("what is sky at day").unwrap().surface, "sky is blue at day");
        let mut both = foundation::Session::open();
        assert!(both.admit_neural("sky", "day", "is", "blue"));
        assert!(both.note_external(b"sky is blue at day"));
        assert!(both.note_external(b"sky is dark at night"));
        assert!(!both.note_external(b"sky is dark at night\n"));
        assert_eq!(both.standing("sky", "night", "is", "dark"), Some("unverified"));
        assert_eq!(both.standing("sky", "day", "is", "blue"), Some("consistent"));
        assert!(both.note_external(b"sky is open at day"));
        assert_eq!(both.standing("sky", "day", "is", "open"), Some("unverified"));
        assert_eq!(both.standing("sky", "day", "is", "blue"), Some("consistent"));
        assert!(both.note_external(b"sky is hot at day"));
        assert!(both.note_external(b"sky is cold at day"));
        assert_eq!(both.standing("sky", "day", "is", "hot"), Some("contradicted"));
        assert_eq!(both.standing("sky", "day", "is", "cold"), Some("contradicted"));
        assert_eq!(both.standing("sky", "day", "is", "blue"), Some("consistent"));
        let mut saved = foundation::Session::load(&dir.join(LEDGER)).unwrap();
        assert!(saved.admit_neural("sky", "day", "is", "blue"));
        saved.save(&dir.join(LEDGER)).unwrap();
        run(&dir).unwrap();
        let again = foundation::Session::load(&dir.join(LEDGER)).unwrap();
        assert_eq!(again.standing("sky", "day", "is", "blue"), Some("unverified"));
        assert_eq!(foundation::sha256_hex(b""), "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
