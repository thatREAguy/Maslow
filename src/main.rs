use maslow::gate::{MaslowGate, SpecialistPhase};
use maslow::specialists::language::{LrStrategy, CORPUS_ID};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

const PROMPT: &str = "The sky is";
const WEIGHTS: &str = "maslow_language.safetensors";
const LOGITS: &str = "maslow_logits.bin";
const EXPERIENCE: &str = "maslow_experience.json";

fn write_f32(path: &Path, values: &[f32]) -> anyhow::Result<()> {
    let mut f = File::create(path)?;
    let n = values.len() as u64;
    f.write_all(&n.to_le_bytes())?;
    for v in values {
        f.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}

fn read_f32(path: &Path) -> anyhow::Result<Vec<f32>> {
    let mut f = File::open(path)?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf)?;
    let n = u64::from_le_bytes(len_buf) as usize;
    let mut values = Vec::with_capacity(n);
    let mut buf = [0u8; 4];
    for _ in 0..n {
        f.read_exact(&mut buf)?;
        values.push(f32::from_le_bytes(buf));
    }
    Ok(values)
}

fn checksum(values: &[f32]) -> f64 {
    values.iter().map(|v| *v as f64).sum()
}

fn mismatches(left: &[f32], right: &[f32]) -> anyhow::Result<(usize, f32)> {
    if left.len() != right.len() {
        anyhow::bail!("logit length {} != {}", left.len(), right.len());
    }
    let mut max_abs = 0.0f32;
    let mut count = 0usize;
    for (a, b) in left.iter().zip(right.iter()) {
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        if a.to_bits() != b.to_bits() {
            count += 1;
        }
    }
    Ok((count, max_abs))
}

fn next_byte(logits: &[f32], seq: usize) -> u8 {
    let start = (seq - 1) * 256;
    let row = &logits[start..start + 256];
    let (index, _) = row
        .iter()
        .enumerate()
        .max_by(|left, right| left.1.partial_cmp(right.1).unwrap_or(std::cmp::Ordering::Equal))
        .unwrap_or((0, &0.0));
    index as u8
}

fn print_outcome(outcome: &maslow::gate::ExtremeOutcome) {
    println!("  task_type: {}", outcome.task_type);
    println!("  corpus_id: {}", outcome.corpus_id);
    println!("  strategy: {}", outcome.strategy);
    println!("  success: {}", outcome.success);
    println!("  initial_loss: {:?}", outcome.initial_loss);
    println!("  final_loss: {:?}", outcome.final_loss);
    println!("  validation_loss_before: {:?}", outcome.validation_loss_before);
    println!("  validation_loss_after: {:?}", outcome.validation_loss_after);
    println!("  accuracy_before: {:?}", outcome.accuracy_before);
    println!("  accuracy_after: {:?}", outcome.accuracy_after);
    println!("  improvement_per_step: {:?}", outcome.improvement_per_step);
    println!("  validation_predictions: {:?}", outcome.validation_predictions);
    println!("  elapsed_ms: {}", outcome.elapsed_ms);
    println!("  inference_credits_used: {}", outcome.inference_credits_used);
    println!("  learning_steps_used: {}", outcome.learning_steps_used);
    println!("  checkpoint_id: {:?}", outcome.checkpoint_id);
    println!("  note: {:?}", outcome.note);
}

fn print_activity(gate: &MaslowGate, label: &str) {
    println!(
        "{label}: phase={} active_parameters={} weight_bytes={}",
        gate.language_phase(),
        gate.active_language_parameters(),
        gate.active_weight_bytes()
    );
}

fn cmd_save() -> anyhow::Result<()> {
    println!("=== SAVE PROCESS: train once from new weights ===");
    let mut gate = MaslowGate::with_learning_steps(100_000, 960);
    gate.spawn_language()?;
    println!("{}", gate.run_language(PROMPT)?);
    let outcome = gate.train_language(LrStrategy::Constant)?;
    let logits = gate.language_logits(PROMPT)?;
    gate.commit_checkpoint(Path::new(WEIGHTS), Path::new(EXPERIENCE))?;
    let stamped = gate.extreme_outcomes().last().cloned();
    gate.release_language();

    println!("Measured experience:");
    print_outcome(stamped.as_ref().unwrap_or(&outcome));
    match gate.assess_experience("Constant", CORPUS_ID) {
        Ok(()) => println!("Experience rule: further training on this corpus would be authorized."),
        Err(error) => println!("Experience rule: {error}"),
    }
    println!("Learning steps remaining: {}", gate.remaining_learning_steps());
    print_activity(&gate, "After save");
    println!("Saved weights: {WEIGHTS}");
    println!("Saved full logits: {LOGITS}");
    println!("Saved experience: {EXPERIENCE}");
    println!("Logit count: {}", logits.len());
    println!("Logit checksum: {:.8}", checksum(&logits));
    write_f32(Path::new(LOGITS), &logits)?;
    Ok(())
}

fn cmd_resume() -> anyhow::Result<()> {
    println!("=== RESUME PROCESS: decide before loading ===");
    let mut gate = MaslowGate::with_learning_steps(100_000, 960);
    gate.load_experience(Path::new(EXPERIENCE))?;
    print_activity(&gate, "Before decision");
    if let Some(previous) = gate.extreme_outcomes().last() {
        println!("Previous cycle:");
        print_outcome(previous);
    }
    match gate.learning_decision(960, "Constant", CORPUS_ID) {
        Err(error) => {
            println!("{error}");
            println!("Learning steps remaining: {}", gate.remaining_learning_steps());
            print_activity(&gate, "After refusal");
            println!("Checkpoint preserved. Specialist stayed dormant.");
            return Ok(());
        }
        Ok(()) => println!("Allocation authorized for another 960 Constant steps."),
    }
    gate.load_language_weights(Path::new(WEIGHTS))?;
    print_activity(&gate, "Loaded for learning");
    let outcome = gate.train_language(LrStrategy::Constant)?;
    if outcome.success {
        gate.commit_checkpoint(Path::new(WEIGHTS), Path::new(EXPERIENCE))?;
        println!("Checkpoint replaced.");
    } else {
        gate.record_experience_keeping_checkpoint(Path::new(EXPERIENCE))?;
        println!("Checkpoint preserved.");
    }
    println!("This cycle:");
    if let Some(recorded) = gate.extreme_outcomes().last() {
        print_outcome(recorded);
    }
    let before_release = gate.language_logits(PROMPT)?;
    gate.release_language();
    print_activity(&gate, "Unloaded after learning");
    gate.load_language_weights(Path::new(WEIGHTS))?;
    let after_reload = gate.language_logits(PROMPT)?;
    let (count, max_abs) = mismatches(&before_release, &after_reload)?;
    println!("Reload mismatches after unload: {count}");
    println!("Max abs diff: {max_abs:.8e}");
    gate.release_language();
    print_activity(&gate, "Dormant again");
    if count != 0 {
        anyhow::bail!("FAIL: unloading did not preserve the learned tensor");
    }
    println!("Learning steps remaining: {}", gate.remaining_learning_steps());
    Ok(())
}

fn cmd_lifecycle() -> anyhow::Result<()> {
    println!("=== LIFECYCLE: eligibility, load, infer, unload, reload ===");
    let mut gate = MaslowGate::with_learning_steps(100_000, 960);
    print_activity(&gate, "Start");
    let storage_before = std::fs::metadata(WEIGHTS)?.len();
    println!("Storage bytes: {storage_before}");
    gate.load_experience(Path::new(EXPERIENCE))?;
    match gate.learning_decision(960, "Constant", CORPUS_ID) {
        Ok(()) => println!("Learning decision: authorize. Specialist still dormant."),
        Err(error) => println!("Learning decision: {error}"),
    }
    print_activity(&gate, "After decision");
    if gate.active_language_parameters() != 0 {
        anyhow::bail!("FAIL: a decision allocated the specialist");
    }

    gate.load_language_weights(Path::new(WEIGHTS))?;
    print_activity(&gate, "Loaded for inference");
    let first = gate.language_logits(PROMPT)?;
    println!("Forward while active. Logit count: {}", first.len());
    let expected = next_byte(&first, PROMPT.len());
    gate.release_language();
    print_activity(&gate, "Unloaded");
    match gate.language_logits(PROMPT) {
        Ok(_) => anyhow::bail!("FAIL: a dormant specialist produced logits"),
        Err(error) => println!("Dormant forward: {error}"),
    }
    let storage_after = std::fs::metadata(WEIGHTS)?.len();
    println!("Storage bytes after unload: {storage_after}");
    if storage_before != storage_after {
        anyhow::bail!("FAIL: unloading changed the checkpoint file");
    }

    let ordinary = gate.attempt(PROMPT, &[3])?;
    println!("Ordinary request after unload: {ordinary}");
    print_activity(&gate, "After ordinary request");
    if !ordinary.contains(&format!("{:?}", expected as char)) {
        anyhow::bail!(
            "FAIL: ordinary request did not recover the checkpoint. Expected next byte {:?}.",
            expected as char
        );
    }
    if gate.active_language_parameters() != 0 || gate.registry()[1].phase != SpecialistPhase::Dormant {
        anyhow::bail!("FAIL: ordinary request left a specialist resident");
    }

    gate.load_language_weights(Path::new(WEIGHTS))?;
    let second = gate.language_logits(PROMPT)?;
    let (count, max_abs) = mismatches(&first, &second)?;
    println!("Reload mismatches: {count}");
    println!("Max abs diff: {max_abs:.8e}");
    gate.release_language();
    print_activity(&gate, "Dormant again");
    if count != 0 || gate.active_language_parameters() != 0 {
        anyhow::bail!("FAIL: learned weights did not survive unloading");
    }
    println!("PASS: an ordinary request recovered the checkpoint, then unloaded it.");
    println!("This is a dormancy measurement, not a 99.4% result.");
    Ok(())
}

fn cmd_load() -> anyhow::Result<()> {
    println!("=== LOAD PROCESS: new process, no training, full logit compare ===");
    let reference = read_f32(Path::new(LOGITS))?;
    let mut gate = MaslowGate::with_learning_steps(50_000, 0);
    gate.load_experience(Path::new(EXPERIENCE))?;
    gate.load_language_weights(Path::new(WEIGHTS))?;
    println!("Checkpoint loaded. Learning steps remaining: {}", gate.remaining_learning_steps());

    if let Some(outcome) = gate.extreme_outcomes().last() {
        println!("Recovered experience:");
        print_outcome(outcome);
    } else {
        anyhow::bail!("FAIL: experience file contained no measured outcomes");
    }

    let logits = gate.language_logits(PROMPT)?;
    let (count, max_abs) = mismatches(&logits, &reference)?;
    println!("Logit count: {}", logits.len());
    println!("Loaded checksum: {:.8}", checksum(&logits));
    println!("Saved checksum:  {:.8}", checksum(&reference));
    println!("Bitwise mismatches: {count}");
    println!("Max abs diff: {max_abs:.8e}");
    gate.release_language();
    print_activity(&gate, "After load check");
    if count == 0 && gate.remaining_learning_steps() == 0 {
        println!("PASS: full output tensor matches. No retraining.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: full logit tensor does not match the saved process");
    }
}

fn cmd_allocate() -> anyhow::Result<()> {
    println!("=== ALLOCATE PROCESS: loaded record decides, no training ===");
    let mut gate = MaslowGate::with_learning_steps(50_000, 960);
    gate.load_experience(Path::new(EXPERIENCE))?;
    let before = gate.remaining_learning_steps();
    println!("Learning steps available: {before}");
    print_activity(&gate, "During decision");
    match gate.learning_decision(960, "Constant", CORPUS_ID) {
        Ok(()) => println!("AUTHORIZE from loaded record. This process will not spend the steps."),
        Err(error) => println!("{error}"),
    }
    let after = gate.remaining_learning_steps();
    println!("Learning steps after decision: {after}");
    if after == before && gate.active_language_parameters() == 0 {
        println!("PASS: the decision did not spend the learning budget or activate a specialist.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: a read-only decision allocated resources");
    }
}

fn cmd_errors() -> anyhow::Result<()> {
    println!("=== ERROR PROCESS: missing and corrupted checkpoints ===");
    let mut gate = MaslowGate::new(50_000);
    match gate.load_language_weights(Path::new("maslow_does_not_exist.safetensors")) {
        Ok(()) => println!("FAIL: missing checkpoint was accepted"),
        Err(e) => println!("CONTROLLED ERROR (missing): {e}"),
    }

    let corrupt = Path::new("maslow_corrupt.safetensors");
    {
        let mut f = File::create(corrupt)?;
        f.write_all(b"this is not a safetensors file")?;
    }
    let mut gate2 = MaslowGate::new(50_000);
    match gate2.load_language_weights(corrupt) {
        Ok(()) => println!("FAIL: corrupt checkpoint was accepted"),
        Err(e) => println!("CONTROLLED ERROR (corrupt): {e}"),
    }
    let _ = std::fs::remove_file(corrupt);
    println!("Missing and corrupt checkpoints failed closed.");
    Ok(())
}

fn cmd_protect() -> anyhow::Result<()> {
    println!("=== PROTECT: corrupt load must not change an already trained specialist ===");
    let mut gate = MaslowGate::with_learning_steps(50_000, 0);
    gate.load_experience(Path::new(EXPERIENCE))?;
    gate.load_language_weights(Path::new(WEIGHTS))?;
    let before = gate.language_logits(PROMPT)?;

    let corrupt = Path::new("maslow_corrupt.safetensors");
    {
        let mut f = File::create(corrupt)?;
        f.write_all(b"this is not a safetensors file")?;
    }
    match gate.load_language_weights(corrupt) {
        Ok(()) => println!("FAIL: corrupt checkpoint replaced trained weights"),
        Err(e) => println!("CONTROLLED ERROR (corrupt into trained specialist): {e}"),
    }
    let _ = std::fs::remove_file(corrupt);

    let after = gate.language_logits(PROMPT)?;
    let (count, max_abs) = mismatches(&before, &after)?;
    println!("Bitwise mismatches after failed load: {count}");
    println!("Max abs diff: {max_abs:.8e}");
    gate.release_language();
    if count == 0 {
        println!("PASS: trained weights unchanged after failed checkpoint load.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: failed load changed the trained specialist");
    }
}

fn main() -> anyhow::Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("save") => cmd_save(),
        Some("resume") => cmd_resume(),
        Some("lifecycle") => cmd_lifecycle(),
        Some("load") => cmd_load(),
        Some("allocate") => cmd_allocate(),
        Some("errors") => cmd_errors(),
        Some("protect") => cmd_protect(),
        _ => {
            println!("Usage:");
            println!("  maslow.exe save        train once from new weights, then unload");
            println!("  maslow.exe resume      decide before loading; train only if authorized");
            println!("  maslow.exe lifecycle   load, infer, unload, and reload the checkpoint");
            println!("  maslow.exe load        new process: compare full logits and experience");
            println!("  maslow.exe allocate    decide from the loaded record without spending steps");
            println!("  maslow.exe errors      missing and corrupt checkpoint handling");
            println!("  maslow.exe protect     corrupt load must not alter trained weights");
            println!("  cargo test --release -- --test-threads=1");
            Ok(())
        }
    }
}
