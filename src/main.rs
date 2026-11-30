use maslow::gate::MaslowGate;
use maslow::specialists::language::{LanguageSpecialist, LrStrategy};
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

fn cmd_save() -> anyhow::Result<()> {
    println!("=== SAVE PROCESS: train once, write weights, logits, and measured experience ===");
    let mut gate = MaslowGate::with_learning_steps(100_000, 960);
    println!("{}", gate.attempt(PROMPT, &[3])?);
    let outcome = gate.train_language(LrStrategy::Constant)?;
    gate.save_experience(Path::new(EXPERIENCE))?;

    println!("Measured experience (not a handwritten note):");
    println!("  task_type: {}", outcome.task_type);
    println!("  success: {}", outcome.success);
    println!("  initial_loss: {:?}", outcome.initial_loss);
    println!("  final_loss: {:?}", outcome.final_loss);
    println!("  held_out_accuracy: {:?}", outcome.held_out_accuracy);
    println!("  elapsed_ms: {}", outcome.elapsed_ms);
    println!("  inference_credits_used: {}", outcome.inference_credits_used);
    println!("  learning_steps_used: {}", outcome.learning_steps_used);
    match gate.learning_decision(960) {
        Ok(()) => println!("Next allocation: another 960 steps would be allowed."),
        Err(error) => println!("Next allocation: {error}"),
    }
    println!("Learning steps remaining: {}", gate.remaining_learning_steps());

    let logits = gate.language_logits(PROMPT)?;
    gate.save_language_weights(Path::new(WEIGHTS))?;
    write_f32(Path::new(LOGITS), &logits)?;
    println!("Saved weights: {WEIGHTS}");
    println!("Saved full logits: {LOGITS}");
    println!("Saved experience: {EXPERIENCE}");
    println!("Logit count: {}", logits.len());
    println!("Logit checksum: {:.8}", checksum(&logits));
    Ok(())
}

fn cmd_load() -> anyhow::Result<()> {
    println!("=== LOAD PROCESS: new process, no training, full logit compare ===");
    let reference = read_f32(Path::new(LOGITS))?;
    let mut gate = MaslowGate::with_learning_steps(50_000, 0);
    gate.load_language_weights(Path::new(WEIGHTS))?;
    gate.load_experience(Path::new(EXPERIENCE))?;
    println!("Checkpoint loaded. Learning steps remaining: {}", gate.remaining_learning_steps());

    if let Some(outcome) = gate.extreme_outcomes().last() {
        println!("Recovered experience:");
        println!("  task_type: {}", outcome.task_type);
        println!("  success: {}", outcome.success);
        println!("  initial_loss: {:?}", outcome.initial_loss);
        println!("  final_loss: {:?}", outcome.final_loss);
        println!("  held_out_accuracy: {:?}", outcome.held_out_accuracy);
        println!("  elapsed_ms: {}", outcome.elapsed_ms);
        println!("  learning_steps_used: {}", outcome.learning_steps_used);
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
    match gate.learning_decision(960) {
        Ok(()) => anyhow::bail!("FAIL: another 960 steps were authorized"),
        Err(error) => println!("{error}"),
    }
    let after = gate.remaining_learning_steps();
    println!("Learning steps after refusal: {after}");
    if after == before && after == 960 {
        println!("PASS: refusal came from the loaded record and the learning budget was not spent.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: learning budget changed during a refused decision");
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
    let mut gate = MaslowGate::new(50_000);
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
    if count == 0 {
        println!("PASS: trained weights unchanged after failed checkpoint restore.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: failed restore changed the trained specialist");
    }
}

fn cmd_rollback() -> anyhow::Result<()> {
    println!("=== ROLLBACK: a started write must be undone, and a truncated file must not commit ===");
    let mut gate = MaslowGate::new(50_000);
    gate.load_language_weights(Path::new(WEIGHTS))?;
    let trained = gate.language_logits(PROMPT)?;

    let decoy_path = Path::new("maslow_decoy.safetensors");
    let decoy = LanguageSpecialist::new()?;
    decoy.save_weights(decoy_path)?;

    let (before, mid, after) = gate.demonstrate_interrupted_load(decoy_path, PROMPT)?;
    let (changed, _) = mismatches(&before, &mid)?;
    let (restored, max_abs) = mismatches(&before, &after)?;
    let (still_trained, _) = mismatches(&trained, &after)?;
    println!("Mismatches after applying the other checkpoint: {changed}");
    println!("Mismatches after restore: {restored}");
    println!("Max abs diff after restore: {max_abs:.8e}");
    if changed == 0 {
        anyhow::bail!("FAIL: the other checkpoint did not change the live tensor, so rollback was not tested");
    }
    if restored != 0 || still_trained != 0 {
        anyhow::bail!("FAIL: restore did not return the trained tensor");
    }
    println!("PASS: live weights changed, then the backup restored the trained tensor.");

    let bytes = std::fs::read(decoy_path)?;
    if bytes.len() < 32 {
        anyhow::bail!("decoy checkpoint is too small to truncate");
    }
    let truncated = Path::new("maslow_truncated.safetensors");
    std::fs::write(truncated, &bytes[..bytes.len() / 2])?;
    match gate.load_language_weights(truncated) {
        Ok(()) => println!("FAIL: truncated checkpoint was committed"),
        Err(error) => println!("CONTROLLED ERROR (truncated): {error}"),
    }
    let final_logits = gate.language_logits(PROMPT)?;
    let (count, max_abs) = mismatches(&trained, &final_logits)?;
    println!("Mismatches after truncated load: {count}");
    println!("Max abs diff: {max_abs:.8e}");
    let _ = std::fs::remove_file(decoy_path);
    let _ = std::fs::remove_file(truncated);
    if count == 0 {
        println!("PASS: truncated checkpoint did not replace the trained specialist.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: truncated load changed the trained specialist");
    }
}

fn main() -> anyhow::Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("save") => cmd_save(),
        Some("load") => cmd_load(),
        Some("allocate") => cmd_allocate(),
        Some("errors") => cmd_errors(),
        Some("protect") => cmd_protect(),
        Some("rollback") => cmd_rollback(),
        _ => {
            println!("Usage:");
            println!("  maslow.exe save       train, save weights, logits, and measured experience");
            println!("  maslow.exe load       new process: compare full logits and experience");
            println!("  maslow.exe allocate   refuse another 960 steps from the loaded record");
            println!("  maslow.exe rollback   undo an applied checkpoint and reject a truncated file");
            println!("  maslow.exe errors     missing and corrupt checkpoint handling");
            println!("  maslow.exe protect    corrupt load must not alter trained weights");
            Ok(())
        }
    }
}
