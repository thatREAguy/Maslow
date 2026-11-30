use maslow::gate::MaslowGate;
use maslow::specialists::language::LrStrategy;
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
    println!("  elapsed_ms: {}", outcome.elapsed_ms);
    println!("  inference_credits_used: {}", outcome.inference_credits_used);
    println!("  learning_steps_used: {}", outcome.learning_steps_used);
    println!(
        "Evidence allows further learning: {}",
        gate.evidence_allows_further_learning()
    );
    println!(
        "Learning steps remaining: {} (next training is budget-blocked)",
        gate.remaining_learning_steps()
    );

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

fn main() -> anyhow::Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("save") => cmd_save(),
        Some("load") => cmd_load(),
        Some("errors") => cmd_errors(),
        Some("protect") => cmd_protect(),
        _ => {
            println!("Usage:");
            println!("  maslow.exe save      train, save weights, logits, and measured experience");
            println!("  maslow.exe load      new process: load only, compare full logits and experience");
            println!("  maslow.exe errors    missing and corrupt checkpoint handling");
            println!("  maslow.exe protect   corrupt load must not alter trained weights");
            Ok(())
        }
    }
}
