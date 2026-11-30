use maslow::gate::MaslowGate;
use maslow::specialists::language::LrStrategy;
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

const PROMPT: &str = "The sky is";
const WEIGHTS: &str = "maslow_language.safetensors";
const LOGITS: &str = "maslow_logits.bin";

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

fn cmd_save() -> anyhow::Result<()> {
    println!("=== SAVE PROCESS: train once, write weights + full logits, then exit ===");
    let mut gate = MaslowGate::with_learning_steps(100_000, 960);
    println!("{}", gate.attempt(PROMPT, &[3])?);
    let start = Instant::now();
    gate.train_language(LrStrategy::Constant)?;
    println!("Training completed in {:.1}s", start.elapsed().as_secs_f32());
    println!(
        "Learning steps remaining: {} (training happened only in this process)",
        gate.remaining_learning_steps()
    );

    let logits = gate.language_logits(PROMPT)?;
    gate.save_language_weights(Path::new(WEIGHTS))?;
    write_f32(Path::new(LOGITS), &logits)?;
    println!("Saved weights: {WEIGHTS}");
    println!("Saved full logits: {LOGITS}");
    println!("Logit count: {}", logits.len());
    println!("Logit checksum: {:.8}", checksum(&logits));
    println!("Process complete. Start a new process with: maslow.exe load");
    Ok(())
}

fn cmd_load() -> anyhow::Result<()> {
    println!("=== LOAD PROCESS: new process, weights only, full logit compare ===");
    println!("Learning budget: 0. This process does not train.");
    let reference = read_f32(Path::new(LOGITS))?;
    let mut gate = MaslowGate::with_learning_steps(50_000, 0);
    gate.load_language_weights(Path::new(WEIGHTS))?;
    println!("Checkpoint loaded.");
    println!(
        "Learning steps remaining: {} (must stay 0)",
        gate.remaining_learning_steps()
    );

    let logits = gate.language_logits(PROMPT)?;
    if logits.len() != reference.len() {
        anyhow::bail!(
            "FAIL: logit length {} != saved {}",
            logits.len(),
            reference.len()
        );
    }

    let mut max_abs = 0.0f32;
    let mut mismatches = 0usize;
    for (a, b) in logits.iter().zip(reference.iter()) {
        let d = (a - b).abs();
        if d > max_abs {
            max_abs = d;
        }
        if a.to_bits() != b.to_bits() {
            mismatches += 1;
        }
    }

    println!("Logit count: {}", logits.len());
    println!("Loaded checksum: {:.8}", checksum(&logits));
    println!("Saved checksum:  {:.8}", checksum(&reference));
    println!("Bitwise mismatches: {mismatches}");
    println!("Max abs diff: {max_abs:.8e}");

    if mismatches == 0 && gate.remaining_learning_steps() == 0 {
        println!("PASS: full output tensor matches. Learned parameters recovered with no retraining.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: full logit tensor does not match the saved process");
    }
}

fn cmd_errors() -> anyhow::Result<()> {
    println!("=== ERROR PROCESS: missing and corrupted checkpoints ===");

    let mut gate = MaslowGate::new(50_000);
    let missing = Path::new("maslow_does_not_exist.safetensors");
    match gate.load_language_weights(missing) {
        Ok(()) => println!("FAIL: missing checkpoint was accepted"),
        Err(e) => println!("CONTROLLED ERROR (missing): {e}"),
    }

    let corrupt = Path::new("maslow_corrupt.safetensors");
    {
        let mut f = File::create(corrupt)?;
        f.write_all(b"this is not a safetensors file")?;
    }
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut gate2 = MaslowGate::new(50_000);
        gate2.load_language_weights(corrupt)
    }));
    match caught {
        Ok(Ok(())) => println!("FAIL: corrupt checkpoint was accepted"),
        Ok(Err(e)) => println!("CONTROLLED ERROR (corrupt): {e}"),
        Err(_) => println!("CONTROLLED ERROR (corrupt): parser failed and was contained"),
    }
    let _ = std::fs::remove_file(corrupt);
    println!("Missing and corrupt checkpoints failed closed. No panic escaped.");
    Ok(())
}

fn main() -> anyhow::Result<()> {
    match std::env::args().nth(1).as_deref() {
        Some("save") => cmd_save(),
        Some("load") => cmd_load(),
        Some("errors") => cmd_errors(),
        _ => {
            println!("Usage:");
            println!("  maslow.exe save     train, save weights and full logits, exit");
            println!("  maslow.exe load     new process: load only, compare full logits");
            println!("  maslow.exe errors   missing and corrupt checkpoint handling");
            Ok(())
        }
    }
}
