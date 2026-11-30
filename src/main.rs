use maslow::gate::MaslowGate;
use maslow::structure::{AnswerSource, StructuralMemory};
use maslow::specialists::language::{LrStrategy, CORPUS_ID};
use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;

const PROMPT: &str = "The sky is";
const WEIGHTS: &str = "maslow_language.safetensors";
const LOGITS: &str = "maslow_logits.bin";
const EXPERIENCE: &str = "maslow_experience.json";
const STRUCTURES: &str = "maslow_structures.json";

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

fn cmd_structures() -> anyhow::Result<()> {
    println!("=== STRUCTURES: seeded normalizer, acquired facts and rules ===");
    let gate = MaslowGate::with_learning_steps(100_000, 0);
    let report = maslow::structure::run_benchmark(Path::new(STRUCTURES), gate.active_language_parameters())?;
    println!("Requests: {}", report.requests);
    println!("Lookup: {}", report.lookup);
    println!("Reconstruction: {}", report.reconstruction);
    println!("Specialist: {}", report.specialist);
    println!("Add specialist before rule: {}", report.add_specialist_before);
    println!("Add specialist after rule: {}", report.add_specialist_after);
    println!("Mul specialist before rule: {}", report.mul_specialist_before);
    println!("Mul specialist after rule: {}", report.mul_specialist_after);
    println!("False matches: {}", report.false_matches);
    println!("Held-out correct: {}/{}", report.held_out_correct, report.held_out_total);
    println!("Unique failures: {}", report.failures);
    println!("Structure bytes: {}", report.structure_bytes);
    println!("Verbatim request bytes: {}", report.verbatim_bytes);
    println!("Peak active neural parameters: {}", report.peak_neural_parameters);
    println!("Saved: {STRUCTURES}");
    if report.false_matches == 0
        && report.held_out_correct == report.held_out_total
        && report.add_specialist_after == 0
        && report.mul_specialist_after == 0
        && report.peak_neural_parameters == 0
        && report.structure_bytes < report.verbatim_bytes
    {
        println!("PASS: acquired structure answered repeats without the executor.");
        println!("The normalizer and the executor are seeded. This is not a 99.4% result.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: structural benchmark missed a locked criterion")
    }
}

fn cmd_structures_load() -> anyhow::Result<()> {
    println!("=== STRUCTURES LOAD: new process, no executor ===");
    let mut memory = StructuralMemory::load(Path::new(STRUCTURES))?;
    let answer = memory.answer("0 plus 0");
    println!("0 plus 0 -> {} via {:?}", answer.text, answer.source);
    println!("Specialist calls: {}", memory.specialist_count);
    if answer.text == "0" && answer.source == AnswerSource::Lookup && memory.specialist_count == 0 {
        println!("PASS: loaded structure answered a known pair without the executor.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: loaded structure did not answer from memory")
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
        Some("structures") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_structures_load()
            } else {
                cmd_structures()
            }
        }
        _ => {
            println!("Usage:");
            println!("  maslow.exe save");
            println!("  maslow.exe resume");
            println!("  maslow.exe lifecycle");
            println!("  maslow.exe load");
            println!("  maslow.exe allocate");
            println!("  maslow.exe errors");
            println!("  maslow.exe protect");
            println!("  maslow.exe structures");
            println!("  maslow.exe structures load");
            println!("  cargo test --release -- --test-threads=1");
            Ok(())
        }
    }
}
