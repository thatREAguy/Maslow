use maslow::gate::{MaslowGate, SpecialistPhase};
use maslow::specialists::language::{LrStrategy, CORPUS_ID};
use maslow::structure::{AnswerSource, StructuralMemory};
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

fn cmd_structures() -> anyhow::Result<()> {
    println!("=== STRUCTURES v0.8.1: hits, evidence, separate costs ===");
    let mut gate = MaslowGate::with_learning_steps(100_000, 0);
    let budget_before = gate.remaining();
    let report = maslow::structure::run_benchmark(Path::new(STRUCTURES), &mut gate)?;
    let credits_spent = budget_before.saturating_sub(gate.remaining());
    println!("Requests: {}", report.requests);
    println!("Lookup attempts: {}", report.lookup_attempts);
    println!("Lookup hits: {}", report.lookup_hits);
    println!("Reconstruction: {}", report.reconstruction);
    println!("Reconstruction cost: {}", report.reconstruction_cost);
    println!("Executor: {}", report.executor);
    println!("Executor cost: {}", report.executor_cost);
    println!("Add executor before rule: {}", report.add_executor_before);
    println!("Add executor after rule: {}", report.add_executor_after);
    println!("Mul executor before rule: {}", report.mul_executor_before);
    println!("Mul executor after rule: {}", report.mul_executor_after);
    println!("Refused reconstructions: {}", report.refused_reconstructions);
    println!("Held-out correct: {}/{}", report.held_out_correct, report.held_out_total);
    println!("Unique failures: {}", report.failures);
    println!("Stored facts: {}", report.stored_facts);
    println!("Structure bytes: {}", report.structure_bytes);
    println!("Verbatim request bytes: {}", report.verbatim_bytes);
    println!("Gate credits spent: {credits_spent}");
    println!("Neural activations: {}", report.neural_activations);
    println!("Peak active neural parameters: {}", report.peak_neural_parameters);
    println!("Executor calls are seeded Rust, not neural activations.");
    println!("Saved: {STRUCTURES}");
    if report.lookup_hits > 0
        && report.lookup_hits < report.lookup_attempts
        && report.reconstruction_cost == report.reconstruction
        && report.executor == 4
        && report.executor_cost == 32
        && report.add_executor_before == 2
        && report.add_executor_after == 0
        && report.mul_executor_before == 2
        && report.mul_executor_after == 0
        && report.refused_reconstructions == 0
        && report.held_out_correct == report.held_out_total
        && report.stored_facts == 4
        && report.neural_activations == 0
        && report.peak_neural_parameters == 0
        && report.structure_bytes < report.verbatim_bytes
        && credits_spent == 200
    {
        println!("PASS: lookup hits, reconstruction, and the executor were measured separately.");
        println!("The normalizer and the executor are seeded. This is not a 99.4% result.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: structural benchmark missed a v0.8.1 measurement")
    }
}

fn cmd_structures_load() -> anyhow::Result<()> {
    println!("=== STRUCTURES LOAD: new process, no executor ===");
    let mut gate = MaslowGate::with_learning_steps(100_000, 0);
    let before = gate.remaining();
    let mut memory = StructuralMemory::load(Path::new(STRUCTURES))?;
    let answer = memory.answer(&mut gate, "0 plus 0");
    println!("0 plus 0 -> {} via {:?}", answer.text, answer.source);
    println!("Executor calls: {} (seeded Rust, not neural activations)", memory.executor_count);
    println!("Active neural parameters: {}", gate.active_language_parameters());
    println!("Gate credits spent: {}", before.saturating_sub(gate.remaining()));
    if answer.text == "0"
        && answer.source == AnswerSource::Lookup
        && memory.executor_count == 0
        && gate.active_language_parameters() == 0
        && gate.remaining() == before
    {
        println!("PASS: loaded structure answered a known pair without the executor.");
        println!("This is not a 99.4% result.");
        Ok(())
    } else {
        anyhow::bail!("FAIL: loaded structure did not answer from memory")
    }
}

fn cmd_compiler() -> anyhow::Result<()> {
    let report = maslow::compiler::run(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: compiler protocol")
    }
}

fn cmd_typed() -> anyhow::Result<()> {
    let report = maslow::compiler::run_typed(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: typed compiler protocol")
    }
}

fn cmd_converge() -> anyhow::Result<()> {
    let report = maslow::compiler::run_converge(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: convergence protocol")
    }
}

fn cmd_generalize() -> anyhow::Result<()> {
    let report = maslow::compiler::run_generalize(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: generalization protocol")
    }
}

fn cmd_generalize_load() -> anyhow::Result<()> {
    let report = maslow::compiler::run_generalize_load(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: generalization reload")
    }
}

fn cmd_compose() -> anyhow::Result<()> {
    let report = maslow::compiler::run_compose(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: composition protocol")
    }
}

fn cmd_compose_load() -> anyhow::Result<()> {
    let report = maslow::compiler::run_compose_load(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: composition reload")
    }
}

fn cmd_fields() -> anyhow::Result<()> {
    let report = maslow::compiler::run_fields(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: field protocol")
    }
}

fn cmd_fields_load() -> anyhow::Result<()> {
    let report = maslow::compiler::run_fields_load(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: field reload")
    }
}

fn cmd_roles() -> anyhow::Result<()> {
    let report = maslow::compiler::run_roles(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: role protocol")
    }
}

fn cmd_roles_load() -> anyhow::Result<()> {
    let report = maslow::compiler::run_roles_load(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: role reload")
    }
}

fn cmd_pointers() -> anyhow::Result<()> {
    let report = maslow::compiler::run_pointers(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: pointer protocol")
    }
}

fn cmd_pointers_load() -> anyhow::Result<()> {
    let report = maslow::compiler::run_pointers_load(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: pointer reload")
    }
}

fn cmd_lambda() -> anyhow::Result<()> {
    let report = maslow::compiler::run_lambda(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: lambda protocol")
    }
}

fn cmd_lambda_load() -> anyhow::Result<()> {
    let report = maslow::compiler::run_lambda_load(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: lambda reload")
    }
}

fn cmd_words() -> anyhow::Result<()> {
    let report = maslow::compiler::run_words(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: word protocol")
    }
}

fn cmd_words_load() -> anyhow::Result<()> {
    let report = maslow::compiler::run_words_load(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: word reload")
    }
}

fn cmd_entity() -> anyhow::Result<()> {
    let report = maslow::compiler::run_entity(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: entity protocol")
    }
}

fn cmd_entity_load() -> anyhow::Result<()> {
    let report = maslow::compiler::run_entity_load(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: entity reload")
    }
}

fn cmd_local() -> anyhow::Result<()> {
    let report = maslow::compiler::run_local(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: local protocol")
    }
}

fn cmd_local_load() -> anyhow::Result<()> {
    let report = maslow::compiler::run_local_load(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: local reload")
    }
}

fn cmd_operation() -> anyhow::Result<()> {
    let report = maslow::compiler::run_operation(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: operation protocol")
    }
}

fn cmd_request() -> anyhow::Result<()> {
    let report = maslow::compiler::run_request(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: request protocol")
    }
}

fn cmd_request_load() -> anyhow::Result<()> {
    maslow::compiler::run_request_load(Path::new("."))?;
    Ok(())
}

fn cmd_compile() -> anyhow::Result<()> {
    let sentence = std::env::args().nth(2).ok_or_else(|| anyhow::anyhow!("usage: maslow compile \"day sky is not green\""))?;
    maslow::compiler::compile_sentence(Path::new("."), &sentence)?;
    Ok(())
}

fn cmd_verify() -> anyhow::Result<()> {
    let report = maslow::compiler::run_verify(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: fact verification")
    }
}

fn cmd_verify_load() -> anyhow::Result<()> {
    maslow::compiler::run_verify_load(Path::new("."))?;
    Ok(())
}

fn cmd_verify_invalidate() -> anyhow::Result<()> {
    let key = std::env::args().nth(3).ok_or_else(|| anyhow::anyhow!("usage: maslow verify invalidate sky|clear_day"))?;
    let answering = maslow::compiler::invalidate_fact(Path::new("."), &key)?;
    println!("invalidated {key}. consistent facts remaining: {answering}");
    Ok(())
}
fn cmd_recall() -> anyhow::Result<()> {
    let sentence = std::env::args().nth(2).ok_or_else(|| anyhow::anyhow!("usage: maslow recall \"color of day sky\""))?;
    maslow::compiler::recall_sentence(Path::new("."), &sentence)?;
    Ok(())
}

fn cmd_operation_load() -> anyhow::Result<()> {
    let report = maslow::compiler::run_operation_load(Path::new("."))?;
    if report.protocol_ok {
        Ok(())
    } else {
        anyhow::bail!("FAIL: operation reload")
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
        Some("compiler") => cmd_compiler(),
        Some("typed") => cmd_typed(),
        Some("converge") => cmd_converge(),
        Some("generalize") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_generalize_load()
            } else {
                cmd_generalize()
            }
        }
        Some("compose") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_compose_load()
            } else {
                cmd_compose()
            }
        }
        Some("fields") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_fields_load()
            } else {
                cmd_fields()
            }
        }
        Some("roles") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_roles_load()
            } else {
                cmd_roles()
            }
        }
        Some("pointers") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_pointers_load()
            } else {
                cmd_pointers()
            }
        }
        Some("lambda") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_lambda_load()
            } else {
                cmd_lambda()
            }
        }
        Some("words") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_words_load()
            } else {
                cmd_words()
            }
        }
        Some("entity") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_entity_load()
            } else {
                cmd_entity()
            }
        }
        Some("local") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_local_load()
            } else {
                cmd_local()
            }
        }
        Some("operation") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_operation_load()
            } else {
                cmd_operation()
            }
        }
        Some("request") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                cmd_request_load()
            } else {
                cmd_request()
            }
        }
        Some("verify") => match std::env::args().nth(2).as_deref() {
            Some("load") => cmd_verify_load(),
            Some("invalidate") => cmd_verify_invalidate(),
            _ => cmd_verify(),
        },
        Some("compile") => cmd_compile(),
        Some("recall") => cmd_recall(),
        Some("surfaces") => maslow::compiler::run_surfaces(std::path::Path::new(".")),
        Some("acts") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                maslow::acts::run_load(std::path::Path::new("."))
            } else {
                maslow::acts::run(std::path::Path::new("."))
            }
        }
        Some("join") => {
            if std::env::args().nth(2).as_deref() == Some("load") {
                maslow::compiler::run_join_load(std::path::Path::new("."))
            } else {
                maslow::compiler::run_join(std::path::Path::new("."))
            }
        }
        Some("reader") => maslow::compiler::run_reader(std::path::Path::new(".")),
        Some("breadth") => maslow::compiler::run_breadth(std::path::Path::new(".")),
        Some("localcue") => maslow::compiler::run_localcue(std::path::Path::new(".")),
        Some("contrast") => maslow::compiler::run_contrast(std::path::Path::new(".")),
        Some("questions") => maslow::compiler::run_questions(std::path::Path::new(".")),
        Some("shift") => maslow::compiler::run_shift(std::path::Path::new(".")),
        Some("foundation") => maslow::foundation::run(std::path::Path::new(".")),
        Some("ground") => maslow::ground::run(std::path::Path::new(".")),
        Some("integrate") => maslow::integrate::run(std::path::Path::new(".")),
        Some("integrate-reload") => maslow::integrate::reload(std::path::Path::new(".")),
        Some("vocab") => maslow::vocab::run(std::path::Path::new(".")),
        Some("vocab-reload") => maslow::vocab::reload(std::path::Path::new(".")),
        Some("mixed") => maslow::mixed::run(std::path::Path::new(".")),
        Some("mixed-reload") => maslow::mixed::reload(std::path::Path::new(".")),
        Some("adapt") => maslow::adapt::run(std::path::Path::new(".")),
        Some("adapt-reload") => maslow::adapt::reload(std::path::Path::new(".")),
        Some("revise") => maslow::revise::run(std::path::Path::new(".")),
        Some("revise-reload") => maslow::revise::reload(std::path::Path::new(".")),
        Some("consolidate") => maslow::consolidate::run(std::path::Path::new(".")),
        Some("consolidate-reload") => maslow::consolidate::reload(std::path::Path::new(".")),
        Some("unify") => maslow::unify::run(std::path::Path::new(".")),
        Some("unify-reload") => maslow::unify::reload(std::path::Path::new(".")),
        Some("pace") => maslow::pace::run(std::path::Path::new(".")),
        Some("pace-reload") => maslow::pace::reload(std::path::Path::new(".")),
        Some("tally") => maslow::tally::run(std::path::Path::new(".")),
        Some("cycle") => maslow::cycle::run(std::path::Path::new(".")),
        Some("cycle-reload") => maslow::cycle::reload(std::path::Path::new(".")),
        Some("shape") => maslow::shape::run(std::path::Path::new(".")),
        Some("shape-reload") => maslow::shape::reload(std::path::Path::new(".")),
        Some("synthesis") => maslow::synthesis::run(std::path::Path::new(".")),
        Some("synthesis-read") => maslow::synthesis::read(std::path::Path::new(".")),
        Some("synthesis-reload") => maslow::synthesis::reload(std::path::Path::new(".")),
        Some("across") => maslow::across::run(std::path::Path::new(".")),
        Some("across-read") => maslow::across::read(std::path::Path::new(".")),
        Some("across-reload") => maslow::across::reload(std::path::Path::new(".")),
        Some("domains") => maslow::domains::run(std::path::Path::new(".")),
        Some("domains-read") => maslow::domains::read(std::path::Path::new(".")),
        Some("domains-reload") => maslow::domains::reload(std::path::Path::new(".")),
        Some("recombine") => maslow::recombine::run(std::path::Path::new(".")),
        Some("recombine-read") => maslow::recombine::read(std::path::Path::new(".")),
        Some("recombine-reload") => maslow::recombine::reload(std::path::Path::new(".")),
        Some("apply") => maslow::apply::run(std::path::Path::new(".")),
        Some("apply-read") => maslow::apply::read(std::path::Path::new(".")),
        Some("apply-reload") => maslow::apply::reload(std::path::Path::new(".")),
        Some("target") => maslow::target::run(std::path::Path::new(".")),
        Some("target-read") => maslow::target::read(std::path::Path::new(".")),
        Some("target-reload") => maslow::target::reload(std::path::Path::new(".")),
        Some("induce") => maslow::induce::run(std::path::Path::new(".")),
        Some("induce-read") => maslow::induce::read(std::path::Path::new(".")),
        Some("induce-reload") => maslow::induce::reload(std::path::Path::new(".")),
        Some("condition") => maslow::condition::run(std::path::Path::new(".")),
        Some("condition-read") => maslow::condition::read(std::path::Path::new(".")),
        Some("condition-reload") => maslow::condition::reload(std::path::Path::new(".")),
        Some("blind") => maslow::blind::run(std::path::Path::new(".")),
        Some("blind-read") => maslow::blind::read(std::path::Path::new(".")),
        Some("blind-reload") => maslow::blind::reload(std::path::Path::new(".")),
        Some("oppose") => maslow::oppose::run(std::path::Path::new(".")),
        Some("oppose-read") => maslow::oppose::read(std::path::Path::new(".")),
        Some("oppose-reload") => maslow::oppose::reload(std::path::Path::new(".")),
        Some("split") => maslow::split::run(std::path::Path::new(".")),
        Some("split-read") => maslow::split::read(std::path::Path::new(".")),
        Some("split-reload") => maslow::split::reload(std::path::Path::new(".")),
        Some("govern") => maslow::govern::run(std::path::Path::new(".")),
        Some("govern-read") => maslow::govern::read(std::path::Path::new(".")),
        Some("govern-reload") => maslow::govern::reload(std::path::Path::new(".")),
        Some("evolve") => maslow::evolve::run(std::path::Path::new(".")),
        Some("evolve-read") => maslow::evolve::read(std::path::Path::new(".")),
        Some("evolve-reload") => maslow::evolve::reload(std::path::Path::new(".")),
        Some("link") => maslow::link::run(std::path::Path::new(".")),
        Some("link-read") => maslow::link::read(std::path::Path::new(".")),
        Some("link-reload") => maslow::link::reload(std::path::Path::new(".")),
        Some("assist") => maslow::assist::run(std::path::Path::new(".")),
        Some("assist-read") => maslow::assist::read(std::path::Path::new(".")),
        Some("assist-reload") => maslow::assist::reload(std::path::Path::new(".")),
        Some("warm") => maslow::warm::run(std::path::Path::new(".")),
        Some("warm-read") => maslow::warm::read(std::path::Path::new(".")),
        Some("balance") => maslow::balance::run(std::path::Path::new(".")),
        Some("balance-read") => maslow::balance::read(std::path::Path::new(".")),
        Some("bare") => maslow::bare::run(std::path::Path::new(".")),
        Some("bare-read") => maslow::bare::read(std::path::Path::new(".")),
        Some("bare-reload") => maslow::bare::reload(std::path::Path::new(".")),
        Some("form") => maslow::form::run(std::path::Path::new(".")),
        Some("form-read") => maslow::form::read(std::path::Path::new(".")),
        Some("form-reload") => maslow::form::reload(std::path::Path::new(".")),
        Some("lookup") => maslow::lookup::run(std::path::Path::new(".")),
        Some("lookup-read") => maslow::lookup::read(std::path::Path::new(".")),
        Some("lookup-reload") => maslow::lookup::reload(std::path::Path::new(".")),
        Some("guard") => maslow::guard::run(std::path::Path::new(".")),
        Some("guard-read") => maslow::guard::read(std::path::Path::new(".")),
        Some("guard-reload") => maslow::guard::reload(std::path::Path::new(".")),
        Some("observe") => maslow::observe::run(std::path::Path::new(".")),
        Some("observe-read") => maslow::observe::read(std::path::Path::new(".")),
        Some("observe-reload") => maslow::observe::reload(std::path::Path::new(".")),
        Some("screen") => maslow::screen::run(std::path::Path::new(".")),
        Some("screen-read") => maslow::screen::read(std::path::Path::new(".")),
        Some("screen-reload") => maslow::screen::reload(std::path::Path::new(".")),
        Some("choose") => maslow::choose::run(std::path::Path::new(".")),
        Some("choose-read") => maslow::choose::read(std::path::Path::new(".")),
        Some("choose-reload") => maslow::choose::reload(std::path::Path::new(".")),
        Some("mklb") => maslow::mklb::run(std::path::Path::new(".")),
        Some("mklb-read") => maslow::mklb::read(std::path::Path::new(".")),
        Some("mklb-reload") => maslow::mklb::reload(std::path::Path::new(".")),
        Some("exact") => maslow::exact::run(std::path::Path::new(".")),
        Some("exact-read") => maslow::exact::read(std::path::Path::new(".")),
        Some("exact-reload") => maslow::exact::reload(std::path::Path::new(".")),
        Some("apart") => maslow::apart::run(std::path::Path::new(".")),
        Some("apart-read") => maslow::apart::read(std::path::Path::new(".")),
        Some("apart-reload") => maslow::apart::reload(std::path::Path::new(".")),
        Some("carry") => maslow::carry::run(std::path::Path::new(".")),
        Some("carry-read") => maslow::carry::read(std::path::Path::new(".")),
        Some("carry-reload") => maslow::carry::reload(std::path::Path::new(".")),
        Some("expose") => maslow::expose::run(std::path::Path::new(".")),
        Some("expose-read") => maslow::expose::read(std::path::Path::new(".")),
        Some("slice") => maslow::slice::run(std::path::Path::new(".")),
        Some("slice-read") => maslow::slice::read(std::path::Path::new(".")),
        Some("slice-reload") => maslow::slice::reload(std::path::Path::new(".")),
        Some("order") => maslow::order::run(std::path::Path::new(".")),
        Some("order-read") => maslow::order::read(std::path::Path::new(".")),
        Some("order-reload") => maslow::order::reload(std::path::Path::new(".")),
        Some("assign") => maslow::roles::run(std::path::Path::new(".")),
        Some("assign-read") => maslow::roles::read(std::path::Path::new(".")),
        Some("assign-reload") => maslow::roles::reload(std::path::Path::new(".")),
        Some("bound") => maslow::bound::run(std::path::Path::new(".")),
        Some("bound-read") => maslow::bound::read(std::path::Path::new(".")),
        Some("bound-reload") => maslow::bound::reload(std::path::Path::new(".")),
        Some("bind") => maslow::bind::run(std::path::Path::new(".")),
        Some("bind-read") => maslow::bind::read(std::path::Path::new(".")),
        Some("bind-reload") => maslow::bind::reload(std::path::Path::new(".")),
        Some("polar") => maslow::polar::run(std::path::Path::new(".")),
        Some("polar-read") => maslow::polar::read(std::path::Path::new(".")),
        Some("polar-reload") => maslow::polar::reload(std::path::Path::new(".")),
        Some("head") => maslow::head::run(std::path::Path::new(".")),
        Some("head-read") => maslow::head::read(std::path::Path::new(".")),
        Some("head-reload") => maslow::head::reload(std::path::Path::new(".")),
        Some("hybrid") => maslow::hybrid::run(std::path::Path::new(".")),
        Some("hybrid-read") => maslow::hybrid::read(std::path::Path::new(".")),
        Some("hybrid-reload") => maslow::hybrid::reload(std::path::Path::new(".")),
        Some("fallback") => maslow::fallback::run(std::path::Path::new(".")),
        Some("fallback-read") => maslow::fallback::read(std::path::Path::new(".")),
        Some("fallback-reload") => maslow::fallback::reload(std::path::Path::new(".")),
        Some("whole") => maslow::whole::run(std::path::Path::new(".")),
        Some("whole-read") => maslow::whole::read(std::path::Path::new(".")),
        Some("whole-reload") => maslow::whole::reload(std::path::Path::new(".")),
        Some("repeat") => maslow::repeat::run(std::path::Path::new(".")),
        Some("repeat-read") => maslow::repeat::read(std::path::Path::new(".")),
        Some("repeat-reload") => maslow::repeat::reload(std::path::Path::new(".")),
        Some("need") => maslow::need::run(std::path::Path::new(".")),
        Some("need-read") => maslow::need::read(std::path::Path::new(".")),
        Some("need-reload") => maslow::need::reload(std::path::Path::new(".")),
        Some("resolve") => maslow::resolve::run(std::path::Path::new(".")),
        Some("resolve-read") => maslow::resolve::read(std::path::Path::new(".")),
        Some("resolve-reload") => maslow::resolve::reload(std::path::Path::new(".")),
        Some("habit") => maslow::habit::run(std::path::Path::new(".")),
        Some("habit-read") => maslow::habit::read(std::path::Path::new(".")),
        Some("habit-reload") => maslow::habit::reload(std::path::Path::new(".")),
        Some("stream") => maslow::stream::run(std::path::Path::new(".")),
        Some("stream-read") => maslow::stream::read(std::path::Path::new(".")),
        Some("stream-reload") => maslow::stream::reload(std::path::Path::new(".")),
        Some("when") => maslow::when::run(std::path::Path::new(".")),
        Some("when-read") => maslow::when::read(std::path::Path::new(".")),
        Some("when-reload") => maslow::when::reload(std::path::Path::new(".")),
        Some("cause") => maslow::cause::run(std::path::Path::new(".")),
        Some("cause-read") => maslow::cause::read(std::path::Path::new(".")),
        Some("cause-reload") => maslow::cause::reload(std::path::Path::new(".")),
        Some("space") => maslow::space::run(std::path::Path::new(".")),
        Some("space-read") => maslow::space::read(std::path::Path::new(".")),
        Some("space-reload") => maslow::space::reload(std::path::Path::new(".")),
        Some("nerve") => maslow::nerve::run(std::path::Path::new(".")),
        Some("nerve-read") => maslow::nerve::read(std::path::Path::new(".")),
        Some("nerve-reload") => maslow::nerve::reload(std::path::Path::new(".")),
        Some("depth") => maslow::depth::run(std::path::Path::new(".")),
        Some("depth-read") => maslow::depth::read(std::path::Path::new(".")),
        Some("depth-reload") => maslow::depth::reload(std::path::Path::new(".")),
        Some("stage") => maslow::stage::run(std::path::Path::new(".")),
        Some("stage-read") => maslow::stage::read(std::path::Path::new(".")),
        Some("stage-reload") => maslow::stage::reload(std::path::Path::new(".")),
        Some("anchor") => maslow::anchor::run(std::path::Path::new(".")),
        Some("anchor-read") => maslow::anchor::read(std::path::Path::new(".")),
        Some("anchor-reload") => maslow::anchor::reload(std::path::Path::new(".")),
        Some("open") => maslow::open::run(std::path::Path::new(".")),
        Some("open-read") => maslow::open::read(std::path::Path::new(".")),
        Some("open-reload") => maslow::open::reload(std::path::Path::new(".")),
        Some("prior") => maslow::prior::run(std::path::Path::new(".")),
        Some("prior-read") => maslow::prior::read(std::path::Path::new(".")),
        Some("prior-reload") => maslow::prior::reload(std::path::Path::new(".")),
        Some("pair") => maslow::pair::run(std::path::Path::new(".")),
        Some("pair-read") => maslow::pair::read(std::path::Path::new(".")),
        Some("pair-reload") => maslow::pair::reload(std::path::Path::new(".")),
        Some("persist") => maslow::persist::run(std::path::Path::new(".")),
        Some("persist-read") => maslow::persist::read(std::path::Path::new(".")),
        Some("persist-reload") => maslow::persist::reload(std::path::Path::new(".")),
        Some("probe") => maslow::probe::run(std::path::Path::new(".")),
        Some("probe-read") => maslow::probe::read(std::path::Path::new(".")),
        Some("probe-reload") => maslow::probe::reload(std::path::Path::new(".")),
        Some("stress") => maslow::stress::run(std::path::Path::new(".")),
        Some("stress-read") => maslow::stress::read(std::path::Path::new(".")),
        Some("stress-reload") => maslow::stress::reload(std::path::Path::new(".")),
        Some("clause") => maslow::clause::run(std::path::Path::new(".")),
        Some("clause-read") => maslow::clause::read(std::path::Path::new(".")),
        Some("clause-reload") => maslow::clause::reload(std::path::Path::new(".")),
        Some("color") => maslow::color::run(std::path::Path::new(".")),
        Some("color-read") => maslow::color::read(std::path::Path::new(".")),
        Some("color-reload") => maslow::color::reload(std::path::Path::new(".")),
        Some("contract") => maslow::contract::run(std::path::Path::new(".")),
        Some("contract-read") => maslow::contract::read(std::path::Path::new(".")),
        Some("contract-reload") => maslow::contract::reload(std::path::Path::new(".")),
        Some("lemma") => maslow::lemma::run(std::path::Path::new(".")),
        Some("lemma-read") => maslow::lemma::read(std::path::Path::new(".")),
        Some("lemma-reload") => maslow::lemma::reload(std::path::Path::new(".")),
        Some("hold") => maslow::hold::run(std::path::Path::new(".")),
        Some("hold-read") => maslow::hold::read(std::path::Path::new(".")),
        Some("hold-reload") => maslow::hold::reload(std::path::Path::new(".")),
        Some("stem") => maslow::stem::run(std::path::Path::new(".")),
        Some("stem-read") => maslow::stem::read(std::path::Path::new(".")),
        Some("stem-reload") => maslow::stem::reload(std::path::Path::new(".")),
        Some("fresh") => maslow::fresh::run(std::path::Path::new(".")),
        Some("fresh-read") => maslow::fresh::read(std::path::Path::new(".")),
        Some("fresh-reload") => maslow::fresh::reload(std::path::Path::new(".")),
        Some("gain") => maslow::gain::run(std::path::Path::new(".")),
        Some("gain-read") => maslow::gain::read(std::path::Path::new(".")),
        Some("gain-reload") => maslow::gain::reload(std::path::Path::new(".")),
        Some("promote") => maslow::promote::run(std::path::Path::new(".")),
        Some("promote-read") => maslow::promote::read(std::path::Path::new(".")),
        Some("promote-reload") => maslow::promote::reload(std::path::Path::new(".")),
        Some("fit") => maslow::fit::run(std::path::Path::new(".")),
        Some("fit-read") => maslow::fit::read(std::path::Path::new(".")),
        Some("fit-reload") => maslow::fit::reload(std::path::Path::new(".")),
        Some("live") => maslow::live::run(std::path::Path::new(".")),
        Some("live-read") => maslow::live::read(std::path::Path::new(".")),
        Some("live-reload") => maslow::live::reload(std::path::Path::new(".")),
        Some("pipe") => maslow::pipe::run(std::path::Path::new(".")),
        Some("pipe-read") => maslow::pipe::read(std::path::Path::new(".")),
        Some("pipe-reload") => maslow::pipe::reload(std::path::Path::new(".")),
        Some("seat") => maslow::seat::run(std::path::Path::new(".")),
        Some("seat-read") => maslow::seat::read(std::path::Path::new(".")),
        Some("seat-reload") => maslow::seat::reload(std::path::Path::new(".")),
        Some("meta") => maslow::meta::run(std::path::Path::new(".")),
        Some("sift") => maslow::select::run(std::path::Path::new(".")),
        Some("bridge") => maslow::bridge::run(std::path::Path::new(".")),
        Some("bridge-read") => maslow::bridge::read(std::path::Path::new(".")),
        Some("bridge-reload") => maslow::bridge::reload(std::path::Path::new(".")),
        Some("close") => maslow::close::run(std::path::Path::new(".")),
        Some("close-read") => maslow::close::read(std::path::Path::new(".")),
        Some("close-reload") => maslow::close::reload(std::path::Path::new(".")),
        Some("outside") => maslow::outside::run(std::path::Path::new(".")),
        Some("outside-read") => maslow::outside::read(std::path::Path::new(".")),
        Some("outside-reload") => maslow::outside::reload(std::path::Path::new(".")),
        Some("equate") => maslow::equate::run(std::path::Path::new(".")),
        Some("equate-read") => maslow::equate::read(std::path::Path::new(".")),
        Some("equate-reload") => maslow::equate::reload(std::path::Path::new(".")),
        Some("sense") => maslow::sense::run(std::path::Path::new(".")),
        Some("sense-read") => maslow::sense::read(std::path::Path::new(".")),
        Some("sense-reload") => maslow::sense::reload(std::path::Path::new(".")),
        Some("service") => maslow::service::run(std::path::Path::new(".")),
        Some("service-read") => maslow::service::read(std::path::Path::new(".")),
        Some("service-reload") => maslow::service::reload(std::path::Path::new(".")),
        Some("own") => maslow::own::run(std::path::Path::new(".")),
        Some("own-read") => maslow::own::read(std::path::Path::new(".")),
        Some("own-reload") => maslow::own::reload(std::path::Path::new(".")),
        Some("slot") => maslow::slot::run(std::path::Path::new(".")),
        Some("slot-read") => maslow::slot::read(std::path::Path::new(".")),
        Some("slot-reload") => maslow::slot::reload(std::path::Path::new(".")),
        Some("fold") => maslow::fold::run(std::path::Path::new(".")),
        Some("fold-read") => maslow::fold::read(std::path::Path::new(".")),
        Some("fold-reload") => maslow::fold::reload(std::path::Path::new(".")),
        Some("seal") => maslow::seal::run(std::path::Path::new(".")),
        Some("seal-read") => maslow::seal::read(std::path::Path::new(".")),
        Some("seal-reload") => maslow::seal::reload(std::path::Path::new(".")),
        Some("ablate") => maslow::ablate::run(std::path::Path::new(".")),
        Some("ablate-read") => maslow::ablate::read(std::path::Path::new(".")),
        Some("ablate-reload") => maslow::ablate::reload(std::path::Path::new(".")),
        Some("factor") => maslow::factor::run(std::path::Path::new(".")),
        Some("factor-read") => maslow::factor::read(std::path::Path::new(".")),
        Some("factor-reload") => maslow::factor::reload(std::path::Path::new(".")),
        Some("paired") => maslow::paired::run(std::path::Path::new(".")),
        Some("paired-read") => maslow::paired::read(std::path::Path::new(".")),
        Some("paired-reload") => maslow::paired::reload(std::path::Path::new(".")),
        Some("even") => maslow::even::run(std::path::Path::new(".")),
        Some("even-read") => maslow::even::read(std::path::Path::new(".")),
        Some("even-reload") => maslow::even::reload(std::path::Path::new(".")),
        Some("cross") => maslow::cross::run(std::path::Path::new(".")),
        Some("cross-read") => maslow::cross::read(std::path::Path::new(".")),
        Some("cross-reload") => maslow::cross::reload(std::path::Path::new(".")),
        Some("budget") => maslow::budget::run(std::path::Path::new(".")),
        Some("budget-read") => maslow::budget::read(std::path::Path::new(".")),
        Some("budget-reload") => maslow::budget::reload(std::path::Path::new(".")),
        Some("word") => maslow::word::run(std::path::Path::new(".")),
        Some("word-read") => maslow::word::read(std::path::Path::new(".")),
        Some("word-reload") => maslow::word::reload(std::path::Path::new(".")),
        Some("grid") => maslow::grid::run(std::path::Path::new(".")),
        Some("grid-read") => maslow::grid::read(std::path::Path::new(".")),
        Some("grid-reload") => maslow::grid::reload(std::path::Path::new(".")),
        Some("spread") => maslow::spread::run(std::path::Path::new(".")),
        Some("spread-read") => maslow::spread::read(std::path::Path::new(".")),
        Some("spread-reload") => maslow::spread::reload(std::path::Path::new(".")),
        Some("walk") => maslow::walk::run(std::path::Path::new(".")),
        Some("walk-read") => maslow::walk::read(std::path::Path::new(".")),
        Some("walk-reload") => maslow::walk::reload(std::path::Path::new(".")),
        Some("batch") => maslow::batch::run(std::path::Path::new(".")),
        Some("batch-read") => maslow::batch::read(std::path::Path::new(".")),
        Some("batch-reload") => maslow::batch::reload(std::path::Path::new(".")),
        Some("plain") => maslow::plain::run(std::path::Path::new(".")),
        Some("plain-read") => maslow::plain::read(std::path::Path::new(".")),
        Some("plain-reload") => maslow::plain::reload(std::path::Path::new(".")),
        Some("stand") => maslow::stand::run(std::path::Path::new(".")),
        Some("stand-read") => maslow::stand::read(std::path::Path::new(".")),
        Some("stand-reload") => maslow::stand::reload(std::path::Path::new(".")),
        Some("hue") => maslow::hue::run(std::path::Path::new(".")),
        Some("hue-read") => maslow::hue::read(std::path::Path::new(".")),
        Some("hue-reload") => maslow::hue::reload(std::path::Path::new(".")),
        Some("mass") => maslow::mass::run(std::path::Path::new(".")),
        Some("mass-read") => maslow::mass::read(std::path::Path::new(".")),
        Some("mass-reload") => maslow::mass::reload(std::path::Path::new(".")),
        Some("rows") => maslow::rows::run(std::path::Path::new(".")),
        Some("rows-read") => maslow::rows::read(std::path::Path::new(".")),
        Some("rows-reload") => maslow::rows::reload(std::path::Path::new(".")),
        Some("one") => maslow::one::run(std::path::Path::new(".")),
        Some("one-read") => maslow::one::read(std::path::Path::new(".")),
        Some("one-reload") => maslow::one::reload(std::path::Path::new(".")),
        Some("two") => maslow::two::run(std::path::Path::new(".")),
        Some("two-read") => maslow::two::read(std::path::Path::new(".")),
        Some("two-reload") => maslow::two::reload(std::path::Path::new(".")),
        Some("three") => maslow::three::run(std::path::Path::new(".")),
        Some("three-read") => maslow::three::read(std::path::Path::new(".")),
        Some("three-reload") => maslow::three::reload(std::path::Path::new(".")),
        Some("corroborate") => maslow::corroborate::run(std::path::Path::new(".")),
        Some("corroborate-read") => maslow::corroborate::read(std::path::Path::new(".")),
        Some("corroborate-reload") => maslow::corroborate::reload(std::path::Path::new(".")),
        Some("eight") => maslow::eight::run(std::path::Path::new(".")),
        Some("eight-read") => maslow::eight::read(std::path::Path::new(".")),
        Some("eight-reload") => maslow::eight::reload(std::path::Path::new(".")),
        Some("over") => maslow::over::run(std::path::Path::new(".")),
        Some("over-read") => maslow::over::read(std::path::Path::new(".")),
        Some("over-reload") => maslow::over::reload(std::path::Path::new(".")),
        Some("retain") => maslow::retain::run(std::path::Path::new(".")),
        Some("retain-read") => maslow::retain::read(std::path::Path::new(".")),
        Some("retain-reload") => maslow::retain::reload(std::path::Path::new(".")),
        Some("inservice") => maslow::inservice::run(std::path::Path::new(".")),
        Some("inservice-read") => maslow::inservice::read(std::path::Path::new(".")),
        Some("inservice-reload") => maslow::inservice::reload(std::path::Path::new(".")),
        Some("close4") => maslow::close4::run(std::path::Path::new(".")),
        Some("close4-read") => maslow::close4::read(std::path::Path::new(".")),
        Some("close4-reload") => maslow::close4::reload(std::path::Path::new(".")),
        Some("areas") => maslow::areas::run(std::path::Path::new(".")),
        Some("areas-read") => maslow::areas::read(std::path::Path::new(".")),
        Some("areas-reload") => maslow::areas::reload(std::path::Path::new(".")),
        Some("joint") => maslow::joint::run(std::path::Path::new(".")),
        Some("joint-read") => maslow::joint::read(std::path::Path::new(".")),
        Some("joint-reload") => maslow::joint::reload(std::path::Path::new(".")),
        Some("unified") => maslow::unified::run(std::path::Path::new(".")),
        Some("unified-read") => maslow::unified::read(std::path::Path::new(".")),
        Some("unified-reload") => maslow::unified::reload(std::path::Path::new(".")),
        Some("cascade") => maslow::cascade::run(std::path::Path::new(".")),
        Some("cascade-read") => maslow::cascade::read(std::path::Path::new(".")),
        Some("cascade-reload") => maslow::cascade::reload(std::path::Path::new(".")),
        Some("withhold") => maslow::withhold::run(std::path::Path::new(".")),
        Some("withhold-read") => maslow::withhold::read(std::path::Path::new(".")),
        Some("withhold-reload") => maslow::withhold::reload(std::path::Path::new(".")),
        Some("front") => maslow::front::run(std::path::Path::new(".")),
        Some("front-read") => maslow::front::read(std::path::Path::new(".")),
        Some("front-reload") => maslow::front::reload(std::path::Path::new(".")),
        Some("broad") => maslow::broad::run(std::path::Path::new(".")),
        Some("broad-read") => maslow::broad::read(std::path::Path::new(".")),
        Some("broad-reload") => maslow::broad::reload(std::path::Path::new(".")),
        Some("mask") => maslow::mask::run(std::path::Path::new(".")),
        Some("mask-read") => maslow::mask::read(std::path::Path::new(".")),
        Some("mask-reload") => maslow::mask::reload(std::path::Path::new(".")),
        Some("trim") => maslow::trim::run(std::path::Path::new(".")),
        Some("trim-read") => maslow::trim::read(std::path::Path::new(".")),
        Some("trim-reload") => maslow::trim::reload(std::path::Path::new(".")),
        Some("alias") => maslow::alias::run(std::path::Path::new(".")),
        Some("alias-read") => maslow::alias::read(std::path::Path::new(".")),
        Some("alias-reload") => maslow::alias::reload(std::path::Path::new(".")),
        Some("lift") => maslow::lift::run(std::path::Path::new(".")),
        Some("lift-read") => maslow::lift::read(std::path::Path::new(".")),
        Some("lift-reload") => maslow::lift::reload(std::path::Path::new(".")),
        Some("pin") => maslow::pin::run(std::path::Path::new(".")),
        Some("pin-read") => maslow::pin::read(std::path::Path::new(".")),
        Some("pin-reload") => maslow::pin::reload(std::path::Path::new(".")),
        Some("settle") => maslow::settle::run(std::path::Path::new(".")),
        Some("settle-read") => maslow::settle::read(std::path::Path::new(".")),
        Some("settle-reload") => maslow::settle::reload(std::path::Path::new(".")),
        Some("brace") => maslow::brace::run(std::path::Path::new(".")),
        Some("brace-read") => maslow::brace::read(std::path::Path::new(".")),
        Some("brace-reload") => maslow::brace::reload(std::path::Path::new(".")),
        Some("prime") => maslow::prime::run(std::path::Path::new(".")),
        Some("prime-read") => maslow::prime::read(std::path::Path::new(".")),
        Some("prime-reload") => maslow::prime::reload(std::path::Path::new(".")),
        Some("climb") => maslow::climb::run(std::path::Path::new(".")),
        Some("climb-read") => maslow::climb::read(std::path::Path::new(".")),
        Some("climb-reload") => maslow::climb::reload(std::path::Path::new(".")),
        Some("aside") => maslow::aside::run(std::path::Path::new(".")),
        Some("aside-read") => maslow::aside::read(std::path::Path::new(".")),
        Some("aside-reload") => maslow::aside::reload(std::path::Path::new(".")),
        Some("forms") => maslow::forms::run(std::path::Path::new(".")),
        Some("forms-read") => maslow::forms::read(std::path::Path::new(".")),
        Some("forms-reload") => maslow::forms::reload(std::path::Path::new(".")),
        Some("base") => maslow::base::run(std::path::Path::new(".")),
        Some("base-read") => maslow::base::read(std::path::Path::new(".")),
        Some("base-reload") => maslow::base::reload(std::path::Path::new(".")),
        Some("wide") => maslow::wide::run(std::path::Path::new(".")),
        Some("wide-read") => maslow::wide::read(std::path::Path::new(".")),
        Some("wide-reload") => maslow::wide::reload(std::path::Path::new(".")),
        Some("gram") => maslow::gram::run(std::path::Path::new(".")),
        Some("gram-read") => maslow::gram::read(std::path::Path::new(".")),
        Some("gram-reload") => maslow::gram::reload(std::path::Path::new(".")),
        Some("crisp") => maslow::crisp::run(std::path::Path::new(".")),
        Some("crisp-read") => maslow::crisp::read(std::path::Path::new(".")),
        Some("crisp-reload") => maslow::crisp::reload(std::path::Path::new(".")),
        Some("stay") => maslow::stay::run(std::path::Path::new(".")),
        Some("stay-read") => maslow::stay::read(std::path::Path::new(".")),
        Some("stay-reload") => maslow::stay::reload(std::path::Path::new(".")),
        Some("part") => maslow::part::run(std::path::Path::new(".")),
        Some("part-read") => maslow::part::read(std::path::Path::new(".")),
        Some("part-reload") => maslow::part::reload(std::path::Path::new(".")),
        Some("skip") => maslow::skip::run(std::path::Path::new(".")),
        Some("skip-read") => maslow::skip::read(std::path::Path::new(".")),
        Some("skip-reload") => maslow::skip::reload(std::path::Path::new(".")),
        Some("noun") => maslow::noun::run(std::path::Path::new(".")),
        Some("noun-read") => maslow::noun::read(std::path::Path::new(".")),
        Some("noun-reload") => maslow::noun::reload(std::path::Path::new(".")),
        Some("frame") => maslow::frame::run(std::path::Path::new(".")),
        Some("frame-read") => maslow::frame::read(std::path::Path::new(".")),
        Some("frame-reload") => maslow::frame::reload(std::path::Path::new(".")),
        Some("keep") => maslow::keep::run(std::path::Path::new(".")),
        Some("keep-read") => maslow::keep::read(std::path::Path::new(".")),
        Some("keep-reload") => maslow::keep::reload(std::path::Path::new(".")),
        Some("second") => maslow::second::run(std::path::Path::new(".")),
        Some("second-read") => maslow::second::read(std::path::Path::new(".")),
        Some("second-reload") => maslow::second::reload(std::path::Path::new(".")),
        Some("none") => maslow::none::run(std::path::Path::new(".")),
        Some("none-read") => maslow::none::read(std::path::Path::new(".")),
        Some("none-reload") => maslow::none::reload(std::path::Path::new(".")),
        Some("firm") => maslow::firm::run(std::path::Path::new(".")),
        Some("firm-read") => maslow::firm::read(std::path::Path::new(".")),
        Some("firm-reload") => maslow::firm::reload(std::path::Path::new(".")),
        Some("sign") => maslow::sign::run(std::path::Path::new(".")),
        Some("sign-read") => maslow::sign::read(std::path::Path::new(".")),
        Some("sign-reload") => maslow::sign::reload(std::path::Path::new(".")),
        Some("half") => maslow::half::run(std::path::Path::new(".")),
        Some("half-read") => maslow::half::read(std::path::Path::new(".")),
        Some("half-reload") => maslow::half::reload(std::path::Path::new(".")),
        Some("modes") => maslow::modes::run(std::path::Path::new(".")),
        Some("quad") => maslow::quad::run(std::path::Path::new(".")),
        Some("quad-read") => maslow::quad::read(std::path::Path::new(".")),
        Some("quad-reload") => maslow::quad::reload(std::path::Path::new(".")),
        Some("pick") => maslow::pick::run(std::path::Path::new(".")),
        Some("pick-read") => maslow::pick::read(std::path::Path::new(".")),
        Some("pick-reload") => maslow::pick::reload(std::path::Path::new(".")),
        Some("band") => maslow::band::run(std::path::Path::new(".")),
        Some("mark") => maslow::mark::run(std::path::Path::new(".")),
        Some("audit") => maslow::audit::run(std::path::Path::new(".")),
        Some("raw") => maslow::raw::run(std::path::Path::new(".")),
        Some("miss") => maslow::miss::run(std::path::Path::new(".")),
        Some("clip") => maslow::clip::run(std::path::Path::new(".")),
        Some("absent") => maslow::absent::run(std::path::Path::new(".")),
        Some("hide") => maslow::hide::run(std::path::Path::new(".")),
        Some("aim") => maslow::aim::run(std::path::Path::new(".")),
        Some("size") => maslow::size::run(std::path::Path::new(".")),
        Some("move") => maslow::move_check::run(std::path::Path::new(".")),
        Some("seeds") => maslow::seeds::run(std::path::Path::new(".")),
        Some("suite") => maslow::suite::run(std::path::Path::new(".")),
        Some("once") => maslow::once::run(std::path::Path::new(".")),
        Some("rest") => maslow::rest::run(std::path::Path::new(".")),
        Some("same") => maslow::same::run(std::path::Path::new(".")),
        Some("phase1") => maslow::phase1::run(std::path::Path::new(".")),
        Some("term") => maslow::term::run(std::path::Path::new(".")),
        Some("minus") => maslow::minus::run(std::path::Path::new(".")),
        Some("ray") => maslow::ray::run(std::path::Path::new(".")),
        Some("evidence") => maslow::evidence::run(std::path::Path::new(".")),
        Some("origin") => maslow::origin::run(std::path::Path::new(".")),
        Some("admit") => maslow::admit::run(std::path::Path::new(".")),
        Some("panel") => maslow::panel::run(std::path::Path::new(".")),
        Some("census") => maslow::census::run(std::path::Path::new(".")),
        Some("agree") => maslow::agree::run(std::path::Path::new(".")),
        Some("remain") => maslow::remain::run(std::path::Path::new(".")),
        Some("why") => maslow::why::run(std::path::Path::new(".")),
        Some("pieces") => maslow::pieces::run(std::path::Path::new(".")),
        Some("both") => maslow::both::run(std::path::Path::new(".")),
        Some("beside") => maslow::beside::run(std::path::Path::new(".")),
        Some("phase2") => maslow::phase2::run(std::path::Path::new(".")),
        Some("outer") => maslow::outer::run(std::path::Path::new(".")),
        Some("curb") => maslow::curb::run(std::path::Path::new(".")),
        Some("delta") => maslow::delta::run(std::path::Path::new(".")),
        Some("correct") => maslow::correct::run(std::path::Path::new(".")),
        Some("spare") => maslow::spare::run(std::path::Path::new(".")),
        Some("narrow") => maslow::narrow::run(std::path::Path::new(".")),
        Some("other") => maslow::other::run(std::path::Path::new(".")),
        Some("group") => maslow::group::run(std::path::Path::new(".")),
        Some("each") => maslow::each::run(std::path::Path::new(".")),
        Some("trial") => maslow::trial::run(std::path::Path::new(".")),
        Some("defeat") => maslow::defeat::run(std::path::Path::new(".")),
        Some("accrue") => maslow::accrue::run(std::path::Path::new(".")),
        Some("raise") => maslow::raise::run(std::path::Path::new(".")),
        Some("held") => maslow::held::run(std::path::Path::new(".")),
        Some("least") => maslow::least::run(std::path::Path::new(".")),
        Some("refine") => maslow::refine::run(std::path::Path::new(".")),
        Some("steer") => maslow::steer::run(std::path::Path::new(".")),
        Some("field") => maslow::field::run(std::path::Path::new(".")),
        Some("calm") => maslow::calm::run(std::path::Path::new(".")),
        Some("cover") => maslow::cover::run(std::path::Path::new(".")),
        Some("reach") => maslow::reach::run(std::path::Path::new(".")),
        Some("flip") => maslow::flip::run(std::path::Path::new(".")),
        Some("unseen") => maslow::unseen::run(std::path::Path::new(".")),
        Some("corpus") => maslow::corpus::run(std::path::Path::new(".")),
        Some("halt") => maslow::halt::run(std::path::Path::new(".")),
        Some("locus") => maslow::locus::run(std::path::Path::new(".")),
        Some("sole") => maslow::sole::run(std::path::Path::new(".")),
        Some("prefer") => maslow::prefer::run(std::path::Path::new(".")),
        Some("scene") => maslow::scene::run(std::path::Path::new(".")),
        Some("omit") => maslow::omit::run(std::path::Path::new(".")),
        Some("span") => maslow::span::run(std::path::Path::new(".")),
        Some("grow") => maslow::grow::run(std::path::Path::new(".")),
        Some("place") => maslow::place::run(std::path::Path::new(".")),
        Some("place-read") => maslow::place::read(std::path::Path::new(".")),
        Some("place-reload") => maslow::place::reload(std::path::Path::new(".")),
        Some("arms") => maslow::arms::run(std::path::Path::new(".")),
        Some("arms-read") => maslow::arms::read(std::path::Path::new(".")),
        Some("arms-reload") => maslow::arms::reload(std::path::Path::new(".")),
        Some("gap") => maslow::gap::run(std::path::Path::new(".")),
        Some("gap-read") => maslow::gap::read(std::path::Path::new(".")),
        Some("gap-reload") => maslow::gap::reload(std::path::Path::new(".")),
        Some("norm") => maslow::norm::run(std::path::Path::new(".")),
        Some("norm-read") => maslow::norm::read(std::path::Path::new(".")),
        Some("norm-reload") => maslow::norm::reload(std::path::Path::new(".")),
        Some("edge") => maslow::edge::run(std::path::Path::new(".")),
        Some("edge-read") => maslow::edge::read(std::path::Path::new(".")),
        Some("edge-reload") => maslow::edge::reload(std::path::Path::new(".")),
        Some("rank") => maslow::rank::run(std::path::Path::new(".")),
        Some("rank-read") => maslow::rank::read(std::path::Path::new(".")),
        Some("rank-reload") => maslow::rank::reload(std::path::Path::new(".")),
        Some("keys") => maslow::keys::run(std::path::Path::new(".")),
        Some("keys-read") => maslow::keys::read(std::path::Path::new(".")),
        Some("keys-reload") => maslow::keys::reload(std::path::Path::new(".")),
        Some("query") => maslow::query::run(std::path::Path::new(".")),
        Some("query-read") => maslow::query::read(std::path::Path::new(".")),
        Some("query-reload") => maslow::query::reload(std::path::Path::new(".")),
        Some("embed") => maslow::embed::run(std::path::Path::new(".")),
        Some("embed-read") => maslow::embed::read(std::path::Path::new(".")),
        Some("embed-reload") => maslow::embed::reload(std::path::Path::new(".")),
        Some("offset") => maslow::offset::run(std::path::Path::new(".")),
        Some("offset-read") => maslow::offset::read(std::path::Path::new(".")),
        Some("offset-reload") => maslow::offset::reload(std::path::Path::new(".")),
        Some("out") => maslow::out::run(std::path::Path::new(".")),
        Some("out-read") => maslow::out::read(std::path::Path::new(".")),
        Some("out-reload") => maslow::out::reload(std::path::Path::new(".")),
        Some("trace") => maslow::trace::run(std::path::Path::new(".")),
        Some("trace-read") => maslow::trace::read(std::path::Path::new(".")),
        Some("trace-reload") => maslow::trace::reload(std::path::Path::new(".")),
        Some("block") => maslow::block::run(std::path::Path::new(".")),
        Some("block-read") => maslow::block::read(std::path::Path::new(".")),
        Some("block-reload") => maslow::block::reload(std::path::Path::new(".")),
        Some("gray") => maslow::gray::run(std::path::Path::new(".")),
        Some("gray-read") => maslow::gray::read(std::path::Path::new(".")),
        Some("gray-reload") => maslow::gray::reload(std::path::Path::new(".")),
        Some("margin") => maslow::margin::run(std::path::Path::new(".")),
        Some("margin-read") => maslow::margin::read(std::path::Path::new(".")),
        Some("margin-reload") => maslow::margin::reload(std::path::Path::new(".")),
        Some("align") => maslow::align::run(std::path::Path::new(".")),
        Some("align-read") => maslow::align::read(std::path::Path::new(".")),
        Some("align-reload") => maslow::align::reload(std::path::Path::new(".")),
        Some("peak") => maslow::peak::run(std::path::Path::new(".")),
        Some("peak-read") => maslow::peak::read(std::path::Path::new(".")),
        Some("peak-reload") => maslow::peak::reload(std::path::Path::new(".")),
        Some("within") => maslow::within::run(std::path::Path::new(".")),
        Some("within-read") => maslow::within::read(std::path::Path::new(".")),
        Some("within-reload") => maslow::within::reload(std::path::Path::new(".")),
        Some("scarcity") => maslow::scarcity::run(std::path::Path::new(".")),
        Some("session") => maslow::session::run(std::path::Path::new(".")),
        Some("acquire") => maslow::acquire::run(std::path::Path::new(".")),
        Some("acquire-reload") => maslow::acquire::reload(std::path::Path::new(".")),
        Some("above") => maslow::above::run(std::path::Path::new(".")),
        Some("above-read") => maslow::above::read(std::path::Path::new(".")),
        Some("above-reload") => maslow::above::reload(std::path::Path::new(".")),
        Some("kept") => maslow::kept::run(std::path::Path::new(".")),
        Some("kept-read") => maslow::kept::read(std::path::Path::new(".")),
        Some("kept-reload") => maslow::kept::reload(std::path::Path::new(".")),
        Some("acquire-cases") => maslow::acquire::cases(std::path::Path::new(".")),
        Some("acquire-life") => maslow::acquire::life(std::path::Path::new(".")),
        Some("scale") => maslow::scale::run(std::path::Path::new(".")),
        Some("scale-read") => maslow::scale::read(std::path::Path::new(".")),
        Some("scale-reload") => maslow::scale::reload(std::path::Path::new(".")),
        Some("diverse") => maslow::diverse::run(std::path::Path::new(".")),
        Some("diverse-read") => maslow::diverse::read(std::path::Path::new(".")),
        Some("diverse-reload") => maslow::diverse::reload(std::path::Path::new(".")),
        Some("hops") => maslow::hops::run(std::path::Path::new(".")),
        Some("hops-read") => maslow::hops::read(std::path::Path::new(".")),
        Some("hops-reload") => maslow::hops::reload(std::path::Path::new(".")),
        Some("route") => maslow::route::run(std::path::Path::new(".")),
        Some("route-read") => maslow::route::read(std::path::Path::new(".")),
        Some("route-reload") => maslow::route::reload(std::path::Path::new(".")),
        Some("fieldscore") => maslow::fieldscore::run(std::path::Path::new(".")),
        Some("fieldscore-read") => maslow::fieldscore::read(std::path::Path::new(".")),
        Some("fieldscore-reload") => maslow::fieldscore::reload(std::path::Path::new(".")),
        Some("exposure") => maslow::ladder::run_exposure(std::path::Path::new(".")),
        Some("window") => maslow::ladder::run_window(std::path::Path::new(".")),
        Some("capacity") => maslow::ladder::run_capacity(std::path::Path::new(".")),
        Some("polarity") => maslow::ladder::run_polarity(std::path::Path::new(".")),
        Some("replay") => maslow::ladder::run_replay(std::path::Path::new(".")),
        Some("cue") => maslow::ladder::run_cue(std::path::Path::new(".")),
        Some("cumulative") => maslow::ladder::run_cumulative(std::path::Path::new(".")),
        Some("heldout") => maslow::ladder::run_heldout(std::path::Path::new(".")),
        Some("control") => maslow::ladder::run_control(std::path::Path::new(".")),
        Some("positions") => maslow::ladder::run_positions(std::path::Path::new(".")),
        Some("ordinary") => maslow::ladder::run_ordinary(std::path::Path::new(".")),
        Some("opread") => maslow::ladder::run_operation(std::path::Path::new(".")),
        Some("force") => maslow::ladder::run_force(std::path::Path::new(".")),
        Some("isolate") => maslow::ladder::run_isolate(std::path::Path::new(".")),
        Some("temporal") => maslow::ladder::run_temporal(std::path::Path::new(".")),
        Some("ladder-retain") => maslow::ladder::run_retain(std::path::Path::new(".")),
        Some("select") => maslow::ladder::run_select(std::path::Path::new(".")),
        Some("ladder-split") => maslow::ladder::run_split(std::path::Path::new(".")),
        Some("transfer") => maslow::ladder::run_compose(std::path::Path::new(".")),
        Some("attend") => maslow::ladder::run_attend(std::path::Path::new(".")),
        Some("acquire-life-step") => {
            let step = std::env::args().nth(2).unwrap_or_default().parse::<u8>().unwrap_or(0);
            maslow::acquire::life_step(std::path::Path::new("."), step)
        }
        Some("serve") => {
            if let Some(sentence) = std::env::args().nth(2) {
                let line = maslow::compiler::serve_sentence(std::path::Path::new("."), &sentence)?;
                let _ = line;
                Ok(())
            } else {
                maslow::compiler::run_serve(std::path::Path::new("."))
            }
        }
        Some("learn") => {
            let mut args = std::env::args().skip(2);
            let first = args.next();
            let second = args.next();
            match (first.as_deref(), second) {
                (Some("load"), Some(sentence)) => maslow::compiler::run_learn_load_sentence(std::path::Path::new("."), &sentence),
                (Some("load"), None) => maslow::compiler::run_learn_load(std::path::Path::new(".")),
                (Some(sentence), None) => maslow::compiler::run_learn_sentence(std::path::Path::new("."), sentence),
                _ => maslow::compiler::run_learn(std::path::Path::new(".")),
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
            println!("  maslow.exe compiler");
            println!("  maslow.exe typed");
            println!("  maslow.exe converge");
            println!("  maslow.exe generalize");
            println!("  maslow.exe generalize load");
            println!("  maslow.exe compose");
            println!("  maslow.exe compose load");
            println!("  maslow.exe fields");
            println!("  maslow.exe fields load");
            println!("  maslow.exe roles");
            println!("  maslow.exe roles load");
            println!("  maslow.exe assign");
            println!("  maslow.exe bound");
            println!("  maslow.exe bind");
            println!("  maslow.exe polar");
            println!("  maslow.exe head");
            println!("  maslow.exe hybrid");
            println!("  maslow.exe fallback");
            println!("  maslow.exe whole");
            println!("  maslow.exe repeat");
            println!("  maslow.exe need");
            println!("  maslow.exe resolve");
            println!("  maslow.exe habit");
            println!("  maslow.exe stream");
            println!("  maslow.exe pointers");
            println!("  maslow.exe pointers load");
            println!("  maslow.exe lambda");
            println!("  maslow.exe lambda load");
            println!("  maslow.exe words");
            println!("  maslow.exe words load");
            println!("  maslow.exe entity");
            println!("  maslow.exe entity load");
            println!("  maslow.exe local");
            println!("  maslow.exe local load");
            println!("  maslow.exe operation");
            println!("  maslow.exe operation load");
            println!("  maslow.exe request");
            println!("  maslow.exe request load");
            println!("  maslow.exe compile \"day sky is not green\"");
            println!("  maslow.exe recall \"color of day sky\"");
            println!("  maslow.exe surfaces");
            println!("  maslow.exe acts");
            println!("  maslow.exe join");
            println!("  maslow.exe reader");
            println!("  maslow.exe breadth");
            println!("  maslow.exe localcue");
            println!("  maslow.exe contrast");
            println!("  maslow.exe questions");
            println!("  maslow.exe shift");
            println!("  maslow.exe foundation");
            println!("  maslow.exe scarcity");
            println!("  maslow.exe session");
            println!("  maslow.exe acquire");
            println!("  maslow.exe acquire-reload");
            println!("  maslow.exe acquire-cases");
            println!("  maslow.exe acquire-life");
            println!("  maslow.exe scale");
            println!("  maslow.exe serve");
            println!("  maslow.exe learn");
            println!("  maslow.exe learn \"coal appears black by sunset\"");
            println!("  maslow.exe learn load");
            println!("  maslow.exe learn load \"what sunset coal\"");
            println!("  maslow.exe serve \"coal holds black night\"");
            println!("  maslow.exe verify");
            println!("  maslow.exe verify load");
            println!("  maslow.exe verify invalidate sun|clear_day");
            println!("  maslow.exe batch");
            println!("  maslow.exe plain");
            println!("  maslow.exe stand");
            println!("  maslow.exe hue");
            println!("  maslow.exe mass");
            println!("  maslow.exe rows");
            println!("  cargo test --release -- --test-threads=1");
            Ok(())
        }
    }
}
