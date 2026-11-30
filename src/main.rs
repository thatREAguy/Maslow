use maslow::gate::MaslowGate;
use maslow::brains::{BrainFramework, LibrarianBrain};
use maslow::specialists::language::LrStrategy;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    println!("=== Maslow v0.5.2 — Persistence Observation ===\n");

    let mut gate = MaslowGate::new(50_000);
    println!("Initial budget: {}", gate.remaining());

    // First activation creates and retains the language specialist
    println!("\n--- First language activation (creates specialist) ---");
    println!("{}", gate.attempt("Summarize modular design", &[3])?);

    // Train the gate-owned specialist
    println!("\n--- Training the gate-owned language specialist ---");
    if let Some(lang) = gate.language_mut() {
        let start = Instant::now();
        lang.train_with_strategy_report(LrStrategy::Constant)?;
        println!("Training completed in {:.1}s", start.elapsed().as_secs_f32());
    }

    // Second activation reuses the same trained specialist
    println!("\n--- Second language activation (reuses trained weights) ---");
    println!("{}", gate.attempt("The sky is blue", &[3])?);

    // Third activation to confirm persistence
    println!("\n--- Third language activation (still same instance) ---");
    println!("{}", gate.attempt("Organize knowledge", &[3])?);

    println!("\n--- Librarian brain (routes through retained specialist) ---");
    let librarian = LibrarianBrain;
    println!("{}", librarian.activate(&mut gate, "Find related concepts")?);

    println!("\n--- Tight budget hierarchy check ---");
    let mut tight = MaslowGate::new(5_000);
    println!("{}", tight.attempt("Heavy task", &[4])?);

    println!("\n=== Persistence observation complete ===");
    Ok(())
}
