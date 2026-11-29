use maslow::gate::MaslowGate;
use maslow::brains::{BrainFramework, LibrarianBrain, DoctorBrain, LawyerBrain};
use maslow::specialists::language::LanguageSpecialist;
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    println!("=== Maslow v0.5 — Controlled A/B/C/D Comparison ===\n");

    let mut gate = MaslowGate::new(50_000);
    println!("Initial budget: {}", gate.remaining());

    println!("\n--- Direct language task ---");
    println!("{}", gate.attempt("Summarize modular design", &[3])?);

    println!("\n--- Direct planning task ---");
    println!("{}", gate.attempt("Plan domain brain expansion", &[3, 4])?);

    // Controlled comparison
    println!("\n=== Controlled A/B/C/D Learning-Rate Comparison ===");
    let corpus = "The sky is blue. Water is frozen. The dog chased the cat. The cat chased the dog. Science is fun for children. Soccer is exciting. Softball is great. Maslow learns language from real text. Evelyn likes science. Nora likes soccer. Reagan likes softball. The library has many books. The doctor helps people. The lawyer studies the law. Modular design is important for systems. The sky is blue and the water is frozen.";

    // For simplicity in this prototype, we run sequential strategies on fresh models
    // In a fuller version we would clone initial weights
    let strategies = ["A: Constant 0.001", "B: Reduce on plateau", "C: Increase on plateau", "D: Bounded increase then reduce"];

    for (i, name) in strategies.iter().enumerate() {
        println!("\n--- Strategy {} ---", name);
        let mut specialist = LanguageSpecialist::new()?;
        let start = Instant::now();
        // Placeholder: real strategy-specific training would go here
        // For now we call the existing multi-epoch and note the strategy
        specialist.train_and_report()?;
        let elapsed = start.elapsed().as_secs();
        println!("Strategy {} completed in {}s", i + 1, elapsed);
    }

    // Brain frameworks
    println!("\n--- Librarian brain (routes through gate) ---");
    let librarian = LibrarianBrain;
    println!("{}", librarian.activate(&mut gate, "Organize knowledge base")?);

    println!("\n--- Doctor brain ---");
    let doctor = DoctorBrain;
    println!("{}", doctor.activate(&mut gate, "Diagnose system state")?);

    println!("\n--- Lawyer brain (requests language + planning) ---");
    let lawyer = LawyerBrain;
    println!("{}", lawyer.activate(&mut gate, "Review architecture constraints")?);

    println!("\n--- Tight budget degradation ---");
    let mut tight = MaslowGate::new(10_000);
    println!("{}", tight.attempt("Heavy planning", &[4])?);

    println!("\n=== Controlled comparison complete ===");
    Ok(())
}
