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

    println!("\n=== Controlled A/B/C/D Learning-Rate Comparison ===");

    let strategies = [
        ("A: Constant 0.001", "constant"),
        ("B: Reduce on plateau", "reduce"),
        ("C: Increase on plateau", "increase"),
        ("D: Bounded increase then reduce", "bounded"),
    ];

    for (name, strategy) in strategies.iter() {
        println!("\n--- Strategy {} ---", name);
        let mut specialist = LanguageSpecialist::new()?;
        let start = Instant::now();
        specialist.train_with_strategy(strategy)?;
        let elapsed = start.elapsed().as_secs();
        println!("Strategy completed in {}s", elapsed);
    }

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
