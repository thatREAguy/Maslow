use maslow::gate::MaslowGate;
use maslow::brains::{BrainFramework, LibrarianBrain};
use maslow::specialists::language::{LanguageSpecialist, LrStrategy};
use std::time::Instant;

fn main() -> anyhow::Result<()> {
    println!("=== Maslow v0.5.1 Methodology Corrections ===\n");

    let mut gate = MaslowGate::new(50_000);
    println!("Initial budget: {}", gate.remaining());

    println!("\n--- Language via gate ---");
    println!("{}", gate.attempt("Summarize modular design", &[3])?);

    println!("\n=== Controlled A/B/C/D Comparison (corrected) ===");

    let strategies = [
        LrStrategy::Constant,
        LrStrategy::Reduce,
        LrStrategy::Increase,
        LrStrategy::Hybrid,
    ];

    for strategy in strategies {
        println!("\n--- Strategy {:?} ---", strategy);
        let mut specialist = LanguageSpecialist::new()?;
        let start = Instant::now();
        specialist.train_with_strategy_report(strategy)?;
        println!("Completed in {:.1}s", start.elapsed().as_secs_f32());
    }

    println!("\n--- Librarian brain ---");
    let librarian = LibrarianBrain;
    println!("{}", librarian.activate(&mut gate, "Organize knowledge")?);

    println!("\n--- Tight budget ---");
    let mut tight = MaslowGate::new(5_000);
    println!("{}", tight.attempt("Heavy task", &[4])?);

    println!("\n=== v0.5.1 comparison complete ===");
    Ok(())
}
