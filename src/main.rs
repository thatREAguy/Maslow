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

    let train_corpus = "Water is frozen. The dog chased the cat. Science is fun for children. Soccer is exciting. Softball is great. Maslow learns language from real text.";
    let eval_text = "The sky is blue"; // truly held-out

    let strategies = [
        LrStrategy::Constant,
        LrStrategy::Reduce,
        LrStrategy::Increase,
        LrStrategy::Bounded,
    ];

    for strategy in strategies {
        println!("\n--- Strategy {:?} ---", strategy);
        let mut specialist = LanguageSpecialist::new()?;
        let start = Instant::now();
        match specialist.run_strategy(strategy, train_corpus, eval_text) {
            Ok(report) => println!("{}", report),
            Err(e) => println!("Failed: {}", e),
        }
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
