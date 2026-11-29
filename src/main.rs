use maslow::gate::MaslowGate;

fn main() -> anyhow::Result<()> {
    let mut gate = MaslowGate::new(50_000);
    let result = gate.attempt("Summarize the modular architecture", &[1, 3])?;
    println!("{}", result);
    Ok(())
}
