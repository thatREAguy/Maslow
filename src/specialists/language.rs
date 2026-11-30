    pub fn train_with_strategy_report(&mut self, strategy: LrStrategy) -> Result<(f64, f64, f64)> {
        println!("\n=== Strategy {:?} ===", strategy);
        let train_corpus = "Water is frozen. The dog chased the cat. The cat chased the dog. Science is fun for children. Soccer is exciting. Softball is great. Maslow learns language from real text. Evelyn likes science. Nora likes soccer. Reagan likes softball. The library has many books. The doctor helps people. The lawyer studies the law. Modular design is important for systems.";
        let (losses, epoch_avgs) = self.model.train_with_strategy(train_corpus, 8, 120, strategy)?;
        let initial = losses.first().copied().unwrap_or(0.0);
        let final_loss = losses.last().copied().unwrap_or(0.0);
        if losses.len() >= 2 {
            println!("Final: first={:.4}, last={:.4}, steps={}", initial, final_loss, losses.len());
        }
        println!("Epoch averages: {:?}", epoch_avgs.iter().map(|l| format!("{:.3}", l)).collect::<Vec<_>>());

        let held_out = "The sky is blue";
        let mut correct = 0;
        let mut total = 0;
        for i in 1..held_out.len() {
            let prefix = &held_out[..i];
            let predicted = self.model.predict_next_byte_greedy(prefix.as_bytes())?;
            let actual = held_out.as_bytes()[i];
            if predicted == actual { correct += 1; }
            total += 1;
        }
        let accuracy = if total == 0 { 0.0 } else { correct as f64 / total as f64 };
        println!("Held-out greedy accuracy on '{}': {}/{} = {:.1}%", held_out, correct, total, 100.0 * accuracy);

        let generated = self.model.generate_bytes("The sky is", 20, 0.7)?;
        println!("Generation: {}", generated);

        Ok((initial, final_loss, accuracy))
    }
