# Maslow v0.3 Scope — Usable True Model + Native Learning

**Status:** Draft for lock

## Objective
Turn the custom transformer into a coherent, usable specialist and prove it can acquire knowledge through training. Still no external weights. Gate and brains remain unchanged.

## In Scope
- Improve the language TinyTransformer:
  - Proper multi-head attention (reshape to heads)
  - Simple positional encoding or learned positional embeddings
  - Better weight initialization (not pure zeros)
  - Cleaner forward that returns usable logits
- Apply the identical built-from-scratch pattern to the planning specialist (or share the transformer block)
- Native learning proof (small next-token prediction experiment):
  - Training loop with loss function and backpropagation
  - Demonstrate that training loss decreases
  - Weight persistence: save and reload weights
  - Generalization: evaluate predictions on previously unseen sequences
- Construction remains exclusive to the MaslowGate under residual budget
- Update harness to show meaningful output from both specialists and a learning demo
- Clean cargo build --release + cargo run
- Tag: v0.3.0-native-learning

## Out of Scope
- Full pretraining on large datasets
- Loading any external checkpoints or pre-trained weights
- New domain brains beyond Librarian, Doctor, Lawyer
- Serving / API layer
- Persistent extreme-outcome memory store beyond in-memory

## Success Criteria
- Both language and planning specialists execute real Candle forward passes we own
- Attention is multi-head
- A small next-token prediction run shows decreasing training loss
- Weights can be saved, reloaded, and produce consistent results
- Model generalizes to at least one unseen sequence
- Residual budget and brain switching still work exactly as in v0.2
- Clean release build and harness on the IdeaPad

## Sequenced Steps
1. Lock this scope
2. Refine TinyTransformer (multi-head + positional + init)
3. Mirror pattern on planning specialist
4. Implement minimal training loop + loss for next-token prediction
5. Add save/load for weights
6. Demonstrate loss decrease + generalization
7. Update harness
8. Verify clean build and tag v0.3.0-native-learning
