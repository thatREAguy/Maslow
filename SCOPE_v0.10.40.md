# Maslow v0.10.40 — Mixed support

**Status:** implemented. The sandbox command passed with the reader closed. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

`sift` does not change the locked heads. It compares three controls on support that mixes a matching context, a competing context, and unrelated observations. The labels still supply the outcome. Five seeds are summed. The reader forwards stay 0. The candidates do compute.

## The split

Training never queries context 2 with label 1, and it never queries context 3. Context 3 still appears inside the support. The unseen pair is context 2 with label 1. The unseen context is context 3, with a query entity that was not a query in training.

## Sandbox

| Control | Seen | Unseen pair | Unseen context |
|---|---|---|---|
| Static map | 1000/1000 | 1000/1000 | 1000/1000 |
| Learned uniform pool | 575/1000 | 0/1000 | 507/1000 |
| Adaptive attention | 998/1000 | 0/1000 | 414/1000 |

On the unseen context, attention put 0.29 of its mass on the relevant items, 0.28 on the competing items, and 0.43 on the unrelated items. It did not select the matching context. It did not beat the pool on every split. The static map did, by reading that context directly. Attention is not necessary for this task.

The candidate has 1,264 parameters. It is not added to the reader. Candidate forwards were 256,000. Nothing is promoted.
