# Maslow v0.10.72 — Five routes

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`slice` locks the five acquisition routes in one pass. The leading checkpoint is not written.

1. The proposal is a pointer slice of the input. The closed-class reading is not stored.
2. One side file pools each word to a single position before the role pointers. No parameter is added.
3. A second side file keeps byte attention and puts three extra units of loss on the token `not`. It is the control, not the reader.
4. Polarity is `is`, `is not`, or `query` only when that token is in the sentence and the operation pointer lands on it. An implicit sentence cannot grow a copula.
5. The lesson spans come from the training file. A rejected proposal is refused as a target. The held-out score is read after training. Two external documents make `n9001 is hot at dawn` consistent without the reader. Restart keeps that evidence and stores no neural fact.

The pool file clears this pass only if, on the same eight explicit sentences, negation is above 1/4, relation is above 4/8, and outcome is above 3/8. Always predicting `is` scores 4/8 on relation. A miss on any of the three keeps `cleared` false. Twenty-four steps is the bound, not a finished training run.

## Sandbox boundary

The sandbox file was an untrained local checkpoint. Its field counts are not the trained reader's counts. The mechanism held there: the proposal stayed a slice, polarity invented nothing, the ledger stored no neural fact, and the reload did not open the reader.
