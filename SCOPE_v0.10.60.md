# Maslow v0.10.60 — Balanced width

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

The v0.10.59 relation score of 6/8 was below a constant `is`, which would have scored 7/8 on that set. This command does not treat that score as polarity.

`balance` uses one lesson: 8 assertions and 8 negations. The words in the held-out file do not appear in the lesson. The lesson does not include the old 35 sentences. The closed-class head is not trained, because these words are not its labels.

The baseline continues the locked reader at 70,235 parameters. The expanded candidate copies those weights into a feed-forward width of 512, which is 103,259 parameters, and trains on the same lesson. The contracted candidate starts again from the locked reader and matches the expanded pointer. It does not receive the span labels.

The held-out polarity set is 4 assertions and 4 negations. Always predicting `is` scores 4/8 on relation and 0/4 on negation. Two sentences have no copula and are counted apart. The mean decoder is the reported field score. The byte-sum negation count is printed beside it. A higher count is not an admission. The wider file is not the reader. Thirty-two steps is the bound of this comparison, not a finished training run.

## Sandbox boundary

The sandbox file was an untrained local checkpoint. Its field counts are not the trained reader's counts.
