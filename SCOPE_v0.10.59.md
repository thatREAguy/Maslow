# Maslow v0.10.59 — Operation warm

**Status:** measured on the training machine. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`warm` does not widen the feed-forward net. The later figure of 103,259 parameters is an inner width of 512, and it is not this command. The 0/8 sentence score is not evidence that capacity is the missing piece.

The lesson is the existing 35 training sentences, with the operation cue on `is` and `not`. The eight evaluation sentences are refused if they appear in that lesson. The lesson runs 40 steps into a side file. The leading checkpoint is not written.

Each sentence is then scored twice from the same forward. The sum decoder totals attention across a word's bytes. The mean decoder divides by the number of bytes. Relation is still empty unless the chosen operation word is `is` or `not`. Entity, context, relation, outcome, the full sentence, and the operation word are counted separately, for the locked file and for the side file.

A higher field count is not an admission. The side file is not the reader.

## Training machine

Forty steps. Overlap 0. Side file 70,235. Leading bytes unchanged.

| Decoder | Entity | Context | Relation | Outcome | Full | Operation |
|---|---|---|---|---|---|---|
| Locked sum | 1/8 | 5/8 | 0/8 | 1/8 | 0/8 | 0/8 |
| Locked mean | 1/8 | 4/8 | 3/8 | 1/8 | 0/8 | 3/8 |
| Warm sum | 1/8 | 4/8 | 0/8 | 0/8 | 0/8 | 0/8 |
| Warm mean | 1/8 | 3/8 | 6/8 | 0/8 | 0/8 | 6/8 |

The locked sum repeats the v0.10.58 pointer. Dividing by word length, with no new step, raised relation from 0/8 to 3/8 and lowered context from 5/8 to 4/8. The byte sum still scores relation 0/8 after the warm. The mean does not.

Warm mean operations were `is is is is is is dusk is`. Six hits are the word `is`. Seven of the eight sentences are assertions, so always predicting `is` scores 7/8 on relation. The warm mean was 6/8, below that line. `slate is not open at market` was read as `is`, not `not`. `hot basalt at dusk` has no copula, and the pointer stayed on `dusk`. Outcome fell from 1/8 to 0/8. Context fell from 5/8 to 3/8 under the mean. No full sentence matched. This is not polarity, and it is not a reason to widen the feed-forward net on that set alone. Nothing is promoted.

## Sandbox boundary

The sandbox file was an untrained local checkpoint. Forty steps did not change its size. Mean relation moved from 0/8 to 2/8 on that file. Those counts are not the trained reader's counts.
