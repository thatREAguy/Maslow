# Maslow v0.10.162 — Decoder-aligned rank

**Status:** ran on the training machine. The protocol held, including reload. The installed file was not trained. Nothing was installed. The count stayed 70,235. Relation misses were 0. Explicit-context regressions were 1. The bare eight were 7 of 8 and 7 of 8 on both copies. Phase 1 is not this command. Step 4 stays open. This is not a 99.4% result. This is not autonomous learning.

The control and the align copy used the `margin` lesson, the same 200 steps, and the same full block. Embeddings stayed frozen. The other role rows stayed frozen. The context row was written. The decoder was not changed. The only change was the rank term. The control kept the existing rank. The align copy ranked the raw-sum winner and the mean winner the way `pick_context` decides, on an empty context and on a present context.

## What the training machine printed

The control reproduced `margin`. The align copy matched those counts and did not beat them.

| Check | Control | Align |
|---|---|---|
| Explicit context | 6 of 7 and 6 of 7 | 6 of 7 and 6 of 7 |
| Affirmative, no place | 4 of 4 and 4 of 4 | 4 of 4 and 4 of 4 |
| Negative, no place | 4 of 5 and 4 of 5 | 4 of 5 and 4 of 5 |
| Reserved | 5 of 8 and 5 of 8 | 5 of 8 and 5 of 8 |
| Fresh | 1 of 8 and 3 of 8 | 1 of 8 and 3 of 8 |
| Bare eight | 7 of 8 and 7 of 8 | 7 of 8 and 7 of 8 |

The lost explicit row is again `tahr is gray at cay`. The bare miss is again `basalt is not black`. On the align copy the word mean is 0.1318 and the absent score is 0.0519. The control had 0.1302 and 0.1111. `civet` stayed peaked. The align absent score is 0.0560 against a word mean of 0.1836. The control absent score was 0.0898.

The four exact unplaced negatives stayed exact on both copies. On the align copy the absent scores are 0.3581 on `silt`, 0.2362 on `lichen`, 0.1700 on `zebu`, and 0.3032 on `oryx`. Each is lower than the control. `quoll` stayed exact, absent 0.5315.

The fresh eight were not in the lesson. One sum line was exact, and three mean lines were exact, on both copies. The exact mean lines are `numbat is gray`, `numbat is gray at rinn`, and `quokka is not white`. `quokka is not white` is the only fresh line that is exact on both poolings. On the align copy its word mean is 0.1043 and its absent score is 0.1884. `tenrec is pale` and `tenrec is pale at sike` came back with an empty relation. `quokka is not white at carr` and `cuscus is not green at kame` put the place in the outcome slot. `cuscus is not green` stayed peaked. Phase 1 was not closed.

```text
maslow.exe align
```
