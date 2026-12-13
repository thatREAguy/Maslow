# Maslow v0.10.207 — Miss

**Status:** ran on the training machine. That log is the record. This command did not train. No row was added. No checkpoint was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Seed 211, step 2000. The span pointer, mean pooling, repair not applied. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held after the run.

| Suite | Span misses | Gold context not a token |
|---|---|---|
| Eight | 0 of 8 | 0 |
| Fresh | 6 of 8 | 0 |
| Prior | 1 of 8 | 0 |
| Reserved | 1 of 8 | 0 |
| Fronted | 0 of 6 | 0 |
| Twenty | 19 of 20 | 11 |
| Untouched | 6 of 12 | 0 |
| All | 33 of 70 | 11 |

The one twenty hit is `grass is not blue during the day`. The gold context `day` is a word in that sentence.

Four other twenty rows are exact except the context string. The pointer said `daylight`. The gold says `day`.

| Sentence | Got | Gold |
|---|---|---|
| `during daylight the sky is blue` | `sky\|daylight\|is\|blue` | `sky\|day\|is\|blue` |
| `the daylight snow is white` | `snow\|daylight\|is\|white` | `snow\|day\|is\|white` |
| `snow is not green during daylight` | `snow\|daylight\|is not\|green` | `snow\|day\|is not\|green` |
| `daylight snow is not green` | `snow\|daylight\|is not\|green` | `snow\|day\|is not\|green` |

The other seven absent-token rows are wrong in more than the context string. `clouds` still does not occur in `overcast`.

The fresh misses are not the eight color-pointer repairs. Six of them copy the entity into the context slot: `tenrec|tenrec`, `numbat|numbat`, `quokka|quokka`, including the bare rows with no `at`. The two fresh hits are `cuscus is not green` and `cuscus is not green at kame`. Prior misses only `tahr is gray at cay`, which dropped `cay`. Reserved misses only `quoll is not blue at jebel`, which copied `quoll`.

Where the verb is `looks`, `covers`, `makes`, or `appears`, the relation slot is often empty. The twenty hit uses `is not`.

A protocol PASS is not a score.

```text
maslow.exe miss
```
