# Maslow v0.10.210 — Hide

**Status:** ran on the training machine. That log is the record. This command did not train. The reader was not changed. No checkpoint was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Seed 211, step 2000, 124,381 parameters. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held after the run.

These counts are the context string only. They are not the four-field tuple.

| Rule | Context matches |
|---|---|
| Mean against the slot | 44 of 70 |
| Sum against the slot | 45 of 70 |
| Mean after hiding the entity string | 52 of 70 |

The sum changes one row. `the fjeld tapir looks pale`: `fjeld` sums to 0.5571 and the slot is 0.4415, so the sum selects `fjeld`. The mean does not. `tahr is gray at cay` was not printed. Mean, sum, and the mask all leave that context empty. `cay` does not beat the slot.

Hiding the entity string is a programmed rule. It matches nine contexts the mean missed, and it breaks one the mean had right.

| Sentence | Mean | After the hide | Gold context |
|---|---|---|---|
| `tenrec is pale` | tenrec | empty | empty |
| `tenrec is pale at sike` | tenrec | sike, sum 0.0029 | sike |
| `numbat is gray` | numbat | empty | empty |
| `numbat is gray at rinn` | numbat | rinn, sum 0.2904 | rinn |
| `quokka is not white` | quokka | empty | empty |
| `quokka is not white at carr` | quokka | carr, sum 0.0004 | carr |
| `quoll is not blue at jebel` | quoll | jebel, sum 0.0016 | jebel |
| `quagga is gray` | quagga | empty | empty |
| `karst makes the paca green` | paca | karst, sum 0.0235 | karst |
| `the night sky appears dark` | night | appears | night |

The break is the whole context mass. `night` sums to 1.0000, and it is also the entity, so hiding it leaves `appears`. `sike`, `carr`, and `jebel` are selected only because their leftover mass is above a slot of 0. `quagga is not blue at karst` hides `quagga` and selects `blue`, not `karst`.

A protocol PASS is not a score. A hidden span is not the reader.

```text
maslow.exe hide
```
