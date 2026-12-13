# Maslow v0.10.209 — Absent

**Status:** ran on the training machine. That log is the record. This command did not train. No class was added. No checkpoint was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Seed 211, step 2000, 124,381 parameters. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held after the run.

The slot index was inside the context row on all 70 sentences. A bare row, `bracken is blue`, put a gradient on `none` and on `presence.weight`. `point_none` still does not read the presence head.

| Class | Count | Meaning |
|---|---|---|
| True absent | 17 | Gold context empty, and the slot won |
| Failed abstain | 4 | Gold context empty, and a word won |
| Extracted | 27 | The chosen word is the gold context |
| Missed word | 18 | Some other word beat the slot |
| False absent | 4 | A non-empty gold lost to the slot |
| Sum and mean disagree | 1 | |

The four failed abstains put almost all of the context mass on the entity. The slot is eligible and near zero.

| Sentence | Slot | Entity on context |
|---|---|---|
| `tenrec is pale` | 0.0028 | tenrec 0.1662, sum 0.9972 |
| `numbat is gray` | 0.0001 | numbat 0.1662, sum 0.9974 |
| `quokka is not white` | 0.0002 | quokka 0.1666, sum 0.9996 |
| `quagga is gray` | 0.0001 | quagga 0.1666, sum 0.9999 |

The same template abstains on other unseen nouns. `cuscus is not green`, `coypu is pale`, `okapi is gray`, `mink is pale`, and `quoll is not blue` all give the slot about 1. The slot is not uniformly dead on a bare sentence.

One false absence is a real place the slot beat. `tahr is gray at cay` has slot 0.7974 and `cay` at 0.0673. The best word is the place. The slot still wins. `the day sky is not gray` has slot 0.6371 and `day` at 0.0145. `daylight grass is not blue` has slot 0.9348, and the gold `day` is not a token. `the fjeld tapir looks pale` is the one scale split: the slot 0.4415 beats the mean of `fjeld` at 0.1114, and the sum of `fjeld` at 0.5571 beats the slot.

Eight missed words have the gold word in the sentence, and the slot is near zero. Another word won.

| Sentence | Chosen | Gold on context |
|---|---|---|
| `tenrec is pale at sike` | tenrec 0.1662 | sike 0.0007 |
| `numbat is gray at rinn` | numbat 0.1180 | rinn 0.0726 |
| `quokka is not white at carr` | quokka 0.1666 | carr 0.0001 |
| `quoll is not blue at jebel` | quoll 0.1996 | jebel 0.0003 |
| `the sky looks blue while the day lasts` | lasts 0.1854 | day 0.0242 |
| `quagga is not blue at karst` | quagga 0.1654 | karst 0.0000 |
| `karst makes the paca green` | paca 0.2441 | karst 0.0047 |
| `pale covers the tapir in fjeld` | pale 0.2493 | fjeld 0.0002 |

The other ten missed words have a gold context that is not a token. The pointer chose `daylight` or `overcast`. `day` and `clouds` are not this readout.

A protocol PASS is not a score. The presence gradient is not a context.

```text
maslow.exe absent
```
