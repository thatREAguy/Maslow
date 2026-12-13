# Maslow v0.10.214 — Move

**Status:** locked. Not yet run. This command does not train. A raw step is taken on one labeled row and then restored. The other rows are read before and after that step. No checkpoint is written. The seated file is not rewritten. The locked checkpoint is not overwritten. The pick files are not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

A contrastive arm is not authorized. A programmed rule is not applied. The loss is `loss_sign`. The steps are 0.0005 and 0.005. They are not a training setting. The checkpoint is seed 211 at step 2000.

| Source | What is supervised |
|---|---|
| `tenrec is pale` | The bare row |
| `tenrec is pale at sike` | The placed row |

| Read | Sentence | Gold mean tuple |
|---|---|---|
| Direct or related | `tenrec is pale` | `tenrec\|\|is\|pale` |
| Direct or related | `tenrec is pale at sike` | `tenrec\|sike\|is\|pale` |
| Related | `numbat is pale` | `numbat\|\|is\|pale` |
| Unfamiliar | `qivex is blue at zorp` | `qivex\|zorp\|is\|blue` |
| Kept | `tahr is gray` | `tahr\|\|is\|gray` |
| Kept | `fern is green at noon` | `fern\|noon\|is\|green` |

The row that matches the source is direct. `numbat is pale` shares `pale` and is not the source. `qivex` shares no word with the source. `tahr` and `fern` were already correct on the earlier read. A kept row that matched before the step and misses after it is broken. The mass line is every word on role 3, plus the slot. The tuple is `point_none`, sum and mean. Nothing below is a score until the training machine runs it.

```text
maslow.exe move
```
