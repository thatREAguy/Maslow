# Maslow v0.10.212 — Aim

**Status:** ran on the training machine. That log is the record. This command did not train. One raw step of `loss_sign`, size 0.05, was applied in memory and restored. No Adam moment was used. No checkpoint was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Seed 211, step 2000, 124,381 parameters. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held after the run. The in-memory slot on `tenrec is pale` was 0.0028 before the probes and 0.0028 after them.

The masses below are role 3. The step is large enough that several of them go to 0 or 1. This is not an infinitesimal derivative.

| Row | Slot | Entity mass | Context mass | Flag |
|---|---|---|---|---|
| `tenrec is pale` | 0.0028 → 0.0000 | 0.9972 → 0.0000 | none | false |
| `tenrec is pale at sike` | 0.0000 → 0.2967 | 0.9970 → 0.0000 | sike 0.0029 → 0.7032 | false |
| `numbat is gray` | 0.0001 → 0.0000 | 0.9974 → 0.0000 | none | false |
| `numbat is gray at rinn` | 0.0000 → 0.0003 | 0.7078 → 0.0000 | rinn 0.2904 → 0.9997 | false |
| `quokka is not white` | 0.0002 → 0.0000 | 0.9996 → 0.0000 | none | false |
| `quokka is not white at carr` | 0.0000 → 0.0000 | 0.9996 → 0.0000 | carr 0.0004 → 0.0000 | false |
| `tahr is gray` | 1.0000 → 1.0000 | 0.0000 → 0.0000 | none | false |
| `tahr is gray at cay` | 0.7974 → 0.0000 | 0.0008 → 0.0000 | cay 0.2018 → 0.3923 | true |
| `cuscus is not green` | 1.0000 → 1.0000 | 0.0000 → 0.0000 | none | false |
| `cuscus is not green at kame` | 0.0000 → 0.0000 | 0.0000 → 0.0000 | kame 1.0000 → 1.0000 | true |
| `qivex is blue` | 0.0605 → 0.0000 | 0.9395 → 0.0000 | none | false |
| `qivex is blue at zorp` | 0.0000 → 0.0000 | 0.9896 → 0.3730 | zorp 0.0104 → 0.0002 | false |

Aligned signs 2 of 12. `tahr is gray at cay` is a visible move: the slot falls and `cay` rises. `cuscus is not green at kame` does not move at four decimals. The true flag there is smaller than the printed precision.

On the bare failures, including the sealed `qivex`, the step drives the entity mass to 0 and the slot down with it. The loss does not raise the absence slot. `tahr is gray` and `cuscus is not green` were already on the slot, and the step leaves them there.

`sike` and `rinn` rise. `carr` and the sealed `zorp` fall. The placed objective is not the same sign on every pair. The slot also rises on `tenrec is pale at sike`, from 0 to 0.2967, while `sike` rises further.

A contrastive arm was not run. A protocol PASS is not a score.

```text
maslow.exe aim
```
