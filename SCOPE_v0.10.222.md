# Maslow v0.10.222 — Phase 1 begins

**Status:** ran on the training machine. That log is the record. This command did not train. Each step was restored. Nothing was written. PEAK stays seated. The installed file was not replaced. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. Phase 1 is not closed. Phase 2 does not start. This is not a 99.4% result. This is not autonomous learning. Scale and INT4 were not run.

The gold tuple was still supplied. A programmed repair was not applied. A hit is the mean tuple and the sum tuple. The source sentence is not a transfer count. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held. The three parameter hashes matched the `same` hashes.

Every source and both steps printed `candidate false`. `phase 1 closed false`.

| Source | Step | 199 | 211 | 223 | Clean shared |
|---|---|---|---|---|---|
| `tenrec is pale` | 0.001 | gained 0, broken 0 | gained 2, broken 1 | gained 0, broken 0 | 0 |
| `tenrec is pale` | 0.002 | gained 0, broken 0 | gained 3, broken 4 | gained 0, broken 0 | 0 |
| `numbat is gray at rinn` | 0.001 | gained 1, broken 0 | gained 0, broken 0 | gained 4, broken 2 | 0 |
| `numbat is gray at rinn` | 0.002 | gained 3, broken 1 | gained 0, broken 0 | gained 2, broken 12 | 0 |
| `quoll is not blue at jebel` | 0.001 | gained 1, broken 0 | gained 1, broken 0 | gained 0, broken 0 | 0 |
| `quoll is not blue at jebel` | 0.002 | gained 2, broken 1 | gained 1, broken 0 | gained 0, broken 0 | 0 |

No gained sentence appears on two seeds. The clean seeds are clean because they gained nothing, or because each gained a different row.

The clean single-seed gains are not a candidate:

- Seed 199, source `numbat is gray at rinn`, step 0.001, gains `oryx is not dark at zee` and breaks nothing. The source itself stays `gray|numbat|is|gray` on the mean. It does not become `numbat|rinn|is|gray`.
- Seed 199, source `quoll is not blue at jebel`, step 0.001, gains the same oryx row and breaks nothing. The source stays `quoll|quoll|is not|blue`.
- Seed 211, source `quoll is not blue at jebel`, steps 0.001 and 0.002, gains `numbat is gray at rinn` and breaks nothing. The source stays `quoll|quoll|is not|blue`.

Seed 211 at step 0.001 is not clean for every source. On `tenrec is pale` it gains `numbat is gray` and `numbat is gray at rinn`, and `grass is not blue during the day` moves from `day` to `the`.

Seed 223, source `numbat is gray at rinn`, step 0.002, breaks 12 tuples. Eleven of those change `is not` to `is`: `thorn is not blue at noon`, `basalt is not black`, `lichen is not yellow`, `cuscus is not green`, `cuscus is not green at kame`, `zebu is not white at bog`, `oryx is not dark`, `oryx is not dark at zee`, `grass is not blue during the day`, `paca is not green`, and `paca is not green at selva`. `mink is pale at auk` changes the entity from `mink` to `auk`. The same source at 0.001 already flips polarity on both cuscus rows.

`other moves` were counted and not named. A protocol PASS is not a candidate.

```text
maslow.exe phase1
```
