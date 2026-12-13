# Maslow v0.10.219 — Same

**Status:** ran on the training machine. That log is the record. This command did not train. Each step was restored. Nothing was written. The seated file was not rewritten. The locked checkpoint was not overwritten. The pick files were not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

The gold tuple was still supplied. A programmed repair was not applied. A hit is the mean tuple and the sum tuple. The source is not a transfer count. A candidate would be two clean seeds sharing one gained sentence. Every step printed `candidate false` and `written false`.

The parameter hashes matched the `rest` hashes. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held. Polarity lost is 0 on every arm.

| Step | 199 | 211 | 223 | Named on two seeds | Clean seeds | Candidate |
|---|---|---|---|---|---|---|
| 0.0005 | gained 0, broken 0 | gained 0, broken 0 | gained 0, broken 0 | 0 | 3 | false |
| 0.001 | gained 0, broken 0 | gained 1, broken 0 | gained 1, broken 0 | 0 | 3 | false |
| 0.002 | gained 0, broken 0 | gained 1, broken 0 | gained 2, broken 0 | 0 | 3 | false |
| 0.005 | gained 0, broken 3 | gained 7, broken 2 | gained 5, broken 3 | 2 | 0 | false |

The 0.0005 gains reported by `rest` were mean-only. They are not both-hits. Seed 211 at 0.0005 moves the mean of `numbat is gray at rinn` to `numbat|rinn|is|gray` and leaves the sum at `numbat|numbat|is|gray`.

The clean gains are not the same row:

| Step | Seed 211 | Seed 223 |
|---|---|---|
| 0.001 | `numbat is gray at rinn` | `quokka is not white at carr` |
| 0.002 | `numbat is gray at rinn` | `quokka is not white at carr`, `bintur is dark at fjeld` |

Seed 199 gains nothing at any step.

At 0.005 the two named sentences are `bintur is dark at fjeld` and `quokka is not white at carr`, on seeds 211 and 223. Both of those seeds break other rows, so the clean shared count is 0. Seed 211's seven both-hits are `tenrec is pale`, `numbat is gray`, `numbat is gray at rinn`, `quokka is not white at carr`, `quoll is not blue at jebel`, `quagga is gray`, and `bintur is dark at fjeld`. `tenrec is pale at sike` becomes gold on the mean only. The sum stays `tenrec|tenrec|is|pale`. The source on seed 211 also moves on the mean only: the sum stays `quokka|quokka|is not|white`.

The 0.005 breaks:

| Seed | Sentence | What moved |
|---|---|---|
| 199 | `civet is not green at kavir` | context `kavir` → empty |
| 199 | `during scaw the nard is gray` | context `scaw` → `gray` |
| 199 | `grass is not blue during the day` | outcome `blue` → `the` |
| 211 | `mink is pale at auk` | context `auk` → empty |
| 211 | `grass is not blue during the day` | context `day` → `the` |
| 223 | `mink is pale at auk` | entity `mink` → `auk` |
| 223 | `during venn the oboe is dark` | entity `oboe` → `during` |
| 223 | `during clee the opal is gray` | context `clee` → empty |

The only sealed both-hit is `pith is not blue at cloy` on seed 211, at 0.001, 0.002, and 0.005. It is not shared. A protocol PASS is not a candidate.

```text
maslow.exe same
```
