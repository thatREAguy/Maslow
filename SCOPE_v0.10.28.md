# Maslow v0.10.28 — Autonomous routing

**Status:** locked and implemented. v0.10.27 remains a measured hop run. v0.10.20 remains the knowledge baseline. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

**Starts after:** the measured v0.10.27 hop run, recorded in [SCOPE_v0.10.27.md](SCOPE_v0.10.27.md).

## What v0.10.27 established

Earlier versions showed that knowledge can be acquired, retained, corrected, and recalled without neural parameters. v0.10.27 showed that separately retained facts can also be combined at inference time.

The four-hop path was not supplied as one sentence. The walk reconstructed it from stored relationships.

| Test | Observed result |
|---|---|
| Two-hop query | `bell; river` |
| Three-hop query | `lamp` |
| Four-hop query | `bell` |
| Five-hop query | missing |
| Unverified intermediate link | refused |
| Contradicted attribute with no valid answer | refused |
| Recall after checkpoint removal | `sky is blue at day`, forwards 0 |

The neural reader made four cumulative forward passes across two inputs. The labeled input mapped to `sky is blue at day`. The unfamiliar sentence `when dawn the oak feels hot` also mapped, and that mapping was withheld. Mapping is not understanding. Those unseen fields were not scored.

Three capabilities are now demonstrated, and they are not yet one interface:

- Persistent knowledge independent of neural weights.
- Structural reasoning over previously retained knowledge.
- Selective neural activation under controlled conditions.

## Gaps to close

| Area | Finding |
|---|---|
| Mixed-validity paths | A valid branch can hide a blocked alternative without saying that the result is incomplete. |
| Neural routing | The hop command decides when to open the reader. One automatic interface does not yet make that choice. |
| Semantic generalization | An unseen neural mapping needs an expected answer written before the reading, and that answer has to be scored. |
| Evidence provenance | A different document hash is not the same thing as an independent witness. |

None of these cancel the v0.10.27 measurements.

## The test to build on resume

One unified inference interface. One hundred mixed inputs. The leading reader stays unchanged. Do not add parameters.

| Input category | Samples |
|---|---|
| Recognized structural queries | 20 |
| Unseen semantic paraphrases | 20 |
| Multi-hop reasoning | 20 |
| Contradicted or incomplete paths | 20 |
| Unknown or unsupported inputs | 20 |

The expected answer, the expected route, and whether a neural forward is allowed are written before the input is parsed. Measure:

- Routing accuracy.
- Semantic accuracy against those expected answers.
- False assertions.
- Refusal accuracy.
- Neural activation frequency.
- Checkpoint-independent recall of anything the run is allowed to keep.

A structural hit must not open the reader. An unknown input must not be stored. An unseen paraphrase is scored, and a mapping alone is not counted as understanding. A path with both a usable branch and a blocked branch must say that the blocked branch was not used. A count is not a promotion.

Command: `maslow.exe route`.

The interface asks the ledger first. A structural answer is returned without a forward. If the grammar has nothing to say, the reader is opened, once, and only when the budget allows. The reading is scored against the expected fields. It is kept only when those fields match, and it stays unverified. An unknown input is not kept. A matched paraphrase is not said.

A distinct document hash is still not an independent witness. That gap remains open.

## Measured

Live run on the trained v0.9.4.7 checkpoint, after `9d7a70b`. 112 library tests, 2 restart tests, 12 allocation tests, and the scale test passed. The reader file was not replaced.

| Check | Result |
|---|---|
| Routing | 100/100 |
| Structural semantic | 60/60 |
| Unseen paraphrase semantic | 1/20 |
| False assertions | 0 |
| Refusal | 78/78 |
| Neural activations | 40 |
| Neural forwards | 80 |
| Structural forwards | 0 |
| Reload | checkpoint not loaded, forwards 0 |

The reader was asked on every sentence the grammar did not cover, including the 20 unknown inputs. Those 20 were not stored. The 19 paraphrases that missed the expected fields were not stored either. The one match was not printed, so this run does not say which sentence was understood. One correct mapping is not paraphrase comprehension.


