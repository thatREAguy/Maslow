# Maslow v0.10.27 — Compositional hops

**Status:** locked. v0.10.20 remains the knowledge baseline. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. No candidate is promoted. This is not a 99.4% result.

**Starts after:** v0.10.26. One recognized word order was one fact. That was not general paraphrase, and the chain sentence had been supplied rather than inferred.

Command: `maslow.exe hops`.

The facts are stored separately. `oak holds kettle blocks river` is not supplied. The expected entities are written down before the walk.

- Two, three, and four consistent links answer `bell; river`, `lamp`, and `bell`.
- Five links are missing. The walk does not invent another step.
- While `river follows lamp` has one witness, three and four steps are refused. The later link is not skipped.
- A second document makes that link usable.
- `steps hot 2` is refused because river is both hot and cold. `steps hot 3` says lamp. `steps hot 4` is missing.
- `when dawn the oak feels hot` is not a grammar rule and is not admitted. The reader may be asked. Its reading is not knowledge.
- `day sky is blue` is not a structural sentence. The reader opens only after the grammar fails, and only when the budget allows. A tight budget refuses before the file is opened.
- A witness then makes the labeled reading consistent. Reload says `sky is blue at day` with the checkpoint removed and forwards 0.

This does not establish general paraphrase or an arbitrary number of hops. The walk stops at six, and only `holds`, `blocks`, and `follows` are links.

## Measured

Live run on the trained v0.9.4.7 checkpoint, after `f6354e9`. 111 library tests, 2 restart tests, 12 allocation tests, and the scale test passed. The reader file was not replaced.

| Check | Result |
|---|---|
| Unseen `when dawn the oak feels hot` | stored 0, admitted false, mapped true |
| Broken `river follows lamp` | steps 3 refused, steps 4 refused |
| steps 2, 3, 4, 5 | `bell; river`, `lamp`, `bell`, missing |
| steps hot 2, 3, 4 | refused, `lamp`, missing |
| Structural forwards | 0 |
| Neural forwards | 4 |
| Tight budget | refused before the file was opened |
| Labeled `day sky is blue` | mapped, then consistent, said `sky is blue at day` |
| Reload | checkpoint not loaded, forwards 0, steps 4 still `bell` |

`mapped true` on the unseen sentence means the classifier emitted an in-vocabulary skeleton. Those fields were not printed and were not scored. It is not evidence that the sentence was understood. The reading was not admitted.

