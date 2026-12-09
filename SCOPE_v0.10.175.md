# Maslow v0.10.175 — Trim

**Status:** ran on the published weights, then on the training machine. The two logs match. Nothing was trained. The seated file was not rewritten. The locked checkpoint was not overwritten. The byte reader was not replaced. `mask` was not rewritten. The window stayed 32 bytes. A compressed string is not the original sentence. The second area was not opened. `serve` was not this command. Scale was not run. This is not a 99.4% result. This is not autonomous learning.

The side rule drops a preposition, a determiner, `is`, `not`, and the predicates `looks`, `appears`, `stays`, `keeps`, `holds`, and `covers` from the entity and the outcome. A word after a preposition is the context. A color is not an entity. Determiners are also stripped, and the fillers ` the color of an ` and ` is how ` are stripped, only when the original sentence is past 32 bytes.

| Sentence | Ruled fields | Route gold |
|---|---|---|
| `during daylight the sky is blue` | `sky\|daylight\|is\|blue` | `sky\|day\|is\|blue`. Surface exact. Route not exact. |
| `sky looks blue while day lasts` | `sky\|day\|is\|blue` | Exact. The original sentence was 38 bytes. Entity candidates 2. The pointer kept `sky` over `lasts`. |
| `green covers grass in daylight` | `grass\|daylight\|is\|green` | `grass\|day\|is\|green`. Not exact. `daylight` is not `day`. |
| `sun looks yellow during day` | `sun\|day\|is\|yellow` | Exact. One entity candidate. |
| `gray is overcast sky` | `sky\|\|is\|overcast` | `sky\|clouds\|is\|gray`. Not exact. `overcast` took the outcome. |
| `snow is not green during daylight` | Not read. 33 bytes after compression. | Refused. |
| `white snow looks by daylight` | `snow\|daylight\|is\|white` | `snow\|day\|is\|white`. Not exact. |

Route gold was 2 of 7 on the sum and 2 of 7 on the mean. Surface gold was 5 of 7 and 5 of 7. The piece `the sky looks blue` ruled `sky||is|blue`. The piece `the day lasts` ruled `lasts|||day`. `lasts` is not in the predicate list, and the entity pointer preferred it to `day`.

The eight ruled 8 of 8 and 8 of 8 because each sentence had one entity candidate. The neural eight was already 8 of 8. The rule did not teach the reader an alias.

```text
maslow.exe trim
```
