# Maslow v0.10.176 — Alias

**Status:** ran on the published weights, then on the training machine. The two logs match. Nothing was trained. The seated file was not rewritten. The locked checkpoint was not overwritten. The surface field was not rewritten. `ledger_alias` already mapped `daylight` to `day` and `overcast` to `clouds`. This command applies that table only when a field is written into a blank session. `admit_neural` was not changed. The window stayed 32 bytes. Scale was not run. This is not a 99.4% result. This is not autonomous learning.

| Sentence | Surface | Ledger key | Route gold |
|---|---|---|---|
| `during daylight the sky is blue` | `sky\|daylight\|is\|blue` | `sky\|day\|is\|blue` | Exact. The stored sentence still says `daylight`. Standing `unverified`. The surface key was not stored. |
| `sky looks blue while day lasts` | `sky\|day\|is\|blue` | `sky\|day\|is\|blue` | Exact. The read string was stripped. |
| `green covers grass in daylight` | `grass\|daylight\|is\|green` | `grass\|day\|is\|green` | Exact. |
| `sun looks yellow during day` | `sun\|day\|is\|yellow` | `sun\|day\|is\|yellow` | Exact. |
| `gray is overcast sky` | `sky\|\|is\|overcast` | `sky\|\|is\|clouds` | Not exact. The alias moved `overcast` and left it in the outcome slot. The route gold is `sky\|clouds\|is\|gray`. |
| `snow is not green during daylight` | Not read. 33 bytes. | Alias not applied. | Not exact. |
| `white snow looks by daylight` | `snow\|daylight\|is\|white` | `snow\|day\|is\|white` | Exact. |

Route gold after the alias was 5 of 7 and 5 of 7. One record was admitted. Two documents were not this command. The alias is not a decoder.

```text
maslow.exe alias
```
