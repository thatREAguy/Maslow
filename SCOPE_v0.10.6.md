# Maslow v0.10.6 — Attribute families

**Status:** locked. v0.9.4.7 remains the sole leading neural reader. No candidate is promoted. The v0.10.1 deployment targets are not achieved. This is not a 99.4% result.

**Starts after:** v0.10.5. That lock treated every second positive attribute as a contradiction. `oak is hot at dawn` and `oak is open at dawn` were refused. A compound such as `oak is hot and shut` would have been refused too.

Command: `maslow.exe foundation`.

An attribute family is single-valued. Temperature is `hot` or `cold`. Openness is `open` or `shut`. A conflict inside one family is a contradiction. Two families are not a contradiction. An assertion that evidence also denies is still a contradiction.

- `oak is hot at dawn` and `oak is open at dawn` are both said.
- `oak is hot and shut at dawn` is one consistent fact.
- `oak is hot at dawn` and `oak is cold at dawn` are kept and refused.
- `oak is hot and cold at dawn` is kept and refused.
- `oak is not hot at dawn` and `oak is cold at dawn` can both be said.
- Different contexts remain independent. The 3,705 canonical sentences still match. The reader is not loaded.

A score is not a promotion.
