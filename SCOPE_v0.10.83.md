# Maslow v0.10.83 — Where a reader is necessary

**Status:** implemented. The training machine has not pasted this run. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`need` freezes the v0.10.82 extension. The function is not weakened. On the six reference abstentions it still returns the head noun. On `ann or peg is warm at bay` and `kit by yew is bare at fen` it returns the last noun, `peg` and `yew`. On `ann is warm at bay ox by` and `kit is bare at fen ax go` it abstains. The frozen route still answers 24 sentences and does not call the reader for them.

Four candidates read the same sentences. The score file is opened after the ledger is saved.

| Candidate | What it is allowed to do |
|---|---|
| Extension only | The frozen trailing-word rule. No neural call. |
| Neural only | The fallback's entity, including sentences the extension already answered. |
| Extension, then neural | The extension wins when it answers. The neural entity is used only on an abstention. |
| Ungated hybrid | The same hybrid proposals, written to a separate file, with no evidence check. That file is not the ledger. |

`ann` and `peg` are both evidenced as warm at bay. `kit` and `yew` are both evidenced as bare at fen. A second document for `ox` and for `ax` gives the same anchors to another entity. Two agreeing documents can therefore admit the wrong noun. One document, a contradiction, and an unrelated pair are still refused. No entity name is excluded by the matcher.

The training machine reports whether the neural entity fills an abstention, whether it would have replaced a confident extension error, and how many gated facts are evidenced but not the sentence's subject. The hybrid does not use a neural entity to override the extension. Nothing is promoted.
