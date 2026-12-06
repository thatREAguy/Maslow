# Maslow v0.10.124 — Outcome margin, then both

**Status:** implemented. Not yet run on the training machine. Not closed. Not promoted. The locked checkpoint is not overwritten. Step 4 stays open. The parameter count stays 70,235. This is not a 99.4% result. This is not autonomous learning.

The four arms use the same locked weights, the same lesson, 200 steps, and the same two suites.

| Arm | Operation margin | Outcome margin | Run |
|---|---|---|---|
| Slot | No | No | v0.10.120, regression 6 of 8 and 6 of 8. The fresh suite was not in that command. |
| Ablate | Yes | No | v0.10.123, regression 6 of 8 and 6 of 8. Fresh mean 5 of 8. Fresh sum 6 of 8. |
| Yield | No | Yes | This command. Not yet run. |
| Joint | Yes | Yes | This command. Not yet run. v0.10.122 is not this arm. It did not keep the slot loss. |

Every slot term stays in both new arms. No rule is added for `green`, `black`, `is`, or a failing noun. The extra negation cue is not changed. Whether that cue hurts affirmative `is` is not established.

The fresh suite is scored and not stored. It is not an install gate. A perfect regression score can still be a candidate while the fresh score is not. That limit stays visible.

A row is retained only from the decoded fields, after both readings match. The reference row is not what is admitted. The service file is copied only after that decoded trace is blocked by one contradiction. If both arms pass, the joint file is the one copied.
