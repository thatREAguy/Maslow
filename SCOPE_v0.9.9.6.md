# Maslow v0.9.9.6 — A refusal does not read the label

**Status:** locked. Command: `maslow.exe reader`. v0.9.9.5 stays the previous score. No new parameters. The loss is unchanged.

v0.9.9.5 refused a question read as an assertion by checking the labeled operation. A live request does not have that label. The refusal now uses only the sentence and the prediction: an assertion with no color in the sentence is ambiguous, and a color is kept only when that word is present. The label is used afterward to say whether a kept record is right or wrong.

The report separates three outcomes: correct, refused, and kept but wrong. A structurally valid record is not counted as correct. Query absence is still the contract, so its complete count is not a raw-head score.

Validation stays on the ten-step interval. v0.9.4.7 stays the leading reader.
