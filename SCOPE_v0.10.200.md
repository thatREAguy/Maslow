# Maslow v0.10.200 — Modes

**Status:** ran on the training machine. That log is the record. This command did not train. The seated file was not rewritten. The locked checkpoint was not overwritten. The half weights were opened and not rewritten. No copy is installed. This is not a 99.4% result. This is not autonomous learning.

Weights `maslow_v01199_half/span-half.safetensors`. Weights sha256 `3eb6b9c504d6d8b98a17da78bde312a021603fbb1dc377166a52cc8293854cc8`. Seated `2a50d98467598bb97a5daac6c1b779fe971f669a70e758270f4f01401939ca30`. Locked `1c0cef70c7ab53a74c574a4a757c4f24be0b04b1fe9952ef17fb1a20d3fa7942`. Both held after the read. Twenty lesson rows 0. Presence is the decoder. It is not a third read.

The published half cells reproduce. Decoder sum is sum with the refusal off. Decoder mean is mean with the refusal on. Polarity is the gate on. Those cells are probes 11 and 16 of 16, eight 7 of 8, prior 8 of 8, reserved 6 and 8 of 8, fresh 3 of 8, fronted decoder 4 and 5 of 6, fronted polarity 3 and 4 of 6, twenty decoder 2 of 20, twenty polarity 7 and 9 of 20.

A delta is the later count minus the earlier count. The printed pooling delta is the decoder only. The gate does not change the decoder. On this file the gate does not change the polarity either.

| Set | Sum, refusal off | Mean, refusal off | Refusal on, sum | Refusal on, mean | Gate |
|---|---|---|---|---|---|
| Probes, 16 | 11, polarity 16 | 11, polarity 16 | 11, polarity 16 | 11, polarity 16 | 0 |
| Eight | 7, polarity 7 | 7, polarity 7 | 7, polarity 7 | 7, polarity 7 | 0 |
| Prior | 8, polarity 8 | 8, polarity 8 | 8, polarity 8 | 8, polarity 8 | 0 |
| Reserved | 6, polarity 6 | 7, polarity 7 | 8, polarity 8 | 8, polarity 8 | 0 |
| Fresh | 3, polarity 3 | 3, polarity 3 | 3, polarity 3 | 3, polarity 3 | 0 |
| Fronted | 4, polarity 3 | 4, polarity 3 | 5, polarity 4 | 5, polarity 4 | 0 |
| Twenty | 2, polarity 7 | 2, polarity 9 | 2, polarity 7 | 2, polarity 9 | 0 |

Mean pooling, with the refusal off, adds 1 reserved decoder and 2 twenty polarity. It adds 0 on probes, the eight, prior, fresh, and fronted. The twenty decoder stays 2 of 20. The printed twenty pooling delta is 0 because that line is the decoder. The polarity lines are 7 on the sum and 9 on the mean.

The refusal adds 2 reserved lines on the sum and 1 on the mean. Both land on 8 of 8. It adds 1 fronted decoder and 1 fronted polarity, on the sum and on the mean. It adds 0 on fresh, the twenty, probes, the eight, and prior. The published reserved mean of 8 and the published fronted mean of 5 are the rule. The learned mean is reserved 7 and fronted 4.

The gate adds 0 on every set. It did not restore a sign on this file.

Fresh is 3 of 8 in all eight reads. No switch here moves it.

The context-outcome pair and the article cap were both in these weights. This read does not say which one trained the 3 of 8.

```text
maslow.exe modes
```
