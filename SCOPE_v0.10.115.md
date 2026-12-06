# Maslow v0.10.115 — Step 4, phase 1

**Status:** ran on the training machine. Phase 1 did not close. Not promoted. Nothing was stored. Phases 2, 3, and 4 did not run. The locked checkpoint was not overwritten. This is not a 99.4% result. This is not autonomous learning. Step 4 is not closed.

Four phases close step 4. A later command does not close the next phase by rewriting this score. The frame path is not one of them. INT4 is not one of them.

| Phase | What closes it | Status |
|---|---|---|
| 1 | The parser admits none of the sentences. Every sentence is at most 32 bytes. The score is the locked reader's own `point_split` fields, sum and mean. The closed heads are printed and are not a repair. The frame path is not called. Phase 1 is closed only if both readings match every sentence. | Ran. Parser admitted 0. Mean full 0 of 8. Sum full 0 of 8. Closed heads 0 of 8. Phase 1 closed false |
| 2 | On a balanced set, the same own relation field is strictly above always predicting `is`. Negation is in the set. A programmed `is not` does not count. | `above` v0.10.116 ran. Mean relation 2 of 8. Sum relation 0 of 8. Negation 0 of 4. Always-`is` is 4 of 8. Phase 2 closed false |
| 3 | A matched own reading is stored only after two documents that are not copies. One document is not enough. A copy does not count. Reload keeps `consistent`. One contradiction blocks it. A derived sentence is not a witness. `persist` does not count. Its proposal was the frame path. | `kept` v0.10.117 ran. Matched 0 of 8. Documents applied false. Admitted 0. Contradiction not reached. Phase 3 closed false |
| 4 | The reader that produced the matching fields is the reader in service. A side file that the command does not load does not count. The locked file is not overwritten here. | `service` v0.10.118 ran. Service file `maslow_v01110_route.safetensors`, 122,011 parameters, frame path. Scored file the locked reader, 70,235 parameters, matched 0 of 8. Same reader false. Side file not scored. Phase 4 closed false |

The eight sentences are not in the training text, and the structural parser cannot read them. Four are `is`. Four are `is not`. Nothing is stored. A miss stays a miss.

The training machine printed mean full 0 of 8 and sum full 0 of 8. The closed heads were 0 of 8. Mean relation was 2 of 8. Always predicting `is` is 4 of 8, so this relation line is below that bound. It is not phase 2.

On the mean reading the outcome word matched all 8, and the entity matched none. Seven of those eight put `is` in the entity slot. The two sentences with a real context, `noon` and `dusk`, put that word in the context slot. None of the four negations were read as `is not`. The frame path was not called. Nothing was stored. Phase 1 closed false.
