# Maslow v0.10.211 — Same

**Status:** not a training run. No loss was added. No command was added. The reader was not changed. Nothing was installed. This is not a 99.4% result. This is not autonomous learning.

The proposed term is `sum_t softmax(role 1)[t] * softmax(role 3)[t]`. That is `pair_overlap` in [src/typed.rs](src/typed.rs). The comment above `content_exclusive` says the role vectors are not the term. `loss_sign` already adds it twice. `content_overlap` includes the pair and divides by the six pairs, then scales by 4. `clash` is the same pair again, not divided, then scaled by 4. `exclusive_penalty` is the same product a third time, at scale 0.05.

Seed 211 was trained with that loss. Role 3 still put about 0.997 of its mass on `tenrec`. Another copy of the term is not a new penalty, and it is not the hide rule written into the weights.

The hide gain is not a result to lock in. It is a programmed rule. It matched nine context strings the mean missed and broke `the night sky appears dark`, where the context mass on `night` is 1.0000 and `night` is also the entity. A product of the two softmax rows pushes role 3 off whatever bytes role 1 occupies. When role 1 is on the gold context, that product trains the break. `sike` at 0.0029 is leftover mass above a slot of 0, not a place the pointer locked onto.

No command is run for this version.
