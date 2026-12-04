# Maslow v0.10.58 — Original fields

**Status:** measured on the training machine. v0.9.4.7 remains the sole leading neural reader. 70,235 parameters. Nothing is promoted. This is not a 99.4% result. This is not autonomous learning.

`assist` does not use the sentence table in `link`. One frame reads `entity is outcome at context` and `entity is not outcome at context`. Those words are the interpretation. A sentence outside that frame is not given one.

The locked reader still opens. Its closed-class proposal is kept and is not a witness. It is an interpretation only when its four fields are already the frame's fields. A second reading copies the tokens under the existing role pointers. That candidate adds no parameter and is not stored. The leading checkpoint is not written.

The score file is read after both readings and after the frame is stored. Semantic accuracy is an exact field match. A match on a sentence the frame does not parse is a contribution. It is still not admitted. Restart recalls the frame sentences and does not recall the others. Forwards on restart are 0.

The frame is programmed. The pointer roles are the ones already trained: entity, context, and outcome. Source independence remains unresolved. The reader weights are not changed.

## Training machine

The pointer was 0/8 full sentences. By field it was entity 1/8, context 5/8, relation 0/8, and outcome 1/8. Context is the only field that cleared the others. Relation stayed empty unless the operation pointer's single top word was `is` or `not`. The byte sum in `top_word` favors a longer word over a short operator. That is not evidence that the network is too small. Nothing is promoted.

## Sandbox boundary

The sandbox file was an untrained local checkpoint. Closed-class accuracy was 0/8. The pointer accuracy was 0/8. Both contributions were 0 and neither was admitted. The untrained role queries are zero, so every pointer returned the same token. Neural forwards were 32. Parameters stayed 70,235. That file is not the trained reader.
