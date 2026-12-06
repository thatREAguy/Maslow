# Maslow v0.10.129 — One score per word

**Status:** implemented. Not yet run on the training machine. Not closed. Not installed. Step 4 stays open. The parameter count stays 70,235. No parameter is added. No stop list is added. No copula bias is added. This is not a 99.4% result. This is not autonomous learning.

The operation pointer was a softmax over bytes. The decoder added those bytes up inside each word, so a longer word could beat `is`. This command pools one vector per word and takes the softmax over words, on the operation row only. Entity, context, and outcome stay on the byte pointers.

The loss is a comparison. The cue word has to beat every other word by one logit. When `not` is present, `not` is the only cue, so `is` is one of the rivals. No extra weight is put on `is`. The other roles keep their span loss, and the outcome row is still trained off `not`.

The gate is the original eight, both decoders. The 64-sentence suite and the 16 sealed pairs are scored and are not the gate. A match is retained from the decoded fields. One witness is not enough. A copy does not count. The service file is copied only after reload blocks all eight. Until that line prints, step 4 stays open.
