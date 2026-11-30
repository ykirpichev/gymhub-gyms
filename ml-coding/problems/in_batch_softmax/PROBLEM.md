# Two-tower loss with in-batch negatives

Compute the training loss of a two-tower model on a batch of `B` positive pairs.

- `q`, `d`: `B × D` query and item embeddings (row `i` of each is a positive pair).
- `tau`: the temperature.
- `logq`: `None`, or a list of `B` log sampling probabilities, one per item in the batch.

Logits are `S[i][j] = q_i · d_j / tau`. If `logq` is given, subtract `logq[j]` from every logit in column `j`
(the logQ correction). The loss is the mean over rows of the cross-entropy with target `j = i`, with a stable softmax.
Return it as a float.
