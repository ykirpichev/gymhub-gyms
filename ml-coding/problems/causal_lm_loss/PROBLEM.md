# The next-token loss

Compute the training loss of a causal language model.

`logits` is `B × T × V` and `tokens` is `B × T`. The logits at position `t` predict `tokens[b][t + 1]`. Compute the mean
cross-entropy over all pairs `(b, t)` with `t < T - 1`, **skipping** pairs whose target `tokens[b][t + 1]` equals
`ignore` (padding, or prompt tokens excluded from training). The softmax must be stable. If every target is
ignored, return `0.0`.
