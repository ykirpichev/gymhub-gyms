# The next-token loss

A training script reports suspiciously low loss. Check that a token cannot earn credit for predicting itself and that ignored tokens never dilute the average.

`logits` is `B × T × V` and `tokens` is `B × T`. The logits at position `t` predict `tokens[b][t + 1]`. Compute the mean
cross-entropy over all pairs `(b, t)` with `t < T - 1`, **skipping** pairs whose target `tokens[b][t + 1]` equals
`ignore` (padding, or prompt tokens excluded from training). The softmax must be stable. If every target is
ignored, return `0.0`.
