## Hint 1

`logits[:, :-1]` pairs with `tokens[:, 1:]`.

## Hint 2

Compute `log_softmax` with the log-sum-exp trick, gather the target's entry, mask, and divide by the number of kept
targets, not by `B · (T − 1)`.
