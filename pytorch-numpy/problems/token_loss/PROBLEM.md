# The missing gradient

**Token classifier, part 2.** The loss in this starter looks fine on full batches. Start with [the gather exercise](#/gym/pytorch-numpy/torch_pick) if you need a reminder about ignored labels. Padding changes its scale and training fails at backward. Find both bugs.

Implement `solve(logits, targets)` for `(B, T, C)` floating scores and `(B, T)` integer labels. Return a differentiable scalar, the mean cross-entropy over all real tokens. Ignore `-100`. If every target is ignored, return zero connected to the graph so backward produces zeros.

For lengths `[2, 2, 3]` there are seven valid tokens and two padded slots. If all logits for two classes are zero, the answer is `log(2)`. Changing the two padded scores must leave both the loss and valid gradients unchanged.

[Use this loss for an uneven update](#/gym/pytorch-numpy/token_project).
