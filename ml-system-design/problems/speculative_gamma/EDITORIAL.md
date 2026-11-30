#### Approach

A direct scan; the formula is a geometric series. Each draft token is accepted only if all before it were, so token
`i` contributes `α^i`, and the target always adds one token of its own.

#### What the numbers say

With `α = 0.8` and a draft one tenth the cost, the best draft length is 6 and the speedup about 2.5, though
anything from 4 to 8 is within a few percent. A free
draft with `α = 0.5` saturates below 2, because the expected run of accepted tokens is short whatever `γ` is. A slow,
inaccurate draft makes speculation a loss. This is why the draft must be both cheap and well aligned with the target
(distilled from it, or heads trained on its hidden states).

#### At scale

The model assumes the verifier's step costs the same with `γ + 1` tokens as with 1, which is true when decode is
memory-bound (small batches). At large batch sizes the step becomes compute-bound, verifying extra tokens is no
longer free, and the benefit shrinks; servers lower `γ` or turn speculation off under load.
