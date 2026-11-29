#### Approach

Evaluate the closed form for each `k` and keep the best. The shape is the lesson: the numerator saturates at
`1 / (1 − α)` while the cost grows linearly in `k`, so the optimum is where one more drafted token's chance of being
used, `α^k`, stops paying for its cost. Good drafts (high `α`, low `c`) justify long speculation; an expensive or
inaccurate draft barely helps at any `k`.

#### Caveats

The formula assumes the target's verification pass costs the same as a normal decode step, which holds when decode is
memory-bound (small batch). At large batch the extra `k` tokens per sequence add real FLOPs, so engines lower `k` or
turn speculation off as load rises.

**Interview focus:** the closed form, why there is an optimum, and why speculation fades with batch size.
