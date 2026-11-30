#### Approach

Sort once, then sweep left to right keeping `GL` and `HL`; the right side is the total minus the left. Evaluate a
candidate only between two different values (examples with equal `x` must go the same way). This is exactly XGBoost's
exact greedy algorithm for one feature; the full algorithm repeats it for every feature and keeps the best, and the
histogram version replaces the sort with fixed bins.

#### What the terms do

`γ` is subtracted once per split, so it prunes splits whose improvement is small (the third test). `λ` appears in every
denominator and damps splits that isolate few examples. With log loss the hessian `p(1 − p)` is small for confident
predictions, so they barely influence where the next split goes.

**Interview focus:** the gain formula, the sweep, and the role of `λ` and `γ`.
