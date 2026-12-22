# Get more out of the same users

Apply CUPED to an A/B test in which some users are new.

`before[i]` is user `i`'s spending before the test, or `None` for a user who signed up later. `after[i]` is the spending during the test and `arm[i]` is 0 or 1.

1. Replace every `None` with the mean of the known `before` values of **both** arms together.
2. Compute `θ` **within** arms, so that the treatment effect doesn't leak into it. With `dx`, `dy` the deviations of `before` and `after` from the mean of the user's own arm: `θ = Σ dx·dy / Σ dx²`, summed over all users. If `Σ dx²` is 0, `θ = 0`.
3. Adjusted outcome: `after − θ·(before − mean of all before)`.

Return `[raw_effect, raw_se, effect, se, theta]`. An effect is the mean of arm 1 minus the mean of arm 0, and its standard error is `sqrt(s₀²/n₀ + s₁²/n₁)` with sample variances (`ddof=1`).
