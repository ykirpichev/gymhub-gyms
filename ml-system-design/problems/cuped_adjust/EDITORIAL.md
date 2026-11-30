#### Approach

Pooling both arms to estimate `θ` keeps the adjustment identical for treatment and control, so it cannot create an
effect. The adjusted effect equals the raw effect minus `θ` times the difference in pre-period means between arms,
which is zero in expectation under randomisation and small in practice: CUPED mostly removes noise, not signal.

#### What the reduction buys

Sample size scales with variance, so a reduction of 0.5 halves the users needed, or shortens a four-week test to two.
Large platforms report 30% to 70% reductions on engagement metrics with a pre-period of the same metric. Using a
**model's prediction** of `y` from many pre-period features as `x` (CUPAC, MLRATE) does better still.

#### Pitfalls

- A covariate measured after assignment can be moved by the treatment, which biases the estimate.
- Estimating `θ` separately per arm is fine in theory, but pooling is simpler and robust in small samples.
