#### Approach

A short loop; the point is what the numbers show. With `κ = 100` plain descent at its best step (just under
`2/λmax`) spends hundreds of steps on the flat direction, which shrinks by `1 − 0.0199 ≈ 0.98` per step. Momentum
lets the flat direction accumulate velocity, and the count drops from 917 steps to 83. On a quadratic the optimal heavy-ball
settings converge in a number of steps proportional to `√κ` instead of `κ`.

#### What it says about real training

Ill-conditioning is why preprocessing (standardization), architecture (normalization, residuals) and optimizers
(momentum, Adam) matter. In an interview, "the learning rate is limited by the sharpest direction and progress by the
flattest" is the one-sentence version.
