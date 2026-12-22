At the minimum, the clipped residuals are orthogonal to every column: `Σ clip(rᵢ, −δ, δ) xᵢ = 0`. The weights turn that condition into the normal equations of a weighted problem, which is why the fixed point of the loop is the minimizer. The Huber loss is convex, so there is no bad starting point.

`δ` is in the units of `y`. Set it from a robust estimate of the noise (1.345 times the noise's standard deviation is the usual choice), not from the raw standard deviation, which the outliers inflate.

Huber protects against bad *targets*. A row with a broken feature value has high leverage and can still drag the fit.
