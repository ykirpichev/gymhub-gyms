#### Approach

Walk the proposals in order. Acceptance is a coin flip with probability `min(1, q(x) / p(x))`; with the given `u[i]`
that is `u[i] < q/p`. On the first rejection, build the residual `max(0, q − p)`, normalize it, sample, and stop:
later proposals were conditioned on a token that is now gone. If nothing was rejected, the target's distribution after
the last proposal is already computed (it came out of the same forward pass), so one more token is free.

#### Why it is exact

The probability of emitting token `x` at a position is `p(x) · min(1, q(x)/p(x)) + P(reject) · residual(x)`. The first
term is `min(p(x), q(x))`; the rejection probability is `Σ max(0, q − p)`, and the residual is `max(0, q(x) − p(x))`
divided by that same sum. Together: `min(p, q) + max(0, q − p) = q(x)`. So the output follows the target exactly,
whatever the draft is; a bad draft only costs speed.

#### Pitfalls

- Sampling the replacement from `q` instead of from the residual: that over-weights the tokens the draft already
  proposed and breaks exactness.
- Continuing after a rejection.

**Interview focus:** the acceptance rule, the residual, the bonus token, and why it is lossless.
