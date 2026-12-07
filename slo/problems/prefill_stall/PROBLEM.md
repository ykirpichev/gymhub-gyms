# The cost of one long prefill

In the simulated server of the next exercise, a step takes `6 ms + 0.035 ms × (prompt tokens prefilled in the step) +
0.06 ms × (requests decoding in the step)`. Forty requests are decoding when an 8,000-token prompt arrives, and the
scheduler prefills it whole in one step. How long is that step, in milliseconds? Every decoding request waits that long
for its next token.
