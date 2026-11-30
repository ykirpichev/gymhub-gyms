# Choose the draft length for speculative decoding

Write `solve(alpha, cost_ratio, max_gamma)`. A draft model proposes `γ` tokens, each accepted with probability
`alpha` (independently, in order, stopping at the first rejection); a verification step then yields on average

```
E(γ) = (1 − alpha^(γ+1)) / (1 − alpha)        # γ + 1 if alpha == 1
```

tokens and costs `γ · cost_ratio + 1` target-model steps. The speedup is `E(γ) / (γ · cost_ratio + 1)`.

Return `[best_gamma, best_speedup]` over `γ = 1 .. max_gamma` (ties: the smaller `γ`). If no `γ` gives a speedup above
1, return `[0, 1.0]`: do not speculate.

```
solve(0.8, 0.1, 8) -> [6, 2.4696]   (rounded)
```

#### Follow-ups

- Acceptance is high for code and low for creative writing. How would a server pick `γ` per request?
- Why does speculative decoding help less at large batch sizes?
