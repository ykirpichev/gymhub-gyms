#### Approach

For one problem, the chance that `k` samples drawn **without replacement** from the `n` you have are all wrong is
`C(n − c, k) / C(n, k)`; pass@k is one minus that. Averaging over problems gives the benchmark score. The plug-in
formula `1 − (1 − c/n)^k` draws with replacement and is biased low for small `n`.

Use exact integers (`math.comb`) for large `n`, or the numerically stable product
`1 − Π_{i=n−c+1}^{n} (1 − k/i)` from the Codex paper. Report pass@1 for what a user sees and pass@k for what a system
with a verifier could reach.

**Interview focus:** why sampling without replacement, and why `n > k`.
