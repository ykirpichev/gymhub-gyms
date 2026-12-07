# Merge softmax states

> **Write this one in Python. No GPU needed.** It is plain Python that works out what the GPU does, and it runs in your browser: fill in `solve` and return the values described below. There is no CUDA to write here. To write the real kernel in CUDA and run it on a GPU, try [Attention](#/gym/gpu/attention) in the CUDA kernels lab.

The online softmax keeps a state `[m, l, a]` for the scores seen so far: their maximum `m`, the sum
`l = Σ exp(s − m)` and the weighted sum `a = Σ exp(s − m) · v` of the values. The softmax-weighted average is `a / l`.

States combine: for two states over disjoint sets of scores,

```
m = max(m1, m2)
l = l1 · exp(m1 − m) + l2 · exp(m2 − m)
a = a1 · exp(m1 − m) + a2 · exp(m2 − m)
```

That is what lets each thread scan its own slice and a tree reduction (or a loop over key tiles) combine them.

Implement `solve(scores, values, chunk)`: split the scores and values into consecutive chunks of `chunk` elements (the
last may be shorter), build each chunk's state by starting from its first element `[s, 1, v]` and merging one element
at a time, merge the chunk states from left to right, and return the final `[m, l, a]`. The inputs are not empty.

Scores can be large (hundreds), so never compute `exp(s)` itself.

Example: `solve([0.0, 0.0], [2.0, 4.0], 1)` → `[0.0, 2.0, 6.0]` (average 3).
