#### Approach

Write it in the order of the data flow and keep each line's shape in mind:

1. `n = rms(x, g1)`: `T × D`.
2. `Q, K, V`: `T × D` each, split to `H × T × d`.
3. Scores `H × T × T`, causal mask, stable softmax, `P @ V`: `H × T × d`.
4. Merge to `T × D`, project with `wo`, **add to `x`**.
5. `n2 = rms(h, g2)`, SwiGLU, **add to `h`**.

The first test turns both branches off (zero `wo` and a zero gate, since `silu(0) = 0`) and checks that the residual
stream passes through untouched: a cheap structural test that catches a missing residual or a norm applied to the
stream itself. The last test has one token, which can only attend to itself, so its attention output is just its own
value vector projected.

#### Pitfalls

- Splitting heads with `reshape(H, T, d)`: right shape, wrong numbers. Comparing the one-head and two-head results is
  how you catch it (they must differ, and the one-head result must match single-head attention).
- Normalizing the residual stream in place, so that the addition uses the normalized `x`.
- Softmax over the wrong axis (queries instead of keys): the rows of `P` must sum to 1.

**Interview focus:** shapes at every step, the two residual additions, the causal mask.

**Follow-ups:** Where does RoPE go? (On `Q` and `K` after the split.) What would you cache for decoding? (`K` and `V`
per layer, `H × T × d` each.) What changes for training? (Dropout, and saving activations for backward.)
