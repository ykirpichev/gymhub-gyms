# Grouped-query causal attention

A decoder shares key and value heads to reduce cache memory. Map each query head to the correct group and mask future positions.

Compute causal grouped-query attention.

- `q`: `Hq × T × d` (one sequence, `Hq` query heads).
- `k`, `v`: `G × T × d`, with `Hq % G == 0`.

Query head `h` uses key/value head `h // (Hq // G)`. For each head, scores are `q k^T / sqrt(d)`, position `t` may only
attend to positions `≤ t`, the softmax is over keys and must be stable, and the output is the weighted sum of values.
Return the `Hq × T × d` output.
