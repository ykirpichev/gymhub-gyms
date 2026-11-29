#### Approach

Expand the key and value heads with `np.repeat(…, Hq // G, axis=0)`: head `h` of the result is group `h // (Hq // G)`,
exactly the mapping in the statement. Then it is ordinary batched causal attention: one `H × T × T` score tensor,
`-inf` above the diagonal, a max-subtracted softmax, and a batched product with `V`.

`np.tile` instead of `np.repeat` is the bug to watch: it gives head `h` group `h % G`, which has the right shapes and
the wrong grouping.

#### At scale

Real kernels never materialize the repeated keys: each query head reads its group's keys directly, which is the point
of GQA (the cache and its bandwidth shrink by `Hq / G`). The diagonal row of the mask is never fully masked, so the
softmax never sees a row of only `-inf`; with left padding it can, and implementations then special-case it to zeros.

**Interview focus:** the head-to-group mapping, the mask, and stability.
