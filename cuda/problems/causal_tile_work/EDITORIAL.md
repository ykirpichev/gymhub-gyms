#### Idea
Enumerate the tile pairs up to the diagonal and add up what each computes. For square tiles of size `b` dividing `T`
there are `n (n + 1) / 2` visited pairs with `n = T / b`, of which `n` are diagonal, and the efficiency is
`(T + 1) / (T + b)`.

#### What the numbers say
For `T = 2048`: tiles of 16 use 99.3% of what they compute, tiles of 64 use 97.0%, tiles of 128 use 94.2%. The waste
from large tiles is small next to what they buy in Tensor Core throughput and fewer rescales, which is why production
kernels use large tiles and simply mask the diagonal ones. The count that matters more is **visited**: a kernel that
visits every pair and masks afterwards does `n²` pairs instead of `n (n + 1) / 2`, almost twice the work.

For short sequences the picture changes: with `T = 128` and tiles of 64 a third of the computed scores are masked.
Decoding with a KV cache is the limit of this: one query row, no mask at all.

#### Pitfalls
- Using `k0 < q0` as the visit test: the diagonal tile itself must be visited, because each token attends to itself.
- Counting a pair as diagonal when `k1 == q0`: that entry is the token itself, which is allowed.
- Forgetting to clip the last tiles when the sizes do not divide `T`.
