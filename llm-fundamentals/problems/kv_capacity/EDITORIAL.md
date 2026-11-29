#### Approach

Bytes per token, free memory after the weights, one floor. The fifth test is the per-GPU view of a 70B replica with
tensor parallelism of degree 4: each GPU holds a quarter of the weights **and** a quarter of the KV heads (8 become 2),
so the cache per GPU shrinks with the degree too, and the replica's concurrency is the per-GPU result.

The numbers to remember: at 4k context an 8B model fits about a hundred concurrent sequences per 80 GB GPU; at 32k,
about a dozen. Cache precision and GQA ratio are first-order levers on concurrency, and therefore on cost per token.

**Interview focus:** the per-token formula, and what long context does to concurrency.
