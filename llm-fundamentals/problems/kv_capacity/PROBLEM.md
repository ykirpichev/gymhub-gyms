# How many sequences fit?

Return the largest number of sequences of `context` tokens whose KV caches fit on a GPU.

- `mem_bytes`: the GPU memory; `util`: the fraction an engine may use (e.g. 0.9);
- `weight_bytes`: the model's weights on this GPU;
- `layers`, `kv_heads`, `head_dim`, `kv_bytes`: the cache shape and bytes per element;
- `context`: tokens per sequence.

KV bytes per token are `2 · layers · kv_heads · head_dim · kv_bytes`. Return
`floor((mem_bytes · util − weight_bytes) / (kv_bytes_per_token · context))`, or `0` if the weights do not leave room.
