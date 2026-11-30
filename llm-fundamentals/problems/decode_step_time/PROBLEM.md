# The time of one decode step

Estimate the time of one decode step with the roofline model. Inputs:

- `n_params`, `bytes_per_param`: the weights;
- `kv_bytes_per_token`: KV-cache bytes per token of context (all layers);
- `batch`, `context`: sequences in the step and the context length of each;
- `bandwidth` (bytes/s) and `peak` (FLOP/s).

The step reads `n_params · bytes_per_param + batch · context · kv_bytes_per_token` bytes and performs
`2 · n_params · batch` FLOPs. Its time is the larger of bytes / bandwidth and FLOPs / peak. Return
`[milliseconds, "memory"]` or `[milliseconds, "compute"]`, naming the larger term (`"memory"` on a tie).
