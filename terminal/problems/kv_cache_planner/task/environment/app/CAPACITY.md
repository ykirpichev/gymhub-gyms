# KV-cache capacity rules

`max_concurrent_sequences(cfg, gpu_mem_gib, context_len, weight_dtype="bf16", kv_dtype="bf16",
reserve_frac=0.1)` answers: on one GPU, how many sequences of `context_len` tokens can be served at
once? `cfg` is a model config (keys as in `models/*.json`).

1. **Bytes per element**: fp32 4, bf16 2, fp16 2, fp8 1, int8 1, int4 0.5.
2. **Memory** is in GiB (2^30 bytes). The engine keeps `reserve_frac` of it for activations and the
   CUDA context; the weights take `num_params x bytes(weight_dtype)` of the rest:
   `usable = gpu_mem_gib x 2^30 x (1 - reserve_frac) - num_params x bytes(weight_dtype)`.
3. **Shape**: `num_key_value_heads` defaults to `num_attention_heads` when absent or null (no grouped-query
   attention); `head_dim` defaults to `hidden_size // num_attention_heads` when absent or null.
4. **Per token**, every layer stores one key and one value vector per KV head:
   `2 x num_hidden_layers x num_key_value_heads x head_dim x bytes(kv_dtype)`.
5. **Paged cache**: memory is handed out in blocks of 16 tokens, so a sequence holds
   `ceil(context_len / 16)` blocks, whole.
6. The answer is how many whole sequences fit in `usable`, and 0 when the weights alone do not fit.
