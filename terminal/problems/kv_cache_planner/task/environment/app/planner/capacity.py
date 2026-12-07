"""How many sequences fit in a GPU's KV cache. See CAPACITY.md for the rules."""

DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5}


def max_concurrent_sequences(cfg, gpu_mem_gib, context_len, weight_dtype="bf16", kv_dtype="bf16",
                             reserve_frac=0.1):
    layers = cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    head_dim = cfg["hidden_size"] // heads
    usable = gpu_mem_gib * 1e9 * (1 - reserve_frac) - cfg["num_params"] * DTYPE_BYTES[weight_dtype]
    per_token = 2 * layers * heads * head_dim * DTYPE_BYTES[kv_dtype]
    per_seq = per_token * context_len
    return max(0, int(usable // per_seq))
