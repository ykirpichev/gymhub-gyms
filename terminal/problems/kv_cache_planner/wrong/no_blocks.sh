#!/bin/bash
# Wrong: every rule except the 16-token block rounding.
cat > /app/planner/capacity.py <<'PY'
DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": 0.5}


def max_concurrent_sequences(cfg, gpu_mem_gib, context_len, weight_dtype="bf16", kv_dtype="bf16", reserve_frac=0.1):
    heads = cfg["num_attention_heads"]
    kv = cfg.get("num_key_value_heads") or heads
    hd = cfg.get("head_dim") or cfg["hidden_size"] // heads
    usable = gpu_mem_gib * 2 ** 30 * (1 - reserve_frac) - cfg["num_params"] * DTYPE_BYTES[weight_dtype]
    per_seq = 2 * cfg["num_hidden_layers"] * kv * hd * DTYPE_BYTES[kv_dtype] * context_len
    return max(0, int(usable // per_seq))
PY
