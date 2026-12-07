#!/bin/bash
set -e
cat > /app/planner/capacity.py <<'PY'
"""How many sequences fit in a GPU's KV cache. See CAPACITY.md for the rules."""
from fractions import Fraction

DTYPE_BYTES = {"fp32": 4, "bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "int4": Fraction(1, 2)}
GIB = 2 ** 30
BLOCK = 16


def max_concurrent_sequences(cfg, gpu_mem_gib, context_len, weight_dtype="bf16", kv_dtype="bf16",
                             reserve_frac=0.1):
    layers = cfg["num_hidden_layers"]
    heads = cfg["num_attention_heads"]
    kv_heads = cfg.get("num_key_value_heads") or heads
    head_dim = cfg.get("head_dim") or cfg["hidden_size"] // heads
    usable = (Fraction(str(gpu_mem_gib)) * GIB * (1 - Fraction(str(reserve_frac)))
              - cfg["num_params"] * DTYPE_BYTES[weight_dtype])
    if usable <= 0:
        return 0
    per_token = 2 * layers * kv_heads * head_dim * DTYPE_BYTES[kv_dtype]
    blocks = -(-context_len // BLOCK)
    per_seq = per_token * blocks * BLOCK
    return int(usable // per_seq)
PY
