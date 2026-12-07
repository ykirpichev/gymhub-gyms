#!/bin/bash
# Wrong: fixes grouped-query attention only (still GB, still ignores head_dim and blocks).
sed -i 's/    heads = cfg\["num_attention_heads"\]/    heads = cfg.get("num_key_value_heads") or cfg["num_attention_heads"]/' /app/planner/capacity.py
sed -i 's#    head_dim = cfg\["hidden_size"\] // heads#    head_dim = cfg["hidden_size"] // cfg["num_attention_heads"]#' /app/planner/capacity.py
