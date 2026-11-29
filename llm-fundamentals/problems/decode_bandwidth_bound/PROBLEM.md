# Decode speed at batch size one

A 70B-parameter model with BF16 weights runs on one GPU with 3.35 TB/s of memory bandwidth (assume it fits). Ignoring
the KV cache, what is the upper bound on tokens per second at batch size 1?
