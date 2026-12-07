# KV cache per token

A model has 32 layers, 8 key-value heads (grouped-query attention) of dimension 128, and stores its KV cache in BF16
(2 bytes per value). The server sets aside 40 GiB of GPU memory for the KV cache. How many tokens fit, across all
requests?
