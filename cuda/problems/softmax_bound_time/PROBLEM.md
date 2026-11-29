# The softmax bound

A fused FP32 softmax runs on an `8192 × 4096` matrix on a GPU whose measured copy bandwidth is 800 GB/s (1 GB = 10⁹
bytes). What is the best possible time, in milliseconds?
