# Time of a ring all-reduce

Estimate the time of a ring all-reduce of `size_bytes` over `gpus` GPUs with link bandwidth `bandwidth` (bytes/s per
GPU) and per-message latency `latency` (seconds). The ring takes `2 · (gpus − 1)` steps; in each, every GPU sends one
chunk of `size_bytes / gpus` bytes. So

`time = 2 · (gpus − 1) · (latency + size_bytes / gpus / bandwidth)`.

Return the time in milliseconds (`0.0` for a single GPU).
