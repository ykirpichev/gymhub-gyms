# Prefill time

An 8B-parameter model prefills a 2,000-token prompt on an H100 (989 TFLOP/s dense BF16) at 50% utilization. Using
`2 · N · P` FLOPs and ignoring attention, how many milliseconds does the prefill take?
