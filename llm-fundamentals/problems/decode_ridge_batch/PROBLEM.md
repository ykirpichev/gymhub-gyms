# Where decode becomes compute-bound

A decode step with batch `B` performs `2·N·B` FLOPs and reads the `2·N` bytes of BF16 weights (ignore the KV cache). An
H100 offers 989 TFLOP/s and 3.35 TB/s. Above roughly which batch size does the step stop being memory-bound?
