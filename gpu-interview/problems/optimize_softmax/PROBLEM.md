# Make this softmax kernel fast

A CUDA kernel computes softmax on a `rows × cols` FP32 matrix. Each thread processes one row in three passes to find the maximum, sum the exponentials and write the output. Explain how you would optimize the kernel for `rows = 4096, cols = 4096`, step by step.
