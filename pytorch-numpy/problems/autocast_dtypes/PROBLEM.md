# What runs in which dtype?

Inside `with torch.autocast("cuda", dtype=torch.float16):`, the inputs are FP32 tensors on the GPU unless stated otherwise. Match each operation with the dtype of its output.
