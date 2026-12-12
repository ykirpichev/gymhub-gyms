# What runs in which dtype?

Inside `with torch.autocast("cuda", dtype=torch.float16):`, match each out-of-place operation to its result dtype. Floating inputs are FP32 CUDA tensors unless labeled otherwise. Class targets are `torch.long` indices and the operands of `+` have equal shape. An option may be used more than once.
