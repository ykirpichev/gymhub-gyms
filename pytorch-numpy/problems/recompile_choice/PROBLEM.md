# What triggers a recompile?

Start with `f = torch.compile(lambda x: x.sin() + 1, dynamic=False)` and a fresh cache. Its first input is a contiguous `(8, 16)` float32 CUDA tensor without gradients. With the usual float32 default, which **next** calls fail an input guard and need a new graph? Treat each call independently. **Select all that apply.**
