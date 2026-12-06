# What triggers a recompile?

`f = torch.compile(g)`. The first call is `f(x)` with `x` a `float32` CUDA tensor of shape `(8, 16)`. Which of these **next** calls (each considered on its own, right after the first one) cause a recompile? **Select all that apply.**
