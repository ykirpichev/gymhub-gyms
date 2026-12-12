# Which lines break the graph?

Trace each line independently in a `torch.compile` forward pass with `fullgraph=False` and scalar output capture **disabled**. Assume `x` is a contiguous float matrix, `loss` is a scalar tensor, and every computed result is used. Which lines split the graph? **Select all that apply.**
