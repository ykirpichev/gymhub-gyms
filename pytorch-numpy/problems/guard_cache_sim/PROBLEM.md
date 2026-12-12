# Simulate the guard cache

A service keeps compiling at new sequence lengths. Replay its requests and separate the calls that compiled, reused a graph or fell back to Python.

Model a compiled function with one tensor input. Each call is `[shape, dtype]`, like `[[8, 16], "float32"]`. The cache holds **entries**, each with a dtype and a pattern: one value per dimension, either a fixed size or `-1` for a dynamic dimension.

For each call, in order:

1. **Track sizes.** For each rank (number of dimensions), remember the sizes of the first call with that rank. If this call's size in dimension `d` differs from the remembered one, dimension `d` becomes **dynamic** for that rank, for good.
2. **Look up.** The call hits an entry if the dtype matches, the rank matches, and every fixed dimension of the entry equals the call's size. A hit runs the cached graph.
3. **Compile.** On a miss, if the cache already holds `limit` entries, the call runs **eagerly** and nothing is added. Otherwise a new entry is added: same dtype, and for each dimension `-1` if that dimension is currently dynamic for this rank, else the call's size.

Write `solve(calls, limit)` returning `[compiles, eager_calls, entries]`, where `entries` lists the cache in the order entries were added, each as `[dtype, pattern]`.

```
solve([[[8, 16], "float32"], [[8, 16], "float32"], [[4, 16], "float32"], [[2, 16], "float32"], [[8, 16], "float16"]], 8)
->  [3, 0, [["float32", [8, 16]], ["float32", [-1, 16]], ["float16", [-1, 16]]]]
```

The second call hits. The third differs in dimension 0, which becomes dynamic, and compiles a graph for any batch size. The fourth hits it. The last call is a new dtype; dimension 0 is already dynamic for rank 2, so its entry is dynamic too.

This is a simplified model of TorchDynamo (the real one also guards strides, devices and Python values, and tracks sizes per input), but it reproduces the behaviour you see in logs.

#### What interviewers look for

- Separating the two pieces of state: which dimensions have been seen to vary, and which graphs exist.
- Checking the limit only on a miss: hits never count against it.

#### Follow-ups

- Why does the first call specialize instead of compiling a dynamic graph straight away?
- With the limit at 8 and lengths drawn uniformly from 1 to 512, what happens if dimension tracking is turned off?
- How would padding to multiples of 64 change the number of compiles?
