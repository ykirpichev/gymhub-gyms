# FP32 master weights

Simulate SGD on one scalar weight, two ways, for a list of gradients `grads`:

- **FP16 only**: the weight is an `np.float16`. Each step computes `w = np.float16(w - np.float16(lr * g))`, with `lr * g` computed in float64 and then cast.
- **FP32 master**: the weight is an `np.float32`. Each step computes `w = np.float32(w - np.float32(lr * g))`. The model would read `np.float16(w)` in its forward pass.

Write `solve(w0, grads, lr)` returning `[fp16_only, master, master_as_fp16]` as Python floats: the final FP16 weight, the final FP32 master weight, and the master cast to FP16.

```
solve(1.0, [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01], 0.01)
->  [1.0, 0.99899983, 0.9990234375]
```

Each update is $10^{-4}$, but FP16 numbers just below 1 are $2^{-11} \approx 4.9 \times 10^{-4}$ apart, so every FP16 update rounds back to 1.

#### What interviewers look for

- Knowing that the update `lr * g` is often thousands of times smaller than the weight.
- Explaining why the master copy fixes it: FP32's gap near 1 is $6 \times 10^{-8}$.

#### Follow-ups

- Where does the memory for master weights come from, and how does ZeRO shard it?
- What is stochastic rounding, and how does it let "pure BF16" training work without a master copy?
- Does the same problem affect Adam's `m` and `v`?
