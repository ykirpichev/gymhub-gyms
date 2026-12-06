# Mixed precision, bit by bit

Training in 16-bit floats halves activation memory and runs matmuls on Tensor Cores at several times the FP32 rate. It also gives you fewer bits, and knowing exactly which bits is what separates "it trains" from "it diverged at step 40,000".

#### The formats

| format | exponent bits | mantissa bits | largest finite | gap above 1 (ε) | smallest normal |
|---|---|---|---|---|---|
| FP32 | 8 | 23 | $3.4 \times 10^{38}$ | $2^{-23} \approx 1.2 \times 10^{-7}$ | $1.2 \times 10^{-38}$ |
| TF32 (matmul inputs only) | 8 | 10 | as FP32 | $2^{-10}$ | as FP32 |
| BF16 | 8 | 7 | $3.4 \times 10^{38}$ | $2^{-7} \approx 0.0078$ | $1.2 \times 10^{-38}$ |
| FP16 | 5 | 10 | 65504 | $2^{-10} \approx 0.00098$ | $6.1 \times 10^{-5}$ |

The exponent bits set the **range**, the mantissa bits the **precision**. FP16 is more precise than BF16 but tops out at 65504, and anything below about $6 \times 10^{-8}$ (its smallest subnormal) becomes zero. BF16 has FP32's range with only 8 significant bits, so between 256 and 512 it can only represent even numbers. Move the value below and watch each format round it:

```widget
formats value=0.1
```

The gap between neighbouring numbers grows with the magnitude: a 16-bit number near 1000 is only accurate to about 0.5 (FP16) or 4 (BF16). An update much smaller than half the gap is rounded away entirely. That one fact explains loss scaling, master weights and FP32 accumulation.

#### autocast

`torch.autocast(device_type="cuda", dtype=torch.bfloat16)` does not convert your model. Inside the block, each operation picks its own dtype:

- **Low precision**: matmuls, `linear`, convolutions, `bmm`, `baddbmm`: the operations that run on Tensor Cores and dominate the time.
- **FP32**: operations that need range or precision: `softmax`, `log_softmax`, `layer_norm`, `group_norm`, `exp`, `log`, `pow`, `sum`, `cumsum`, `norm` and the losses (`mse_loss`, `cross_entropy`, `binary_cross_entropy_with_logits`).
- **Everything else** runs in the widest dtype of its inputs: adding an FP16 tensor to an FP32 one gives FP32.

The parameters stay FP32 ("master weights"); autocast casts them to 16 bits on the fly and caches the cast inside the block. The gradients reaching the parameters are FP32, and the optimizer updates FP32 weights. Only the forward and backward of the heavy operations run in 16 bits.

#### Loss scaling (FP16 only)

Many gradients in a deep network are smaller than FP16's smallest subnormal and would flush to zero. A `GradScaler` multiplies the loss by a scale `S` (65536 to start) so every gradient is `S` times larger during backward, then divides the gradients by `S` before the optimizer uses them. If any gradient overflowed to `inf` or `NaN`, the step is **skipped** and `S` is halved; after 2000 steps in a row without overflow, `S` is doubled. The scale settles near the largest value that does not overflow.

```python
scaler = torch.amp.GradScaler("cuda")
with torch.autocast("cuda", dtype=torch.float16):
    loss = loss_fn(model(x), y)
scaler.scale(loss).backward()
scaler.unscale_(optimizer)                    # before anything reads the gradients
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
scaler.step(optimizer)                        # skips the step on inf/NaN
scaler.update()                               # adjusts S
```

BF16 has FP32's exponent range, so gradients do not underflow and no scaler is needed. That is the main reason BF16 replaced FP16 for training on hardware that has it (A100 and later).

#### Where precision is lost anyway

- **Accumulations.** Summing many 16-bit numbers in a 16-bit accumulator stalls once the total is large compared with each term. Tensor Cores and reductions accumulate in FP32 for this reason; your own code should too.
- **Weight updates.** `w - lr * g` with `lr * g` far below half of `w`'s gap does nothing in 16 bits. Hence FP32 master weights, even in "pure BF16" recipes, or stochastic rounding.
- **Optimizer state.** Adam's second moment `v` holds squared gradients, which underflow in FP16; keep optimizer state in FP32.

#### TF32

On Ampere and later GPUs, FP32 matmuls can run on Tensor Cores with TF32 inputs (10 mantissa bits) and FP32 accumulation. `torch.set_float32_matmul_precision("high")` allows it; `"highest"` keeps full FP32. It is a free speed-up for most training and a source of surprise in numerical tests that compare with tight tolerances.

> [!NOTE]
> FP8 (E4M3 and E5M2) goes further: per-tensor or per-block scale factors, because the range is tiny. The CUDA course's low-precision tracks cover it.
