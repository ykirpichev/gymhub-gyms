# Normalization has two modes

```python
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(5, 2, (64, 3))                          # 64 examples, 3 features

batch_norm = (x - x.mean(axis=0)) / x.std(axis=0)      # one mean per feature
layer_norm = (x - x.mean(axis=1, keepdims=True)) / x.std(axis=1, keepdims=True)
print("BatchNorm feature means", np.abs(batch_norm.mean(axis=0)).round(6))

one = x[:1]
print("one example, BatchNorm:", (one - one.mean(axis=0)))
print("one example, LayerNorm unchanged:", np.allclose(layer_norm[0], (one[0] - one.mean()) / one.std()))
```

The program prints:

```text
BatchNorm feature means [0. 0. 0.]
one example, BatchNorm: [[0. 0. 0.]]
one example, LayerNorm unchanged: True
```

All of these layers subtract a mean, divide by a standard deviation, then apply a learned scale and shift. They differ in **what they average over**:

| Layer | Statistics over | Used in |
|---|---|---|
| BatchNorm | the batch and the positions, per channel | CNNs with large batches |
| GroupNorm | groups of channels of one example | detection, small batches |
| LayerNorm | the features of one token | transformers |
| RMSNorm | the same, without the mean | most recent LLMs |

BatchNorm can't use batch statistics for a single example at inference, so it keeps a **running average** from training. That makes it behave differently in the two modes. Forget `model.eval()` and a prediction depends on what else is in the batch.
