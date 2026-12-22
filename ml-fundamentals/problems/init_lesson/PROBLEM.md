# Keep the signal alive

```python
import numpy as np

rng = np.random.default_rng(0)
for name, variance in (("1/n", 1 / 256), ("2/n (He)", 2 / 256), ("3/n", 3 / 256)):
    x = rng.normal(size=(64, 256))
    for _ in range(30):
        x = np.maximum(0, x @ rng.normal(0, np.sqrt(variance), (256, 256)))
    print(f"{name:9} size after 30 layers: {np.sqrt(np.mean(x ** 2)):.2g}")
```

The program prints:

```text
1/n       size after 30 layers: 2.2e-05
2/n (He)  size after 30 layers: 0.7
3/n       size after 30 layers: 3.6e+02
```

A layer with `n` inputs and weight variance `s` multiplies the variance of the signal by `n·s`. ReLU removes half of its second moment. Any factor other than 1 is raised to the power of the depth, for activations on the way forward and for gradients on the way back.

- **He**: variance `2/fan_in`, for ReLU.
- **Xavier**: variance `2/(fan_in + fan_out)`, for tanh and linear layers.
- **GPT-2** also scales the last projection of each residual branch by `1/√(2L)` for `L` blocks, because `2L` branches add up in the residual stream.

The formulas assume a plain stack of layers with inputs of variance 1. When the architecture is odd, measure instead: run one batch through the network and rescale each layer.
