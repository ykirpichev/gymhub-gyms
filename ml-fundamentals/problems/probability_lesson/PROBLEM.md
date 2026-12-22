# Every loss assumes a noise model

```python
import numpy as np

p = np.array([0.7, 0.2, 0.1])                          # the data
q = np.array([0.5, 0.3, 0.2])                          # the model

entropy = -np.sum(p * np.log(p))
cross_entropy = -np.sum(p * np.log(q))
forward = np.sum(p * np.log(p / q))
reverse = np.sum(q * np.log(q / p))

assert np.isclose(cross_entropy, entropy + forward)
print(f"KL(p||q) = {forward:.4f}, KL(q||p) = {reverse:.4f}")
```

The program prints `KL(p||q) = 0.0851, KL(q||p) = 0.0920`.

Take the negative log of a likelihood and drop the constants:

| You assume | Loss |
|---|---|
| Gaussian noise with fixed variance | squared error |
| Laplace noise | absolute error |
| a yes/no label with probability `sigmoid(z)` | binary cross-entropy |
| one class out of K, softmax | cross-entropy |
| a count, Poisson with rate `exp(z)` | `exp(z) − y·z` |

So squared error is a bad fit for counts and for heavy-tailed targets: it assumes that large errors hardly ever happen.

Cross-entropy = the **entropy** of the data (which no model can remove) + the **KL divergence** from the data to the model. Training lowers only the second part.

KL isn't symmetric, and the direction matters when the model can't match the data. Fitting one Gaussian to two separate modes, `KL(data‖model)`, which is maximum likelihood, spreads over both modes and the gap between them. `KL(model‖data)` settles on one mode. Variational inference and the KL penalty in RLHF use the second direction.
