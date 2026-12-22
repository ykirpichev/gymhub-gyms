# Soft clusters and log-space arithmetic

```python
import numpy as np

x = np.array([-1.2, -0.8, -1.0, 2.9, 3.1, 3.3, 3.0])
weight, mean, var = np.array([0.5, 0.5]), np.array([0.0, 1.0]), np.array([1.0, 1.0])

for _ in range(20):
    log_joint = np.log(weight) - 0.5 * (np.log(2 * np.pi * var) + (x[:, None] - mean) ** 2 / var)
    top = log_joint.max(axis=1, keepdims=True)
    log_total = top + np.log(np.exp(log_joint - top).sum(axis=1, keepdims=True))
    share = np.exp(log_joint - log_total)              # E step: who is responsible for each point
    size = share.sum(axis=0)                           # M step: weighted averages
    weight, mean = size / len(x), share.T @ x / size
    var = np.array([share[:, k] @ (x - mean[k]) ** 2 for k in range(2)]) / size

print("weights", weight.round(3), "means", mean.round(3))
print("naive density 50 sigma away:", np.exp(-0.5 * 50.0 ** 2))
```

The program prints:

```text
weights [0.429 0.571] means [-1.     3.075]
naive density 50 sigma away: 0.0
```

A **Gaussian mixture** gives each point a share of every cluster instead of one label. **EM** alternates: compute the shares with the current parameters, then refit each Gaussian with those shares as weights. The likelihood never goes down, but the result depends on the start.

The densities of far points underflow to 0 for every component, and `0/0` turns the whole model into `nan`. Subtracting the row maximum before `exp` avoids it. The same trick appears in softmax, attention and hidden Markov models.

A component that collapses onto a single point gets variance 0 and infinite likelihood. Implementations add a small floor to every variance.
