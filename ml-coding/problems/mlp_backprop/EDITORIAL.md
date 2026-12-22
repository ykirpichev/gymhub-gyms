#### The idea
Backpropagation is the chain rule applied layer by layer, from the loss back. Keep what the forward pass produced
(`z1`, `h`, the log-probabilities) and walk the graph in reverse:

```mermaid
flowchart RL
    L["loss"] -->|"softmax − onehot, / N"| G["dlogits (N×C)"]
    G -->|"hᵀ @ dlogits"| W2["dW2, db2 = sum rows"]
    G -->|"dlogits @ W2ᵀ"| H["dh (N×H)"]
    H -->|"× (z1 > 0)"| Z["dz1"]
    Z -->|"Xᵀ @ dz1"| W1["dW1, db1 = sum rows"]
```

Two facts carry most of the work: the gradient of mean cross-entropy over softmax is `(softmax − onehot) / N`, and
ReLU passes the gradient through where its input was positive and blocks it elsewhere. Each gradient has its
parameter's shape, which is a quick check on every transpose.

#### A solution
```python
import numpy as np
from numpy.typing import NDArray


def solve(
    X: list[list[float]],
    y: list[int],
    W1: list[list[float]],
    b1: list[float],
    W2: list[list[float]],
    b2: list[float],
) -> tuple[float, NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    features = np.asarray(X, dtype=np.float64)
    targets = np.asarray(y, dtype=np.int64)
    hidden_w, hidden_b, output_w, output_b = (np.asarray(a, dtype=np.float64) for a in (W1, b1, W2, b2))
    n = features.shape[0]

    # Forward, keeping what the backward pass needs.
    z1 = features @ hidden_w + hidden_b
    h = np.maximum(z1, 0.0)
    logits = h @ output_w + output_b
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = float(-log_probs[np.arange(n), targets].mean())

    # Backward.
    dlogits = np.exp(log_probs)
    dlogits[np.arange(n), targets] -= 1.0
    dlogits /= n
    dW2 = h.T @ dlogits
    db2 = dlogits.sum(axis=0)
    dh = dlogits @ output_w.T
    dz1 = dh * (z1 > 0)  # ReLU'(0) = 0
    dW1 = features.T @ dz1
    db1 = dz1.sum(axis=0)
    return loss, dW1, db1, dW2, db2
```

#### What it costs
The backward pass costs about twice the forward: each matmul `A @ B` in the forward needs two in the backward (one for
each input's gradient). Memory is the activations you kept, `O(N·(H + C))` here, which is what activation
checkpointing trades for recomputation in big models.

#### Pitfalls
- Forgetting the `1/N`: gradients are `N` times too large.
- `ReLU'(0) = 1`: harmless in practice, wrong against this spec.
- Computing softmax without subtracting the max: logits in the thousands overflow.
- Shape bugs: `db1` must be `(H,)`, so sum `dz1` over the batch axis, not the hidden one.
- Checking the result only by eye. A finite-difference check on a few entries catches sign and transpose errors fast.

#### Follow-up answers

- **How would you check your gradients numerically?** Compare with `(L(w + h) - L(w - h)) / 2h` in float64 with `h` near `1e-5`. For many parameters, check the derivative along a random direction. Avoid points where a ReLU input is near 0.
- **What changes with a sigmoid hidden layer instead of ReLU, and why do deep sigmoid networks train slowly?** The hidden derivative becomes `a(1 - a)`, at most 0.25. Each layer multiplies the gradient by it, so early layers in a deep network receive almost nothing.
- **How does the memory for activations scale with batch size and depth?** Linearly in both, because the backward pass needs the activations of every layer. Checkpointing stores only some layers and recomputes the others.
