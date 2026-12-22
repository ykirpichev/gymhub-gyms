# Generative-AI building blocks

Each exercise here is a formula of one line. The work is in shapes, signs and overflow. This program runs three of them.

```python
import numpy as np

# LoRA: y = x W^T + (alpha / r) x A^T B^T
rng = np.random.default_rng(0)
d_in, d_out, r, alpha = 12, 8, 2, 4
W, A, B = rng.normal(size=(d_out, d_in)), rng.normal(size=(r, d_in)), np.zeros((d_out, r))
x = rng.normal(size=(3, d_in))
print("unchanged at the start:", np.allclose(x @ W.T, x @ W.T + alpha / r * x @ A.T @ B.T))
print("trainable:", A.size + B.size, "of", W.size)

# DPO: -log sigmoid(z), computed two ways
z = -800.0
with np.errstate(over="ignore", divide="ignore"):
    print("naive:", -np.log(1 / (1 + np.exp(-z))), " stable:", np.logaddexp(0, -z))

# Classifier-free guidance
with_prompt, without = np.array([1.0, 2.0]), np.array([0.5, 2.5])
print("guided, w = 3:", without + 3 * (with_prompt - without))
```

The program prints:

```text
unchanged at the start: True
trainable: 40 of 96
naive: inf  stable: 800.0
guided, w = 3: [2. 1.]
```

#### The formulas

| Exercise | Formula | Typical mistake |
|---|---|---|
| LoRA | $xW^\top + b + \frac{\alpha}{r}\,xA^\top B^\top$ | forming $BA$ in the forward pass, or losing the scale |
| Contrastive loss | cross-entropy of $S = QK^\top/\tau$ with target $i$ for row $i$ | normalizing only one side |
| Retrieval | top $k$ by cosine | ties and zero vectors |
| DPO | $\operatorname{softplus}(-\beta(\Delta_w - \Delta_l))$, with $\Delta = \log\pi - \log\pi_\text{ref}$ | a sign |
| Guidance | $\epsilon_u + w(\epsilon_c - \epsilon_u)$ | swapping the two predictions |

#### Why they look like this

- LoRA starts with $B = 0$, so the first step begins at the pretrained model. $A$ must not also be 0, or neither would get a gradient.
- In a contrastive batch, the other rows are the negatives. A larger batch gives more of them for free.
- DPO needs the frozen reference to measure how far the policy moved. $\beta$ sets how strongly it is held back.
- Guidance with $w = 1$ is the plain conditional model. Larger values follow the prompt more closely and give less variety.

**Constrained decoding** belongs here too. It masks the logits, so that the output is valid by construction instead of by request.
