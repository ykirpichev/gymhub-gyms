# Bayes with counts

```python
items = {"A": (3, 3), "B": (90, 100), "C": (1, 4)}     # name: (clicks, views)
a, b = 2, 8                                            # prior: about 20%, worth 10 views

for name, (clicks, views) in items.items():
    raw = clicks / views
    posterior = (a + clicks) / (a + b + views)
    print(f"{name}: raw {raw:.2f}  posterior {posterior:.2f}")
```

The program prints:

```text
A: raw 1.00  posterior 0.38
B: raw 0.90  posterior 0.84
C: raw 0.25  posterior 0.21
```

Three clicks out of three isn't better evidence than 90 out of 100. **Bayes' rule** says posterior ∝ likelihood × prior. For a click rate with a `Beta(a, b)` prior the posterior is `Beta(a + clicks, b + misses)`, so the prior acts like `a + b` views you have already seen.

**Maximum likelihood** (MLE) picks the parameter that makes the data most probable: the raw rate. **MAP** maximizes the posterior instead. On model weights, a Gaussian prior turns into an L2 penalty and a Laplace prior into L1, so choosing `λ` is choosing how strongly you believe that weights are small. With enough data the likelihood outweighs any fixed prior.

**Naive Bayes** multiplies one likelihood per feature as if the features were independent given the class. The ranking is often good. The probabilities are not, because correlated features are counted twice.
