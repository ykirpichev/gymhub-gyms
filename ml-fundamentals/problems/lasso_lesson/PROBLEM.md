# Exact zeros with L1

```python
def ridge_1d(c, lam):
    return c / (1 + lam)                                # minimizes (w - c)^2 / 2 + lam * w^2 / 2


def lasso_1d(c, lam):
    return max(abs(c) - lam, 0) * (1 if c > 0 else -1)  # minimizes (w - c)^2 / 2 + lam * |w|


for c in (3.0, 0.4, -0.9):
    print(f"{c:5} -> ridge {ridge_1d(c, 0.5):.2f}  lasso {lasso_1d(c, 0.5):+.2f}")
```

The program prints:

```text
  3.0 -> ridge 2.00  lasso +2.50
  0.4 -> ridge 0.27  lasso +0.00
 -0.9 -> ridge -0.60  lasso -0.40
```

Ridge shrinks in proportion, so nothing reaches zero. The slope of `|w|` stays at 1 all the way down to zero, so a coefficient whose evidence is weaker than `λ` is removed. The function is called the **soft threshold**.

With many features there is no closed form, but one coefficient at a time there is. **Coordinate descent** freezes all weights except `w_j`, computes how much column `j` explains of what the others leave unexplained, applies the soft threshold and moves on. Sweep over the columns until nothing changes.

With two nearly identical columns the lasso keeps one, somewhat arbitrarily. Ridge splits the weight between them. The elastic net combines both penalties.
