# When a few targets are garbage

```python
import numpy as np

minutes = np.array([21.0, 24.0, 22.0, 25.0, 23.0, 960.0])   # one order was never closed

center = minutes.mean()
for _ in range(50):
    r = np.abs(minutes - center)
    weight = np.minimum(1.0, 2.0 / np.maximum(r, 1e-12))     # full weight within 2 minutes
    center = np.sum(weight * minutes) / np.sum(weight)

print(f"mean {minutes.mean():.1f}  median {np.median(minutes):.1f}  huber {center:.1f}")
```

The program prints `mean 179.2  median 23.5  huber 23.5`.

The mean minimizes squared error, and squaring gives one absurd row more influence than the other five together. The median minimizes absolute error. The **Huber loss** is quadratic for residuals up to `δ` and linear beyond, so it averages the good rows and limits the pull of the bad ones.

Its derivative is `r` for small residuals and `±δ` for large ones. That equals `weight · r` with `weight = min(1, δ/|r|)`, so each step is a **weighted** least-squares fit whose weights come from the previous residuals. The method is called iteratively reweighted least squares (IRLS).

Look at an outlier before you suppress it. Here 960 is a logging bug; in fraud data, the extreme row is the one you are looking for.
