# More parameters than data

```python
import numpy as np

A = np.array([[1.0, 1.0, 0.0], [0.0, 1.0, 1.0]])       # 2 equations, 3 unknowns
y = np.array([2.0, 2.0])

small = np.linalg.lstsq(A, y, rcond=None)[0]
large = small + 10 * np.array([1.0, -1.0, 1.0])        # A @ [1, -1, 1] = 0
for name, w in (("lstsq", small), ("another", large)):
    print(name, w.round(2), "error", np.abs(A @ w - y).max().round(6), "norm", np.linalg.norm(w).round(2))
```

The program prints:

```text
lstsq [0.67 1.33 0.67] error 0.0 norm 1.63
another [10.67 -8.67 10.67] error 0.0 norm 17.4
```

With more parameters than equations, infinitely many weights fit the data exactly. `lstsq` returns the one with the smallest norm. Gradient descent started from 0 ends at the same one. Nobody asked for a small solution; the algorithm prefers it. This is **implicit regularization**.

It explains a curve that contradicts the textbook U-shape. As a model grows, the test error first falls, then **peaks** where the model can just barely fit every training row, because there is about one such fit and it has to bend around every noisy label. Beyond that point there are many exact fits, and the smallest one is smooth, so the error falls again: **double descent**.

A little explicit regularization flattens the peak.
