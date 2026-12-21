# Perfect predictions, broken score

The predictions and targets contain the same numbers, but their shapes differ. Predict how NumPy broadcasts the subtraction before computing mean squared error.

```python
import numpy as np

pred = np.array([[2.0], [6.0]])
actual = np.array([2.0, 6.0])
print(np.mean((pred - actual) ** 2))
```

**What mean squared error does this expression produce?**
