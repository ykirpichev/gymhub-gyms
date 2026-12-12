# Perfect predictions, broken score

The two sensors report exactly the values your model predicted. The dashboard computes mean squared error.

```python
import numpy as np

pred = np.array([[2.0], [6.0]])
actual = np.array([2.0, 6.0])
print(np.mean((pred - actual) ** 2))
```

**What loss does the dashboard show?**
