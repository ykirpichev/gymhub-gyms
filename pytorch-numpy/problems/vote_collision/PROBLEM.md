# Accumulate values at repeated indices

Use `np.add.at` to accumulate values at repeated indices. Each index identifies a photo in the score array `points`.

```python
import numpy as np

points = np.zeros(3, dtype=np.int64)
np.add.at(points, [2, 0, 2, 2], [4, 7, 1, 3])
print(points[2])
```

**What is the final value of `points[2]`?**
