# The missing votes

Each voter awards a different number of points. A photo may win points more than once.

```python
import numpy as np

points = np.zeros(3, dtype=np.int64)
np.add.at(points, [2, 0, 2, 2], [4, 7, 1, 3])
print(points[2])
```

**How many points does photo 2 receive?**
