# The update that disappeared

A training job stores a weight in half precision after every update. Each requested increment is a quarter of the gap above 1.

```python
import numpy as np

w = np.float16(1)
for _ in range(8):
    w = np.float16(w + np.float16(2 ** -12))
print(float(w))
```

**What value is stored after all eight updates?**
