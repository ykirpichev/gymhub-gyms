# The test set moves the goalposts

A model released on Friday changes its predictions when a new test batch arrives. No weights changed.

```python
import numpy as np

train = np.array([0., 2.])
test = np.array([4., 6.])
center = np.concatenate([train, test]).mean()
adjusted = train - center
```

Which edit removes test leakage while keeping both splits on the same scale?
