# The test set moves the goalposts

A model predicts different values for the same inputs when the test batch changes, even though the weights are fixed.

```python
import numpy as np

train = np.array([0., 2.])
test = np.array([4., 6.])
center = np.concatenate([train, test]).mean()
adjusted = train - center
```

Which edit removes test leakage while keeping both splits on the same scale?
