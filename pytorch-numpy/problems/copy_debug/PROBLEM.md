# A patch that disappears

Trace how advanced indexing affects assignment. Predict the final values in `x` before running the code.

```python
import numpy as np

x = np.arange(5)
patch = x[[1, 3]]
patch[:] = -1
print(x)
```

Which change actually updates the original array?
