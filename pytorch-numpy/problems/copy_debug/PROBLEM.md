# A patch that disappears

A sensor reports two bad readings. Predict the final vector before running this patch.

```python
import numpy as np

x = np.arange(5)
patch = x[[1, 3]]
patch[:] = -1
print(x)
```

Which change actually updates the original array?
