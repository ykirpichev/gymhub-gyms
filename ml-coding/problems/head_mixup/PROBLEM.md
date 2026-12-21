# A token in the wrong head

A tensor stores two attention heads at each of three time steps. The tens digit marks the time step and the units digit marks the head.

```python
import numpy as np

packed = np.array([[0, 1], [10, 11], [20, 21]])
wrong = packed.reshape(2, 3, 1)
print(wrong[0, 1, 0])
```

What value does the incorrectly unpacked head read at time step 1?

Predict the number before running the snippet.
