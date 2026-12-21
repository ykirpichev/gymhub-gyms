#### Why a repeated index can lose an increment

With advanced indexing, `counts[actual, predicted] += 1` can write the same increment twice to one cell. Counting flattened IDs lets duplicates contribute separately. `np.add.at` is another valid approach.

The trace counts correct predictions and the whole matrix sums to the sample count. For `N` examples and `C` classes, this implementation uses `O(N + C²)` time and space, including the flattened IDs and the output.

#### Worked solution

```python
import numpy as np
from numpy.typing import NDArray


def solve(actual: list[int], predicted: list[int], classes: int) -> NDArray[np.int64]:
    """Return int64 counts indexed by [true class, predicted class]."""
    rows = np.asarray(actual, dtype=np.int64)
    cols = np.asarray(predicted, dtype=np.int64)
    counts = np.bincount(rows * classes + cols, minlength=classes * classes)
    return counts.reshape(classes, classes).astype(np.int64, copy=False)
```
