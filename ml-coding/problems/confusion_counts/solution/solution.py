import numpy as np
from numpy.typing import NDArray


def solve(actual: list[int], predicted: list[int], classes: int) -> NDArray[np.int64]:
    """Return int64 counts indexed by [true class, predicted class]."""
    rows = np.asarray(actual, dtype=np.int64)
    cols = np.asarray(predicted, dtype=np.int64)
    counts = np.bincount(rows * classes + cols, minlength=classes * classes)
    return counts.reshape(classes, classes).astype(np.int64, copy=False)
