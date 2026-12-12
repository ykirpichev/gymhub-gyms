import numpy as np
from numpy.typing import NDArray


def solve(actual: list[int], predicted: list[int], classes: int) -> NDArray[np.int64]:
    """Return int64 counts indexed by [true class, predicted class]."""
    raise NotImplementedError
