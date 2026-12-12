from typing import Literal

import numpy as np
from numpy.typing import NDArray


def solve(
    valid: list[list[bool]] | list[list[Literal[0, 1]]] | NDArray[np.bool_],
) -> NDArray[np.bool_]:
    """Return a (B, L, L) bool mask: True where query i may attend key j (j <= i, both real tokens)."""
    raise NotImplementedError
