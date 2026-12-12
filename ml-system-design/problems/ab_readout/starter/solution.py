import math
from typing import Literal


Decision = Literal["invalid", "guardrail", "launch", "worse", "flat"]


def solve(
    n_c: int,
    conv_c: int,
    n_t: int,
    conv_t: int,
    err_c: int,
    err_t: int,
) -> list[Decision | float]:
    """Return [decision, lift]."""
    pass
