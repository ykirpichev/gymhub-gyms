from typing import TypedDict

import torch


class SoftmaxCase(TypedDict):
    X: torch.Tensor
    Y: torch.Tensor
    rows: int
    cols: int


def make_case() -> SoftmaxCase:
    # A width that is not a power of two leaves padding lanes, which load as 0. With every value far below 0,
    # the padding becomes the row's max, every exp(x - 0) underflows to 0, and the kernel divides 0 by 0.
    rows, cols = 1, 5
    X = torch.full((rows, cols), -1000.0, device="cuda")
    Y = torch.empty(rows, cols, device="cuda")
    return {"X": X, "Y": Y, "rows": rows, "cols": cols}
