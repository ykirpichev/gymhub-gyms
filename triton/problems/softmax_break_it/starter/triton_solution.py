from typing import TypedDict

import torch


class SoftmaxCase(TypedDict):
    X: torch.Tensor
    Y: torch.Tensor
    rows: int
    cols: int


# Break it: return a case on which the teammate's softmax (in the statement) gives a wrong answer.
# Submit passes when its output differs from the reference. This case does not break it yet.


def make_case() -> SoftmaxCase:
    rows, cols = 2, 8
    X = torch.randn(rows, cols, device="cuda")
    Y = torch.empty(rows, cols, device="cuda")
    return {"X": X, "Y": Y, "rows": rows, "cols": cols}
