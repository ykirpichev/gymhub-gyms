import torch
import triton
import triton.language as tl


@triton.jit
def rms_norm_kernel(x, weight, y, cols, eps, BLOCK_SIZE: tl.constexpr):
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    pass


def solve(
    X: torch.Tensor,
    weight: torch.Tensor,
    Y: torch.Tensor,
    rows: int,
    cols: int,
    eps: float,
) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
