import torch
import triton
import triton.language as tl


@triton.jit
def softmax_kernel(x, y, cols, BLOCK_SIZE: tl.constexpr):
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    pass


def solve(X: torch.Tensor, Y: torch.Tensor, rows: int, cols: int) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
