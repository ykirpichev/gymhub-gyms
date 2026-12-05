import torch
import triton
import triton.language as tl


@triton.jit
def int8_matvec_kernel(w, scale, x, y, N, K, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    pass


def solve(W: torch.Tensor, scale: torch.Tensor, x: torch.Tensor, y: torch.Tensor, N: int, K: int) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
