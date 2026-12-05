import torch
import triton
import triton.language as tl


@triton.jit
def linear_fp16_kernel(
    x,
    w,
    b,
    y,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    pass


def solve(X: torch.Tensor, W: torch.Tensor, b: torch.Tensor, Y: torch.Tensor, M: int, N: int, K: int) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
