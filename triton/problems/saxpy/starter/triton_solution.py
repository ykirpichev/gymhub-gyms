import torch
import triton
import triton.language as tl


@triton.jit
def saxpy_kernel(a, b, c, alpha, n_elements, BLOCK_SIZE: tl.constexpr):
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    pass


def solve(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, alpha: float, N: int) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
