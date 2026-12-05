import torch
import triton
import triton.language as tl


@triton.jit
def conv1d_kernel(a_ptr, w_ptr, c_ptr, n_out, k, BLOCK: tl.constexpr):
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    # The work: loop over the k taps, accumulate, store acc.
    pass


def solve(A: torch.Tensor, W: torch.Tensor, C: torch.Tensor, N: int, K: int) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
