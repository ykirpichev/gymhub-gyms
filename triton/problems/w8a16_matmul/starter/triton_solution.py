import torch
import triton
import triton.language as tl


@triton.jit
def w8a16_kernel(x_ptr, wq_ptr, scale_ptr, y_ptr, M, N, K,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    # The work: loop over K, load an FP16 tile of X and an int8 tile of Wq (N x K), accumulate with tl.dot,
    # then apply the per-column scale and store FP16.
    pass


def solve(X: torch.Tensor, Wq: torch.Tensor, scale: torch.Tensor, Y: torch.Tensor, M: int, N: int, K: int) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
