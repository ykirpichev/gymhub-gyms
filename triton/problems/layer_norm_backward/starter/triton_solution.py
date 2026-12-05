import torch
import triton
import triton.language as tl


@triton.jit
def ln_bwd_kernel(x_ptr, dy_ptr, gamma_ptr, mean_ptr, rstd_ptr, dx_ptr, cols, BLOCK: tl.constexpr):
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    # The work: dX for this row. dgamma and dbeta sum over all rows: see the hints for one way to do it.
    pass


def solve(X: torch.Tensor, dY: torch.Tensor, gamma: torch.Tensor, mean: torch.Tensor, rstd: torch.Tensor,
          dX: torch.Tensor, dgamma: torch.Tensor, dbeta: torch.Tensor, rows: int, cols: int) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
