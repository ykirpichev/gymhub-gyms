# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def ln_bwd_kernel(x_ptr, dy_ptr, gamma_ptr, mean_ptr, rstd_ptr, dx_ptr, cols, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    # Your code: dX for this row. dgamma and dbeta sum over all rows: see the hints for one way to do it.


def solve(X: torch.Tensor, dY: torch.Tensor, gamma: torch.Tensor, mean: torch.Tensor, rstd: torch.Tensor,
          dX: torch.Tensor, dgamma: torch.Tensor, dbeta: torch.Tensor, rows: int, cols: int) -> None:
    ln_bwd_kernel[(rows,)](X, dY, gamma, mean, rstd, dX, cols, BLOCK=triton.next_power_of_2(cols))
