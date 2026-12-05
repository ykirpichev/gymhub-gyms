# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def add_rms_norm_kernel(x_ptr, r_ptr, w_ptr, h_ptr, y_ptr, cols, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK)
    mask = offs < cols
    # Your code: H = X + R for this row, then Y = H * rsqrt(mean(H^2) + eps) * weight.


def solve(X: torch.Tensor, R: torch.Tensor, weight: torch.Tensor, H: torch.Tensor, Y: torch.Tensor,
          rows: int, cols: int, eps: float) -> None:
    add_rms_norm_kernel[(rows,)](X, R, weight, H, Y, cols, eps, BLOCK=triton.next_power_of_2(cols))
