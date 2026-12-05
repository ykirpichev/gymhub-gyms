import torch
import triton
import triton.language as tl


@triton.jit
def add_rms_norm_kernel(x_ptr, r_ptr, w_ptr, h_ptr, y_ptr, cols, eps, BLOCK: tl.constexpr):
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    # The work: H = X + R for this row, then Y = H * rsqrt(mean(H^2) + eps) * weight.
    pass


def solve(X: torch.Tensor, R: torch.Tensor, weight: torch.Tensor, H: torch.Tensor, Y: torch.Tensor,
          rows: int, cols: int, eps: float) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
