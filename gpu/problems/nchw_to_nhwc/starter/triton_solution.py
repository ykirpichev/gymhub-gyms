# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def nchw_to_nhwc_kernel(x, y, C, P, BLOCK_C: tl.constexpr, BLOCK_P: tl.constexpr):
    # One program moves a BLOCK_C x BLOCK_P tile of one image (P = H * W pixels).
    pid_p = tl.program_id(0)
    pid_c = tl.program_id(1)
    n = tl.program_id(2)
    cs = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
    ps = pid_p * BLOCK_P + tl.arange(0, BLOCK_P)


def solve(X: torch.Tensor, Y: torch.Tensor, N: int, C: int, H: int, W: int) -> None:
    P = H * W
    block_c, block_p = 32, 32
    grid = (triton.cdiv(P, block_p), triton.cdiv(C, block_c), N)
    nchw_to_nhwc_kernel[grid](X, Y, C, P, block_c, block_p)
