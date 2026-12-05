# GPU_GYM_STARTER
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
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)


def solve(X: torch.Tensor, W: torch.Tensor, b: torch.Tensor, Y: torch.Tensor, M: int, N: int, K: int) -> None:
    block_m, block_n, block_k = 64, 64, 32
    grid = (triton.cdiv(M, block_m), triton.cdiv(N, block_n))
    linear_fp16_kernel[grid](X, W, b, Y, M, N, K, block_m, block_n, block_k)
