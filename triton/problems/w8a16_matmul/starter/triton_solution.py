# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def w8a16_kernel(x_ptr, wq_ptr, scale_ptr, y_ptr, M, N, K,
                 BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    offs_m = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # Your code: loop over K, load an FP16 tile of X and an int8 tile of Wq (N x K), accumulate with tl.dot,
    # then apply the per-column scale and store FP16.


def solve(X: torch.Tensor, Wq: torch.Tensor, scale: torch.Tensor, Y: torch.Tensor, M: int, N: int, K: int) -> None:
    BLOCK_M, BLOCK_N, BLOCK_K = 16, 16, 16  # every dimension is a multiple of 16
    w8a16_kernel[(M // BLOCK_M, N // BLOCK_N)](X, Wq, scale, Y, M, N, K,
                                               BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K)
