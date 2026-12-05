# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def conv1d_kernel(a_ptr, w_ptr, c_ptr, n_out, k, BLOCK: tl.constexpr):
    # This program computes BLOCK outputs: C[i] = sum over j < k of A[i + j] * W[j].
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n_out
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    # Your code: loop over the k taps, accumulate, store acc.


def solve(A: torch.Tensor, W: torch.Tensor, C: torch.Tensor, N: int, K: int) -> None:
    n_out = N - K + 1
    BLOCK = 256
    conv1d_kernel[(triton.cdiv(n_out, BLOCK),)](A, W, C, n_out, K, BLOCK=BLOCK)
