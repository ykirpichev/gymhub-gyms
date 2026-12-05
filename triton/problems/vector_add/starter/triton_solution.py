# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def add_kernel(a_ptr, b_ptr, c_ptr, n, BLOCK: tl.constexpr):
    # This program owns BLOCK consecutive elements; the last program reaches past n.
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    # Your code: load A and B with the mask, add, store into C with the same mask.


def solve(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, N: int) -> None:
    BLOCK = 1024
    add_kernel[(triton.cdiv(N, BLOCK),)](A, B, C, N, BLOCK=BLOCK)
