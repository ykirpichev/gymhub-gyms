# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def rank_kernel(src, other, c, N_SRC, N_OTHER, STEPS: tl.constexpr, TIES_AFTER: tl.constexpr,
                BLOCK_SIZE: tl.constexpr):
    # Each element of src goes to its own index plus the number of elements of other that come before it.
    # Find that number with a binary search of STEPS iterations, vectorized over the block.
    # TIES_AFTER says whether equal elements of other count as "before" (use it for one of the two launches).
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N_SRC


def solve(A: torch.Tensor, B: torch.Tensor, C: torch.Tensor, NA: int, NB: int) -> None:
    block = 1024
    rank_kernel[(triton.cdiv(NA, block),)](A, B, C, NA, NB, max(NB, 1).bit_length(), False, block)
    rank_kernel[(triton.cdiv(NB, block),)](B, A, C, NB, NA, max(NA, 1).bit_length(), True, block)
