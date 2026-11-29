# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def count_kernel(x, block_count, N, BLOCK_SIZE: tl.constexpr):
    # One program counts the kept elements of its block.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N


@triton.jit
def scatter_kernel(x, y, block_offset, N, BLOCK_SIZE: tl.constexpr):
    # One program writes its kept elements starting at block_offset[pid].
    # tl.cumsum over the 0/1 flags gives each kept element its place inside the block.
    pid = tl.program_id(0)
    offs = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N


def solve(X: torch.Tensor, Y: torch.Tensor, count: torch.Tensor, N: int) -> None:
    block = 1024
    blocks = triton.cdiv(N, block)
    block_count = torch.zeros(blocks, device=X.device, dtype=torch.int32)
    count_kernel[(blocks,)](X, block_count, N, block)
    block_offset = (torch.cumsum(block_count, 0) - block_count).to(torch.int32)
    Y.zero_()
    scatter_kernel[(blocks,)](X, Y, block_offset, N, block)
    count[0] = block_count.sum()
