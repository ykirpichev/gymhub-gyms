# GPU_GYM_STARTER
import torch
import triton
import triton.language as tl


@triton.jit
def digit_kernel(keys, digits, N, SHIFT: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # digits[i] = (keys[i] >> SHIFT) & 255
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N


@triton.jit
def scatter_kernel(keys, values, dest, keys_dst, values_dst, N, BLOCK_SIZE: tl.constexpr):
    # keys_dst[dest[i]] = keys[i], and the same for values.
    offs = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offs < N


def solve(keys: torch.Tensor, values: torch.Tensor, keys_out: torch.Tensor, values_out: torch.Tensor, N: int) -> None:
    block = 1024
    grid = (triton.cdiv(N, block),)
    digits = torch.empty(N, device=keys.device, dtype=torch.int32)
    # For each of the four digits: digit_kernel, then compute dest (each pair's stable destination) from the
    # digits, then scatter_kernel into the other buffer. Start with dest computed in PyTorch, then move it
    # into kernels.
