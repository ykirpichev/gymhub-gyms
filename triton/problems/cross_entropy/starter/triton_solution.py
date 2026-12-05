import torch
import triton
import triton.language as tl


@triton.jit
def cross_entropy_kernel(logits, targets, loss, V, BLOCK_SIZE: tl.constexpr):
    # Walk the row in chunks: for start in range(0, V, BLOCK_SIZE): ...
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    pass


def solve(logits: torch.Tensor, targets: torch.Tensor, loss: torch.Tensor, rows: int, V: int) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
