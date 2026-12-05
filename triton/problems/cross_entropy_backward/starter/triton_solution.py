import torch
import triton
import triton.language as tl


@triton.jit
def ce_bwd_kernel(logits_ptr, targets_ptr, dlogits_ptr, V, inv_rows, BLOCK: tl.constexpr):
    # Pass 1: walk the row in chunks of BLOCK for its max and sum of exponentials.
    # Pass 2: walk it again and write (softmax - onehot) * inv_rows.
    # Your code: which elements this program owns (tl.program_id, tl.arange), the mask for the edges,
    # and the work: loads, math, stores.
    pass


def solve(logits: torch.Tensor, targets: torch.Tensor, dlogits: torch.Tensor, rows: int, V: int) -> None:
    # Your code: choose the block size(s), a grid that covers the whole problem, and launch the kernel(s)
    # with kernel[grid](...).
    pass
